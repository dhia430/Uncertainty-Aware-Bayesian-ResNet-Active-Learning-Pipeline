"""FastAPI backend serving the Bayesian ResNet-50 diagnostic & explainability web UI."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

from src.config import ProjectConfig, get_device, seed_everything
from src.explainability import GradCAM, overlay_gradcam
from src.export_onnx import (
    benchmark_inference,
    export_calibrated_onnx,
    quantize_onnx_int8,
    verify_onnx_parity,
)
from src.model import BayesianResNet50
from src.preprocessing import ben_graham_preprocess, generate_synthetic_fundus_image
from src.uncertainty import mc_dropout_predict_batch

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _encode_rgb_b64(rgb: np.ndarray) -> str:
    """Encode an RGB uint8 NumPy array as a base64 PNG data URI."""
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _encode_heatmap_b64(heatmap: np.ndarray) -> str:
    """Colorize a [0, 1] float heatmap with JET and return base64 PNG data URI."""
    hm_u8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _encode_rgb_b64(rgb)


class ModelService:
    """Singleton state manager holding BayesianResNet50, GradCAM, and ONNX Runtime sessions."""

    def __init__(self) -> None:
        self.config = ProjectConfig()
        self.config.ensure_directories()
        seed_everything(self.config.seed)
        self.device = get_device()
        self.weights_source = "uninitialized"
        self.checkpoint_loaded = False
        self.calibrated_temperature = 1.0
        cal_path = self.config.artifacts_dir / "calibration.json"
        if cal_path.exists():
            try:
                cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
                self.calibrated_temperature = float(cal_data.get("temperature", 1.0))
            except Exception:
                self.calibrated_temperature = 1.0
        self.model = self._load_model()
        self.gradcam = GradCAM(self.model)
        self.norm_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=self.config.imagenet_mean,
                    std=self.config.imagenet_std,
                ),
            ]
        )
        self.ort_fp32_session: Optional[ort.InferenceSession] = None
        if self.config.onnx_fp32_path.exists():
            self.ort_fp32_session = ort.InferenceSession(
                str(self.config.onnx_fp32_path),
                providers=["CPUExecutionProvider"],
            )

    def _load_model(self) -> BayesianResNet50:
        if self.config.checkpoint_path.exists():
            model = BayesianResNet50(
                num_classes=self.config.num_classes,
                dropout_p=self.config.dropout_p,
                pretrained=False,
            )
            state_dict = torch.load(self.config.checkpoint_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            self.weights_source = f"checkpoint ({self.config.checkpoint_path.name})"
            self.checkpoint_loaded = True
        else:
            import socket

            prev_timeout = socket.getdefaulttimeout()
            socket.setdefaulttimeout(3.0)
            try:
                model = BayesianResNet50(
                    num_classes=self.config.num_classes,
                    dropout_p=self.config.dropout_p,
                    pretrained=True,
                )
                self.weights_source = "ImageNet-1K V2 backbone (unfine-tuned demo head)"
            except Exception:
                model = BayesianResNet50(
                    num_classes=self.config.num_classes,
                    dropout_p=self.config.dropout_p,
                    pretrained=False,
                )
                self.weights_source = "Random initialization (offline fallback)"
            finally:
                socket.setdefaulttimeout(prev_timeout)

        model.to(self.device)
        model.eval()
        return model

    def verify_mc_dropout_modes(self) -> Dict[str, bool]:
        """Verify BatchNorm remains in eval() mode while Dropout enters train() mode."""
        self.model.enable_mc_dropout()
        bn_eval = all(
            not m.training
            for m in self.model.modules()
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
        )
        dropout_train = any(
            m.training
            for m in self.model.modules()
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))
        )
        self.model.eval()
        return {"batchnorm_eval": bn_eval, "dropout_train": dropout_train}


service: Optional[ModelService] = None


def get_service() -> ModelService:
    global service
    if service is None:
        service = ModelService()
    return service


app = FastAPI(
    title="Bayesian ResNet-50 Clinical Triage UI",
    description="Uncertainty-aware Diabetic Retinopathy grading with MC Dropout, Grad-CAM, and ONNX Runtime.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/status")
def api_status() -> JSONResponse:
    svc = get_service()
    summary = svc.model.parameter_summary()
    mode_check = svc.verify_mc_dropout_modes()
    return JSONResponse(
        {
            "device": str(svc.device),
            "cuda_available": torch.cuda.is_available(),
            "weights_source": svc.weights_source,
            "checkpoint_loaded": svc.checkpoint_loaded,
            "total_params": summary["total_params"],
            "trainable_params": summary["trainable_params"],
            "batchnorm_eval_verified": mode_check["batchnorm_eval"],
            "dropout_train_verified": mode_check["dropout_train"],
            "onnx_fp32_ready": svc.config.onnx_fp32_path.exists(),
            "onnx_int8_ready": svc.config.onnx_int8_path.exists(),
            "calibrated_temperature": svc.calibrated_temperature,
            "class_names": svc.config.class_names,
            "thresholds": {
                "entropy_triage": svc.config.entropy_triage_threshold,
                "bald_ood": svc.config.bald_ood_threshold,
            },
        }
    )


@app.get("/api/samples")
def api_samples() -> JSONResponse:
    """Return built-in synthetic retinal & OOD samples for instant 1-click UI testing."""
    svc = get_service()
    rng = np.random.default_rng(svc.config.seed)

    healthy = generate_synthetic_fundus_image(grade=0, image_size=256, seed=42)
    severe = generate_synthetic_fundus_image(grade=3, image_size=256, seed=99)
    ood_noise = np.clip(rng.normal(127.0, 68.0, size=(256, 256, 3)), 0, 255).astype(np.uint8)

    samples = [
        {
            "id": "synthetic_grade_0",
            "name": "Synthetic Fundus (No DR)",
            "tag": "In-Distribution",
            "image_b64": _encode_rgb_b64(healthy),
        },
        {
            "id": "synthetic_grade_3",
            "name": "Synthetic Fundus (Severe Lesions)",
            "tag": "In-Distribution",
            "image_b64": _encode_rgb_b64(severe),
        },
        {
            "id": "synthetic_ood_noise",
            "name": "Corrupted OOD Scan (Noise)",
            "tag": "Out-of-Distribution",
            "image_b64": _encode_rgb_b64(ood_noise),
        },
    ]
    return JSONResponse({"samples": samples})


@app.post("/api/predict")
async def api_predict(
    file: UploadFile = File(...),
    mc_passes: int = Form(20),
    temperature: float = Form(1.0),
    use_ben_graham: bool = Form(True),
    gradcam_alpha: float = Form(0.45),
    target_class: Optional[int] = Form(None),
    backend: str = Form("pytorch"),
) -> JSONResponse:
    """Run Bayesian MC Dropout (or ONNX FP32) inference + Grad-CAM explainability."""
    svc = get_service()

    mc_passes = max(1, min(int(mc_passes), 50))
    temperature = max(0.05, min(float(temperature), 10.0))
    gradcam_alpha = max(0.0, min(float(gradcam_alpha), 0.9))

    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}")

    size = svc.config.image_size
    orig_resized = np.asarray(pil_img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    ben_graham_rgb = ben_graham_preprocess(
        np.asarray(pil_img, dtype=np.uint8),
        image_size=size,
        sigma_x=svc.config.ben_graham_sigma,
    )

    model_input_rgb = ben_graham_rgb if use_ben_graham else orig_resized
    tensor_img = svc.norm_transform(Image.fromarray(model_input_rgb)).unsqueeze(0).to(svc.device)

    start_time = time.perf_counter()
    if backend == "onnx_fp32":
        if not svc.config.onnx_fp32_path.exists():
            export_calibrated_onnx(
                svc.model,
                svc.config.onnx_fp32_path,
                temperature=temperature,
                opset_version=svc.config.onnx_opset,
                image_size=size,
            )
            svc.model.to(svc.device)
        if svc.ort_fp32_session is None:
            svc.ort_fp32_session = ort.InferenceSession(
                str(svc.config.onnx_fp32_path),
                providers=["CPUExecutionProvider"],
            )
        ort_logits = svc.ort_fp32_session.run(
            ["logits"], {"input": tensor_img.detach().cpu().numpy()}
        )[0]
        probs = F.softmax(torch.from_numpy(ort_logits) / temperature, dim=-1).numpy()[0]
        std_probs = np.zeros_like(probs)
        predictive_entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        expected_entropy = predictive_entropy
        bald = 0.0
        pred_class = int(probs.argmax())
        confidence = float(probs.max())
        used_passes = 1
        backend_used = "onnx_fp32"
    else:
        mc_out = mc_dropout_predict_batch(
            svc.model,
            tensor_img,
            n_passes=mc_passes,
            temperature=temperature,
        )
        probs = mc_out["mean_probs"][0]
        std_probs = mc_out["std_probs"][0]
        predictive_entropy = float(mc_out["predictive_entropy"][0])
        expected_entropy = float(mc_out["expected_entropy"][0])
        bald = float(mc_out["bald"][0])
        pred_class = int(mc_out["predictions"][0])
        confidence = float(mc_out["confidence"][0])
        used_passes = mc_passes
        backend_used = "pytorch_mc_dropout"

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    # Pure-PyTorch Grad-CAM on backbone.layer4[-1]
    cam_target = target_class if (target_class is not None and 0 <= target_class < svc.config.num_classes) else pred_class
    heatmap, explained_class = svc.gradcam.generate(
        tensor_img, target_class=cam_target, output_size=(size, size)
    )
    overlay_rgb = overlay_gradcam(model_input_rgb, heatmap, alpha=gradcam_alpha)

    max_entropy = float(np.log(svc.config.num_classes))
    if bald >= svc.config.bald_ood_threshold or (
        predictive_entropy >= 1.35 and confidence < 0.40
    ):
        triage_status = "OOD_REJECTED"
        triage_reason = (
            "Elevated epistemic uncertainty / low posterior confidence indicates corrupted or Out-of-Distribution input."
        )
    elif predictive_entropy >= svc.config.entropy_triage_threshold or confidence < 0.60:
        triage_status = "REVIEW_REQUIRED"
        triage_reason = (
            "Predictive Entropy exceeds clinical confidence threshold; flag scan for ophthalmologist review."
        )
    else:
        triage_status = "CONFIDENT"
        triage_reason = "Posterior probabilities are well-concentrated with low epistemic ambiguity."

    prob_rows: List[Dict[str, object]] = [
        {
            "class_id": idx,
            "label": svc.config.class_names[idx],
            "mean_prob": float(probs[idx]),
            "std_prob": float(std_probs[idx]),
        }
        for idx in range(svc.config.num_classes)
    ]

    return JSONResponse(
        {
            "predicted_class": pred_class,
            "predicted_label": svc.config.class_names[pred_class],
            "explained_class": explained_class,
            "triage_status": triage_status,
            "triage_reason": triage_reason,
            "probabilities": prob_rows,
            "uncertainty": {
                "predictive_entropy": predictive_entropy,
                "expected_entropy": expected_entropy,
                "bald": bald,
                "confidence": confidence,
                "max_possible_entropy": max_entropy,
            },
            "latency_ms": float(latency_ms),
            "mc_passes": used_passes,
            "temperature": float(temperature),
            "backend_used": backend_used,
            "images": {
                "original_b64": _encode_rgb_b64(orig_resized),
                "preprocessed_b64": _encode_rgb_b64(ben_graham_rgb),
                "gradcam_overlay_b64": _encode_rgb_b64(overlay_rgb),
                "gradcam_heatmap_b64": _encode_heatmap_b64(heatmap),
            },
        }
    )


@app.post("/api/onnx/benchmark")
def api_onnx_benchmark(
    temperature: float = Form(1.0),
    runs: int = Form(40),
) -> JSONResponse:
    """Export calibrated ResNet-50 to ONNX FP32 + INT8, check parity, and benchmark latency."""
    svc = get_service()
    runs = max(10, min(int(runs), 100))
    temperature = max(0.05, min(float(temperature), 10.0))

    fp32_path = export_calibrated_onnx(
        svc.model,
        svc.config.onnx_fp32_path,
        temperature=temperature,
        opset_version=svc.config.onnx_opset,
        image_size=svc.config.image_size,
    )
    max_abs_diff, parity_ok = verify_onnx_parity(
        svc.model, fp32_path, temperature=temperature
    )
    int8_path = quantize_onnx_int8(fp32_path, svc.config.onnx_int8_path)
    bench = benchmark_inference(
        svc.model,
        fp32_onnx_path=fp32_path,
        int8_onnx_path=int8_path,
        temperature=temperature,
        runs=runs,
        image_size=svc.config.image_size,
    )
    svc.model.to(svc.device)
    svc.ort_fp32_session = ort.InferenceSession(
        str(fp32_path), providers=["CPUExecutionProvider"]
    )

    return JSONResponse(
        {
            "opset": svc.config.onnx_opset,
            "runs": runs,
            "max_abs_diff": float(max_abs_diff),
            "parity_passed": bool(parity_ok),
            "fp32_path": str(fp32_path.relative_to(svc.config.root_dir)),
            "int8_path": str(int8_path.relative_to(svc.config.root_dir)),
            "benchmarks": bench,
        }
    )
