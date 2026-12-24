"""Streamlit web application for the Bayesian ResNet-50 Clinical DR Triage Lab."""

from __future__ import annotations

import json
import socket
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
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

st.set_page_config(
    page_title="Bayesian ResNet-50 — Clinical DR Triage & Uncertainty Lab",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


class StreamlitModelService:
    """Cached service holding BayesianResNet50, GradCAM, and ONNX Runtime sessions."""

    def __init__(self) -> None:
        self.config = ProjectConfig()
        self.config.ensure_directories()
        seed_everything(self.config.seed)
        self.device = get_device()
        self.weights_source = "uninitialized"
        self.checkpoint_loaded = False
        self.calibrated_temperature = 1.0
        self.calibration_metrics: Dict[str, float] = {}

        cal_path = self.config.artifacts_dir / "calibration.json"
        if cal_path.exists():
            try:
                cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
                self.calibrated_temperature = float(cal_data.get("temperature", 1.0))
                self.calibration_metrics = {
                    k: float(v) for k, v in cal_data.items() if isinstance(v, (int, float))
                }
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
            state_dict = torch.load(
                self.config.checkpoint_path, map_location=self.device, weights_only=True
            )
            model.load_state_dict(state_dict)
            self.weights_source = f"checkpoint ({self.config.checkpoint_path.name})"
            self.checkpoint_loaded = True
        else:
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


@st.cache_resource(show_spinner="Loading Bayesian ResNet-50 & Grad-CAM...")
def get_service() -> StreamlitModelService:
    return StreamlitModelService()


@st.cache_data
def get_synthetic_samples(seed: int) -> Dict[str, Tuple[str, str, np.ndarray]]:
    """Generate built-in synthetic retinal & OOD samples for 1-click UI testing."""
    rng = np.random.default_rng(seed)
    healthy = generate_synthetic_fundus_image(grade=0, image_size=256, seed=42)
    severe = generate_synthetic_fundus_image(grade=3, image_size=256, seed=99)
    ood_noise = np.clip(rng.normal(127.0, 68.0, size=(256, 256, 3)), 0, 255).astype(
        np.uint8
    )
    return {
        "synthetic_grade_0": ("Synthetic Fundus (No DR)", "In-Distribution", healthy),
        "synthetic_grade_3": ("Synthetic Fundus (Severe Lesions)", "In-Distribution", severe),
        "synthetic_ood_noise": ("Corrupted OOD Scan (Noise)", "Out-of-Distribution", ood_noise),
    }


def colorize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Colorize a [0, 1] float heatmap with JET into RGB uint8."""
    hm_u8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_inference(
    svc: StreamlitModelService,
    pil_img: Image.Image,
    mc_passes: int,
    temperature: float,
    use_ben_graham: bool,
    gradcam_alpha: float,
    target_class: Optional[int],
    backend: str,
) -> Dict[str, object]:
    """Run Bayesian MC Dropout (or ONNX FP32) inference + Grad-CAM explainability."""
    size = svc.config.image_size
    orig_resized = np.asarray(
        pil_img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8
    )
    ben_graham_rgb = ben_graham_preprocess(
        np.asarray(pil_img, dtype=np.uint8),
        image_size=size,
        sigma_x=svc.config.ben_graham_sigma,
    )

    model_input_rgb = ben_graham_rgb if use_ben_graham else orig_resized
    tensor_img = (
        svc.norm_transform(Image.fromarray(model_input_rgb)).unsqueeze(0).to(svc.device)
    )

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

    cam_target = (
        target_class
        if (target_class is not None and 0 <= target_class < svc.config.num_classes)
        else pred_class
    )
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
        triage_reason = (
            "Posterior probabilities are well-concentrated with low epistemic ambiguity."
        )

    prob_rows: List[Dict[str, object]] = [
        {
            "class_id": idx,
            "label": svc.config.class_names[idx],
            "mean_prob": float(probs[idx]),
            "std_prob": float(std_probs[idx]),
        }
        for idx in range(svc.config.num_classes)
    ]

    return {
        "predicted_class": pred_class,
        "predicted_label": svc.config.class_names[pred_class],
        "explained_class": svc.config.class_names[explained_class],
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
            "original": orig_resized,
            "preprocessed": ben_graham_rgb,
            "gradcam_overlay": overlay_rgb,
            "gradcam_heatmap": colorize_heatmap(heatmap),
        },
    }


def main() -> None:
    svc = get_service()
    summary = svc.model.parameter_summary()
    mode_check = svc.verify_mc_dropout_modes()

    # Header
    st.title("🩺 Bayesian ResNet-50 Diagnostic Lab")
    st.caption(
        "APTOS 2019 Diabetic Retinopathy Triage · MC Dropout Uncertainty · Pure-PyTorch Grad-CAM · ONNX Runtime"
    )

    # Top Status Metrics
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Compute Device", str(svc.device).upper())
    s2.metric(
        "Weights",
        "Fine-tuned Checkpoint" if svc.checkpoint_loaded else "Demo / Fallback",
        svc.weights_source,
    )
    s3.metric(
        "MC Dropout Mode",
        "Verified" if (mode_check["batchnorm_eval"] and mode_check["dropout_train"]) else "Check",
        f"BN eval={mode_check['batchnorm_eval']} · Dropout train={mode_check['dropout_train']}",
    )
    s4.metric("Calibrated Temp (τ)", f"{svc.calibrated_temperature:.4f}")

    if not svc.checkpoint_loaded:
        st.warning(
            "Trained checkpoint `artifacts/bayesian_resnet50_best.pt` was not found. "
            "Running with fallback weights."
        )

    # Sidebar Controls
    with st.sidebar:
        st.header("1. Retinal Scan Input")
        uploaded_file = st.file_uploader(
            "Upload retinal fundus scan",
            type=["png", "jpg", "jpeg", "webp"],
            help="Upload an APTOS-style fundus image to run Bayesian triage.",
        )

        samples = get_synthetic_samples(svc.config.seed)
        sample_options = ["(Use uploaded file)"] + [
            f"{meta[0]} [{meta[1]}]" for meta in samples.values()
        ]
        sample_keys = [None] + list(samples.keys())
        selected_idx = st.selectbox(
            "Or choose a built-in synthetic test scan",
            options=range(len(sample_options)),
            format_func=lambda i: sample_options[i],
            index=1 if uploaded_file is None else 0,
        )

        st.divider()
        st.header("2. Inference & Calibration")
        use_ben_graham = st.toggle("Ben Graham Retinal Preprocessing", value=True)
        backend_label = st.selectbox(
            "Inference Runtime",
            options=["PyTorch Bayesian MC Dropout", "ONNX Runtime FP32 (Deterministic)"],
        )
        backend = "onnx_fp32" if "ONNX" in backend_label else "pytorch"

        mc_passes = st.slider(
            "MC Dropout Passes (T)",
            min_value=5,
            max_value=30,
            value=20,
            step=1,
            disabled=(backend == "onnx_fp32"),
        )
        temperature = st.slider(
            "Temperature Scaling (τ)",
            min_value=0.50,
            max_value=3.00,
            value=float(round(svc.calibrated_temperature, 2)),
            step=0.05,
        )
        gradcam_alpha = st.slider(
            "Grad-CAM Overlay Opacity",
            min_value=0.10,
            max_value=0.80,
            value=0.45,
            step=0.05,
        )
        target_class_opt = st.selectbox(
            "Grad-CAM Target Grade",
            options=["Auto (Top-1 Predicted Class)"] + svc.config.class_names,
        )
        target_class = (
            None
            if target_class_opt.startswith("Auto")
            else svc.config.class_names.index(target_class_opt)
        )

        st.divider()
        st.link_button(
            "📊 Open MLflow UI ↗",
            "http://localhost:5000",
            use_container_width=True,
            help="Opens local/Docker MLflow Tracking UI on port 5000",
        )

    tab_inf, tab_arch, tab_onnx = st.tabs(
        ["🔬 Inference & Grad-CAM", "🧱 ResNet-50 Architecture", "⚡ ONNX Edge Benchmark"]
    )

    # TAB 1: INFERENCE & GRAD-CAM
    with tab_inf:
        active_pil: Optional[Image.Image] = None
        active_name = ""
        if uploaded_file is not None and selected_idx == 0:
            active_pil = Image.open(uploaded_file).convert("RGB")
            active_name = uploaded_file.name
        elif selected_idx > 0:
            key = sample_keys[selected_idx]
            name, tag, arr = samples[key]
            active_pil = Image.fromarray(arr)
            active_name = f"{name} ({tag})"

        if active_pil is None:
            st.info(
                "Upload a retinal fundus image or select a synthetic test scan in the sidebar to run MC Dropout + Grad-CAM."
            )
        else:
            with st.spinner(f"Running {backend_label} on `{active_name}`..."):
                res = run_inference(
                    svc=svc,
                    pil_img=active_pil,
                    mc_passes=mc_passes,
                    temperature=temperature,
                    use_ben_graham=use_ben_graham,
                    gradcam_alpha=gradcam_alpha,
                    target_class=target_class,
                    backend=backend,
                )

            status = res["triage_status"]
            pred_label = res["predicted_label"]
            unc = res["uncertainty"]

            # Triage Banner
            if status == "CONFIDENT":
                st.success(f"**{status}** — Predicted Diagnosis: **{pred_label}**  \n{res['triage_reason']}")
            elif status == "REVIEW_REQUIRED":
                st.warning(f"**{status}** — Predicted Diagnosis: **{pred_label}**  \n{res['triage_reason']}")
            else:
                st.error(f"**{status}** — Predicted Diagnosis: **{pred_label}**  \n{res['triage_reason']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Confidence", f"{unc['confidence'] * 100:.1f}%")
            m2.metric("Latency", f"{res['latency_ms']:.1f} ms")
            m3.metric("MC Passes / Temp", f"T={res['mc_passes']} · τ={res['temperature']:.2f}")
            m4.metric("Backend", str(res["backend_used"]))

            st.subheader(f"Visual Pipeline & Grad-CAM (`layer4[-1]`) — Target: `{res['explained_class']}`")
            v1, v2, v3, v4 = st.columns(4)
            v1.image(res["images"]["original"], caption="Original Input (224×224)", use_container_width=True)
            v2.image(res["images"]["preprocessed"], caption="Ben Graham Normalized", use_container_width=True)
            v3.image(res["images"]["gradcam_overlay"], caption="Grad-CAM Spatial Attribution", use_container_width=True)
            v4.image(res["images"]["gradcam_heatmap"], caption="Raw Grad-CAM Heatmap (JET)", use_container_width=True)

            col_probs, col_unc = st.columns([1.2, 1.0])
            with col_probs:
                st.subheader("Posterior Class Distribution p̂(y|x) ± σ")
                prob_df = pd.DataFrame(res["probabilities"])
                prob_df["Mean (%)"] = (prob_df["mean_prob"] * 100).round(2)
                prob_df["Std (±%)"] = (prob_df["std_prob"] * 100).round(2)
                st.bar_chart(prob_df.set_index("label")["mean_prob"])
                st.dataframe(
                    prob_df[["label", "Mean (%)", "Std (±%)"]].rename(columns={"label": "DR Grade"}),
                    use_container_width=True,
                    hide_index=True,
                )

            with col_unc:
                st.subheader("Bayesian Uncertainty Decomposition")
                u1, u2 = st.columns(2)
                u1.metric(
                    "Predictive Entropy H(y|x)",
                    f"{unc['predictive_entropy']:.4f} nats",
                    f"Max {unc['max_possible_entropy']:.3f} nats",
                )
                u2.metric(
                    "BALD Mutual Info I(y,θ|x)",
                    f"{unc['bald']:.4f} nats",
                    f"OOD thresh ≥ {svc.config.bald_ood_threshold}",
                )
                u3, u4 = st.columns(2)
                u3.metric(
                    "Expected Entropy E[H]",
                    f"{unc['expected_entropy']:.4f} nats",
                    "Aleatoric ambiguity",
                )
                u4.metric(
                    "Entropy Triage Threshold",
                    f"{svc.config.entropy_triage_threshold:.2f} nats",
                    "Triggers REVIEW_REQUIRED",
                )

    # TAB 2: RESNET-50 ARCHITECTURE
    with tab_arch:
        st.subheader("Bayesian ResNet-50 Bottleneck Architecture")
        st.markdown(
            "ResNet-50 resolves vanishing gradients in deep CNNs via residual skip connections "
            "`y = F(x, {W_i}) + x`, creating a direct gradient highway `∂L/∂x = (∂L/∂y)·(1 + ∂F/∂x)`. "
            "Dual `Dropout(p=0.25)` layers are placed in the classification head while locking "
            "`BatchNorm2d` layers in `eval()` mode during MC Dropout inference."
        )

        arch_rows = [
            {
                "Stage": "Stem (conv1 + pool)",
                "Output Resolution": "56 × 56",
                "Block Structure & Channels": "7×7 conv (64, stride 2) → 3×3 MaxPool",
                "Role in Pipeline": "Low-level edges, color gradients, vessel boundaries (frozen in Stage 1 & 2).",
            },
            {
                "Stage": "Stage 1 (conv2_x)",
                "Output Resolution": "56 × 56",
                "Block Structure & Channels": "3 × Bottleneck [64 → 64 → 256]",
                "Role in Pipeline": "Fine textures & micro-patterns; frozen during transfer learning.",
            },
            {
                "Stage": "Stage 2 (conv3_x)",
                "Output Resolution": "28 × 28",
                "Block Structure & Channels": "4 × Bottleneck [128 → 128 → 512]",
                "Role in Pipeline": "Local structural motifs across medium receptive fields.",
            },
            {
                "Stage": "Stage 3 (conv4_x)",
                "Output Resolution": "14 × 14",
                "Block Structure & Channels": "6 × Bottleneck [256 → 256 → 1024]",
                "Role in Pipeline": "Unfrozen in Stage 2 (CosineAnnealingLR) for domain semantics.",
            },
            {
                "Stage": "Stage 4 (conv5_x)",
                "Output Resolution": "7 × 7",
                "Block Structure & Channels": "3 × Bottleneck [512 → 512 → 2048]",
                "Role in Pipeline": "Target feature map for pure-PyTorch Grad-CAM (layer4[-1]).",
            },
            {
                "Stage": "Bayesian Head",
                "Output Resolution": "1 × 1 (2048-d) → 5",
                "Block Structure & Channels": "GAP → Dropout(0.25) → Linear(2048,512) → ReLU → Dropout(0.25) → Linear(512,5)",
                "Role in Pipeline": "2048-d vectors for UMAP + T=20 stochastic MC Dropout passes.",
            },
        ]
        st.dataframe(pd.DataFrame(arch_rows), use_container_width=True, hide_index=True)

        a1, a2, a3 = st.columns(3)
        a1.metric("Total Parameters", f"{summary['total_params']:,}")
        a2.metric("Trainable Parameters", f"{summary['trainable_params']:,}")
        a3.metric("Dropout Probability", f"{svc.config.dropout_p:.2f}")

        if svc.calibration_metrics:
            st.subheader("Saved Validation Calibration Metrics (`artifacts/calibration.json`)")
            st.json(svc.calibration_metrics)

    # TAB 3: ONNX EDGE BENCHMARK
    with tab_onnx:
        st.subheader("ONNX Runtime Export, Parity Verification & INT8 Benchmark")
        st.markdown(
            "Exports `CalibratedResNet50` to `artifacts/resnet50_calibrated.onnx` (opset 17), "
            "verifies PyTorch parity (`max_abs_diff < 1e-4`), applies dynamic INT8 quantization, "
            "and benchmarks single-image CPU latency."
        )

        bench_runs = st.number_input("Benchmark Runs", min_value=10, max_value=100, value=40, step=10)
        if st.button("Export & Benchmark ONNX", type="primary"):
            with st.spinner("Exporting ONNX FP32, quantizing INT8, verifying parity & benchmarking..."):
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
                    runs=int(bench_runs),
                    image_size=svc.config.image_size,
                )
                svc.model.to(svc.device)
                svc.ort_fp32_session = ort.InferenceSession(
                    str(fp32_path), providers=["CPUExecutionProvider"]
                )

            if parity_ok:
                st.success(f"ONNX FP32 Parity Passed (`max_abs_diff = {max_abs_diff:.2e} < 1e-4`)")
            else:
                st.error(f"ONNX FP32 Parity Failed (`max_abs_diff = {max_abs_diff:.2e}`)")

            rows = []
            for runtime_name, stats in bench.items():
                rows.append(
                    {
                        "Runtime": runtime_name,
                        "Avg Latency (ms / image)": round(float(stats.get("avg_ms", 0.0)), 2),
                        "Throughput (FPS)": round(float(stats.get("fps", 0.0)), 2),
                        "Artifact Size (MB)": round(float(stats.get("size_mb", 0.0)), 2),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
