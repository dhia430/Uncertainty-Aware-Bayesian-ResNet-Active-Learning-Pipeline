"""Automated end-to-end verification suite for the Bayesian ResNet-50 & Web UI pipeline."""

from __future__ import annotations

import importlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def verify_imports() -> None:
    modules = [
        "src.config",
        "src.preprocessing",
        "src.model",
        "src.uncertainty",
        "src.calibration",
        "src.active_learning",
        "src.explainability",
        "src.export_onnx",
        "web.app",
    ]
    for mod in modules:
        importlib.import_module(mod)
    print(f"[PASS] Imported all {len(modules)} modules with zero errors.")


def verify_notebook_json() -> None:
    import nbformat

    nb_path = ROOT_DIR / "notebooks" / "01_bayesian_resnet50_deep_dive.ipynb"
    assert nb_path.exists(), f"Notebook missing: {nb_path}"
    raw = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in raw and len(raw["cells"]) >= 16, "Expected >= 16 notebook cells"
    nb_node = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb_node)
    print(f"[PASS] Notebook JSON & nbformat v4 valid ({len(raw['cells'])} cells).")


def verify_pipeline_smoke() -> None:
    from src.calibration import TemperatureScaler, compute_ece
    from src.config import ProjectConfig, seed_everything
    from src.explainability import GradCAM, compute_umap_projection
    from src.export_onnx import (
        benchmark_inference,
        export_calibrated_onnx,
        quantize_onnx_int8,
        verify_onnx_parity,
    )
    from src.model import BayesianResNet50, FocalLoss
    from src.preprocessing import ben_graham_preprocess, generate_synthetic_ood_images
    from src.uncertainty import mc_dropout_predict_batch

    seed_everything(42)
    config = ProjectConfig(root_dir=ROOT_DIR)
    config.ensure_directories()

    # 1. Ben Graham preprocessing & OOD generation (150 images)
    sample_rgb = np.random.randint(0, 255, size=(256, 256, 3), dtype=np.uint8)
    bg_rgb = ben_graham_preprocess(sample_rgb, image_size=224, sigma_x=10.0)
    assert bg_rgb.shape == (224, 224, 3) and bg_rgb.dtype == np.uint8
    ood_paths = generate_synthetic_ood_images(config.ood_dir, count=150, seed=42)
    assert len(ood_paths) >= 150, f"Expected >= 150 OOD images, got {len(ood_paths)}"
    print(f"[PASS] Ben Graham preprocessing (224, 224, 3) & {len(ood_paths)} OOD images ready.")

    # 2. Model forward pass & 2048-d embeddings on synthetic mini-batch (batch_size=4, 224x224)
    model = BayesianResNet50(num_classes=5, dropout_p=0.25, pretrained=False)
    batch_x = torch.randn(4, 3, 224, 224)
    batch_y = torch.tensor([0, 1, 2, 4], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits = model(batch_x)
        embeddings = model.extract_embeddings(batch_x)
    assert logits.shape == (4, 5), f"Unexpected logits shape: {logits.shape}"
    assert embeddings.shape == (4, 2048), f"Unexpected embeddings shape: {embeddings.shape}"
    print("[PASS] Forward pass (4, 5) and embedding extractor (4, 2048) verified.")

    # 3. MC Dropout variance > 0 while BatchNorm stays in eval mode
    mc_out = mc_dropout_predict_batch(model, batch_x, n_passes=10)
    bn_all_eval = all(
        not m.training
        for m in model.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    )
    dropout_any_train = any(
        m.training
        for m in model.modules()
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))
    )
    assert bn_all_eval, "BatchNorm layers must stay in eval() mode during MC Dropout!"
    assert dropout_any_train, "Dropout layers must be in train() mode during MC Dropout!"
    mean_std = float(mc_out["std_probs"].mean())
    assert mean_std > 0.0, f"Expected MC Dropout variance > 0, got {mean_std}"
    print(f"[PASS] MC Dropout variance > 0 (mean std={mean_std:.6f}) with BatchNorm in eval() mode.")

    # 4. Focal Loss backward pass
    model.unfreeze_top_blocks()
    model.train()
    criterion = FocalLoss(alpha=[1.0, 2.0, 1.5, 3.0, 2.5], gamma=2.0)
    logits_train = model(batch_x)
    loss = criterion(logits_train, batch_y)
    loss.backward()
    grad_norm = sum(
        float(p.grad.abs().sum().item())
        for p in model.backbone.fc.parameters()
        if p.grad is not None
    )
    assert grad_norm > 0.0, "Focal Loss backward pass produced zero gradients."
    model.zero_grad(set_to_none=True)
    print(f"[PASS] Focal Loss backward pass verified (loss={loss.item():.4f}, head grad_norm={grad_norm:.4f}).")

    # 5. Temperature Scaling L-BFGS convergence & ECE
    val_logits = torch.randn(64, 5) * 3.0  # Overconfident synthetic logits
    val_labels = torch.randint(0, 5, (64,))
    scaler = TemperatureScaler(init_temperature=1.5)
    cal_stats = scaler.fit(val_logits, val_labels)
    assert cal_stats["temperature"] > 0.0
    assert cal_stats["nll_after"] <= cal_stats["nll_before"] + 1e-6
    ece_stats = compute_ece(torch.softmax(val_logits, dim=-1).numpy(), val_labels.numpy(), n_bins=15)
    assert 0.0 <= ece_stats["ece"] <= 1.0
    print(
        f"[PASS] Temperature Scaling converged (tau={cal_stats['temperature']:.4f}, "
        f"NLL {cal_stats['nll_before']:.4f} -> {cal_stats['nll_after']:.4f})."
    )

    # 6. Pure-PyTorch Grad-CAM heatmap shape (224, 224)
    gradcam = GradCAM(model)
    heatmap, pred_cls = gradcam.generate(batch_x[:1])
    gradcam.remove_hooks()
    assert heatmap.shape == (224, 224), f"Unexpected Grad-CAM shape: {heatmap.shape}"
    assert 0.0 <= float(heatmap.min()) and float(heatmap.max()) <= 1.0
    print(f"[PASS] Grad-CAM heatmap shape {heatmap.shape} (target class {pred_cls}) verified.")

    # 7. UMAP 2D projection check on synthetic embeddings
    coords = compute_umap_projection(np.random.randn(20, 2048).astype(np.float32), random_state=42)
    assert coords.shape == (20, 2)
    print("[PASS] 2048-d -> 2D UMAP projection verified.")

    # 8. ONNX export (opset 17), parity < 1e-4, INT8 quantization, and benchmark
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        fp32_path = export_calibrated_onnx(
            model,
            tmp_path / "test_resnet50_calibrated.onnx",
            temperature=cal_stats["temperature"],
            opset_version=17,
            image_size=224,
        )
        max_diff, parity_ok = verify_onnx_parity(
            model, fp32_path, temperature=cal_stats["temperature"], sample_input=batch_x, atol=1e-4
        )
        assert parity_ok, f"ONNX parity failed: max_abs_diff={max_diff}"
        int8_path = quantize_onnx_int8(fp32_path, tmp_path / "test_resnet50_int8.onnx")
        bench = benchmark_inference(
            model,
            fp32_onnx_path=fp32_path,
            int8_onnx_path=int8_path,
            temperature=cal_stats["temperature"],
            runs=10,
        )
        assert "onnx_fp32" in bench and "onnx_int8" in bench
        print(
            f"[PASS] ONNX export parity verified (max_abs_diff={max_diff:.2e} < 1e-4) "
            f"& INT8 benchmarked ({bench['onnx_int8']['avg_ms']:.2f} ms/img)."
        )


def verify_web_endpoints() -> None:
    from fastapi.testclient import TestClient
    from web.app import app

    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200 and "Bayesian ResNet-50" in r_root.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    status_data = r_status.json()
    assert status_data["batchnorm_eval_verified"] is True
    assert status_data["dropout_train_verified"] is True

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    assert len(r_samples.json()["samples"]) == 3

    buf = io.BytesIO()
    Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    r_pred = client.post(
        "/api/predict",
        files={"file": ("test_scan.png", buf, "image/png")},
        data={"mc_passes": "5", "temperature": "1.2", "use_ben_graham": "true"},
    )
    assert r_pred.status_code == 200, r_pred.text
    pred_data = r_pred.json()
    assert 0 <= pred_data["predicted_class"] <= 4
    assert len(pred_data["probabilities"]) == 5
    assert "gradcam_overlay_b64" in pred_data["images"]

    print("[PASS] FastAPI Web UI & /api/status, /api/samples, /api/predict verified.")


if __name__ == "__main__":
    verify_imports()
    verify_notebook_json()
    verify_pipeline_smoke()
    verify_web_endpoints()
    print("\nALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")
