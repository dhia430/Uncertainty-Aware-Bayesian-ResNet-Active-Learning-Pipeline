"""ONNX export (opset 17), numerical parity check, INT8 dynamic quantization, and latency benchmark."""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from src.model import BayesianResNet50

try:
    from onnxruntime.quantization import QuantType, quantize_dynamic
except ImportError:  # pragma: no cover
    quantize_dynamic = None  # type: ignore
    QuantType = None  # type: ignore


class CalibratedResNet50(nn.Module):
    """Inference wrapper pairing BayesianResNet50 with post-hoc scalar temperature."""

    def __init__(self, model: BayesianResNet50, temperature: float = 1.0) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.model = model
        self.register_buffer("temperature", torch.tensor(float(temperature), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x) / self.temperature


def export_calibrated_onnx(
    model: BayesianResNet50,
    onnx_path: Path,
    temperature: float = 1.0,
    opset_version: int = 17,
    image_size: int = 224,
) -> Path:
    """Export calibrated ResNet-50 to ONNX format (opset 17) on CPU."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    calibrated = CalibratedResNet50(model, temperature=temperature).cpu().eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    export_kwargs = dict(
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(calibrated, dummy_input, str(onnx_path), **export_kwargs)
    return onnx_path


def verify_onnx_parity(
    model: BayesianResNet50,
    onnx_path: Path,
    temperature: float = 1.0,
    sample_input: torch.Tensor | None = None,
    atol: float = 1e-4,
) -> Tuple[float, bool]:
    """Verify max absolute difference between PyTorch and ONNX Runtime FP32 outputs."""
    calibrated = CalibratedResNet50(model, temperature=temperature).cpu().eval()
    if sample_input is None:
        sample_input = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    else:
        sample_input = sample_input.detach().cpu().float()

    with torch.no_grad():
        torch_out = calibrated(sample_input).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": sample_input.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    return max_abs_diff, max_abs_diff < atol


def quantize_onnx_int8(fp32_path: Path, int8_path: Path) -> Path:
    """Apply ONNX Runtime dynamic INT8 quantization to Linear/MatMul/Gemm weights."""
    if quantize_dynamic is None or QuantType is None:
        raise ImportError("onnxruntime.quantization is required for INT8 quantization.")

    int8_path = Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    # Quantizing MatMul/Gemm avoids unsupported ConvInteger ops on standard CPUExecutionProvider
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )
    return int8_path


def _benchmark_callable(fn, warmup: int = 10, runs: int = 100) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(runs):
        fn()
    elapsed = time.perf_counter() - start
    avg_ms = (elapsed / runs) * 1000.0
    fps = runs / max(elapsed, 1e-9)
    return float(avg_ms), float(fps)


def benchmark_inference(
    model: BayesianResNet50,
    fp32_onnx_path: Path,
    int8_onnx_path: Optional[Path] = None,
    temperature: float = 1.0,
    runs: int = 100,
    image_size: int = 224,
) -> Dict[str, Dict[str, float]]:
    """Benchmark average latency (ms/image), FPS, and artifact size across PyTorch, ONNX FP32, and INT8."""
    calibrated = CalibratedResNet50(model, temperature=temperature).cpu().eval()
    sample_torch = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    sample_np = sample_torch.numpy()

    def run_pytorch() -> None:
        with torch.no_grad():
            _ = calibrated(sample_torch)

    pt_ms, pt_fps = _benchmark_callable(run_pytorch, warmup=10, runs=runs)
    results: Dict[str, Dict[str, float]] = {
        "pytorch_cpu": {
            "avg_ms": pt_ms,
            "fps": pt_fps,
            "size_mb": sum(p.numel() * p.element_size() for p in calibrated.parameters()) / (1024 ** 2),
        }
    }

    fp32_sess = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    fp32_ms, fp32_fps = _benchmark_callable(
        lambda: fp32_sess.run(["logits"], {"input": sample_np}),
        warmup=10,
        runs=runs,
    )
    results["onnx_fp32"] = {
        "avg_ms": fp32_ms,
        "fps": fp32_fps,
        "size_mb": Path(fp32_onnx_path).stat().st_size / (1024 ** 2),
    }

    if int8_onnx_path is not None and Path(int8_onnx_path).exists():
        int8_sess = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
        int8_ms, int8_fps = _benchmark_callable(
            lambda: int8_sess.run(["logits"], {"input": sample_np}),
            warmup=10,
            runs=runs,
        )
        results["onnx_int8"] = {
            "avg_ms": int8_ms,
            "fps": int8_fps,
            "size_mb": Path(int8_onnx_path).stat().st_size / (1024 ** 2),
        }

    return results
