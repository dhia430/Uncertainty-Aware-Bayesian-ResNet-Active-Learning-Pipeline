"""Uncertainty-Aware Bayesian ResNet-50 & Active Learning package."""

try:
    import onnx as _onnx  # noqa: F401  # Load onnx before torch CUDA DLLs on Windows
except ImportError:
    pass

from src.config import ProjectConfig, get_device, seed_everything

__all__ = ["ProjectConfig", "get_device", "seed_everything"]
