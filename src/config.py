"""Centralized configuration, paths, hyperparameters, and reproducibility helpers."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device if available and preferred, else CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class ProjectConfig:
    """Configuration container for the Bayesian ResNet-50 & Active Learning pipeline."""

    # Paths
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = field(init=False)
    aptos_dir: Path = field(init=False)
    aptos_csv: Path = field(init=False)
    aptos_images_dir: Path = field(init=False)
    ood_dir: Path = field(init=False)
    artifacts_dir: Path = field(init=False)
    figures_dir: Path = field(init=False)
    mlflow_dir: Path = field(init=False)
    onnx_fp32_path: Path = field(init=False)
    onnx_int8_path: Path = field(init=False)
    checkpoint_path: Path = field(init=False)

    # Reproducibility & compute
    seed: int = 42
    num_workers: int = 0

    # Data & preprocessing
    image_size: int = 224
    num_classes: int = 5
    class_names: List[str] = field(
        default_factory=lambda: [
            "0: No DR",
            "1: Mild",
            "2: Moderate",
            "3: Severe",
            "4: Proliferative DR",
        ]
    )
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    ben_graham_sigma: float = 10.0
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ood_sample_count: int = 150

    # Model & loss
    dropout_p: float = 0.25
    focal_gamma: float = 2.0

    # Two-stage training hyperparameters
    batch_size: int = 32
    stage1_epochs: int = 5
    stage1_lr: float = 1e-3
    stage2_epochs: int = 15
    stage2_lr: float = 1e-4
    weight_decay: float = 1e-4

    # Bayesian MC Dropout & calibration
    mc_passes: int = 20
    ece_bins: int = 15

    # Active Learning
    al_initial_fraction: float = 0.15
    al_query_fraction: float = 0.10
    al_rounds: int = 5
    al_epochs_per_round: int = 6

    # ONNX benchmark
    onnx_opset: int = 17
    benchmark_runs: int = 100

    # Clinical triage thresholds (configurable)
    entropy_triage_threshold: float = 0.85
    bald_ood_threshold: float = 0.15

    def __post_init__(self) -> None:
        self.data_dir = self.root_dir / "data"
        self.aptos_dir = self.data_dir / "raw" / "aptos2019"
        self.aptos_csv = self.aptos_dir / "train.csv"
        self.aptos_images_dir = self.aptos_dir / "train_images"
        self.ood_dir = self.data_dir / "ood"
        self.artifacts_dir = self.root_dir / "artifacts"
        self.figures_dir = self.artifacts_dir / "figures"
        self.mlflow_dir = self.artifacts_dir / "mlruns"
        self.onnx_fp32_path = self.artifacts_dir / "resnet50_calibrated.onnx"
        self.onnx_int8_path = self.artifacts_dir / "resnet50_calibrated_int8.onnx"
        self.checkpoint_path = self.artifacts_dir / "bayesian_resnet50_best.pt"

    def ensure_directories(self) -> None:
        """Create required project directories if they do not exist."""
        for path in (
            self.aptos_images_dir,
            self.ood_dir,
            self.artifacts_dir,
            self.figures_dir,
            self.mlflow_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, object]:
        """Serialize scalar hyperparameters for MLflow logging."""
        return {
            "seed": self.seed,
            "image_size": self.image_size,
            "num_classes": self.num_classes,
            "dropout_p": self.dropout_p,
            "focal_gamma": self.focal_gamma,
            "batch_size": self.batch_size,
            "stage1_epochs": self.stage1_epochs,
            "stage1_lr": self.stage1_lr,
            "stage2_epochs": self.stage2_epochs,
            "stage2_lr": self.stage2_lr,
            "weight_decay": self.weight_decay,
            "mc_passes": self.mc_passes,
            "ece_bins": self.ece_bins,
            "al_initial_fraction": self.al_initial_fraction,
            "al_query_fraction": self.al_query_fraction,
            "al_rounds": self.al_rounds,
        }
