"""Bayesian Monte Carlo Dropout inference, uncertainty decomposition, and OOD detection."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from src.model import BayesianResNet50


def compute_uncertainty_metrics(
    mc_probs: np.ndarray,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Decompose MC Dropout probability samples into Predictive Entropy and BALD.

    Args:
        mc_probs: Stochastic predictive probabilities of shape (T, N, C).
        eps: Numerical stability constant for log operations.

    Returns:
        Dictionary containing:
            - mean_probs: (N, C) posterior mean probabilities
            - std_probs: (N, C) per-class standard deviation across T passes
            - predictive_entropy: (N,) total uncertainty H(y | x)
            - expected_entropy: (N,) aleatoric uncertainty E_t[H(y | x, theta_t)]
            - bald: (N,) epistemic uncertainty I(y, theta | x) = H - E[H]
            - predictions: (N,) argmax class predictions
            - confidence: (N,) max posterior probability
    """
    if mc_probs.ndim != 3:
        raise ValueError(f"Expected mc_probs of shape (T, N, C), got {mc_probs.shape}")

    mean_probs = mc_probs.mean(axis=0)
    std_probs = mc_probs.std(axis=0)

    predictive_entropy = -np.sum(mean_probs * np.log(np.clip(mean_probs, eps, 1.0)), axis=-1)
    per_pass_entropy = -np.sum(mc_probs * np.log(np.clip(mc_probs, eps, 1.0)), axis=-1)
    expected_entropy = per_pass_entropy.mean(axis=0)
    bald = np.maximum(predictive_entropy - expected_entropy, 0.0)

    predictions = mean_probs.argmax(axis=-1)
    confidence = mean_probs.max(axis=-1)

    return {
        "mean_probs": mean_probs,
        "std_probs": std_probs,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "bald": bald,
        "predictions": predictions,
        "confidence": confidence,
    }


@torch.no_grad()
def mc_dropout_predict_batch(
    model: BayesianResNet50,
    x: torch.Tensor,
    n_passes: int = 20,
    temperature: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Run T stochastic forward passes with MC Dropout active on a single tensor batch."""
    if n_passes < 1:
        raise ValueError(f"n_passes must be >= 1, got {n_passes}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    model.enable_mc_dropout()
    all_probs = []
    for _ in range(n_passes):
        logits = model(x) / temperature
        probs = F.softmax(logits, dim=-1)
        all_probs.append(probs.detach().cpu().numpy())

    mc_probs = np.stack(all_probs, axis=0)  # (T, B, C)
    return compute_uncertainty_metrics(mc_probs)


@torch.no_grad()
def mc_dropout_predict_loader(
    model: BayesianResNet50,
    loader: DataLoader,
    device: torch.device,
    n_passes: int = 20,
    temperature: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Run T stochastic MC Dropout passes across an entire DataLoader."""
    model.to(device)
    model.enable_mc_dropout()

    batch_mc_probs = []
    labels_list = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        pass_probs = []
        for _ in range(n_passes):
            logits = model(images) / temperature
            probs = F.softmax(logits, dim=-1)
            pass_probs.append(probs.detach().cpu().numpy())
        # Stack (T, B, C)
        batch_mc_probs.append(np.stack(pass_probs, axis=0))
        labels_list.append(labels.numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels))

    mc_probs = np.concatenate(batch_mc_probs, axis=1)  # (T, N, C)
    results = compute_uncertainty_metrics(mc_probs)
    results["labels"] = np.concatenate(labels_list, axis=0)
    return results


def evaluate_ood_detection(
    model: BayesianResNet50,
    id_loader: DataLoader,
    ood_loader: DataLoader,
    device: torch.device,
    n_passes: int = 20,
    temperature: float = 1.0,
) -> Dict[str, object]:
    """Evaluate Out-of-Distribution detection using Predictive Entropy and BALD.

    Returns ROC-AUC scores and ROC curve coordinates separating ID (label 0) vs OOD (label 1).
    """
    id_res = mc_dropout_predict_loader(model, id_loader, device, n_passes=n_passes, temperature=temperature)
    ood_res = mc_dropout_predict_loader(model, ood_loader, device, n_passes=n_passes, temperature=temperature)

    y_true = np.concatenate(
        [
            np.zeros(len(id_res["predictive_entropy"]), dtype=np.int64),
            np.ones(len(ood_res["predictive_entropy"]), dtype=np.int64),
        ]
    )

    entropy_scores = np.concatenate([id_res["predictive_entropy"], ood_res["predictive_entropy"]])
    bald_scores = np.concatenate([id_res["bald"], ood_res["bald"]])

    entropy_auc = float(roc_auc_score(y_true, entropy_scores))
    bald_auc = float(roc_auc_score(y_true, bald_scores))

    ent_fpr, ent_tpr, _ = roc_curve(y_true, entropy_scores)
    bald_fpr, bald_tpr, _ = roc_curve(y_true, bald_scores)

    return {
        "entropy_auroc": entropy_auc,
        "bald_auroc": bald_auc,
        "entropy_roc": (ent_fpr, ent_tpr),
        "bald_roc": (bald_fpr, bald_tpr),
        "id_entropy": id_res["predictive_entropy"],
        "ood_entropy": ood_res["predictive_entropy"],
        "id_bald": id_res["bald"],
        "ood_bald": ood_res["bald"],
    }
