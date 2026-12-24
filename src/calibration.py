"""Post-hoc probability calibration: Expected Calibration Error, Reliability Diagrams, and Temperature Scaling."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, object]:
    """Compute Expected Calibration Error (ECE) and Reliability Diagram bin statistics.

    Args:
        probs: Predicted class probabilities of shape (N, C).
        labels: Ground-truth integer labels of shape (N,).
        n_bins: Number of uniform confidence bins in [0, 1].

    Returns:
        Dictionary with scalar `ece`, `mce` (maximum calibration error), and per-bin arrays.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    confidences = probs.max(axis=-1)
    predictions = probs.argmax(axis=-1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lowers = bin_edges[:-1]
    bin_uppers = bin_edges[1:]

    bin_confidences = np.zeros(n_bins, dtype=np.float64)
    bin_accuracies = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    ece = 0.0
    mce = 0.0
    n_total = max(len(labels), 1)

    for idx, (lower, upper) in enumerate(zip(bin_lowers, bin_uppers)):
        if idx == 0:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences > lower) & (confidences <= upper)

        count = int(in_bin.sum())
        bin_counts[idx] = count
        if count > 0:
            avg_conf = float(confidences[in_bin].mean())
            avg_acc = float(accuracies[in_bin].mean())
            bin_confidences[idx] = avg_conf
            bin_accuracies[idx] = avg_acc
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_total) * gap
            mce = max(mce, gap)

    return {
        "ece": float(ece),
        "mce": float(mce),
        "bin_edges": bin_edges,
        "bin_centers": 0.5 * (bin_lowers + bin_uppers),
        "bin_confidences": bin_confidences,
        "bin_accuracies": bin_accuracies,
        "bin_counts": bin_counts,
    }


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling module optimizing scalar T > 0 via L-BFGS."""

    def __init__(self, init_temperature: float = 1.5) -> None:
        super().__init__()
        if init_temperature <= 0:
            raise ValueError("init_temperature must be strictly positive.")
        self.temperature = nn.Parameter(torch.ones(1) * float(init_temperature))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by the positive scalar temperature."""
        temp = torch.clamp(self.temperature, min=1e-4)
        return logits / temp

    @property
    def temperature_value(self) -> float:
        """Return the learned scalar temperature as a Python float."""
        return float(torch.clamp(self.temperature.detach(), min=1e-4).item())

    def fit(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        max_iter: int = 50,
        lr: float = 0.01,
    ) -> Dict[str, float]:
        """Optimize temperature scalar on validation logits by minimizing NLL."""
        device = val_logits.device
        self.to(device)
        val_labels = val_labels.long().to(device)

        nll_criterion = nn.CrossEntropyLoss().to(device)
        with torch.no_grad():
            before_nll = float(nll_criterion(val_logits, val_labels).item())
            before_probs = F.softmax(val_logits, dim=-1).cpu().numpy()
            before_ece = compute_ece(before_probs, val_labels.cpu().numpy())["ece"]

        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            scaled_logits = self.forward(val_logits)
            loss = nll_criterion(scaled_logits, val_labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            self.temperature.clamp_(min=1e-4)
            after_logits = self.forward(val_logits)
            after_nll = float(nll_criterion(after_logits, val_labels).item())
            after_probs = F.softmax(after_logits, dim=-1).cpu().numpy()
            after_ece = compute_ece(after_probs, val_labels.cpu().numpy())["ece"]

        return {
            "temperature": self.temperature_value,
            "nll_before": before_nll,
            "nll_after": after_nll,
            "ece_before": float(before_ece),
            "ece_after": float(after_ece),
        }


@torch.no_grad()
def collect_logits_and_labels(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect deterministic eval-mode logits and labels from a DataLoader."""
    model.eval()
    model.to(device)
    logits_list = []
    labels_list = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits_list.append(model(images).detach().cpu())
        labels_list.append(labels.detach().cpu() if isinstance(labels, torch.Tensor) else torch.tensor(labels))
    return torch.cat(logits_list, dim=0), torch.cat(labels_list, dim=0)
