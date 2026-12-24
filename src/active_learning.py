"""Two-stage training utilities and pool-based Active Learning benchmark with MLflow logging."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset, Subset

from src.calibration import compute_ece
from src.config import ProjectConfig, seed_everything
from src.model import BayesianResNet50, FocalLoss
from src.uncertainty import mc_dropout_predict_loader

try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None  # type: ignore


def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    ece_bins: int = 15,
) -> Dict[str, float]:
    """Compute Accuracy, Macro-F1, Quadratic Weighted Kappa (QWK), and ECE."""
    preds = probs.argmax(axis=-1)
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(labels, preds, weights="quadratic"))
    if np.isnan(qwk):
        qwk = 0.0
    ece = compute_ece(probs, labels, n_bins=ece_bins)["ece"]
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "qwk": qwk,
        "ece": float(ece),
    }


def train_one_epoch(
    model: BayesianResNet50,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train the model for one epoch and return mean training loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.long().to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_model(
    model: BayesianResNet50,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    ece_bins: int = 15,
) -> Dict[str, object]:
    """Evaluate model in deterministic eval mode and return loss, metrics, probs, and labels."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    probs_list = []
    labels_list = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.long().to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        probs = F.softmax(logits, dim=-1)
        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        probs_list.append(probs.detach().cpu().numpy())
        labels_list.append(targets.detach().cpu().numpy())

    probs_arr = np.concatenate(probs_list, axis=0)
    labels_arr = np.concatenate(labels_list, axis=0)
    metrics = compute_classification_metrics(probs_arr, labels_arr, ece_bins=ece_bins)
    metrics["loss"] = running_loss / max(total_samples, 1)
    return {
        "metrics": metrics,
        "probs": probs_arr,
        "labels": labels_arr,
    }


def train_two_stage(
    model: BayesianResNet50,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    stage1_epochs: int = 5,
    stage1_lr: float = 1e-3,
    stage2_epochs: int = 15,
    stage2_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    checkpoint_path: Optional[Path] = None,
    ece_bins: int = 15,
) -> Dict[str, List[float]]:
    """Run Stage-1 (frozen backbone) + Stage-2 (unfrozen layer3/layer4/fc) training."""
    model.to(device)
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
        "val_qwk": [],
        "val_ece": [],
        "stage": [],
    }
    best_qwk = -float("inf")

    # Stage 1: Train classifier head only
    model.freeze_backbone()
    opt1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=stage1_lr,
        weight_decay=weight_decay,
    )
    for ep in range(stage1_epochs):
        tr_loss = train_one_epoch(model, train_loader, criterion, opt1, device)
        val_out = evaluate_model(model, val_loader, criterion, device, ece_bins=ece_bins)
        m = val_out["metrics"]
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(float(m["loss"]))
        history["val_macro_f1"].append(float(m["macro_f1"]))
        history["val_qwk"].append(float(m["qwk"]))
        history["val_ece"].append(float(m["ece"]))
        history["stage"].append(1)

        saved_tag = ""
        if checkpoint_path is not None and float(m["qwk"]) >= best_qwk:
            best_qwk = float(m["qwk"])
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            saved_tag = " [saved best]"
        print(
            f"[Stage 1 {ep + 1}/{stage1_epochs}] train_loss={tr_loss:.4f} "
            f"val_loss={m['loss']:.4f} val_f1={m['macro_f1']:.4f} val_qwk={m['qwk']:.4f}{saved_tag}",
            flush=True,
        )

    # Stage 2: Unfreeze layer3, layer4, and fc with CosineAnnealingLR
    if stage2_epochs > 0:
        model.unfreeze_top_blocks()
        opt2 = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=stage2_lr,
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_epochs)
        for ep in range(stage2_epochs):
            tr_loss = train_one_epoch(model, train_loader, criterion, opt2, device)
            scheduler.step()
            val_out = evaluate_model(model, val_loader, criterion, device, ece_bins=ece_bins)
            m = val_out["metrics"]
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(float(m["loss"]))
            history["val_macro_f1"].append(float(m["macro_f1"]))
            history["val_qwk"].append(float(m["qwk"]))
            history["val_ece"].append(float(m["ece"]))
            history["stage"].append(2)

            saved_tag = ""
            if checkpoint_path is not None and float(m["qwk"]) >= best_qwk:
                best_qwk = float(m["qwk"])
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), checkpoint_path)
                saved_tag = " [saved best]"
            print(
                f"[Stage 2 {ep + 1}/{stage2_epochs}] train_loss={tr_loss:.4f} "
                f"val_loss={m['loss']:.4f} val_f1={m['macro_f1']:.4f} val_qwk={m['qwk']:.4f}{saved_tag}",
                flush=True,
            )

    return history


def _configure_mlflow(config: ProjectConfig, experiment_name: str) -> bool:
    """Configure local MLflow tracking if mlflow is available."""
    if mlflow is None:
        return False
    config.mlflow_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = config.mlflow_dir.resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return True


def run_active_learning_benchmark(
    train_dataset: Dataset,
    val_loader: DataLoader,
    config: ProjectConfig,
    device: torch.device,
    model_factory: Optional[Callable[[], BayesianResNet50]] = None,
    class_weights: Optional[torch.Tensor] = None,
    acquisition: str = "bald",
    log_to_mlflow: bool = True,
) -> Dict[str, List[Dict[str, float]]]:
    """Simulate pool-based Active Learning: Uncertainty Sampling (BALD/Entropy) vs Random Sampling.

    Starts with `config.al_initial_fraction` (15%) labeled training pool and runs
    `config.al_rounds` (5) rounds, querying `config.al_query_fraction` (10%) of the
    total pool per round. Logs Macro-F1, QWK, Accuracy, and ECE at every round to MLflow.
    """
    if acquisition not in {"bald", "entropy"}:
        raise ValueError(f"acquisition must be 'bald' or 'entropy', got {acquisition}")

    seed_everything(config.seed)
    n_pool = len(train_dataset)
    if n_pool < 10:
        raise ValueError(f"Training pool too small for Active Learning benchmark: {n_pool}")

    if model_factory is None:
        def model_factory() -> BayesianResNet50:
            return BayesianResNet50(
                num_classes=config.num_classes,
                dropout_p=config.dropout_p,
                pretrained=True,
            )

    criterion = FocalLoss(alpha=class_weights, gamma=config.focal_gamma)
    rng = np.random.default_rng(config.seed)
    all_indices = np.arange(n_pool)
    rng.shuffle(all_indices)

    initial_count = max(config.num_classes, int(round(config.al_initial_fraction * n_pool)))
    query_count = max(1, int(round(config.al_query_fraction * n_pool)))
    initial_labeled = all_indices[:initial_count].tolist()
    initial_unlabeled = all_indices[initial_count:].tolist()

    mlflow_ready = log_to_mlflow and _configure_mlflow(config, "Bayesian-ResNet50-Active-Learning")
    results: Dict[str, List[Dict[str, float]]] = {"uncertainty": [], "random": []}

    strategies: List[Tuple[str, str]] = [
        ("uncertainty", acquisition),
        ("random", "random"),
    ]

    for strategy_key, strategy_mode in strategies:
        labeled_indices = list(initial_labeled)
        unlabeled_indices = list(initial_unlabeled)
        strategy_rng = np.random.default_rng(config.seed + (1 if strategy_key == "random" else 0))

        run_ctx = (
            mlflow.start_run(run_name=f"al_{strategy_mode}")
            if mlflow_ready
            else nullcontext()
        )
        with run_ctx:
            if mlflow_ready:
                mlflow.log_params(
                    {
                        **config.to_dict(),
                        "strategy": strategy_mode,
                        "pool_size": n_pool,
                    }
                )

            for round_idx in range(config.al_rounds + 1):
                subset = Subset(train_dataset, labeled_indices)
                round_loader = DataLoader(
                    subset,
                    batch_size=min(config.batch_size, len(subset)),
                    shuffle=True,
                    num_workers=config.num_workers,
                )

                model = model_factory().to(device)
                model.unfreeze_top_blocks()
                optimizer = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=config.stage2_lr,
                    weight_decay=config.weight_decay,
                )

                for _ in range(config.al_epochs_per_round):
                    train_one_epoch(model, round_loader, criterion, optimizer, device)

                val_out = evaluate_model(
                    model, val_loader, criterion, device, ece_bins=config.ece_bins
                )
                metrics = dict(val_out["metrics"])
                budget_pct = 100.0 * len(labeled_indices) / n_pool
                round_record = {
                    "round": float(round_idx),
                    "labeled_count": float(len(labeled_indices)),
                    "budget_pct": float(budget_pct),
                    "accuracy": float(metrics["accuracy"]),
                    "macro_f1": float(metrics["macro_f1"]),
                    "qwk": float(metrics["qwk"]),
                    "ece": float(metrics["ece"]),
                }
                results[strategy_key].append(round_record)

                if mlflow_ready:
                    mlflow.log_metrics(
                        {
                            "budget_pct": budget_pct,
                            "accuracy": round_record["accuracy"],
                            "macro_f1": round_record["macro_f1"],
                            "qwk": round_record["qwk"],
                            "ece": round_record["ece"],
                        },
                        step=round_idx,
                    )

                if round_idx == config.al_rounds or len(unlabeled_indices) == 0:
                    break

                take_k = min(query_count, len(unlabeled_indices))
                if strategy_mode == "random":
                    chosen_positions = strategy_rng.choice(
                        len(unlabeled_indices), size=take_k, replace=False
                    )
                else:
                    unlabeled_subset = Subset(train_dataset, unlabeled_indices)
                    unlabeled_loader = DataLoader(
                        unlabeled_subset,
                        batch_size=config.batch_size,
                        shuffle=False,
                        num_workers=config.num_workers,
                    )
                    unc_res = mc_dropout_predict_loader(
                        model,
                        unlabeled_loader,
                        device,
                        n_passes=config.mc_passes,
                    )
                    scores = (
                        unc_res["bald"]
                        if strategy_mode == "bald"
                        else unc_res["predictive_entropy"]
                    )
                    chosen_positions = np.argsort(scores)[-take_k:]

                chosen_set = set(int(pos) for pos in chosen_positions)
                newly_labeled = [unlabeled_indices[pos] for pos in sorted(chosen_set)]
                labeled_indices.extend(newly_labeled)
                unlabeled_indices = [
                    idx for pos, idx in enumerate(unlabeled_indices) if pos not in chosen_set
                ]

    return results
