"""End-to-end two-stage fine-tuning script for Bayesian ResNet-50 on APTOS 2019."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

try:
    import onnx as _onnx  # noqa: F401  # Load onnx before torch CUDA DLLs on Windows
except ImportError:
    pass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.active_learning import evaluate_model, train_two_stage
from src.calibration import TemperatureScaler, collect_logits_and_labels
from src.config import ProjectConfig, get_device, seed_everything
from src.export_onnx import (
    benchmark_inference,
    export_calibrated_onnx,
    quantize_onnx_int8,
    verify_onnx_parity,
)
from src.model import BayesianResNet50, FocalLoss
from src.preprocessing import (
    RetinalFundusDataset,
    build_transforms,
    compute_inverse_class_weights,
    create_stratified_splits,
    generate_synthetic_fundus_image,
    generate_synthetic_ood_images,
    load_aptos_dataframe,
)
from src.uncertainty import evaluate_ood_detection, mc_dropout_predict_loader

try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None  # type: ignore


def _build_synthetic_dataset(config: ProjectConfig) -> tuple[pd.DataFrame, Path]:
    """Create a balanced-enough synthetic retinal dataset when --demo is passed."""
    demo_dir = config.artifacts_dir / "synthetic_demo_images"
    demo_dir.mkdir(parents=True, exist_ok=True)
    grade_counts = {0: 60, 1: 20, 2: 40, 3: 15, 4: 15}
    records = []
    idx = 0
    for grade, count in grade_counts.items():
        for _ in range(count):
            code_id = f"demo_{idx:04d}"
            img_path = demo_dir / f"{code_id}.png"
            if not img_path.exists():
                arr = generate_synthetic_fundus_image(
                    grade=grade, image_size=256, seed=config.seed + idx
                )
                Image.fromarray(arr).save(img_path)
            records.append({"id_code": code_id, "diagnosis": grade})
            idx += 1
    return pd.DataFrame(records), demo_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Bayesian ResNet-50 on APTOS 2019.")
    parser.add_argument("--stage1-epochs", type=int, default=None, help="Override Stage-1 frozen epochs.")
    parser.add_argument("--stage2-epochs", type=int, default=None, help="Override Stage-2 fine-tune epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override mini-batch size.")
    parser.add_argument("--mc-passes", type=int, default=None, help="Override MC Dropout passes.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet-1K V2 backbone weights.")
    parser.add_argument("--demo", action="store_true", help="Train on synthetic fundus images if APTOS 2019 is absent.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate/export saved checkpoint.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ProjectConfig()
    config.ensure_directories()
    seed_everything(config.seed)
    device = get_device()

    if args.stage1_epochs is not None:
        config.stage1_epochs = args.stage1_epochs
    if args.stage2_epochs is not None:
        config.stage2_epochs = args.stage2_epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.mc_passes is not None:
        config.mc_passes = args.mc_passes

    if args.demo:
        df, images_dir = _build_synthetic_dataset(config)
        print(f"[DEMO] Using {len(df)} synthetic retinal images in {images_dir}")
    else:
        df = load_aptos_dataframe(config)
        images_dir = config.aptos_images_dir
        print(f"Loaded APTOS 2019: {len(df)} rows from {config.aptos_csv}")

    ood_paths = generate_synthetic_ood_images(
        config.ood_dir, count=config.ood_sample_count, seed=config.seed
    )

    train_df, val_df, test_df = create_stratified_splits(
        df,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        seed=config.seed,
    )
    print(f"Splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    transforms_dict = build_transforms(
        image_size=config.image_size,
        sigma_x=config.ben_graham_sigma,
        mean=config.imagenet_mean,
        std=config.imagenet_std,
    )
    train_ds = RetinalFundusDataset(df=train_df, images_dir=images_dir, transform=transforms_dict["train"])
    val_ds = RetinalFundusDataset(df=val_df, images_dir=images_dir, transform=transforms_dict["eval"])
    test_ds = RetinalFundusDataset(df=test_df, images_dir=images_dir, transform=transforms_dict["eval"])
    ood_ds = RetinalFundusDataset(image_paths=ood_paths[: max(len(val_ds), 30)], transform=transforms_dict["eval"])

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    ood_loader = DataLoader(ood_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    model = BayesianResNet50(
        num_classes=config.num_classes,
        dropout_p=config.dropout_p,
        pretrained=not args.no_pretrained,
    ).to(device)

    class_weights = compute_inverse_class_weights(train_df["diagnosis"].values, num_classes=config.num_classes)
    criterion = FocalLoss(alpha=class_weights, gamma=config.focal_gamma)

    mlflow_ready = mlflow is not None
    if mlflow_ready:
        mlflow.set_tracking_uri(config.mlflow_dir.resolve().as_uri())
        mlflow.set_experiment("Bayesian-ResNet50-Finetuning")

    run_ctx = mlflow.start_run(run_name="two_stage_finetune" + ("_demo" if args.demo else "")) if mlflow_ready else nullcontext()
    with run_ctx:
        if mlflow_ready:
            mlflow.log_params({**config.to_dict(), "device": str(device), "demo_mode": args.demo})

        if args.eval_only:
            if not config.checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found for --eval-only: {config.checkpoint_path}")
            history = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_qwk": []}
            print(f"Skipping training; evaluating saved checkpoint {config.checkpoint_path} on {device}...")
        else:
            print(f"Training on {device}: Stage 1 ({config.stage1_epochs} ep) + Stage 2 ({config.stage2_epochs} ep)...")
            history = train_two_stage(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                stage1_epochs=config.stage1_epochs,
                stage1_lr=config.stage1_lr,
                stage2_epochs=config.stage2_epochs,
                stage2_lr=config.stage2_lr,
                weight_decay=config.weight_decay,
                checkpoint_path=config.checkpoint_path,
                ece_bins=config.ece_bins,
            )

        # Reload best checkpoint saved by QWK
        if config.checkpoint_path.exists():
            model.load_state_dict(torch.load(config.checkpoint_path, map_location=device, weights_only=True))

        # Post-hoc Temperature Scaling on validation logits
        val_logits, val_labels = collect_logits_and_labels(model, val_loader, device)
        scaler = TemperatureScaler(init_temperature=1.5)
        cal_stats = scaler.fit(val_logits, val_labels)
        cal_path = config.artifacts_dir / "calibration.json"
        cal_path.write_text(json.dumps(cal_stats, indent=2), encoding="utf-8")
        print(f"Calibration -> tau={cal_stats['temperature']:.4f}, ECE {cal_stats['ece_before']:.4f} -> {cal_stats['ece_after']:.4f}")

        # Evaluate on test set + MC Dropout + OOD AUROC
        test_out = evaluate_model(model, test_loader, criterion, device, ece_bins=config.ece_bins)
        mc_test = mc_dropout_predict_loader(
            model, test_loader, device, n_passes=config.mc_passes, temperature=cal_stats["temperature"]
        )
        ood_res = evaluate_ood_detection(
            model, val_loader, ood_loader, device, n_passes=config.mc_passes, temperature=cal_stats["temperature"]
        )

        # Export calibrated ONNX + INT8 + CPU latency/FPS benchmark
        fp32_path = export_calibrated_onnx(
            model,
            config.onnx_fp32_path,
            temperature=cal_stats["temperature"],
            opset_version=config.onnx_opset,
            image_size=config.image_size,
        )
        max_diff, parity_ok = verify_onnx_parity(model, fp32_path, temperature=cal_stats["temperature"])
        int8_path = quantize_onnx_int8(fp32_path, config.onnx_int8_path)
        bench = benchmark_inference(
            model,
            fp32_onnx_path=fp32_path,
            int8_onnx_path=int8_path,
            temperature=cal_stats["temperature"],
            runs=config.benchmark_runs,
            image_size=config.image_size,
        )
        model.to(device)

        metrics = {
            "test_accuracy": float(test_out["metrics"]["accuracy"]),
            "test_macro_f1": float(test_out["metrics"]["macro_f1"]),
            "test_qwk": float(test_out["metrics"]["qwk"]),
            "test_ece_uncalibrated": float(test_out["metrics"]["ece"]),
            "val_ece_before": float(cal_stats["ece_before"]),
            "val_ece_after": float(cal_stats["ece_after"]),
            "temperature": float(cal_stats["temperature"]),
            "ood_entropy_auroc": float(ood_res["entropy_auroc"]),
            "ood_bald_auroc": float(ood_res["bald_auroc"]),
            "mc_mean_predictive_entropy": float(np.mean(mc_test["predictive_entropy"])),
            "mc_mean_bald": float(np.mean(mc_test["bald"])),
            "onnx_parity_max_diff": float(max_diff),
            "pytorch_cpu_ms": float(bench["pytorch_cpu"]["avg_ms"]),
            "pytorch_cpu_fps": float(bench["pytorch_cpu"]["fps"]),
            "onnx_fp32_ms": float(bench["onnx_fp32"]["avg_ms"]),
            "onnx_fp32_fps": float(bench["onnx_fp32"]["fps"]),
            "onnx_fp32_size_mb": float(bench["onnx_fp32"]["size_mb"]),
            "onnx_int8_ms": float(bench["onnx_int8"]["avg_ms"]),
            "onnx_int8_fps": float(bench["onnx_int8"]["fps"]),
            "onnx_int8_size_mb": float(bench["onnx_int8"]["size_mb"]),
        }
        if mlflow_ready:
            mlflow.log_metrics(metrics)
            for ep_idx, (tr_l, val_l, f1, qwk) in enumerate(
                zip(history["train_loss"], history["val_loss"], history["val_macro_f1"], history["val_qwk"])
            ):
                mlflow.log_metrics(
                    {"train_loss": tr_l, "val_loss": val_l, "val_macro_f1": f1, "val_qwk": qwk},
                    step=ep_idx,
                )
            for art_path in (
                config.checkpoint_path,
                cal_path,
                fp32_path,
                int8_path,
            ):
                if art_path.exists():
                    mlflow.log_artifact(str(art_path), artifact_path="model_artifacts")

        print("Training & Evaluation Summary:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}" if k != "onnx_parity_max_diff" else f"  {k}: {v:.2e} (ok={parity_ok})")
        print(f"Saved checkpoint: {config.checkpoint_path}")


if __name__ == "__main__":
    main()
