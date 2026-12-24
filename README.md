# Uncertainty-Aware Bayesian ResNet-50 & Active Learning Pipeline

Production-grade Computer Vision & Data-Centric AI pipeline for clinical Diabetic Retinopathy triage on the **APTOS 2019 Blindness Detection** dataset, complete with an interactive **FastAPI Web Diagnostic UI**.

## Architecture Overview

```text
├── data/
│   ├── raw/aptos2019/               # APTOS 2019 train.csv & train_images/
│   └── ood/                         # Out-of-Distribution corrupted/unrelated test scans
├── src/
│   ├── config.py                    # Centralized paths, hyperparameters, deterministic seeds
│   ├── preprocessing.py             # Ben Graham retinal crop/lighting normalization & Datasets
│   ├── model.py                     # BayesianResNet50 (MC Dropout + 2048-d embeddings) & FocalLoss
│   ├── uncertainty.py               # T=20 MC Dropout inference, Predictive Entropy, BALD, OOD AUROC
│   ├── calibration.py               # ECE (15 bins), Reliability Diagrams, TemperatureScaler (L-BFGS)
│   ├── active_learning.py           # Two-stage training + 5-round Active Learning (BALD vs Random)
│   ├── explainability.py            # Pure-PyTorch Grad-CAM (layer4[-1]) & 2048-d UMAP projection
│   └── export_onnx.py               # ONNX opset 17 export, parity check, INT8 quantization & benchmark
├── notebooks/
│   └── 01_bayesian_resnet50_deep_dive.ipynb  # 8-section educational & experimental notebook
├── web/
│   ├── app.py                       # FastAPI inference, Grad-CAM, and ONNX benchmark API
│   └── static/                      # Interactive clinical triage web interface
├── tests/
│   └── verify_pipeline.py           # End-to-end automated verification suite
├── artifacts/                       # Checkpoints, ONNX models, figures, MLflow logs
├── requirements.txt
└── README.md
```

## Five Engineering Pillars

1. **Domain Preprocessing & Imbalance Handling**: Ben Graham circular cropping + Gaussian blur illumination normalization, stratified 70/15/15 splits, domain-safe augmentations, and inverse-frequency Multi-Class Focal Loss ($\gamma = 2.0$).
2. **Bayesian ResNet-50 (MC Dropout)**: `Dropout(p=0.25)` layers in the classification head kept active during inference ($T = 20$ stochastic forward passes) while locking `BatchNorm2d` in `eval()` mode, decomposing uncertainty into **Predictive Entropy** $H(y \mid x)$ and **BALD Mutual Information** $I(y, \theta \mid x)$.
3. **Post-Hoc Calibration & OOD Rejection**: L-BFGS `TemperatureScaler` minimizing validation NLL, 15-bin Expected Calibration Error (ECE), Reliability Diagrams, and ROC-AUC separation between In-Distribution retinal scans and OOD images.
4. **Data-Centric Active Learning**: Pool-based Active Learning starting from 15% labeled training data over 5 rounds (+10% per round), comparing BALD/Entropy Uncertainty Sampling against Random Sampling with MLflow tracking.
5. **Explainability & Edge Deployment**: Pure-PyTorch Grad-CAM on `backbone.layer4[-1]`, 2048-d UMAP latent inspection, ONNX FP32 export (`opset=17`) with `< 1e-4` parity check, and ONNX Runtime dynamic INT8 quantization benchmarking.

## Setup & Dataset Download

```bash
pip install -r requirements.txt

# Download APTOS 2019 Blindness Detection from Kaggle (requires accepted competition rules)
pip install kaggle
kaggle competitions download -c aptos2019-blindness-detection -p data/raw/
unzip data/raw/aptos2019-blindness-detection.zip -d data/raw/aptos2019/
```

Verify that `data/raw/aptos2019/train.csv` (`id_code`, `diagnosis`) and `data/raw/aptos2019/train_images/*.png` exist. Synthetic OOD images can be generated automatically into `data/ood/` via `generate_synthetic_ood_images`.

## Running the Pipeline, MLflow UI & Web App

### 1. Run End-to-End Verification Smoke Test

```bash
python tests/verify_pipeline.py
```

### 2. Launch the Interactive Web Diagnostic App

```bash
python -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser to upload fundus scans (or test built-in synthetic scans), toggle Ben Graham preprocessing, inspect MC Dropout Predictive Entropy vs. BALD uncertainty, visualize `layer4` Grad-CAM heatmaps, and run ONNX export/latency benchmarks.

### 3. Launch MLflow Tracking UI

```bash
mlflow ui --backend-store-uri artifacts/mlruns --port 5000
```

### 4. Run with Docker / Docker Compose (Web UI + MLflow)

Make sure Docker Desktop is running, then build and start both services:

```bash
docker compose up --build
```

* Web UI: [http://127.0.0.1:8000](http://127.0.0.1:8000)
* MLflow UI: [http://127.0.0.1:5000](http://127.0.0.1:5000)

To tag and push the standalone inference image to Docker Hub:

```bash
docker login
docker tag bayesian-resnet50-triage:latest <your-dockerhub-username>/bayesian-resnet50-triage:latest
docker push <your-dockerhub-username>/bayesian-resnet50-triage:latest
```

## Metrics Summary Table (Matched to MLflow Run)

Observed metrics from two-stage GPU fine-tuning on **APTOS 2019** (`3,662` scans, stratified `2,563 / 549 / 550` split, `batch_size=16`, `NVIDIA GeForce RTX 3050 Laptop GPU`):

| Metric / Benchmark | Observed Value | Notes |
| --- | --- | --- |
| Held-out Test Accuracy (`550` scans) | **79.82%** (`0.7982`) | Calibrated `BayesianResNet50` |
| Held-out Test Quadratic Weighted Kappa (QWK) | **0.8842** | Best Val QWK: `0.8802` (Stage 2 ep 12) |
| Held-out Test Macro-F1 | **0.6421** | Multi-Class Focal Loss ($\gamma = 2.0$) |
| Uncalibrated Test ECE (15 bins) | **0.0278** (`2.78%`) | Val ECE before/after L-BFGS ($\tau = 1.2677$): `0.0413 -> 0.0613` |
| OOD Detection ROC-AUC (Predictive Entropy) | **0.8590** | `549` APTOS val scans vs. `data/ood/` |
| OOD Detection ROC-AUC (BALD Epistemic) | **0.9325** | `+7.35` AUC points over total entropy |
| ONNX FP32 Numerical Parity (`opset=17`) | **`6.85e-06`** (`< 1e-4`) | Verified against PyTorch `CalibratedResNet50` |
| CPU Latency / Throughput (100 runs) | **54.3 ms (`18.4 FPS`)** PyTorch vs. **28.4 ms (`35.3 FPS`)** ONNX FP32 / **28.9 ms (`34.5 FPS`)** ONNX INT8 | ONNX INT8 size: `90.62 MB` vs. `93.62 MB` FP32 |
