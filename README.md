# kube-predict: Predictive Kubernetes Autoscaling Using Multi-Horizon Forecasting

Standard-level, 100% free-stack implementation of the PRD for Group 61 (GLA University).

## Architecture

```
Raw Trace (Alibaba MSRTQps / Synthetic)
  └─> [data] ingest, validate, audit, 5-min aggregate, classify -> Parquet + DatasetManifest.json
        └─> [features] lags, rolling stats, calendar sin/cos, train-only scaler, leakage test
              └─> [models] Baselines + LightGBM + Global TFT (Kaggle/Colab) -> forecasts.parquet
                    ├─> [decision] Pure Python policy (P90, margin, bounds, cooldown, hysteresis)
                    │     ├─> [sim] Tier A replay simulator vs Tuned HPA & Oracle
                    │     └─> [controller] Tier B kopf operator + CRD on kind (dry-run default)
                    └─> [eval] Forecast & control tables + Matplotlib plots -> reports/
```

## Quickstart (Local Free Stack)

### 1. Install Free Prerequisites
- **Python 3.10–3.12** (`winget install Python.Python.3.11`)
- **Git** (`winget install Git.Git`)
- **Docker Desktop** + **`kind`** + **`kubectl`** + **`k6`** (for Tier B Kubernetes replay)

### 2. Install Python Package
```bash
cd kube-predict
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/WSL2: source .venv/bin/activate
pip install -e ".[dev,forecast]"
```

### 3. Run End-to-End Offline Pipeline (Synthetic Trace Demo)
```bash
python -m kpredict.cli reproduce --use-synthetic
```
This generates synthetic multi-class microservice traces, runs validation/classification/aggregation, checks leakage, trains baselines (and LightGBM if installed), runs the Tier A simulator against Tuned HPA and Oracle, and writes all tables and plots to `reports/`.

### 4. Run on Real Alibaba 2021 Trace
1. Download `MSRTQps` CSV files from Alibaba `cluster-trace-microservices-v2021` into `data/raw/`.
2. Run:
   ```bash
   python -m kpredict.cli prepare-data
   python -m kpredict.cli train-baselines
   ```
3. Upload `notebooks/train_tft.ipynb` to **Kaggle** or **Google Colab** (free GPU) to train Global TFT and place the exported `forecasts.parquet` in `data/processed/forecasts.parquet`.
4. Run `python -m kpredict.cli reproduce` to regenerate all tables and figures.

### 5. Tier B: Local Kubernetes (`kind`) Dry-Run & Apply Replay
```bash
kind create cluster --config deploy/kind-config.yaml
docker build -t kpredict-demo:v0.1 demo_app/
kind load docker-image kpredict-demo:v0.1 --name kpredict
kubectl apply -f deploy/crd.yaml -f deploy/rbac.yaml -f deploy/demo-app.yaml -f deploy/sample-policy.yaml
kopf run src/kpredict/controller/operator.py --namespace default
```
Calibrate demo app capacity `c` with `k6 run loadtest/calibrate.js`, update `configs/policy.yaml`, and run time-compressed replay with `k6 run loadtest/replay.js`.
