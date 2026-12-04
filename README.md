# FloodSight — Reproducible Core ML Pipeline

Satellite flood detection and prediction system with reproducible DVC pipeline, remote MLflow tracking on DagsHub, and Staging Model Registry.

---

## 1. System Overview: 2-Image Mode vs. 1-Image Mode

| Feature | Water Segmentation & Change Detection (`seg`) | Single-Image Flood Classification (`cls`) |
|---|---|---|
| **Images Required** | **2 images** (Pre-flood + Post-flood pair) | **1 image** (Single aerial/satellite snapshot) |
| **Main Model** | **U-Net (ResNet-34 backbone)** | **ResNet-18** (Deep CNN) |
| **Baseline Model** | **U-Net (MobileNetV2 backbone)** | **Logistic Regression** (Color/Water features) |
| **Task / Output** | Binary pixel mask ($H \times W$) of water coverage | Flood probability score ($0.0 - 1.0$) & label |
| **Evaluation Metrics** | Mean IoU (mIoU), Dice score, latency (ms) | Accuracy, Precision, Recall, F1-score, ROC-AUC |
| **How it Works** | Runs U-Net on both images: `flood = post_mask & ~pre_mask` filters out permanent lakes/rivers to isolate newly flooded land. | Evaluates a single photo when historical pre-flood imagery is unavailable to screen if the area is flooded. |

---

## 2. Folder Structure

```text
floodsight/
├── floodsight/                  # Core domain package
│   ├── config.py                # Central paths, thresholds, and parameter loader
│   ├── preprocess.py            # Image/mask normalization and color feature extraction
│   ├── change.py                # Before/after flood mask difference logic
│   ├── models.py                # Model builders: ResNet-34 U-Net, MobileNetV2 U-Net, ResNet-18, LogReg
│   └── tracking.py              # Explicit DagsHub MLflow setup & Model Registry (Staging)
├── pipeline/                    # Named DVC pipeline stage scripts
│   ├── ingest.py                # Stage 1: Ingest datasets from Kaggle into data/raw/
│   ├── validate.py              # Stage 2: Schema, file corruption, and range validation checks
│   ├── prepare.py               # Stage 3: Resize & deterministic 70/15/15 train/val/test splits
│   ├── _train_utils.py          # PyTorch dataset loaders & training loop
│   ├── train_seg_baseline.py    # Stage 4a: Train MobileNetV2 U-Net baseline & log to MLflow
│   ├── train_seg_unet.py        # Stage 4b: Train main ResNet-34 U-Net & register in Staging
│   ├── train_cls_baseline.py    # Stage 4c: Train Logistic Regression baseline & log to MLflow
│   ├── train_cls_resnet.py      # Stage 4d: Train main ResNet-18 classifier & register in Staging
│   └── evaluate.py              # Stage 5: Evaluate all models on held-out test split
├── data/                        # DVC-tracked raw and processed datasets (gitignored)
├── models/                      # DVC-tracked model checkpoints (gitignored)
├── metrics/                     # JSON validation and test evaluation reports
├── dvc.yaml                     # 8-stage reproducible pipeline DAG definition
├── params.yaml                  # Hyperparameters and dataset configurations
├── .env.example                 # Template for DagsHub and Kaggle credentials
├── .gitignore                   # Excludes raw data, weights, secrets, and local caches
└── requirements.txt             # Project dependencies
```

---

## 3. Setup

Python **3.10 to 3.13** is supported.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 4. Configure DagsHub & Remote MLflow

1. Link your GitHub repository to **DagsHub**.
2. Copy `.env.example` to `.env` and fill in your DagsHub credentials (never commit `.env`):

```ini
DAGSHUB_REPO_OWNER=https://dagshub.com/haziqk12211
DAGSHUB_REPO_NAME=https://dagshub.com/haziqk12211/AquaScan
MLFLOW_TRACKING_USERNAME=https://dagshub.com/abdulhannanasad/AquaScan.mlflow/
MLFLOW_TRACKING_PASSWORD=4dafc68a512450d8c21ec14c83d30cbc7caaa5ef
```

3. Initialize DVC and configure DagsHub storage as the remote:

```bash
git init
dvc init
dvc remote add -d origin https://dagshub.com/<username>/<repo>.dvc
dvc remote modify --local origin auth basic
dvc remote modify --local origin user <username>
dvc remote modify --local origin password <dagshub-token>
```

*(Credentials are stored in `.dvc/config.local`, which is ignored by `.gitignore`.)*

---

## 5. Run the Reproducible Pipeline (`dvc repro`)

View the pipeline dependency graph:

```bash
dvc dag
```

Reproduce the entire pipeline from scratch (`ingest -> validate -> prepare -> train_* -> evaluate`):

```bash
dvc repro
```

This pipeline will:
1. **`ingest`**: Automatically download `faizalkarim/flood-area-segmentation` and `kmader/satellite-images-of-hurricane-damage` into `data/raw/`.
2. **`validate`**: Verify image readability, channel counts, dimension minimums, and pixel value ranges (`metrics/validation.json`).
3. **`prepare`**: Deterministically split data 70% train / 15% val / 15% test and resize images to `256x256` in `data/processed/`.
4. **`train_seg_baseline` & `train_seg_unet`**: Train MobileNetV2 U-Net (baseline) and ResNet-34 U-Net (main), logging runs to DagsHub MLflow and registering `floodsight-unet-resnet34` in **`Staging`**.
5. **`train_cls_baseline` & `train_cls_resnet`**: Train Logistic Regression (baseline) and ResNet-18 (main), logging runs to DagsHub MLflow and registering `floodsight-resnet18-classifier` in **`Staging`**.
6. **`evaluate`**: Evaluate all 4 models on the held-out test split, run change detection sanity checks, and write `metrics/eval_summary.json`.

---

## 6. Version Data & Models with DVC

Upload data and checkpoints to DagsHub storage:

```bash
dvc push
git add dvc.yaml dvc.lock params.yaml metrics/ README.md .gitignore floodsight/ pipeline/
git commit -m "feat: complete end-to-end reproducible ML pipeline"
git push
```

On another machine or for teammates:

```bash
git clone <repo-url> && cd floodsight
pip install -r requirements.txt
dvc pull
```


---

## Phase 2: production service (API, containers, CI/CD, monitoring)

The Phase 1 pipeline is now served as a monitored, containerised service.

```bash
cp .env.example .env && docker compose up --build   # API :8000, UI :8501, Grafana :3000, Prometheus :9090
pytest                                               # 40+ tests, no GPU or network needed
ruff check .                                         # lint (same command CI runs)
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | `image` -> flood probability + water mask; or `pre` + `post` -> newly flooded vs permanent water |
| `GET /health` | model status and versions (503 until both models are loaded) |
| `GET /metrics` | Prometheus metrics (latency, errors, predictions, drift PSI, model versions) |
| `GET /drift` | drift report and retraining state |
| `POST /retrain`, `POST /reload-model` | admin (`X-Admin-Token`): trigger the retraining workflow / hot-reload models |

New in the repo: `serving/` (API), `frontend/` (Streamlit), `monitoring/` (Prometheus + Grafana),
`.github/workflows/` (CI/CD and retraining), `pipeline/make_reference.py` (new DVC stage `reference`),
`scripts/` (traffic simulator, quality gate). Models are loaded from `models/` or the MLflow registry (Staging).
Setup of GitHub, AWS and the retraining hook is in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md);
the architecture diagram is [docs/architecture.png](docs/architecture.png).
