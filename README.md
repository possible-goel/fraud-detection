# Fraud Detection

A credit card fraud detection pipeline: data quality gate, model training with
MLflow tracking, an automatic champion/challenger comparison, drift monitoring,
and a FastAPI service that scores transactions with the registered model.

Built on the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
dataset — 284,807 transactions of which 492 are fraudulent, a 0.172% positive
rate. That imbalance drives most of the design decisions below.

**Stack:** Python 3.11 · scikit-learn · XGBoost · MLflow · Evidently · FastAPI · Docker

---

## Quick start

```bash
git clone <repository-url> && cd "Fraud Detection"
```

Fetch the dataset (~150 MB). On Linux and macOS — needs `curl` and `unzip`:

```bash
./download_data.sh
```

On Windows, use the PowerShell version. In PowerShell, `bash` resolves to WSL
rather than Git Bash, so the shell script will not run there:

```bash
./download_data.ps1
```

Both are safe to re-run: they exit immediately if the CSV is already in place.
If Kaggle refuses the anonymous download, fetch the archive manually from the
[dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and
unzip it to `data/raw/creditcard.csv`.

Start the MLflow tracking server, train a model, then look at the run:

```bash
docker compose -f docker/docker-compose.yml up mlflow -d
docker compose -f docker/docker-compose.yml run --rm training
```

The MLflow UI is at <http://localhost:5000>. Training takes a few minutes and
logs parameters, metrics, all evaluation figures and the serialised model.

### Without Docker

```bash
pip install uv
uv sync --all-groups
```

```bash
MLFLOW_TRACKING_URI=sqlite:///mlruns/mlflow.db uv run python -m src.models.train --config configs/train_config.yaml
```

---

## Results

Champion run — XGBoost with `class_weight` balancing and an F1-optimal
threshold, measured on the held-out test split (56,746 transactions, 95 frauds):

| Metric | Value |
|---|---|
| **PR-AUC** (selection metric) | **0.8126** |
| ROC-AUC | 0.9765 |
| F1 (fraud) | 0.8293 |
| Precision (fraud) | 0.9855 |
| Recall (fraud) | 0.7158 |
| Decision threshold | 0.9907 |

Of the 95 frauds in the test set the model catches 68 and raises only one false
alarm. The remaining 27 are missed — a deliberate trade: the threshold is tuned
for F1, so it favours precision to keep the analyst queue short. Setting
`threshold.optimization_strategy` to `recall_at_precision_90` trades some of
that precision back for recall.

PR-AUC is the metric that decides which model wins. Accuracy is meaningless at
a 0.172% positive rate — always predicting "normal" scores 99.83% — and ROC-AUC
is close to saturated for the same reason.

Figures written by each run, in [artifacts/](artifacts/): confusion matrix, PR
curve, ROC curve, precision/recall against the threshold, feature importance,
and a SHAP summary.

> The checked-in `feature_importance.png` and `shap_summary.png` predate a fix
> to the feature-name ordering and carry the wrong labels. Re-run training to
> regenerate them; the metrics above are unaffected.

---

## Layout

```
.
├── src/
│   ├── data/           loader.py, quality_gate.py
│   ├── preprocessing/  cleaner.py, features.py
│   ├── models/         train.py, compare.py
│   └── evaluation/     metrics.py, plots.py, drift_detector.py
├── api/                main.py, schemas.py
├── tests/              103 tests covering every module
├── configs/            train_config.yaml
├── docker/             Dockerfile.train, Dockerfile.api, docker-compose.yml
├── notebooks/          01_eda.ipynb
└── artifacts/          figures and reports from the champion run
```

### How the pipeline fits together

1. **Quality gate** (`src/data/quality_gate.py`) checks volume, missing values,
   duplicates, negative amounts and the label distribution. Violations abort the
   run before anything is trained; softer anomalies are recorded as warnings.
2. **Cleaning and splitting** (`src/preprocessing/cleaner.py`) drops duplicates,
   coerces dtypes and produces a stratified 70/10/20 train/validation/test split.
   Stratifying matters: a plain random split can leave a fold with almost no
   frauds.
3. **Preprocessing** (`src/preprocessing/features.py`) standardises `Amount` and
   `Time` only — `V1`–`V28` are already PCA output. The scaler is fitted on the
   training split alone, so no test information leaks into training.
4. **Training** (`src/models/train.py`) fits the classifier, then picks the
   decision threshold on the **validation** split so the test score stays an
   honest estimate.
5. **Promotion** (`src/models/compare.py`) compares the run against the best
   previous run and tags it `champion` or `rejected`. A small regression is
   tolerated (`promotion.tolerance`) so a run is not rejected over noise.
6. **Serving** (`api/main.py`) loads the registered model from MLflow. The scaler
   is registered together with the classifier, so the API can feed it raw
   transaction rows.

---

## Configuration

Everything is in [configs/train_config.yaml](configs/train_config.yaml). The
options that change the outcome most:

| Key | Choices | Notes |
|---|---|---|
| `model.name` | `logistic_regression`, `random_forest`, `xgboost` | Only the matching `hyperparams` keys are read |
| `preprocessing.imbalance_strategy` | `class_weight`, `smote`, `undersample` | `class_weight` reweights the loss; the others resample the training split |
| `threshold.optimization_strategy` | `f1`, `recall_at_precision_90` | Use the second when alert volume is capped |
| `promotion.tolerance` | float | How much regression is tolerated before a run is rejected |

Commit changes to this file so every MLflow run traces back to the settings
that produced it.

---

## Commands

```bash
uv run python -m src.data.quality_gate --data data/raw/creditcard.csv
```

```bash
uv run python -m src.models.compare --experiment fraud-detection-v1 --leaderboard
```

```bash
uv run python -m src.evaluation.drift_detector --reference data/processed/reference.csv --current data/processed/current.csv --output artifacts/drift_report.html
```

The drift detector exits with code 2 when more than 20% of columns have
drifted. That is a monitoring signal, not a script failure — treat it
separately from a non-zero exit caused by an error.

### Tests and linting

```bash
uv run pytest
```

```bash
uv run pytest -m "not slow"
```

```bash
uv run black --check src/ api/ tests/ && uv run flake8 src/ api/ tests/
```

The suite runs entirely on synthetic data, so it needs neither the dataset nor
a running MLflow server. The `slow` marker covers the end-to-end test that
trains a real model against a 120,000-row synthetic dataset; it takes about a
minute.

---

## API

```bash
docker compose -f docker/docker-compose.yml --profile api up api -d
```

Swagger UI at <http://localhost:8080/docs>.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness probe; reports `degraded` if no model is loaded |
| `GET /model` | Name, version and URI of the loaded model |
| `POST /predict` | Score up to 1,000 transactions per request |

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"transactions": [{"V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38, "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10, "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62, "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47, "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25, "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07, "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02, "Amount": 149.62, "Time": 0.0}]}'
```

Every request is appended to `$LOG_DIR/predictions.jsonl` with its scores and
the model version, so production scores can be replayed through the drift
detector later.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Where to load the model from |
| `MODEL_NAME` | `fraud-detector-xgboost` | Registered model name |
| `MODEL_STAGE` | `Production` | Tried first; falls back to the latest version |
| `PREDICTION_THRESHOLD` | `0.5` | Default decision threshold |
| `API_SECRET_KEY` | unset | When set, `/predict` requires a matching `X-API-Key` header |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins |
| `LOG_DIR` | `logs` | Where the prediction log is written |

`API_SECRET_KEY` is unset by default, which leaves `/predict` open and logs a
warning at startup. Set it before exposing the service anywhere.

---

## CI

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push:

| Job | What it does |
|---|---|
| `lint` | `black --check` and `flake8` |
| `test` | Full pytest suite with coverage |
| `train` | On `main`/`develop`: quality gate, training against a local MLflow server, champion comparison |
| `build` | On `main`: pushes both images to GHCR, tagged with the commit SHA |

Only the `train` job downloads the dataset, so lint and test stay fast.

---

## Security notes

- `data/` is gitignored — raw transaction data is never committed.
- Both images run as the unprivileged `appuser` and are based on
  `python:3.11-slim`.
- Only ports 5000 and 8080 are published; the containers talk over an internal
  bridge network.
- `uv.lock` pins every transitive dependency.
- Pydantic validates every field of every request before it reaches the model.
- No credentials are hardcoded; secrets come from the environment.

---

## License

MIT — see [LICENSE](LICENSE).
