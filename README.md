# Predictive-Healthcare-Intelligent-Program
The Predictive Healthcare Intelligence Programme aims to transform hospital operations from reactive to proactive through data science and analytics. The programme will: Predict patient readmission risks, identify high-risk patients early, forecast emergency department demand, and enable data-driven decision-making.


# 🏥 Predictive Healthcare Intelligent System

## AI-Powered Clinical Decision Support & Operational Intelligence Platform

---

# 📌 Project Overview

The **Predictive Healthcare Intelligent System** is an end-to-end Artificial Intelligence and Healthcare Analytics platform developed to support:

* 30-Day Hospital Readmission Risk Prediction
* Emergency Department (ED) Demand Forecasting
* Explainable AI (XAI) for clinician transparency
* Interactive Healthcare Intelligence Dashboards

The system integrates:

* Machine Learning
* Forecasting
* Explainable AI
* Healthcare Operational Analytics
* Interactive Business Intelligence Dashboards

into a unified clinical decision-support ecosystem.

---

# 🎯 Project Objectives

The primary objectives of the project were to:

* Predict patient readmission risk within 30 days of discharge
* Forecast Emergency Department demand over a 7-day horizon
* Improve proactive discharge planning
* Support hospital operational readiness
* Provide explainable and transparent AI predictions
* Deliver an interactive dashboard usable by non-technical healthcare stakeholders

---

# 🏥 Business Problem

Hospital readmissions significantly increase:

* healthcare operational costs
* patient care burden
* resource utilisation pressure
* emergency department congestion

Healthcare organisations require predictive and operational intelligence systems capable of:

* identifying high-risk patients early
* forecasting operational demand
* improving discharge planning
* supporting evidence-based decision-making

This project addresses those challenges using Artificial Intelligence and interactive healthcare analytics.

---

# 🧠 Core Features

## ✅ 30-Day Readmission Risk Prediction

Predicts the probability of patient readmission using machine learning models trained on healthcare operational and clinical data.

### Risk Categories

Patients are grouped into three categories by **percentile against a
fixed reference population** (the held-out test set, established once
at training time), not a fixed probability threshold and not
recomputed per call — see [Model Evaluation](#-model-evaluation) for
why, and what this means for how to read them.

* Low Risk (bottom 65% of the reference population's scores)
* Moderate Risk (next 25%)
* High Risk (top 10%)

### Model Validation Panel

The dashboard includes a live "Actual vs. Predicted" table showing the
real historical readmission rate for each risk category, for whichever
patients are currently shown after filters — so the model's actual
accuracy is checkable directly in the app, not just described in this
document. See [Model Evaluation](#-model-evaluation) for why this is
possible here (held-out evaluation data with known outcomes) and what
it currently shows.

---

## ✅ Emergency Department Demand Forecasting

Forecasts future ED demand over a 7-day horizon to support:

* staffing planning
* resource allocation
* operational preparedness
* patient flow management

---

## ✅ Explainable AI with SHAP

Integrated SHAP explainability to provide transparency into machine learning predictions.

The system identifies influential features such as:

* previous admissions
* comorbidities
* length of stay
* abnormal laboratory indicators

---

## ✅ Interactive Streamlit Dashboard

Interactive healthcare intelligence dashboard featuring:

* dynamic filtering
* KPI monitoring
* patient-level analytics
* hospital operational analytics
* forecasting visualisations
* SHAP explainability visualisations

---

# 🏗️ System Architecture

## Project Structure

```text
Predictive-Healthcare-Intelligent-Program/
│
├── app/
│   ├── streamlit_app.py
│   ├── api.py                      # FastAPI service (Swagger docs)
│   └── helper/
│       ├── prediction.py
│       ├── forecasting.py
│       ├── forecast_features.py   # shared feature logic (training + app)
│       ├── data_split.py          # shared train/test split logic (training + app)
│       ├── explainability.py
│       └── metrics.py
│
├── datasets/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/              # canonical EDA notebooks
│
├── training_models/        # training scripts
│
├── evaluation_outputs/      # metrics, plots from the last training run
│
├── docs/                   # WBS and other project documents (authored by the project's PM)
│
├── archive/                # superseded scripts/notebooks/datasets, kept for reference
│
├── main.py                  # THE single entry point: train, serve (Streamlit/FastAPI), and manage Docker
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
│
├── __init__.py              # empty; not required for imports to work (`python -m` adds cwd to sys.path regardless), kept for documentation completeness
├── requirements.txt
├── README.md
└── CHANGELOG.md
```

`mlruns/` (MLflow's local tracking store) is generated by running the
training scripts and is intentionally not committed — see `.gitignore`.

---

# 📊 Dataset Overview

**This project uses synthetically generated data, not real patient
records.** Patient demographics, admissions, diagnoses, labs, and
medications were fabricated to have realistic statistical structure for
building and testing the pipeline end-to-end — no real hospital, patient,
or clinician data is used anywhere in this repository.

The synthetic datasets contain:

* patient demographics
* admissions
* ICU stays
* laboratory records
* operational healthcare events
* discharge records
* transactional clinical data

The datasets were:

* cleaned
* aggregated
* merged
* engineered into predictive healthcare features

to create a unified machine learning dataset.

---

# ⚙️ Data Engineering Pipeline

## Data Loading

Healthcare datasets were loaded into the Python workspace using Pandas.

```python
pd.read_csv()
```

---

## Data Cleaning

The preprocessing pipeline included:

* missing value handling
* datatype correction
* duplicate removal
* invalid value correction
* feature consistency validation

---

## Transactional Data Aggregation

Transactional healthcare records were aggregated into patient-level features using:

* counts
* means
* maximum values
* operational summaries

---

## Feature Engineering

Engineered features included:

### Clinical Features

* number of comorbidities
* previous admissions
* ICU indicators
* abnormal lab counts
* length of stay

### Operational Features

* admission type
* discharge indicators
* hospital identifiers
* temporal operational features

### Forecasting Features

* lag variables
* rolling averages
* cyclical calendar encoding

---

# 🤖 Machine Learning Pipeline

## Primary Readmission Model

### XGBoost Classifier

The main prediction model used:

* XGBoost
* Scikit-learn Pipelines
* ColumnTransformer preprocessing

---

## Probability Calibration

Implemented using:

```python
CalibratedClassifierCV
```

to improve probability reliability and clinical trustworthiness.

---

## Explainable AI

SHAP (SHapley Additive Explanations) was integrated to provide:

* feature importance
* prediction transparency
* clinician interpretability

---

# 📈 Model Evaluation

## Readmission Model — Actual Results

The model is evaluated on a patient-grouped temporal hold-out (most
recent 20% of patients by their last discharge date — no patient appears
in both train and test), using ROC-AUC, precision, recall, and a
precision-constrained threshold search targeting the business requirement
of **≥80% precision at ≥15% recall**.

**Honest result: this target is not met.**

| Metric | Value |
|---|---|
| ROC-AUC | ~0.56–0.57 |
| Best precision at any usable threshold | 0.50 |
| Recall at that threshold | ~0.7% |
| Threshold search outcome | No threshold achieves ≥80% precision **and** ≥15% recall simultaneously |

An ROC-AUC this close to 0.50 means the model is only marginally better
than random at ranking patients by readmission risk with the current
feature set. This is a genuine finding about the data, not an artifact
of a bug or an unexplored fix — five independent things were tried
before reaching that conclusion:

| Investigated | Result |
|---|---|
| Threshold-search code (was silently broken — see CHANGELOG) | Fixed. Confirms the weak result rather than hiding it. |
| Reconstructed a missing `age` feature from raw birth/admission dates | No effect (0.565 vs 0.566) |
| Fixed train/test patient overlap in the split (real methodology bug) | Correct fix, kept — but no measurable change (0.567 vs 0.566) |
| Richer diagnosis/medication features engineered from the raw event tables | No effect (+0.003 average across 5 seeds, a paired comparison — within noise) |
| Hyperparameter search | Produced an inflated 0.62 that did not replicate on other splits — an overfitting artifact, not a real gain, and correctly discarded rather than reported |
| Independent 5-fold cross-validation | 0.577 — consistent with every other honest estimate above |

That convergence across independent methods and features *is* the
evidence: this dataset's recorded features do not carry strong signal
for this target, most likely because of how the synthetic data was
generated (diagnosis codes, for instance, are distributed almost
uniformly across patients — the kind of pattern consistent with
independent random assignment rather than realistic clinical
clustering). No further modeling change on this dataset is expected to
close that gap.

**What this means in practice:** the dashboard's risk scores and risk
categories are produced by a real, correctly-trained, honestly-evaluated
model, but they should not be read as clinically reliable. Given the
investigation above, the practical next step for genuinely stronger
model performance wasn't further tuning on this dataset — it was
validating the same pipeline against a dataset with known real signal.

**Dashboard risk categories are percentile-based, not absolute.** A
direct consequence of the compressed probability range above: the
dashboard's Low/Moderate/High Risk labels are assigned by percentile
(top 10% of scores = High Risk, next 25% = Moderate, remaining 65% =
Low), not a fixed probability cutoff. An earlier fixed 70% threshold
was never actually reachable given this model's real output range, and
silently produced an empty "High Risk" group. See CHANGELOG for the
change.

**Percentile boundaries were dynamic, then fixed — found while building
the API.** The first version recomputed percentiles from whichever
rows were in a given call (`pd.qcut`), which meant "High Risk" silently
meant a different score range depending on active dashboard filters —
and broke outright on a single-row prediction, since a population of
one has no percentiles to compute. Fixed by computing fixed threshold
*values* once from the held-out test set at training time
(`models/risk_category_thresholds.pkl`, regenerated on every retrain)
and applying those via `pd.cut` for every prediction call since,
whether scoring 1 patient through the API or 2,384 in the dashboard.
Category boundaries now mean the same thing everywhere.

**Dashboard train/test leakage — found and fixed.** While making the
change above, found that the live dashboard was generating predictions
against the *full* dataset (train + test combined), not the held-out
split the metrics on this page were actually evaluated on — meaning
~80% of what it displayed was the model looking at patients it had
already trained on. This produced dramatically inflated apparent
separation between risk categories (98% vs. 4.7% actual readmission
rate for High vs. Low Risk) that reflected memorization, not real
generalization. Fixed by sharing the same patient-grouped temporal
split between training and the live app (`app/helper/data_split.py`),
verified to produce a bit-for-bit identical split to the original
training logic. The dashboard now shows only genuinely held-out
patients (2,384 admission records across 728 patients, down from
8,500), and the honest separation is far more modest: **35.7% actual
readmission rate for High Risk vs. 20.6% for Low Risk (23.5% overall)**
— small but real, consistent with a model that has weak-but-nonzero
signal rather than strong discriminative power. See CHANGELOG for the
full writeup.

**Two dashboard charts were also using a near-degenerate metric.**
Hospital Analytics and Admission Type Analytics originally grouped by
`predicted_readmission` (the model's binary classification at a ~50%
probability cutoff), which — after the leakage fix above — the model
almost never crosses (1-3 patients out of 2,384). Nearly every hospital
and admission type showed a flat 0%, which looked like only a couple
of hospitals had any readmissions at all. Fixed by switching both
charts to the actual historical outcome instead; real rates now show
consistently across all 8 hospitals (18.5%–27.4%) and all 4 admission
types (23.1%–24.7%) — a broadly even spread, as expected from this
synthetic data. See CHANGELOG for details.

**That companion project is built:** [Diabetes-Readmission-Risk-Prediction](https://github.com/stephenogodo/Diabetes-Readmission-Risk-Prediction)
applies the same modeling approach to the real UCI "Diabetes 130-US
hospitals" dataset. Result: ROC-AUC 0.673, consistent with published
literature on that task (0.60–0.68) and a clear, honest contrast to
this project's ceiling — confirming the limitation here was the
synthetic data, not the pipeline.

### Healthcare Priority

Recall was intended to be prioritised to minimise the risk of missing
truly high-risk patients — see the result above for how that intent
compares to the achieved outcome.

## ED Forecasting Model — Actual Results

Evaluated on a temporal hold-out, forecasting daily ED arrivals using
only features knowable in advance (calendar features plus lagged/rolling
statistics of historical arrivals — same-day operational figures like
wait times and crowding indices are excluded, since those aren't known
ahead of the day they describe):

| Metric | Naive baseline (yesterday's value) | LightGBM model |
|---|---|---|
| MAE | 1.90 | 1.39 |
| RMSE | 2.42 | 1.74 |

The model improves on the naive baseline by **~28% RMSE reduction** — a
real, modest, defensible result using only forward-knowable inputs.

---

# 📦 MLflow Experiment Tracking

MLflow is used for:

* experiment tracking
* parameter logging
* metric logging
* model artifact management

`mlruns/` is generated locally by running the training scripts and is not
committed to the repository — re-run `python -m training_models.train_readmission_model`
or `python -m training_models.train_ed_forecast` to regenerate it.

---

# 🖥️ Streamlit Dashboard

The interactive dashboard includes:

---

## 🏥 Readmission Dashboard

Features:

* patient-level risk scores
* KPI monitoring
* risk distribution analytics
* hospital comparison charts
* admission-type analytics

---

## 🚑 ED Forecasting Dashboard

Displays:

* 7-day demand forecasts, generated recursively from real recent arrivals history and calendar features (each day's prediction feeds the next day's forecast)
* operational trend charts
* forecasting tables

---

## 🧠 SHAP Explainability Dashboard

Displays:

* SHAP feature importance
* explainable AI visualisations
* clinician interpretability insights

---

# 🔎 Dynamic Filtering

The dashboard supports real-time filtering by:

* hospital
* admission type
* risk category
* patient ID

All tables and charts update dynamically.

---

# 📋 Functional Requirement Fulfilment

The functional requirements (FR-22–FR-28) and the WBS (`docs/WBS1.docx`)
were authored by the project's PM as part of a small cross-functional
team (PM, Assistant PM, and this repo's author as data scientist). The
table below reflects the data science and engineering deliverables in
*this* repository — the models, pipeline, and dashboard — which were
solely built by this repo's author.

| Requirement | Status                              |
| ----------- | ----------------------------------- |
| FR-22       | ✅ Patient-level risk dashboard      |
| FR-23       | ✅ ED forecasting dashboard          |
| FR-24       | ✅ KPI operational analytics         |
| FR-25       | ✅ Non-technical dashboard usability |
| FR-26       | ✅ PM review and sign-off ready      |
| FR-27       | ✅ Stakeholder demo workflow         |
| FR-28       | ✅ Stakeholder presentation ready    |

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/stephenogodo/Predictive-Healthcare-Intelligent-Program.git
```

---

## Navigate to Project

```bash
cd Predictive-Healthcare-Intelligent-Program
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

`main.py` is the single entry point for the entire project — the only
script meant to be run directly, whether that's training, serving via
Streamlit or FastAPI, or managing the Docker deployment. It's also
literally what runs *inside* the Docker container (the Dockerfile's
`ENTRYPOINT`) — there's no separate in-container script.

```bash
python main.py
```

Trains any missing model, then prompts interactively for how to serve
it — locally or via Docker, as the Streamlit dashboard or a FastAPI
REST service. To skip the prompts (e.g. for scripting), pass them as
flags instead:

```bash
python main.py --where local --expose streamlit
python main.py --where docker --expose fastapi
```

Run `python main.py --help` for all options, including `--train`,
`--port`, `--no-serve`, `--readmission-only`, and `--ed-only`.

## Docker management

`--where docker` builds and starts the chosen service, but the same
Docker management commands are also available directly, without going
through the train/serve prompts:

```bash
python main.py docker up                # build (if needed) and start BOTH services
python main.py docker up streamlit       # start only the Streamlit dashboard
python main.py docker up fastapi         # start only the FastAPI service
python main.py docker logs               # watch startup / follow logs (add streamlit/fastapi to filter)
python main.py docker status             # show what's running
python main.py docker down               # stop and remove all containers
python main.py docker build              # (re)build the image without starting anything
```

## Prerequisites for Docker

[Docker Desktop](https://www.docker.com/products/docker-desktop/)
installed and running.

## Running the apps directly

Skipping `main.py` entirely and running an app directly is also
possible — this skips the model-check step, so the models must already
exist in `models/`:

```bash
streamlit run app/streamlit_app.py
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

---

# 🐳 Docker Deployment

Two services share one image, built from the same `Dockerfile`: `phip`
(the Streamlit dashboard) and `phip-api` (the FastAPI service). See
[Docker management](#docker-management) above for the commands.

`up` builds the image (Docker's layer caching keeps repeat builds fast
when only application code has changed) and starts the chosen
service(s) in the background:

```text
Streamlit:  http://localhost:8501
FastAPI:    http://localhost:8000/docs
```

Each service's `docker-compose.yml` entry explicitly passes `--where
local` — from inside a container, "local vs Docker" isn't a meaningful
question, since a container is just a Python process in some
filesystem. "Docker" as a concept only exists on the host side, in
`main.py`'s `docker` subcommand, which is what actually builds and
starts these containers in the first place.

The container's `models/` and `evaluation_outputs/` directories are
volume-mounted back to the host, so if a model is ever retrained
inside the container (e.g. via `docker compose run --rm phip --where
local --expose streamlit --train --no-serve` from this directory), the
result persists across container restarts and is visible outside
Docker too.

---

# 🔌 API Deployment

A FastAPI REST service (`app/api.py`) exposes the readmission model
with automatic Swagger UI documentation, as an alternative to the
Streamlit dashboard. It reuses the exact same prediction logic the
dashboard uses (`app/helper/prediction.py`) — not a separate
reimplementation, so the two can never silently drift apart on how a
prediction is computed.

## Running it

```bash
python main.py --where local --expose fastapi      # local
python main.py --where docker --expose fastapi      # Docker
python main.py docker up fastapi                     # Docker, direct management command
```

Or interactively via `python main.py`, choosing FastAPI when prompted.

## Endpoints

Swagger UI (interactive docs, try-it-out included): `/docs`. Also
available: ReDoc at `/redoc`, raw OpenAPI schema at `/openapi.json`.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health check |
| `/model-info` | GET | Model type, expected feature count, held-out ROC-AUC, and the same limitations note below |
| `/predict` | POST | Predict 30-day readmission risk for one admission encounter (72 fields — see Swagger UI for the full typed schema with real examples) |

## A note on what `/predict` actually needs

The 72 fields `/predict` expects are the same pre-engineered clinical
and operational features the model was trained on (as they appear in
`datasets/processed/read_ml.csv`), not raw unprocessed EHR data.
Turning raw EHR records into these features is a separate, not-yet-built
pipeline — see Future Enhancements → real-time EHR integration.

## The model's real accuracy is in every response, not just the docs

Every `/predict` response includes a `model_limitations` field
repeating the model's actual held-out ROC-AUC (~0.56-0.57) and what
`risk_category` does and doesn't mean — the same honest disclosure from
[Model Evaluation](#-model-evaluation), placed where a caller can't
miss it even if they skip `/model-info`. This is a demonstration of a
deployment pattern, not a validated clinical decision support tool.

---

# 🔁 Reproducing the Models

The trained models in `models/` were produced by these scripts, run from
the repository root:

```bash
python -m training_models.train_readmission_model
python -m training_models.train_ed_forecast
```

Each run writes evaluation artifacts to `evaluation_outputs/`, saves the
model + feature schema `.pkl` files to `models/`, and logs the run to a
local MLflow store under `mlruns/` (not committed — see `.gitignore`).

---

# 📌 Technologies Used

## Programming & Data Science

* Python
* Pandas
* NumPy

---

## Machine Learning

* Scikit-learn
* XGBoost
* SHAP

---

## Dashboard & Visualisation

* Streamlit
* Plotly
* Matplotlib
* Seaborn

---

## Experiment Tracking

* MLflow

---

# 📈 Business & Clinical Impact

The system demonstrates significant operational value by supporting:

* proactive discharge planning
* high-risk patient identification
* healthcare operational readiness
* resource optimisation
* explainable AI decision support
* data-driven healthcare intelligence

---

# ⚠️ Project Limitations

Several limitations were identified — stated plainly rather than
softened, since a couple of these are significant:

* **Readmission model does not meet its precision/recall target, and
  this appears to be a genuine ceiling, not an unexplored fix.**
  ROC-AUC is ~0.56–0.57 (only marginally better than random), and no
  decision threshold achieves the ≥80% precision / ≥15% recall business
  requirement simultaneously. Five separate things were tried to
  improve this — a missing `age` feature, a train/test patient-overlap
  fix, richer diagnosis/medication features from the raw event tables,
  hyperparameter search, and independent cross-validation — and all
  converge on the same result. See [Model Evaluation](#-model-evaluation)
  for the full investigation and numbers.
* **Synthetic data.** All patient, admission, and clinical records are
  synthetically generated for this project — no real patient data is
  used. This is the most likely root cause of the weak readmission
  signal above: diagnosis codes, for instance, are distributed almost
  uniformly across patients rather than clustering the way a real
  clinical population would, consistent with largely independent random
  assignment in the data generation process.
* Lack of real-time EHR integration
* Limited socioeconomic variables
* Prototype-scale deployment architecture

Given the investigation above, further tuning on this dataset isn't
expected to close the gap — the more promising direction is validating
this same pipeline against a dataset with known real signal (see Future
Enhancements).

---

# 🔮 Future Enhancements

Potential future improvements include:

* ~~validate this pipeline against a well-established public healthcare
  dataset with known real signal~~ — **done**, see
  [Diabetes-Readmission-Risk-Prediction](https://github.com/stephenogodo/Diabetes-Readmission-Risk-Prediction)
  above
* cloud deployment (AWS/Azure/GCP)
* real-time EHR integration
* patient-specific SHAP explanations
* clinician intervention recommendation engine
* ~~Docker containerisation~~ — **done**, see
  [🐳 Docker Deployment](#-docker-deployment) above
* ~~API deployment~~ — **done**, see
  [🔌 API Deployment](#-api-deployment) above
* advanced time-series forecasting
* enterprise authentication

---

# 👨‍💻 Author

### Stephen Ogodo

Focus Areas:

* Healthcare AI
* Predictive Analytics
* Explainable AI
* Operational Intelligence
* Clinical Decision Support Systems

---

# 📜 License

This project is intended for academic and research purposes.

---

# ⭐ Acknowledgements

Special acknowledgement to:

* healthcare data science methodologies
* Scikit-learn community
* XGBoost developers
* SHAP explainability framework
* Streamlit open-source ecosystem

for enabling rapid development of explainable healthcare AI systems.

