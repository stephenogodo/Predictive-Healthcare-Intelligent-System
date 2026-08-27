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

Patients are grouped into three categories by **percentile within the
current patient population**, not a fixed probability threshold — see
[Model Evaluation](#-model-evaluation) for why, and what this means for
how to read them.

* Low Risk (bottom 65% of predicted scores)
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
├── run_pipeline.py          # single entry point: train (if needed) + launch dashboard
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── orchestrate.py           # single entry point for Docker deployment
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
within the currently-displayed patient population (top 10% of scores =
High Risk, next 25% = Moderate, remaining 65% = Low), not a fixed
probability cutoff. An earlier fixed 70% threshold was never actually
reachable given this model's real output range, and silently produced
an empty "High Risk" group. See CHANGELOG for the change.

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

# ▶️ Running the Dashboard

Recommended: the single entry-point script, which trains any missing
model (skipped automatically if already present) and then launches the
dashboard:

```bash
python run_pipeline.py
```

Run `python run_pipeline.py --help` for all options (force a retrain,
serve on a different port, train only one model, etc.).

Alternatively, run the Streamlit app directly — this skips the
model-check step, so the models must already exist in `models/`:

```bash
streamlit run app/streamlit_app.py
```

Expected output:

```text
Local URL: http://localhost:8501
```

See [🐳 Docker Deployment](#-docker-deployment) below for running this
in a container instead.

---

# 🐳 Docker Deployment

The project can also run fully containerized via Docker Desktop, with a
single entry-point script (`orchestrate.py`) wrapping the underlying
`docker compose` commands.

## Prerequisites

[Docker Desktop](https://www.docker.com/products/docker-desktop/)
installed and running.

## Usage

```bash
python orchestrate.py up        # build (if needed) and start the dashboard
python orchestrate.py logs      # watch startup / follow logs
python orchestrate.py status    # show whether the container is running
python orchestrate.py down      # stop and remove the container
python orchestrate.py build     # (re)build the image without starting it
```

`up` builds the image (Docker's layer caching keeps repeat builds fast
when only application code has changed) and starts the container in
the background. The dashboard becomes available at:

```text
http://localhost:8501
```

Inside the container, the entry point is the same `run_pipeline.py`
used for native runs above — it trains any missing model, then
launches the dashboard headlessly. The container's `models/` and
`evaluation_outputs/` directories are volume-mounted back to the host,
so if a model is ever retrained inside the container (e.g. via `docker
compose run --rm phip --train --no-dashboard` from this directory),
the result persists across container restarts and is visible outside
Docker too.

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
* API deployment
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