"""
FastAPI service exposing the PHIP readmission risk model as a REST API,
with automatic Swagger UI (/docs) and ReDoc (/redoc) documentation.

Reuses the exact same prediction logic as the Streamlit dashboard
(app/helper/prediction.py) -- this is not a separate reimplementation,
so the API and the dashboard can never silently drift apart on how a
prediction is computed.

Run directly:
    uvicorn app.api:app --host 0.0.0.0 --port 8000

Or via the project's entry point -- see main.py (--where local --expose
fastapi) and README.md -> API Deployment.
"""

from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.helper.prediction import generate_readmission_predictions, expected_features

# ============================================================
# HONEST MODEL LIMITATIONS -- surfaced in the API itself, not just docs
# ============================================================
# See README.md (Model Evaluation) and CHANGELOG.md for the full
# investigation. This model's ROC-AUC is ~0.56-0.57 on held-out data --
# only marginally better than random -- traced to the underlying
# synthetic dataset's diagnosis codes being close to randomly assigned,
# not a pipeline defect. Risk categories are percentile-based (relative
# ranking within a population), not an absolute clinical risk level.
MODEL_LIMITATIONS_NOTE = (
    "This model's ROC-AUC on held-out data is approximately 0.56-0.57 "
    "(only marginally better than random), traced to weak underlying "
    "signal in this synthetic training dataset -- see the project "
    "README (Model Evaluation) and CHANGELOG for the full investigation. "
    "risk_category is a PERCENTILE-based relative ranking within a "
    "population, not an absolute clinical risk level. This API is a "
    "demonstration of a deployment pattern, not a validated clinical "
    "decision support tool."
)

app = FastAPI(
    title="PHIP Readmission Risk API",
    description=(
        "REST API for the Predictive Healthcare Intelligent System's "
        "30-day readmission risk model. See /model-info for the "
        "model's documented accuracy and limitations before using "
        "these predictions for anything.\n\n"
        f"**{MODEL_LIMITATIONS_NOTE}**"
    ),
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


# ============================================================
# REQUEST SCHEMA
# ============================================================
# Mirrors models/readmission_features.pkl exactly -- the 72 features
# the trained model expects. These are pre-engineered clinical/
# operational features (as they appear in datasets/processed/read_ml.csv),
# not raw unprocessed EHR data -- turning raw EHR input into these
# features is a separate, not-yet-built pipeline (see README -> Future
# Enhancements -> real-time EHR integration).

class PatientEncounter(BaseModel):
    length_of_stay_days: float = Field(..., description="Length of stay in days", examples=[1.0])
    admission_type: str = Field(..., description="One of: Elective, Emergency, Urgent, Observation", examples=["Emergency"])
    admission_source: str = Field(..., description="How the patient was admitted", examples=["Emergency Department"])
    hospital: str = Field(..., description="Admitting hospital", examples=["MHN Roxbury Community"])
    ward: str = Field(..., description="Ward/department", examples=["Surgery"])
    primary_diagnosis_icd: str = Field(..., description="Primary diagnosis ICD-10 code", examples=["J18.9"])
    primary_diagnosis_desc: str = Field(..., description="Primary diagnosis description", examples=["Pneumonia, unspecified organism"])
    drg_code: int = Field(..., description="Diagnosis-related group code", examples=[230])
    icu_admitted: int = Field(..., description="1 if admitted to ICU, else 0", examples=[0])
    icu_days: float = Field(..., description="Days spent in ICU", examples=[0.0])
    surgery_performed: int = Field(..., description="1 if surgery was performed, else 0", examples=[0])
    num_procedures: int = Field(..., description="Number of procedures performed", examples=[3])
    discharge_disposition: str = Field(..., description="Where the patient was discharged to", examples=["Home"])
    gender: str = Field(..., description="Patient gender", examples=["Male"])
    ethnicity: str = Field(..., description="Patient ethnicity", examples=["Hispanic/Latino"])
    insurance_type: str = Field(..., description="Insurance type", examples=["Private Insurance"])
    primary_hospital: str = Field(..., description="Patient's usual/primary hospital", examples=["MHN Roxbury Community"])
    has_diabetes: int = Field(..., description="1 if present, else 0", examples=[1])
    has_hypertension: int = Field(..., description="1 if present, else 0", examples=[0])
    has_heart_disease: int = Field(..., description="1 if present, else 0", examples=[0])
    has_copd: int = Field(..., description="1 if present, else 0", examples=[0])
    has_ckd: int = Field(..., description="1 if present, else 0", examples=[0])
    has_depression: int = Field(..., description="1 if present, else 0", examples=[0])
    has_obesity: int = Field(..., description="1 if present, else 0", examples=[1])
    has_cancer: int = Field(..., description="1 if present, else 0", examples=[0])
    charlson_comorbidity_index: int = Field(..., description="Simplified CCI -- higher = greater mortality risk", examples=[1])
    num_prior_admissions: int = Field(..., description="Number of prior admissions on record", examples=[1])
    num_prior_ed_visits: int = Field(..., description="Number of prior ED visits on record", examples=[2])
    smoking_status: str = Field(..., description="One of: Never, Former, Current", examples=["Never"])
    alcohol_use: Optional[str] = Field(None, description="One of: None, Moderate, Heavy -- may be null/unknown", examples=["Moderate"])
    social_support_score: int = Field(..., description="Social support score", examples=[6])
    registered_date: str = Field(..., description="Registration date, YYYY-MM-DD", examples=["2022-09-24"])
    num_diagnoses: int = Field(..., description="Total number of diagnoses this encounter", examples=[12])
    num_comorbidities: int = Field(..., description="Total number of comorbidities", examples=[9])
    num_labs: int = Field(..., description="Number of lab tests run", examples=[233])
    abnormal_labs: int = Field(..., description="Number of abnormal lab results", examples=[116])
    avg_lab_value: float = Field(..., description="Average (normalized) lab value", examples=[49.24])
    num_medications: int = Field(..., description="Number of medications", examples=[31])
    num_drug_classes: int = Field(..., description="Number of distinct drug classes", examples=[16])
    high_alert_meds: int = Field(..., description="Number of high-alert medications", examples=[7])
    max_news2: int = Field(..., description="Max NEWS2 early-warning score during stay", examples=[8])
    avg_hr: float = Field(..., description="Average heart rate", examples=[80.25])
    avg_spo2: float = Field(..., description="Average SpO2 (%)", examples=[95.95])
    temp_max: float = Field(..., description="Max recorded temperature", examples=[37.9])
    ed_visits_30d: Optional[float] = Field(None, description="ED visits in the prior 30 days -- may be null", examples=[1.0])
    avg_wait_time: Optional[float] = Field(None, description="Average ED wait time (minutes) -- may be null", examples=[38.0])
    prev_admissions: int = Field(..., description="Previous admissions count", examples=[4])
    clinical_complexity: int = Field(..., description="Engineered clinical complexity score", examples=[20])
    utilisation_score: Optional[float] = Field(None, description="Engineered utilisation score -- may be null", examples=[265.0])
    physiology_risk: float = Field(..., description="Engineered physiology risk score", examples=[45.9])
    resource_intensity: float = Field(..., description="Engineered resource intensity score", examples=[267.0])
    care_complexity: int = Field(..., description="Engineered care complexity score", examples=[16])
    los_risk: float = Field(..., description="Engineered length-of-stay risk score", examples=[0.69])
    adm_last_90d_x: int = Field(..., description="Admissions in last 90 days", examples=[0])
    adm_last_360d_x: int = Field(..., description="Admissions in last 360 days", examples=[0])
    ed_visits_last_90d_x: int = Field(..., description="ED visits in last 90 days", examples=[0])
    ed_visits_last_360d_x: int = Field(..., description="ED visits in last 360 days", examples=[1])
    labs_last_90d_x: int = Field(..., description="Labs run in last 90 days", examples=[0])
    labs_360d: int = Field(..., description="Labs run in last 360 days", examples=[0])
    abnormal_labs_90d: int = Field(..., description="Abnormal labs in last 90 days", examples=[0])
    abnormal_labs_360d: int = Field(..., description="Abnormal labs in last 360 days", examples=[0])
    meds_90d_x: int = Field(..., description="Medications in last 90 days", examples=[0])
    meds_360d_x: int = Field(..., description="Medications in last 360 days", examples=[0])
    high_alert_90d: int = Field(..., description="High-alert medications in last 90 days", examples=[0])
    high_alert_360d: int = Field(..., description="High-alert medications in last 360 days", examples=[0])
    clinical_instability_score: int = Field(..., description="Engineered clinical instability score", examples=[0])
    time_since_last_discharge_x: float = Field(..., description="Days since last discharge (999 = no prior discharge on record)", examples=[999.0])
    admission_velocity_x: float = Field(..., description="Engineered admission velocity score", examples=[0.0])
    polypharmacy_index: int = Field(..., description="Engineered polypharmacy index", examples=[38])
    instability_score: int = Field(..., description="Engineered instability score", examples=[124])
    chronic_utilisation_score: int = Field(..., description="Engineered chronic utilisation score", examples=[5])
    care_fragmentation: int = Field(..., description="Engineered care fragmentation score", examples=[4])


class PredictionResponse(BaseModel):
    readmission_risk_score: float = Field(..., description="Predicted probability of 30-day readmission, as a percentage")
    risk_category: str = Field(..., description="Percentile-based category: Low Risk / Moderate Risk / High Risk -- see /model-info")
    predicted_readmission: int = Field(..., description="Binary classification at the model's tuned threshold (rarely 1 -- see /model-info)")
    model_limitations: str = Field(..., description="Repeated on every response so this can't be missed by a caller that skips /model-info")


class ModelInfo(BaseModel):
    model_type: str
    num_features_expected: int
    roc_auc_held_out: str
    limitations: str
    risk_category_thresholds: str


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/health", summary="Health check")
def health():
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info", response_model=ModelInfo, summary="Model accuracy and known limitations")
def model_info():
    return ModelInfo(
        model_type="XGBoost (calibrated), see training_models/train_readmission_model.py",
        num_features_expected=len(expected_features),
        roc_auc_held_out="~0.56-0.57 on held-out patient-grouped temporal test split",
        limitations=MODEL_LIMITATIONS_NOTE,
        risk_category_thresholds="Low: bottom 65% of scores, Moderate: next 25%, High: top 10% -- percentile-based, not absolute probability cutoffs",
    )


@app.post("/predict", response_model=PredictionResponse, summary="Predict 30-day readmission risk for one encounter")
def predict(encounter: PatientEncounter):
    try:
        input_df = pd.DataFrame([encounter.model_dump()])
        result_df = generate_readmission_predictions(input_df)
        row = result_df.iloc[0]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")

    return PredictionResponse(
        readmission_risk_score=float(row["readmission_risk_score"]),
        risk_category=str(row["risk_category"]),
        predicted_readmission=int(row["predicted_readmission"]),
        model_limitations=MODEL_LIMITATIONS_NOTE,
    )