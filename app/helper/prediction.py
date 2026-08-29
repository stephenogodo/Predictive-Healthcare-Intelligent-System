import pandas as pd
import joblib
import numpy as np


# ============================================================
# LOAD MODEL + FEATURE SCHEMA
# ============================================================

MODEL_PATH = "models/readmission_model.pkl"

FEATURE_PATH = "models/readmission_features.pkl"

RISK_THRESHOLDS_PATH = "models/risk_category_thresholds.pkl"


readmission_model = joblib.load(MODEL_PATH)

expected_features = joblib.load(FEATURE_PATH)

risk_category_thresholds = joblib.load(RISK_THRESHOLDS_PATH)


# ============================================================
# PREPARE INPUT DATA
# ============================================================

def prepare_prediction_input(input_df):

    # ---------------------------------
    # Create copy
    # ---------------------------------

    prepared_df = input_df.copy()

    # ---------------------------------
    # Remove target column
    # ---------------------------------

    if "readmitted_within_30days" in prepared_df.columns:

        prepared_df.drop(
            columns=["readmitted_within_30days"],
            inplace=True
        )

    # ---------------------------------
    # Remove prediction columns
    # ---------------------------------

    removable_columns = [

        "readmission_risk_score",

        "predicted_readmission",

        "risk_category"

    ]

    for col in removable_columns:

        if col in prepared_df.columns:

            prepared_df.drop(
                columns=[col],
                inplace=True
            )

    # ---------------------------------
    # Add missing training columns
    # ---------------------------------

    for col in expected_features:

        if col not in prepared_df.columns:

            prepared_df[col] = 0

    # ---------------------------------
    # Keep only expected features
    # ---------------------------------

    prepared_df = prepared_df[expected_features]

    return prepared_df


# ============================================================
# GENERATE READMISSION PREDICTIONS
# ============================================================

def generate_readmission_predictions(input_df):

    # ---------------------------------
    # Prepare input data
    # ---------------------------------

    prepared_df = prepare_prediction_input(
        input_df
    )

    # ---------------------------------
    # Predict probabilities
    # ---------------------------------

    risk_probabilities = (
        readmission_model.predict_proba(
            prepared_df
        )[:, 1]
    )

    # ---------------------------------
    # Predict classes
    # ---------------------------------

    predictions = readmission_model.predict(
        prepared_df
    )

    # ---------------------------------
    # Create output dataframe
    # ---------------------------------

    results_df = input_df.copy()

    results_df["readmission_risk_score"] = np.round(
        risk_probabilities * 100,
        2
    )

    results_df["predicted_readmission"] = predictions

    # ---------------------------------
    # Risk categories
    # ---------------------------------
    # NOTE: this model's calibrated probabilities are compressed into a
    # narrow band (see README/CHANGELOG for why -- the readmission signal
    # in this dataset is weak, so a well-calibrated model correctly
    # produces cautious, tightly-clustered predictions rather than
    # confidently spanning the full 0-100% range). Fixed absolute cutoffs
    # (e.g. >70% = "High Risk") were never actually reachable as a result.
    #
    # Categories are assigned by PERCENTILE, using FIXED thresholds
    # computed once from the held-out test set at training time (see
    # risk_category_thresholds above) -- not recomputed per call. An
    # earlier version used pd.qcut recomputed on whatever rows were
    # passed in, which broke for single-row API predictions (qcut needs
    # a population) and silently shifted category boundaries depending
    # on dashboard filters. Fixed thresholds mean "High Risk" means the
    # same thing whether scoring 1 patient via the API or 2,384 in the
    # dashboard. This still reflects *relative* risk against the
    # reference population, not an absolute clinical risk level.
    results_df["risk_category"] = pd.cut(
        results_df["readmission_risk_score"],
        bins=[
            0,
            risk_category_thresholds["low_moderate_boundary"],
            risk_category_thresholds["moderate_high_boundary"],
            100,
        ],
        labels=[
            "Low Risk",
            "Moderate Risk",
            "High Risk"
        ],
        include_lowest=True
    )

    return results_df