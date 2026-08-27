import pandas as pd
import joblib
import numpy as np


# ============================================================
# LOAD MODEL + FEATURE SCHEMA
# ============================================================

MODEL_PATH = "models/readmission_model.pkl"

FEATURE_PATH = "models/readmission_features.pkl"


readmission_model = joblib.load(MODEL_PATH)

expected_features = joblib.load(FEATURE_PATH)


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

    import pandas as pd
import joblib
import numpy as np


# ============================================================
# LOAD MODEL + FEATURE SCHEMA
# ============================================================

MODEL_PATH = "models/readmission_model.pkl"

FEATURE_PATH = "models/readmission_features.pkl"


readmission_model = joblib.load(MODEL_PATH)

expected_features = joblib.load(FEATURE_PATH)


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
    # Categories are therefore assigned by PERCENTILE within the current
    # patient population, not by an absolute probability threshold -- the
    # same approach hospitals use for population risk stratification
    # (e.g. flagging the riskiest decile for care management), and it
    # guarantees all three categories are meaningfully represented
    # regardless of how compressed the raw scores are. This reflects
    # *relative* risk within this patient set, not an absolute clinical
    # risk level.
    
    results_df["risk_category"] = pd.qcut(
        results_df["readmission_risk_score"],
        q=[0, 0.65, 0.90, 1.0],
        labels=[
            "Low Risk",
            "Moderate Risk",
            "High Risk"
        ],
        duplicates="drop"
    )
    return results_df