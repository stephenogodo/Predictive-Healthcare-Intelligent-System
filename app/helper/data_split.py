"""
Shared patient-grouped temporal train/test split.

Both the training pipeline (training_models/train_readmission_model.py)
and the live Streamlit app (app/streamlit_app.py) call
get_test_patient_ids() so the two can never silently drift apart --
mirrors the same pattern used for app/helper/forecast_features.py.

Without this, the dashboard was evaluating the model against the full
dataset (train + test combined), so predictions for ~80% of patients
shown live were the model looking at data it had already trained on --
producing dramatically-inflated apparent accuracy that had nothing to
do with real generalization (see CHANGELOG). This function ensures the
dashboard only ever displays genuinely held-out patients.
"""

import pandas as pd


def get_test_patient_ids(df: pd.DataFrame, test_fraction: float = 0.20) -> set:
    """
    Returns the set of patient_ids in the temporal, patient-grouped test
    split: each patient is assigned entirely to train or test based on
    their most recent discharge date, so no single patient's admissions
    can appear on both sides of the split.

    df must contain "patient_id" and "discharge_date" columns.
    """
    working_df = df.copy()
    working_df["discharge_date"] = pd.to_datetime(working_df["discharge_date"])

    patient_last_discharge = (
        working_df.groupby("patient_id")["discharge_date"]
        .max()
        .sort_values()
    )

    n_patients = len(patient_last_discharge)
    cutoff = int(n_patients * (1 - test_fraction))
    return set(patient_last_discharge.iloc[cutoff:].index)