import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import logging
from pathlib import Path
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from lightgbm import LGBMRegressor

# --------------------------------------------------
# Logging
# --------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------------------------------
# Config
# --------------------------------------------------
DATA_PATH = "datasets/processed/daily_ed_forecasting.csv"
TARGET = "ed_arrivals"
FORECAST_HORIZON = 7

EXPERIMENT_NAME = "ED_Demand_Forecasting"

mlflow.set_experiment(EXPERIMENT_NAME)

# --------------------------------------------------
# Utility Functions
# --------------------------------------------------
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def evaluate_model(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred)
    }


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
logger.info("Loading forecasting dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=True, index_col=0)

df = df.sort_index()

# --------------------------------------------------
# Create Supervised Dataset
# --------------------------------------------------
# Only use features that are actually knowable BEFORE the forecast day
# happens. The pre-computed columns in the processed CSV turned out not
# to be safe to reuse as-is:
#   - wait times, admission rate, crowding index, same-day diagnosis/
#     hospital breakdowns: same-day operational snapshots, not knowable
#     in advance (avg_wait_time/avg_los are literal duplicates of the
#     already-excluded wait_time_minutes/ed_los_minutes).
#   - trend_7 / trend_28: verified empirically to equal
#     ed_arrivals.diff(7) / .diff(28) -- i.e. they use the CURRENT day's
#     own arrivals count, so they leak the target and are dropped.
#   - arrivals_lag_* / rolling_mean_*/rolling_std_*: close to but not
#     exactly reproducible from a simple row-position shift, consistent
#     with ~78 missing calendar days in this dataset (row position !=
#     calendar position for lag purposes).
#
# To remove all ambiguity, these are rebuilt from scratch on a calendar-
# reindexed daily series with every window shifted to exclude the current
# day. See helper.build_arrivals_features() for the shared function --
# training and the live app both call it, so features can't drift apart.
from app.helper.forecast_features import (
    build_arrivals_features,
    CALENDAR_FEATURES,
    LAG_ROLLING_FEATURES
)

FORECAST_SAFE_FEATURES = CALENDAR_FEATURES + LAG_ROLLING_FEATURES

arrivals = df[TARGET].asfreq("D").interpolate("linear").bfill()
feat = build_arrivals_features(arrivals)

# Restrict back down to dates that were genuinely observed in the raw
# dataset (not calendar days we only filled in to keep lag windows
# continuous) -- we train on real target values only.
feat = feat.loc[feat.index.intersection(df.index)]

X = feat[FORECAST_SAFE_FEATURES]
y = df.loc[feat.index, TARGET]

# Temporal split (NO RANDOM SPLIT)
split_idx = int(len(X) * 0.8)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

logger.info(f"Train size: {X_train.shape}")
logger.info(f"Test size: {X_test.shape}")

joblib.dump(
    X_train.columns.tolist(),
    "models/ed_forecast_features.pkl"
)
#===============================================================
# Testing for leakage by checking correlation of features with target   
#===============================================================
for col in X.columns:
    corr = X[col].corr(y_train)
    if abs(corr) > 0.95:
        logger.info(f"Potential leakage detected: {col} has correlation {corr:.2f} with target.")    
    else:
        logger.info(f"No leakage detected: {col} has correlation {corr:.2f} with target.")
# ==================================================
# BASELINE MODEL (FR-19)
# Naive persistence forecast
# ==================================================
with mlflow.start_run(run_name="Naive_Baseline"):

    logger.info("Training Naive Baseline")
    baseline_pred = y_test.shift(1).bfill()

    baseline_metrics = evaluate_model(y_test, baseline_pred)

    mlflow.log_params({
        "model_type": "naive_persistence",
        "forecast_horizon": FORECAST_HORIZON
    })

    mlflow.log_metrics(baseline_metrics)

    logger.info(f"Baseline Metrics: {baseline_metrics}")

# ==================================================
# PRODUCTION MODEL (LightGBM)
# ==================================================
with mlflow.start_run(run_name="LightGBM_ED_Forecaster" ):

    logger.info("Training LightGBM Forecaster")

    model = LGBMRegressor(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    model_metrics = evaluate_model(y_test, preds)

    # --------------------------------------------------
    # Log parameters
    # --------------------------------------------------
    mlflow.log_params({
        "model_type": "LightGBM",
        "forecast_horizon": FORECAST_HORIZON,
        "n_estimators": 800,
        "learning_rate": 0.03,
        "num_leaves": 31
    })

    # --------------------------------------------------
    # Log metrics
    # --------------------------------------------------
    mlflow.log_metrics(model_metrics)

    # --------------------------------------------------
    # Log feature list
    # --------------------------------------------------
    feature_file = "feature_list.txt"
    Path(feature_file).write_text("\n".join(X.columns))
    mlflow.log_artifact(feature_file)

    # --------------------------------------------------
    # Log Model
    # --------------------------------------------------
    mlflow.sklearn.log_model(
        sk_model=model,
        name="ed_forecasting_model",
        serialization_format="cloudpickle"
    )

    joblib.dump(
    model,
    "models/ed_forecast_model.pkl"
    )
    logger.info(f"Model Metrics: {model_metrics}")

# ==================================================
# VALIDATION CHECKPOINT (FR-21)
# ==================================================
improvement = (
    baseline_metrics["RMSE"] - model_metrics["RMSE"]
) / baseline_metrics["RMSE"]

logger.info(f"Improvement over baseline: {improvement:.2%}")

if improvement > 0:
    logger.info("✅ Model satisfies FR-19 requirement.")
else:
    logger.warning("⚠ Model does NOT outperform baseline.")

logger.info("ED Forecast Training Pipeline Completed Successfully.")