import pandas as pd
import numpy as np
import joblib

from .forecast_features import build_arrivals_features, MIN_HISTORY_DAYS


# ============================================================
# LOAD MODEL + FEATURES
# ============================================================

FORECAST_MODEL_PATH = "models/ed_forecast_model.pkl"

FEATURE_PATH = "models/ed_forecast_features.pkl"

# Historical daily arrivals used to seed lag/rolling features for a
# forward forecast. This is the same processed file the model was
# trained on.
ARRIVALS_HISTORY_PATH = "datasets/processed/daily_ed_forecasting.csv"

ed_forecast_model = joblib.load(
    FORECAST_MODEL_PATH
)

expected_forecast_features = joblib.load(
    FEATURE_PATH
)


# ============================================================
# LOAD RECENT ARRIVALS HISTORY
# ============================================================

def _load_recent_arrivals_history():
    """
    Load enough trailing daily-arrivals history to seed every lag/rolling
    feature (longest lookback is 28 days), reindexed onto a continuous
    daily calendar so lag_N always means "N calendar days before", with
    any missing days filled by linear interpolation.
    """
    history = pd.read_csv(
        ARRIVALS_HISTORY_PATH,
        parse_dates=True,
        index_col=0
    )["ed_arrivals"]

    history = history.sort_index()
    history = history.asfreq("D").interpolate("linear").bfill()

    # A little more than the longest lookback window is enough; keeping
    # this small keeps the per-day feature rebuild below cheap.
    return history.tail(MIN_HISTORY_DAYS * 2)


# ============================================================
# GENERATE ED FORECAST (RECURSIVE MULTI-DAY-AHEAD)
# ============================================================

def generate_ed_forecast(horizon: int = 7) -> pd.DataFrame:
    """
    Forecast ED arrivals for the next `horizon` calendar days.

    This is a genuine recursive multi-step forecast: each day's prediction
    is appended to the working arrivals series before building the next
    day's features, so day t+2's lag/rolling features are based on real
    history PLUS the model's own prediction for day t+1 -- there is no
    real arrivals count available for future dates, so this is the
    standard way to forecast more than one step ahead with a model
    trained on single-day-ahead features.

    Replaces an earlier version that fed the model an all-zero placeholder
    row for every forecast day, which produced the same output regardless
    of actual recent demand.
    """
    history = _load_recent_arrivals_history()

    last_date = history.index.max()
    forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    working_series = history.copy()
    predictions = []

    for forecast_date in forecast_dates:

        # Placeholder for this date -- never read when building this same
        # date's own features, since every lag/rolling feature uses
        # shift(n>=1). It gets overwritten with the real prediction below,
        # which the NEXT date's features then depend on.
        working_series.loc[forecast_date] = np.nan

        feat = build_arrivals_features(working_series)
        row = feat.loc[[forecast_date], expected_forecast_features]

        predicted_arrivals = ed_forecast_model.predict(row)[0]
        predicted_arrivals = max(0, round(predicted_arrivals))

        working_series.loc[forecast_date] = predicted_arrivals
        predictions.append(predicted_arrivals)

    results_df = pd.DataFrame({
        "forecast_day": forecast_dates,
        "predicted_ed_demand": predictions
    })

    return results_df
