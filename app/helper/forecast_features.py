"""
Shared feature computation for ED demand forecasting.

Both the training pipeline (training_models/train_ed_forecast.py) and the
live Streamlit app (app/helper/forecasting.py) call build_arrivals_features()
so that training-time and inference-time features are guaranteed to be
computed identically -- this is what makes a recursive multi-day-ahead
forecast possible at all. Every feature here uses only information
available BEFORE the day it describes; the current day's own arrivals
value is never used to build that same day's features.
"""

import numpy as np
import pandas as pd

CALENDAR_FEATURES = [
    "day_of_week", "week_of_year", "month", "quarter", "year",
    "is_weekend", "dow_sin", "dow_cos"
]

LAG_DAYS = [1, 2, 3, 7, 14, 28]
ROLLING_WINDOWS = [7, 28]

LAG_ROLLING_FEATURES = (
    [f"arrivals_lag_{n}" for n in LAG_DAYS]
    + [f"rolling_mean_{w}" for w in ROLLING_WINDOWS]
    + [f"rolling_std_{w}" for w in ROLLING_WINDOWS]
)

ALL_FEATURES = CALENDAR_FEATURES + LAG_ROLLING_FEATURES

# Need at least this many trailing days of real history to populate every
# lag/rolling feature without NaNs (the longest lookback we use is 28 days).
MIN_HISTORY_DAYS = max(LAG_DAYS + ROLLING_WINDOWS)


def build_arrivals_features(arrivals: pd.Series) -> pd.DataFrame:
    """
    Build calendar + historical-arrivals features for every date in
    `arrivals`'s index.

    `arrivals` must be a Series of daily ED arrival counts indexed by a
    continuous DatetimeIndex (one row per calendar day, no gaps) -- use
    `.asfreq("D")` and fill any gaps before calling this.

    Every lag/rolling feature only looks at days strictly before the row
    it's computed for, so this same function can be used to build features
    for a future date whose true arrivals count isn't known yet (that's
    what the live forecast does -- see helper.forecasting.generate_ed_forecast).
    """
    idx = arrivals.index
    feat = pd.DataFrame(index=idx)

    # --- Calendar features: always knowable for any real date, past or future ---
    feat["day_of_week"] = idx.dayofweek
    feat["week_of_year"] = idx.isocalendar().week.to_numpy().astype(int)
    feat["month"] = idx.month
    feat["quarter"] = idx.quarter
    feat["year"] = idx.year
    feat["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    feat["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    feat["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)

    # --- Historical-arrivals features: shift(1) first for rolling windows so
    # today's own value is never part of today's own rolling stats ---
    prior = arrivals.shift(1)

    for n in LAG_DAYS:
        feat[f"arrivals_lag_{n}"] = arrivals.shift(n)

    for w in ROLLING_WINDOWS:
        feat[f"rolling_mean_{w}"] = prior.rolling(w).mean()
        feat[f"rolling_std_{w}"] = prior.rolling(w).std()

    return feat[ALL_FEATURES]
