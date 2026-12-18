import json
import pathlib
import joblib
import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "Models" / "models"
META_PATH = MODELS_DIR / "ols_logret_metadata.json"

MIN_OBS_REQUIRED = 9  # Need 9 observed trading days so r_lag7 = log(P_{t-7} / P_{t-8}) is defined

with META_PATH.open("r", encoding="utf-8") as fh:
    METADATA = json.load(fh)

FEAT_COLS = METADATA["feature_cols"]
COST_PARAMS = METADATA["cost_params"]
CUTOFFS = METADATA["cutoffs_min_days"]

_MODELS = {}
for _crop, _info in METADATA["crops"].items():
    _artifact_path = REPO_ROOT / _info["artifact"]
    _MODELS[_crop] = joblib.load(_artifact_path)


def get_crop_metadata(crop):
    return METADATA["crops"][crop]


def get_cost_params(crop):
    return COST_PARAMS[crop]


def predict_next_trading_day(series_df, crop):
    """
    Predicts the next observed trading day's modal price for one
    (Commodity, Market Name, Variety) series using the locked Global OLS
    log-return model (full-rank 9 features, no forward/back-filling).
    """
    if crop not in _MODELS:
        raise ValueError(f"Unsupported crop: {crop}")

    sdf = series_df.copy()
    sdf["Price Date"] = pd.to_datetime(sdf["Price Date"])
    sdf = sdf.sort_values("Price Date").reset_index(drop=True)

    if len(sdf) < MIN_OBS_REQUIRED:
        raise ValueError(
            f"Series has only {len(sdf)} observed trading days; "
            f"at least {MIN_OBS_REQUIRED} are required."
        )

    sdf["log_price"] = np.log(sdf["Modal_Price"].astype(float))
    sdf["log_return"] = sdf["log_price"].diff()

    # Predict r_{t+1} using info strictly observed through the latest row t:
    # r_lag1 = r_t, r_lag2 = r_{t-1}, r_lag3 = r_{t-2}, r_lag7 = r_{t-6},
    # r_vol5 = std(r_{t-4}..r_t), calendar terms = latest observed date t.
    rets = sdf["log_return"].values
    r_lag1 = float(rets[-1])
    r_lag2 = float(rets[-2])
    r_lag3 = float(rets[-3])
    r_lag7 = float(rets[-7])
    r_vol5 = float(np.std(rets[-5:], ddof=1))

    latest_date = pd.Timestamp(sdf["Price Date"].iloc[-1])
    prev_date = pd.Timestamp(sdf["Price Date"].iloc[-2])
    last_gap_days = int((latest_date - prev_date).days)
    latest_price = float(sdf["Modal_Price"].iloc[-1])

    # Training rows use the TARGET date's calendar terms; approximate as latest + 1 day
    target_date = latest_date + pd.Timedelta(days=1)
    month = target_date.month
    dow = target_date.dayofweek
    feat_map = {
        "r_lag1": r_lag1,
        "r_lag2": r_lag2,
        "r_lag3": r_lag3,
        "r_lag7": r_lag7,
        "r_vol5": r_vol5,
        "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
        "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
    }

    X = np.array([[feat_map[c] for c in FEAT_COLS]], dtype=float)
    if not np.all(np.isfinite(X)):
        raise ValueError("Computed feature vector contains NaN/Inf values.")

    r_hat = float(_MODELS[crop].predict(X)[0])
    pred_price = float(latest_price * np.exp(r_hat))
    gross_change = pred_price - latest_price
    pct_change = (gross_change / latest_price) * 100.0

    warnings = []
    if len(sdf) < CUTOFFS[crop]:
        warnings.append(
            f"This series has {len(sdf)} observed days (below the {CUTOFFS[crop]}-day "
            "benchmarking cutoff)."
        )
    if last_gap_days > 3:
        warnings.append(
            f"Last observed trading gap was {last_gap_days} days; model accuracy "
            "was headlined on gaps <= 3 days."
        )
    if crop == "Tomato":
        warnings.append(
            "Tomato data ends 2023-11-06 (5-month 2023 surge window). Out-of-sample, "
            "no learned model beat Naive persistence (R2 <= 0), and the 12-month "
            "calendar sinusoid overfits the 5-month window."
        )

    return {
        "crop": crop,
        "n_obs": int(len(sdf)),
        "latest_date": latest_date,
        "last_gap_days": last_gap_days,
        "latest_price": latest_price,
        "r_hat": r_hat,
        "pred_price": pred_price,
        "gross_change": gross_change,
        "pct_change": pct_change,
        "features": feat_map,
        "warnings": warnings,
    }
