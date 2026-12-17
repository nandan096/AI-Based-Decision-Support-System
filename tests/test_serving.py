import pathlib, sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from app.predict import predict_next_trading_day

PANEL = pathlib.Path("data/Processed Data/panel_clean.csv")


def test_serving_features_match_training():
    df = pd.read_csv(PANEL, parse_dates=["Price Date"])
    for crop in ["Onion", "Potato"]:
        sub = df[(df["Commodity"] == crop) & (df["series_n_days"] >= 100)]
        sid = sub.groupby("series_id").size().idxmax()
        s = sub[sub["series_id"] == sid].sort_values("Price Date").reset_index(drop=True)
        # Pick last row with gap_days == 1 and enough history so target_date == latest + 1 day exactly
        cand = s.index[(s.index >= 9) & (s["gap_days"] == 1)]
        assert len(cand) > 0, f"No gap==1 row found for {crop}"
        k = int(cand[-1])
        r = s["log_return"]
        f = predict_next_trading_day(s.iloc[:k], crop)["features"]
        assert np.isclose(f["r_lag1"], r.iloc[k - 1])
        assert np.isclose(f["r_lag2"], r.iloc[k - 2])
        assert np.isclose(f["r_lag3"], r.iloc[k - 3])
        assert np.isclose(f["r_lag7"], r.iloc[k - 7])
        assert np.isclose(f["r_vol5"], r.iloc[k - 5:k].std())
        assert np.isclose(f["month_sin"], s.loc[k, "month_sin"])
        assert np.isclose(f["month_cos"], s.loc[k, "month_cos"])
        assert np.isclose(f["dow_sin"], s.loc[k, "dow_sin"])
        assert np.isclose(f["dow_cos"], s.loc[k, "dow_cos"])
