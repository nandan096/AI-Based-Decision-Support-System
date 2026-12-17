import json
import pathlib
import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

DATA_PATH = pathlib.Path(r"data\Processed Data\panel_clean.csv")
MODELS_DIR = pathlib.Path(r"Models\models")
OUT_DIR = pathlib.Path("outputs")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFFS = {"Onion": 100, "Potato": 100, "Tomato": 50}
TARGET_CROPS = ["Onion", "Potato", "Tomato"]
MAX_TARGET_GAP = 7

# Full-rank 9 features (r_mean3 = (r_lag1 + r_lag2 + r_lag3)/3 is redundant for OLS)
FEAT_COLS_9 = [
    "r_lag1", "r_lag2", "r_lag3", "r_lag7",
    "r_vol5",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
]
FEAT_COLS_10 = [
    "r_lag1", "r_lag2", "r_lag3", "r_lag7",
    "r_mean3", "r_vol5",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
]


def build_features(df_clean):
    keep = df_clean.apply(lambda r: r["series_n_days"] >= CUTOFFS[r["Commodity"]], axis=1)
    df = df_clean[keep].copy()
    df["Price Date"] = pd.to_datetime(df["Price Date"])
    df = df.sort_values(["series_id", "Price Date"]).reset_index(drop=True)

    grp = df.groupby("series_id")["log_return"]
    df["r_lag1"] = grp.shift(1)
    df["r_lag2"] = grp.shift(2)
    df["r_lag3"] = grp.shift(3)
    df["r_lag7"] = grp.shift(7)
    df["r_mean3"] = grp.shift(1).groupby(df["series_id"]).transform(lambda s: s.rolling(3).mean())
    df["r_vol5"] = grp.shift(1).groupby(df["series_id"]).transform(lambda s: s.rolling(5).std())
    return df


def joint_wald(res_sm, terms, pair):
    R = np.zeros((2, len(terms)))
    R[0, terms.index(pair[0])] = 1.0
    R[1, terms.index(pair[1])] = 1.0
    wt = res_sm.wald_test(R, scalar=True)
    return float(np.asarray(wt.statistic).item()), float(np.asarray(wt.pvalue).item())


def main():
    raw_clean = pd.read_csv(DATA_PATH)
    df_all = build_features(raw_clean)
    model_df = df_all.dropna(subset=["log_return"] + FEAT_COLS_10).copy()
    model_df = model_df[model_df["gap_days"] <= MAX_TARGET_GAP].copy()

    coef_rows = []
    wald_rows = []
    meta = {
        "model_family": "Global OLS on next-trading-day log-returns (full-rank 9 features)",
        "feature_cols": FEAT_COLS_9,
        "dropped_collinear": "r_mean3 = (r_lag1 + r_lag2 + r_lag3) / 3",
        "cutoffs_min_days": CUTOFFS,
        "max_target_gap_days": MAX_TARGET_GAP,
        "data_file": "data/Processed Data/panel_clean.csv",
        "timing_note": (
            "1-trading-day log-return forecast conditioned on info <= t-1. "
            "Same-day execution (P_{t-1} -> P_t) assumes live pre-sale visibility of P_{t-1}; "
            "under delayed execution (P_t -> P_{t+1}), holding gains are null."
        ),
        "cost_params": {
            "Onion":  {"s_day": 1.0, "delta_day": 0.002, "fee": 0.015, "theta": 50.0},
            "Potato": {"s_day": 1.0, "delta_day": 0.002, "fee": 0.015, "theta": 50.0},
            "Tomato": {"s_day": 2.0, "delta_day": 0.020, "fee": 0.015, "theta": 50.0},
        },
        "spatial_params": {
            "default_freight_rs_per_km_qtl": 2.0,
            "staleness_limit_days": 14,
            "match_on": ["Commodity", "Variety"],
            "excluded_errors": [
                {"Commodity": "Onion", "Market Name": "Madhugiri", "Price Date": "2024-05-15", "Modal_Price_min": 9999},
                {"Commodity": "Onion", "Market Name": "Madhugiri", "Price Date": "2024-05-22", "Modal_Price_min": 12499},
            ],
        },
        "crops": {},
    }

    for crop in TARGET_CROPS:
        sub = model_df[model_df["Commodity"] == crop].copy()
        X9 = sub[FEAT_COLS_9].values
        X10 = sub[FEAT_COLS_10].values
        y = sub["log_return"].values

        lr9 = LinearRegression().fit(X9, y)
        lr10 = LinearRegression().fit(X10, y)
        pred_diff = float(np.max(np.abs(lr9.predict(X9) - lr10.predict(X10))))
        assert pred_diff < 1e-10, f"9 vs 10 feature mismatch for {crop}: {pred_diff}"

        # HC3-robust OLS
        X_sm = sm.add_constant(X9, has_constant="add")
        res_hc3 = sm.OLS(y, X_sm).fit(cov_type="HC3")
        param_diff = float(np.max(np.abs(np.r_[lr9.intercept_, lr9.coef_] - res_hc3.params)))
        assert param_diff < 1e-10, f"sklearn vs statsmodels mismatch for {crop}: {param_diff}"

        # Date-clustered OLS (accounts for cross-market correlation on the same day)
        date_groups = pd.factorize(sub["Price Date"])[0]
        res_cl = sm.OLS(y, X_sm).fit(cov_type="cluster", cov_kwds={"groups": date_groups})

        # Quick stability check: gap <= 3 subset r_lag1 coefficient
        sub3 = sub[sub["gap_days"] <= 3]
        lr3 = LinearRegression().fit(sub3[FEAT_COLS_9].values, sub3["log_return"].values)

        terms = ["intercept"] + FEAT_COLS_9
        for i, term in enumerate(terms):
            coef_rows.append({
                "Crop": crop,
                "Term": term,
                "Coef": round(float(res_hc3.params[i]), 5),
                "SE_HC3": round(float(res_hc3.bse[i]), 5),
                "p_HC3": round(float(res_hc3.pvalues[i]), 4),
                "SE_dateCl": round(float(res_cl.bse[i]), 5),
                "t_dateCl": round(float(res_cl.tvalues[i]), 2),
                "p_dateCl": round(float(res_cl.pvalues[i]), 4),
            })

        m_stat, m_p = joint_wald(res_cl, terms, ("month_sin", "month_cos"))
        d_stat, d_p = joint_wald(res_cl, terms, ("dow_sin", "dow_cos"))
        wald_rows.append({
            "Crop": crop,
            "n_dates": int(sub["Price Date"].nunique()),
            "month_chi2_cl": round(m_stat, 2), "month_p_cl": round(m_p, 4),
            "dow_chi2_cl": round(d_stat, 2), "dow_p_cl": round(d_p, 4),
            "r_lag1_gap7": round(float(lr9.coef_[0]), 4),
            "r_lag1_gap3": round(float(lr3.coef_[0]), 4),
        })

        # Sanity check: round-trip prediction on last row
        last_row = sub.sort_values("Price Date").iloc[-1]
        r_hat = float(lr9.predict(last_row[FEAT_COLS_9].values.reshape(1, -1))[0])
        p_hat = float(last_row["prev_price"] * np.exp(r_hat))
        assert np.isfinite(p_hat) and p_hat > 0

        fname = f"{crop.lower()}_ols_logret.joblib"
        joblib.dump(lr9, MODELS_DIR / fname)

        meta["crops"][crop] = {
            "artifact": f"Models/models/{fname}",
            "n_train_rows": int(len(sub)),
            "n_series": int(sub["series_id"].nunique()),
            "n_markets": int(sub["Market Name"].nunique()),
            "n_dates": int(sub["Price Date"].nunique()),
            "train_start": sub["Price Date"].min().strftime("%Y-%m-%d"),
            "train_end": sub["Price Date"].max().strftime("%Y-%m-%d"),
            "data_latest_date": raw_clean[raw_clean["Commodity"] == crop]["Price Date"].max(),
            "in_sample_r2": round(float(res_hc3.rsquared), 4),
            "in_sample_adj_r2": round(float(res_hc3.rsquared_adj), 4),
            "max_pred_diff_vs_10feat": pred_diff,
        }

        print(
            f"\n=== {crop} GLOBAL OLS (n={len(sub)}, {sub['series_id'].nunique()} series, "
            f"{sub['Price Date'].nunique()} dates, R2={res_hc3.rsquared:.4f}, adjR2={res_hc3.rsquared_adj:.4f}, "
            f"diff_vs_10f={pred_diff:.1e}) ==="
        )
        print(f"  Saved: {MODELS_DIR / fname}")
        print(pd.DataFrame([r for r in coef_rows if r["Crop"] == crop]).drop(columns=["Crop"]).to_string(index=False))

    wald_df = pd.DataFrame(wald_rows)
    print("\n=== JOINT WALD TESTS (DATE-CLUSTERED): MONTH & DAY-OF-WEEK + GAP STABILITY ===")
    print(wald_df.to_string(index=False))

    pd.DataFrame(coef_rows).to_csv(OUT_DIR / "week4_ols_coefficients.csv", index=False)
    wald_df.to_csv(OUT_DIR / "week4_ols_wald_tests.csv", index=False)
    meta_path = MODELS_DIR / "ols_logret_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved: {meta_path}")
    print(f"Saved: {OUT_DIR / 'week4_ols_coefficients.csv'}")
    print(f"Saved: {OUT_DIR / 'week4_ols_wald_tests.csv'}")


if __name__ == "__main__":
    main()
