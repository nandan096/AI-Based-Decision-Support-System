import pathlib
import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = pathlib.Path("outputs")
OOF_PATH = OUT_DIR / "week2_oof_predictions.csv"
CLEAN_PATH = pathlib.Path(r"data\Processed Data\panel_clean.csv")

MODELS = ["Naive", "SeasonalNaive7", "ARIMA", "OLS", "LightGBM"]
TARGET_CROPS = ["Onion", "Potato", "Tomato"]

# Base illustrative cost scenarios (Rs/qtl/day storage, daily shrinkage frac, mandi fee/cess frac, threshold Rs/qtl)
BASE_CFG = {
    "Onion":  {"s_day": 1.0, "delta_day": 0.002, "fee": 0.015, "theta": 0.0},
    "Potato": {"s_day": 1.0, "delta_day": 0.002, "fee": 0.015, "theta": 0.0},
    "Tomato": {"s_day": 2.0, "delta_day": 0.020, "fee": 0.015, "theta": 0.0},
}


def eval_backtest(sub, s_day, delta_day, fee, theta):
    df = sub.copy()
    cost = (s_day + delta_day * df["prev_price"].values) * df["gap_days"].values
    nhr_real = (1.0 - fee) * (df["Modal_Price"].values - df["prev_price"].values) - cost

    # Benchmarks
    df["_nhr_real"] = nhr_real
    df["_oracle"] = np.maximum(nhr_real, 0.0)

    daily_wait = df.groupby("Price Date")["_nhr_real"].mean()
    rows = []

    # Always Sell & Always Wait & Oracle
    mean_wait = float(np.mean(nhr_real))
    mean_oracle = float(np.mean(df["_oracle"]))
    t_aw, p_aw = stats.ttest_1samp(daily_wait.values, 0.0) if len(daily_wait) >= 5 else (np.nan, np.nan)

    rows.append({
        "Strategy": "AlwaysSell", "n_obs": len(df), "wait_%": 0.0,
        "mean_gain_Rs": 0.0, "vs_Sell_p": np.nan, "vs_Wait_Rs": round(-mean_wait, 1),
        "vs_Wait_p": round(float(p_aw), 4) if np.isfinite(p_aw) else np.nan,
        "win_when_wait_%": np.nan, "oracle_capture_%": 0.0,
    })
    rows.append({
        "Strategy": "AlwaysWait", "n_obs": len(df), "wait_%": 100.0,
        "mean_gain_Rs": round(mean_wait, 1),
        "vs_Sell_p": round(float(p_aw), 4) if np.isfinite(p_aw) else np.nan,
        "vs_Wait_Rs": 0.0, "vs_Wait_p": np.nan,
        "win_when_wait_%": round(float(np.mean(nhr_real > 0) * 100.0), 1),
        "oracle_capture_%": round(mean_wait / mean_oracle * 100.0, 1) if mean_oracle > 0 else np.nan,
    })

    for m in MODELS:
        nhr_pred = (1.0 - fee) * (df[f"price_pred_{m}"].values - df["prev_price"].values) - cost
        wait_flag = nhr_pred > theta
        gain = np.where(wait_flag, nhr_real, 0.0)
        df[f"_g_{m}"] = gain

        daily_g = df.groupby("Price Date")[f"_g_{m}"].mean()
        daily_diff_wait = daily_g - daily_wait

        # Two-sided paired t-tests across unique dates
        if len(daily_g) >= 5 and np.std(daily_g, ddof=1) > 0:
            _, p_sell = stats.ttest_1samp(daily_g.values, 0.0)
        else:
            p_sell = 1.0 if np.allclose(daily_g.values, 0.0) else np.nan

        if len(daily_diff_wait) >= 5 and np.std(daily_diff_wait, ddof=1) > 0:
            _, p_vs_wait = stats.ttest_1samp(daily_diff_wait.values, 0.0)
        else:
            p_vs_wait = 1.0 if np.allclose(daily_diff_wait.values, 0.0) else np.nan

        n_wait = int(wait_flag.sum())
        win_rate = float(np.mean(nhr_real[wait_flag] > 0) * 100.0) if n_wait > 0 else np.nan
        mg = float(np.mean(gain))
        rows.append({
            "Strategy": m, "n_obs": len(df),
            "wait_%": round(n_wait / len(df) * 100.0, 1),
            "mean_gain_Rs": round(mg, 1),
            "vs_Sell_p": round(float(p_sell), 4) if np.isfinite(p_sell) else np.nan,
            "vs_Wait_Rs": round(mg - mean_wait, 1),
            "vs_Wait_p": round(float(p_vs_wait), 4) if np.isfinite(p_vs_wait) else np.nan,
            "win_when_wait_%": round(win_rate, 1) if np.isfinite(win_rate) else np.nan,
            "oracle_capture_%": round(mg / mean_oracle * 100.0, 1) if mean_oracle > 0 else np.nan,
        })

    rows.append({
        "Strategy": "Oracle", "n_obs": len(df),
        "wait_%": round(float(np.mean(nhr_real > 0) * 100.0), 1),
        "mean_gain_Rs": round(mean_oracle, 1), "vs_Sell_p": np.nan,
        "vs_Wait_Rs": round(mean_oracle - mean_wait, 1), "vs_Wait_p": np.nan,
        "win_when_wait_%": 100.0, "oracle_capture_%": 100.0,
    })
    return pd.DataFrame(rows)


def main():
    oof = pd.read_csv(OOF_PATH)
    oof["Price Date"] = pd.to_datetime(oof["Price Date"])

    # 1. Headline Backtest (gap <= 3)
    headline_parts = []
    print("=== 1. HEADLINE NHR BACKTEST (gap <= 3 days, Base Illustrative Costs) ===")
    print("(mean_gain_Rs = expected extra Rs/qtl per decision vs Always Sell; p-values date-averaged)")
    for crop in TARGET_CROPS:
        cfg = BASE_CFG[crop]
        sub = oof[(oof["Commodity"] == crop) & (oof["gap_days"] <= 3)].copy()
        res = eval_backtest(sub, **cfg)
        res.insert(0, "Crop", crop)
        headline_parts.append(res)
        print(f"\n  --- {crop} (s={cfg['s_day']} Rs/d, delta={cfg['delta_day']*100:.1f}%/d, fee={cfg['fee']*100:.1f}%, theta={cfg['theta']} Rs) | n={len(sub)}, dates={sub['Price Date'].nunique()} ---")
        print(res.drop(columns=["Crop"]).to_string(index=False))

    headline_df = pd.concat(headline_parts, ignore_index=True)
    headline_df.to_csv(OUT_DIR / "week3_nhr_headline.csv", index=False)

    # 2. Robustness: gap <= 7
    gap7_parts = []
    print("\n=== 2. ROBUSTNESS CHECK: NHR BACKTEST (gap <= 7 days, Base Costs) ===")
    for crop in TARGET_CROPS:
        cfg = BASE_CFG[crop]
        sub = oof[(oof["Commodity"] == crop) & (oof["gap_days"] <= 7)].copy()
        res = eval_backtest(sub, **cfg)
        res.insert(0, "Crop", crop)
        gap7_parts.append(res)
        keep_m = res[res["Strategy"].isin(["AlwaysWait", "ARIMA", "OLS", "LightGBM", "Oracle"])]
        print(f"\n  {crop} (n={len(sub)}, dates={sub['Price Date'].nunique()}):")
        print(keep_m[["Strategy", "wait_%", "mean_gain_Rs", "vs_Sell_p", "vs_Wait_Rs", "vs_Wait_p", "win_when_wait_%"]].to_string(index=False))

    pd.concat(gap7_parts, ignore_index=True).to_csv(OUT_DIR / "week3_nhr_gap7_check.csv", index=False)

    # 3. Sensitivity Sweep (gap <= 3) — focuses on AlwaysWait, ARIMA, OLS, LightGBM
    sens_rows = []
    sweep_scenarios = {
        "Onion": [
            ("ZeroCost_t0",      0.0, 0.000, 0.000,  0.0),
            ("LowCost_t0",       0.5, 0.001, 0.010,  0.0),
            ("Base_t0",          1.0, 0.002, 0.015,  0.0),
            ("Base_t50",         1.0, 0.002, 0.015, 50.0),
            ("HighCost_t0",      3.0, 0.005, 0.030,  0.0),
            ("HighCost_t50",     3.0, 0.005, 0.030, 50.0),
        ],
        "Potato": [
            ("ZeroCost_t0",      0.0, 0.000, 0.000,  0.0),
            ("LowCost_t0",       0.5, 0.001, 0.010,  0.0),
            ("Base_t0",          1.0, 0.002, 0.015,  0.0),
            ("Base_t50",         1.0, 0.002, 0.015, 50.0),
            ("HighCost_t0",      3.0, 0.005, 0.030,  0.0),
            ("HighCost_t50",     3.0, 0.005, 0.030, 50.0),
        ],
        "Tomato": [
            ("ZeroCost_t0",      0.0, 0.000, 0.000,  0.0),
            ("LowSpoil_0.5pct",  1.0, 0.005, 0.015,  0.0),
            ("Base_2pct",        2.0, 0.020, 0.015,  0.0),
            ("Base_2pct_t50",    2.0, 0.020, 0.015, 50.0),
            ("HighSpoil_5pct",   2.0, 0.050, 0.015,  0.0),
        ],
    }

    print("\n=== 3. COST & THRESHOLD SENSITIVITY SWEEP (gap <= 3, mean_gain Rs/qtl vs AlwaysSell | wait%) ===")
    for crop in TARGET_CROPS:
        sub = oof[(oof["Commodity"] == crop) & (oof["gap_days"] <= 3)].copy()
        print(f"\n  --- {crop} ---")
        for label, s_d, d_d, f_r, th in sweep_scenarios[crop]:
            res = eval_backtest(sub, s_d, d_d, f_r, th).set_index("Strategy")
            row_out = {"Crop": crop, "Scenario": label, "s_day": s_d, "delta_day": d_d, "fee": f_r, "theta": th}
            parts = []
            for st in ["AlwaysWait", "ARIMA", "OLS", "LightGBM"]:
                mg = res.loc[st, "mean_gain_Rs"]
                wp = res.loc[st, "wait_%"]
                ps = res.loc[st, "vs_Sell_p"]
                pw = res.loc[st, "vs_Wait_p"]
                row_out[f"{st}_gain"] = mg
                row_out[f"{st}_wait%"] = wp
                row_out[f"{st}_pSell"] = ps
                row_out[f"{st}_pWait"] = pw
                sig = "*" if (pd.notna(ps) and ps < 0.05 and mg > 0) else ""
                parts.append(f"{st}={mg:+.1f}{sig} ({wp:.0f}%)")
            sens_rows.append(row_out)
            print(f"    {label:16s}: " + " | ".join(parts))

    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "week3_nhr_sensitivity.csv", index=False)

    # 4. Also check 5-day peek at Chickkaballapura Potato Local before 2025-01-05 (ARIMA +0.230 diagnostic)
    print("\n=== 4. DIAGNOSTIC PEEK: CHICKKABALLAPURA POTATO [Local] AROUND 2025-01-05 ===")
    clean = pd.read_csv(CLEAN_PATH)
    clean["Price Date"] = pd.to_datetime(clean["Price Date"])
    chk = clean[
        (clean["Commodity"] == "Potato")
        & (clean["Market Name"] == "Chickkaballapura")
        & (clean["Variety"] == "Local")
        & (clean["Price Date"].between("2024-12-20", "2025-01-08"))
    ][["Price Date", "Modal_Price", "gap_days", "log_return"]].sort_values("Price Date")
    chk["Price Date"] = chk["Price Date"].dt.strftime("%Y-%m-%d")
    print(chk.to_string(index=False))

    print("\nSaved CSVs:")
    print(" ", OUT_DIR / "week3_nhr_headline.csv")
    print(" ", OUT_DIR / "week3_nhr_gap7_check.csv")
    print(" ", OUT_DIR / "week3_nhr_sensitivity.csv")


if __name__ == "__main__":
    main()
