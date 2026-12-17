import pathlib
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from app.market import NORMALIZED_DISTANCES, STATE_MEDIAN_DISTANCE_KM

CLEAN_PATH = pathlib.Path(r"data\Processed Data\panel_clean.csv")
OOF_PATH = pathlib.Path(r"outputs\week2_oof_predictions.csv")
CV_PATH = pathlib.Path(r"outputs\week2_cv_splits.csv")
OUT_DIR = pathlib.Path("outputs")

TARGET_CROPS = ["Onion", "Potato", "Tomato"]
CUTOFFS = {"Onion": 100, "Potato": 100, "Tomato": 50}
FEAT_COLS = [
    "r_lag1", "r_lag2", "r_lag3", "r_lag7",
    "r_mean3", "r_vol5",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
]
BASE_COSTS = {
    "Onion":  (1.0, 0.002, 0.015),
    "Potato": (1.0, 0.002, 0.015),
    "Tomato": (2.0, 0.020, 0.015),
}


def dm_hln_two_sided(loss_a, loss_b, h=1):
    d = np.asarray(loss_b, dtype=float) - np.asarray(loss_a, dtype=float)
    T = len(d)
    if T < 5:
        return np.nan, np.nan, T
    var_d = float(np.var(d, ddof=1))
    if var_d <= 0 or not np.isfinite(var_d):
        return 0.0, 1.0, T
    stat = float(np.mean(d) / np.sqrt(var_d / T) * np.sqrt((T + 1 - 2 * h + (h * (h - 1) / T)) / T))
    p = float(2.0 * (1.0 - stats.t.cdf(abs(stat), df=T - 1)))
    return stat, p, T


def main():
    clean = pd.read_csv(CLEAN_PATH)
    clean["Price Date"] = pd.to_datetime(clean["Price Date"])
    clean = clean.sort_values(["series_id", "Price Date"]).reset_index(drop=True)

    oof = pd.read_csv(OOF_PATH)
    oof["Price Date"] = pd.to_datetime(oof["Price Date"])
    cv_splits = pd.read_csv(CV_PATH)

    # ---------------------------------------------------------
    # 1. TRUE PRICE-LEVEL SEASONAL NAIVE (7 trading days & exact 7 calendar days)
    # ---------------------------------------------------------
    pf = clean[clean.apply(lambda r: r["series_n_days"] >= CUTOFFS[r["Commodity"]], axis=1)].copy()
    pf["p_lag7_obs"] = pf.groupby("series_id")["Modal_Price"].shift(7)
    pf["sn7_obs_r"] = np.log(pf["p_lag7_obs"] / pf["prev_price"])

    cal_lookup = pf[["series_id", "Price Date", "Modal_Price"]].rename(
        columns={"Price Date": "date_minus7", "Modal_Price": "p_lag7_cal"}
    )
    pf["date_minus7"] = pf["Price Date"] - pd.Timedelta(days=7)
    pf = pf.merge(cal_lookup, on=["series_id", "date_minus7"], how="left")
    pf["sn7_cal_r"] = np.log(pf["p_lag7_cal"] / pf["prev_price"])

    oof_m = oof.merge(
        pf[["series_id", "Price Date", "sn7_obs_r", "sn7_cal_r"]],
        on=["series_id", "Price Date"],
        how="left",
    )

    print("=== 1. FIXED PRICE-LEVEL SEASONAL NAIVE (REPLACING BROKEN r_lag7) ===")
    for crop in TARGET_CROPS:
        for label, gmax in [("gap<=3", 3), ("gap<=7", 7)]:
            s = oof_m[(oof_m["Commodity"] == crop) & (oof_m["gap_days"] <= gmax)]
            rmse_naive = np.sqrt(mean_squared_error(s["log_return"], s["pred_Naive"]))
            rmse_old_sn = np.sqrt(mean_squared_error(s["log_return"], s["pred_SeasonalNaive7"]))
            s_obs = s.dropna(subset=["sn7_obs_r"])
            rmse_sn_obs = np.sqrt(mean_squared_error(s_obs["log_return"], s_obs["sn7_obs_r"]))
            s_cal = s.dropna(subset=["sn7_cal_r"])
            cal_str = (
                f"{np.sqrt(mean_squared_error(s_cal['log_return'], s_cal['sn7_cal_r'])):.5f} (n={len(s_cal)})"
                if len(s_cal) >= 10 else f"too sparse (n={len(s_cal)})"
            )
            print(
                f"  {crop:6s} {label} | Naive={rmse_naive:.5f} | Old_r_lag7={rmse_old_sn:.5f} | "
                f"TrueSN7_obs={rmse_sn_obs:.5f} (n={len(s_obs)}) | TrueSN7_cal={cal_str}"
            )

    # ---------------------------------------------------------
    # 2. HOLM-BONFERRONI CORRECTED DM-HLN TESTS (10 PAIRS PER CROP, USING FIXED SN7_obs)
    # ---------------------------------------------------------
    MODELS = ["Naive", "SN7_obs", "ARIMA", "OLS", "LightGBM"]
    oof_m["pred_SN7_obs"] = oof_m["sn7_obs_r"]
    holm_rows = []
    for label, gmax in [("gap<=3", 3), ("gap<=7", 7)]:
        for crop in TARGET_CROPS:
            s = oof_m[(oof_m["Commodity"] == crop) & (oof_m["gap_days"] <= gmax)].dropna(subset=["pred_SN7_obs"])
            losses = pd.DataFrame({"Price Date": s["Price Date"]})
            for m in MODELS:
                losses[m] = (s["log_return"] - s[f"pred_{m}"]) ** 2
            daily = losses.groupby("Price Date")[MODELS].mean()

            raw_rows = []
            for i in range(len(MODELS)):
                for j in range(i + 1, len(MODELS)):
                    a, b = MODELS[i], MODELS[j]
                    st, pv, T = dm_hln_two_sided(daily[a], daily[b])
                    raw_rows.append({
                        "Gap": label, "Crop": crop, "Model_A": a, "Model_B": b,
                        "DM_HLN": round(st, 3), "p_raw": pv, "T_dates": T,
                    })
            df_r = pd.DataFrame(raw_rows)
            _, p_holm, _, _ = multipletests(df_r["p_raw"].values, alpha=0.05, method="holm")
            df_r["p_holm"] = np.round(p_holm, 4)
            df_r["p_raw"] = np.round(df_r["p_raw"], 4)
            df_r["Winner_Holm"] = np.where(
                df_r["p_holm"] < 0.05,
                np.where(df_r["DM_HLN"] > 0, df_r["Model_A"], df_r["Model_B"]),
                "Tie",
            )
            holm_rows.append(df_r)

    holm_df = pd.concat(holm_rows, ignore_index=True)
    holm_df.to_csv(OUT_DIR / "pre_week4_dm_holm.csv", index=False)
    print("\n=== 2. HOLM-BONFERRONI DM-HLN (KEY PAIRS: Naive/ARIMA/OLS/LightGBM + SN7_obs vs Naive) ===")
    key_pairs = {
        ("Naive", "SN7_obs"), ("Naive", "ARIMA"), ("Naive", "OLS"), ("Naive", "LightGBM"),
        ("ARIMA", "OLS"), ("ARIMA", "LightGBM"), ("OLS", "LightGBM"),
    }
    show_h = holm_df[holm_df.apply(lambda r: (r["Model_A"], r["Model_B"]) in key_pairs, axis=1)]
    for label in ["gap<=3", "gap<=7"]:
        print(f"\n  --- {label} (Holm adjusted over all 10 pairs per crop) ---")
        print(show_h[show_h["Gap"] == label].drop(columns=["Gap"]).to_string(index=False))

    # ---------------------------------------------------------
    # 3. ACTUAL IMPLIED DAILY COST IN WEEK 3 BACKTEST
    # ---------------------------------------------------------
    print("\n=== 3. ACTUAL IMPLIED DAILY COST (gap<=3 OOF, s + delta*prev_price) ===")
    for crop in TARGET_CROPS:
        s_d, d_d, fee = BASE_COSTS[crop]
        s = oof[(oof["Commodity"] == crop) & (oof["gap_days"] <= 3)]
        c_day = s_d + d_d * s["prev_price"]
        fee_rs = fee * s["prev_price"]
        print(
            f"  {crop:6s} | mean prev_price=Rs.{s['prev_price'].mean():.0f} (med Rs.{s['prev_price'].median():.0f}) | "
            f"daily carry=Rs.{c_day.mean():.1f}/d (med Rs.{c_day.median():.1f}, max Rs.{c_day.max():.1f}) | "
            f"1.5% fee on prev_price=Rs.{fee_rs.mean():.1f}"
        )

    # ---------------------------------------------------------
    # 4. DELAYED-EXECUTION BACKTEST (INFO <= t-1 -> SELL AT P_t vs HOLD TO P_{t+1})
    # ---------------------------------------------------------
    grp = pf.groupby("series_id")["log_return"]
    pf["r_lag1"] = grp.shift(1)
    pf["r_lag2"] = grp.shift(2)
    pf["r_lag3"] = grp.shift(3)
    pf["r_lag7"] = grp.shift(7)
    pf["r_mean3"] = grp.shift(1).groupby(pf["series_id"]).transform(lambda s: s.rolling(3).mean())
    pf["r_vol5"] = grp.shift(1).groupby(pf["series_id"]).transform(lambda s: s.rolling(5).std())
    # Target for delayed trade: r_{t+1} = log(P_{t+1} / P_t), known ONLY at date t+1
    pf["next_date"] = pf.groupby("series_id")["Price Date"].shift(-1)
    pf["next_price"] = pf.groupby("series_id")["Modal_Price"].shift(-1)
    pf["gap_next"] = (pf["next_date"] - pf["Price Date"]).dt.days
    pf["r_next"] = np.log(pf["next_price"] / pf["Modal_Price"])

    # Also attach same-day pred_OLS (built from info <= t-1) to compare lagged signal vs direct OLS_delayed
    pf = pf.merge(
        oof[["series_id", "Price Date", "pred_OLS"]].rename(columns={"pred_OLS": "pred_OLS_r_t"}),
        on=["series_id", "Price Date"],
        how="left",
    )

    del_rows = []
    del_parts = []
    for crop in TARGET_CROPS:
        s_d, d_d, fee = BASE_COSTS[crop]
        c_pf = pf[(pf["Commodity"] == crop) & (pf["gap_next"] <= 7)].dropna(
            subset=["r_next"] + FEAT_COLS
        ).copy()
        folds = cv_splits[cv_splits["Commodity"] == crop].sort_values("fold")

        for _, f in folds.iterrows():
            te_s = pd.Timestamp(f["test_start"])
            te_e = pd.Timestamp(f["test_end"])
            # Strict no-leak: training rows' realization date (next_date) MUST be < te_s
            tr_f = c_pf[c_pf["next_date"] < te_s]
            te_f = c_pf[(c_pf["Price Date"] >= te_s) & (c_pf["Price Date"] <= te_e)].copy()
            if len(tr_f) < 30 or len(te_f) == 0:
                continue
            lr_del = LinearRegression().fit(tr_f[FEAT_COLS].values, tr_f["r_next"].values)
            te_f["pred_r_next_OLS"] = lr_del.predict(te_f[FEAT_COLS].values)
            te_f["fold"] = int(f["fold"])
            del_parts.append(te_f)

    del_oof = pd.concat(del_parts, ignore_index=True)
    del_oof.to_csv(OUT_DIR / "pre_week4_delayed_oof.csv", index=False)

    print("\n=== 4. DELAYED-EXECUTION BACKTEST (INFO <= t-1 -> SELL AT P_t vs HOLD TO P_{t+1}) ===")
    print("(Strict: training targets finalize before test_start; costs = same Base_COSTS, theta=0)")
    for crop in TARGET_CROPS:
        s_d, d_d, fee = BASE_COSTS[crop]
        print(f"\n  --- {crop} ---")
        # Quick in-sample lag1 coef on full delayed vs full same-day
        sub_c = pf[(pf["Commodity"] == crop) & (pf["gap_days"] <= 7)].dropna(subset=["log_return"] + FEAT_COLS)
        lr_s = LinearRegression().fit(sub_c[FEAT_COLS].values, sub_c["log_return"].values)
        sub_d_all = pf[(pf["Commodity"] == crop) & (pf["gap_next"] <= 7)].dropna(subset=["r_next"] + FEAT_COLS)
        lr_d = LinearRegression().fit(sub_d_all[FEAT_COLS].values, sub_d_all["r_next"].values)
        print(f"    OLS r_lag1 coef -> same-day (r_t): {lr_s.coef_[0]:+.4f} | delayed (r_{{t+1}}): {lr_d.coef_[0]:+.4f}")

        for g_lbl, gmax in [("gap_next==1", 1), ("gap_next<=3", 3), ("gap_next<=7", 7)]:
            s = del_oof[(del_oof["Commodity"] == crop) & (del_oof["gap_next"] <= gmax)].copy()
            if len(s) == 0:
                continue
            cost = (s_d + d_d * s["Modal_Price"].values) * s["gap_next"].values
            nhr_real = (1.0 - fee) * (s["next_price"].values - s["Modal_Price"].values) - cost
            s["_aw"] = nhr_real
            daily_aw = s.groupby("Price Date")["_aw"].mean()
            aw_mean = float(nhr_real.mean())
            _, p_aw = stats.ttest_1samp(daily_aw.values, 0.0) if len(daily_aw) >= 5 and daily_aw.std(ddof=1) > 0 else (np.nan, np.nan)

            # A) Direct OLS_delayed predicting r_{t+1} from info <= t-1
            p_next_dir = s["Modal_Price"].values * np.exp(s["pred_r_next_OLS"].values)
            nhr_p_dir = (1.0 - fee) * (p_next_dir - s["Modal_Price"].values) - cost
            w_dir = nhr_p_dir > 0
            g_dir = np.where(w_dir, nhr_real, 0.0)
            s["_g_dir"] = g_dir
            d_dir = s.groupby("Price Date")["_g_dir"].mean()
            _, p_dir_sell = stats.ttest_1samp(d_dir.values, 0.0) if len(d_dir) >= 5 and d_dir.std(ddof=1) > 0 else (np.nan, 1.0)
            _, p_dir_wait = stats.ttest_1samp((d_dir - daily_aw).values, 0.0) if len(d_dir) >= 5 and (d_dir - daily_aw).std(ddof=1) > 0 else (np.nan, 1.0)

            # B) Same-day signal pred_OLS(r_t) reused with 1-day delay on P_t -> P_{t+1}
            sl = s.dropna(subset=["pred_OLS_r_t"]).copy()
            sl_lag_str = "n/a"
            if len(sl) >= 10:
                c_sl = (s_d + d_d * sl["Modal_Price"].values) * sl["gap_next"].values
                nr_sl = (1.0 - fee) * (sl["next_price"].values - sl["Modal_Price"].values) - c_sl
                pn_sl = sl["Modal_Price"].values * np.exp(sl["pred_OLS_r_t"].values)
                w_sl = ((1.0 - fee) * (pn_sl - sl["Modal_Price"].values) - c_sl) > 0
                g_sl = np.where(w_sl, nr_sl, 0.0)
                sl["_g_sl"] = g_sl
                d_sl = sl.groupby("Price Date")["_g_sl"].mean()
                _, p_sl = stats.ttest_1samp(d_sl.values, 0.0) if len(d_sl) >= 5 and d_sl.std(ddof=1) > 0 else (np.nan, 1.0)
                sl_lag_str = f"{g_sl.mean():+.1f} (w={w_sl.mean()*100:.0f}%, pSell={p_sl:.4f})"

            # R2 on r_{t+1}
            yr = s["r_next"].values
            pr = s["pred_r_next_OLS"].values
            r2_del = 1.0 - np.sum((yr - pr) ** 2) / np.sum((yr - yr.mean()) ** 2) if np.var(yr) > 0 else np.nan
            rmse_naive_del = np.sqrt(mean_squared_error(yr, np.zeros_like(yr)))
            rmse_ols_del = np.sqrt(mean_squared_error(yr, pr))

            print(
                f"    {g_lbl:11s} (n={len(s):4d}, d={len(daily_aw):3d}) | "
                f"RMSE N={rmse_naive_del:.4f} vs OLS_del={rmse_ols_del:.4f} (R2={r2_del:+.4f}) | "
                f"AW={aw_mean:+.1f} (p={p_aw:.3f}) | "
                f"OLS_del={g_dir.mean():+.1f} (w={w_dir.mean()*100:.0f}%, pSell={p_dir_sell:.4f}, pWait={p_dir_wait:.4f}) | "
                f"Lagged_rt={sl_lag_str}"
            )

    # ---------------------------------------------------------
    # 5. SPATIAL SENSITIVITY: 2.5x FILTER + AD-VALOREM FEE (1.5%) + FIXED SWITCH SURCHARGE
    # ---------------------------------------------------------
    sp = clean.copy()
    sp["dist_km"] = sp["Market Name"].apply(lambda m: float(NORMALIZED_DISTANCES.get(str(m).strip().lower(), STATE_MEDIAN_DISTANCE_KM)))
    mad_excl = (
        (sp["Commodity"] == "Onion") & (sp["Market Name"] == "Madhugiri")
        & (((sp["Price Date"] == "2024-05-15") & (sp["Modal_Price"] >= 9999))
           | ((sp["Price Date"] == "2024-05-22") & (sp["Modal_Price"] >= 12499)))
    )
    sp = sp[~mad_excl].copy().sort_values(["series_id", "Price Date"]).reset_index(drop=True)

    # Compute 2.5x flags (isolated 2.5x reversal OR >2.5x / <0.4x same-date SAME-VARIETY median when >=3 mkts)
    g_sp = sp.groupby("series_id")["Modal_Price"]
    sp["prev_p_25"] = g_sp.shift(1)
    sp["next_p_25"] = g_sp.shift(-1)
    rev25 = (
        ((sp["Modal_Price"] >= 2.5 * sp["prev_p_25"]) & (sp["Modal_Price"] >= 2.5 * sp["next_p_25"]))
        | ((sp["Modal_Price"] * 2.5 <= sp["prev_p_25"]) & (sp["Modal_Price"] * 2.5 <= sp["next_p_25"]))
    ).fillna(False)
    sv_stats = sp.groupby(["Commodity", "Variety", "Price Date"])["Modal_Price"].agg(sv_med="median", sv_n="count").reset_index()
    sp = sp.merge(sv_stats, on=["Commodity", "Variety", "Price Date"], how="left")
    cm25 = (sp["sv_n"] >= 3) & ((sp["Modal_Price"] > 2.5 * sp["sv_med"]) | (sp["Modal_Price"] < 0.4 * sp["sv_med"]))
    # Also flag Koppal Potato 2023-07-31/08-01 specifically just to check if caught
    print("\n=== 5. SPATIAL 2.5x FILTER CHECK + FEE & SWITCH SURCHARGE (c=2.0/km/qtl) ===")
    print(f"Rows flagged by rev25: {rev25.sum()} | cm25 (same-variety, >=3 mkts): {cm25.sum()} | union: {(rev25 | cm25).sum()}")
    for label_chk, mask_chk in [
        ("Koppal Potato Jul31-Aug1", (sp["Market Name"]=="Koppal") & (sp["Commodity"]=="Potato") & (sp["Price Date"].between("2023-07-31", "2023-08-01"))),
        ("Udupi Onion Nov13-19", (sp["Market Name"]=="Udupi") & (sp["Commodity"]=="Onion") & (sp["Price Date"].between("2024-11-13", "2024-11-19"))),
    ]:
        print(f"  {label_chk}: rows={mask_chk.sum()}, rev25={rev25[mask_chk].sum()}, cm25={cm25[mask_chk].sum()}")

    sp_rows = []
    for filt_name, frame in [("Baseline_no_Madhugiri", sp), ("Tight_drop_2.5x_rev_and_cm", sp[~(rev25 | cm25)].copy())]:
        frame = frame.sort_values(["series_id", "Price Date"]).reset_index(drop=True)
        frame["prev_dt"] = frame.groupby("series_id")["Price Date"].shift(1)
        frame["prev_p"] = frame.groupby("series_id")["Modal_Price"].shift(1)
        frame["age"] = (frame["Price Date"] - frame["prev_dt"]).dt.days
        cand = frame[frame["age"].between(1, 7)].copy()
        cand = cand[cand.groupby(["Commodity", "Variety", "Price Date"])["Market Name"].transform("nunique") >= 2].copy()

        for fee, switch_fix in [(0.0, 0.0), (0.015, 0.0), (0.015, 25.0), (0.015, 50.0)]:
            if filt_name == "Tight_drop_2.5x_rev_and_cm" and switch_fix > 0:
                continue  # keep printout crisp: test tight filter at fee=0 and fee=1.5%
            sims = []
            for (crop, var, dt), g in cand.groupby(["Commodity", "Variety", "Price Date"]):
                near = g.sort_values("dist_km").iloc[0]
                near_nrp_est = (1.0 - fee) * near["prev_p"] - 2.0 * near["dist_km"]
                g = g.copy()
                g["nrp_est"] = (1.0 - fee) * g["prev_p"] - 2.0 * g["dist_km"] - np.where(g["Market Name"] != near["Market Name"], switch_fix, 0.0)
                pick = g.sort_values(["nrp_est", "dist_km"], ascending=[False, True]).iloc[0]
                switched = pick["Market Name"] != near["Market Name"]
                pick_real = (1.0 - fee) * pick["Modal_Price"] - 2.0 * pick["dist_km"] - (switch_fix if switched else 0.0)
                near_real = (1.0 - fee) * near["Modal_Price"] - 2.0 * near["dist_km"]
                sims.append({"Crop": crop, "Price Date": dt, "switched": switched, "gain": float(pick_real - near_real)})
            sdf = pd.DataFrame(sims)
            for crop in TARGET_CROPS:
                sc = sdf[sdf["Crop"] == crop]
                dg = sc.groupby("Price Date")["gain"].mean()
                _, pv = stats.ttest_1samp(dg.values, 0.0) if len(dg) >= 5 and dg.std(ddof=1) > 0 else (np.nan, np.nan)
                sw = sc[sc["switched"]]["gain"]
                sp_rows.append({
                    "Filter": filt_name, "Crop": crop, "fee_%": fee * 100, "switch_fix_Rs": switch_fix,
                    "n": len(sc), "sw_%": round(sc["switched"].mean() * 100, 1),
                    "mean_gain": round(sc["gain"].mean(), 1),
                    "sw_mean": round(sw.mean(), 1) if len(sw) else np.nan,
                    "p_date": round(float(pv), 4) if np.isfinite(pv) else np.nan,
                })

    sp_df = pd.DataFrame(sp_rows)
    sp_df.to_csv(OUT_DIR / "pre_week4_spatial_checks.csv", index=False)
    print(sp_df.to_string(index=False))

    print("\nSaved:")
    print(" ", OUT_DIR / "pre_week4_dm_holm.csv")
    print(" ", OUT_DIR / "pre_week4_delayed_oof.csv")
    print(" ", OUT_DIR / "pre_week4_spatial_checks.csv")


if __name__ == "__main__":
    main()
