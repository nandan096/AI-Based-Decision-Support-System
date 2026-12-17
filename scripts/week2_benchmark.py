import pathlib
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
import lightgbm as lgb

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

DATA_PATH = pathlib.Path(r"data\Processed Data\panel_clean.csv")
OUT_DIR = pathlib.Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFFS = {"Onion": 100, "Potato": 100, "Tomato": 50}
TARGET_CROPS = ["Onion", "Potato", "Tomato"]
N_FOLDS = 5
INIT_TRAIN_FRAC = 0.50
MAX_TARGET_GAP = 7

FEAT_COLS = [
    "r_lag1", "r_lag2", "r_lag3", "r_lag7",
    "r_mean3", "r_vol5",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
]
MODELS = ["Naive", "SeasonalNaive7", "ARIMA", "OLS", "LightGBM"]

ARIMA_ORDERS = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 0)]

LGB_GRID = [
    {"max_depth": d, "num_leaves": nl, "learning_rate": lr, "min_child_samples": mcs, "reg_lambda": reg}
    for d, nl in [(1, 2), (2, 4), (3, 7), (5, 15)]
    for lr in [0.02, 0.05]
    for mcs in [25, 50]
    for reg in [5.0]
]  # 16 configs spanning stumps -> depth 5 with early stopping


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


def make_date_folds(unique_dates, n_folds=N_FOLDS, init_frac=INIT_TRAIN_FRAC):
    dates = np.array(sorted(pd.to_datetime(unique_dates).unique()))
    n = len(dates)
    start_idx = int(np.floor(n * init_frac))
    test_chunks = np.array_split(dates[start_idx:], n_folds)
    folds = []
    for k, test_d in enumerate(test_chunks, start=1):
        test_start = pd.Timestamp(test_d[0])
        test_end = pd.Timestamp(test_d[-1])
        train_d = dates[dates < test_start]
        folds.append((k, pd.Timestamp(train_d[0]), pd.Timestamp(train_d[-1]), test_start, test_end))
    return folds


def run_ljung_box(df_fc):
    rows = []
    for sid, g in df_fc.sort_values("Price Date").groupby("series_id"):
        r = g.loc[g["gap_days"] <= MAX_TARGET_GAP, "log_return"].dropna().values
        if len(r) < 30:
            continue
        lb = acorr_ljungbox(r, lags=[1, 5], return_df=True)
        rows.append({
            "Commodity": g["Commodity"].iloc[0],
            "series_id": sid,
            "n_ret": len(r),
            "lb1_p": float(lb.loc[1, "lb_pvalue"]),
            "lb5_p": float(lb.loc[5, "lb_pvalue"]),
        })
    return pd.DataFrame(rows)


def fit_predict_arima_series(train_r, test_r, check_assert=False):
    # Fallback for very short series in early folds
    if len(train_r) < 25 or np.std(train_r) < 1e-8:
        fill = float(np.mean(train_r)) if len(train_r) > 0 else 0.0
        return np.full(len(test_r), fill, dtype=float), (0, 0, 0), True

    best_aic = np.inf
    best_order = (0, 0, 0)
    best_res = None

    for order in ARIMA_ORDERS:
        try:
            res = ARIMA(train_r, order=order, trend="c",
                        enforce_stationarity=True, enforce_invertibility=True).fit()
            if np.isfinite(res.aic) and res.aic < best_aic:
                best_aic = res.aic
                best_order = order
                best_res = res
        except Exception:
            continue

    if best_res is None:
        return np.full(len(test_r), float(np.mean(train_r)), dtype=float), (0, 0, 0), True

    try:
        full_r = np.concatenate([train_r, test_r])
        applied = best_res.apply(full_r, refit=False)
        preds = np.asarray(applied.fittedvalues[len(train_r):], dtype=float)
        if check_assert and len(test_r) > 0:
            fc1 = float(np.asarray(best_res.forecast(steps=1))[0])
            assert abs(preds[0] - fc1) < 1e-5, f"ARIMA filter mismatch: {preds[0]} vs {fc1}"
        if not np.all(np.isfinite(preds)):
            return np.full(len(test_r), float(np.mean(train_r)), dtype=float), best_order, True
        return preds, best_order, False
    except Exception:
        return np.full(len(test_r), float(np.mean(train_r)), dtype=float), best_order, True


def tune_and_fit_lgbm(train_df, test_df, cat_levels):
    train_dates = np.array(sorted(train_df["Price Date"].unique()))
    cut_idx = max(1, int(np.floor(len(train_dates) * 0.80)))
    val_start = train_dates[cut_idx]

    tr_in = train_df[train_df["Price Date"] < val_start].copy()
    va_in = train_df[train_df["Price Date"] >= val_start].copy()

    def make_X(frame):
        X = frame[FEAT_COLS].copy()
        X["series_id"] = pd.Categorical(frame["series_id"], categories=cat_levels)
        return X

    X_tr, y_tr = make_X(tr_in), tr_in["log_return"].values
    X_va, y_va = make_X(va_in), va_in["log_return"].values
    X_full, y_full = make_X(train_df), train_df["log_return"].values
    X_te = make_X(test_df)

    best_rmse = np.inf
    best_cfg = LGB_GRID[0]
    best_iter = 100

    for cfg in LGB_GRID:
        model = lgb.LGBMRegressor(
            n_estimators=500,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            cat_smooth=20.0,
            random_state=RANDOM_SEED,
            n_jobs=1,
            verbose=-1,
            **cfg,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        va_pred = model.predict(X_va)
        rmse = float(np.sqrt(mean_squared_error(y_va, va_pred)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_cfg = cfg
            best_iter = max(20, int(model.best_iteration_ or 100))

    final_model = lgb.LGBMRegressor(
        n_estimators=best_iter,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        cat_smooth=20.0,
        random_state=RANDOM_SEED,
        n_jobs=1,
        verbose=-1,
        **best_cfg,
    )
    final_model.fit(X_full, y_full)
    return final_model.predict(X_te), {**best_cfg, "n_estimators": best_iter, "inner_val_rmse": round(best_rmse, 5)}


def dm_hln_two_sided(loss_a, loss_b, h=1):
    # diff = loss_b - loss_a => positive DM means Model A has LOWER loss (beats B)
    d = np.asarray(loss_b, dtype=float) - np.asarray(loss_a, dtype=float)
    T = len(d)
    if T < 5:
        return np.nan, np.nan, T
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    if var_d <= 0 or not np.isfinite(var_d):
        return 0.0, 1.0, T
    dm_raw = mean_d / np.sqrt(var_d / T)
    hln_factor = np.sqrt((T + 1 - 2 * h + (h * (h - 1) / T)) / T)
    dm_hln = dm_raw * hln_factor
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=T - 1)))
    return dm_hln, p_val, T


def main():
    raw_clean = pd.read_csv(DATA_PATH)
    df_all = build_features(raw_clean)

    # 1. Ljung-Box white-noise / martingale test
    lb_df = run_ljung_box(df_all)
    lb_df.to_csv(OUT_DIR / "week2_ljung_box.csv", index=False)
    print("=== 1. LJUNG-BOX TEST ON LOG-RETURNS (gap<=7, p<0.05 rejects white noise) ===")
    for c in TARGET_CROPS:
        sub = lb_df[lb_df["Commodity"] == c]
        print(f"  {c:6s} (n={len(sub):2d} series) | LB(1) p<0.05: {(sub['lb1_p']<0.05).sum():2d}/{len(sub)} | "
              f"LB(5) p<0.05: {(sub['lb5_p']<0.05).sum():2d}/{len(sub)}")

    # Prepare valid modeling rows (complete past lags + gap<=7 target)
    model_df = df_all.dropna(subset=["log_return"] + FEAT_COLS).copy()
    model_df = model_df[model_df["gap_days"] <= MAX_TARGET_GAP].copy()

    cv_log = []
    arima_order_log = []
    lgb_params_log = []
    oof_parts = []
    local_ols_parts = []
    checked_arima_assert = False

    print("\n=== 2. RUNNING 5-FOLD DATE-BLOCKED EXPANDING WALK-FORWARD CV ===")
    for crop in TARGET_CROPS:
        crop_all = df_all[df_all["Commodity"] == crop].copy()
        crop_mod = model_df[model_df["Commodity"] == crop].copy()
        cat_levels = sorted(crop_mod["series_id"].unique().tolist())

        folds = make_date_folds(crop_mod["Price Date"].unique())
        print(f"\n  {crop}: {len(crop_mod)} scored rows | {len(cat_levels)} series | "
              f"{crop_mod['Price Date'].nunique()} unique dates | 5 outer folds")

        for fold_k, tr_s, tr_e, te_s, te_e in folds:
            tr_df = crop_mod[crop_mod["Price Date"] < te_s].copy()
            te_df = crop_mod[(crop_mod["Price Date"] >= te_s) & (crop_mod["Price Date"] <= te_e)].copy()

            cv_log.append({
                "Commodity": crop, "fold": fold_k,
                "train_start": tr_s.strftime("%Y-%m-%d"), "train_end": tr_e.strftime("%Y-%m-%d"),
                "test_start": te_s.strftime("%Y-%m-%d"), "test_end": te_e.strftime("%Y-%m-%d"),
                "n_train": len(tr_df), "n_test": len(te_df),
                "n_test_dates": int(te_df["Price Date"].nunique()),
                "n_test_series": int(te_df["series_id"].nunique()),
            })

            out = te_df[[
                "Price Date", "Commodity", "Market Name", "Variety", "series_id",
                "gap_days", "prev_price", "Modal_Price", "log_return"
            ]].copy()
            out["fold"] = fold_k

            # 1) Naive Persistence (predict 0 log-return)
            out["pred_Naive"] = 0.0

            # 2) Seasonal Naive (7th prior trading day's log-return)
            out["pred_SeasonalNaive7"] = te_df["r_lag7"].values

            # 3) Global OLS (pooled across qualifying series in train fold)
            ols = LinearRegression()
            ols.fit(tr_df[FEAT_COLS].values, tr_df["log_return"].values)
            out["pred_OLS"] = ols.predict(te_df[FEAT_COLS].values)

            # Diagnostic only: Local OLS per series (same features, fallback to global OLS if <25 train rows)
            loc_preds = np.empty(len(te_df), dtype=float)
            for sid, idx in te_df.groupby("series_id").groups.items():
                pos = te_df.index.get_indexer(idx)
                tr_s = tr_df[tr_df["series_id"] == sid]
                if len(tr_s) >= 25:
                    m_loc = LinearRegression()
                    m_loc.fit(tr_s[FEAT_COLS].values, tr_s["log_return"].values)
                    loc_preds[pos] = m_loc.predict(te_df.loc[idx, FEAT_COLS].values)
                else:
                    loc_preds[pos] = out["pred_OLS"].values[pos]
            tmp_loc = out[["Price Date", "Commodity", "series_id", "log_return", "prev_price", "Modal_Price"]].copy()
            tmp_loc["pred_OLS_Local"] = loc_preds
            local_ols_parts.append(tmp_loc)

            # 4) Global LightGBM (nested inner date-split tuning inside train fold)
            lgb_preds, best_cfg = tune_and_fit_lgbm(tr_df, te_df, cat_levels)
            out["pred_LightGBM"] = lgb_preds
            lgb_params_log.append({"Commodity": crop, "fold": fold_k, **best_cfg})

            # 5) Local ARIMA per series (uses full valid gap<=7 history up to te_e, params fitted strictly on < te_s)
            arima_map = {}
            for sid, g_te in te_df.groupby("series_id"):
                s_all = crop_all[crop_all["series_id"] == sid].sort_values("Price Date")
                s_ret = s_all.loc[s_all["log_return"].notna() & (s_all["Price Date"] <= te_e), ["Price Date", "log_return"]].copy()
                tr_s_df = s_ret[s_ret["Price Date"] < te_s]
                te_s_df = s_ret[s_ret["Price Date"] >= te_s]

                preds_s, ord_s, used_fb = fit_predict_arima_series(
                    tr_s_df["log_return"].values,
                    te_s_df["log_return"].values,
                    check_assert=(not checked_arima_assert and len(tr_s_df) >= 40 and len(te_s_df) > 0),
                )
                if not checked_arima_assert and len(tr_s_df) >= 40 and len(te_s_df) > 0 and not used_fb:
                    checked_arima_assert = True
                arima_order_log.append({
                    "Commodity": crop, "fold": fold_k, "series_id": sid,
                    "order": str(ord_s), "fallback": used_fb,
                    "n_train_s": len(tr_s_df), "n_test_s": len(te_s_df),
                })
                for d_val, p_val in zip(te_s_df["Price Date"].values, preds_s):
                    arima_map[(sid, pd.Timestamp(d_val))] = float(p_val)

            out["pred_ARIMA"] = [
                arima_map[(sid, pd.Timestamp(d))] for sid, d in zip(out["series_id"], out["Price Date"])
            ]

            oof_parts.append(out)
            print(f"    Fold {fold_k}: train={len(tr_df):4d} (<{te_s.date()}) | test={len(te_df):3d} "
                  f"({te_s.date()} to {te_e.date()}, {te_df['Price Date'].nunique()}d) | "
                  f"LGB best: d={best_cfg['max_depth']}, lr={best_cfg['learning_rate']}, n={best_cfg['n_estimators']}")

    oof = pd.concat(oof_parts, ignore_index=True)
    # Reconstruct price-space predictions (for Rupee metrics & Week 3 backtest)
    for m in MODELS:
        oof[f"price_pred_{m}"] = oof["prev_price"] * np.exp(oof[f"pred_{m}"])

    oof_save = oof.copy()
    oof_save["Price Date"] = oof_save["Price Date"].dt.strftime("%Y-%m-%d")
    oof_save.to_csv(OUT_DIR / "week2_oof_predictions.csv", index=False)

    cv_df = pd.DataFrame(cv_log)
    cv_df.to_csv(OUT_DIR / "week2_cv_splits.csv", index=False)

    ord_df = pd.DataFrame(arima_order_log)
    ord_df.to_csv(OUT_DIR / "week2_arima_orders.csv", index=False)

    lgb_df = pd.DataFrame(lgb_params_log)
    lgb_df.to_csv(OUT_DIR / "week2_lgbm_tuned_params.csv", index=False)

    # 3. Aggregate performance metrics (pooled OOF + fold SD)
    metric_rows = []
    for crop in TARGET_CROPS:
        sub = oof[oof["Commodity"] == crop]
        y_r = sub["log_return"].values
        y_p = sub["Modal_Price"].values
        prev_p = sub["prev_price"].values
        for m in MODELS:
            pr_r = sub[f"pred_{m}"].values
            pr_p = sub[f"price_pred_{m}"].values
            rmse_r = float(np.sqrt(mean_squared_error(y_r, pr_r)))
            mae_r = float(mean_absolute_error(y_r, pr_r))
            rmse_p = float(np.sqrt(mean_squared_error(y_p, pr_p)))
            mae_p = float(mean_absolute_error(y_p, pr_p))
            mape_p = float(np.mean(np.abs((y_p - pr_p) / y_p)) * 100.0)
            # Directional accuracy on non-zero actual moves
            nz = y_r != 0
            dir_acc = float(np.mean(np.sign(pr_r[nz]) == np.sign(y_r[nz])) * 100.0) if m != "Naive" else np.nan
            # Fold-level RMSE SD in log-return space
            f_rmses = [
                np.sqrt(mean_squared_error(g["log_return"], g[f"pred_{m}"]))
                for _, g in sub.groupby("fold")
            ]
            # R2 in log-return space (against mean)
            ss_res = float(np.sum((y_r - pr_r) ** 2))
            ss_tot = float(np.sum((y_r - np.mean(y_r)) ** 2))
            r2_r = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
            metric_rows.append({
                "Crop": crop, "Model": m, "n_oof": len(sub),
                "RMSE_log": round(rmse_r, 5), "RMSE_log_sd": round(float(np.std(f_rmses, ddof=1)), 5),
                "MAE_log": round(mae_r, 5),
                "R2_log": round(r2_r, 4),
                "DirAcc_%": round(dir_acc, 1) if np.isfinite(dir_acc) else np.nan,
                "RMSE_Rs": round(rmse_p, 1),
                "MAE_Rs": round(mae_p, 1),
                "MAPE_%": round(mape_p, 2),
            })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_DIR / "week2_metrics_summary.csv", index=False)

    print("\n=== 3. OUT-OF-SAMPLE BENCHMARK RESULTS (ALL 5 MODELS, REAL TRADING DAYS, gap<=7) ===")
    print(metrics_df.to_string(index=False))

    # Local OLS diagnostic comparison
    loc_all = pd.concat(local_ols_parts, ignore_index=True)
    print("\n=== 4. DIAGNOSTIC: GLOBAL OLS vs LOCAL OLS (LOG-RETURN RMSE) ===")
    for crop in TARGET_CROPS:
        s_g = oof[oof["Commodity"] == crop]
        s_l = loc_all[loc_all["Commodity"] == crop]
        g_rmse = np.sqrt(mean_squared_error(s_g["log_return"], s_g["pred_OLS"]))
        l_rmse = np.sqrt(mean_squared_error(s_l["log_return"], s_l["pred_OLS_Local"]))
        print(f"  {crop:6s}: Global OLS RMSE_log={g_rmse:.5f} | Local OLS RMSE_log={l_rmse:.5f}")

    # 4. Pairwise HLN-corrected DM tests (date-averaged cross-sectional loss differential)
    dm_rows = []
    for crop in TARGET_CROPS:
        sub = oof[oof["Commodity"] == crop].copy()
        for space, err_fn in [
            ("log_return_sq", lambda df_, m: (df_["log_return"] - df_[f"pred_{m}"]) ** 2),
            ("price_Rs_sq", lambda df_, m: (df_["Modal_Price"] - df_[f"price_pred_{m}"]) ** 2),
        ]:
            # Compute date-averaged loss per model
            losses = pd.DataFrame({"Price Date": sub["Price Date"]})
            for m in MODELS:
                losses[m] = err_fn(sub, m).values
            daily = losses.groupby("Price Date")[MODELS].mean()

            # Per-series RMSE (for descriptive win rate on log_return)
            ser_rmse = {}
            for m in MODELS:
                ser_rmse[m] = sub.groupby("series_id").apply(
                    lambda g: np.sqrt(np.mean(err_fn(g, m))), include_groups=False
                )

            for i in range(len(MODELS)):
                for j in range(i + 1, len(MODELS)):
                    mA, mB = MODELS[i], MODELS[j]
                    stat, p_val, T = dm_hln_two_sided(daily[mA].values, daily[mB].values, h=1)
                    win_rate = float((ser_rmse[mA] < ser_rmse[mB]).mean() * 100.0)
                    dm_rows.append({
                        "Crop": crop, "Space": space,
                        "Model_A": mA, "Model_B": mB,
                        "DM_HLN": round(stat, 3) if np.isfinite(stat) else np.nan,
                        "p_two_sided": round(p_val, 4) if np.isfinite(p_val) else np.nan,
                        "T_dates": T,
                        "A_beats_B_series_%": round(win_rate, 1),
                        "Sig_0.05": (p_val < 0.05) if np.isfinite(p_val) else False,
                        "Winner_0.05": (mA if stat > 0 else mB) if (np.isfinite(p_val) and p_val < 0.05) else "Tie",
                    })

    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(OUT_DIR / "week2_dm_pairwise.csv", index=False)

    print("\n=== 5. PAIRWISE DM-HLN TESTS (LOG-RETURN SQUARED ERROR, DATE-AVERAGED) ===")
    print("(+DM_HLN means Model_A beats Model_B; two-sided t-test, df = T_dates - 1)")
    dm_log = dm_df[dm_df["Space"] == "log_return_sq"].drop(columns=["Space", "Sig_0.05"])
    for crop in TARGET_CROPS:
        print(f"\n  --- {crop} ---")
        print(dm_log[dm_log["Crop"] == crop].drop(columns=["Crop"]).to_string(index=False))

    print("\n=== 6. ARIMA ORDER SUMMARY & FALLBACKS ===")
    for crop in TARGET_CROPS:
        sub = ord_df[ord_df["Commodity"] == crop]
        fb = int(sub["fallback"].sum())
        print(f"  {crop:6s}: {len(sub)} series-folds | fallbacks={fb} | orders={sub['order'].value_counts().to_dict()}")

    print("\nSaved CSVs in outputs\\:")
    for fn in [
        "week2_ljung_box.csv", "week2_cv_splits.csv", "week2_oof_predictions.csv",
        "week2_metrics_summary.csv", "week2_dm_pairwise.csv",
        "week2_arima_orders.csv", "week2_lgbm_tuned_params.csv",
    ]:
        print(" ", OUT_DIR / fn)


if __name__ == "__main__":
    main()
