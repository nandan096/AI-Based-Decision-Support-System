import importlib
import warnings
import pathlib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

clean = pd.read_csv(r"data\Processed Data\panel_clean.csv")
clean["Price Date"] = pd.to_datetime(clean["Price Date"])

CUTOFFS = {"Onion": 100, "Potato": 100, "Tomato": 50}

print("=== 1. MARKET COUNTS (FULL CLEAN vs FORECAST PANEL) ===")
print(f"Full clean panel: {len(clean)} rows | {clean['Market Name'].nunique()} unique markets | {clean['series_id'].nunique()} series")
print(f"Date spans -> Onion: {clean[clean['Commodity']=='Onion']['Price Date'].min().date()} to {clean[clean['Commodity']=='Onion']['Price Date'].max().date()} | "
      f"Potato: {clean[clean['Commodity']=='Potato']['Price Date'].min().date()} to {clean[clean['Commodity']=='Potato']['Price Date'].max().date()} | "
      f"Tomato: {clean[clean['Commodity']=='Tomato']['Price Date'].min().date()} to {clean[clean['Commodity']=='Tomato']['Price Date'].max().date()}")

keep_mask = clean.apply(lambda r: r["series_n_days"] >= CUTOFFS[r["Commodity"]], axis=1)
panel_fc = clean[keep_mask].copy()
print(f"Forecast panel (O>=100, P>=100, T>=50): {len(panel_fc)} rows | {panel_fc['Market Name'].nunique()} unique markets | {panel_fc['series_id'].nunique()} series")

# Save exact high-ratio anomalies (for Week 3 spatial cleaning awareness)
hi_anom = clean[(clean["same_date_n_series"] >= 3) & (clean["cross_mkt_ratio"] >= 3.0)]
print(f"\nRows with cross_mkt_ratio >= 3.0 (n_series>=3): {len(hi_anom)}")
if len(hi_anom) > 0:
    print(hi_anom[["Price Date", "Commodity", "Market Name", "Variety", "Modal_Price", "same_date_median", "series_n_days"]].to_string(index=False))

# Check return distribution (sanity check on extreme log-returns in forecast panel)
print("\n=== 2. LOG-RETURN SUMMARY (FORECAST PANEL, gap_days <= 7) ===")
for c in ["Onion", "Potato", "Tomato"]:
    r = panel_fc[(panel_fc["Commodity"] == c) & (panel_fc["gap_days"] <= 7)]["log_return"].dropna()
    print(f"  {c}: n={len(r):4d} | mean={r.mean():+.5f} | std={r.std():.4f} | min={r.min():+.3f} | max={r.max():+.3f} | lag1_ac={r.autocorr(lag=1):+.3f}")

# Check packages
print("\n=== 3. PACKAGE CHECK ===")
pkgs = {}
for name in ["statsmodels", "lightgbm", "scipy", "sklearn", "torch"]:
    try:
        m = importlib.import_module(name)
        pkgs[name] = getattr(m, "__version__", "installed")
    except Exception:
        pkgs[name] = "NOT INSTALLED"
    print(f"  {name:12s}: {pkgs[name]}")

# ADF & KPSS on qualifying series (levels vs log-returns)
if pkgs["statsmodels"] != "NOT INSTALLED":
    from statsmodels.tsa.stattools import adfuller, kpss
    rows = []
    for sid, grp in panel_fc.sort_values("Price Date").groupby("series_id"):
        crop = grp["Commodity"].iloc[0]
        lvl = grp["Modal_Price"].values
        ret = grp.loc[grp["gap_days"] <= 7, "log_return"].dropna().values
        if len(ret) < 25:
            continue
        try:
            adf_lvl_p = adfuller(lvl, autolag="AIC")[1]
            adf_ret_p = adfuller(ret, autolag="AIC")[1]
            kpss_lvl_p = kpss(lvl, regression="c", nlags="auto")[1]
            kpss_ret_p = kpss(ret, regression="c", nlags="auto")[1]
            rows.append({
                "Commodity": crop,
                "series_id": sid,
                "n_obs": len(lvl),
                "adf_lvl_p": adf_lvl_p,
                "adf_ret_p": adf_ret_p,
                "kpss_lvl_p": kpss_lvl_p,
                "kpss_ret_p": kpss_ret_p,
            })
        except Exception:
            pass
    diag = pd.DataFrame(rows)
    diag.to_csv(pathlib.Path("outputs") / "week1_stationarity_tests.csv", index=False)
    print("\n=== 4. STATIONARITY TESTS (SHARE OF SERIES, p < 0.05) ===")
    print("(ADF rejects unit root => stationary; KPSS rejects stationarity => non-stationary)")
    for c in ["Onion", "Potato", "Tomato"]:
        d = diag[diag["Commodity"] == c]
        if len(d) == 0:
            continue
        print(f"  {c:6s} (n={len(d):2d} series) | "
              f"Level ADF<0.05: {(d['adf_lvl_p']<0.05).sum():2d}/{len(d)} | "
              f"Level KPSS<0.05: {(d['kpss_lvl_p']<0.05).sum():2d}/{len(d)} | "
              f"LogRet ADF<0.05: {(d['adf_ret_p']<0.05).sum():2d}/{len(d)} | "
              f"LogRet KPSS<0.05: {(d['kpss_ret_p']<0.05).sum():2d}/{len(d)}")
    print("Saved: outputs\\week1_stationarity_tests.csv")
else:
    print("\nSkipping ADF/KPSS for now because statsmodels is not installed.")
