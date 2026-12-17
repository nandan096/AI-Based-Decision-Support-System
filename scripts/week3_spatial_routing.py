import pathlib
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, ".")
from app.market import MARKET_DISTANCES_KM, NORMALIZED_DISTANCES, STATE_MEDIAN_DISTANCE_KM

CLEAN_PATH = pathlib.Path(r"data\Processed Data\panel_clean.csv")
OUT_DIR = pathlib.Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CROPS = ["Onion", "Potato", "Tomato"]
FREIGHT_GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
BASE_RATE = 2.0
LOOKBACK_STALE_DAYS = 7   # ex-ante quote age limit (1..7 days before decision date t)


def map_dist(name):
    key = str(name).strip().lower()
    if key in NORMALIZED_DISTANCES:
        return float(NORMALIZED_DISTANCES[key]), True
    return float(STATE_MEDIAN_DISTANCE_KM), False


def main():
    df = pd.read_csv(CLEAN_PATH)
    df["Price Date"] = pd.to_datetime(df["Price Date"])

    # 1. Audit MARKET_DISTANCES_KM keys & coverage of all 51 clean markets
    print("=== 1. MARKET DISTANCE MAPPING AUDIT ===")
    print(f"Keys defined in app/market.py MARKET_DISTANCES_KM: {len(MARKET_DISTANCES_KM)}")
    mkts = sorted(df["Market Name"].unique())
    unmapped = [m for m in mkts if not map_dist(m)[1]]
    print(f"Clean panel unique markets: {len(mkts)} | Unmapped (falling back to {STATE_MEDIAN_DISTANCE_KM} km): {len(unmapped)}")
    if unmapped:
        print("  Unmapped list:", unmapped)

    df["dist_km"] = df["Market Name"].apply(lambda m: map_dist(m)[0])

    # 2. Exclude the 2 verified Madhugiri Onion clerical errors (audit logged)
    excl_mask = (
        (df["Commodity"] == "Onion")
        & (df["Market Name"] == "Madhugiri")
        & (
            ((df["Price Date"] == "2024-05-15") & (df["Modal_Price"] >= 9999))
            | ((df["Price Date"] == "2024-05-22") & (df["Modal_Price"] >= 12499))
        )
    )
    excl_df = df[excl_mask].copy()
    excl_df.to_csv(OUT_DIR / "week3_spatial_excluded_rows.csv", index=False)
    print(f"\nExcluded verified spatial errors: {len(excl_df)} rows (saved to outputs\\week3_spatial_excluded_rows.csv)")
    if len(excl_df) > 0:
        print(excl_df[["Price Date", "Commodity", "Market Name", "Variety", "Modal_Price"]].to_string(index=False))

    df = df[~excl_mask].copy()

    # 3. Same-day ex-post price dispersion (exact same Commodity + Variety, >= 3 active markets)
    print("\n=== 2. EX-POST SAME-DAY DISPERSION (SAME VARIETY, >=3 ACTIVE MARKETS, c=2.0) ===")
    disp_rows = []
    for (crop, var, dt), g in df.groupby(["Commodity", "Variety", "Price Date"]):
        if g["Market Name"].nunique() < 3:
            continue
        g = g.copy()
        g["nrp"] = g["Modal_Price"] - BASE_RATE * g["dist_km"]
        nearest = g.sort_values("dist_km").iloc[0]
        best_gross = g.sort_values("Modal_Price", ascending=False).iloc[0]
        best_nrp = g.sort_values("nrp", ascending=False).iloc[0]
        disp_rows.append({
            "Commodity": crop, "Variety": var, "Price Date": dt,
            "n_mkts": int(g["Market Name"].nunique()),
            "gross_spread": float(best_gross["Modal_Price"] - g["Modal_Price"].min()),
            "nrp_gain_vs_nearest": float(best_nrp["nrp"] - nearest["nrp"]),
            "switched": best_nrp["Market Name"] != nearest["Market Name"],
            "best_nrp_mkt": best_nrp["Market Name"],
            "nearest_mkt": nearest["Market Name"],
        })
    disp = pd.DataFrame(disp_rows)
    disp.to_csv(OUT_DIR / "week3_spatial_expost_dispersion.csv", index=False)
    for crop in TARGET_CROPS:
        s = disp[disp["Commodity"] == crop]
        if len(s) == 0:
            print(f"  {crop}: 0 qualifying (variety, date) cross-sections")
            continue
        print(
            f"  {crop:6s}: n={len(s):4d} var-dates | vars={s['Variety'].nunique()} | "
            f"med gross spread=Rs.{s['gross_spread'].median():.0f} | "
            f"switch from nearest={s['switched'].mean()*100:.1f}% | "
            f"mean/med NRP gain vs nearest=Rs.{s['nrp_gain_vs_nearest'].mean():+.0f}/{s['nrp_gain_vs_nearest'].median():+.0f} | "
            f"top best-NRP mkts={s['best_nrp_mkt'].value_counts().head(3).to_dict()}"
        )

    # 4. Ex-ante spot-price routing simulation (use last known spot price 1..7 days BEFORE date t; realize actual price on date t)
    print(f"\n=== 3. EX-ANTE SPOT-PRICE ROUTING (LOOKBACK 1..{LOOKBACK_STALE_DAYS}d, REALIZED AT t, SAME VARIETY, >=2 MARKETS) ===")
    # Precompute for each (crop, variety, date t) the candidate table of markets that trade on t AND have a prior quote within 1..7 days
    df_sorted = df.sort_values(["series_id", "Price Date"]).reset_index(drop=True)
    # Build lagged lookup per series: prior date & prior price
    df_sorted["prev_dt_any"] = df_sorted.groupby("series_id")["Price Date"].shift(1)
    df_sorted["prev_p_any"] = df_sorted.groupby("series_id")["Modal_Price"].shift(1)
    df_sorted["quote_age_days"] = (df_sorted["Price Date"] - df_sorted["prev_dt_any"]).dt.days

    cand = df_sorted[df_sorted["quote_age_days"].between(1, LOOKBACK_STALE_DAYS)].copy()

    # Keep only (Commodity, Variety, Price Date) groups with >= 2 active markets having valid lagged quotes
    grp_sizes = cand.groupby(["Commodity", "Variety", "Price Date"])["Market Name"].transform("nunique")
    cand2 = cand[grp_sizes >= 2].copy()

    sweep_rows = []
    detail_base = []

    for c_rate in FREIGHT_GRID:
        cand2["nrp_est"] = cand2["prev_p_any"] - c_rate * cand2["dist_km"]
        cand2["nrp_real"] = cand2["Modal_Price"] - c_rate * cand2["dist_km"]

        sim_rows = []
        for (crop, var, dt), g in cand2.groupby(["Commodity", "Variety", "Price Date"]):
            nearest = g.sort_values("dist_km").iloc[0]
            pick = g.sort_values(["nrp_est", "dist_km"], ascending=[False, True]).iloc[0]
            gain = float(pick["nrp_real"] - nearest["nrp_real"])
            switched = pick["Market Name"] != nearest["Market Name"]
            sim_rows.append({
                "Commodity": crop, "Variety": var, "Price Date": dt,
                "n_mkts": int(g["Market Name"].nunique()),
                "pick_mkt": pick["Market Name"], "pick_dist": float(pick["dist_km"]),
                "pick_prev_p": float(pick["prev_p_any"]), "pick_real_p": float(pick["Modal_Price"]),
                "near_mkt": nearest["Market Name"], "near_dist": float(nearest["dist_km"]),
                "near_prev_p": float(nearest["prev_p_any"]), "near_real_p": float(nearest["Modal_Price"]),
                "switched": switched, "nrp_gain": gain,
                "nrp_est_diff": float(pick["nrp_est"] - nearest["nrp_est"]),
            })
        sim_df = pd.DataFrame(sim_rows)
        if c_rate == BASE_RATE:
            detail_base = sim_df.copy()

        for crop in TARGET_CROPS:
            s = sim_df[sim_df["Commodity"] == crop]
            if len(s) == 0:
                continue
            # Date-averaged paired t-test (prevents same-day variety overlap from inflating n)
            daily_g = s.groupby("Price Date")["nrp_gain"].mean()
            t_st, p_val = stats.ttest_1samp(daily_g.values, 0.0) if len(daily_g) >= 5 and daily_g.std(ddof=1) > 0 else (np.nan, np.nan)
            sw = s[s["switched"]]
            sweep_rows.append({
                "Crop": crop, "c_Rs_km_qtl": c_rate,
                "n_var_dates": len(s), "T_dates": int(len(daily_g)),
                "switch_%": round(float(s["switched"].mean() * 100.0), 1),
                "mean_gain_Rs": round(float(s["nrp_gain"].mean()), 1),
                "median_gain_Rs": round(float(s["nrp_gain"].median()), 1),
                "p_date_avg": round(float(p_val), 4) if np.isfinite(p_val) else np.nan,
                "win_when_switch_%": round(float((sw["nrp_gain"] > 0).mean() * 100.0), 1) if len(sw) > 0 else np.nan,
                "avg_pick_km": round(float(s["pick_dist"].mean()), 0),
                "avg_near_km": round(float(s["near_dist"].mean()), 0),
            })

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(OUT_DIR / "week3_spatial_freight_sweep.csv", index=False)
    for crop in TARGET_CROPS:
        print(f"\n  --- {crop} (Freight sweep: gain vs nearest active market, same variety) ---")
        print(sweep_df[sweep_df["Crop"] == crop].drop(columns=["Crop"]).to_string(index=False))

    # 5. Also report top winning markets + Top 10 largest gains at c=2.0 (spot-check for hidden typos)
    detail_base.to_csv(OUT_DIR / "week3_spatial_exante_base_c2.csv", index=False)
    print("\n=== 4. BASE c=2.0: TOP RECOMMENDED MARKETS & BIGGEST GAINS (TYPO CHECK) ===")
    for crop in TARGET_CROPS:
        s = detail_base[detail_base["Commodity"] == crop]
        if len(s) == 0:
            continue
        print(f"\n  {crop} top 5 picked markets (n={len(s)}): {s['pick_mkt'].value_counts().head(5).to_dict()}")
        top_g = s.sort_values("nrp_gain", ascending=False).head(5)[
            ["Price Date", "Variety", "near_mkt", "near_real_p", "pick_mkt", "pick_dist", "pick_real_p", "nrp_gain"]
        ].copy()
        top_g["Price Date"] = top_g["Price Date"].dt.strftime("%Y-%m-%d")
        print("  Top 5 largest NRP gains (verify real vs typo):")
        print(top_g.to_string(index=False))

    # 6. Latest-date snapshot: Old mixed-variety market.py style vs Same-variety NRP (c=2.0, <=14d stale)
    print("\n=== 5. LATEST-DATE SNAPSHOT: MIXED-VARIETY (old market.py) vs SAME-VARIETY ===")
    for crop in TARGET_CROPS:
        c_df = df[df["Commodity"] == crop].copy()
        max_dt = c_df["Price Date"].max()
        fresh = c_df[(max_dt - c_df["Price Date"]).dt.days <= 14].copy()
        fresh["nrp"] = fresh["Modal_Price"] - BASE_RATE * fresh["dist_km"]
        old_pick = fresh.sort_values("Price Date").groupby("Market Name").last().reset_index()
        old_pick["nrp"] = old_pick["Modal_Price"] - BASE_RATE * old_pick["dist_km"]
        old_top = old_pick.sort_values("nrp", ascending=False).iloc[0]
        print(f"\n  {crop} (max_date={max_dt.date()}):")
        print(f"    Mixed-variety top (old logic): {old_top['Market Name']} [{old_top['Variety']}] | Gross=Rs.{old_top['Modal_Price']:.0f} | d={old_top['dist_km']:.0f}km | NRP=Rs.{old_top['nrp']:.0f}")
        for var, gv in fresh.groupby("Variety"):
            if gv["Market Name"].nunique() < 2:
                continue
            lat_v = gv.sort_values("Price Date").groupby("Market Name").last().reset_index()
            lat_v["nrp"] = lat_v["Modal_Price"] - BASE_RATE * lat_v["dist_km"]
            top_v = lat_v.sort_values("nrp", ascending=False).iloc[0]
            near_v = lat_v.sort_values("dist_km").iloc[0]
            print(f"    Same-variety '{var}' ({len(lat_v)} mkts): Best={top_v['Market Name']} (Rs.{top_v['nrp']:.0f}, {top_v['dist_km']:.0f}km) vs Nearest={near_v['Market Name']} (Rs.{near_v['nrp']:.0f}, {near_v['dist_km']:.0f}km)")

    print("\nSaved CSVs:")
    for fn in [
        "week3_spatial_excluded_rows.csv",
        "week3_spatial_expost_dispersion.csv",
        "week3_spatial_freight_sweep.csv",
        "week3_spatial_exante_base_c2.csv",
    ]:
        print(" ", OUT_DIR / fn)


if __name__ == "__main__":
    main()
