import pathlib
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, ".")
from app.market import NORMALIZED_DISTANCES, STATE_MEDIAN_DISTANCE_KM

CLEAN_PATH = pathlib.Path(r"data\Processed Data\panel_clean.csv")
DELAYED_PATH = pathlib.Path(r"outputs\pre_week4_delayed_oof.csv")
OUT_DIR = pathlib.Path("outputs")

TARGET_CROPS = ["Onion", "Potato", "Tomato"]
BASE_COSTS = {
    "Onion":  (1.0, 0.002, 0.015),
    "Potato": (1.0, 0.002, 0.015),
    "Tomato": (2.0, 0.020, 0.015),
}
C_ASSUMED_GRID = [0.0, 1.0, 2.0, 3.0, 4.0]
C_TRUE_GRID = [1.0, 2.0, 3.0, 4.0]


def prep_candidates(frame):
    f = frame.sort_values(["series_id", "Price Date"]).reset_index(drop=True)
    f["prev_dt"] = f.groupby("series_id")["Price Date"].shift(1)
    f["prev_p"] = f.groupby("series_id")["Modal_Price"].shift(1)
    f["age"] = (f["Price Date"] - f["prev_dt"]).dt.days
    cand = f[f["age"].between(1, 7)].copy()
    cand = cand[
        cand.groupby(["Commodity", "Variety", "Price Date"])["Market Name"].transform("nunique") >= 2
    ].copy()
    return cand


def eval_3way(cand, c_true=2.0, c_assumed=2.0, fee=0.0, switch_fix=0.0):
    rows = []
    for (crop, var, dt), g in cand.groupby(["Commodity", "Variety", "Price Date"]):
        near = g.sort_values("dist_km").iloc[0]
        is_far = (g["Market Name"] != near["Market Name"]).values

        # Realized net price at true c, fee, and per-trip switch cost
        real_all = (1.0 - fee) * g["Modal_Price"].values - c_true * g["dist_km"].values - np.where(is_far, switch_fix, 0.0)
        near_real = float((1.0 - fee) * near["Modal_Price"] - c_true * near["dist_km"])

        # Strategy 1: Nearest (baseline)
        # Strategy 2: Highest Nominal prior quote (ignores freight & switch cost)
        idx_hi = g.sort_values(["prev_p", "dist_km"], ascending=[False, True]).index[0]
        pos_hi = g.index.get_loc(idx_hi)
        hi_real = float(real_all[pos_hi])
        hi_sw = bool(is_far[pos_hi])
        hi_km = float(g.iloc[pos_hi]["dist_km"])

        # Strategy 3: NRP-Ranked using assumed c (subtracts fee & switch_fix ex-ante)
        est_all = (1.0 - fee) * g["prev_p"].values - c_assumed * g["dist_km"].values - np.where(is_far, switch_fix, 0.0)
        tmp = g.assign(_est=est_all)
        idx_nrp = tmp.sort_values(["_est", "dist_km"], ascending=[False, True]).index[0]
        pos_nrp = g.index.get_loc(idx_nrp)
        nrp_real = float(real_all[pos_nrp])
        nrp_sw = bool(is_far[pos_nrp])
        nrp_km = float(g.iloc[pos_nrp]["dist_km"])

        rows.append({
            "Crop": crop, "Price Date": dt,
            "near_real": near_real, "hi_real": hi_real, "nrp_real": nrp_real,
            "nrp_vs_near": nrp_real - near_real,
            "hi_vs_near": hi_real - near_real,
            "nrp_vs_hi": nrp_real - hi_real,
            "hi_sw": hi_sw, "nrp_sw": nrp_sw,
            "hi_km": hi_km, "nrp_km": nrp_km, "near_km": float(near["dist_km"]),
        })
    return pd.DataFrame(rows)


def paired_p(df_crop, col):
    dg = df_crop.groupby("Price Date")[col].mean()
    if len(dg) < 5 or dg.std(ddof=1) == 0:
        return np.nan
    _, pv = stats.ttest_1samp(dg.values, 0.0)
    return float(pv)


def main():
    clean = pd.read_csv(CLEAN_PATH)
    clean["Price Date"] = pd.to_datetime(clean["Price Date"])
    clean["dist_km"] = clean["Market Name"].apply(
        lambda m: float(NORMALIZED_DISTANCES.get(str(m).strip().lower(), STATE_MEDIAN_DISTANCE_KM))
    )

    # Exclude 2 verified Madhugiri Onion clerical errors
    mad_excl = (
        (clean["Commodity"] == "Onion") & (clean["Market Name"] == "Madhugiri")
        & (((clean["Price Date"] == "2024-05-15") & (clean["Modal_Price"] >= 9999))
           | ((clean["Price Date"] == "2024-05-22") & (clean["Modal_Price"] >= 12499)))
    )
    sp_base = clean[~mad_excl].copy().sort_values(["series_id", "Price Date"]).reset_index(drop=True)

    # Tight 2.5x filter (same as pre_week4_checks.py)
    grp = sp_base.groupby("series_id")["Modal_Price"]
    prev_p, next_p = grp.shift(1), grp.shift(-1)
    rev25 = (
        ((sp_base["Modal_Price"] >= 2.5 * prev_p) & (sp_base["Modal_Price"] >= 2.5 * next_p))
        | ((sp_base["Modal_Price"] * 2.5 <= prev_p) & (sp_base["Modal_Price"] * 2.5 <= next_p))
    ).fillna(False)
    sv = sp_base.groupby(["Commodity", "Variety", "Price Date"])["Modal_Price"].agg(sv_med="median", sv_n="count").reset_index()
    sp_tmp = sp_base.merge(sv, on=["Commodity", "Variety", "Price Date"], how="left")
    cm25 = (sp_tmp["sv_n"] >= 3) & ((sp_tmp["Modal_Price"] > 2.5 * sp_tmp["sv_med"]) | (sp_tmp["Modal_Price"] < 0.4 * sp_tmp["sv_med"]))
    sp_tight = sp_base[~(rev25 | cm25)].copy()

    cand_base = prep_candidates(sp_base)
    cand_tight = prep_candidates(sp_tight)

    # 1. 3-Way Comparison at true c = 2.0 (Nearest vs Highest Nominal vs NRP-Ranked)
    print("=== 1. 3-WAY SPATIAL COMPARISON (REALIZED AT TRUE c=2.0/km/qtl, EX-ANTE 1..7d) ===")
    three_rows = []
    for fname, cand, fee, sw_fix in [
        ("Baseline_0fee_0sw",   cand_base,  0.000,  0.0),
        ("Baseline_1.5f_50sw",  cand_base,  0.015, 50.0),
        ("Tight2.5x_0fee_0sw",  cand_tight, 0.000,  0.0),
        ("Tight2.5x_1.5f_50sw", cand_tight, 0.015, 50.0),
    ]:
        sim = eval_3way(cand, c_true=2.0, c_assumed=2.0, fee=fee, switch_fix=sw_fix)
        for crop in TARGET_CROPS:
            s = sim[sim["Crop"] == crop]
            three_rows.append({
                "Config": fname, "Crop": crop, "n": len(s),
                "HiNom_vs_Near": round(s["hi_vs_near"].mean(), 1),
                "NRP_vs_Near": round(s["nrp_vs_near"].mean(), 1),
                "NRP_vs_HiNom": round(s["nrp_vs_hi"].mean(), 1),
                "p_NRP_vs_Hi": round(paired_p(s, "nrp_vs_hi"), 4),
                "p_NRP_vs_Near": round(paired_p(s, "nrp_vs_near"), 4),
                "Hi_km": round(s["hi_km"].mean(), 0),
                "NRP_km": round(s["nrp_km"].mean(), 0),
                "Hi_sw%": round(s["hi_sw"].mean() * 100, 1),
                "NRP_sw%": round(s["nrp_sw"].mean() * 100, 1),
            })
    three_df = pd.DataFrame(three_rows)
    three_df.to_csv(OUT_DIR / "pre_week4_spatial_3way.csv", index=False)
    print(three_df.to_string(index=False))

    # 2. Assumed c vs True c sweep (Baseline_no_Madhugiri, 1.5% fee, 0 switch_fix; c_assumed=0 => Highest Nominal)
    print("\n=== 2. ASSUMED c vs TRUE c SWEEP (mean NRP gain vs Nearest, Rs/qtl | Baseline, 1.5% fee) ===")
    print("Note: c_assumed=0.0 ranks purely by Highest Nominal prior quote.")
    grid_rows = []
    for c_true in C_TRUE_GRID:
        for c_ass in C_ASSUMED_GRID:
            sim = eval_3way(cand_base, c_true=c_true, c_assumed=c_ass, fee=0.015, switch_fix=0.0)
            for crop in TARGET_CROPS:
                s = sim[sim["Crop"] == crop]
                grid_rows.append({
                    "Crop": crop, "c_true": c_true, "c_assumed": c_ass,
                    "gain_vs_Near": round(s["nrp_vs_near"].mean(), 1),
                    "p_vs_Near": round(paired_p(s, "nrp_vs_near"), 4),
                })
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(OUT_DIR / "pre_week4_spatial_c_grid.csv", index=False)
    for crop in TARGET_CROPS:
        print(f"\n  --- {crop} (rows = c_true, cols = c_assumed) ---")
        piv = grid_df[grid_df["Crop"] == crop].pivot(index="c_true", columns="c_assumed", values="gain_vs_Near")
        print(piv.to_string())

    # 3. Delayed-execution NHR check at theta = 0 vs theta = 50 (is it actually a low-trigger safeguard?)
    print("\n=== 3. DELAYED-EXECUTION NHR: theta=0 vs theta=50 (gap_next <= 3, Base Costs) ===")
    del_oof = pd.read_csv(DELAYED_PATH)
    del_oof["Price Date"] = pd.to_datetime(del_oof["Price Date"])
    for crop in TARGET_CROPS:
        s_d, d_d, fee = BASE_COSTS[crop]
        s = del_oof[(del_oof["Commodity"] == crop) & (del_oof["gap_next"] <= 3)].copy()
        cost = (s_d + d_d * s["Modal_Price"].values) * s["gap_next"].values
        nhr_r = (1.0 - fee) * (s["next_price"].values - s["Modal_Price"].values) - cost
        p_next = s["Modal_Price"].values * np.exp(s["pred_r_next_OLS"].values)
        nhr_p = (1.0 - fee) * (p_next - s["Modal_Price"].values) - cost
        s["_aw"] = nhr_r
        d_aw = s.groupby("Price Date")["_aw"].mean()
        for th in [0.0, 50.0]:
            w = nhr_p > th
            g = np.where(w, nhr_r, 0.0)
            s["_g"] = g
            dg = s.groupby("Price Date")["_g"].mean()
            p_sell = stats.ttest_1samp(dg.values, 0.0)[1] if len(dg) >= 5 and dg.std(ddof=1) > 0 else 1.0
            dw = dg - d_aw
            p_wait = stats.ttest_1samp(dw.values, 0.0)[1] if len(dw) >= 5 and dw.std(ddof=1) > 0 else 1.0
            print(
                f"  {crop:6s} theta={th:2.0f} (n={len(s):4d}) | AW={nhr_r.mean():+.1f} | "
                f"wait={w.mean()*100:4.1f}% | gain={g.mean():+.1f} (pSell={p_sell:.4f}, pWait={p_wait:.4f})"
            )

    print("\nSaved:")
    print(" ", OUT_DIR / "pre_week4_spatial_3way.csv")
    print(" ", OUT_DIR / "pre_week4_spatial_c_grid.csv")


if __name__ == "__main__":
    main()
