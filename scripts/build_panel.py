import pathlib
import numpy as np
import pandas as pd

RAW_PATH = pathlib.Path(r"data\Raw Data\Agriculture_price_dataset.csv")
OUT_PROC = pathlib.Path(r"data\Processed Data")
OUT_AUDIT = pathlib.Path("outputs")
OUT_PROC.mkdir(parents=True, exist_ok=True)
OUT_AUDIT.mkdir(parents=True, exist_ok=True)

TARGET_CROPS = ["Onion", "Potato", "Tomato"]
MIN_VALID_PRICE = 200.0   # Rs/quintal (Rs 2/kg wholesale) floor to drop likely Rs/kg errors
REVERSAL_FACTOR = 3.0     # Isolated single-day >=3x jump & snap-back (or 3x drop & snap-back)


def main():
    raw = pd.read_csv(RAW_PATH, low_memory=False)
    for col in ["STATE", "District Name", "Market Name", "Commodity", "Variety", "Grade", "Price Date"]:
        raw[col] = raw[col].astype(str).str.strip()

    # Filter Karnataka + target commodities
    df = raw[(raw["STATE"].str.lower() == "karnataka") & (raw["Commodity"].isin(TARGET_CROPS))].copy()

    # Explicit date parsing (verified %m/%d/%Y on raw file)
    df["Price Date"] = pd.to_datetime(df["Price Date"], format="%m/%d/%Y", errors="coerce")
    n_bad_dates = int(df["Price Date"].isna().sum())
    assert n_bad_dates == 0, f"Found {n_bad_dates} unparseable dates!"

    funnel = []

    def log_stage(stage_name, frame):
        for c in TARGET_CROPS:
            sub = frame[frame["Commodity"] == c]
            funnel.append({
                "stage": stage_name,
                "commodity": c,
                "rows": len(sub),
                "unique_dates": int(sub["Price Date"].nunique()),
                "unique_markets": int(sub["Market Name"].nunique()),
                "unique_series": int(sub.groupby(["Market Name", "Variety"]).ngroups) if len(sub) else 0,
            })

    log_stage("0_raw_ka", df)

    # Stage 1: drop NaN / <=0 / inverted Min>Modal or Modal>Max
    bad_basic = (
        df["Modal_Price"].isna()
        | (df["Modal_Price"] <= 0)
        | (df["Min_Price"] > df["Modal_Price"])
        | (df["Modal_Price"] > df["Max_Price"])
    )
    df = df[~bad_basic].copy()
    log_stage("1_valid_positive_ordered", df)

    # Stage 2: drop likely Rs/kg unit errors (< Rs 200/quintal)
    dropped_unit = df[df["Modal_Price"] < MIN_VALID_PRICE].copy()
    dropped_unit.sort_values(["Commodity", "Market Name", "Price Date"]).to_csv(
        OUT_AUDIT / "audit_dropped_unit_errors.csv", index=False
    )
    df = df[df["Modal_Price"] >= MIN_VALID_PRICE].copy()
    log_stage("2_drop_lt_200_unit_err", df)

    # Stage 3: check & deduplicate exact (Commodity, Market Name, Variety, Price Date)
    dup_mask = df.duplicated(subset=["Commodity", "Market Name", "Variety", "Price Date"], keep=False)
    n_dup_rows = int(dup_mask.sum())
    print(f"Duplicate (Commodity, Market, Variety, Date) rows before dedup: {n_dup_rows}")
    if n_dup_rows > 0:
        print("  (Inspecting grades in duplicates:", df[dup_mask]["Grade"].value_counts().to_dict(), ")")

    df = (
        df.groupby(["STATE", "District Name", "Market Name", "Commodity", "Variety", "Price Date"], as_index=False)
        .agg(
            Grade=("Grade", lambda s: ",".join(sorted(set(s)))),
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max"),
            Modal_Price=("Modal_Price", "median"),
            n_merged_rows=("Modal_Price", "size"),
        )
    )
    df["series_id"] = df["Commodity"] + " | " + df["Market Name"] + " | " + df["Variety"]
    log_stage("3_dedup_mkt_variety_date", df)

    # Stage 4: flag isolated >=3x single-day reversals within each (Commodity, Market, Variety)
    df = df.sort_values(["series_id", "Price Date"]).reset_index(drop=True)
    grp = df.groupby("series_id")["Modal_Price"]
    df["prev_p"] = grp.shift(1)
    df["next_p"] = grp.shift(-1)

    cond_hi = (df["Modal_Price"] >= REVERSAL_FACTOR * df["prev_p"]) & (df["Modal_Price"] >= REVERSAL_FACTOR * df["next_p"])
    cond_lo = (df["Modal_Price"] * REVERSAL_FACTOR <= df["prev_p"]) & (df["Modal_Price"] * REVERSAL_FACTOR <= df["next_p"])
    df["is_isolated_3x_reversal"] = (cond_hi | cond_lo).fillna(False)

    reversals = df[df["is_isolated_3x_reversal"]].copy()
    reversals.to_csv(OUT_AUDIT / "audit_flagged_reversals.csv", index=False)

    # Stage 5: cross-market ratio check (catches single-row anomalies like Madhugiri Onion Rs 12,500)
    date_stats = (
        df.groupby(["Commodity", "Price Date"])["Modal_Price"]
        .agg(same_date_median="median", same_date_n_series="count")
        .reset_index()
    )
    df = df.merge(date_stats, on=["Commodity", "Price Date"], how="left")
    df["cross_mkt_ratio"] = df["Modal_Price"] / df["same_date_median"]

    # Save full flagged file (for robustness check later)
    df_all = df.drop(columns=["prev_p", "next_p"]).copy()
    df_all["Price Date"] = df_all["Price Date"].dt.strftime("%Y-%m-%d")
    df_all.to_csv(OUT_PROC / "panel_all_with_flags.csv", index=False)

    # Build main clean panel (remove isolated >=3x reversals; keep real sustained spikes)
    clean = df[~df["is_isolated_3x_reversal"]].drop(columns=["prev_p", "next_p"]).copy()
    clean = clean.sort_values(["series_id", "Price Date"]).reset_index(drop=True)
    log_stage("4_drop_isolated_3x_rev", clean)

    # Recompute cross-market ratio on clean panel (accurate for spatial audit)
    clean = clean.drop(columns=["same_date_median", "same_date_n_series", "cross_mkt_ratio"])
    ds_clean = (
        clean.groupby(["Commodity", "Price Date"])["Modal_Price"]
        .agg(same_date_median="median", same_date_n_series="count")
        .reset_index()
    )
    clean = clean.merge(ds_clean, on=["Commodity", "Price Date"], how="left")
    clean["cross_mkt_ratio"] = clean["Modal_Price"] / clean["same_date_median"]

    # Real-trading-day lag gap & log-return (NO forward/back filling!)
    clean["prev_price"] = clean.groupby("series_id")["Modal_Price"].shift(1)
    clean["gap_days"] = clean.groupby("series_id")["Price Date"].diff().dt.days
    clean["log_price"] = np.log(clean["Modal_Price"])
    clean["log_return"] = clean.groupby("series_id")["log_price"].diff()

    # Cyclical calendar features
    month = clean["Price Date"].dt.month
    dow = clean["Price Date"].dt.dayofweek
    clean["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    clean["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    clean["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    clean["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    # Series-level stats
    clean["series_n_days"] = clean.groupby("series_id")["Price Date"].transform("count")

    # Save series summary
    summary = (
        clean.groupby(["Commodity", "Market Name", "District Name", "Variety", "series_id"], as_index=False)
        .agg(
            n_days=("Price Date", "count"),
            start_date=("Price Date", "min"),
            end_date=("Price Date", "max"),
            median_price=("Modal_Price", "median"),
            max_price=("Modal_Price", "max"),
            pct_gap_le_7=("gap_days", lambda s: float((s.dropna() <= 7).mean() * 100) if s.notna().any() else 0.0),
        )
        .sort_values(["Commodity", "n_days"], ascending=[True, False])
    )
    summary["start_date"] = summary["start_date"].dt.strftime("%Y-%m-%d")
    summary["end_date"] = summary["end_date"].dt.strftime("%Y-%m-%d")
    summary.to_csv(OUT_AUDIT / "series_summary.csv", index=False)

    # Save funnel & clean panel
    funnel_df = pd.DataFrame(funnel)
    funnel_df.to_csv(OUT_AUDIT / "cleaning_funnel.csv", index=False)

    clean_out = clean.copy()
    clean_out["Price Date"] = clean_out["Price Date"].dt.strftime("%Y-%m-%d")
    clean_out.to_csv(OUT_PROC / "panel_clean.csv", index=False)

    # ---- PRINT REPORTS ----
    print("\n=== CLEANING FUNNEL ===")
    print(funnel_df.to_string(index=False))

    print("\n=== CROSS-MARKET EXTREME CHECK (ratio >= 3.0x or <= 0.33x, >=3 active series) ===")
    cm_ext = clean[
        (clean["same_date_n_series"] >= 3)
        & ((clean["cross_mkt_ratio"] >= 3.0) | (clean["cross_mkt_ratio"] <= 1.0 / 3.0))
    ].sort_values("cross_mkt_ratio", ascending=False)
    print(f"Found {len(cm_ext)} rows:")
    if len(cm_ext) > 0:
        cols = ["Price Date", "Commodity", "Market Name", "Variety", "Modal_Price", "same_date_median", "cross_mkt_ratio", "series_n_days"]
        tmp = cm_ext[cols].copy()
        tmp["Price Date"] = tmp["Price Date"].dt.strftime("%Y-%m-%d")
        print(tmp.head(20).to_string(index=False))

    print("\n=== GAP-DAY DISTRIBUTION BETWEEN CONSECUTIVE REAL TRADING DAYS ===")
    for c in TARGET_CROPS:
        g = clean.loc[(clean["Commodity"] == c) & (clean["gap_days"].notna()), "gap_days"]
        bins = pd.cut(g, bins=[0, 1, 3, 7, 14, 9999], labels=["1d", "2-3d", "4-7d", "8-14d", ">14d"])
        pct = (bins.value_counts(normalize=True).sort_index() * 100).round(1)
        print(f"  {c} (n={len(g)} returns): " + " | ".join([f"{k}: {v}%" for k, v in pct.items()]))

    print("\n=== FORECAST PANEL COUNTS BY MIN REAL TRADING DAYS (series_id) ===")
    for c in TARGET_CROPS:
        sc = summary[summary["Commodity"] == c]
        print(f"\n  {c}:")
        for k in [50, 60, 80, 100, 150, 200]:
            kept = sc[sc["n_days"] >= k]
            print(f"    >= {k:3d} days: {len(kept):2d} series | {kept['n_days'].sum():5d} obs | {kept['Market Name'].nunique():2d} unique mkts")

    print("\nSaved:")
    print(" ", OUT_PROC / "panel_clean.csv")
    print(" ", OUT_PROC / "panel_all_with_flags.csv")
    print(" ", OUT_AUDIT / "cleaning_funnel.csv")
    print(" ", OUT_AUDIT / "series_summary.csv")
    print(" ", OUT_AUDIT / "audit_dropped_unit_errors.csv")
    print(" ", OUT_AUDIT / "audit_flagged_reversals.csv")


if __name__ == "__main__":
    main()
