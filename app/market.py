import pandas as pd

# Default illustrative agricultural freight rate (Rs. per quintal per km)
DEFAULT_TRANSPORT_RATE_PER_KM = 2.0
DEFAULT_MANDI_FEE_RATE = 0.015
DEFAULT_STALENESS_LIMIT_DAYS = 14

# Hand-entered road distances (km) from the Bengaluru-Ramanagara production centroid.
# Defines 66 Karnataka APMC keys (covers all 51 unique markets in panel_clean.csv with 0 fallbacks).
MARKET_DISTANCES_KM = {
    "Ramanagara": 15,
    "Channapatna": 25,
    "Bangalore": 35,
    "Maddur": 42,
    "Mandya": 62,
    "Doddaballa Pur": 72,
    "Malur": 82,
    "Tumkur": 88,
    "Chickballapur": 95,
    "Kolar": 102,
    "Mysore": 110,
    "Chintamani": 115,
    "Channarayapatna": 122,
    "Madhugiri": 130,
    "Nanjangud": 138,
    "Tiptur": 155,
    "Hassan": 165,
    "Arsikere": 185,
    # Central Karnataka
    "Chitradurga": 218,
    "Challakere": 238,
    "Davangere": 265,
    "Bhadravati": 278,
    "Shimoga": 295,
    "Harihar": 300,
    # North Karnataka & Hyderabad-Karnataka Belt
    "Bellary": 320,
    "Hospet": 340,
    "Sagar": 370,
    "Koppal": 375,
    "Gangavathi": 385,
    "Sindhanur": 405,
    "Hubli (Amaragol)": 415,
    "Dharwar": 432,
    "Raichur": 435,
    "Bailhongal": 475,
    "Bagalkot": 482,
    "Belgaum": 505,
    "Yadgir": 510,
    "Bijapur": 525,
    "Jamkhandi": 542,
    "Gulbarga": 575,
    "Bidar": 670,
    # Additional Karnataka markets mapped from Ramanagara centroid
    "Arakalgud": 170,
    "Bagepalli": 156,
    "Bagalkot(Bilagi)": 490,
    "Bangarpet": 137,
    "Belur": 197,
    "Binny Mill (F&V), Bangalore": 45,
    "Chikkamagalore": 220,
    "Gadag": 432,
    "Gowribidanoor": 134,
    "Haveri": 352,
    "Holalkere": 228,
    "Hoskote": 76,
    "Humanabad": 704,
    "Hunsur": 128,
    "K.R. Pet": 218,
    "K.R.Nagar": 124,
    "Kadur": 213,
    "Kanakapura": 28,
    "Mulabagilu": 85,
    "Nagamangala": 77,
    "Ranebennur": 320,
    "Srinivasapur": 157,
    "T. Narasipura": 89,
    "Tarikere": 244,
    "Udupi": 379,
}

# Case-insensitive lookup dictionary
NORMALIZED_DISTANCES = {k.strip().lower(): v for k, v in MARKET_DISTANCES_KM.items()}

# Spelling variants appearing in AGMARKNET CSV referring to the same APMC yard
NAME_ALIASES = {
    "arasikere": "arsikere",
    "bagalakot": "bagalkot",
    "chickkaballapura": "chickballapur",
    "channapatana": "channapatna",
    "mysore (bandipalya)": "mysore",
}
for _alias, _canonical in NAME_ALIASES.items():
    if _canonical in NORMALIZED_DISTANCES:
        NORMALIZED_DISTANCES[_alias] = NORMALIZED_DISTANCES[_canonical]

STATE_MEDIAN_DISTANCE_KM = 265


def resolve_distance(market_name):
    cleaned = str(market_name).strip().lower()
    if cleaned in NORMALIZED_DISTANCES:
        return float(NORMALIZED_DISTANCES[cleaned]), False
    return float(STATE_MEDIAN_DISTANCE_KM), True


def exclude_verified_spatial_errors(df):
    """Excludes the 2 verified isolated Madhugiri Onion clerical errors (Rs.10k / Rs.12.5k)."""
    dt = pd.to_datetime(df["Price Date"])
    bad = (
        (df["Commodity"] == "Onion")
        & (df["Market Name"] == "Madhugiri")
        & (
            ((dt == "2024-05-15") & (df["Modal_Price"] >= 9999))
            | ((dt == "2024-05-22") & (df["Modal_Price"] >= 12499))
        )
    )
    return df[~bad].copy()


def get_best_market_analysis(
    df,
    crop,
    variety=None,
    transport_rate=DEFAULT_TRANSPORT_RATE_PER_KM,
    fee_rate=DEFAULT_MANDI_FEE_RATE,
    switch_surcharge=0.0,
    staleness_limit_days=DEFAULT_STALENESS_LIMIT_DAYS,
    top_n=10,
):
    """
    Ranks Karnataka APMC markets by Net Realized Price (NRP) using exact
    same-(Commodity, Variety) matching:
        NRP = (1 - fee_rate) * Modal_Price - transport_rate * Distance_km - switch_cost
    where switch_cost applies only to markets other than the nearest active mandi.
    """
    work = exclude_verified_spatial_errors(df)
    work["Price Date"] = pd.to_datetime(work["Price Date"])
    market_col = "Market Name" if "Market Name" in work.columns else "Market"

    crop_df = work[work["Commodity"] == crop].copy()
    if crop_df.empty:
        raise ValueError(f"No rows found for crop: {crop}")

    if "Variety" in crop_df.columns:
        if variety is None:
            variety = crop_df["Variety"].value_counts().index[0]
        crop_df = crop_df[crop_df["Variety"] == variety].copy()
        if crop_df.empty:
            raise ValueError(f"No rows found for {crop} [{variety}]")

    latest = (
        crop_df.sort_values("Price Date")
        .groupby(market_col, as_index=False)
        .last()
    )

    ref_date = crop_df["Price Date"].max()
    latest = latest[
        (ref_date - latest["Price Date"]).dt.days <= staleness_limit_days
    ].reset_index(drop=True)

    dists = latest[market_col].apply(resolve_distance)
    latest["Distance (km)"] = [d[0] for d in dists]
    latest["Fallback_Dist"] = [d[1] for d in dists]

    nearest_idx = latest["Distance (km)"].idxmin()
    nearest_market = str(latest.loc[nearest_idx, market_col])

    latest["Switch Cost (₹/Qtl)"] = [
        0.0 if str(m) == nearest_market else float(switch_surcharge)
        for m in latest[market_col]
    ]
    latest["Transport Cost (₹/Qtl)"] = (
        latest["Distance (km)"] * float(transport_rate)
    ).round(2)
    latest["Mandi Fee (₹/Qtl)"] = (
        latest["Modal_Price"] * float(fee_rate)
    ).round(2)
    latest["Net Price (₹/Qtl)"] = (
        latest["Modal_Price"] * (1.0 - float(fee_rate))
        - latest["Transport Cost (₹/Qtl)"]
        - latest["Switch Cost (₹/Qtl)"]
    ).round(2)

    latest = latest.sort_values(
        ["Net Price (₹/Qtl)", "Distance (km)"], ascending=[False, True]
    ).reset_index(drop=True)

    best_row = latest.iloc[0]
    nearest_row = latest[latest[market_col] == nearest_market].iloc[0]
    highest_nom_row = latest.sort_values(
        ["Modal_Price", "Distance (km)"], ascending=[False, True]
    ).iloc[0]

    display = latest[[
        market_col,
        "Price Date",
        "Distance (km)",
        "Modal_Price",
        "Transport Cost (₹/Qtl)",
        "Mandi Fee (₹/Qtl)",
        "Switch Cost (₹/Qtl)",
        "Net Price (₹/Qtl)",
    ]].head(top_n).copy()
    display["Price Date"] = display["Price Date"].dt.strftime("%Y-%m-%d")
    display.columns = [
        "Market",
        "Quote Date",
        "Distance (km)",
        "Gross Price (₹/Qtl)",
        "Freight (₹/Qtl)",
        "Mandi Fee (₹/Qtl)",
        "Switch Cost (₹/Qtl)",
        "Net Realized Price (₹/Qtl)",
    ]

    summary = {
        "variety": variety,
        "ref_date": ref_date,
        "n_active_markets": int(len(latest)),
        "best_market": str(best_row[market_col]),
        "best_net_price": float(best_row["Net Price (₹/Qtl)"]),
        "best_dist_km": float(best_row["Distance (km)"]),
        "nearest_market": nearest_market,
        "nearest_net_price": float(nearest_row["Net Price (₹/Qtl)"]),
        "gain_vs_nearest": float(best_row["Net Price (₹/Qtl)"] - nearest_row["Net Price (₹/Qtl)"]),
        "highest_nominal_market": str(highest_nom_row[market_col]),
        "highest_nominal_net_price": float(highest_nom_row["Net Price (₹/Qtl)"]),
        "gain_vs_highest_nominal": float(
            best_row["Net Price (₹/Qtl)"] - highest_nom_row["Net Price (₹/Qtl)"]
        ),
        "n_fallback_dist": int(latest["Fallback_Dist"].sum()),
    }

    return summary, display
