import pathlib
import pandas as pd
import streamlit as st

try:
    from market import get_best_market_analysis, DEFAULT_TRANSPORT_RATE_PER_KM
    from predict import (
        CUTOFFS,
        get_cost_params,
        get_crop_metadata,
        predict_next_trading_day,
    )
except ImportError:
    from app.market import get_best_market_analysis, DEFAULT_TRANSPORT_RATE_PER_KM
    from app.predict import (
        CUTOFFS,
        get_cost_params,
        get_crop_metadata,
        predict_next_trading_day,
    )

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "Processed Data" / "panel_clean.csv"

st.set_page_config(
    page_title="AI-Based Agricultural Decision Support System",
    layout="wide",
)


@st.cache_data
def load_clean_panel():
    df = pd.read_csv(DATA_PATH)
    df["Price Date"] = pd.to_datetime(df["Price Date"])
    return df


df_clean = load_clean_panel()


def fmt_rs(val, signed=False, decimals=2):
    val = float(val)
    if abs(val) < 0.5 * (10 ** (-decimals)):
        val = 0.0
    sign = "-" if val < 0 else ("+" if signed and val > 0 else "")
    return f"{sign}\u20b9{abs(val):,.{decimals}f}"

st.title("AI-Based Agricultural Decision Support System")
st.caption(
    "Karnataka APMC price forecasting (Global OLS on log-returns) and "
    "variety-aware, freight-adjusted market routing"
)
st.markdown("---")

# ----------------------------------------------------
# Sidebar / Controls
# ----------------------------------------------------
with st.sidebar:
    st.header("Inputs")
    crop = st.selectbox("Commodity", ["Onion", "Potato", "Tomato"])

    crop_meta = get_crop_metadata(crop)
    min_days = CUTOFFS[crop]
    crop_panel = df_clean[
        (df_clean["Commodity"] == crop) & (df_clean["series_n_days"] >= min_days)
    ].copy()

    # Build clean selector options ordered by number of trading days
    series_opts = (
        crop_panel.groupby(["Market Name", "Variety"], as_index=False)["Price Date"]
        .count()
        .rename(columns={"Price Date": "n_days"})
        .sort_values("n_days", ascending=False)
    )
    labels = [
        f"{r['Market Name']} — {r['Variety']} ({int(r['n_days'])} d)"
        for _, r in series_opts.iterrows()
    ]
    _var_mkts = crop_panel.groupby("Variety")["Market Name"].nunique()
    _multi = (series_opts["Variety"].map(_var_mkts) >= 3).tolist()
    _default_idx = next((i for i, ok in enumerate(_multi) if ok), 0)
    selected_idx = st.selectbox(
        f"Market & Variety (min {min_days} days)",
        range(len(labels)),
        index=_default_idx,
        format_func=lambda i: labels[i],
    )
    sel_market = str(series_opts.iloc[selected_idx]["Market Name"])
    sel_variety = str(series_opts.iloc[selected_idx]["Variety"])

    quantity = st.number_input("Quantity (Quintals)", min_value=1, value=100, step=10)
    default_prod = {"Onion": 1500, "Potato": 1000, "Tomato": 800}[crop]
    production_cost = st.number_input(
        "Production Cost (₹ / Qtl)", min_value=0, value=default_prod, step=50
    )

    st.markdown("---")
    st.subheader("Cost Assumptions")
    cp = get_cost_params(crop)
    hold_days = st.number_input(
        "Expected Gap to Next Auction (days)", min_value=1, max_value=7, value=1
    )
    s_day = st.number_input("Storage Cost s (₹/qtl/day)", min_value=0.0, value=float(cp["s_day"]), step=0.5)
    delta_pct = st.number_input(
        "Daily Shrinkage / Spoilage δ (%/day)", min_value=0.0, value=float(cp["delta_day"] * 100.0), step=0.1
    )
    fee_pct = st.number_input(
        "Mandi Fee / Cess f (%)", min_value=0.0, value=float(cp["fee"] * 100.0), step=0.5
    )
    theta_rs = st.number_input(
        "Confidence Filter θ (₹/qtl)", min_value=0.0, value=float(cp["theta"]), step=10.0
    )

    st.markdown("---")
    st.subheader("Spatial Routing")
    transport_rate = st.number_input(
        "Freight Rate c (₹/km/qtl)",
        min_value=0.0,
        value=float(DEFAULT_TRANSPORT_RATE_PER_KM),
        step=0.5,
    )
    switch_surcharge = st.number_input(
        "Per-Trip Switch Cost (₹/qtl)", min_value=0.0, value=0.0, step=10.0
    )
    staleness_days = st.number_input(
        "Max Quote Age (days)", min_value=1, max_value=30, value=14
    )

# ----------------------------------------------------
# Stale-Data Banner (especially Tomato ending 2023-11-06)
# ----------------------------------------------------
st.caption(
    f"**Historical demo:** prices come from the AGMARKNET archive (latest {crop} record: "
    f"{crop_meta['data_latest_date']}), not today's market."
)
if crop == "Tomato":
    st.warning(
        "**Stale Historical Window (Tomato):** Latest Karnataka Tomato record in this dataset is "
        f"**{crop_meta['data_latest_date']}** (5-month Jun–Nov 2023 surge window only). "
        "Out-of-sample, no learned model beat Naive persistence (R² ≤ 0), and the 12-month "
        "calendar term overfits the 5-month window. Tomato defaults conservatively to **SELL NOW**."
    )
else:
    st.info(
        f"**Historical Panel Snapshot ({crop}):** Clean AGMARKNET data covers "
        f"**{crop_meta['train_start']}** to **{crop_meta['data_latest_date']}** "
        f"({crop_meta['n_series']} qualifying series across {crop_meta['n_markets']} markets)."
    )

# ----------------------------------------------------
# Run Forecast for Selected (Market, Variety)
# ----------------------------------------------------
series_df = crop_panel[
    (crop_panel["Market Name"] == sel_market) & (crop_panel["Variety"] == sel_variety)
].copy()

quote = st.sidebar.number_input(
    "What-if: today's quoted price (Rs/qtl, 0 = use archive)", min_value=0.0, value=0.0, step=50.0
)
if quote > 0:
    _last = series_df.sort_values("Price Date").iloc[-1].copy()
    _last["Price Date"] = pd.Timestamp(_last["Price Date"]) + pd.Timedelta(days=1)
    _last["Modal_Price"] = float(quote)
    series_df = pd.concat([series_df, _last.to_frame().T], ignore_index=True)
    series_df["Modal_Price"] = series_df["Modal_Price"].astype(float)
    series_df["Price Date"] = pd.to_datetime(series_df["Price Date"])
    st.caption(
        "What-if mode: your typed quote is used as the latest price. "
        "This assumes you see this price before you commit to selling."
    )

res = predict_next_trading_day(series_df, crop)
p_now = res["latest_price"]
p_hat = res["pred_price"]
dt_str = res["latest_date"].strftime("%Y-%m-%d")
_age = (pd.Timestamp(crop_meta["data_latest_date"]) - res["latest_date"]).days
if _age > 14:
    st.warning(
        f"This series' last quote is {_age} days older than the newest {crop} data "
        f"({crop_meta['data_latest_date']}). Treat the forecast as a historical illustration."
    )
if crop != "Tomato" and res["last_gap_days"] > 7:
    st.warning(
        f"The prior trading gap in this series is {res['last_gap_days']} days (exceeds the 7-day "
        "evaluation cutoff). Reversal-driven forecasts across long gaps may be distorted."
    )

delta_frac = delta_pct / 100.0
fee_frac = fee_pct / 100.0
daily_carry_rs = s_day + delta_frac * p_now
total_carry_rs = daily_carry_rs * hold_days
fee_on_delta = fee_frac * (p_hat - p_now)
nhr = (1.0 - fee_frac) * (p_hat - p_now) - total_carry_rs

# Decision rule: Tomato defaults to SELL NOW (conservative fallback; Naive beats/ties all models)
if crop == "Tomato":
    directive = "SELL NOW"
    directive_note = (
        "Conservative fallback: Tomato learned models did not beat Naive persistence out-of-sample, "
        "and blind holding lost money during the post-surge Aug–Nov 2023 decline."
    )
elif nhr > theta_rs:
    directive = "WAIT"
    directive_note = (
        f"Projected net gain ({fmt_rs(nhr, signed=True)}/qtl) clears the ₹{theta_rs:.0f}/qtl confidence filter "
        f"after deducting ₹{total_carry_rs:.2f}/qtl carrying cost and {fee_pct:.1f}% fee on the price change."
    )
else:
    directive = "SELL NOW"
    directive_note = (
        f"Projected net return ({fmt_rs(nhr, signed=True)}/qtl) does not clear the ₹{theta_rs:.0f}/qtl confidence filter "
        f"(₹{total_carry_rs:.2f}/qtl carrying cost + {fee_pct:.1f}% fee on price change)."
    )

# ----------------------------------------------------
# Section 1: Forecast & NHR Directive
# ----------------------------------------------------
st.subheader(f"1. Next-Trading-Day Forecast — {sel_market} ({crop}, {sel_variety})")

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Prevailing Price ({dt_str})", fmt_rs(p_now))
if crop == "Tomato":
    c2.metric(
        "Next Trading Day (Fallback)",
        fmt_rs(p_now),
        delta="Naive (0.0%)",
        delta_color="off",
        delta_arrow="off", 
    )
    c3.metric(
        f"Daily Carry Cost ({hold_days}d)",
        f"{fmt_rs(daily_carry_rs)}/d",
        delta=f"Total {fmt_rs(total_carry_rs)}/qtl", delta_color="off", delta_arrow="off",
    )
    c4.metric(
        "NHR Decision Basis",
        "SELL NOW",
        delta="Raw OLS suppressed",
        delta_color="off",
        delta_arrow="off", 
    )
else:
    c2.metric(
        "Next Trading Day (OLS)",
        fmt_rs(p_hat),
        delta=f"{res['gross_change']:+.2f} ({res['pct_change']:+.2f}%)",
    )
    c3.metric(
        f"Daily Carry Cost ({hold_days}d)",
        f"{fmt_rs(daily_carry_rs)}/d",
        delta=f"Total {fmt_rs(total_carry_rs)}/qtl", delta_color="off", delta_arrow="off",
    )
    c4.metric(
        "Net Holding Return (NHR)",
        f"{fmt_rs(nhr, signed=True)}/qtl",
        delta=f"Filter θ = {fmt_rs(theta_rs, decimals=0)}", delta_color="off", delta_arrow="off",
    )

if directive == "WAIT":
    st.success(f"**Directive: {directive}** — {directive_note}")
else:
    st.error(f"**Directive: {directive}** — {directive_note}")

st.caption(
    "**Execution-timing note:** Forecasts target the **next observed trading day** (not necessarily "
    "tomorrow if the yard is closed). AGMARKNET publishes modal prices after auctions close. "
    "The 1-day reversal signal only applies if the prevailing price above is visible **before** "
    "you commit to selling; in our delayed-execution backtest (1-day publication lag), Onion and "
    "Potato holding gains were statistically indistinguishable from zero (+₹1.5 and +₹2.4/qtl). "
    "The **θ = ₹50/qtl** threshold acts as a **confidence filter** to avoid marginal holding calls — "
    "it does not shield against model error (OOF RMSE ≈ ₹273–₹331/qtl)."
)

for w in res["warnings"]:
    st.caption(f"Note: {w}")

# Compact lot-level arithmetic
with st.expander("Lot-Level Margin & Feature Diagnostics"):
    if crop == "Tomato":
        st.caption(
            f"Suppressed diagnostic -- raw Tomato OLS output: ₹{p_hat:,.2f} "
            f"(r_hat = {res['r_hat']:+.4f}, unadjusted NHR = {fmt_rs(nhr, signed=True)}/qtl). "
            "Excluded from headline recommendation because the 12-month calendar term overfits "
            "the 5-month Jun-Nov 2023 window."
        )
    today_rev = p_now * quantity
    today_margin = (p_now - production_cost) * quantity
    next_rev = p_hat * quantity
    next_margin = (p_hat - production_cost) * quantity - (total_carry_rs * quantity) - (fee_frac * p_hat * quantity)
    today_margin_after_fee = (p_now - production_cost) * quantity - (fee_frac * p_now * quantity)
    diff_margin = next_margin - today_margin_after_fee

    m1, m2, m3 = st.columns(3)
    m1.metric("Sell Today Net Margin (after fee)", f"₹{today_margin_after_fee:,.0f}")
    m2.metric("Projected Next-Day Margin (after fee & carry)", f"₹{next_margin:,.0f}")
    m3.metric("Expected NHR Difference (Lot)", fmt_rs(diff_margin, signed=True, decimals=0))

    feat_df = pd.DataFrame(
        [{"Feature": k, "Value": round(v, 5)} for k, v in res["features"].items()]
    )
    st.dataframe(feat_df, width="stretch", hide_index=True)

st.markdown("---")

# ----------------------------------------------------
# Section 2: Same-Variety Spatial Routing (NRP)
# ----------------------------------------------------
st.subheader(f"2. Same-Variety Market Routing — {crop} [{sel_variety}]")

sp_summary, sp_table = get_best_market_analysis(
    df_clean,
    crop=crop,
    variety=sel_variety,
    transport_rate=transport_rate,
    fee_rate=fee_frac,
    switch_surcharge=switch_surcharge,
    staleness_limit_days=staleness_days,
    top_n=10,
)

if sp_summary["n_active_markets"] >= 2:
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Best NRP Market", sp_summary["best_market"], f"{sp_summary['best_dist_km']:.0f} km")
    s2.metric("Best Net Realized Price", f"₹{sp_summary['best_net_price']:,.2f}/qtl")
    s3.metric(
        f"Gain vs Nearest ({sp_summary['nearest_market']})",
        f"{fmt_rs(sp_summary['gain_vs_nearest'], signed=True)}/qtl",
    )
    s4.metric(
        f"Gain vs Highest Nominal ({sp_summary['highest_nominal_market']})",
        f"{fmt_rs(sp_summary['gain_vs_highest_nominal'], signed=True)}/qtl",
    )

if sp_summary["n_active_markets"] < 2:
    st.caption(
        f"Only {sp_summary['n_active_markets']} active market reported `{crop} [{sel_variety}]` "
        f"within {staleness_days} days of {sp_summary['ref_date'].strftime('%Y-%m-%d')}."
    )

st.caption(
    f"Matches **exact same `(Commodity, Variety)`** across quotes within {staleness_days} days of "
    f"**{sp_summary['ref_date'].strftime('%Y-%m-%d')}** ({sp_summary['n_active_markets']} active markets; "
    "2 verified Madhugiri Onion errors excluded). Distances are hand-entered road estimates from the "
    "Bengaluru–Ramanagara production centroid (single-origin illustration; excludes loading/unloading "
    "and minimum truckload constraints). Historical ex-ante routing outperformed both nearest-mandi "
    "and highest-nominal quotes even with delayed AGMARKNET data."
)

st.dataframe(sp_table, width="stretch", hide_index=True)

st.markdown("---")
st.caption("AI-Based Decision Support System | Data: panel_clean.csv (AGMARKNET Karnataka)")
