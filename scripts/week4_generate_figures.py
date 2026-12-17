import pathlib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

CLEAN_PATH = pathlib.Path(r"data\Processed Data\panel_clean.csv")
OOF_PATH = pathlib.Path(r"outputs\week2_oof_predictions.csv")
DELAYED_PATH = pathlib.Path(r"outputs\pre_week4_delayed_oof.csv")
HOLM_PATH = pathlib.Path(r"outputs\pre_week4_dm_holm.csv")
COEF_PATH = pathlib.Path(r"outputs\week4_ols_coefficients.csv")
SP3_PATH = pathlib.Path(r"outputs\pre_week4_spatial_3way.csv")
SPC_PATH = pathlib.Path(r"outputs\pre_week4_spatial_c_grid.csv")
FIG_DIR = pathlib.Path(r"outputs\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

CROPS = ["Onion", "Potato", "Tomato"]
CUTOFFS = {"Onion": 100, "Potato": 100, "Tomato": 50}
FEAT_COLS_9 = [
    "r_lag1", "r_lag2", "r_lag3", "r_lag7",
    "r_vol5", "month_sin", "month_cos", "dow_sin", "dow_cos",
]
BASE_COSTS = {
    "Onion":  (1.0, 0.002, 0.015),
    "Potato": (1.0, 0.002, 0.015),
    "Tomato": (2.0, 0.020, 0.015),
}

# Clean minimalist B&W IEEE style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "grid.color": "#CCCCCC",
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def clustered_mean_ci(values, dates):
    """Exact observation-weighted mean + date-clustered 95% CI."""
    v = np.asarray(values, dtype=float)
    g = pd.factorize(pd.to_datetime(dates))[0]
    res = sm.OLS(v, np.ones((len(v), 1))).fit(cov_type="cluster", cov_kwds={"groups": g})
    mean = float(res.params[0])
    se = float(res.bse[0])
    return mean, 1.96 * se


def fig1_data_coverage(clean):
    all_months = pd.period_range("2023-06", "2025-06", freq="M")
    x = np.arange(len(all_months))
    tick_idx = [0, 3, 6, 9, 12, 15, 18, 21, 24]
    tick_lbl = [all_months[i].strftime("%b\n%Y") for i in tick_idx]

    fig, axes = plt.subplots(3, 1, figsize=(6.8, 4.7), sharex=True)
    panel_meta = [
        ("Onion",  "Onion (6,323 rows; 43 markets; 20 forecast series)", "#333333"),
        ("Potato", "Potato (5,172 rows; 35 markets; 13 forecast series)", "#555555"),
        ("Tomato", "Tomato (1,407 rows; 35 markets; ends 2023-11-06)", "#777777"),
    ]
    for ax, (crop, title, color) in zip(axes, panel_meta):
        sub = clean[clean["Commodity"] == crop].copy()
        sub["ym"] = sub["Price Date"].dt.to_period("M")
        counts = sub.groupby("ym").size().reindex(all_months, fill_value=0).values
        ax.bar(x, counts, width=0.72, color=color, edgecolor="black", linewidth=0.5)
        ax.set_title(title, loc="left", pad=4)
        ax.set_ylabel("Rows / mo")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(counts) * 1.22)
        if crop == "Tomato":
            ax.axvline(5.45, color="black", linestyle="--", linewidth=1.0)
            ax.text(
                5.7, max(counts) * 0.72,
                "No raw records after\n2023-11-06 (24 states)",
                fontsize=7.3, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#444444", linewidth=0.6),
            )
    axes[-1].set_xticks(tick_idx)
    axes[-1].set_xticklabels(tick_lbl)
    axes[-1].set_xlim(-0.7, len(all_months) - 0.3)
    fig.suptitle("Monthly Clean AGMARKNET Coverage in Karnataka (panel_clean.csv)", y=1.01, fontweight="bold", fontsize=10)
    plt.tight_layout(h_pad=0.9)
    out = FIG_DIR / "fig1_data_coverage.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def fig2_model_rmse_gap3(clean, oof, holm):
    pf = clean[clean.apply(lambda r: r["series_n_days"] >= CUTOFFS[r["Commodity"]], axis=1)].copy()
    pf = pf.sort_values(["series_id", "Price Date"]).reset_index(drop=True)
    pf["p_lag7_obs"] = pf.groupby("series_id")["Modal_Price"].shift(7)
    pf["sn7_obs_r"] = np.log(pf["p_lag7_obs"] / pf["prev_price"])

    oof_g3 = oof[oof["gap_days"] <= 3].merge(
        pf[["series_id", "Price Date", "sn7_obs_r"]], on=["series_id", "Price Date"], how="left"
    )

    models = ["Naive", "ARIMA", "OLS", "LightGBM"]
    fills = ["#FFFFFF", "#CCCCCC", "#222222", "#888888"]
    hatches = ["", "///", "", "..."]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    for ax, crop in zip(axes, CROPS):
        s = oof_g3[oof_g3["Commodity"] == crop]
        rmses = [float(np.sqrt(mean_squared_error(s["log_return"], s[f"pred_{m}"]))) for m in models]
        s_sn = s.dropna(subset=["sn7_obs_r"])
        sn7_rmse = float(np.sqrt(mean_squared_error(s_sn["log_return"], s_sn["sn7_obs_r"])))

        # Holm-corrected significance vs Naive
        sig_map = {}
        for m in ["ARIMA", "OLS", "LightGBM"]:
            row = holm[(holm["Gap"] == "gap<=3") & (holm["Crop"] == crop) & (holm["Model_A"] == "Naive") & (holm["Model_B"] == m)]
            sig_map[m] = (not row.empty) and (row.iloc[0]["Winner_Holm"] == m)

        xpos = np.arange(len(models))
        bars = ax.bar(xpos, rmses, width=0.66, color=fills, edgecolor="black", linewidth=0.8)
        for b, ht in zip(bars, hatches):
            b.set_hatch(ht)

        y_min = min(rmses) * 0.85
        y_max = max(rmses) * 1.18
        ax.set_ylim(y_min, y_max)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_xticks(xpos)
        ax.set_xticklabels(["Naive", "ARIMA", "OLS", "LGBM"])
        ax.set_title(f"{crop} (n={len(s):,})", pad=6)
        if crop == "Onion":
            ax.set_ylabel("Out-of-sample log-return RMSE")

        for i, (m, val) in enumerate(zip(models, rmses)):
            star = "*" if sig_map.get(m, False) else ""
            ax.text(i, val + (y_max - y_min) * 0.025, f"{val:.3f}{star}", ha="center", va="bottom", fontsize=7.0, fontweight=("bold" if m == "OLS" and crop != "Tomato" else "normal"))

        ax.text(
            0.5, 0.96,
            f"Weekly SN7: {sn7_rmse:.3f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.7,
            bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#666666", linewidth=0.5),
        )

    fig.text(
        0.5, -0.04,
        "* Beats Naive at Holm-corrected p < 0.05 (two-sided DM-HLN, date-averaged over 10 pairs/crop). "
        "TrueSN7 (lag-7 trading-day price) loses to Naive in all crops (p_Holm < 0.0001).",
        ha="center", fontsize=6.9, color="#333333",
    )
    plt.tight_layout(w_pad=1.0)
    out = FIG_DIR / "fig2_model_rmse_gap3.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def fig3_ols_reversal_profile(clean, coef_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Full-rank 9-feature OLS lag coefficients (date-clustered 95% CI)
    terms = ["r_lag1", "r_lag2", "r_lag3", "r_lag7"]
    labels = ["Lag 1", "Lag 2", "Lag 3", "Lag 7"]
    styles = [
        ("Onion",  "o", "#000000", -0.20),
        ("Potato", "s", "#555555",  0.00),
        ("Tomato", "^", "#888888",  0.20),
    ]
    x = np.arange(len(terms))
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="-")
    for crop, mk, col, off in styles:
        sub = coef_df[(coef_df["Crop"] == crop) & (coef_df["Term"].isin(terms))].set_index("Term")
        ys = [float(sub.loc[t, "Coef"]) for t in terms]
        es = [1.96 * float(sub.loc[t, "SE_dateCl"]) for t in terms]
        ax1.errorbar(
            x + off, ys, yerr=es, fmt=mk, color=col, markersize=5.2,
            markerfacecolor=("white" if crop == "Tomato" else col),
            markeredgecolor="black", capsize=2.8, linewidth=1.0, label=crop,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("OLS coefficient (95% date-clustered CI)")
    ax1.set_title("(a) Short-Lag Reversal Structure (Full-Rank OLS)", loc="left", pad=6)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, edgecolor="#CCCCCC", loc="lower right")

    # Panel B: Full-rank 9-feature r_lag1 — Same-day (r_t) vs Delayed (r_{t+1})
    pf = clean[clean.apply(lambda r: r["series_n_days"] >= CUTOFFS[r["Commodity"]], axis=1)].copy()
    pf = pf.sort_values(["series_id", "Price Date"]).reset_index(drop=True)
    grp = pf.groupby("series_id")["log_return"]
    pf["r_lag1"] = grp.shift(1)
    pf["r_lag2"] = grp.shift(2)
    pf["r_lag3"] = grp.shift(3)
    pf["r_lag7"] = grp.shift(7)
    pf["r_vol5"] = grp.shift(1).groupby(pf["series_id"]).transform(lambda s: s.rolling(5).std())
    pf["next_date"] = pf.groupby("series_id")["Price Date"].shift(-1)
    pf["next_price"] = pf.groupby("series_id")["Modal_Price"].shift(-1)
    pf["gap_next"] = (pf["next_date"] - pf["Price Date"]).dt.days
    pf["r_next"] = np.log(pf["next_price"] / pf["Modal_Price"])

    same_vals, same_err, del_vals, del_err = [], [], [], []
    print("\n--- FIG 3(b) EXACT FULL-RANK 9-FEATURE r_lag1 (DATE-CLUSTERED SE) ---")
    for crop in CROPS:
        sub_s = pf[(pf["Commodity"] == crop) & (pf["gap_days"] <= 7)].dropna(subset=["log_return"] + FEAT_COLS_9)
        gs = pd.factorize(sub_s["Price Date"])[0]
        ms = sm.OLS(sub_s["log_return"].values, sm.add_constant(sub_s[FEAT_COLS_9].values)).fit(
            cov_type="cluster", cov_kwds={"groups": gs}
        )
        same_vals.append(float(ms.params[1]))
        same_err.append(1.96 * float(ms.bse[1]))

        sub_d = pf[(pf["Commodity"] == crop) & (pf["gap_next"] <= 7)].dropna(subset=["r_next"] + FEAT_COLS_9)
        gd = pd.factorize(sub_d["Price Date"])[0]
        md = sm.OLS(sub_d["r_next"].values, sm.add_constant(sub_d[FEAT_COLS_9].values)).fit(
            cov_type="cluster", cov_kwds={"groups": gd}
        )
        del_vals.append(float(md.params[1]))
        del_err.append(1.96 * float(md.bse[1]))
        print(
            f"  {crop:6s}: same-day r_lag1 = {ms.params[1]:+.4f} (SE={ms.bse[1]:.4f}, p={ms.pvalues[1]:.4f}) | "
            f"delayed r_lag1 = {md.params[1]:+.4f} (SE={md.bse[1]:.4f}, p={md.pvalues[1]:.4f})"
        )

    xc = np.arange(len(CROPS))
    w = 0.34
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.bar(xc - w / 2, same_vals, width=w, yerr=same_err, color="#222222", edgecolor="black",
            capsize=2.5, error_kw={"linewidth": 0.9}, label="Same-day ($r_t$)")
    ax2.bar(xc + w / 2, del_vals, width=w, yerr=del_err, color="#DDDDDD", edgecolor="black",
            hatch="///", capsize=2.5, error_kw={"linewidth": 0.9}, label="Delayed ($r_{t+1}$)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(CROPS)
    ax2.set_ylabel("Coefficient on $r_{lag1}$ (95% CI)")
    ax2.set_title("(b) Signal Collapse Under 1-Day Lag", loc="left", pad=6)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, edgecolor="#CCCCCC", loc="lower right")

    plt.tight_layout(w_pad=1.3)
    out = FIG_DIR / "fig3_ols_reversal_profile.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def fig4_nhr_sameday_vs_delayed(oof, del_oof):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))
    strat_labels = ["Always\nWait\n(Same-day)", "OLS\nSame-day\n($\\theta$=0)", "OLS\nDelayed\n($\\theta$=0)", "OLS\nDelayed\n($\\theta$=50)"]
    colors = ["#FFFFFF", "#222222", "#999999", "#E0E0E0"]
    hatches = ["", "", "///", "..."]

    print("\n--- FIG 4 EXACT NHR MEANS & DATE-CLUSTERED 95% CIs (gap<=3) ---")
    for ax, crop in zip(axes, CROPS):
        s_d, d_d, fee = BASE_COSTS[crop]

        # Same-day OOF (gap <= 3)
        sd = oof[(oof["Commodity"] == crop) & (oof["gap_days"] <= 3)].copy()
        c_sd = (s_d + d_d * sd["prev_price"].values) * sd["gap_days"].values
        nhr_sd_r = (1.0 - fee) * (sd["Modal_Price"].values - sd["prev_price"].values) - c_sd
        nhr_sd_p = (1.0 - fee) * (sd["price_pred_OLS"].values - sd["prev_price"].values) - c_sd
        g_sd = np.where(nhr_sd_p > 0.0, nhr_sd_r, 0.0)
        w_sd = float(np.mean(nhr_sd_p > 0.0) * 100.0)

        # Delayed OOF (gap_next <= 3)
        dl = del_oof[(del_oof["Commodity"] == crop) & (del_oof["gap_next"] <= 3)].copy()
        c_dl = (s_d + d_d * dl["Modal_Price"].values) * dl["gap_next"].values
        nhr_dl_r = (1.0 - fee) * (dl["next_price"].values - dl["Modal_Price"].values) - c_dl
        p_next = dl["Modal_Price"].values * np.exp(dl["pred_r_next_OLS"].values)
        nhr_dl_p = (1.0 - fee) * (p_next - dl["Modal_Price"].values) - c_dl
        g_dl0 = np.where(nhr_dl_p > 0.0, nhr_dl_r, 0.0)
        g_dl50 = np.where(nhr_dl_p > 50.0, nhr_dl_r, 0.0)
        w_dl0 = float(np.mean(nhr_dl_p > 0.0) * 100.0)
        w_dl50 = float(np.mean(nhr_dl_p > 50.0) * 100.0)

        vals_list = [
            clustered_mean_ci(nhr_sd_r, sd["Price Date"]),
            clustered_mean_ci(g_sd, sd["Price Date"]),
            clustered_mean_ci(g_dl0, dl["Price Date"]),
            clustered_mean_ci(g_dl50, dl["Price Date"]),
        ]
        waits = [100.0, w_sd, w_dl0, w_dl50]
        means = [v[0] for v in vals_list]
        errs = [v[1] for v in vals_list]

        print(
            f"  {crop:6s}: AW={means[0]:+.1f}±{errs[0]:.1f} | SD_t0={means[1]:+.1f}±{errs[1]:.1f} ({w_sd:.0f}%) | "
            f"Del_t0={means[2]:+.1f}±{errs[2]:.1f} ({w_dl0:.0f}%) | Del_t50={means[3]:+.1f}±{errs[3]:.1f} ({w_dl50:.0f}%)"
        )

        x = np.arange(4)
        ax.axhline(0, color="black", linewidth=0.8)
        bars = ax.bar(x, means, width=0.66, yerr=errs, color=colors, edgecolor="black",
                      linewidth=0.8, capsize=2.3, error_kw={"linewidth": 0.85})
        for b, ht in zip(bars, hatches):
            b.set_hatch(ht)

        lo = min(m - e for m, e in zip(means, errs))
        hi = max(m + e for m, e in zip(means, errs))
        pad = (hi - lo) * 0.22
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_xticks(x)
        ax.set_xticklabels(strat_labels, fontsize=6.8)
        ax.set_title(f"{crop}", pad=6)
        if crop == "Onion":
            ax.set_ylabel("Mean NHR gain vs. Always-Sell (Rs./qtl)")

        for i, (m, e, wp) in enumerate(zip(means, errs, waits)):
            if m >= 0:
                ax.text(i, m + e + (hi - lo) * 0.03, f"{m:+.1f}\n({wp:.0f}%)", ha="center", va="bottom", fontsize=6.2)
            else:
                ax.text(i, m - e - (hi - lo) * 0.03, f"{m:+.1f}\n({wp:.0f}%)", ha="center", va="top", fontsize=6.2)

    fig.text(
        0.5, -0.05,
        "Error bars: 95% date-clustered CIs. Parentheses show WAIT frequency (%). "
        "Same-day assumes P_{t-1} is visible pre-sale; delayed uses only information <= t-1 to trade P_t -> P_{t+1}.",
        ha="center", fontsize=6.7, color="#333333",
    )
    plt.tight_layout(w_pad=0.9)
    out = FIG_DIR / "fig4_nhr_sameday_vs_delayed.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def fig5_spatial_3way_and_cgrid(sp3, spc):
    fig = plt.figure(figsize=(7.4, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.46, wspace=0.28)

    # Top row (spanning 3 columns): 3-way comparison under strictest config
    ax_top = fig.add_subplot(gs[0, :])
    strict = sp3[sp3["Config"] == "Tight2.5x_1.5f_50sw"].set_index("Crop")
    hi_vals = [float(strict.loc[c, "HiNom_vs_Near"]) for c in CROPS]
    nrp_vals = [float(strict.loc[c, "NRP_vs_Near"]) for c in CROPS]
    hi_km = [float(strict.loc[c, "Hi_km"]) for c in CROPS]
    nrp_km = [float(strict.loc[c, "NRP_km"]) for c in CROPS]
    p_vs_hi = [float(strict.loc[c, "p_NRP_vs_Hi"]) for c in CROPS]

    xc = np.arange(len(CROPS))
    w = 0.34
    ax_top.axhline(0, color="black", linewidth=0.8)
    ax_top.bar(xc - w / 2, hi_vals, width=w, color="#CCCCCC", edgecolor="black", hatch="///",
               linewidth=0.8, label="Highest Nominal Quote (ignores freight)")
    ax_top.bar(xc + w / 2, nrp_vals, width=w, color="#222222", edgecolor="black",
               linewidth=0.8, label="NRP-Ranked (freight + fee + Rs.50 switch)")

    for i in range(len(CROPS)):
        ax_top.text(xc[i] - w / 2, hi_vals[i] + 5, f"+{hi_vals[i]:.0f}\n({hi_km[i]:.0f} km)",
                    ha="center", va="bottom", fontsize=7.0)
        p_txt = "p<0.001" if p_vs_hi[i] < 0.001 else f"p={p_vs_hi[i]:.3f}"
        ax_top.text(xc[i] + w / 2, nrp_vals[i] + 5, f"+{nrp_vals[i]:.0f}\n({nrp_km[i]:.0f} km, {p_txt})",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax_top.set_ylim(0, max(nrp_vals) * 1.32)
    ax_top.set_xticks(xc)
    ax_top.set_xticklabels([f"{c} (n={int(strict.loc[c, 'n'])})" for c in CROPS])
    ax_top.set_ylabel("Mean gain vs. Nearest (Rs./qtl)")
    ax_top.set_title("(a) Ex-Ante Same-Variety Routing (Tight 2.5x filter, true c = Rs.2/km/qtl, 1.5% fee, Rs.50 switch)",
                     loc="left", pad=6)
    ax_top.yaxis.grid(True)
    ax_top.set_axisbelow(True)
    ax_top.legend(frameon=True, edgecolor="#CCCCCC", loc="upper left")

    # Bottom row: c_assumed x c_true grayscale matrices (baseline, 1.5% fee)
    vmin = float(spc["gain_vs_Near"].min())
    vmax = float(spc["gain_vs_Near"].max())
    for idx, crop in enumerate(CROPS):
        ax = fig.add_subplot(gs[1, idx])
        piv = spc[spc["Crop"] == crop].pivot(index="c_true", columns="c_assumed", values="gain_vs_Near")
        mat = piv.values
        # Map negative values light/hatched, positive progressively darker grayscale (keeping text readable)
        norm_mat = np.clip((mat - 0.0) / max(vmax, 1.0), 0.0, 1.0)
        im = ax.imshow(norm_mat, cmap="Greys", vmin=0.0, vmax=1.25, aspect="auto")

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                if val < 0:
                    rect = mpatches.Rectangle((c - 0.49, r - 0.49), 0.98, 0.98,
                                              facecolor="#FFFFFF", edgecolor="black", hatch="xxx", linewidth=0.9)
                    ax.add_patch(rect)
                    ax.text(c, r, f"{val:.0f}", ha="center", va="center", fontsize=6.4,
                            fontweight="bold", color="black",
                            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.85))
                else:
                    txt_col = "white" if norm_mat[r, c] > 0.68 else "black"
                    ax.text(c, r, f"+{val:.0f}", ha="center", va="center", fontsize=6.4, color=txt_col)

        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels([f"{v:.0f}" for v in piv.columns])
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels([f"{v:.0f}" for v in piv.index])
        ax.set_xlabel("Assumed $c$ (Rs./km/qtl)")
        if idx == 0:
            ax.set_ylabel("True $c$ (Rs./km/qtl)")
        ax.set_title(f"({'bcd'[idx]}) {crop}: Freight Grid", loc="left", pad=5)

    fig.text(
        0.5, 0.01,
        "Bottom panels: mean NRP gain vs. Nearest (Rs./qtl, 1.5% fee). Column c_assumed=0 ranks purely by highest nominal quote; "
        "hatched cells indicate net losses relative to Nearest.",
        ha="center", fontsize=6.7, color="#333333",
    )
    out = FIG_DIR / "fig5_spatial_3way_and_cgrid.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    clean = pd.read_csv(CLEAN_PATH)
    clean["Price Date"] = pd.to_datetime(clean["Price Date"])
    oof = pd.read_csv(OOF_PATH)
    oof["Price Date"] = pd.to_datetime(oof["Price Date"])
    del_oof = pd.read_csv(DELAYED_PATH)
    del_oof["Price Date"] = pd.to_datetime(del_oof["Price Date"])
    holm = pd.read_csv(HOLM_PATH)
    coef_df = pd.read_csv(COEF_PATH)
    sp3 = pd.read_csv(SP3_PATH)
    spc = pd.read_csv(SPC_PATH)

    fig1_data_coverage(clean)
    fig2_model_rmse_gap3(clean, oof, holm)
    fig3_ols_reversal_profile(clean, coef_df)
    fig4_nhr_sameday_vs_delayed(oof, del_oof)
    fig5_spatial_3way_and_cgrid(sp3, spc)
    print("\nAll 5 IEEE B&W figures generated in outputs\\figures\\")


if __name__ == "__main__":
    main()
