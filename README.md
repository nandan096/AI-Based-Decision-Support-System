# 🌾 AI-Based Decision Support System for Agricultural Price Prediction and Market Recommendation

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.59.1-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6.1-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-Educational_%26_Research-green?style=flat)

A freight-aware decision support system for Karnataka APMC markets (mandis) covering **Onion**, **Potato**, and **Tomato**. It pairs next-trading-day log-return forecasting with a Net Holding Return (NHR) sell/wait engine and exact same-variety, freight-adjusted market routing.

- **Live Application:** https://ai-based-decision-support-system.streamlit.app/
- **Repository:** https://github.com/nandan096/AI-Based-Decision-Support-System

---

## Core Findings at a Glance

1. **Short-term reversal, not inertia:** Under 5-fold expanding-window evaluation on log-returns, **Global OLS** and **LightGBM** significantly beat Naive persistence on both Onion and Potato after Holm–Bonferroni correction (ARIMA only on Onion). OLS is not significantly beaten by any tested model and beats LightGBM on Onion (Holm _p_ = 0.034 at `gap ≤ 3`). Its skill comes from **1-trading-day reversal** of noisy modal quotes (`r_lag1` = `−0.3805` Onion, `−0.4907` Potato), not weekly seasonality or inertia.
2. **Execution timing matters for sell/wait:** Under **same-day execution** (assuming the farmer sees $P_{t-1}$ before selling), OLS beats `Always-Sell` (`+₹28.8/qtl` Onion, `+₹24.7/qtl` Potato). Under **realistic delayed execution** (AGMARKNET publishes modal prices after auctions close, so `info ≤ t−1` trades $P_t \to P_{t+1}$), those gains collapse to statistical noise (`+₹1.5` and `+₹2.4/qtl`). With a `θ = ₹50/qtl` confidence filter, NHR behaves as a low-trigger safeguard (`2.9%` / `4.6%` / `1.0%` `WAIT`) rather than an active profit engine.
3. **Variety-aware spatial routing holds up:** Matching exact `(Commodity, Variety)` pairs and ranking by Net Realized Price (NRP) using lagged `1–7` day quotes outperforms **both** the nearest mandi and the highest nominal quote—even under a `2.5×` outlier filter, `1.5%` mandi fee, and `₹50/qtl` per-trip switching surcharge (`+₹121.7` Onion, `+₹162.3` Potato, `+₹160.0` Tomato vs. Nearest).

---

## Dataset & Preprocessing

Source data comes from **AGMARKNET** (`737,392` raw records across India), filtered to Karnataka and processed into `data/Processed Data/panel_clean.csv` via `scripts/build_panel.py`.

| Scope                 | Rows (clean / train) | Markets (clean / qualifying) | Series `(Commodity, Market, Variety)` | Post-Lag Training Window                  |
| :-------------------- | :------------------: | :--------------------------: | :-----------------------------------: | :---------------------------------------- |
| **Clean Panel (All)** |        12,902        |    51 unique / 23 unique     |        143 total / 48 forecast        | Clean panel: 2023-06-06 – 2025-06-11      |
| Onion                 |    6,323 / 5,104     |      43 / 15 qualifying      |        20 forecast (`≥100` d)         | 2023-06-15 – 2025-06-11 (`562` dates)     |
| Potato                |    5,172 / 4,215     |      35 / 12 qualifying      |        13 forecast (`≥100` d)         | 2023-06-15 – 2025-06-11 (`670` dates)     |
| Tomato                |     1,407 / 800      |      35 / 15 qualifying      |         15 forecast (`≥50` d)         | 2023-06-14 – **2023-11-06** (`130` dates) |

_Forecasting panel total (cutoff `Onion ≥ 100`, `Potato ≥ 100`, `Tomato ≥ 50` observed trading days): `10,801` rows, `48` series, `23` markets._

**Key cleaning rules:**

- Removed `38` records below `₹200/qtl` (`37` Shimoga `₹14–₹50` Rs/kg-style entries and `1` Bagepalli Tomato `₹150` quote on `2023-08-31`) and `14` isolated `≥ 3×` price reversals, replacing an older global `₹8,000` cap that discarded valid surge quotes.
- Standardized mixed date formats and kept **real observed trading days** (no forward/backward filling, avoiding synthetic zero-return days). Headline tests evaluate `gap ≤ 3` days (`81–90%` of returns); `gap ≤ 7` days is used for robustness.
- Spatial routing additionally excludes `2` verified isolated `Madhugiri` Onion clerical errors (`₹10,000` on `2024-05-15`, `₹12,500` on `2024-05-22`).
- **Tomato data-availability note:** Raw AGMARKNET Tomato quotes stop after `2023-11-06` across all `24` reporting states. Tomato is therefore treated as a **5-month 2023 surge case study**, and the live app suppresses its raw OLS output (whose 12-month calendar sinusoid overfits the 5-month window) in favor of a conservative `SELL NOW` fallback.

![Monthly Clean AGMARKNET Coverage](outputs/figures/fig1_data_coverage.png)

---

## Econometrics & Model Benchmark

### Diagnostics & Features

- **Stationarity (ADF / KPSS, p < 0.05):** Log-returns are stationary across storable series (Onion: `20/20` ADF, `0/20` KPSS; Potato: `13/13`, `0/13`; Tomato: `12/15`, `4/15`).
- **Serial dependence (`LB(5)`):** White noise is rejected in `14/20` Onion and `12/13` Potato series, versus `2/15` for Tomato.
- **Deployed Global OLS (full-rank 9 features):** `r_lag1`, `r_lag2`, `r_lag3`, `r_lag7`, `r_vol5` (trailing 5-observation return std dev), `month_sin`, `month_cos`, `dow_sin`, `dow_cos`. Collinear `r_mean3 = (r_lag1 + r_lag2 + r_lag3)/3` was dropped after confirming prediction equivalence (`max diff < 1e-14`). At serving time (`app/predict.py`), calendar terms use `latest_date + 1 day` (an approximation of the next trading date) to match the training target date.

### Out-of-Sample Log-Return RMSE (`gap ≤ 3` Headline)

Two-sided Harvey–Leybourne–Newbold corrected Diebold–Mariano tests were run on date-averaged squared errors with **Holm–Bonferroni correction** across all 10 model pairs per crop.

| Commodity  |       Sample        | Naive  | Weekly `TrueSN7` |  ARIMA   | **Global OLS** | LightGBM | Key Holm Result (`p < 0.05`)                                                    |
| :--------- | :-----------------: | :----: | :--------------: | :------: | :------------: | :------: | :------------------------------------------------------------------------------ |
| **Onion**  | `n=2,034` (`274` d) | 0.1282 |      0.2323      | 0.1166\* |  **0.1185\***  | 0.1200\* | OLS, ARIMA, LGBM beat Naive; OLS beats LGBM (`p=0.034`), ties ARIMA (`p=0.600`) |
| **Potato** | `n=1,738` (`327` d) | 0.1229 |      0.1709      |  0.1091  |  **0.1101\***  | 0.1112\* | OLS (`p<0.0001`) & LGBM (`p=0.0001`) beat Naive; ARIMA ties (`p=0.108`)         |
| **Tomato** |   `n=97` (`55` d)   | 0.2574 |      0.9887      |   tie    |      tie       |   tie    | All learned models tie Naive (`p_holm ≥ 0.865`, $R^2 \le 0$)                    |

_\*Significantly beats Naive at Holm-corrected $p < 0.05$. Weekly-lag persistence (`TrueSN7`, price 7 trading days prior) loses to Naive in every crop ($p_{\text{holm}} < 0.0001$)._

![Model RMSE Comparison](outputs/figures/fig2_model_rmse_gap3.png)

### Short-Lag Reversal & Signal Collapse

Using date-clustered standard errors on the full-rank 9-feature Global OLS:

- **Onion** ($R^2 = 0.1476$): `r_lag1 = −0.3805` ($t=-14.16, p<0.0001$), `r_lag2 = −0.1455`, `r_lag3 = −0.0868`, `r_lag7 = −0.0251` ($p=0.191$). Annual cycle significant (month Wald $p<0.0001$); day-of-week insignificant ($p=0.892$).
- **Potato** ($R^2 = 0.2055$): `r_lag1 = −0.4907` ($t=-15.43, p<0.0001$), `r_lag2 = −0.2914`, `r_lag3 = −0.1485`, `r_lag7 = +0.0168` ($p=0.442$). Month cycle marginal ($p=0.069$); day-of-week insignificant ($p=0.329$).
- **Tomato** ($R^2 = 0.0801$): `r_lag1 = −0.1378` ($p=0.0007$), `intercept = +0.1996`, `month_sin = +0.2328` (12-month sinusoid overfits the 5-month window).
- **Under a 1-day execution delay ($r_t \to r_{t+1}$):** `r_lag1` collapses by ~98% on Onion (`−0.0079`, $p=0.758$), ~86% on Potato (`−0.0693`, $p=0.014$, still untradable out-of-sample with $R^2 = -0.0057$), and ~51% on Tomato (`−0.0671`, $p=0.251$).

![OLS Reversal Profile and Signal Collapse](outputs/figures/fig3_ols_reversal_profile.png)

---

## Net Holding Return (NHR) Decision Engine

$$\text{NHR} = (1 - f)\,(\hat{P}_{t+1} - P_t) - (s + \delta P_t)\,\Delta d$$

Decision rule: **WAIT** if $\text{NHR} > \theta$, otherwise **SELL NOW**. Parameters are unified across the backtest and live app (illustrative defaults, adjustable in the sidebar):

| Commodity  | Fixed Storage $s$ (₹/qtl/d) | Daily Shrinkage $\delta$ | Mandi Fee $f$ | Confidence Filter $\theta$ | Implied Mean Carry (₹/qtl/d) |
| :--------- | :-------------------------: | :----------------------: | :-----------: | :------------------------: | :--------------------------: |
| **Onion**  |             1.0             |           0.2%           |     1.5%      |            50.0            |             ~6.3             |
| **Potato** |             1.0             |           0.2%           |     1.5%      |            50.0            |             ~6.2             |
| **Tomato** |             2.0             |           2.0%           |     1.5%      |            50.0            |      ~23.0 _(med 19.2)_      |

### Backtest: Same-Day Upper Bound vs. Delayed Execution (Global OLS, `gap ≤ 3`)

| Commodity  | Always-Wait _(same-day / delayed)_ |   Same-Day OLS `θ=0` _(upper bound)_    |  Delayed OLS `θ=0` _(realistic)_  | Delayed OLS `θ=50` _(safeguard)_  |
| :--------- | :--------------------------------: | :-------------------------------------: | :-------------------------------: | :-------------------------------: |
| **Onion**  |         `+₹0.7` / `+₹0.9`          | **`+₹28.8`** (`wait 56.5%`, `p=0.0001`) | `+₹1.5` (`wait 53.8%`, `p=0.567`) | `−₹3.6` (`wait 2.9%`, `p=0.318`)  |
| **Potato** |        `−₹12.6` / `−₹12.3`         | **`+₹24.7`** (`wait 52.7%`, `p<0.0001`) | `+₹2.4` (`wait 47.7%`, `p=0.581`) | `−₹3.4` (`wait 4.6%`, `p=0.112`)  |
| **Tomato** |       `−₹68.3` / `−₹61.1`\*        |    `−₹0.7` (`wait 6.2%`, `p=0.593`)     | `−₹12.4` (`wait 3.1%`, `p=0.462`) | `−₹16.1` (`wait 1.0%`, `p=0.322`) |

_\*At `gap_next ≤ 7`, Tomato Always-Wait loses `−₹85.1/qtl` ($p=0.022$), driven by the post-surge Aug–Nov 2023 decline and assumed `2%/day` spoilage._

**Downside risk & role of $\theta$:** Even in the same-day `θ = 0` upper bound, only `34.2%` (Onion) and `31.9%` (Potato) of `WAIT` calls finish positive—about half of `WAIT` calls saw zero price change (`48.1%` / `53.1%`, still incurring carrying cost). Average wins are `+₹279` / `+₹287`, average losses are `−₹67` / `−₹65`, and worst-case drops reach `−₹1,328` (Onion) and `−₹2,769` (Potato). Because Onion/Potato forecast RMSE is roughly `₹273–₹331/qtl`, **`θ = ₹50/qtl` acts as a confidence filter** to cut marginal waiting, not an error shield.

![NHR Same-Day vs Delayed Execution](outputs/figures/fig4_nhr_sameday_vs_delayed.png)

---

## Same-Variety, Freight-Adjusted Spatial Routing

$$\text{NRP}_m = (1 - f)\,P_m - (c \cdot d_m) - s_{\text{switch}}$$

`app/market.py` stores `66` hand-entered road distance keys from the Bengaluru–Ramanagara production centroid, mapping all `51` clean Karnataka markets with `0` fallbacks. Candidate yards must match the exact **`(Commodity, Variety)`** pair—for instance, on `2025-06-11`, mixed-variety logic recommends `Tumkur [Other]` (`₹2,800` gross) for Potato, whereas same-variety ranking sends `Potato` to `Malur` (`₹1,836` NRP at `c = ₹2.0`, `0%` fee) and `Local` to `Shimoga` (`₹2,210`).

### Ex-Ante 3-Way Comparison (prior `1–7` d quotes, realized at true `c = ₹2.0/km/qtl`)

| Config                                 | Commodity |  `n`  | Highest Nominal vs. Nearest |    **NRP vs. Nearest**     | **NRP vs. Highest Nominal** | Avg Trip (HiNom → NRP) |
| :------------------------------------- | :-------- | :---: | :-------------------------: | :------------------------: | :-------------------------: | :--------------------: |
| Baseline (`0%` fee, `₹0` sw)           | Onion     | 1,189 |          `+₹108.6`          | **`+₹147.2`** ($p<0.0001$) |  **`+₹38.6`** ($p<0.0001$)  |     `157 → 120 km`     |
| Baseline (`0%` fee, `₹0` sw)           | Potato    | 1,117 |          `+₹82.8`           | **`+₹184.5`** ($p<0.0001$) | **`+₹101.8`** ($p<0.0001$)  |     `250 → 154 km`     |
| Baseline (`0%` fee, `₹0` sw)           | Tomato    |  140  |          `+₹144.8`          | **`+₹231.2`** ($p=0.0061$) |  **`+₹86.4`** ($p=0.0176$)  |     `127 → 93 km`      |
| Strict (`2.5×` filt, `1.5%`, `₹50` sw) | Onion     | 1,188 |          `+₹76.4`           | **`+₹121.7`** ($p<0.0001$) |  **`+₹45.4`** ($p<0.0001$)  |     `156 → 115 km`     |
| Strict (`2.5×` filt, `1.5%`, `₹50` sw) | Potato    | 1,116 |          `+₹41.6`           | **`+₹162.3`** ($p<0.0001$) | **`+₹120.7`** ($p<0.0001$)  |     `249 → 146 km`     |
| Strict (`2.5×` filt, `1.5%`, `₹50` sw) | Tomato    |  135  |          `+₹56.6`           | **`+₹160.0`** ($p=0.0439$) | **`+₹103.4`** ($p=0.0097$)  |     `126 → 88 km`      |

On Baseline switched trips (`35.9%` / `41.9%` / `43.6%` of days), NRP averages `+₹409.9` (Onion, `81.0%` win), `+₹440.5` (Potato, `81.4%` win), and `+₹530.7` (Tomato, `63.9%` win). In the `c_assumed × c_true` misspecification grid (`1.5%` fee), chasing Highest Nominal (`c_assumed = 0`) turns negative for Potato already at `c_true = ₹3.0/km/qtl` (`−₹92.7`, `p < 0.0001`) and with negative point estimates for all three crops at `c_true = ₹4.0/km/qtl` (`−₹64.6` Onion, `p = 0.40`; `−₹261.8` Potato, `p < 0.0001`; `−₹36.4` Tomato, `p = 0.77`), whereas ranking with `c_assumed = ₹2.0` stays positive across `c_true = ₹1.0–₹4.0` (reaching `p = 0.107` for Tomato at `c_true = ₹4.0`).

![Spatial 3-Way Routing and Freight Grid](outputs/figures/fig5_spatial_3way_and_cgrid.png)

---

## Limitations & Future Work

- **Tomato window:** Covers only Jun–Nov 2023; post-surge decline and assumed `2%/day` spoilage drive the `SELL NOW` outcome, and the 12-month calendar term overfits 5 months of data.
- **Illustrative cost & distance model:** Storage, spoilage, fee, and freight parameters are illustrative defaults. Road distances come from a single Bengaluru–Ramanagara centroid (hand-entered estimates) and exclude loading/unloading, minimum truckload size, and backhaul.
- **Delayed-execution scope:** Tested on Global OLS only; delayed-execution backtests for ARIMA and LightGBM remain future work.
- **Not a live feed:** Data ends on `2025-06-11` (`Tomato`: `2023-11-06`), so the app is a historical demonstration rather than a live pricing feed.
- **Unstandardized variety labels:** Labels such as `"Local"` and `"Other"` are not grade-standardized across mandis, so exact-label matching reduces but does not eliminate quality mismatch.
- **Quote-based routing:** Spatial gains rely on published modal quotes; arrival volumes, demand depth, and price impact are not modeled.
- **Next steps:** Live intraday APMC/eNAM price feeds (to test real-time execution), GPS village-to-mandi routing with load consolidation, and exogenous weather/arrival-volume features.

---

## Project Structure

```text
AI-Based-Decision-Support-System/
├── app/
│   ├── app.py                        # Streamlit dashboard (mandi/variety selectors, timing warnings)
│   ├── predict.py                    # Global OLS log-return inference (full-rank 9 features)
│   └── market.py                     # Same-variety NRP routing (66 distance keys, 0 fallbacks)
├── Models/models/
│   ├── onion_ols_logret.joblib
│   ├── potato_ols_logret.joblib
│   ├── tomato_ols_logret.joblib
│   └── ols_logret_metadata.json      # Features, cutoffs, cost defaults, data dates
├── data/Processed Data/
│   └── panel_clean.csv               # Cleaned Karnataka panel (12,902 rows, 51 markets)
├── scripts/
│   ├── build_panel.py                # Raw cleaning & audit pipeline
│   ├── week1_diagnostics.py          # ADF, KPSS, and descriptive checks
│   ├── week2_benchmark.py            # 5-fold expanding CV (Naive, ARIMA, OLS, LightGBM)
│   ├── week3_nhr_backtest.py         # Same-day NHR backtest & cost sweep
│   ├── week3_spatial_routing.py      # Ex-ante same-variety routing & freight sweep
│   ├── pre_week4_checks.py           # TrueSN7, Holm DM-HLN, delayed execution, 2.5x filter
│   ├── pre_week4_spatial_3way.py     # 3-way routing & c_assumed x c_true grid
│   ├── week4_train_final_models.py   # Final 9-feature Global OLS fits & Wald tests
│   └── week4_generate_figures.py     # Generates 300-DPI B&W figures in outputs/figures/
├── tests/
│   └── test_serving.py               # Verifies serving lags, r_vol5 & calendar terms match training
├── outputs/
│   ├── *.csv                         # 26 result tables backing every README number
│   └── figures/
│       └── fig1..fig5_*.png          # Publication-ready IEEE grayscale figures
├── legacy_notebooks/                 # Superseded first-version notebooks (not used for results)
├── requirements.txt                  # Minimal pinned runtime dependencies (5 packages)
└── .gitignore                        # Excludes venv, caches & the local legacy-model archive
```

---

## Local Setup & Verification

```bash
git clone https://github.com/nandan096/AI-Based-Decision-Support-System.git
cd AI-Based-Decision-Support-System

python -m venv venv
# Windows: venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
streamlit run app/app.py
```

Verify train/serve feature parity:

```bash
pip install pytest
python -m pytest -q tests
```

_Note: `requirements.txt` contains only the 5 pinned runtime packages needed for deployment (`joblib==1.5.3`, `numpy==2.4.6`, `pandas==3.0.3`, `scikit-learn==1.6.1`, `streamlit==1.59.1`). Re-running the research scripts in `scripts/` additionally requires `statsmodels`, `lightgbm`, `scipy`, `matplotlib`, and `pytest`, plus the raw AGMARKNET dataset (`Agriculture_price_dataset.csv`, `737,392` rows, `2023-06-06` to `2025-06-11`, `M/D/YYYY` dates), already included under `data/Raw Data/` (public AGMARKNET data, Government of India)._

---

## License

Intended for educational and research purposes.
