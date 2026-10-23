# 🌾 AI-Based Decision Support System for Agricultural Price Prediction and Market Recommendation

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-Educational-green?style=flat)

A freight-aware decision support system for smallholder farmers in Karnataka, India. The system forecasts next-day prices for onion, tomato and potato, converts the forecast into a **SELL NOW** or **WAIT** recommendation after accounting for storage and spoilage costs, and ranks APMC markets (mandis) by net price after transport freight.

---

## 🌐 Live Application & Source Code

- **Live Interactive Dashboard:** https://ai-based-decision-support-system.streamlit.app/
- **GitHub Repository:** https://github.com/nandan096/AI-Based-Decision-Support-System

---

## 📌 Project Overview

Agricultural commodity prices in India are volatile because of weather, harvest gluts and supply chain friction. Market portals such as AGMARKNET report only historical spot prices, which pushes farmers toward distressed sales.

This project combines forecasting with economic decision support:

1. **Rigorous Model Selection:** Linear Regression (OLS), Random Forest and Gradient Boosting are compared per commodity using time-series cross-validation and Diebold-Mariano significance tests against a naive persistence baseline.
2. **Economic Decision Engine:** A Net Holding Return (NHR) rule turns the predicted price into a Sell/Wait directive, using per-crop storage and spoilage costs and a risk buffer.
3. **Transport-Aware Mandi Recommendation:** Mandis are ranked by Net Realized Price (modal price minus freight cost), so farmers are not drawn to distant markets whose premiums disappear after transport.

---

## 📊 Dataset & Preprocessing

Data comes from the **AGMARKNET** portal:

- **Raw Records:** 737,392 records across India
- **Regional Focus:** Karnataka APMC markets (51 mandis)
- **Target Commodities:** Onion, Tomato, Potato
- **Cleaned Dataset:** 12,774 records spanning 24 months (June 2023 – June 2025)
- **Forecasting Series:** Daily series per commodity: 730 observations for onion and potato, 139 for tomato (tomato trades on a discontinuous, perishability-driven calendar)

**Preprocessing pipeline:**

- Removal of zero-price records
- 99th-percentile outlier filtering
- Datetime standardization
- Missing dates (market closures and holidays) filled by forward/backward fill for storable crops (onion, potato); tomato kept on its discontinuous trading calendar
- Commodity-wise separation

---

## 🧠 Feature Engineering

Features follow each commodity's perishability profile:

| Commodity  | Type                             | Features                                               |
| :--------- | :------------------------------- | :----------------------------------------------------- |
| **Tomato** | Perishable (shelf-life 2–4 days) | Lag 1, Lag 2, Lag 3, 3-day moving average              |
| **Onion**  | Storable                         | Lag 1, Lag 2, Lag 7, 7-day moving average, month index |
| **Potato** | Cold-storage                     | Lag 1, Lag 2, Lag 7, 7-day moving average, month index |

---

## 🧪 Validation & Model Selection

- **Validation:** 5-fold expanding-window time-series cross-validation (`TimeSeriesSplit`; initial training window 50%, test size 10% of the series per fold). The model is only ever trained on the past and tested on the future (no look-ahead leakage).
- **Baseline:** Naive persistence (tomorrow = today).
- **Candidates:** Linear Regression (OLS, no regularization), Random Forest, Gradient Boosting.
- **Hyperparameter tuning:** Grid search inside the same time-series CV. Random Forest converged to 200 trees, depth 3, min split 10; Gradient Boosting converged to depth 2 with subsample 0.8 for every commodity (the shallowest, most regularized settings available).
- **Significance:** Diebold-Mariano test against the naive baseline.

### Benchmark Results (mean over 5 folds)

| Commodity  | Model                     | RMSE (₹/qtl) | MAE (₹/qtl) | MAPE (%)  | DM p-value              |
| :--------- | :------------------------ | :----------- | :---------- | :-------- | :---------------------- |
| **Onion**  | Naive Persistence         | 372.3        | 224.0       | 7.57      | n/a                     |
|            | **Linear Regression**     | **332.0**    | **222.8**   | **7.40**  | **0.0010**              |
|            | Random Forest (tuned)     | 381.5        | 273.5       | 8.82      | 0.783                   |
|            | Gradient Boosting (tuned) | 408.1        | 310.9       | 9.80      | 1.000                   |
| **Tomato** | Naive Persistence         | 395.0        | 306.1       | 39.01     | n/a                     |
|            | **Linear Regression**     | **375.0**    | **279.6**   | **37.75** | 0.144 (not significant) |
|            | Random Forest (tuned)     | 490.1        | 424.3       | 54.35     | 0.981                   |
|            | Gradient Boosting (tuned) | 458.6        | 395.5       | 48.61     | 0.979                   |
| **Potato** | Naive Persistence         | 410.2        | 289.0       | 12.87     | n/a                     |
|            | **Linear Regression**     | **340.9**    | **242.0**   | **10.87** | **0.0006**              |
|            | Random Forest (tuned)     | 368.6        | 277.6       | 12.03     | 0.062                   |
|            | Gradient Boosting (tuned) | 356.5        | 265.9       | 11.49     | 0.060                   |

**RMSE reduction vs naive baseline:** Onion **10.8%**, Tomato **5.1%**, Potato **16.9%**.

### Key Findings

- **Simple beats complex:** A compact autoregressive Linear Regression achieved the lowest RMSE for all three commodities. Short, noisy agricultural price series (139–730 observations) favor low-capacity models; tuned ensembles kept selecting their shallowest settings, which indicates that extra complexity fits noise rather than structure.
- **Onion:** High temporal persistence; the improvement over naive is statistically significant (p = 0.001), while Gradient Boosting is significantly worse.
- **Tomato:** Improvement over naive is directionally positive but **not statistically significant** (p = 0.144), likely because of the small sample (139 observations). Both ensembles perform worse than naive.
- **Potato:** Linear Regression is significantly better than naive (p < 0.001). Gradient Boosting falls just short of significance (p = 0.060).

### Multi-Horizon Error (recursive forecasting, MAPE)

| Commodity | t+1    | t+7    |
| :-------- | :----- | :----- |
| Onion     | 7.48%  | 10.65% |
| Potato    | 10.95% | 12.17% |
| Tomato    | 38.84% | 65.04% |

Error stays modest for durable crops but compounds quickly for tomato, so the engine favors prompt liquidation for perishable lots.

---

## ⚖️ Decision Support Logic

### 1. Sell / Wait Economic Rule

$$\text{NHR} = (\hat{P}_{t+1} - P_t) - (C_{\text{storage}} + C_{\text{spoilage}})$$

Where:

- $\hat{P}_{t+1}$ = predicted next-day modal price
- $P_t$ = current regional modal price
- $C_{\text{storage}} + C_{\text{spoilage}}$ = daily carrying and degradation cost per quintal

**Per-crop carrying cost (domain-calibrated):**

| Commodity             | ₹ / quintal / day |
| :-------------------- | :---------------- |
| Tomato (perishable)   | 18.0              |
| Potato (cold storage) | 6.0               |
| Onion (ventilated)    | 4.0               |

**Directive:**

- **WAIT:** when $\text{NHR} \ge \theta$
- **SELL NOW:** when $\text{NHR} < \theta$

**Risk buffer ($\theta = ₹50/\text{quintal}$):** approximately 2.5%–4.0% of nominal crop value. Holding is recommended only when the projected gain clearly exceeds carrying costs and model error, which prevents speculative storage on minor price noise.

### 2. Mandi Recommendation with Net Realized Freight

$$\text{Net Price} = \text{Modal Price} - (\text{Distance (km)} \times c)$$

**Freight parameter ($c = ₹2.00/\text{km per quintal}$):** smallholders in Karnataka typically hire Light Commercial Vehicles carrying 15–20 quintals at ₹30–₹40/km:

$$\frac{₹35/\text{km}}{17.5\text{ quintals}} \approx ₹2.00/\text{km/quintal}$$

**Example:** From the Bengaluru–Ramanagara belt, Belgaum quotes ₹1,800/qtl but is 505 km away (freight ₹1,010/qtl), giving a net price of only ₹790/qtl. Ramanagara quotes ₹1,650/qtl at 15 km (freight ₹30/qtl), giving a net price of ₹1,620/qtl. Ranking by net price removes this illusory premium.

---

## ⚠️ Limitations

- Tomato's improvement over the naive baseline is not statistically significant (small sample).
- Forecasts are single-step (next-day); error grows with horizon, especially for tomato.
- Storage, spoilage and freight costs are domain-calibrated estimates, not measured values.
- Hyperparameters were tuned and models compared within the same cross-validation folds, with no separate final hold-out set.

## 🔭 Future Work

- Direct AGMARKNET API integration for automated data ingestion
- Exogenous features such as satellite NDVI and gridded weather forecasts
- Dynamic vehicle-routing module for multi-farmer load consolidation

---

## 📁 Project Structure

```text
AI-Based-Decision-Support-System/
│
├── app/
│   ├── app.py                     # Streamlit web interface and dashboard
│   ├── predict.py                 # Feature extraction and model inference
│   └── market.py                  # APMC mandi ranking and freight-adjusted logic
│
├── Models/
│   └── models/
│       ├── onion_lr.pkl           # Linear Regression (OLS)
│       ├── tomato_lr.pkl          # Linear Regression (OLS)
│       ├── potato_lr.pkl          # Linear Regression (OLS)
│       └── onion_model.h5         # Experimental LSTM baseline (not part of final system)
│
├── data/
│   ├── Raw Data/
│   │   └── Agriculture_price_dataset.csv     # Raw AGMARKNET dataset
│   └── Processed Data/
│       └── Karnataka_Processed.csv           # Cleaned Karnataka records
│
├── Notebooks/
│   ├── 01_Data_Understanding.ipynb           # Exploratory data analysis
│   ├── 02_Preprocessing.ipynb                # Outlier filtering and date formatting
│   ├── 03_Model_Training.ipynb               # LSTM sequence modeling experiment
│   ├── 04_Model_Comparison.ipynb             # Model benchmarking (LR, RF, GBDT)
│   └── 05_Decision_Support_Engine.ipynb      # Decision rule and profit engine testing
│
├── requirements.txt                          # Python dependencies
├── runtime.txt                               # Python runtime specification
├── .gitignore
└── README.md
```

---

## ⚙️ Installation & Local Execution

### Prerequisites

- Python 3.11+
- Git

### Setup Instructions

1. **Clone the repository:**

```bash
git clone https://github.com/nandan096/AI-Based-Decision-Support-System.git
cd AI-Based-Decision-Support-System
```

2. **Create and activate a virtual environment:**

```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

4. **Launch the Streamlit application:**

```bash
streamlit run app/app.py
```

---

## 🛠 Tech Stack

- **Language:** Python 3.11
- **Frontend / Deployment:** Streamlit, Streamlit Cloud
- **Machine Learning:** Scikit-learn, Joblib
- **Data Processing & Analytics:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Experimental:** TensorFlow / Keras (LSTM baseline notebook)

---

## 📄 License

This project is intended for educational and research purposes.
