# MandiAI – AI-Powered Mandi Price Forecasting & Risk-Aware Sell-Time Optimization

![MandiAI Overview](image.png)

MandiAI helps farmers compare wholesale mandi prices across India, forecast short-term price trends with uncertainty risk bands, and evaluate **Sell Now vs. Wait & Sell** net returns after storage and transport costs.

---

## Key Features

* **Multi-State, Multi-Commodity Market Data (SQLite):** `8,073` official AGMARKNET daily snapshot records (`2026-12-06`) across **22 states**, **567 mandis**, and **165 commodities**, plus `11` state-level monthly Soyabean records (`Nov 2025 – Nov 2026`).
* **Validated LightGBM + Quantile Forecasting (`2018–2026`):** Trained and chronologically evaluated (`2018–2024` train, `2025–2026-04-20` out-of-time test) across India for **Soyabean, Wheat, Cotton, Mustard, and Maize** with P10/P90 quantile risk bands and interactive **Plotly** charts.
* **Transparent Demo Mode:** Commodities that do not beat the naive baseline (`Onion`, `Potato`, `Tomato`) or lack multi-day history stay clearly labelled in **DEMO FORECAST MODE** rather than presenting unvalidated predictions as ML.
* **Multi-Mandi Comparison:** Ranks reporting mandis by estimated net return (`modal_price * quantity - transport_cost`) with adjustable transport rates and intra-day spread risk.
* **Risk-Aware Sell-Time Optimizer:** Compares `Sell Now` vs. `Wait & Sell`, calculates break-even price, and shows downside risk scenarios.

---

## Out-of-Time Chronological Validation (`2025-01-01` to `2026-04-20`)

| Commodity | States / Mandis | LightGBM MAE | Naive MAE | MAPE | $R^2$ | Mode in App |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Wheat** | 20 states / 1,736 mandis | **₹51.22** | ₹55.18 | **1.97%** | 0.8501 | **LightGBM ML** |
| **Maize** | 25 states / 1,466 mandis | **₹73.97** | ₹78.12 | **3.66%** | 0.9167 | **LightGBM ML** |
| **Mustard** | 22 states / 1,012 mandis | **₹137.35** | ₹146.24 | **2.30%** | 0.7950 | **LightGBM ML** |
| **Soyabean** | 14 states / 813 mandis | **₹145.63** | ₹156.78 | **3.41%** | 0.9047 | **LightGBM ML** |
| **Cotton** | 14 states / 709 mandis | **₹178.53** | ₹192.43 | **2.63%** | 0.6815 | **LightGBM ML** |
| **Onion** | 32 states / 1,734 mandis | ₹108.25 | ₹99.16 | 5.25% | 0.9668 | Demo Fallback |
| **Potato** | 32 states / 1,644 mandis | ₹87.85 | ₹81.37 | 4.86% | 0.9816 | Demo Fallback |
| **Tomato** | 30 states / 1,733 mandis | ₹161.86 | ₹151.06 | 7.93% | 0.9505 | Demo Fallback |

*(Evaluation charts are saved in `reports/model_evaluation_comparison.png` and `reports/feature_importance_summary.png`.)*

---

## Tech Stack

* **Backend & DB:** Python `3.12`, Django `6.1`, SQLite (`db.sqlite3`, PostgreSQL-ready)
* **ML & Data:** LightGBM, Scikit-Learn, Pandas, NumPy, DuckDB, PyArrow, Joblib
* **Frontend:** Preserved AgriSmart HTML/CSS/JS UI integrated with Django templates + Plotly

---

## How to Run Locally (PowerShell)

```powershell
cd c:\Users\tanup\OneDrive\MandiAI
.\venv\Scripts\Activate.ps1
python manage.py check
python manage.py test -v 2
python manage.py runserver
```

## Deploy to Cloud (Render / Railway)

This repository includes `Procfile`, `render.yaml`, `WhiteNoise`, and `Gunicorn` configuration:

1. Push this repository to GitHub (large offline training CSV/Parquet files are ignored via `.gitignore`, while the 5 compact `models/lgbm_*.joblib` models totaling ~3.2 MB are included).
2. Create a **New Web Service** (or Blueprint from `render.yaml`) on [Render](https://render.com) connected to your GitHub repo:
   * **Build Command:** `pip install -r requirements.txt && python manage.py collectstatic --noinput && python manage.py migrate --noinput && python manage.py load_mandi_data`
   * **Start Command:** `gunicorn MandiAI.wsgi:application --bind 0.0.0.0:$PORT --workers 2 --timeout 120`
   * **Environment Variables:** `DJANGO_DEBUG=False`, `DJANGO_SECRET_KEY=<random-secret>` (and optional `DATABASE_URL` for PostgreSQL).

Then open:
* Home: http://127.0.0.1:8000/
* Dashboard: http://127.0.0.1:8000/dashboard/
* Price Forecast: http://127.0.0.1:8000/price-forecast/
* Mandi Comparison: http://127.0.0.1:8000/mandi-comparison/
* Sell Optimization: http://127.0.0.1:8000/sell-optimization/

---

## Data Attribution

Historical records are sourced from **AGMARKNET** (Ministry of Agriculture and Farmers Welfare, Government of India) via `data.gov.in` under the **Government Open Data License – India (GODL-India)**, and the `2001–2026` yearly Parquet mirror (`sainath017/mandi-india-daily-prices-2001-2026` / `khandelwalmanas/daily-commodity-prices-india`).
