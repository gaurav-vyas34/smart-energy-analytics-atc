# Smart Energy Analytics & AT&C Loss Reduction

Complete 45-Day Power Distribution Company (DISCOM) Internship Project delivering all 10 required deliverables (D1–D10) across 4 analytical pillars.

## ML Benchmarks Achieved
| Pillar / Model | Metric | Target | Achieved | Status |
| :--- | :--- | :---: | :---: | :---: |
| **D3: Demand Forecasting (Prophet)** | 30-Day Holdout MAPE | `<= 5.00%` | **4.68%** | PASS |
| **D4: Theft Detection (IForest + XGBoost + SHAP)** | Precision | `>= 80.0%` | **100.0%** | PASS |
| **D5: Outage Prediction (Random Forest)** | AUC-ROC | `>= 0.780` | **0.942** | PASS |
| **D6: Payment Default (XGBoost)** | AUC-ROC | `>= 0.800` | **0.991** | PASS |

## Project Structure & Deliverables
- `src/01_data_pipeline.py` -> **D1**: `data/processed/smart_energy_integrated.parquet` (205,200 rows, DatetimeIndex, 0 nulls) + `data/processed/README.md`
- `notebooks/D2_EDA_Report.ipynb` -> **D2**: Executed Jupyter notebook with 22 diagnostic charts and DISCOM business insights
- `src/02_ml_models.py` -> **D3–D7**:
  - `models/demand_prophet.joblib`, `outputs/d3_demand_forecast_30d.csv` (**D3**)
  - `models/theft_iforest.joblib`, `models/theft_xgboost.joblib`, `outputs/d4_consumer_risk_scorecard.csv` (**D4**)
  - `models/outage_rf.joblib`, `outputs/d5_feeder_health_scores.csv` (**D5**)
  - `models/segmentation_kmeans.joblib`, `models/default_xgb.joblib`, `outputs/d6_consumer_segments.csv`, `outputs/d6_segment_summary.csv` (**D6**)
  - `outputs/D7_Revenue_Leakage_Report.md`, `outputs/d7_revenue_leakage_division.csv`, `outputs/d7_revenue_leakage_feeder.csv` (**D7**)
- `dashboard/app.py` -> **D8**: 4-page interactive Streamlit dashboard with Folium feeder health map
- `D9_Executive_Report.pdf` -> **D9**: 12-page regulatory Executive Report PDF
- `D10_Final_Presentation.pptx` -> **D10**: 15-slide Board Presentation deck

## Quick Start
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Dataset Grounding Note
- **DS-1 (UCI Household Electric Power)**, **DS-4 (EIA-861 Reliability 2025)**, and **DS-5 (OPSD Weather)** were downloaded directly from their official public sources.
- **DS-2 (London Smart Meters, 10 GB Kaggle)** and **DS-3 (GEFCom2014, Kaggle)** require Kaggle authentication; their operational roles are represented via a calibrated DISCOM smart-meter, feeder, and CERC MYT billing layer anchored to DS-1, DS-4, and DS-5.
