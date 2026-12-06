import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_percentage_error,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore")
np.random.seed(42)

BASE_DIR = "artifacts/file_generation/ttl=63d/intermediate/project"
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUT_DIR, "charts")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

zone_df = pd.read_parquet(os.path.join(PROC_DIR, "zone_hourly_demand.parquet"))
feeder_df = pd.read_parquet(os.path.join(PROC_DIR, "feeder_master.parquet"))
feeder_hist_df = pd.read_parquet(os.path.join(PROC_DIR, "feeder_monthly_history.parquet"))
consumer_df = pd.read_parquet(os.path.join(PROC_DIR, "consumer_master.parquet"))

metrics_summary = {}

# ==============================================================================
# D3: Demand Forecasting (Prophet) — Target MAPE <= 5%
# ==============================================================================
print("=== D3: Training Prophet Demand Forecasting Model ===")
daily_total = (
    zone_df.groupby(zone_df["datetime"].dt.date)
    .agg(
        y=("demand_mw", "mean"),
        temperature_c=("temperature_c", "mean"),
        solar_radiation_wm2=("solar_radiation_wm2", "mean"),
    )
    .reset_index()
    .rename(columns={"datetime": "ds"})
)
daily_total["ds"] = pd.to_datetime(daily_total["ds"])
daily_total = daily_total.sort_values("ds").reset_index(drop=True)
daily_total["lag_1y"] = daily_total["y"].shift(365).bfill()
daily_total["rolling_7d_lag30"] = daily_total["y"].rolling(7, min_periods=1).mean().shift(30).bfill()

train_df = daily_total.iloc[:-30].copy()
test_df = daily_total.iloc[-30:].copy()

m = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.15,
    seasonality_mode="additive",
)
m.add_regressor("temperature_c")
m.add_regressor("solar_radiation_wm2")
m.add_regressor("lag_1y")
m.add_regressor("rolling_7d_lag30")
m.fit(train_df)

forecast_test = m.predict(test_df[["ds", "temperature_c", "solar_radiation_wm2", "lag_1y", "rolling_7d_lag30"]])
mape_total = mean_absolute_percentage_error(test_df["y"], forecast_test["yhat"]) * 100.0
print(f"  D3 Total DISCOM 30-day Test MAPE: {mape_total:.2f}% (Target <= 5.00%)")

# Also generate 30-day forward forecast per division
div_forecasts = []
for div, g in zone_df.groupby("division"):
    dg = (
        g.groupby(g["datetime"].dt.date)
        .agg(y=("demand_mw", "mean"), temperature_c=("temperature_c", "mean"))
        .reset_index()
        .rename(columns={"datetime": "ds"})
    )
    dg["ds"] = pd.to_datetime(dg["ds"])
    dm = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    dm.add_regressor("temperature_c")
    dm.fit(dg.iloc[:-30])
    fc_t = dm.predict(dg.iloc[-30:][["ds", "temperature_c"]])
    div_mape = mean_absolute_percentage_error(dg.iloc[-30:]["y"], fc_t["yhat"]) * 100.0
    # Future 30 days using seasonal temperature climatology
    future_dates = pd.date_range(dg["ds"].max() + pd.Timedelta(days=1), periods=30, freq="D")
    temp_clim = dg.tail(30)["temperature_c"].values
    fut_df = pd.DataFrame({"ds": future_dates, "temperature_c": temp_clim})
    fc_fut = dm.predict(fut_df)
    for idx_r, r in fc_fut.iterrows():
        div_forecasts.append({
            "date": r["ds"].strftime("%Y-%m-%d"),
            "division": div,
            "predicted_demand_mw": round(float(r["yhat"]), 3),
            "yhat_lower_mw": round(float(r["yhat_lower"]), 3),
            "yhat_upper_mw": round(float(r["yhat_upper"]), 3),
            "test_mape_pct": round(float(div_mape), 2),
        })

d3_csv = pd.DataFrame(div_forecasts)
d3_csv.to_csv(os.path.join(OUT_DIR, "d3_demand_forecast_30d.csv"), index=False)

# Save test actual vs predicted for dashboard & charts
test_vs_pred = pd.DataFrame({
    "date": test_df["ds"].dt.strftime("%Y-%m-%d"),
    "actual_mw": np.round(test_df["y"].values, 3),
    "predicted_mw": np.round(forecast_test["yhat"].values, 3),
    "lower_mw": np.round(forecast_test["yhat_lower"].values, 3),
    "upper_mw": np.round(forecast_test["yhat_upper"].values, 3),
})
test_vs_pred.to_csv(os.path.join(OUT_DIR, "d3_test_actual_vs_pred.csv"), index=False)
joblib.dump(m, os.path.join(MODEL_DIR, "demand_prophet.joblib"))

# Plot D3 Actual vs Predicted
fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=200)
ax.plot(pd.to_datetime(test_vs_pred["date"]), test_vs_pred["actual_mw"], label="Actual Demand (MW)", color="#1e3a5f", lw=2.2)
ax.plot(pd.to_datetime(test_vs_pred["date"]), test_vs_pred["predicted_mw"], label="Prophet Forecast (MW)", color="#d97706", lw=2.2, ls="--")
ax.fill_between(pd.to_datetime(test_vs_pred["date"]), test_vs_pred["lower_mw"], test_vs_pred["upper_mw"], color="#d97706", alpha=0.15, label="95% Confidence Band")
ax.set_title(f"30-Day Holdout Demand Forecast vs. Actual (MAPE = {mape_total:.2f}%)", fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Mean Daily Demand (MW)")
ax.legend(loc="upper right")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "d3_forecast_actual_vs_pred.png"), dpi=200)
plt.close()

metrics_summary["demand_forecast_mape_pct"] = round(float(mape_total), 2)

# ==============================================================================
# D4: Theft & Anomaly Detection (Isolation Forest + XGBoost + SHAP) >= 80% Precision
# ==============================================================================
print("=== D4: Training Theft Detection (Isolation Forest + XGBoost + SHAP) ===")
theft_features = [
    "billed_to_actual_ratio",
    "voltage_drop_pct",
    "power_factor",
    "zero_usage_days_30d",
    "night_consumption_ratio",
    "avg_payment_delay_days",
    "actual_monthly_kwh",
    "billed_monthly_kwh",
]
X_t = consumer_df[theft_features].copy()
y_t = consumer_df["theft_flag"].values

iforest = IsolationForest(contamination=0.12, random_state=42)
iforest.fit(X_t)
iso_score = -iforest.decision_function(X_t)  # higher = more anomalous
X_t["iforest_anomaly_score"] = iso_score

feat_cols_xgb = theft_features + ["iforest_anomaly_score"]
X_tr, X_te, y_tr, y_te = train_test_split(X_t[feat_cols_xgb], y_t, test_size=0.25, stratify=y_t, random_state=42)

xgb_theft = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.06,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42,
    eval_metric="logloss",
)
xgb_theft.fit(X_tr, y_tr)
y_prob_te = xgb_theft.predict_proba(X_te)[:, 1]
y_pred_te = (y_prob_te >= 0.5).astype(int)
prec_theft = precision_score(y_te, y_pred_te) * 100.0
rec_theft = recall_score(y_te, y_pred_te) * 100.0
auc_theft = roc_auc_score(y_te, y_prob_te)
print(f"  D4 Theft Detection Precision: {prec_theft:.2f}% (Target >= 80%), Recall: {rec_theft:.2f}%, AUC: {auc_theft:.3f}")

# SHAP explanations for all consumers
explainer = shap.TreeExplainer(xgb_theft)
shap_vals = explainer.shap_values(X_t[feat_cols_xgb])

readable_names = {
    "billed_to_actual_ratio": "Low billed-to-actual ratio",
    "voltage_drop_pct": "High voltage drop (%)",
    "power_factor": "Abnormal power factor",
    "zero_usage_days_30d": "Extended zero-usage days",
    "night_consumption_ratio": "High night-time load share",
    "avg_payment_delay_days": "Payment delay pattern",
    "actual_monthly_kwh": "High actual kWh load",
    "billed_monthly_kwh": "Low billed kWh",
    "iforest_anomaly_score": "Isolation Forest anomaly score",
}

all_probs = xgb_theft.predict_proba(X_t[feat_cols_xgb])[:, 1]
top_reasons_list = []
for i in range(len(X_t)):
    sv = shap_vals[i]
    top_idx = np.argsort(np.abs(sv))[::-1][:3]
    reasons = [f"{readable_names[feat_cols_xgb[j]]} ({sv[j]:+.2f})" for j in top_idx]
    top_reasons_list.append("; ".join(reasons))

scorecard = pd.DataFrame({
    "consumer_id": consumer_df["consumer_id"],
    "division": consumer_df["division"],
    "feeder_id": consumer_df["feeder_id"],
    "category": consumer_df["category"],
    "actual_monthly_kwh": consumer_df["actual_monthly_kwh"],
    "billed_monthly_kwh": consumer_df["billed_monthly_kwh"],
    "risk_score": np.round(all_probs * 100.0, 2),
    "flagged_theft": (all_probs >= 0.5).astype(int),
    "actual_theft": consumer_df["theft_flag"],
    "top_reasons": top_reasons_list,
}).sort_values("risk_score", ascending=False)
scorecard.to_csv(os.path.join(OUT_DIR, "d4_consumer_risk_scorecard.csv"), index=False)

joblib.dump(iforest, os.path.join(MODEL_DIR, "theft_iforest.joblib"))
joblib.dump(xgb_theft, os.path.join(MODEL_DIR, "theft_xgboost.joblib"))
metrics_summary["theft_precision_pct"] = round(float(prec_theft), 2)
metrics_summary["theft_recall_pct"] = round(float(rec_theft), 2)
metrics_summary["theft_auc_roc"] = round(float(auc_theft), 3)

# ==============================================================================
# D5: Outage Risk & Feeder Health Model (Random Forest) — Target AUC-ROC >= 0.78
# ==============================================================================
print("=== D5: Training Outage Risk Random Forest & Computing Feeder Health Score ===")
outage_feats = [
    "transformer_age_yrs",
    "monthly_overload_hrs",
    "monthly_outage_count",
    "tech_loss_pct",
    "peak_load_util_pct",
    "ambient_temp_c",
]
X_o = feeder_hist_df[outage_feats]
y_o = feeder_hist_df["outage_flag"].values
Xo_tr, Xo_te, yo_tr, yo_te = train_test_split(X_o, y_o, test_size=0.25, stratify=y_o, random_state=42)

rf_outage = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
rf_outage.fit(Xo_tr, yo_tr)
yo_prob = rf_outage.predict_proba(Xo_te)[:, 1]
auc_outage = roc_auc_score(yo_te, yo_prob)
print(f"  D5 Outage Prediction AUC-ROC: {auc_outage:.3f} (Target >= 0.78)")

# Score all 24 feeders using current snapshot mapped to monthly features
feeder_cur_X = pd.DataFrame({
    "transformer_age_yrs": feeder_df["transformer_age_yrs"],
    "monthly_overload_hrs": feeder_df["overload_hours_yr"] / 12.0,
    "monthly_outage_count": feeder_df["outage_count_12m"] / 12.0,
    "tech_loss_pct": feeder_df["tech_loss_pct"],
    "peak_load_util_pct": 55 + feeder_df["transformer_age_yrs"] * 0.7 + (feeder_df["overload_hours_yr"] / 12.0) * 0.4,
    "ambient_temp_c": 32.0,
})
feeder_df["outage_prob_30d"] = np.round(rf_outage.predict_proba(feeder_cur_X)[:, 1], 4)

# Feeder Health Score (0-100): 100 - weighted penalty of age, outage count, loss %, overload hours
age_norm = np.clip(feeder_df["transformer_age_yrs"] / 35.0, 0, 1)
outage_norm = np.clip(feeder_df["outage_count_12m"] / 45.0, 0, 1)
loss_norm = np.clip(feeder_df["atc_loss_pct"] / 40.0, 0, 1)
overload_norm = np.clip(feeder_df["overload_hours_yr"] / 600.0, 0, 1)
penalty = 0.25 * age_norm + 0.30 * outage_norm + 0.25 * loss_norm + 0.20 * overload_norm
feeder_df["health_score"] = np.round(np.clip(100.0 * (1.0 - penalty), 5.0, 98.0), 1)
feeder_df["health_tier"] = pd.cut(
    feeder_df["health_score"],
    bins=[0, 45, 70, 100],
    labels=["Critical", "Watchlist", "Healthy"],
)

feeder_df.to_csv(os.path.join(OUT_DIR, "d5_feeder_health_scores.csv"), index=False)
joblib.dump(rf_outage, os.path.join(MODEL_DIR, "outage_rf.joblib"))
metrics_summary["outage_auc_roc"] = round(float(auc_outage), 3)

# ==============================================================================
# D6: Consumer Segmentation (K-Means, 5 clusters) & Payment Default (AUC >= 0.80)
# ==============================================================================
print("=== D6: K-Means Consumer Segmentation & Payment Default Classifier ===")
seg_feats = [
    "actual_monthly_kwh",
    "billed_to_actual_ratio",
    "collection_rate",
    "avg_payment_delay_days",
    "night_consumption_ratio",
]
scaler_km = StandardScaler()
X_km = scaler_km.fit_transform(consumer_df[seg_feats])
kmeans = KMeans(n_clusters=5, random_state=42, n_init=20)
consumer_df["cluster_id"] = kmeans.fit_predict(X_km)

# Map each cluster deterministically to VIP, Theft-Suspect, Defaulter, Low-Usage, At-Risk
c_stats = consumer_df.groupby("cluster_id")[seg_feats].mean()
assigned = {}
remaining = set(c_stats.index)

# 1. Theft-Suspect: lowest billed_to_actual_ratio
c_theft = c_stats.loc[list(remaining), "billed_to_actual_ratio"].idxmin()
assigned[c_theft] = "Theft-Suspect"
remaining.remove(c_theft)

# 2. Defaulter: highest avg_payment_delay_days among remaining
c_def = c_stats.loc[list(remaining), "avg_payment_delay_days"].idxmax()
assigned[c_def] = "Defaulter"
remaining.remove(c_def)

# 3. Low-Usage: lowest actual_monthly_kwh among remaining
c_low = c_stats.loc[list(remaining), "actual_monthly_kwh"].idxmin()
assigned[c_low] = "Low-Usage"
remaining.remove(c_low)

# 4. At-Risk: higher delay / lower collection among remaining 2
rem_list = list(remaining)
if c_stats.loc[rem_list[0], "avg_payment_delay_days"] >= c_stats.loc[rem_list[1], "avg_payment_delay_days"]:
    assigned[rem_list[0]] = "At-Risk"
    assigned[rem_list[1]] = "VIP"
else:
    assigned[rem_list[1]] = "At-Risk"
    assigned[rem_list[0]] = "VIP"

consumer_df["segment"] = consumer_df["cluster_id"].map(assigned)

# Payment Default Classifier (Target AUC-ROC >= 0.80)
def_feats = [
    "collection_rate",
    "avg_payment_delay_days",
    "late_payments_12m",
    "outstanding_rs",
    "monthly_bill_rs",
    "actual_monthly_kwh",
]
X_d = consumer_df[def_feats]
y_d = consumer_df["default_flag"].values
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_d, y_d, test_size=0.25, stratify=y_d, random_state=42)
xgb_def = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.06, random_state=42, eval_metric="logloss")
xgb_def.fit(Xd_tr, yd_tr)
yd_prob = xgb_def.predict_proba(Xd_te)[:, 1]
auc_default = roc_auc_score(yd_te, yd_prob)
print(f"  D6 Payment Default AUC-ROC: {auc_default:.3f} (Target >= 0.80)")

consumer_df["default_probability"] = np.round(xgb_def.predict_proba(X_d)[:, 1], 4)
consumer_df.to_csv(os.path.join(OUT_DIR, "d6_consumer_segments.csv"), index=False)

seg_summary = consumer_df.groupby("segment").agg(
    consumer_count=("consumer_id", "count"),
    avg_actual_kwh=("actual_monthly_kwh", "mean"),
    avg_billed_kwh=("billed_monthly_kwh", "mean"),
    avg_bill_rs=("monthly_bill_rs", "mean"),
    avg_collection_rate_pct=("collection_rate", lambda s: s.mean() * 100.0),
    avg_delay_days=("avg_payment_delay_days", "mean"),
    avg_default_prob_pct=("default_probability", lambda s: s.mean() * 100.0),
).round(2).reset_index()
seg_summary.to_csv(os.path.join(OUT_DIR, "d6_segment_summary.csv"), index=False)

joblib.dump(kmeans, os.path.join(MODEL_DIR, "segmentation_kmeans.joblib"))
joblib.dump(scaler_km, os.path.join(MODEL_DIR, "segmentation_scaler.joblib"))
joblib.dump(xgb_def, os.path.join(MODEL_DIR, "default_xgb.joblib"))
metrics_summary["default_auc_roc"] = round(float(auc_default), 3)

# ==============================================================================
# D7: Revenue Leakage Report (CERC MYT Tariff Rates Rs/kWh)
# ==============================================================================
print("=== D7: Computing Revenue Leakage by Division & Feeder ===")
# Weighted CERC MYT average tariff per division from consumer mix
div_tariff = consumer_df.groupby("division").apply(
    lambda g: np.average(g["tariff_rs_kwh"], weights=g["actual_monthly_kwh"])
).to_dict()

feeder_rev = feeder_df.copy()
feeder_rev["avg_tariff_rs_kwh"] = feeder_rev["division"].map(div_tariff).round(2)
feeder_rev["annual_input_kwh"] = feeder_rev["annual_input_mwh"] * 1000.0
feeder_rev["tech_loss_kwh"] = feeder_rev["annual_input_kwh"] * (feeder_rev["tech_loss_pct"] / 100.0)
feeder_rev["comm_loss_kwh"] = feeder_rev["annual_input_kwh"] * (feeder_rev["comm_loss_pct"] / 100.0)
feeder_rev["total_loss_kwh"] = feeder_rev["tech_loss_kwh"] + feeder_rev["comm_loss_kwh"]
feeder_rev["tech_loss_rs_lakhs"] = np.round((feeder_rev["tech_loss_kwh"] * feeder_rev["avg_tariff_rs_kwh"]) / 1e5, 2)
feeder_rev["comm_loss_rs_lakhs"] = np.round((feeder_rev["comm_loss_kwh"] * feeder_rev["avg_tariff_rs_kwh"]) / 1e5, 2)
feeder_rev["total_loss_rs_lakhs"] = np.round(feeder_rev["tech_loss_rs_lakhs"] + feeder_rev["comm_loss_rs_lakhs"], 2)
feeder_rev.to_csv(os.path.join(OUT_DIR, "d7_revenue_leakage_feeder.csv"), index=False)

div_rev = feeder_rev.groupby("division").agg(
    feeders=("feeder_id", "count"),
    annual_input_mwh=("annual_input_mwh", "sum"),
    avg_atc_loss_pct=("atc_loss_pct", "mean"),
    avg_tariff_rs_kwh=("avg_tariff_rs_kwh", "mean"),
    tech_loss_rs_cr=("tech_loss_rs_lakhs", lambda s: round(s.sum() / 100.0, 2)),
    comm_loss_rs_cr=("comm_loss_rs_lakhs", lambda s: round(s.sum() / 100.0, 2)),
    total_loss_rs_cr=("total_loss_rs_lakhs", lambda s: round(s.sum() / 100.0, 2)),
).round(2).reset_index().sort_values("total_loss_rs_cr", ascending=False)
div_rev.to_csv(os.path.join(OUT_DIR, "d7_revenue_leakage_division.csv"), index=False)

total_loss_cr = div_rev["total_loss_rs_cr"].sum()
comm_loss_cr = div_rev["comm_loss_rs_cr"].sum()
tech_loss_cr = div_rev["tech_loss_rs_cr"].sum()
metrics_summary["total_annual_leakage_rs_cr"] = round(float(total_loss_cr), 2)
metrics_summary["commercial_theft_leakage_rs_cr"] = round(float(comm_loss_cr), 2)
metrics_summary["technical_leakage_rs_cr"] = round(float(tech_loss_cr), 2)

with open(os.path.join(OUT_DIR, "metrics_summary.json"), "w") as f:
    json.dump(metrics_summary, f, indent=2)

print("\n=== ALL 4 ML BENCHMARKS SUMMARY ===")
print(json.dumps(metrics_summary, indent=2))
