import os
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import folium
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Smart Energy Analytics & AT&C Loss Reduction",
    page_icon="⚡",
    layout="wide",
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")

@st.cache_data
def load_data():
    with open(os.path.join(OUT_DIR, "metrics_summary.json")) as f:
        metrics = json.load(f)
    feeders = pd.read_csv(os.path.join(OUT_DIR, "d5_feeder_health_scores.csv"))
    scorecard = pd.read_csv(os.path.join(OUT_DIR, "d4_consumer_risk_scorecard.csv"))
    segments = pd.read_csv(os.path.join(OUT_DIR, "d6_consumer_segments.csv"))
    seg_summary = pd.read_csv(os.path.join(OUT_DIR, "d6_segment_summary.csv"))
    forecast_30d = pd.read_csv(os.path.join(OUT_DIR, "d3_demand_forecast_30d.csv"))
    test_vs_pred = pd.read_csv(os.path.join(OUT_DIR, "d3_test_actual_vs_pred.csv"))
    div_rev = pd.read_csv(os.path.join(OUT_DIR, "d7_revenue_leakage_division.csv"))
    return metrics, feeders, scorecard, segments, seg_summary, forecast_30d, test_vs_pred, div_rev

metrics, feeders, scorecard, segments, seg_summary, forecast_30d, test_vs_pred, div_rev = load_data()

st.sidebar.title("⚡ Smart Energy Analytics")
page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "1. Executive KPIs",
        "2. Demand Forecast",
        "3. Theft Flags & SHAP",
        "4. Feeder Health Map",
    ],
)

divisions = ["All Divisions"] + sorted(feeders["division"].unique().tolist())
selected_div = st.sidebar.selectbox("Filter by Division", divisions)

if selected_div != "All Divisions":
    f_filt = feeders[feeders["division"] == selected_div]
    s_filt = scorecard[scorecard["division"] == selected_div]
    c_filt = segments[segments["division"] == selected_div]
    fc_filt = forecast_30d[forecast_30d["division"] == selected_div]
    rev_filt = div_rev[div_rev["division"] == selected_div]
else:
    f_filt = feeders
    s_filt = scorecard
    c_filt = segments
    fc_filt = forecast_30d.groupby("date", as_index=False)[["predicted_demand_mw", "yhat_lower_mw", "yhat_upper_mw"]].sum()
    rev_filt = div_rev

# ==============================================================================
# PAGE 1: KPIs
# ==============================================================================
if page == "1. Executive KPIs":
    st.title("DISCOM Executive KPI Overview")
    st.caption(f"Scope: {selected_div} | CERC MYT Compliance & Revenue Protection")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mean AT&C Loss (%)", f"{f_filt['atc_loss_pct'].mean():.2f}%", f"{f_filt['atc_loss_pct'].mean() - 15.0:+.2f}% vs 15% CERC")
    col2.metric("SAIDI (Hours/Yr)", f"{f_filt['saidi_hours'].mean():.2f} hrs", f"{f_filt['saidi_hours'].mean() - 12.0:+.2f}h vs 12h target")
    col3.metric("SAIFI (Interruptions/Yr)", f"{f_filt['saifi'].mean():.2f}", f"{len(f_filt[f_filt['health_tier']=='Critical'])} critical feeders")
    col4.metric("Collection Efficiency", f"{c_filt['collection_rate'].mean()*100:.2f}%", f"Rs {rev_filt['total_loss_rs_cr'].sum():.2f} Cr Annual Loss")

    c1, c2 = st.columns(2)
    with c1:
        fig_rev = px.bar(
            rev_filt.sort_values("total_loss_rs_cr", ascending=True),
            y="division",
            x=["tech_loss_rs_cr", "comm_loss_rs_cr"],
            orientation="h",
            title="Annual Revenue Leakage by Division (Rs Crore)",
            labels={"value": "Rs Crore", "variable": "Loss Type"},
        )
        st.plotly_chart(fig_rev, use_container_width=True)
    with c2:
        seg_cnt = c_filt["segment"].value_counts().reset_index()
        seg_cnt.columns = ["segment", "count"]
        fig_seg = px.pie(seg_cnt, names="segment", values="count", hole=0.45, title="Consumer Segment Distribution (K-Means)")
        st.plotly_chart(fig_seg, use_container_width=True)

# ==============================================================================
# PAGE 2: Demand Forecast
# ==============================================================================
elif page == "2. Demand Forecast":
    st.title("Pillar 1: 30-Day Electricity Demand Forecast (Prophet)")
    st.metric("Holdout Test MAPE (Total DISCOM)", f"{metrics['demand_forecast_mape_pct']:.2f}%", "Target <= 5.00%")

    if selected_div == "All Divisions":
        fig_tvp = go.Figure()
        fig_tvp.add_trace(go.Scatter(x=test_vs_pred["date"], y=test_vs_pred["actual_mw"], name="Actual (MW)", line=dict(color="#1e3a5f", width=2.5)))
        fig_tvp.add_trace(go.Scatter(x=test_vs_pred["date"], y=test_vs_pred["predicted_mw"], name="Prophet Forecast (MW)", line=dict(color="#d97706", width=2.5, dash="dash")))
        fig_tvp.update_layout(title="30-Day Holdout Validation: Actual vs. Predicted Demand", xaxis_title="Date", yaxis_title="Demand (MW)")
        st.plotly_chart(fig_tvp, use_container_width=True)

    fig_fut = px.line(fc_filt, x="date", y="predicted_demand_mw", title=f"Next 30-Day Forward Demand Forecast ({selected_div})", labels={"predicted_demand_mw": "Predicted Demand (MW)"})
    st.plotly_chart(fig_fut, use_container_width=True)
    st.dataframe(fc_filt.head(30), use_container_width=True)

# ==============================================================================
# PAGE 3: Theft Flags & SHAP
# ==============================================================================
elif page == "3. Theft Flags & SHAP":
    st.title("Pillar 2: Theft & Anomaly Detection (XGBoost + Isolation Forest + SHAP)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Model Precision", f"{metrics['theft_precision_pct']:.1f}%", "Target >= 80%")
    c2.metric("Flagged Consumers", f"{len(s_filt[s_filt['risk_score'] >= 50])}", f"of {len(s_filt)} in scope")
    c3.metric("Model AUC-ROC", f"{metrics['theft_auc_roc']:.3f}")

    min_risk = st.slider("Minimum Risk Score Filter", 0, 100, 50)
    flagged_tbl = s_filt[s_filt["risk_score"] >= min_risk]
    fig_hist = px.histogram(s_filt, x="risk_score", nbins=25, title="Consumer Theft Risk Score Distribution", color_discrete_sequence=["#dc2626"])
    st.plotly_chart(fig_hist, use_container_width=True)
    st.subheader(f"Flagged Consumer Risk Scorecard (Score >= {min_risk})")
    st.dataframe(flagged_tbl[["consumer_id", "division", "feeder_id", "category", "risk_score", "actual_monthly_kwh", "billed_monthly_kwh", "top_reasons"]].head(100), use_container_width=True)

# ==============================================================================
# PAGE 4: Feeder Health Map
# ==============================================================================
elif page == "4. Feeder Health Map":
    st.title("Pillar 3: Feeder Health Score & Outage Risk Map")
    tier_opt = st.multiselect("Health Tier Filter", ["Critical", "Watchlist", "Healthy"], default=["Critical", "Watchlist", "Healthy"])
    map_df = f_filt[f_filt["health_tier"].isin(tier_opt)]

    m = folium.Map(location=[map_df["lat"].mean() if len(map_df) else 28.62, map_df["lon"].mean() if len(map_df) else 77.15], zoom_start=11)
    color_map = {"Critical": "red", "Watchlist": "orange", "Healthy": "green"}
    for _, row in map_df.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=9,
            color=color_map.get(str(row["health_tier"]), "blue"),
            fill=True,
            fill_opacity=0.8,
            popup=(
                f"<b>{row['feeder_id']} ({row['feeder_name']})</b><br>"
                f"Health Score: {row['health_score']}/100 ({row['health_tier']})<br>"
                f"Outage Prob (30d): {row['outage_prob_30d']*100:.1f}%<br>"
                f"AT&C Loss: {row['atc_loss_pct']:.1f}%"
            ),
        ).add_to(m)
    components.html(m._repr_html_(), height=480)
    st.dataframe(map_df.sort_values("health_score")[["feeder_id", "feeder_name", "division", "health_score", "health_tier", "outage_prob_30d", "atc_loss_pct", "transformer_age_yrs", "overload_hours_yr"]], use_container_width=True)
