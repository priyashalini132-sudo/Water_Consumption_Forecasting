"""
Streamlit Page: Executive Dashboard
Displays high-level KPI cards, overall demand trends, district consumption split, and risk summaries.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils import COLOR_PALETTE, format_number
from src.eda import EDAAnalyzer
from src.anomaly_detection import AnomalyDetector
from src.forecasting import WaterForecaster
from src.prediction import Predictor

def render(df_raw: pd.DataFrame, df_clean: pd.DataFrame, df_feat: pd.DataFrame, feature_cols: list, col_map: dict):
    st.title("💧 Water Utility Executive Dashboard")
    st.markdown("*Real-time smart-city monitoring, water consumption analytics, and demand forecasting overview.*")
    st.markdown("---")

    date_col = col_map["date"]
    target_col = col_map["target"]
    district_col = col_map.get("district")

    # Initialize modules
    eda = EDAAnalyzer(df_clean, col_map)
    summary_stats = eda.get_summary_statistics()

    detector = AnomalyDetector()
    df_anom = detector.detect_anomalies(df_clean)
    anom_count = (df_anom["anomaly_severity"] != "NORMAL").sum()
    critical_count = (df_anom["anomaly_severity"] == "CRITICAL").sum()

    # Load predictor for forecast KPI
    predictor = Predictor()
    pred_7d_total = summary_stats["avg_daily_consumption"] * 7
    if predictor.model is not None:
        try:
            forecaster = WaterForecaster(predictor.model, predictor.feature_cols)
            df_fc = forecaster.forecast_future(df_clean, horizon_days=7)
            pred_7d_total = df_fc["Predicted_Water_Consumption_m3"].sum()
        except Exception:
            pass

    # Top KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Historical Demand", f"{format_number(summary_stats['total_consumption'])} m³")
    with col2:
        st.metric("Daily Avg Consumption", f"{format_number(summary_stats['avg_daily_consumption'])} m³/day")
    with col3:
        st.metric("Peak Record Usage", f"{format_number(summary_stats['max_consumption'])} m³")
    with col4:
        st.metric("Next 7-Day Forecast", f"{format_number(pred_7d_total)} m³")
    with col5:
        st.metric("Anomaly/Spike Alerts", f"{anom_count}", delta=f"{critical_count} Critical", delta_color="inverse")

    st.markdown("---")

    # Main Visualizations: Consumption Trend
    st.subheader("📈 System-Wide Water Consumption Trend & 7-Day Moving Average")
    
    daily_trend = df_clean.groupby(date_col)[target_col].sum().reset_index()
    daily_trend['Rolling_7D'] = daily_trend[target_col].rolling(7, min_periods=1).mean()
    
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=daily_trend[date_col],
        y=daily_trend[target_col],
        mode='lines',
        name='Daily Water Consumption',
        line=dict(color=COLOR_PALETTE["accent"], width=1.5),
        opacity=0.6
    ))
    fig_trend.add_trace(go.Scatter(
        x=daily_trend[date_col],
        y=daily_trend['Rolling_7D'],
        mode='lines',
        name='7-Day Moving Average',
        line=dict(color=COLOR_PALETTE["secondary"], width=3)
    ))
    fig_trend.update_layout(
        template="plotly_dark",
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Date",
        yaxis_title="Water Consumption (m³)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    # Two Column Layout: District Split & Risk Alert Summary
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("🏙️ Consumption by District")
        if district_col and district_col in df_clean.columns:
            dist_summary = eda.get_district_summary()
            fig_pie = px.pie(
                dist_summary,
                names=district_col,
                values="Total_Consumption",
                hole=0.4,
                color_discrete_sequence=COLOR_PALETTE["district_colors"]
            )
            fig_pie.update_layout(template="plotly_dark", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("District metadata is not explicitly present in current view.")

    with col_right:
        st.subheader("🚨 Recent Anomaly & Potential Leakage Warnings")
        recent_anoms = df_anom[df_anom["anomaly_severity"] != "NORMAL"].tail(7)
        if len(recent_anoms) > 0:
            display_cols = [date_col, target_col, 'baseline_consumption', 'deviation_pct', 'anomaly_severity']
            if district_col and district_col in recent_anoms.columns:
                display_cols.insert(1, district_col)
            
            show_df = recent_anoms[display_cols].copy()
            show_df['deviation_pct'] = show_df['deviation_pct'].round(1).astype(str) + " %"
            show_df[target_col] = show_df[target_col].round(2)
            show_df['baseline_consumption'] = show_df['baseline_consumption'].round(2)
            st.dataframe(show_df, use_container_width=True, hide_index=True)
        else:
            st.success("No abnormal spikes or critical leakage risks detected in recent observations.")
