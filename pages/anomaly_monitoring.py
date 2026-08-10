"""
Streamlit Page: Anomaly & Potential Leakage Monitoring
Detects unusual consumption surges, abnormal spikes, and flags potential leakage events using Isolation Forest.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils import COLOR_PALETTE, df_to_csv_bytes, format_number
from src.anomaly_detection import AnomalyDetector

def render(df_raw: pd.DataFrame, df_clean: pd.DataFrame, df_feat: pd.DataFrame, feature_cols: list, col_map: dict):
    st.title("🚨 Anomaly & Potential Leakage Monitoring System")
    st.markdown("*Real-time detection of abnormal consumption spikes, sudden surges, and potential pipe leakage events.*")
    st.markdown("---")

    date_col = col_map["date"]
    target_col = col_map["target"]
    district_col = col_map.get("district")

    # Contamination Adjustment Slider
    with st.expander("⚙️ Anomaly Detector Parameters", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            contamination = st.slider(
                "Detector Sensitivity (Contamination Rate %)",
                min_value=1.0,
                max_value=10.0,
                value=3.0,
                step=0.5,
                help="Higher contamination rate flags more subtle deviations as anomalies."
            ) / 100.0
            
        with c2:
            if district_col and district_col in df_clean.columns:
                selected_dist = st.selectbox(
                    "Filter by District",
                    options=["All Districts"] + df_clean[district_col].unique().tolist()
                )
            else:
                selected_dist = "All Districts"

    # Filter District if requested
    df_eval = df_clean.copy()
    if selected_dist != "All Districts" and district_col:
        df_eval = df_eval[df_eval[district_col] == selected_dist]

    # Run Detector
    detector = AnomalyDetector(contamination=contamination)
    df_anom = detector.detect_anomalies(df_eval)

    # Anomaly KPI Summary
    total_anoms = (df_anom["anomaly_severity"] != "NORMAL").sum()
    critical_anoms = (df_anom["anomaly_severity"] == "CRITICAL").sum()
    warning_anoms = (df_anom["anomaly_severity"] == "WARNING").sum()
    max_dev = df_anom["deviation_pct"].max()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Anomalies Detected", f"{total_anoms:,}")
    k2.metric("Critical Surge Alerts", f"{critical_anoms}", delta=f"{critical_anoms} Severe", delta_color="inverse")
    k3.metric("Moderate Warnings", f"{warning_anoms}", delta=f"{warning_anoms} Warnings", delta_color="off")
    k4.metric("Max Spike Deviation", f"+{max_dev:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive Visualization: Consumption with Highlighted Anomalies
    st.subheader("📈 Historical Consumption with Anomaly Highlights")
    
    fig_anom = go.Figure()
    
    # Baseline normal consumption trace
    df_normal = df_anom[df_anom["anomaly_severity"] == "NORMAL"]
    fig_anom.add_trace(go.Scatter(
        x=df_anom[date_col],
        y=df_anom[target_col],
        mode='lines',
        name='Consumption Trend',
        line=dict(color=COLOR_PALETTE["accent"], width=1.5),
        opacity=0.6
    ))
    
    # Warning Anomalies Trace
    df_warn = df_anom[df_anom["anomaly_severity"] == "WARNING"]
    if len(df_warn) > 0:
        fig_anom.add_trace(go.Scatter(
            x=df_warn[date_col],
            y=df_warn[target_col],
            mode='markers',
            name='Moderate Warning',
            marker=dict(color=COLOR_PALETTE["warning"], size=8, symbol='diamond')
        ))
        
    # Critical Anomalies Trace
    df_crit = df_anom[df_anom["anomaly_severity"] == "CRITICAL"]
    if len(df_crit) > 0:
        fig_anom.add_trace(go.Scatter(
            x=df_crit[date_col],
            y=df_crit[target_col],
            mode='markers',
            name='Critical Surge / Leakage Risk',
            marker=dict(color=COLOR_PALETTE["danger"], size=10, symbol='x')
        ))

    fig_anom.update_layout(
        template="plotly_dark",
        xaxis_title="Date",
        yaxis_title="Water Usage (m³)",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_anom, use_container_width=True)

    # Anomaly Event Table
    st.subheader("📋 Detected Anomaly Event Log")
    
    df_events = df_anom[df_anom["anomaly_severity"] != "NORMAL"].sort_values(by=date_col, ascending=False)
    
    if len(df_events) > 0:
        cols_to_show = [date_col, target_col, 'baseline_consumption', 'deviation_pct', 'z_score', 'anomaly_severity', 'leakage_tag']
        if district_col and district_col in df_events.columns:
            cols_to_show.insert(1, district_col)
            
        show_events = df_events[cols_to_show].copy()
        show_events[target_col] = show_events[target_col].round(2)
        show_events['baseline_consumption'] = show_events['baseline_consumption'].round(2)
        show_events['deviation_pct'] = show_events['deviation_pct'].round(1).astype(str) + " %"
        show_events['z_score'] = show_events['z_score'].round(2)
        
        def highlight_severity(val):
            if val == "CRITICAL":
                return "background-color: #7F1D1D; color: #FCA5A5; font-weight: bold;"
            elif val == "WARNING":
                return "background-color: #78350F; color: #FDE68A; font-weight: bold;"
            return ""

        styled_events = show_events.style.map(highlight_severity, subset=["anomaly_severity"])
        st.dataframe(styled_events, use_container_width=True, hide_index=True)
    else:
        st.success("No abnormal spikes or leakage events detected under current threshold settings.")

    st.markdown("---")
    
    # Download Anomaly Report CSV
    st.subheader("📥 Export Anomaly Monitoring Report")
    st.download_button(
        label="Download Anomaly Report (CSV)",
        data=df_to_csv_bytes(df_anom),
        file_name="water_consumption_anomaly_report.csv",
        mime="text/csv"
    )
