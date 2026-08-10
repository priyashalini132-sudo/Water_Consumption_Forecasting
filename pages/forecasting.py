"""
Streamlit Page: Water Demand Forecasting
Allows users to select forecast horizons (7, 14, 30 days) and district filters, displays predictions,
and enables CSV forecast export.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils import COLOR_PALETTE, df_to_csv_bytes, format_number
from src.forecasting import WaterForecaster
from src.demand_scoring import DemandScorer
from src.prediction import Predictor
from src.model_training import ModelTrainer

def render(df_raw: pd.DataFrame, df_clean: pd.DataFrame, df_feat: pd.DataFrame, feature_cols: list, col_map: dict):
    st.title("🔮 Water Demand Forecasting Module")
    st.markdown("*Predict future household and district-level water demand for effective resource planning.*")
    st.markdown("---")

    date_col = col_map["date"]
    target_col = col_map["target"]
    district_col = col_map.get("district")

    # Forecasting Configuration Container
    with st.container():
        st.subheader("⚙️ Forecast Settings")
        c1, c2, c3 = st.columns(3)

        with c1:
            horizon_option = st.selectbox(
                "Select Forecast Horizon",
                options=["Next 7 Days", "Next 14 Days", "Next 30 Days"],
                index=0
            )
            horizon_days = int(horizon_option.split()[1])

        with c2:
            if district_col and district_col in df_clean.columns:
                district_opts = ["All Districts"] + df_clean[district_col].unique().tolist()
                selected_dist = st.selectbox("Select District", options=district_opts, index=0)
            else:
                selected_dist = "All Districts"
                st.info("General System View")

        with c3:
            predictor = Predictor()
            if predictor.model is not None:
                st.success(f"Active Saved Model: **{predictor.metadata.get('best_model_name', 'Trained Model')}**")
                model_obj = predictor.model
                cols_used = predictor.feature_cols
            else:
                st.warning("No saved model found. Fitting XGBoost baseline model...")
                trainer = ModelTrainer()
                models_dict, _, best_name = trainer.train_all_models(df_feat, feature_cols, col_map)
                model_obj = models_dict[best_name]
                cols_used = feature_cols

    st.markdown("---")

    # Forecast Generation
    with st.spinner(f"Generating {horizon_days}-day demand forecast..."):
        scorer = DemandScorer()
        scorer.fit(df_clean[target_col])
        forecaster = WaterForecaster(model_obj, cols_used, scorer)
        
        df_forecast = forecaster.forecast_future(
            historical_df=df_clean,
            horizon_days=horizon_days,
            district_filter=selected_dist,
            col_map=col_map
        )

    # Forecast KPI Cards
    st.subheader("📊 Forecast Summary & Key Metrics")
    total_forecast = df_forecast["Predicted_Water_Consumption_m3"].sum()
    avg_daily_forecast = df_forecast.groupby("Date")["Predicted_Water_Consumption_m3"].sum().mean()
    high_demand_count = (df_forecast["Demand_Category"] == "HIGH").sum()
    peak_forecast_row = df_forecast.sort_values(by="Predicted_Water_Consumption_m3", ascending=False).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Forecasted Demand", f"{format_number(total_forecast)} m³")
    k2.metric("Avg Forecasted Daily Usage", f"{format_number(avg_daily_forecast)} m³/day")
    k3.metric("Peak Forecasted Day", f"{peak_forecast_row['Date']}", delta=f"{peak_forecast_row['Predicted_Water_Consumption_m3']:.1f} m³")
    k4.metric("High Demand Days", f"{high_demand_count}", delta=f"{high_demand_count} Risk Days", delta_color="inverse")

    st.markdown("<br>", unsafe_allow_html=True)

    # Visualization: Historical + Forecast Trend
    st.subheader("📈 Historical Demand vs. Future Forecast")
    
    # Historical recent subset
    df_hist_recent = df_clean.tail(60).groupby(date_col)[target_col].sum().reset_index()
    df_fc_agg = df_forecast.groupby("Date")["Predicted_Water_Consumption_m3"].sum().reset_index()
    df_fc_agg["Date"] = pd.to_datetime(df_fc_agg["Date"])

    fig_fc = go.Figure()
    
    # Historical Trace
    fig_fc.add_trace(go.Scatter(
        x=df_hist_recent[date_col],
        y=df_hist_recent[target_col],
        mode='lines+markers',
        name='Historical Consumption',
        line=dict(color=COLOR_PALETTE["accent"], width=2.5)
    ))
    
    # Forecast Trace
    fig_fc.add_trace(go.Scatter(
        x=df_fc_agg["Date"],
        y=df_fc_agg["Predicted_Water_Consumption_m3"],
        mode='lines+markers',
        name='Predicted Demand Forecast',
        line=dict(color=COLOR_PALETTE["secondary"], width=3, dash='dash')
    ))

    fig_fc.update_layout(
        template="plotly_dark",
        xaxis_title="Date",
        yaxis_title="Water Consumption (m³)",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    # Detailed Forecast Table with Badge Styling
    st.subheader("📋 Forecast Data & Demand Categorization Table")
    
    def highlight_category(val):
        if val == "HIGH":
            return "background-color: #7F1D1D; color: #FCA5A5; font-weight: bold;"
        elif val == "MEDIUM":
            return "background-color: #78350F; color: #FDE68A; font-weight: bold;"
        elif val == "LOW":
            return "background-color: #064E3B; color: #A7F3D0; font-weight: bold;"
        return ""

    styled_df = df_forecast.style.map(highlight_category, subset=["Demand_Category"])
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    
    # CSV Export
    st.subheader("📥 Export Forecast Report")
    st.download_button(
        label="Download Forecast Results (CSV)",
        data=df_to_csv_bytes(df_forecast),
        file_name=f"water_demand_forecast_{horizon_days}d.csv",
        mime="text/csv"
    )
