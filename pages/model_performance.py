"""
Streamlit Page: Machine Learning Model Performance & Diagnostics
Displays model comparison table (MAE, RMSE, MAPE, R2), feature importance, residual analysis,
and re-training triggers.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.utils import COLOR_PALETTE, df_to_csv_bytes
from src.model_training import ModelTrainer
from src.model_evaluation import ModelEvaluator
from src.prediction import Predictor

def render(df_raw: pd.DataFrame, df_clean: pd.DataFrame, df_feat: pd.DataFrame, feature_cols: list, col_map: dict):
    st.title("🎯 Machine Learning Model Performance & Benchmarking")
    st.markdown("*Comparative evaluation of Random Forest, XGBoost, LightGBM, and time-series models.*")
    st.markdown("---")

    date_col = col_map["date"]
    target_col = col_map["target"]

    # Check for existing reports or train models
    report_csv = "reports/model_evaluation_metrics.csv"
    
    col_hdr1, col_hdr2 = st.columns([3, 1])
    with col_hdr2:
        retrain_clicked = st.button("🔄 Re-train All Models", help="Re-fit models on latest dataset and update benchmarks.")

    if retrain_clicked or not os.path.exists(report_csv):
        with st.spinner("Training machine learning models on dataset..."):
            trainer = ModelTrainer()
            trained_models, metrics_df, best_name = trainer.train_all_models(df_feat, feature_cols, col_map)
            st.success(f"Models re-trained successfully! Top performing model: **{best_name}**")
    else:
        metrics_df = pd.read_csv(report_csv)
        trainer = ModelTrainer()
        # Ensure best model is identified
        best_name = metrics_df.sort_values(by="RMSE").iloc[0]["Model"]

    # Model Performance Summary Cards
    st.subheader("🏆 Model Benchmarking Leaderboard")
    best_row = metrics_df[metrics_df["Model"] == best_name].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Recommended Model", f"{best_name}")
    k2.metric("Mean Absolute Error (MAE)", f"{best_row['MAE']:.2f}")
    k3.metric("Root Mean Sq Error (RMSE)", f"{best_row['RMSE']:.2f}")
    k4.metric("R² Variance Explained", f"{best_row['R2']:.4f}", delta=f"{best_row['MAPE']:.2f}% MAPE", delta_color="normal")

    st.markdown("<br>", unsafe_allow_html=True)

    # Comparative Metrics Table
    def highlight_best(s):
        is_best = s["Model"] == best_name
        return ["background-color: #064E3B; color: #A7F3D0; font-weight: bold;" if is_best else "" for _ in s]

    styled_metrics = metrics_df.style.apply(highlight_best, axis=1)
    st.dataframe(styled_metrics, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Detailed Model Visual Diagnostics
    tab_diag1, tab_diag2, tab_diag3 = st.tabs([
        "📈 Actual vs. Predicted Demand",
        "🌳 Feature Importance Rankings",
        "🎯 Residual & Error Diagnostics"
    ])

    # Tab 1: Actual vs Predicted
    with tab_diag1:
        st.subheader(f"Actual vs. Predicted Consumption ({best_name})")
        predictor = Predictor()
        if predictor.model is not None:
            df_eval_sample = df_feat.tail(120).copy()
            preds = predictor.predict(df_eval_sample)
            
            fig_avp = go.Figure()
            fig_avp.add_trace(go.Scatter(
                x=df_eval_sample[date_col],
                y=df_eval_sample[target_col],
                mode='lines+markers',
                name='Actual Consumption',
                line=dict(color=COLOR_PALETTE["accent"], width=2)
            ))
            fig_avp.add_trace(go.Scatter(
                x=df_eval_sample[date_col],
                y=preds,
                mode='lines+markers',
                name='Model Prediction',
                line=dict(color=COLOR_PALETTE["secondary"], width=2.5, dash='dot')
            ))
            fig_avp.update_layout(
                template="plotly_dark",
                xaxis_title="Date",
                yaxis_title="Water Usage (m³)",
                height=450,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_avp, use_container_width=True)

    # Tab 2: Feature Importance
    with tab_diag2:
        st.subheader("Top Feature Importance Rankings")
        predictor = Predictor()
        evaluator = ModelEvaluator()
        if predictor.model is not None and hasattr(predictor.model, "feature_importances_"):
            df_imp = evaluator.get_feature_importances(predictor.model, predictor.feature_cols).head(15)
            
            fig_imp = px.bar(
                df_imp,
                x="Importance",
                y="Feature",
                orientation='h',
                title="Relative Feature Importance (Top 15 Drivers)",
                color="Importance",
                color_continuous_scale="Teal"
            )
            fig_imp.update_layout(template="plotly_dark", yaxis=dict(autorange="reversed"), height=500)
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importance visual is available for tree-based models (Random Forest, XGBoost, LightGBM).")

    # Tab 3: Residual Analysis
    with tab_diag3:
        st.subheader("Residual Error Analysis")
        predictor = Predictor()
        if predictor.model is not None:
            df_eval_sample = df_feat.tail(200).copy()
            preds = predictor.predict(df_eval_sample)
            residuals = df_eval_sample[target_col] - preds
            
            c_r1, c_r2 = st.columns(2)
            with c_r1:
                fig_res_hist = px.histogram(
                    x=residuals,
                    nbins=30,
                    title="Residual Errors Distribution",
                    color_discrete_sequence=[COLOR_PALETTE["warning"]]
                )
                fig_res_hist.update_layout(template="plotly_dark", xaxis_title="Residual (Actual - Predicted)")
                st.plotly_chart(fig_res_hist, use_container_width=True)
                
            with c_r2:
                fig_res_scat = px.scatter(
                    x=preds,
                    y=residuals,
                    title="Residuals vs. Fitted Values",
                    color_discrete_sequence=[COLOR_PALETTE["secondary"]],
                    opacity=0.7
                )
                fig_res_scat.add_hline(y=0, line_dash="dash", line_color="white")
                fig_res_scat.update_layout(template="plotly_dark", xaxis_title="Fitted Predictions", yaxis_title="Residuals")
                st.plotly_chart(fig_res_scat, use_container_width=True)

    st.markdown("---")

    # Download Evaluation Metrics CSV
    st.subheader("📥 Export Model Evaluation Benchmarks")
    st.download_button(
        label="Download Model Evaluation Metrics (CSV)",
        data=df_to_csv_bytes(metrics_df),
        file_name="model_evaluation_metrics.csv",
        mime="text/csv"
    )
