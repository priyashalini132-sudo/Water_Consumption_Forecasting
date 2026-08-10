"""
Streamlit Page: Exploratory Data Analysis (EDA) & Consumption Pattern Discovery
Features interactive filters, time-series trends, distributions, seasonal breakdown, and correlation heatmaps.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.utils import COLOR_PALETTE, df_to_csv_bytes, format_number
from src.eda import EDAAnalyzer

def render(df_raw: pd.DataFrame, df_clean: pd.DataFrame, df_feat: pd.DataFrame, feature_cols: list, col_map: dict):
    st.title("📊 Exploratory Data Analysis & Consumption Patterns")
    st.markdown("*Filter, analyze, and discover seasonal trends, district usage differences, and correlations.*")
    st.markdown("---")

    date_col = col_map["date"]
    target_col = col_map["target"]
    district_col = col_map.get("district")
    category_col = col_map.get("category")

    # Sidebar / Filter Container
    with st.expander("🔍 Interactive Data Filters", expanded=True):
        col_f1, col_f2, col_f3 = st.columns(3)
        
        # Date range filter
        min_date = df_clean[date_col].min().date()
        max_date = df_clean[date_col].max().date()
        with col_f1:
            date_range = st.date_input(
                "Date Range Filter",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )
            
        # District filter
        with col_f2:
            if district_col and district_col in df_clean.columns:
                all_districts = df_clean[district_col].unique().tolist()
                selected_districts = st.multiselect("Select Districts", options=all_districts, default=all_districts)
            else:
                selected_districts = None
                st.info("District column not available")

        # Category filter
        with col_f3:
            if category_col and category_col in df_clean.columns:
                all_cats = df_clean[category_col].unique().tolist()
                selected_cats = st.multiselect("Select Consumer Categories", options=all_cats, default=all_cats)
            else:
                selected_cats = None
                st.info("Category column not available")

    # Apply Filters
    df_filtered = df_clean.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
        df_filtered = df_filtered[(df_filtered[date_col].dt.date >= start_d) & (df_filtered[date_col].dt.date <= end_d)]
        
    if selected_districts and district_col:
        df_filtered = df_filtered[df_filtered[district_col].isin(selected_districts)]
        
    if selected_cats and category_col:
        df_filtered = df_filtered[df_filtered[category_col].isin(selected_cats)]

    if len(df_filtered) == 0:
        st.warning("No data matches the selected filter criteria. Please broaden your selection.")
        return

    # EDA Analysis Object
    eda = EDAAnalyzer(df_filtered, col_map)
    stats = eda.get_summary_statistics()

    # Filtered KPI Bar
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Records", f"{stats['total_records']:,}")
    k2.metric("Total Water Usage", f"{format_number(stats['total_consumption'])} m³")
    k3.metric("Daily Mean Usage", f"{format_number(stats['avg_daily_consumption'])} m³")
    k4.metric("Max Single Usage", f"{format_number(stats['max_consumption'])} m³")

    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive Analysis Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Time Series Trends",
        "📊 Distributions & Boxplots",
        "🏙️ District & Category Breakdown",
        "🗓️ Seasonal & Monthly Patterns",
        "🔥 Weather & Correlation Matrix"
    ])

    # Tab 1: Time Series
    with tab1:
        st.subheader("Historical Consumption Trend & Rolling Metrics")
        daily_agg = df_filtered.groupby(date_col)[target_col].sum().reset_index()
        daily_agg["Rolling_7D"] = daily_agg[target_col].rolling(7, min_periods=1).mean()
        daily_agg["Rolling_30D"] = daily_agg[target_col].rolling(30, min_periods=1).mean()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_agg[date_col], y=daily_agg[target_col], mode='lines', name='Daily Consumption', opacity=0.5, line=dict(color=COLOR_PALETTE["accent"])))
        fig.add_trace(go.Scatter(x=daily_agg[date_col], y=daily_agg['Rolling_7D'], mode='lines', name='7-Day Rolling Avg', line=dict(color=COLOR_PALETTE["secondary"], width=2.5)))
        fig.add_trace(go.Scatter(x=daily_agg[date_col], y=daily_agg['Rolling_30D'], mode='lines', name='30-Day Rolling Avg', line=dict(color=COLOR_PALETTE["warning"], width=2.5)))
        fig.update_layout(template="plotly_dark", xaxis_title="Date", yaxis_title="Water Usage (m³)", height=450)
        st.plotly_chart(fig, use_container_width=True)

    # Tab 2: Distributions
    with tab2:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.subheader("Consumption Distribution Histogram")
            fig_hist = px.histogram(
                df_filtered,
                x=target_col,
                nbins=35,
                title="Water Consumption Distribution",
                color_discrete_sequence=[COLOR_PALETTE["secondary"]],
                marginal="rug"
            )
            fig_hist.update_layout(template="plotly_dark")
            st.plotly_chart(fig_hist, use_container_width=True)
            
        with col_d2:
            st.subheader("Consumption Box Plot by District")
            if district_col and district_col in df_filtered.columns:
                fig_box = px.box(
                    df_filtered,
                    x=district_col,
                    y=target_col,
                    color=district_col,
                    color_discrete_sequence=COLOR_PALETTE["district_colors"]
                )
                fig_box.update_layout(template="plotly_dark")
                st.plotly_chart(fig_box, use_container_width=True)
            else:
                st.info("District data not available for box plot.")

    # Tab 3: District & Category Breakdown
    with tab3:
        st.subheader("District Consumption Comparison")
        if district_col and district_col in df_filtered.columns:
            dist_agg = eda.get_district_summary()
            fig_bar = px.bar(
                dist_agg,
                x=district_col,
                y="Total_Consumption",
                color=district_col,
                text="Percentage_Share",
                color_discrete_sequence=COLOR_PALETTE["district_colors"]
            )
            fig_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig_bar.update_layout(template="plotly_dark", yaxis_title="Total Consumption (m³)")
            st.plotly_chart(fig_bar, use_container_width=True)
            
            st.dataframe(dist_agg, use_container_width=True, hide_index=True)
        else:
            st.info("District data not available.")

    # Tab 4: Seasonal & Monthly Patterns
    with tab4:
        patterns = eda.get_time_patterns()
        col_s1, col_s2 = st.columns(2)
        
        with col_s1:
            st.subheader("Average Monthly Consumption")
            fig_m = px.bar(
                patterns["monthly"],
                x="Month_Name",
                y="mean",
                title="Average Daily Consumption by Month",
                color_discrete_sequence=[COLOR_PALETTE["accent"]]
            )
            fig_m.update_layout(template="plotly_dark", yaxis_title="Mean Usage (m³)")
            st.plotly_chart(fig_m, use_container_width=True)
            
        with col_s2:
            st.subheader("Day-of-Week Usage Pattern")
            fig_w = px.bar(
                patterns["weekly"],
                x="Day_Of_Week",
                y="mean",
                title="Average Daily Consumption by Day of Week",
                color_discrete_sequence=[COLOR_PALETTE["warning"]]
            )
            fig_w.update_layout(template="plotly_dark", yaxis_title="Mean Usage (m³)")
            st.plotly_chart(fig_w, use_container_width=True)

    # Tab 5: Correlation Matrix
    with tab5:
        st.subheader("Feature Correlation Matrix")
        corr_matrix = eda.get_correlation_matrix()
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale="Viridis",
            title="Correlation Heatmap (Numeric Features & Lags)"
        )
        fig_corr.update_layout(template="plotly_dark", height=500)
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("---")
    # Download Processed Dataset
    st.subheader("📥 Export Processed Dataset")
    st.download_button(
        label="Download Processed Dataset (CSV)",
        data=df_to_csv_bytes(df_filtered),
        file_name="processed_water_consumption.csv",
        mime="text/csv"
    )
