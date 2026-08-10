"""
Water Consumption Forecasting & Utility Monitoring System
Main Streamlit Application Entrypoint
"""

import os
import streamlit as st
import pandas as pd

# Set page configuration FIRST before any other streamlit calls
st.set_page_config(
    page_title="Water Consumption Forecasting & Utility Monitoring System",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.data_loader import load_raw_data
from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.utils import resolve_column_names

# Inject custom Smart City / Water Utility CSS styling
st.markdown("""
<style>
    /* Main App Background & Typography */
    .stApp {
        background-color: #0B0F19;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1F2937;
    }
    
    /* KPI Card Containers */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #111827 0%, #1F2937 100%);
        border: 1px solid #374151;
        border-radius: 10px;
        padding: 15px 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="stMetric"] label {
        color: #9CA3AF !important;
        font-size: 0.85rem !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #00D4B2 !important;
        font-weight: 700;
        font-size: 1.6rem !important;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #00D4B2 0%, #3A86FF 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.25rem !important;
        transition: all 0.2s ease-in-out !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 212, 178, 0.3) !important;
    }

    /* Tab Headers */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }

    /* Dataframe Styling */
    .stDataFrame {
        border: 1px solid #374151;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Data Loading with Streamlit Caching
@st.cache_data(show_spinner="Loading water consumption dataset...")
def load_and_preprocess():
    raw_df, source_info = load_raw_data("data/raw")
    preprocessor = DataPreprocessor()
    clean_df, prep_stats = preprocessor.preprocess(raw_df)
    preprocessor.save_processed_data(clean_df, "data/processed/processed_water_consumption.csv")
    
    col_map = prep_stats["column_mapping"]
    fe = FeatureEngineer()
    engineered_df, feature_cols = fe.transform(clean_df, col_map)
    
    return raw_df, clean_df, engineered_df, feature_cols, col_map, source_info

def main():
    try:
        raw_df, clean_df, engineered_df, feature_cols, col_map, source_info = load_and_preprocess()
    except Exception as e:
        st.error(f"Error initializing data pipeline: {e}")
        st.stop()

    # Sidebar Navigation
    st.sidebar.image("https://img.icons8.com/isometric/100/water.png", width=70)
    st.sidebar.title("HydroPulse Utility")
    st.sidebar.markdown(f"<span style='color:#00D4B2; font-size:0.8rem;'>{source_info}</span>", unsafe_allow_html=True)
    st.sidebar.markdown("---")

    navigation_choice = st.sidebar.radio(
        "System Navigation",
        options=[
            "📊 Dashboard",
            "📈 Data Analysis",
            "🔮 Forecasting",
            "🚨 Anomaly Monitoring",
            "🎯 Model Performance",
            "ℹ️ About Project"
        ],
        index=0
    )

    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Water Demand & Utility System**
    - **Models**: RF, XGBoost, LightGBM
    - **Anomaly Engine**: Isolation Forest
    - **Scoring**: Percentile Categorization
    """)

    # Route navigation
    if navigation_choice == "📊 Dashboard":
        from pages.dashboard import render as render_dashboard
        render_dashboard(raw_df, clean_df, engineered_df, feature_cols, col_map)
        
    elif navigation_choice == "📈 Data Analysis":
        from pages.data_analysis import render as render_eda
        render_eda(raw_df, clean_df, engineered_df, feature_cols, col_map)
        
    elif navigation_choice == "🔮 Forecasting":
        from pages.forecasting import render as render_forecasting
        render_forecasting(raw_df, clean_df, engineered_df, feature_cols, col_map)
        
    elif navigation_choice == "🚨 Anomaly Monitoring":
        from pages.anomaly_monitoring import render as render_anomaly
        render_anomaly(raw_df, clean_df, engineered_df, feature_cols, col_map)
        
    elif navigation_choice == "🎯 Model Performance":
        from pages.model_performance import render as render_performance
        render_performance(raw_df, clean_df, engineered_df, feature_cols, col_map)
        
    elif navigation_choice == "ℹ️ About Project":
        st.title("ℹ️ About the Project")
        st.markdown("""
        ### Water Consumption Forecasting & Utility Monitoring System
        
        This enterprise-grade Machine Learning solution forecasts household and district-level water demand,
        analyzes seasonal usage patterns, detects unusual consumption spikes, and alerts utility managers to
        potential pipe leakage events.
        
        #### Key System Features:
        1. **Dynamic Schema Adaptation**: Compatible with raw Kaggle water consumption datasets or custom utility CSV exports.
        2. **Time-Series Feature Pipeline**: Automatic generation of temporal calendar variables, lag variables (1, 7, 14, 30 days), and rolling averages without data leakage.
        3. **ML Benchmarking**: Automated training and comparative evaluation of Random Forest, XGBoost, LightGBM, and time-series models.
        4. **Multi-Step Demand Forecasting**: Multi-horizon forecasting for 7, 14, and 30-day windows.
        5. **Anomaly & Leakage Detection**: Hybrid Isolation Forest and Z-score spike detector flagging critical surges and potential pipe leaks.
        6. **Statistically Justified Demand Scoring**: Percentile-based categorization of usage levels into LOW, MEDIUM, and HIGH.
        7. **Exportable Reports**: One-click CSV exports for preprocessed datasets, demand forecasts, anomaly logs, and model performance metrics.
        """)

if __name__ == "__main__":
    main()
