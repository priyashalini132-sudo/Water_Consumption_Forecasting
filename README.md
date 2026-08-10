# Water Consumption Forecasting & Utility Monitoring System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-228B22?style=flat)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-3.3+-0288D1?style=flat)](https://lightgbm.readthedocs.io/)

A complete, production-grade, end-to-end Machine Learning system and interactive Streamlit analytics platform designed to forecast household and district-level water demand, identify seasonal consumption patterns, detect abnormal usage surges, and generate early warning alerts for potential water leakage events.

---

## 📌 Project Overview & Problem Statement

Water utility providers face increasing challenges due to urbanization, climate variability, and infrastructure aging. Unpredicted demand surges can lead to supply shortages, while undetected pipe leakages cause substantial revenue loss and precious water waste.

The **Water Consumption Forecasting & Utility Monitoring System** solves these challenges by combining time-series feature engineering, machine learning regression models (Random Forest, XGBoost, LightGBM, Holt-Winters), hybrid Isolation Forest anomaly detection, and an interactive executive dashboard.

---

## 🌟 Key Features

1. **Intelligent Dynamic Data Ingestion**:
   - Automatically inspects schema for Kaggle water consumption datasets (`sahideseker/water-consumption-forecasting-dataset`) or user CSV uploads.
   - Generates a multi-district sample dataset if offline.

2. **Complete Data Preprocessing Pipeline**:
   - Cleans missing values, handles duplicates, clips negative values, formats datetimes, and logs preprocessing statistics.
   - Export preprocessed CSV files with a single click.

3. **Time-Series Feature Engineering**:
   - Generates calendar features (`year`, `month`, `day`, `dayofweek`, `quarter`, `season`, `is_weekend`).
   - Computes lag variables (`lag_1`, `lag_7`, `lag_14`, `lag_30`) and rolling statistics (`rolling_mean_7`, `rolling_std_7`, `rolling_mean_30`) without data leakage.

4. **Multi-Model Machine Learning Suite**:
   - Chronological Train/Validation/Test split (70% / 15% / 15%) preserving temporal order.
   - Trains and compares **Random Forest**, **XGBoost**, **LightGBM**, and **Holt-Winters Time-Series** models.
   - Evaluates performance via MAE, RMSE, MAPE, and R² Score.

5. **Multi-Horizon Demand Forecasting**:
   - Predicts future water consumption for 7-day, 14-day, and 30-day horizons across districts.

6. **Hybrid Anomaly & Leakage Monitoring**:
   - Combines Isolation Forest machine learning with statistical Z-score/IQR spike detection.
   - Categorizes alerts into `NORMAL`, `WARNING`, and `CRITICAL` severity levels with `Potential Leakage` tags.

7. **Statistically Grounded Demand Scoring**:
   - Classifies consumption into `LOW`, `MEDIUM`, and `HIGH` demand buckets using dataset percentile distribution.

8. **Interactive Streamlit Utility Dashboard**:
   - Built with a modern dark smart-city theme, Plotly graphs, KPI cards, and downloadable reports.

---

## 🏗️ System Architecture

```
water_consumption_forecasting/
├── app.py                      # Main Streamlit application entrypoint
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore definitions
│
├── data/
│   ├── raw/                    # Raw input CSV datasets
│   └── processed/              # Cleaned & engineered CSV output
│
├── models/
│   ├── trained_models/         # Saved joblib model binaries (.pkl)
│   └── model_metadata/         # Model metadata JSON & metrics
│
├── reports/                    # Generated metrics and CSV reports
│
├── src/                        # Core ML business logic package
│   ├── __init__.py
│   ├── utils.py                # Column mapping, styling & download helpers
│   ├── data_loader.py          # Kaggle dataset loader & synthetic fallback generator
│   ├── preprocessing.py        # Data cleaning, imputation, duplicate removal
│   ├── feature_engineering.py  # Lags, rolling averages, encoding (zero data leakage)
│   ├── eda.py                  # Exploratory data analysis calculations
│   ├── demand_scoring.py       # Percentile demand categorization
│   ├── anomaly_detection.py    # Isolation Forest & Z-score spike detector
│   ├── model_training.py       # Model fitting, evaluation & joblib persistence
│   ├── model_evaluation.py     # Metrics (MAE, RMSE, MAPE, R2), residuals
│   ├── forecasting.py          # Recursive multi-step future demand prediction
│   └── prediction.py           # Inference wrapper using saved model
│
├── pages/                      # Streamlit multipage views
│   ├── dashboard.py            # Executive dashboard & KPIs
│   ├── data_analysis.py        # Exploratory Data Analysis & visual filters
│   ├── forecasting.py          # Demand Forecasting interface & CSV export
│   ├── anomaly_monitoring.py  # Anomaly & Leakage monitoring system
│   └── model_performance.py   # Model Benchmarking & diagnostics
│
└── tests/
    └── verify_pipeline.py      # Automated end-to-end integration test runner
```

---

## 📊 Dataset Schema

The system dynamically adapts to raw water consumption CSVs containing:
- **Date/Timestamp**: Record date (`Date`, `datetime`, `Timestamp`)
- **Water Consumption**: Usage volume in m³ or liters (`Water_Consumption_m3`, `Consumption`, `Usage`)
- **District**: Geographic area (`District`, `Region`, `Location`)
- **Consumer Category**: Customer group (`Consumer_Category`, `Residential`, `Commercial`)
- **Weather Variables**: `Temperature_C`, `Humidity_pct`, `Rainfall_mm`

---

## ⚡ Installation & How to Run

### 1. Prerequisites
Python 3.10+ installed on your system.

### 2. Clone / Download Project
```bash
cd Water_Consumption_forecasting
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Pipeline Verification Test (Optional)
```bash
python tests/verify_pipeline.py
```

### 5. Launch Interactive Streamlit Application
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 📈 ML Model Performance Example

| Model | MAE | RMSE | MAPE (%) | R² Score |
| :--- | :--- | :--- | :--- | :--- |
| **LightGBM** 🏆 | **102.26** | **280.43** | **7.50%** | **0.8630** |
| **XGBoost** | 104.57 | 281.21 | 7.75% | 0.8622 |
| **Random Forest** | 119.51 | 305.15 | 8.90% | 0.8378 |

---

## 📜 Author & License

Developed for Final-Year B.Tech Engineering demonstration, ML portfolio, and Smart-City Utility Management.
Distributed under the MIT License.
