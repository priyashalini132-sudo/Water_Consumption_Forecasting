"""
Pipeline Verification Test Script
Tests data loading, preprocessing, feature engineering, model training, evaluation, forecasting,
anomaly detection, scoring, and persistence end-to-end.
"""

import os
import sys

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_raw_data
from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.eda import EDAAnalyzer
from src.demand_scoring import DemandScorer
from src.anomaly_detection import AnomalyDetector
from src.model_training import ModelTrainer
from src.model_evaluation import ModelEvaluator
from src.forecasting import WaterForecaster
from src.prediction import Predictor

def run_tests():
    print("=" * 60)
    print("STARTING WATER CONSUMPTION PIPELINE INTEGRATION TEST")
    print("=" * 60)

    # 1. Test Data Loader
    print("\n[1/8] Testing Data Loader...")
    raw_df, source_info = load_raw_data("data/raw")
    print(f"[OK] Data loaded successfully. Source: {source_info}, Shape: {raw_df.shape}")
    assert len(raw_df) > 0, "Raw DataFrame is empty"

    # 2. Test Preprocessing Pipeline
    print("\n[2/8] Testing Data Preprocessor...")
    preprocessor = DataPreprocessor()
    clean_df, stats = preprocessor.preprocess(raw_df)
    proc_path = preprocessor.save_processed_data(clean_df, "data/processed/processed_water_consumption.csv")
    print(f"[OK] Data preprocessed and saved to {proc_path}. Shape: {clean_df.shape}")
    print(f"  Diagnostics: Duplicates removed={stats['duplicates_removed']}, Missing imputed={stats['total_missing_cells_imputed']}")
    assert len(clean_df) > 0, "Clean DataFrame is empty"

    # 3. Test Feature Engineering
    print("\n[3/8] Testing Feature Engineering...")
    fe = FeatureEngineer()
    engineered_df, feature_cols = fe.transform(clean_df, stats["column_mapping"])
    print(f"[OK] Features engineered successfully. Total features: {len(feature_cols)}")
    assert len(feature_cols) > 0, "Feature list is empty"

    # 4. Test EDA Analyzer
    print("\n[4/8] Testing EDA Module...")
    eda = EDAAnalyzer(clean_df, stats["column_mapping"])
    eda_stats = eda.get_summary_statistics()
    print(f"[OK] EDA summary computed: Total Consumption={eda_stats['total_consumption']:,.2f} m3")

    # 5. Test Demand Scoring
    print("\n[5/8] Testing Demand Scorer...")
    scorer = DemandScorer()
    thresholds = scorer.fit(clean_df[stats["column_mapping"]["target"]])
    print(f"[OK] Demand Scoring thresholds set: Low <= {thresholds['low_threshold']:.2f}, High >= {thresholds['high_threshold']:.2f}")

    # 6. Test Anomaly Detection
    print("\n[6/8] Testing Anomaly & Leakage Detection...")
    detector = AnomalyDetector(contamination=0.03)
    anom_df = detector.detect_anomalies(clean_df)
    anom_count = (anom_df["anomaly_severity"] != "NORMAL").sum()
    print(f"[OK] Anomaly detection executed. Total anomalies/surges flagged: {anom_count}")

    # 7. Test Model Training & Persistence
    print("\n[7/8] Testing Model Training & Evaluation...")
    trainer = ModelTrainer()
    models_dict, metrics_df, best_model_name = trainer.train_all_models(
        engineered_df, feature_cols, stats["column_mapping"]
    )
    print(f"[OK] Model training complete. Best Model: {best_model_name}")
    print(metrics_df.to_string(index=False))
    assert best_model_name in models_dict, "Best model missing from trained models dictionary"

    # 8. Test Forecasting & Inference Pipeline
    print("\n[8/8] Testing Forecasting & Predictor...")
    best_model_obj = models_dict[best_model_name]
    forecaster = WaterForecaster(best_model_obj, feature_cols, scorer)
    forecast_df = forecaster.forecast_future(clean_df, horizon_days=7)
    print(f"[OK] 7-day forecast generated cleanly. Rows: {len(forecast_df)}")

    predictor = Predictor()
    sample_preds = predictor.predict(engineered_df.head(5))
    print(f"[OK] Model Predictor test successful. First 3 sample predictions: {sample_preds[:3].round(2)}")

    print("\n" + "=" * 60)
    print("ALL PIPELINE INTEGRATION TESTS PASSED SUCCESSFULLY! [SUCCESS]")
    print("=" * 60)

if __name__ == "__main__":
    run_tests()
