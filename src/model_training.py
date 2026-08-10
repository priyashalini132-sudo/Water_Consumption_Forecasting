"""
Model training orchestrator supporting Random Forest, XGBoost, LightGBM, and time-series models
with chronological train/val/test splits and joblib persistence.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.utils import resolve_column_names
from src.model_evaluation import ModelEvaluator

class ModelTrainer:
    def __init__(
        self,
        model_dir: str = "models/trained_models",
        metadata_dir: str = "models/model_metadata"
    ):
        self.model_dir = model_dir
        self.metadata_dir = metadata_dir
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.metadata_dir, exist_ok=True)
        
        self.trained_models = {}
        self.eval_results = {}
        self.best_model_name = None

    def train_all_models(
        self,
        df_feat: pd.DataFrame,
        feature_cols: list[str],
        col_map: dict = None
    ) -> tuple[dict, pd.DataFrame, str]:
        """
        Execute chronological train-validation-test split and train all model candidates.
        
        Returns:
            trained_models (dict): Dictionary of fitted model objects.
            metrics_df (pd.DataFrame): Benchmarking summary dataframe (MAE, RMSE, MAPE, R2).
            best_model_name (str): Identifier of the top performing model.
        """
        if col_map is None:
            col_map = resolve_column_names(df_feat)
            
        date_col = col_map["date"]
        target_col = col_map["target"]
        
        # Ensure chronological order
        df_sorted = df_feat.sort_values(by=[date_col]).reset_index(drop=True)
        n = len(df_sorted)
        
        # Chronological Split: 70% Train, 15% Validation, 15% Test
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)
        
        train_df = df_sorted.iloc[:train_end]
        val_df = df_sorted.iloc[train_end:val_end]
        test_df = df_sorted.iloc[val_end:]
        
        X_train, y_train = train_df[feature_cols], train_df[target_col]
        X_val, y_val = val_df[feature_cols], val_df[target_col]
        X_test, y_test = test_df[feature_cols], test_df[target_col]
        
        # Combined Train + Val for final fit
        X_train_full = pd.concat([X_train, X_val])
        y_train_full = pd.concat([y_train, y_val])

        evaluator = ModelEvaluator()
        
        # 1. Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
        rf_model.fit(X_train_full, y_train_full)
        y_pred_rf = rf_model.predict(X_test)
        self.trained_models["Random Forest"] = rf_model
        evaluator.evaluate_predictions("Random Forest", y_test, y_pred_rf)
        
        # 2. XGBoost Regressor
        xgb_model = XGBRegressor(n_estimators=120, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
        xgb_model.fit(X_train_full, y_train_full)
        y_pred_xgb = xgb_model.predict(X_test)
        self.trained_models["XGBoost"] = xgb_model
        evaluator.evaluate_predictions("XGBoost", y_test, y_pred_xgb)
        
        # 3. LightGBM Regressor
        lgb_model = LGBMRegressor(n_estimators=120, max_depth=6, learning_rate=0.05, random_state=42, verbose=-1)
        lgb_model.fit(X_train_full, y_train_full)
        y_pred_lgb = lgb_model.predict(X_test)
        self.trained_models["LightGBM"] = lgb_model
        evaluator.evaluate_predictions("LightGBM", y_test, y_pred_lgb)
        
        # 4. Exponential Smoothing / Holt-Winters Time-Series Model
        try:
            ts_series = train_df.groupby(date_col)[target_col].mean()
            ts_series = ts_series.asfreq('D').ffill()
            ts_model = ExponentialSmoothing(ts_series, seasonal_periods=7, trend='add', seasonal='add').fit()
            y_pred_ts = ts_model.forecast(len(test_df))
            self.trained_models["Holt-Winters TimeSeries"] = ts_model
            evaluator.evaluate_predictions("Holt-Winters TimeSeries", y_test, y_pred_ts)
        except Exception as e:
            print(f"Time-series Holt-Winters fitting notice: {e}")

        # Get comparative metrics
        metrics_df = evaluator.get_comparison_table()
        
        # Identify best model based on lowest RMSE
        self.best_model_name = metrics_df.sort_values(by="RMSE").iloc[0]["Model"]
        best_model_obj = self.trained_models[self.best_model_name]
        
        # Save models to disk
        self._save_models(self.best_model_name, best_model_obj, feature_cols, metrics_df, col_map)
        
        return self.trained_models, metrics_df, self.best_model_name

    def _save_models(self, best_name: str, best_obj, feature_cols: list, metrics_df: pd.DataFrame, col_map: dict):
        """Persist model binaries and json metadata."""
        # Save best model
        best_model_path = os.path.join(self.model_dir, "best_model.pkl")
        joblib.dump(best_obj, best_model_path)
        
        # Save individual candidate models
        for name, obj in self.trained_models.items():
            safe_name = name.lower().replace(" ", "_")
            joblib.dump(obj, os.path.join(self.model_dir, f"{safe_name}.pkl"))
            
        # Save metadata
        best_metrics = metrics_df[metrics_df["Model"] == best_name].iloc[0].to_dict()
        metadata = {
            "best_model_name": best_name,
            "feature_cols": feature_cols,
            "target_col": col_map["target"],
            "date_col": col_map["date"],
            "district_col": col_map.get("district"),
            "metrics": best_metrics,
            "saved_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        meta_path = os.path.join(self.metadata_dir, "best_model_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=4)
            
        metrics_csv = os.path.join("reports", "model_evaluation_metrics.csv")
        os.makedirs("reports", exist_ok=True)
        metrics_df.to_csv(metrics_csv, index=False)
