"""
Model evaluation module calculating MAE, RMSE, MAPE, R2 metrics,
actual vs. predicted diagnostics, and feature importance rankings.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class ModelEvaluator:
    def __init__(self):
        self.results = {}
        
    def calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error (MAPE)."""
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        # Avoid zero division
        mask = y_true != 0
        if not np.any(mask):
            return 0.0
        return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

    def evaluate_predictions(self, model_name: str, y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict:
        """
        Calculate regression metrics for a given model.
        """
        y_t = np.array(y_true)
        y_p = np.array(y_pred)
        
        mae = float(mean_absolute_error(y_t, y_p))
        rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
        mape = float(self.calculate_mape(y_t, y_p))
        r2 = float(r2_score(y_t, y_p))
        
        metrics = {
            "Model": model_name,
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "MAPE": round(mape, 2),
            "R2": round(r2, 4)
        }
        
        self.results[model_name] = {
            "metrics": metrics,
            "y_true": y_t,
            "y_pred": y_p,
            "residuals": y_t - y_p
        }
        return metrics

    def get_comparison_table(self) -> pd.DataFrame:
        """Generate formatted benchmarking DataFrame."""
        records = [res["metrics"] for res in self.results.values()]
        df_comp = pd.DataFrame(records)
        return df_comp.sort_values(by="RMSE").reset_index(drop=True)

    def get_feature_importances(self, model_obj, feature_cols: list[str]) -> pd.DataFrame:
        """Extract feature importance ranking for tree-based models."""
        if hasattr(model_obj, "feature_importances_"):
            importances = model_obj.feature_importances_
            df_imp = pd.DataFrame({
                "Feature": feature_cols,
                "Importance": importances
            }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
            return df_imp
        return pd.DataFrame(columns=["Feature", "Importance"])
