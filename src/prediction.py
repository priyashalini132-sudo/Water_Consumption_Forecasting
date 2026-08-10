"""
Unified inference pipeline loading saved Joblib model and metadata to generate predictions.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np

class Predictor:
    def __init__(
        self,
        model_path: str = "models/trained_models/best_model.pkl",
        metadata_path: str = "models/model_metadata/best_model_metadata.json"
    ):
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.model = None
        self.metadata = {}
        self.feature_cols = []
        
        self.load_model()

    def load_model(self) -> bool:
        """Load fitted model and json metadata from disk."""
        if os.path.exists(self.model_path) and os.path.exists(self.metadata_path):
            try:
                self.model = joblib.load(self.model_path)
                with open(self.metadata_path, "r") as f:
                    self.metadata = json.load(f)
                self.feature_cols = self.metadata.get("feature_cols", [])
                return True
            except Exception as e:
                print(f"Error loading saved model: {e}")
                return False
        return False

    def predict(self, df_input: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for an input DataFrame containing required feature columns.
        Missing feature columns will be backfilled with zero to prevent shape errors.
        """
        if self.model is None:
            raise ValueError("No trained model loaded. Please train a model first.")
            
        df_proc = df_input.copy()
        
        # Ensure all expected feature columns exist
        for col in self.feature_cols:
            if col not in df_proc.columns:
                df_proc[col] = 0.0
                
        X = df_proc[self.feature_cols]
        preds = self.model.predict(X)
        return np.maximum(0.0, preds)
