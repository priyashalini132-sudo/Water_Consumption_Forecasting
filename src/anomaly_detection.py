"""
Anomaly & Leakage Detection module using Isolation Forest and Statistical Z-Score/IQR rules.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from src.utils import resolve_column_names

class AnomalyDetector:
    def __init__(self, contamination: float = 0.03):
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=100
        )
        self.col_map = {}

    def detect_anomalies(self, df: pd.DataFrame, contamination: float = None) -> pd.DataFrame:
        """
        Detect abnormal consumption spikes, surges, and potential leakage events.
        
        Returns DataFrame with additional columns:
            - baseline_consumption: Expected rolling average usage
            - deviation_pct: Percentage deviation from baseline
            - z_score: Statistical Z-score
            - is_anomaly: True if flagged by model or statistical threshold
            - anomaly_severity: 'NORMAL', 'WARNING', 'CRITICAL'
            - leakage_tag: 'Potential Leakage / Abnormal Usage' or 'Normal Usage'
        """
        if contamination is not None:
            self.contamination = contamination
            self.model = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            )

        self.col_map = resolve_column_names(df)
        date_col = self.col_map["date"]
        target_col = self.col_map["target"]
        district_col = self.col_map.get("district")
        
        df_anom = df.copy()
        df_anom = df_anom.sort_values(by=[date_col]).reset_index(drop=True)
        
        # 1. Compute rolling baseline (7-day centered/past mean)
        if district_col and district_col in df_anom.columns:
            df_anom['baseline_consumption'] = (
                df_anom.groupby(district_col)[target_col]
                .transform(lambda x: x.rolling(window=7, min_periods=1, center=True).mean())
            )
            df_anom['baseline_std'] = (
                df_anom.groupby(district_col)[target_col]
                .transform(lambda x: x.rolling(window=7, min_periods=1, center=True).std())
            ).fillna(1.0)
        else:
            df_anom['baseline_consumption'] = df_anom[target_col].rolling(window=7, min_periods=1, center=True).mean()
            df_anom['baseline_std'] = df_anom[target_col].rolling(window=7, min_periods=1, center=True).std().fillna(1.0)
            
        # Avoid division by zero
        df_anom['baseline_consumption'] = df_anom['baseline_consumption'].replace(0, 1.0)
        df_anom['baseline_std'] = df_anom['baseline_std'].replace(0, 1.0)

        # 2. Percentage deviation & Z-Score
        df_anom['deviation_pct'] = ((df_anom[target_col] - df_anom['baseline_consumption']) / df_anom['baseline_consumption']) * 100.0
        df_anom['z_score'] = (df_anom[target_col] - df_anom['baseline_consumption']) / df_anom['baseline_std']

        # 3. Isolation Forest Model Detection
        features = [target_col, 'deviation_pct', 'z_score']
        # Add temperature / humidity if present
        if self.col_map.get("temperature") and self.col_map["temperature"] in df_anom.columns:
            features.append(self.col_map["temperature"])
            
        X_anom = df_anom[features].fillna(0)
        
        # Fit & Predict Isolation Forest
        if len(X_anom) > 10:
            df_anom['if_score'] = self.model.fit_predict(X_anom) # -1 for anomaly, 1 for normal
            df_anom['if_anomaly'] = (df_anom['if_score'] == -1).astype(int)
        else:
            df_anom['if_score'] = 1
            df_anom['if_anomaly'] = 0

        # 4. Hybrid Rule: Anomaly if IsolationForest flagged AND high positive deviation (or Z > 2.5)
        stat_anomaly = (df_anom['z_score'] > 2.5) | (df_anom['deviation_pct'] > 50.0)
        df_anom['is_anomaly'] = (df_anom['if_anomaly'] == 1) | stat_anomaly
        
        # 5. Severity Tagging
        def _get_severity(row):
            if not row['is_anomaly']:
                return "NORMAL"
            dev = row['deviation_pct']
            z = row['z_score']
            if dev > 80.0 or z > 3.5:
                return "CRITICAL"
            elif dev > 40.0 or z > 2.5:
                return "WARNING"
            else:
                return "WARNING"
                
        df_anom['anomaly_severity'] = df_anom.apply(_get_severity, axis=1)
        
        # 6. Leakage Warning Label
        df_anom['leakage_tag'] = df_anom['anomaly_severity'].apply(
            lambda s: "Potential Leakage / Abnormal Usage" if s in ["WARNING", "CRITICAL"] else "Normal Usage"
        )
        
        return df_anom
