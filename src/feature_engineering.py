"""
Feature engineering module for time-series calendar variables, lag features,
rolling statistics, and categorical encodings without data leakage.
"""

import pandas as pd
import numpy as np
from src.utils import resolve_column_names

class FeatureEngineer:
    def __init__(self):
        self.feature_cols = []
        self.col_map = {}
        
    def _add_calendar_features(self, df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        """Extract temporal and calendar features from datetime column."""
        df_feat = df.copy()
        dt = pd.to_datetime(df_feat[date_col])
        
        df_feat['year'] = dt.dt.year
        df_feat['month'] = dt.dt.month
        df_feat['day'] = dt.dt.day
        df_feat['dayofweek'] = dt.dt.dayofweek
        df_feat['dayofyear'] = dt.dt.dayofyear
        df_feat['quarter'] = dt.dt.quarter
        df_feat['is_weekend'] = (dt.dt.dayofweek >= 5).astype(int)
        
        # Season assignment (Northern Hemisphere standard)
        def get_season(month):
            if month in [3, 4, 5]:
                return 'Spring'
            elif month in [6, 7, 8]:
                return 'Summer'
            elif month in [9, 10, 11]:
                return 'Autumn'
            else:
                return 'Winter'
                
        df_feat['season'] = dt.dt.month.apply(get_season)
        return df_feat

    def transform(self, df: pd.DataFrame, col_map: dict = None) -> tuple[pd.DataFrame, list[str]]:
        """
        Generate temporal, lag, and rolling statistics features.
        Returns:
            engineered_df (pd.DataFrame): DataFrame with engineered features.
            feature_cols (list[str]): List of feature names ready for ML models.
        """
        if col_map is None:
            col_map = resolve_column_names(df)
        self.col_map = col_map
        
        date_col = col_map["date"]
        target_col = col_map["target"]
        district_col = col_map.get("district")
        
        df_feat = df.copy()
        df_feat = df_feat.sort_values(by=[date_col]).reset_index(drop=True)
        
        # 1. Temporal calendar features
        df_feat = self._add_calendar_features(df_feat, date_col)
        
        # 2. Lag features
        lags = [1, 7, 14, 30]
        if district_col and district_col in df_feat.columns:
            for lag in lags:
                df_feat[f'lag_{lag}'] = df_feat.groupby(district_col)[target_col].shift(lag)
        else:
            for lag in lags:
                df_feat[f'lag_{lag}'] = df_feat[target_col].shift(lag)
                
        # 3. Rolling statistics (shift by 1 to prevent data leakage)
        rolling_windows = [7, 14, 30]
        if district_col and district_col in df_feat.columns:
            for window in rolling_windows:
                df_feat[f'rolling_mean_{window}'] = (
                    df_feat.groupby(district_col)[target_col]
                    .transform(lambda x: x.shift(1).rolling(window=window, min_periods=1).mean())
                )
                df_feat[f'rolling_std_{window}'] = (
                    df_feat.groupby(district_col)[target_col]
                    .transform(lambda x: x.shift(1).rolling(window=window, min_periods=1).std())
                ).fillna(0)
        else:
            for window in rolling_windows:
                df_feat[f'rolling_mean_{window}'] = (
                    df_feat[target_col].shift(1).rolling(window=window, min_periods=1).mean()
                )
                df_feat[f'rolling_std_{window}'] = (
                    df_feat[target_col].shift(1).rolling(window=window, min_periods=1).std()
                ).fillna(0)

        # 4. Handle NaNs produced by lag/rolling (bfill within groups or drop initial window)
        lag_cols = [f'lag_{l}' for l in lags]
        rolling_cols = [f'rolling_mean_{w}' for w in rolling_windows] + [f'rolling_std_{w}' for w in rolling_windows]
        
        for col in lag_cols + rolling_cols:
            if district_col and district_col in df_feat.columns:
                df_feat[col] = df_feat.groupby(district_col)[col].bfill().ffill()
            else:
                df_feat[col] = df_feat[col].bfill().ffill()
        df_feat = df_feat.fillna(0)

        # 5. One-Hot Encoding for categorical features
        cat_to_encode = []
        if district_col and district_col in df_feat.columns:
            cat_to_encode.append(district_col)
        if col_map.get("category") and col_map["category"] in df_feat.columns:
            cat_to_encode.append(col_map["category"])
        if 'season' in df_feat.columns:
            cat_to_encode.append('season')

        df_encoded = pd.get_dummies(df_feat, columns=cat_to_encode, drop_first=True, dtype=int)

        # 6. Identify final numerical feature columns for model training
        exclude_cols = [date_col, target_col, col_map.get("household_id"), 'Is_Anomaly_Injected']
        feature_cols = [
            c for c in df_encoded.columns 
            if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_encoded[c])
        ]
        
        self.feature_cols = feature_cols
        return df_encoded, feature_cols
