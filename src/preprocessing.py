"""
Data preprocessing pipeline for dataset cleaning, date parsing, missing value imputation,
duplicate removal, and outlier management.
"""

import os
import pandas as pd
import numpy as np
from src.utils import resolve_column_names

class DataPreprocessor:
    def __init__(self):
        self.col_map = {}
        self.stats = {}

    def preprocess(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """
        Execute full data cleaning & preprocessing pipeline.
        Returns:
            processed_df (pd.DataFrame): Cleaned and sorted dataframe.
            stats (dict): Preprocessing diagnostics and metadata.
        """
        df_clean = df.copy()
        raw_rows, raw_cols = df_clean.shape
        
        # 1. Resolve column schema
        self.col_map = resolve_column_names(df_clean)
        date_col = self.col_map["date"]
        target_col = self.col_map["target"]
        district_col = self.col_map.get("district")
        
        # 2. Date parsing & sorting
        df_clean[date_col] = pd.to_datetime(df_clean[date_col], errors='coerce')
        invalid_dates = df_clean[date_col].isna().sum()
        df_clean = df_clean.dropna(subset=[date_col])
        
        # Sort chronologically
        sort_cols = [date_col]
        if district_col and district_col in df_clean.columns:
            sort_cols.insert(0, district_col)
        df_clean = df_clean.sort_values(by=sort_cols).reset_index(drop=True)
        
        # 3. Duplicate handling
        duplicates_count = df_clean.duplicated().sum()
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)
        
        # 4. Target column invalid & negative value fixing
        df_clean[target_col] = pd.to_numeric(df_clean[target_col], errors='coerce')
        negative_target_count = (df_clean[target_col] < 0).sum()
        df_clean[target_col] = df_clean[target_col].apply(lambda x: np.nan if x < 0 else x)
        
        # 5. Missing value imputation
        missing_before = df_clean.isna().sum().to_dict()
        total_missing_cells = sum(missing_before.values())
        
        # Target column: forward-fill then backward-fill
        if district_col and district_col in df_clean.columns:
            df_clean[target_col] = df_clean.groupby(district_col)[target_col].ffill().bfill()
        else:
            df_clean[target_col] = df_clean[target_col].ffill().bfill()
            
        # Other numeric columns: fill with median
        num_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if col != target_col and df_clean[col].isna().sum() > 0:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                
        # Categorical columns: fill with mode
        cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            if df_clean[col].isna().sum() > 0:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0] if not df_clean[col].mode().empty else "Unknown")

        # 6. Aggregate to daily level if sub-daily records exist
        group_cols = [date_col]
        if district_col and district_col in df_clean.columns:
            group_cols.append(district_col)
        if self.col_map.get("category") and self.col_map["category"] in df_clean.columns:
            group_cols.append(self.col_map["category"])
            
        # If there are duplicate date-district entries, aggregate by sum/mean
        if df_clean.duplicated(subset=group_cols).sum() > 0:
            agg_dict = {target_col: 'sum'}
            for col in num_cols:
                if col not in group_cols and col != target_col:
                    agg_dict[col] = 'mean'
            for col in cat_cols:
                if col not in group_cols:
                    agg_dict[col] = 'first'
            df_clean = df_clean.groupby(group_cols, as_index=False).agg(agg_dict)
            df_clean = df_clean.sort_values(by=sort_cols).reset_index(drop=True)

        clean_rows, clean_cols = df_clean.shape
        
        # Diagnostics
        self.stats = {
            "raw_shape": (raw_rows, raw_cols),
            "clean_shape": (clean_rows, clean_cols),
            "invalid_dates_removed": int(invalid_dates),
            "duplicates_removed": int(duplicates_count),
            "negative_values_fixed": int(negative_target_count),
            "total_missing_cells_imputed": int(total_missing_cells),
            "date_range": (
                df_clean[date_col].min().strftime("%Y-%m-%d"),
                df_clean[date_col].max().strftime("%Y-%m-%d")
            ),
            "column_mapping": self.col_map
        }
        
        return df_clean, self.stats

    def save_processed_data(self, df: pd.DataFrame, output_path: str = "data/processed/processed_water_consumption.csv") -> str:
        """Save cleaned dataset to CSV."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        return output_path
