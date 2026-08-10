"""
Exploratory Data Analysis (EDA) module for statistical summaries, seasonal decomposition,
district comparisons, and correlation metrics.
"""

import pandas as pd
import numpy as np
from src.utils import resolve_column_names

class EDAAnalyzer:
    def __init__(self, df: pd.DataFrame, col_map: dict = None):
        self.df = df.copy()
        self.col_map = col_map or resolve_column_names(df)
        self.date_col = self.col_map["date"]
        self.target_col = self.col_map["target"]
        self.district_col = self.col_map.get("district")
        self.category_col = self.col_map.get("category")
        
        # Ensure date format
        self.df[self.date_col] = pd.to_datetime(self.df[self.date_col])

    def get_summary_statistics(self) -> dict:
        """Compute high-level summary metrics for water consumption."""
        target = self.df[self.target_col]
        total_consumption = float(target.sum())
        avg_daily = float(target.mean())
        median_daily = float(target.median())
        std_daily = float(target.std())
        min_val = float(target.min())
        max_val = float(target.max())
        skewness = float(target.skew())
        
        return {
            "total_consumption": total_consumption,
            "avg_daily_consumption": avg_daily,
            "median_daily_consumption": median_daily,
            "std_daily_consumption": std_daily,
            "min_consumption": min_val,
            "max_consumption": max_val,
            "skewness": skewness,
            "total_records": len(self.df),
            "start_date": self.df[self.date_col].min().strftime("%Y-%m-%d"),
            "end_date": self.df[self.date_col].max().strftime("%Y-%m-%d")
        }

    def get_district_summary(self) -> pd.DataFrame:
        """Compute summary statistics aggregated by district."""
        if not self.district_col or self.district_col not in self.df.columns:
            return pd.DataFrame()
            
        summary = self.df.groupby(self.district_col)[self.target_col].agg(
            Total_Consumption='sum',
            Average_Daily='mean',
            Peak_Consumption='max',
            Min_Consumption='min',
            Std_Dev='std'
        ).reset_index()
        summary['Percentage_Share'] = (summary['Total_Consumption'] / summary['Total_Consumption'].sum()) * 100
        return summary.sort_values(by='Total_Consumption', ascending=False)

    def get_category_summary(self) -> pd.DataFrame:
        """Compute summary statistics aggregated by consumer category."""
        if not self.category_col or self.category_col not in self.df.columns:
            return pd.DataFrame()
            
        summary = self.df.groupby(self.category_col)[self.target_col].agg(
            Total_Consumption='sum',
            Average_Daily='mean',
            Peak_Consumption='max'
        ).reset_index()
        summary['Percentage_Share'] = (summary['Total_Consumption'] / summary['Total_Consumption'].sum()) * 100
        return summary.sort_values(by='Total_Consumption', ascending=False)

    def get_time_patterns(self) -> dict:
        """Extract daily, day-of-week, monthly, and seasonal aggregation trends."""
        df_temp = self.df.copy()
        dt = df_temp[self.date_col]
        
        df_temp['Month_Name'] = dt.dt.strftime('%b')
        df_temp['Month_Num'] = dt.dt.month
        df_temp['Day_Of_Week'] = dt.dt.strftime('%a')
        df_temp['Day_Num'] = dt.dt.dayofweek
        
        # Monthly pattern
        monthly = df_temp.groupby(['Month_Num', 'Month_Name'])[self.target_col].agg(['mean', 'sum']).reset_index()
        monthly = monthly.sort_values(by='Month_Num')
        
        # Weekly pattern
        weekly = df_temp.groupby(['Day_Num', 'Day_Of_Week'])[self.target_col].agg(['mean', 'sum']).reset_index()
        weekly = weekly.sort_values(by='Day_Num')
        
        # Daily overall trend
        daily_trend = df_temp.groupby(self.date_col)[self.target_col].sum().reset_index()
        daily_trend['Rolling_7D'] = daily_trend[self.target_col].rolling(7, min_periods=1).mean()
        daily_trend['Rolling_30D'] = daily_trend[self.target_col].rolling(30, min_periods=1).mean()
        
        return {
            "monthly": monthly,
            "weekly": weekly,
            "daily_trend": daily_trend
        }

    def get_peak_demand_periods(self, top_n: int = 10) -> pd.DataFrame:
        """Retrieve top N highest consumption days/records."""
        df_sorted = self.df.sort_values(by=self.target_col, ascending=False).head(top_n)
        cols_to_keep = [self.date_col, self.target_col]
        if self.district_col and self.district_col in df_sorted.columns:
            cols_to_keep.append(self.district_col)
        if self.category_col and self.category_col in df_sorted.columns:
            cols_to_keep.append(self.category_col)
        return df_sorted[cols_to_keep].reset_index(drop=True)

    def get_correlation_matrix(self) -> pd.DataFrame:
        """Calculate correlation matrix for all numeric variables."""
        num_df = self.df.select_dtypes(include=[np.number])
        return num_df.corr().round(3)
