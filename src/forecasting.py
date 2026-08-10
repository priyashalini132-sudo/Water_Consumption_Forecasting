"""
Future water demand forecasting module supporting multi-step horizon prediction (7, 14, 30 days).
"""

import pandas as pd
import numpy as np

from src.utils import resolve_column_names
from src.demand_scoring import DemandScorer

class WaterForecaster:
    def __init__(self, model_obj, feature_cols: list[str], demand_scorer: DemandScorer = None):
        self.model = model_obj
        self.feature_cols = feature_cols
        self.scorer = demand_scorer or DemandScorer()

    def forecast_future(
        self,
        historical_df: pd.DataFrame,
        horizon_days: int = 7,
        district_filter: str = None,
        col_map: dict = None
    ) -> pd.DataFrame:
        """
        Generate recursive multi-step future demand forecast for selected horizon days.
        
        Returns:
            forecast_df (pd.DataFrame): DataFrame with columns Date, District, Predicted_Water_Consumption, Demand_Category, Risk_Status.
        """
        if col_map is None:
            col_map = resolve_column_names(historical_df)
        self.col_map = col_map
            
        date_col = col_map["date"]
        target_col = col_map["target"]
        district_col = col_map.get("district")
        
        df_hist = historical_df.copy()
        df_hist[date_col] = pd.to_datetime(df_hist[date_col])
        df_hist = df_hist.sort_values(by=[date_col]).reset_index(drop=True)
        
        # Fit scorer on historical data if not fitted
        self.scorer.fit(df_hist[target_col])

        # Filter district if specified
        if district_filter and district_col and district_col in df_hist.columns:
            if district_filter != "All Districts":
                df_hist = df_hist[df_hist[district_col] == district_filter].reset_index(drop=True)

        last_date = df_hist[date_col].max()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq='D')
        
        districts = [district_filter] if (district_filter and district_filter != "All Districts") else (
            df_hist[district_col].unique().tolist() if (district_col and district_col in df_hist.columns) else ["General Utility Zone"]
        )

        forecast_rows = []

        for dist in districts:
            # Get historical subset for this district
            if district_col and district_col in df_hist.columns and dist != "General Utility Zone":
                dist_hist = df_hist[df_hist[district_col] == dist].copy()
            else:
                dist_hist = df_hist.copy()

            # Sequence of target values
            history_targets = dist_hist[target_col].values.tolist()
            
            for future_date in future_dates:
                dt = pd.to_datetime(future_date)
                
                # Build feature vector dynamically
                feature_dict = {
                    'year': dt.year,
                    'month': dt.month,
                    'day': dt.day,
                    'dayofweek': dt.dayofweek,
                    'dayofyear': dt.dayofyear,
                    'quarter': dt.quarter,
                    'is_weekend': 1 if dt.dayofweek >= 5 else 0,
                }
                
                # Season
                def get_season(month):
                    return 'Spring' if month in [3,4,5] else ('Summer' if month in [6,7,8] else ('Autumn' if month in [9,10,11] else 'Winter'))
                season = get_season(dt.month)
                
                # Lags from historical target list
                feature_dict['lag_1'] = history_targets[-1] if len(history_targets) >= 1 else history_targets[-1]
                feature_dict['lag_7'] = history_targets[-7] if len(history_targets) >= 7 else history_targets[-1]
                feature_dict['lag_14'] = history_targets[-14] if len(history_targets) >= 14 else history_targets[-1]
                feature_dict['lag_30'] = history_targets[-30] if len(history_targets) >= 30 else history_targets[-1]
                
                # Rolling stats
                feature_dict['rolling_mean_7'] = float(np.mean(history_targets[-7:]))
                feature_dict['rolling_std_7'] = float(np.std(history_targets[-7:])) if len(history_targets) >= 7 else 0.0
                feature_dict['rolling_mean_14'] = float(np.mean(history_targets[-14:]))
                feature_dict['rolling_mean_30'] = float(np.mean(history_targets[-30:]))
                feature_dict['rolling_std_30'] = float(np.std(history_targets[-30:])) if len(history_targets) >= 30 else 0.0
                
                # One-hot features if present in training set
                for fcol in self.feature_cols:
                    if fcol not in feature_dict:
                        if district_col and fcol.startswith(f"{district_col}_"):
                            val_name = fcol.replace(f"{district_col}_", "")
                            feature_dict[fcol] = 1 if dist == val_name else 0
                        elif fcol.startswith("season_"):
                            val_season = fcol.replace("season_", "")
                            feature_dict[fcol] = 1 if season == val_season else 0
                        elif self.col_map.get("category") and fcol.startswith(f"{self.col_map['category']}_"):
                            feature_dict[fcol] = 0
                        else:
                            # Weather or other numeric features: use historical average
                            if fcol in dist_hist.columns:
                                feature_dict[fcol] = float(dist_hist[fcol].mean())
                            else:
                                feature_dict[fcol] = 0.0
                                
                # Create DataFrame for model input matching feature_cols exactly
                X_future = pd.DataFrame([feature_dict])[self.feature_cols]
                
                # Predict next step
                pred_val = float(self.model.predict(X_future)[0])
                pred_val = max(10.0, round(pred_val, 2))
                
                # Append predicted value to history sequence for recursive multi-step forecasting
                history_targets.append(pred_val)
                
                # Category and Risk tag
                category = self.scorer.score_value(pred_val)
                risk_status = "High Demand Alert" if category == "HIGH" else ("Moderate Demand" if category == "MEDIUM" else "Normal")
                
                forecast_rows.append({
                    "Date": dt.strftime("%Y-%m-%d"),
                    "District": dist,
                    "Predicted_Water_Consumption_m3": pred_val,
                    "Demand_Category": category,
                    "Risk_Status": risk_status
                })
                
        df_forecast = pd.DataFrame(forecast_rows)
        return df_forecast
