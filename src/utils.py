"""
Utility module for dynamic schema resolution, Plotly styling, and UI formatting.
"""

import pandas as pd
import numpy as np

# Theme palette constants for Smart City / Utility dashboard
COLOR_PALETTE = {
    "primary": "#0A2540",
    "secondary": "#00D4B2",
    "accent": "#3A86FF",
    "warning": "#FFB800",
    "danger": "#FF4D4D",
    "success": "#2EC4B6",
    "neutral_dark": "#1E293B",
    "neutral_light": "#F8FAFC",
    "card_bg": "#111827",
    "chart_grid": "#374151",
    "district_colors": [
        "#00D4B2", "#3A86FF", "#FFB800", "#FF4D4D", "#9B5DE5",
        "#F15BB5", "#00BBF9", "#00F5D4", "#E63946", "#457B9D"
    ]
}

def resolve_column_names(df: pd.DataFrame) -> dict:
    """
    Dynamically inspect DataFrame columns and return a dictionary mapping standard
    internal feature concepts to actual column names present in the dataset.
    
    Standard keys returned:
      - 'date': Timestamp/Date column
      - 'target': Water consumption volume column
      - 'district': District/Region/Location column (optional)
      - 'category': Consumer type/Household category column (optional)
      - 'household_id': Household/Customer identifier (optional)
      - 'temperature': Ambient temperature (optional)
      - 'humidity': Humidity percentage (optional)
      - 'rainfall': Precipitation/Rainfall (optional)
    """
    col_mapping = {}
    cols_lower = {col.lower().replace(" ", "_").replace("-", "_"): col for col in df.columns}
    
    # 1. Resolve Date column
    date_candidates = ["date", "datetime", "timestamp", "time", "year_month_day", "record_date"]
    found_date = None
    for cand in date_candidates:
        for cl in cols_lower:
            if cand in cl:
                found_date = cols_lower[cl]
                break
        if found_date:
            break
    if not found_date:
        # Fallback to first datetime column or first column
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                found_date = col
                break
    col_mapping["date"] = found_date or df.columns[0]
    
    # 2. Resolve Target (Water Consumption) column
    target_candidates = [
        "water_consumption", "consumption", "water_usage", "usage",
        "demand", "volume", "consumption_liters", "consumption_m3", "amount"
    ]
    found_target = None
    for cand in target_candidates:
        for cl in cols_lower:
            if cand in cl and cl != col_mapping["date"].lower():
                found_target = cols_lower[cl]
                break
        if found_target:
            break
    if not found_target:
        # Pick first numeric column that is not the date
        num_cols = df.select_dtypes(include=[np.number]).columns
        num_cols = [c for c in num_cols if c != col_mapping["date"]]
        found_target = num_cols[0] if len(num_cols) > 0 else df.columns[1]
    col_mapping["target"] = found_target

    # 3. Resolve District column
    district_candidates = ["district", "location", "region", "area", "zone", "city_sector"]
    col_mapping["district"] = None
    for cand in district_candidates:
        for cl in cols_lower:
            if cand in cl:
                col_mapping["district"] = cols_lower[cl]
                break
        if col_mapping["district"]:
            break

    # 4. Resolve Consumer Category
    category_candidates = ["consumer_category", "customer_type", "category", "type", "sector"]
    col_mapping["category"] = None
    for cand in category_candidates:
        for cl in cols_lower:
            if cand in cl and cl != col_mapping.get("district", "").lower():
                col_mapping["category"] = cols_lower[cl]
                break
        if col_mapping["category"]:
            break

    # 5. Resolve Household / Customer ID
    id_candidates = ["household_id", "customer_id", "user_id", "household", "id"]
    col_mapping["household_id"] = None
    for cand in id_candidates:
        for cl in cols_lower:
            if cand in cl:
                col_mapping["household_id"] = cols_lower[cl]
                break
        if col_mapping["household_id"]:
            break

    # 6. Resolve Weather variables
    col_mapping["temperature"] = None
    col_mapping["humidity"] = None
    col_mapping["rainfall"] = None
    
    for cl in cols_lower:
        if "temp" in cl or "temperature" in cl:
            col_mapping["temperature"] = cols_lower[cl]
        elif "humid" in cl or "humidity" in cl:
            col_mapping["humidity"] = cols_lower[cl]
        elif "rain" in cl or "precip" in cl or "rainfall" in cl:
            col_mapping["rainfall"] = cols_lower[cl]

    return col_mapping

def format_number(val: float, precision: int = 2) -> str:
    """Format numeric values cleanly with thousand separators."""
    if pd.isna(val) or val is None:
        return "N/A"
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    elif val >= 1_000:
        return f"{val:,.{precision}f}"
    else:
        return f"{val:.{precision}f}"

def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert pandas DataFrame to UTF-8 CSV bytes for Streamlit downloads."""
    return df.to_csv(index=False).encode('utf-8')
