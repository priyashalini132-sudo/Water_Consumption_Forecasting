"""
Data loading module supporting real Kaggle datasets and synthetic multi-district fallback generation.
"""

import os
import glob
import numpy as np
import pandas as pd

def generate_sample_dataset(
    start_date: str = "2023-01-01",
    days: int = 730, # 2 years of daily data
    districts: list = ["Downtown", "North Hills", "Metro Center", "Eastside", "South Park"],
    output_path: str = "data/raw/water_consumption_raw.csv"
) -> pd.DataFrame:
    """
    Generate a realistic synthetic water consumption dataset with:
    - Multiple districts and consumer categories (Residential, Commercial, Industrial)
    - Seasonality (higher consumption in Summer, lower in Winter)
    - Weekly patterns (higher residential weekend usage, commercial weekday usage)
    - Weather dependencies (Temperature, Humidity, Rainfall)
    - Long-term growth trends
    - Abnormal spikes and potential leakage events
    """
    np.random.seed(42)
    dates = pd.date_range(start=start_date, periods=days, freq='D')
    
    categories = ["Residential", "Commercial", "Industrial"]
    category_weights = [0.6, 0.25, 0.15]
    
    records = []
    
    for date in dates:
        # Weather simulation
        day_of_year = date.dayofyear
        # Temperature peaks in summer (around day 200)
        temp = 22 + 12 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 2.5)
        # Humidity inversely proportional to temp with noise
        humidity = np.clip(70 - 0.8 * (temp - 20) + np.random.normal(0, 6), 25, 95)
        # Rainfall random precipitation days
        rainfall = np.random.exponential(2.0) if np.random.rand() < 0.25 else 0.0
        
        # Seasonality factor
        summer_boost = 1.25 if date.month in [6, 7, 8] else (0.85 if date.month in [12, 1, 2] else 1.0)
        weekend = 1 if date.weekday() >= 5 else 0
        
        for dist_idx, dist in enumerate(districts):
            # District base load modifier
            dist_multiplier = 1.0 + (dist_idx * 0.15)
            
            for cat, weight in zip(categories, category_weights):
                base_consumption = 350.0 if cat == "Residential" else (850.0 if cat == "Commercial" else 1500.0)
                
                # Apply multipliers
                trend = 1.0 + (date - pd.to_datetime(start_date)).days * 0.0001
                weekly_factor = (1.15 if weekend else 0.95) if cat == "Residential" else (0.80 if weekend else 1.10)
                temp_factor = 1.0 + max(0, (temp - 25)) * 0.015 - (rainfall * 0.01)
                
                noise = np.random.normal(0, base_consumption * 0.08)
                
                consumption = base_consumption * dist_multiplier * trend * summer_boost * weekly_factor * temp_factor + noise
                
                # Inject periodic anomalies / leakage spikes (1.5% chance)
                is_injected_anomaly = False
                if np.random.rand() < 0.015:
                    spike_factor = np.random.uniform(1.8, 3.2)
                    consumption *= spike_factor
                    is_injected_anomaly = True
                
                consumption = max(10.0, round(consumption, 2))
                
                records.append({
                    "Date": date.strftime("%Y-%m-%d"),
                    "District": dist,
                    "Consumer_Category": cat,
                    "Household_ID": f"{dist[:3].upper()}-{np.random.randint(100, 999)}",
                    "Water_Consumption_m3": consumption,
                    "Temperature_C": round(temp, 1),
                    "Humidity_pct": round(humidity, 1),
                    "Rainfall_mm": round(rainfall, 1),
                    "Is_Weekend": weekend,
                    "Is_Anomaly_Injected": 1 if is_injected_anomaly else 0
                })
                
    df = pd.DataFrame(records)
    
    # Save to data/raw/
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df

def load_raw_data(raw_dir: str = "data/raw") -> tuple[pd.DataFrame, str]:
    """
    Search for raw datasets in data/raw/.
    If found, return (df, "Raw Kaggle Dataset (<filename>)").
    If not found, generate synthetic dataset, save it, and return (df, "Generated Sample Kaggle-compatible Dataset").
    """
    os.makedirs(raw_dir, exist_ok=True)
    csv_files = glob.glob(os.path.join(raw_dir, "*.csv"))
    
    if csv_files:
        raw_file = csv_files[0]
        try:
            df = pd.read_csv(raw_file)
            if len(df) > 0:
                source_info = f"Loaded Raw Dataset: {os.path.basename(raw_file)} ({len(df):,} rows)"
                return df, source_info
        except Exception as e:
            print(f"Warning: Failed to load {raw_file}: {e}")
            
    # Generate fallback sample dataset
    sample_path = os.path.join(raw_dir, "water_consumption_raw.csv")
    df = generate_sample_dataset(output_path=sample_path)
    return df, f"Generated Sample Dataset ({len(df):,} rows)"
