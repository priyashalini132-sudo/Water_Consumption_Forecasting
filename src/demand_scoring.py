"""
Water Demand Scoring module for statistically justified consumption categorization.
"""

import pandas as pd
import numpy as np

class DemandScorer:
    def __init__(self, low_quantile: float = 0.33, high_quantile: float = 0.66):
        self.low_quantile = low_quantile
        self.high_quantile = high_quantile
        self.low_threshold = None
        self.high_threshold = None

    def fit(self, values: pd.Series | np.ndarray) -> dict:
        """
        Calculate statistical thresholds from historical consumption values.
        """
        s = pd.Series(values).dropna()
        self.low_threshold = float(s.quantile(self.low_quantile))
        self.high_threshold = float(s.quantile(self.high_quantile))
        
        # Ensure distinct thresholds if data is very sparse
        if self.low_threshold == self.high_threshold:
            mean_val = float(s.mean())
            std_val = float(s.std())
            self.low_threshold = max(0.0, mean_val - 0.5 * std_val)
            self.high_threshold = mean_val + 0.5 * std_val

        return self.get_thresholds()

    def get_thresholds(self) -> dict:
        """Return computed threshold metrics."""
        return {
            "low_threshold": self.low_threshold if self.low_threshold is not None else 0.0,
            "high_threshold": self.high_threshold if self.high_threshold is not None else 100.0,
            "low_quantile": self.low_quantile,
            "high_quantile": self.high_quantile
        }

    def score_value(self, val: float) -> str:
        """Categorize a single consumption value into LOW, MEDIUM, or HIGH."""
        if pd.isna(val):
            return "UNKNOWN"
        if self.low_threshold is None or self.high_threshold is None:
            return "MEDIUM"
            
        if val <= self.low_threshold:
            return "LOW"
        elif val >= self.high_threshold:
            return "HIGH"
        else:
            return "MEDIUM"

    def score_series(self, series: pd.Series) -> pd.Series:
        """Categorize a pandas Series of consumption values."""
        if self.low_threshold is None or self.high_threshold is None:
            self.fit(series)
            
        def _cat(val):
            if val <= self.low_threshold:
                return "LOW"
            elif val >= self.high_threshold:
                return "HIGH"
            else:
                return "MEDIUM"
                
        return series.apply(_cat)
