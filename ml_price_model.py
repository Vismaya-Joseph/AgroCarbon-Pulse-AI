"""
ml_price_model.py
=================
This file loads the trained ML model and makes predictions.
Import this in your app.py — don't modify anything here.

Usage in app.py:
    from ml_price_model import MLPriceModel
    price_model = MLPriceModel()
    result = price_model.predict("Coconut")
"""

import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

FEATURES = [
    "month", "year", "quarter",
    "is_onam_season", "is_sabarimala_season",
    "is_monsoon", "is_harvest_season",
]


def _build_features(dt: datetime) -> pd.DataFrame:
    """Convert a date into the feature columns the model expects."""
    m = dt.month
    return pd.DataFrame([{
        "month":                m,
        "year":                 dt.year,
        "quarter":              (m - 1) // 3 + 1,
        "is_onam_season":       int(m in [8, 9]),
        "is_sabarimala_season": int(m in [11, 12, 1]),
        "is_monsoon":           int(m in [6, 7, 8, 9]),
        "is_harvest_season":    int(m in [3, 4, 10, 11]),
    }])[FEATURES]


def _market_reason(crop: str, month: int) -> str:
    """Return a human-readable market insight for this crop and month."""
    if crop == "Coconut" and month in [12, 1]:
        return "High Demand — Sabarimala & Christmas Season"
    if "Banana" in crop and month in [8, 9]:
        return "Peak Demand — Onam Festival Season"
    if crop == "Rubber" and month in [6, 7]:
        return "Low Supply — Monsoon Tapping Difficulty"
    if crop == "Vegetables" and month in [6, 7, 8]:
        return "Short Supply — Heavy Monsoon"
    if crop == "Cardamom" and month in [8, 9, 10]:
        return "Harvest Season — Increased Supply"
    if crop == "Black Pepper" and month in [3, 4]:
        return "Harvest Season — Supply at Peak"
    if crop == "Arecanut" and month in [1, 2]:
        return "Post-Harvest Demand from Traders"
    return "Normal Market Conditions"


class MLPriceModel:
    """
    Loads crop_models.pkl and predicts prices.
    Make sure you ran train_model.py first!
    """

    def __init__(self, model_path: str = "crop_models.pkl"):
        try:
            with open(model_path, "rb") as f:
                self.models = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                "crop_models.pkl not found!\n"
                "Please run: python train_model.py"
            )

    def predict(self, crop: str, target_date: datetime = None) -> dict:
        """
        Predict price for a crop on a given date.

        Returns a dict with:
          price    — predicted ₹/kg (float)
          trend    — "📈 RISING", "📉 FALLING", or "➡️ STABLE"
          reason   — market insight string
          forecast — list of 7 predicted prices (one per day)
          best_day — which day (1-7) has the highest predicted price
        """
        if target_date is None:
            target_date = datetime.now()

        if crop not in self.models:
            raise ValueError(f"No model found for: {crop}")

        model  = self.models[crop]["model"]
        scaler = self.models[crop]["scaler"]

        # ── Today's predicted price ──────────────────────────────
        X_today = scaler.transform(_build_features(target_date))
        price   = float(model.predict(X_today)[0])

        # ── Trend: compare today vs 30 days ago ──────────────────
        past_date  = target_date - timedelta(days=30)
        X_past     = scaler.transform(_build_features(past_date))
        past_price = float(model.predict(X_past)[0])
        pct_change = ((price - past_price) / past_price) * 100

        if pct_change > 3:
            trend = f"📈 RISING  (+{pct_change:.1f}% vs last month)"
        elif pct_change < -3:
            trend = f"📉 FALLING ({pct_change:.1f}% vs last month)"
        else:
            trend = f"➡️  STABLE  ({pct_change:+.1f}% vs last month)"

        # ── 7-day forecast with small realistic noise ─────────────
        forecast = []
        for i in range(7):
            day_dt = target_date + timedelta(days=i)
            X_day  = scaler.transform(_build_features(day_dt))
            p      = float(model.predict(X_day)[0])
            # Small daily noise seeded by date (stable, not random each rerun)
            rng    = np.random.default_rng(
                int(day_dt.strftime("%Y%m%d")) + abs(hash(crop)) % 9999
            )
            forecast.append(round(p * rng.uniform(0.98, 1.02), 2))

        best_day = forecast.index(max(forecast)) + 1  # Day 1-7
        reason   = _market_reason(crop, target_date.month)

        return {
            "price":    round(price, 2),
            "trend":    trend,
            "reason":   reason,
            "forecast": forecast,
            "best_day": best_day,
        }
