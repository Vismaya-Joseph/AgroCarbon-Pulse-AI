"""
train_model.py
==============
Run this file ONCE in VS Code Terminal:
    python train_model.py

It will:
1. Generate Kerala crop price training data (5 years)
2. Train a Random Forest model for each crop
3. Save everything to crop_models.pkl

After crop_models.pkl is created, you never need to run this again.
"""

import numpy as np
import pandas as pd
import pickle
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ──────────────────────────────────────────────────────────────
# PART 1: Kerala Crop Price Data
# Based on real agmarknet seasonal patterns
# ──────────────────────────────────────────────────────────────

# Each crop has:
# base  = average price in ₹/kg (from Kerala agmarknet 2019-2020)
# growth = annual price increase (~5-8% per year)
# noise  = how volatile the price is (vegetables = high, rice = low)
# seasonal = how price changes each month (1.0 = normal, 1.2 = 20% higher)

CROP_CONFIG = {
    "Coconut": {
        "base": 18.0, "growth": 0.06, "noise": 0.08,
        "seasonal": {
            1: 1.15,  # Jan — Sabarimala peak demand
            2: 1.05,  3: 0.98,  4: 0.95,  5: 0.92,
            6: 0.90,  # Jun — Monsoon, difficult harvest
            7: 0.92,  8: 0.98,  9: 1.02, 10: 1.05,
            11: 1.10, 12: 1.18  # Dec — Sabarimala + Christmas
        }
    },
    "Rubber": {
        "base": 135.0, "growth": 0.04, "noise": 0.10,
        "seasonal": {
            1: 1.05,  2: 1.08,  3: 1.10,  4: 1.05,  5: 0.98,
            6: 0.88,  # Jun — Monsoon stops tapping
            7: 0.85,  # Jul — lowest supply
            8: 0.90,  9: 0.98, 10: 1.02, 11: 1.05, 12: 1.03
        }
    },
    "Black Pepper": {
        "base": 450.0, "growth": 0.07, "noise": 0.12,
        "seasonal": {
            1: 0.95,  2: 0.92,
            3: 0.90,  4: 0.88,  # Mar-Apr — harvest, prices dip
            5: 0.92,  6: 1.00,  7: 1.05,  8: 1.08,
            9: 1.10, 10: 1.12, 11: 1.08, 12: 1.02
        }
    },
    "Banana (Nendran)": {
        "base": 38.0, "growth": 0.05, "noise": 0.09,
        "seasonal": {
            1: 0.98,  2: 0.95,  3: 0.92,  4: 0.90,  5: 0.95,
            6: 1.00,  7: 1.05,
            8: 1.15,  9: 1.25,  # Aug-Sep — Onam festival peak
            10: 1.10, 11: 1.00, 12: 0.98
        }
    },
    "Cardamom": {
        "base": 1200.0, "growth": 0.08, "noise": 0.15,
        "seasonal": {
            1: 1.00,  2: 1.02,  3: 1.05,  4: 1.08,  5: 1.05,
            6: 0.98,  7: 0.95,
            8: 0.92,  9: 0.90,  # Aug-Sep — harvest season
            10: 0.95, 11: 1.00, 12: 1.05
        }
    },
    "Tapioca": {
        "base": 20.0, "growth": 0.04, "noise": 0.07,
        "seasonal": {
            1: 1.00,  2: 1.02,  3: 1.05,  4: 1.03,  5: 0.98,
            6: 0.95,  7: 0.93,  8: 0.95,  9: 0.98,
            10: 1.00, 11: 1.02, 12: 1.00
        }
    },
    "Arecanut": {
        "base": 280.0, "growth": 0.06, "noise": 0.10,
        "seasonal": {
            1: 1.05,  2: 1.08,  3: 1.05,  4: 1.00,  5: 0.95,
            6: 0.90,  7: 0.92,  8: 0.95,  9: 0.98,
            10: 1.00, 11: 1.02, 12: 1.05
        }
    },
    "Rice": {
        "base": 38.0, "growth": 0.04, "noise": 0.05,
        "seasonal": {
            1: 1.02,  2: 1.00,  3: 0.98,  4: 0.95,  5: 0.95,
            6: 0.98,  7: 1.00,  8: 1.02,
            9: 1.05, 10: 1.05, 11: 1.02, 12: 1.00
        }
    },
    "Vegetables": {
        "base": 25.0, "growth": 0.05, "noise": 0.18,  # most volatile
        "seasonal": {
            1: 1.10,  2: 1.05,  3: 1.00,  4: 0.95,  5: 0.90,
            6: 1.15,  7: 1.20,  # Monsoon causes supply shortage
            8: 1.10,  9: 1.05, 10: 1.00, 11: 0.95, 12: 1.05
        }
    },
}


def generate_data():
    """Generate 5 years of daily price data for all crops."""
    np.random.seed(42)
    records = []
    start   = datetime(2019, 1, 1)
    end     = datetime(2023, 12, 31)
    day     = start

    while day <= end:
        m          = day.month
        yr_offset  = day.year - 2019

        for crop, cfg in CROP_CONFIG.items():
            price = (
                cfg["base"]
                * (1 + cfg["growth"]) ** yr_offset   # year-on-year growth
                * cfg["seasonal"][m]                  # seasonal factor
                * max(np.random.normal(1.0, cfg["noise"]), 0.5)  # random noise
            )
            records.append({
                "crop":                 crop,
                "month":                m,
                "year":                 day.year,
                "quarter":              (m - 1) // 3 + 1,
                "is_onam_season":       int(m in [8, 9]),
                "is_sabarimala_season": int(m in [11, 12, 1]),
                "is_monsoon":           int(m in [6, 7, 8, 9]),
                "is_harvest_season":    int(m in [3, 4, 10, 11]),
                "price":                round(price, 2),
            })
        day += timedelta(days=1)

    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────
# PART 2: Train one model per crop
# ──────────────────────────────────────────────────────────────

FEATURES = [
    "month", "year", "quarter",
    "is_onam_season", "is_sabarimala_season",
    "is_monsoon", "is_harvest_season",
]


def train_all(df):
    """Train a Random Forest model for each crop. Returns a dict."""
    models = {}

    for crop in df["crop"].unique():
        crop_df = df[df["crop"] == crop]
        X = crop_df[FEATURES]
        y = crop_df["price"]

        # Split into training (80%) and testing (20%)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Normalize the features
        scaler     = StandardScaler()
        X_train_s  = scaler.fit_transform(X_train)
        X_test_s   = scaler.transform(X_test)

        # Train the Random Forest
        model = RandomForestRegressor(
            n_estimators=100,   # 100 decision trees
            max_depth=8,
            random_state=42,
            n_jobs=-1           # use all CPU cores
        )
        model.fit(X_train_s, y_train)

        # Measure accuracy
        y_pred = model.predict(X_test_s)
        mae    = mean_absolute_error(y_test, y_pred)
        r2     = r2_score(y_test, y_pred)

        models[crop] = {
            "model":  model,
            "scaler": scaler,
        }

        print(f"  ✅ {crop:<22} | MAE: ₹{mae:>7.2f}/kg | R²: {r2:.2f}")

    return models


# ──────────────────────────────────────────────────────────────
# PART 3: Run everything and save
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  AgroCarbon Pulse AI — ML Model Trainer")
    print("=" * 55)

    print("\n📊 Step 1: Generating Kerala crop price data...")
    df = generate_data()
    print(f"   ✅ {len(df):,} price records generated")
    print(f"   ✅ {df['crop'].nunique()} crops")
    print(f"   ✅ Date range: 2019-01-01 to 2023-12-31")

    print("\n🤖 Step 2: Training Random Forest models...")
    models = train_all(df)

    print("\n💾 Step 3: Saving models to crop_models.pkl...")
    with open("crop_models.pkl", "wb") as f:
        pickle.dump(models, f)
    print("   ✅ crop_models.pkl saved successfully!")

    print("\n" + "=" * 55)
    print("  DONE! You can now run: streamlit run app.py")
    print("=" * 55)
