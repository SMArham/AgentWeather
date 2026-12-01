"""
Feature Store Health & Coverage Inspector for AgentWeather.
Verifies record count, timestamp range, and missing-value status.
"""
import os
import pandas as pd
from utils import CACHE_DIR

FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")

def inspect_feature_store() -> None:
    """Prints summary coverage and integrity of the Feature Store cache."""
    if not os.path.exists(FEATURE_STORE_CSV):
        print("⚠️ Feature Store cache not found. Run feature_pipeline.py first.")
        return

    df = pd.read_csv(FEATURE_STORE_CSV)
    null_count = int(df.isnull().sum().sum())
    print("\n🗄️ AGENTWEATHER FEATURE STORE SUMMARY")
    print("-" * 50)
    print(f"  • Total Records   : {len(df)} hourly rows")
    print(f"  • Total Features  : {len(df.columns)} columns")
    print(f"  • Date Range      : {str(df['timestamp'].min())[:16]} ➔ {str(df['timestamp'].max())[:16]}")
    print(f"  • Missing Values  : {null_count} NaNs")
    print("-" * 50 + "\n")

if __name__ == "__main__":
    inspect_feature_store()
