"""
Exploratory Data Analysis (EDA) Module for AgentWeather (New York).
Computes descriptive statistics, correlation matrices, and diurnal profiles.
"""
import os
import pandas as pd
from utils import CACHE_DIR, TARGET_CITY

FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")


def get_eda_dataset() -> pd.DataFrame:
    """Loads the 2-year New York Feature Store dataset for EDA."""
    if not os.path.exists(FEATURE_STORE_CSV):
        from feature_pipeline import run_feature_pipeline
        run_feature_pipeline(TARGET_CITY)
    df = pd.read_csv(FEATURE_STORE_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    return df


def compute_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Computes descriptive statistics across all 6 forecasted metrics."""
    metrics = ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"]
    cols = [c for c in metrics if c in df.columns]
    desc = df[cols].describe().T[["mean", "std", "min", "50%", "max"]]
    desc.columns = ["Mean", "Std Dev", "Min", "Median", "Max"]
    return desc.round(2)


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Computes physical correlation matrix across weather and AQI metrics."""
    cols = ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"]
    available = [c for c in cols if c in df.columns]
    return df[available].corr().round(3)


def compute_diurnal_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates hourly averages across the 24-hour diurnal cycle."""
    if "hour" not in df.columns:
        df["hour"] = df["timestamp"].dt.hour
    return df.groupby("hour")[["temperature", "humidity", "aqi", "wind_speed", "uv_index"]].mean().round(2)
