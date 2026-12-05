"""
Exploratory Data Analysis (EDA) Module for AgentWeather (New York).
Computes descriptive statistics, correlation matrices, NY-local diurnal profiles,
12-month seasonal trends, and lag autocorrelation (ACF) across all 6 forecasted metrics.
"""
import os
from zoneinfo import ZoneInfo
import pandas as pd
from utils import CACHE_DIR, TARGET_CITY, hydrate_cache_from_bootstrap

FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
NY_TZ = ZoneInfo("America/New_York")
ALL_METRICS = ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"]


def get_eda_dataset() -> pd.DataFrame:
    """Loads the 2-year New York Feature Store dataset for EDA."""
    hydrate_cache_from_bootstrap(include_models=False)
    if not os.path.exists(FEATURE_STORE_CSV):
        from feature_pipeline import run_feature_pipeline
        run_feature_pipeline(TARGET_CITY, skip_hopsworks_write=True)
    df = pd.read_csv(FEATURE_STORE_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    return df


def compute_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Computes descriptive statistics across all 6 forecasted metrics."""
    cols = [c for c in ALL_METRICS if c in df.columns]
    desc = df[cols].describe().T[["mean", "std", "min", "50%", "max"]]
    desc.columns = ["Mean", "Std Dev", "Min", "Median", "Max"]
    return desc.round(2)


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Computes physical correlation matrix across weather and AQI metrics."""
    available = [c for c in ALL_METRICS if c in df.columns]
    return df[available].corr().round(3)


def compute_diurnal_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates hourly averages in New York local time across all 6 metrics."""
    work = df.copy()
    work["ny_hour"] = work["timestamp"].dt.tz_convert(NY_TZ).dt.hour
    available = [c for c in ALL_METRICS if c in work.columns]
    return work.groupby("ny_hour")[available].mean().round(2)


def compute_monthly_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates monthly averages across the 2-year dataset for seasonal comparison."""
    work = df.copy()
    work["month"] = work["timestamp"].dt.tz_convert(NY_TZ).dt.month
    available = [c for c in ALL_METRICS if c in work.columns]
    return work.groupby("month")[available].mean().round(2)


def get_monthly_boxplot_frame(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Prepares chronological month-labelled 2-year frame for seasonal distribution boxplots."""
    if metric not in df.columns:
        return pd.DataFrame()
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    work = pd.DataFrame({
        "month_num": df["timestamp"].dt.tz_convert(NY_TZ).dt.month,
        metric: df[metric],
    }).dropna()
    work["Month"] = work["month_num"].map(lambda m: month_names[m - 1])
    return work.sort_values("month_num")


def compute_autocorrelation_profile(df: pd.DataFrame, lags=(1, 3, 6, 12, 24, 48)) -> pd.DataFrame:
    """Computes temporal autocorrelation at key forecast lags across all 6 metrics."""
    available = [c for c in ALL_METRICS if c in df.columns]
    rows = []
    for lag in lags:
        row = {"Lag": f"{lag}h"}
        for col in available:
            corr = df[col].autocorr(lag=lag)
            row[col] = round(float(corr), 3) if pd.notna(corr) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
