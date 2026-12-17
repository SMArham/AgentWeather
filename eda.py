"""
Exploratory Data Analysis (EDA) Module for AgentWeather (New York).
Computes descriptive statistics, correlation matrices, NY-local diurnal profiles,
12-month seasonal trends, and lag autocorrelation (ACF) across all 6 forecasted metrics.
"""
import os
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from scipy.stats import f_oneway, kruskal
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
    """Computes Five-Number Summary, Mean/Std, IQR, Skewness, and Outlier % across all 6 metrics."""
    cols = [c for c in ALL_METRICS if c in df.columns]
    rows = {}
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        q1 = float(s.quantile(0.25))
        med = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        mean_v = float(s.mean())
        std_v = float(s.std()) if len(s) > 1 else 0.0
        skew_v = float(s.skew()) if len(s) >= 3 and std_v > 1e-9 else 0.0
        if iqr > 1e-9:
            out_pct = float(((s < (q1 - 1.5 * iqr)) | (s > (q3 + 1.5 * iqr))).mean() * 100.0)
        elif std_v > 1e-9:
            # Zero-inflated series (e.g., hourly precipitation): flag >3-sigma tail instead of drizzle
            out_pct = float((s > (mean_v + 3.0 * std_v)).mean() * 100.0)
        else:
            out_pct = 0.0
        rows[col] = {
            "Mean": round(mean_v, 2),
            "Std Dev": round(std_v, 2),
            "Min": round(float(s.min()), 2),
            "Q1 (25%)": round(q1, 2),
            "Median": round(med, 2),
            "Q3 (75%)": round(q3, 2),
            "Max": round(float(s.max()), 2),
            "IQR": round(iqr, 2),
            "Skewness": round(skew_v, 2),
            "Tail/Outlier %": round(out_pct, 2),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def compute_correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Computes Pearson (linear) or Spearman (rank/skew-robust) correlation matrix across metrics."""
    available = [c for c in ALL_METRICS if c in df.columns]
    corr_method = "spearman" if str(method).lower() == "spearman" else "pearson"
    return df[available].corr(method=corr_method).round(3)


def compute_variance_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Tests statistical significance of 12-month seasonality and 24h diurnal cycles via ANOVA F & Kruskal-Wallis H."""
    if df.empty or "timestamp" not in df.columns:
        return pd.DataFrame()
    work = df.copy()
    ny_ts = pd.to_datetime(work["timestamp"], format="ISO8601", utc=True).dt.tz_convert(NY_TZ)
    work["ny_month"] = ny_ts.dt.month
    work["ny_hour"] = ny_ts.dt.hour

    def _run_group_test(group_col: str, metric_col: str) -> tuple[float, float, float, float]:
        groups = [
            pd.to_numeric(g, errors="coerce").dropna().to_numpy(dtype=float)
            for _, g in work.groupby(group_col)[metric_col]
        ]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2 or np.var(np.concatenate(groups)) <= 1e-12:
            return 0.0, 1.0, 0.0, 1.0
        try:
            f_stat, f_p = f_oneway(*groups)
            h_stat, h_p = kruskal(*groups)
            return (
                round(float(f_stat), 2) if np.isfinite(f_stat) else 0.0,
                float(f_p) if np.isfinite(f_p) else 1.0,
                round(float(h_stat), 2) if np.isfinite(h_stat) else 0.0,
                float(h_p) if np.isfinite(h_p) else 1.0,
            )
        except Exception:
            return 0.0, 1.0, 0.0, 1.0

    def _fmt_p(p_val: float) -> str:
        return "< 1e-4" if p_val < 1e-4 else f"{p_val:.4f}"

    rows = []
    for col in [c for c in ALL_METRICS if c in work.columns]:
        s_f, s_fp, s_h, s_hp = _run_group_test("ny_month", col)
        d_f, d_fp, d_h, d_hp = _run_group_test("ny_hour", col)
        rows.append({
            "Metric": col.upper(),
            "Seasonal ANOVA F": s_f,
            "Seasonal Kruskal H": s_h,
            "Seasonal p-value": _fmt_p(min(s_fp, s_hp)),
            "Diurnal ANOVA F": d_f,
            "Diurnal Kruskal H": d_h,
            "Diurnal p-value": _fmt_p(min(d_fp, d_hp)),
            "Cycles Verified (p < 0.05)": "✅ Both Significant" if (max(s_fp, s_hp) < 0.05 and max(d_fp, d_hp) < 0.05) else ("✅ Seasonal" if s_hp < 0.05 else "—"),
        })
    return pd.DataFrame(rows)


def compute_diurnal_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates hourly averages in New York local time across all 6 metrics."""
    work = df.copy()
    work["ny_hour"] = pd.to_datetime(work["timestamp"], format="ISO8601", utc=True).dt.tz_convert(NY_TZ).dt.hour
    available = [c for c in ALL_METRICS if c in work.columns]
    return work.groupby("ny_hour")[available].mean().round(2)


def compute_monthly_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates monthly averages across the 2-year dataset for seasonal comparison."""
    work = df.copy()
    work["month"] = pd.to_datetime(work["timestamp"], format="ISO8601", utc=True).dt.tz_convert(NY_TZ).dt.month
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
