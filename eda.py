"""
Exploratory Data Analysis (EDA) Module for AgentWeather (New York).
Computes descriptive statistics, correlation matrices, NY-local diurnal profiles,
12-month seasonal trends, and lag autocorrelation (ACF) across all 6 forecasted metrics.
"""
import os
import re
import time
import sqlite3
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


SQL_PRESET_QUERIES = {
    "Monthly Summary View (CASE & GROUP BY)": (
        "SELECT month, ny_season, hours, avg_temp_c, avg_aqi, max_aqi, avg_wind_ms, rainy_hours "
        "FROM monthly_weather_summary ORDER BY month;"
    ),
    "Top 10 Hazardous Air Hours (AQI >= 100)": (
        "SELECT ny_local_ts, temperature, humidity, aqi, wind_speed, uv_index, aqi_tier "
        "FROM weather_history_view WHERE aqi >= 100 ORDER BY aqi DESC, ny_local_ts DESC LIMIT 10;"
    ),
    "Rainy vs Dry Hours Comparison": (
        "SELECT CASE WHEN precipitation > 0.1 THEN 'Rainy (>0.1mm)' ELSE 'Dry / Trace' END AS sky_state, "
        "COUNT(*) AS hours, ROUND(AVG(temperature), 2) AS avg_temp_c, "
        "ROUND(AVG(humidity), 1) AS avg_humidity_pct, ROUND(AVG(aqi), 1) AS avg_aqi "
        "FROM weather_history GROUP BY sky_state;"
    ),
}


def run_readonly_sql_analytics(df: pd.DataFrame, sql_query: str) -> pd.DataFrame:
    """Executes strictly read-only SELECT/WITH queries over 2-year New York SQLite views."""
    clean_sql = str(sql_query or "").strip()
    if len(clean_sql) > 2000:
        raise ValueError("SQL query exceeds 2,000-character safety limit.")
    if not clean_sql or ";" in clean_sql.rstrip(";"):
        raise ValueError("Only a single SELECT statement is permitted.")
    if not re.match(r"^(SELECT|WITH)\b", clean_sql, flags=re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are allowed.")
    if re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b", clean_sql, flags=re.IGNORECASE):
        raise ValueError("Write or DDL SQL keywords are blocked.")

    ny_ts = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True).dt.tz_convert(NY_TZ)
    cols = [c for c in ALL_METRICS + ["wind_deg", "is_imputed"] if c in df.columns]
    tbl = df[cols].copy()
    tbl["utc_ts"] = df["timestamp"].astype(str)
    tbl["ny_local_ts"] = ny_ts.dt.strftime("%Y-%m-%d %H:00")
    tbl["month"] = ny_ts.dt.month.astype(int)
    tbl["ny_hour"] = ny_ts.dt.hour.astype(int)

    conn = sqlite3.connect(":memory:")
    try:
        tbl.to_sql("weather_history", conn, index=False, if_exists="replace")
        conn.execute(
            """
            CREATE VIEW weather_history_view AS
            SELECT *,
                CASE WHEN month IN (12, 1, 2) THEN 'Winter'
                     WHEN month IN (3, 4, 5) THEN 'Spring'
                     WHEN month IN (6, 7, 8) THEN 'Summer'
                     ELSE 'Fall' END AS ny_season,
                CASE WHEN aqi <= 50 THEN 'Good'
                     WHEN aqi <= 100 THEN 'Moderate'
                     WHEN aqi <= 150 THEN 'USG'
                     ELSE 'Unhealthy+' END AS aqi_tier
            FROM weather_history;
            """
        )
        conn.execute(
            """
            CREATE VIEW monthly_weather_summary AS
            SELECT month, ny_season,
                COUNT(*) AS hours,
                ROUND(AVG(temperature), 2) AS avg_temp_c,
                ROUND(AVG(aqi), 1) AS avg_aqi,
                ROUND(MAX(aqi), 1) AS max_aqi,
                ROUND(AVG(wind_speed), 2) AS avg_wind_ms,
                SUM(CASE WHEN precipitation > 0.1 THEN 1 ELSE 0 END) AS rainy_hours
            FROM weather_history_view
            GROUP BY month, ny_season;
            """
        )

        def _readonly_authorizer(action, arg1, arg2, db_name, trigger_name):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        deadline = time.monotonic() + 2.5

        def _abort_if_slow() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_authorizer(_readonly_authorizer)
        conn.set_progress_handler(_abort_if_slow, 50_000)
        try:
            res_df = pd.read_sql_query(clean_sql.rstrip(";"), conn)
        except Exception as exec_err:
            if "interrupted" in str(exec_err).lower():
                raise ValueError("SQL query exceeded 2.5s complexity timeout (avoid heavy cross-joins).") from exec_err
            raise ValueError(f"Invalid SQLite analytics query: {exec_err}") from exec_err
        return res_df.head(200)
    finally:
        conn.close()
