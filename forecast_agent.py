"""
Forecast Agent: Loads latest features and champion models (local or Hopsworks MR),
generates 24-hour ahead forecasts (with validation RMSE uncertainty bounds)
and an hourly 24-hour trajectory curve using New York local solar physics (displayed in PKT).
"""
import os
import math
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from scipy.interpolate import PchipInterpolator
from state import AgentWeatherState
import utils as _utils
from utils import (
    log_forecast_ledger,
    get_pkt_now,
    sync_champions_from_hopsworks,
    trigger_background_mr_sync,
    hydrate_cache_from_bootstrap,
    CACHE_DIR,
)

MODEL_DIR = os.path.join(CACHE_DIR, "models")
FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
REPORT_FILE = os.path.join(CACHE_DIR, "training_report.joblib")
ANCHOR_FILE = os.path.join(MODEL_DIR, "horizon_anchors.joblib")

TARGET_METRICS = ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"]
NY_TZ = ZoneInfo("America/New_York")


def _compute_anchor_predictions(latest_row: pd.Series) -> tuple[dict, dict]:
    """Predicts intermediate +1h..+18h horizons and extracts calibrated per-horizon validation RMSEs."""
    if not os.path.exists(ANCHOR_FILE):
        return {}, {}
    try:
        anchors = joblib.load(ANCHOR_FILE)
    except Exception:
        return {}, {}
    preds = {}
    rmses = {}
    for metric, horizon_map in anchors.items():
        m_preds = {}
        m_rmses = {}
        for h, bundle in horizon_map.items():
            try:
                feats = bundle["features_used"]
                X_one = pd.DataFrame([latest_row]).reindex(columns=feats, fill_value=0.0).fillna(0.0)
                val = float(bundle["model"].predict(X_one)[0])
                if np.isfinite(val):
                    if metric == "aqi":
                        val = max(10.0, min(500.0, val))
                    elif metric == "humidity":
                        val = max(10.0, min(100.0, val))
                    elif metric == "uv_index":
                        val = max(0.0, min(14.0, val))
                    elif metric == "precipitation":
                        val = max(0.0, val)
                    elif metric == "wind_speed":
                        val = max(0.5, val)
                    m_preds[int(h)] = val
                if bundle.get("val_rmse") is not None:
                    m_rmses[int(h)] = float(bundle["val_rmse"])
            except Exception:
                continue
        if m_preds:
            preds[metric] = m_preds
        if m_rmses:
            rmses[metric] = m_rmses
    return preds, rmses


def _pchip_curve_from_anchors(t0_val: float, t24_val: float, m_anchors: dict | None, hours: list[int]) -> list[float]:
    """Constructs a shape-preserving PCHIP curve through ML horizons [0, +1, +3, +6, +12, +18, +24]."""
    if not m_anchors:
        return []
    pts = [(0, float(t0_val))]
    for h in sorted(m_anchors.keys()):
        if 0 < h < 24:
            pts.append((int(h), float(m_anchors[h])))
    pts.append((24, float(t24_val)))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    interp = PchipInterpolator(xs, ys)
    return [float(interp(h)) for h in hours]


def _interpolate_horizon_band(horizon_rmse_map: dict | None, full_rmse: float, hours: list[int]) -> list[float]:
    """Interpolates empirical horizon RMSE progression across [0, +1, +3, +6, +12, +18, +24]."""
    if not horizon_rmse_map:
        return [float(full_rmse) * math.sqrt(h / 24.0) for h in hours]
    pts = [(0, 0.0)]
    for h in sorted(horizon_rmse_map.keys()):
        if 0 < h < 24:
            pts.append((int(h), max(0.0, float(horizon_rmse_map[h]))))
    pts.append((24, max(0.0, float(full_rmse))))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [float(np.interp(h, xs, ys)) for h in hours]


def generate_24h_trajectory(
    latest_row: pd.Series,
    scalar_forecasts: dict,
    uncertainty: dict | None = None,
    anchor_predictions: dict | None = None,
    anchor_rmses: dict | None = None,
) -> pd.DataFrame:
    """
    Constructs a 24-hour trajectory curve (displayed in PKT, solar physics in America/New_York).
    When multi-horizon ML anchors (+1h/+3h/+6h/+12h/+24h) are available, applies PCHIP interpolation
    across real ML horizon forecasts; otherwise falls back to NY-local diurnal anchoring.
    """
    now_pkt = get_pkt_now()
    uncertainty = uncertainty or {}
    anchor_predictions = anchor_predictions or {}
    temp_rmse = float(uncertainty.get("temperature", 3.2))
    aqi_rmse = float(uncertainty.get("aqi", 17.5))
    anchor_rmses = anchor_rmses or {}
    uv_peak = max(0.5, float(scalar_forecasts.get("uv_index", 2.0)) * 1.35)
    trajectory = []

    t0 = {
        "temperature": float(latest_row.get("temperature", 15.0)),
        "humidity": float(latest_row.get("humidity", 60.0)),
        "aqi": float(latest_row.get("aqi", 50.0)),
        "uv_index": float(latest_row.get("uv_index", 0.0)),
        "wind_speed": float(latest_row.get("wind_speed", 4.0)),
        "precipitation": float(latest_row.get("precipitation", 0.0)),
    }

    hours_grid = list(range(1, 25))
    # Align +1h..+24h anchor curve with current wall-clock hour when cached latest_row lags now (offline/CI)
    now_utc_hour = now_pkt.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    lag_hours = 0
    if "timestamp" in latest_row and pd.notna(latest_row["timestamp"]):
        try:
            row_ts = pd.to_datetime(latest_row["timestamp"], format="ISO8601", utc=True).floor("h")
            lag_hours = max(0, int(round((now_utc_hour - row_ts).total_seconds() / 3600.0)))
        except Exception:
            lag_hours = 0
    curve_hours = [((h + lag_hours - 1) % 24) + 1 for h in hours_grid]

    temp_bands = _interpolate_horizon_band(anchor_rmses.get("temperature"), temp_rmse, hours_grid)
    aqi_bands = _interpolate_horizon_band(anchor_rmses.get("aqi"), aqi_rmse, hours_grid)
    ml_curves = {}
    for m in TARGET_METRICS:
        if m in anchor_predictions and len(anchor_predictions[m]) >= 2:
            ml_curves[m] = _pchip_curve_from_anchors(t0[m], scalar_forecasts.get(m, t0[m]), anchor_predictions[m], curve_hours)

    for idx_h, h in enumerate(hours_grid):
        w = h / 24.0
        target_pkt = now_pkt + timedelta(hours=h)
        target_ny = target_pkt.astimezone(NY_TZ)
        ny_hour = target_ny.hour + target_ny.minute / 60.0

        diurnal_temp = 2.5 * math.sin((ny_hour - 8.5) * math.pi / 12.0)
        hour_temp = round(
            ml_curves["temperature"][idx_h]
            if "temperature" in ml_curves
            else (1 - w) * t0["temperature"] + w * scalar_forecasts.get("temperature", t0["temperature"]) + diurnal_temp * math.sin(math.pi * w),
            1,
        )
        raw_hum = ml_curves["humidity"][idx_h] if "humidity" in ml_curves else (1 - w) * t0["humidity"] + w * scalar_forecasts.get("humidity", t0["humidity"]) - diurnal_temp * 1.5 * math.sin(math.pi * w)
        hour_hum = round(float(np.clip(raw_hum, 15.0, 98.0)), 0)

        raw_aqi = ml_curves["aqi"][idx_h] if "aqi" in ml_curves else (1 - w) * t0["aqi"] + w * scalar_forecasts.get("aqi", t0["aqi"]) + 8.0 * math.sin((ny_hour - 8.0) * math.pi / 12.0)
        hour_aqi = round(float(np.clip(raw_aqi, 10.0, 450.0)), 0)

        if 6.0 <= ny_hour <= 18.0:
            solar_env = math.sin((ny_hour - 6.0) * math.pi / 12.0)
            uv_base = ml_curves["uv_index"][idx_h] if "uv_index" in ml_curves else uv_peak * solar_env
            hour_uv = round(max(0.0, min(14.0, uv_base if "uv_index" in ml_curves else uv_peak * solar_env)), 1)
            if "uv_index" in ml_curves and solar_env < 0.15:
                hour_uv = round(max(0.0, min(hour_uv, uv_peak * solar_env)), 1)
        else:
            hour_uv = 0.0

        raw_wind = ml_curves["wind_speed"][idx_h] if "wind_speed" in ml_curves else (1 - w) * t0["wind_speed"] + w * scalar_forecasts.get("wind_speed", t0["wind_speed"])
        hour_wind = round(max(0.5, float(raw_wind)), 1)

        raw_precip = ml_curves["precipitation"][idx_h] if "precipitation" in ml_curves else (1 - w) * t0["precipitation"] + w * scalar_forecasts.get("precipitation", 0.0)
        hour_precip = round(max(0.0, float(raw_precip)), 2)

        temp_band = round(temp_bands[idx_h], 2)
        aqi_band = round(aqi_bands[idx_h], 1)

        trajectory.append({
            "timestamp": target_pkt.strftime("%Y-%m-%d %H:00 PKT"),
            "ny_local_time": target_ny.strftime("%H:00 EST/EDT"),
            "hour_offset": f"+{h}h",
            "temperature": hour_temp,
            "temp_upper": round(hour_temp + temp_band, 1),
            "temp_lower": round(hour_temp - temp_band, 1),
            "humidity": hour_hum,
            "aqi": hour_aqi,
            "aqi_upper": round(min(500.0, hour_aqi + aqi_band), 0),
            "aqi_lower": round(max(0.0, hour_aqi - aqi_band), 0),
            "uv_index": hour_uv,
            "wind_speed": hour_wind,
            "wind_deg": int(scalar_forecasts.get("wind_deg", 240)),
            "precipitation": hour_precip,
        })

    return pd.DataFrame(trajectory)


def run_forecast_agent(state: AgentWeatherState) -> AgentWeatherState:
    city = state.get("city", "New York")
    print(f"[{get_pkt_now().strftime('%H:%M:%S PKT')}] [Forecast Agent] Forecasting 24h curve for {city}...")
    hydrate_cache_from_bootstrap(include_models=True)

    if not os.path.exists(FEATURE_STORE_CSV):
        from feature_pipeline import run_feature_pipeline
        run_feature_pipeline(city, skip_hopsworks_write=True)

    df = pd.read_csv(FEATURE_STORE_CSV)
    if "city" not in df.columns or not (df["city"] == city).any():
        from feature_pipeline import run_feature_pipeline
        df = run_feature_pipeline(city, force_backfill=True)
        from training_pipeline import run_training_pipeline
        run_training_pipeline(city)
    else:
        try:
            latest_ts = pd.to_datetime(df[df["city"] == city]["timestamp"], format="ISO8601", utc=True).max()
            now_utc_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
            if pd.isna(latest_ts) or (now_utc_hour - latest_ts).total_seconds() > 5400:
                from feature_pipeline import run_feature_pipeline
                df = run_feature_pipeline(city, skip_hopsworks_write=True)
        except Exception:
            pass

    df_city = df[df["city"] == city] if "city" in df.columns else df
    latest_row = df_city.iloc[-1]

    missing_any_model = not os.path.exists(REPORT_FILE) or any(
        not os.path.exists(os.path.join(MODEL_DIR, f"{m}_champion.joblib")) for m in TARGET_METRICS
    )
    if missing_any_model:
        synced = sync_champions_from_hopsworks(MODEL_DIR, REPORT_FILE, TARGET_METRICS, city)
        if not synced:
            from training_pipeline import run_training_pipeline
            run_training_pipeline(city)
    else:
        try:
            trained_raw = next(iter(joblib.load(REPORT_FILE).values()), {}).get("trained_at_pkt")
            trained_ts = pd.to_datetime(trained_raw) if trained_raw else None
            if trained_ts is None or (get_pkt_now() - trained_ts.tz_convert(get_pkt_now().tzinfo)).total_seconds() > 12 * 3600:
                trigger_background_mr_sync(MODEL_DIR, REPORT_FILE, TARGET_METRICS, city)
        except Exception:
            pass

    training_meta = joblib.load(REPORT_FILE)
    trained_city = next(iter(training_meta.values()), {}).get("city")
    if trained_city and trained_city != city:
        synced = sync_champions_from_hopsworks(MODEL_DIR, REPORT_FILE, TARGET_METRICS, city)
        if not synced:
            from training_pipeline import run_training_pipeline
            run_training_pipeline(city)
        training_meta = joblib.load(REPORT_FILE)

    required_features = sorted({
        col for m in TARGET_METRICS if m in training_meta for col in training_meta[m].get("features_used", [])
    })
    schema_verified = bool(required_features) and all(col in df_city.columns for col in required_features)

    forecasts = {}
    uncertainty = {}
    for metric in TARGET_METRICS:
        model_path = os.path.join(MODEL_DIR, f"{metric}_champion.joblib")
        fallback_val = float(latest_row.get(metric, 20.0)) if pd.notna(latest_row.get(metric)) else 20.0
        if os.path.exists(model_path) and metric in training_meta:
            uncertainty[metric] = float(training_meta[metric]["champion_scores"]["rmse"])
            try:
                _load = getattr(_utils, "safe_joblib_load", joblib.load)
                model = _load(model_path)
                feature_cols = training_meta[metric]["features_used"]
                seq_window = max(24, int(getattr(model, "seq_len", 24)))
                X_input = df_city.iloc[-seq_window:][feature_cols].fillna(0.0)
                pred = float(model.predict(X_input)[-1])
                if not np.isfinite(pred):
                    pred = fallback_val
            except Exception:
                pred = fallback_val

            if metric == "aqi":
                pred = max(10.0, min(500.0, pred))
            elif metric == "humidity":
                pred = max(10.0, min(100.0, pred))
            elif metric == "uv_index":
                pred = max(0.0, min(14.0, pred))
            elif metric == "precipitation":
                pred = max(0.0, pred)
            elif metric == "wind_speed":
                pred = max(0.5, pred)

            forecasts[metric] = round(pred, 2)
        else:
            forecasts[metric] = round(fallback_val, 2)

    forecasts["wind_deg"] = float(latest_row.get("wind_deg", 240.0))
    precip_val = forecasts.get("precipitation", 0.0)
    hum_val = forecasts.get("humidity", 55.0)
    forecasts["rain_probability"] = min(98.0, max(5.0, round((precip_val * 35.0) + max(0.0, hum_val - 65.0) * 0.8, 0)))

    anchor_preds, anchor_rmses = _compute_anchor_predictions(latest_row)
    trajectory_mode = "Multi-Horizon ML (+1h/+3h/+6h/+12h/+18h/+24h PCHIP)" if anchor_preds else "NY Diurnal Anchor Interpolation"
    df_trajectory = generate_24h_trajectory(
        latest_row, forecasts, uncertainty=uncertainty, anchor_predictions=anchor_preds, anchor_rmses=anchor_rmses
    )
    log_forecast_ledger(city, forecasts)

    return {
        "forecast": forecasts,
        "forecast_uncertainty": uncertainty,
        "forecast_trajectory": df_trajectory.to_dict(orient="records"),
        "timestamp": get_pkt_now().isoformat(),
        "schema_verified": schema_verified,
        "feature_count": len(required_features),
        "serving_source": f"Hopsworks Feature Store + {trajectory_mode}",
        "agent_logs": [{
            "agent": "ForecastAgent",
            "timestamp_pkt": get_pkt_now().isoformat(),
            "city": city,
            "schema_verified": schema_verified,
            "feature_count": len(required_features),
            "trajectory_mode": trajectory_mode,
        }],
    }
