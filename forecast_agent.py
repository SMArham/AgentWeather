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
from state import AgentWeatherState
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

TARGET_METRICS = ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"]
NY_TZ = ZoneInfo("America/New_York")


def generate_24h_trajectory(
    latest_row: pd.Series, scalar_forecasts: dict, uncertainty: dict | None = None
) -> pd.DataFrame:
    """
    Constructs an hourly 24-hour trajectory curve (displayed in PKT) smoothly anchored
    between t=0 and the 24h champion forecast (t=+24h), with diurnal solar/temperature/AQI
    cycles computed strictly in New York local time (America/New_York) plus +/- RMSE bands.
    """
    now_pkt = get_pkt_now()
    uncertainty = uncertainty or {}
    temp_rmse = float(uncertainty.get("temperature", 3.2))
    aqi_rmse = float(uncertainty.get("aqi", 17.5))
    uv_peak = max(0.5, float(scalar_forecasts.get("uv_index", 2.0)) * 1.35)
    trajectory = []

    t0 = {
        "temperature": float(latest_row.get("temperature", 15.0)),
        "humidity": float(latest_row.get("humidity", 60.0)),
        "aqi": float(latest_row.get("aqi", 50.0)),
        "wind_speed": float(latest_row.get("wind_speed", 4.0)),
        "precipitation": float(latest_row.get("precipitation", 0.0)),
    }

    for h in range(1, 25):
        w = h / 24.0
        target_pkt = now_pkt + timedelta(hours=h)
        target_ny = target_pkt.astimezone(NY_TZ)
        ny_hour = target_ny.hour + target_ny.minute / 60.0

        diurnal_temp = 2.5 * math.sin((ny_hour - 8.5) * math.pi / 12.0)
        hour_temp = round(
            (1 - w) * t0["temperature"]
            + w * scalar_forecasts.get("temperature", t0["temperature"])
            + diurnal_temp * math.sin(math.pi * w),
            1,
        )
        hour_hum = round(
            np.clip(
                (1 - w) * t0["humidity"]
                + w * scalar_forecasts.get("humidity", t0["humidity"])
                - diurnal_temp * 1.5 * math.sin(math.pi * w),
                15.0,
                98.0,
            ),
            0,
        )
        hour_aqi = round(
            np.clip(
                (1 - w) * t0["aqi"]
                + w * scalar_forecasts.get("aqi", t0["aqi"])
                + 8.0 * math.sin((ny_hour - 8.0) * math.pi / 12.0),
                10.0,
                450.0,
            ),
            0,
        )
        hour_uv = round(
            max(0.0, uv_peak * math.sin((ny_hour - 6.0) * math.pi / 12.0)) if 6.0 <= ny_hour <= 18.0 else 0.0,
            1,
        )
        hour_wind = round(max(0.5, (1 - w) * t0["wind_speed"] + w * scalar_forecasts.get("wind_speed", t0["wind_speed"])), 1)
        hour_precip = round(max(0.0, (1 - w) * t0["precipitation"] + w * scalar_forecasts.get("precipitation", 0.0)), 2)

        horizon_scale = math.sqrt(w)
        temp_band = round(temp_rmse * horizon_scale, 2)
        aqi_band = round(aqi_rmse * horizon_scale, 1)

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
                model = joblib.load(model_path)
                feature_cols = training_meta[metric]["features_used"]
                seq_window = max(16, int(getattr(model, "seq_len", 12)))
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

    df_trajectory = generate_24h_trajectory(latest_row, forecasts, uncertainty=uncertainty)
    log_forecast_ledger(city, forecasts)

    return {
        "forecast": forecasts,
        "forecast_uncertainty": uncertainty,
        "forecast_trajectory": df_trajectory.to_dict(orient="records"),
        "timestamp": get_pkt_now().isoformat(),
        "schema_verified": schema_verified,
        "feature_count": len(required_features),
        "serving_source": "Hopsworks Feature Store + Aligned Bootstrap Cache",
        "agent_logs": [{
            "agent": "ForecastAgent",
            "timestamp_pkt": get_pkt_now().isoformat(),
            "city": city,
            "schema_verified": schema_verified,
            "feature_count": len(required_features),
        }],
    }
