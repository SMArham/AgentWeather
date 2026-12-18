"""
Utility helper functions, API connectors, and logging ledgers for AgentWeather.
"""
import os
import re
import json
import math
import random
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """Reads config from environment variables, .env, or Streamlit Cloud st.secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def configure_langsmith() -> None:
    """Propagates LangSmith tracing credentials from .env or st.secrets to os.environ."""
    ls_key = get_secret("LANGSMITH_API_KEY")
    if ls_key:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_ENDPOINT", get_secret("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"))
        os.environ.setdefault("LANGSMITH_PROJECT", get_secret("LANGSMITH_PROJECT", "weather-agent"))
        os.environ.setdefault("LANGSMITH_API_KEY", ls_key)


configure_langsmith()
PKT = ZoneInfo("Asia/Karachi")

_SECRET_PATTERN = re.compile(
    r"((?:appid|token|api_key|key)=[^&\s\"']+|(?:gsk_|lsv2_|sk-|Bearer\s+)[A-Za-z0-9._-]+)",
    flags=re.IGNORECASE,
)
_PATH_PATTERN = re.compile(r"(?:[A-Za-z]:\\[^\s\"']+|/(?:Users|home|app)/[^\s\"']+)")


def sanitize_error(err: Any, max_len: int = 200) -> str:
    """Masks API keys, query tokens, and local filesystem paths before logging or UI display."""
    text = _SECRET_PATTERN.sub("[REDACTED]", str(err))
    text = _PATH_PATTERN.sub("[path]", text)
    return text[:max_len]


def get_pkt_now() -> datetime:
    """Returns current timezone-aware datetime in Pakistan Standard Time (UTC+05:00)."""
    return datetime.now(PKT)


def get_groq_llm(temperature: float = 0.2, max_tokens: int = 800, timeout: int = 15):
    """Returns a configured Groq ChatGroq instance or None when GROQ_API_KEY is absent."""
    groq_key = get_secret("GROQ_API_KEY")
    if not groq_key:
        return None
    from langchain_groq import ChatGroq
    return ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=groq_key,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort="low",
        timeout=timeout,
        max_retries=2,
    )

BASE_DIR = os.path.dirname(__file__)
LOG_DIR = os.path.join(BASE_DIR, "logs")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
BOOTSTRAP_DIR = os.path.join(BASE_DIR, "bootstrap")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

FORECAST_LEDGER_FILE = os.path.join(LOG_DIR, "forecast_ledger.jsonl")
AGENT_CALL_LOG_FILE = os.path.join(LOG_DIR, "agent_calls.jsonl")
FAILURE_LOG_FILE = os.path.join(LOG_DIR, "failure_log.jsonl")
DRIFT_LOG_FILE = os.path.join(LOG_DIR, "drift_log.jsonl")
SOURCE_PROVENANCE_FILE = os.path.join(LOG_DIR, "source_provenance.jsonl")

import threading
import atexit

_BOOTSTRAP_LOCK = threading.Lock()
_LOG_FILE_LOCK = threading.Lock()
_HW_MR_SYNC_STARTED = False


def _atomic_copy(src: str, dst: str) -> None:
    import shutil
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f"{dst}.tmp.{os.getpid()}.{threading.get_ident()}"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def hydrate_cache_from_bootstrap(include_models: bool = True) -> None:
    """Hydrates local cache atomically from tracked bootstrap snapshots for sub-second cloud cold starts."""
    with _BOOTSTRAP_LOCK:
        cache_csv = os.path.join(CACHE_DIR, "feature_store_cache.csv")
        boot_csv_gz = os.path.join(BOOTSTRAP_DIR, "feature_store_cache.csv.gz")
        if not os.path.exists(cache_csv) and os.path.exists(boot_csv_gz):
            import gzip
            import shutil
            tmp = f"{cache_csv}.tmp.{os.getpid()}"
            with gzip.open(boot_csv_gz, "rb") as f_in, open(tmp, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            os.replace(tmp, cache_csv)

        if include_models:
            cache_rep = os.path.join(CACHE_DIR, "training_report.joblib")
            boot_rep = os.path.join(BOOTSTRAP_DIR, "training_report.joblib")
            boot_is_newer = False
            if os.path.exists(boot_rep):
                if not os.path.exists(cache_rep):
                    boot_is_newer = True
                else:
                    try:
                        import joblib
                        c_meta = joblib.load(cache_rep)
                        b_meta = joblib.load(boot_rep)
                        c_ts = pd.to_datetime(next(iter(c_meta.values()), {}).get("trained_at_pkt"), utc=True)
                        b_ts = pd.to_datetime(next(iter(b_meta.values()), {}).get("trained_at_pkt"), utc=True)
                        if pd.notna(b_ts) and (pd.isna(c_ts) or b_ts > c_ts):
                            boot_is_newer = True
                    except Exception:
                        pass
                if boot_is_newer:
                    _atomic_copy(boot_rep, cache_rep)

            boot_models_dir = os.path.join(BOOTSTRAP_DIR, "models")
            cache_models_dir = os.path.join(CACHE_DIR, "models")
            if os.path.isdir(boot_models_dir):
                os.makedirs(cache_models_dir, exist_ok=True)
                for fn in os.listdir(boot_models_dir):
                    if fn.endswith(".joblib"):
                        src_m = os.path.join(boot_models_dir, fn)
                        dst_m = os.path.join(cache_models_dir, fn)
                        if boot_is_newer or not os.path.exists(dst_m) or (
                            fn == "horizon_anchors.joblib" and os.path.getmtime(src_m) > os.path.getmtime(dst_m) + 1.0
                        ):
                            _atomic_copy(src_m, dst_m)

_HOPSWORKS_PROJECT_CACHE = None
_HOPSWORKS_LOGIN_FAILED_AT = 0.0
_LAST_OM_FAIL_LOG_AT = 0.0
MAX_SENSOR_STALE_HOURS = 3.0
_HOPSWORKS_OBS_FG_CACHE = None
_HOPSWORKS_LOCK = threading.RLock()
_HOPSWORKS_LOG_LOCK = threading.Lock()
_PENDING_SYNC_THREADS: List[threading.Thread] = []
_THREADS_LOCK = threading.Lock()
_HOPSWORKS_LOG_CACHE: Dict[str, Any] = {"timestamp": 0.0, "records": []}


def safe_fg_read(fg, timeout_sec: float = 25.0) -> Optional[pd.DataFrame]:
    """Reads a Hopsworks Feature Group with a hard timeout using a daemon thread so stalled Arrow Flight never blocks exit."""
    result: Dict[str, Any] = {"df": None}
    done = threading.Event()

    def _reader() -> None:
        try:
            result["df"] = fg.read()
        except Exception:
            result["df"] = None
        finally:
            done.set()

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    if done.wait(timeout=timeout_sec):
        return result["df"]
    return None


def get_hopsworks_project():
    """
    Connects to Hopsworks Feature Store if API key is present (thread-safe cached).
    Returns None if running locally without cloud credentials.
    """
    import time
    global _HOPSWORKS_PROJECT_CACHE, _HOPSWORKS_LOGIN_FAILED_AT
    with _HOPSWORKS_LOCK:
        if _HOPSWORKS_PROJECT_CACHE is not None:
            return _HOPSWORKS_PROJECT_CACHE
        if time.time() - _HOPSWORKS_LOGIN_FAILED_AT < 60.0:
            return None
        api_key = get_secret("HOPSWORKS_API_KEY")
        project_name = get_secret("HOPSWORKS_PROJECT_NAME", "Agent_Weather1")
        host = get_secret("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai")
        if not api_key:
            return None
        try:
            import hopsworks
            _HOPSWORKS_PROJECT_CACHE = hopsworks.login(
                api_key_value=api_key,
                project=project_name,
                host=host,
                port=443,
            )
            return _HOPSWORKS_PROJECT_CACHE
        except Exception as e:
            _HOPSWORKS_LOGIN_FAILED_AT = time.time()
            print(f"[Hopsworks] Running in local offline mode ({sanitize_error(e)}).")
            log_agent_call(
                "HopsworksAPI",
                f"Connect project {project_name}",
                "Fallback to local offline cache mode",
                0.0,
                status="FAILED_FALLBACK",
                error=e,
                sync_cloud=False,
            )
            return None


def flush_hopsworks_logs(timeout: float = 10.0) -> None:
    """Waits briefly for background Hopsworks log sync threads before CLI process exit."""
    with _THREADS_LOCK:
        threads = [t for t in _PENDING_SYNC_THREADS if t.is_alive()]
    for t in threads:
        t.join(timeout=timeout)


atexit.register(flush_hopsworks_logs)


def sync_log_to_hopsworks(log_type: str, record: Dict[str, Any]) -> None:
    """Asynchronously stores observability logs in unified Hopsworks Feature Group without blocking UI."""
    if not get_secret("HOPSWORKS_API_KEY"):
        return

    def _worker():
        global _HOPSWORKS_OBS_FG_CACHE
        try:
            project = get_hopsworks_project()
            if not project:
                return
            with _HOPSWORKS_LOCK:
                if _HOPSWORKS_OBS_FG_CACHE is None:
                    fs = project.get_feature_store()
                    _HOPSWORKS_OBS_FG_CACHE = fs.get_or_create_feature_group(
                        name="agent_observability_logs",
                        version=1,
                        primary_key=["timestamp", "log_type"],
                        description="Unified Forecast Ledger, Agent Call Log, Failure Log, and Drift Log",
                        online_enabled=True,
                        time_travel_format="HUDI",
                    )
                row = {
                    "timestamp": str(record.get("timestamp", get_pkt_now().isoformat())),
                    "log_type": log_type,
                    "payload": json.dumps(record),
                }
                _HOPSWORKS_OBS_FG_CACHE.insert(pd.DataFrame([row]), write_options={"wait_for_job": False})
            with _HOPSWORKS_LOG_LOCK:
                _HOPSWORKS_LOG_CACHE["timestamp"] = 0.0
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=False)
    with _THREADS_LOCK:
        _PENDING_SYNC_THREADS[:] = [th for th in _PENDING_SYNC_THREADS if th.is_alive()]
        _PENDING_SYNC_THREADS.append(t)
    t.start()

TARGET_CITY = "New York"
TARGET_LAT = 40.7128
TARGET_LON = -74.0060
CITY_COORDS = {"New York": (TARGET_LAT, TARGET_LON)}

def _parse_aqicn_timestamp_utc(data: Dict[str, Any]) -> Optional[datetime]:
    """Parses AQICN station timestamp accurately into UTC (prefers `time.iso` over local `time.v`)."""
    t_info = data.get("time") or {}
    raw_iso = t_info.get("iso")
    if raw_iso:
        try:
            dt = datetime.fromisoformat(str(raw_iso).strip())
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            pass
    raw_s = t_info.get("s")
    raw_tz = t_info.get("tz", "+00:00")
    if raw_s:
        try:
            dt = datetime.fromisoformat(f"{str(raw_s).strip().replace(' ', 'T')}{raw_tz}")
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            pass
    return None


def _parse_openweather_timestamp_utc(d: Dict[str, Any]) -> Optional[datetime]:
    """Parses OpenWeather UTC UNIX `dt` timestamp cleanly when present."""
    raw_dt = d.get("dt")
    if raw_dt is None:
        return None
    try:
        return datetime.fromtimestamp(float(raw_dt), tz=timezone.utc)
    except Exception:
        return None


def fetch_open_meteo_live(city: str = TARGET_CITY, sync_cloud: bool = True) -> Optional[Dict[str, Any]]:
    """
    Fetches real-time weather and air-quality data for New York from Open-Meteo APIs (keyless).
    """
    import time
    global _LAST_OM_FAIL_LOG_AT
    latitude, longitude = CITY_COORDS.get(city, (TARGET_LAT, TARGET_LON))
    t0 = time.time()
    try:
        import urllib.request
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,uv_index"
        aqi_url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={latitude}&longitude={longitude}&current=us_aqi,pm10,pm2_5"

        req_w = urllib.request.Request(weather_url, headers={"User-Agent": "AgentWeather/1.0"})
        with urllib.request.urlopen(req_w, timeout=8) as resp:
            data_w = json.loads(resp.read().decode())["current"]

        req_a = urllib.request.Request(aqi_url, headers={"User-Agent": "AgentWeather/1.0"})
        with urllib.request.urlopen(req_a, timeout=8) as resp:
            data_a = json.loads(resp.read().decode())["current"]

        return {
            "source": "Open-Meteo_Live",
            "temperature": float(data_w.get("temperature_2m", 15.0)),
            "humidity": float(data_w.get("relative_humidity_2m", 60.0)),
            "wind_speed": round(float(data_w.get("wind_speed_10m", 10.0)) / 3.6, 2),  # km/h to m/s
            "wind_deg": float(data_w.get("wind_direction_10m", 240.0)),
            "precipitation": float(data_w.get("precipitation", 0.0)),
            "uv_index": float(data_w.get("uv_index", 0.0)),
            "aqi": float(data_a.get("us_aqi", 45.0)),
            "timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).isoformat()
        }
    except Exception as e:
        now_s = time.time()
        if now_s - _LAST_OM_FAIL_LOG_AT >= 60.0:
            _LAST_OM_FAIL_LOG_AT = now_s
            log_agent_call(
                "OpenMeteoAPI",
                f"Fetch live weather & AQI for {city}",
                "Fallback to upstream/simulated data",
                now_s - t0,
                status="FAILED_FALLBACK",
                error=e,
                sync_cloud=sync_cloud,
            )
        return None

def fetch_open_meteo_history(city: str = "New York", days: int = 730) -> Optional[pd.DataFrame]:
    """
    Fetches real historical hourly Weather + AQI + UV data from Open-Meteo Archive APIs (keyless)
    using reliable <=180-day chunks, bridged seamlessly up to the current UTC hour via
    Open-Meteo recent forecast/observation API.
    Default: 730 days (2 years = ~17,520 hourly records).
    """
    from datetime import timedelta
    latitude, longitude = CITY_COORDS.get(city, CITY_COORDS["New York"])
    end_dt = datetime.now(timezone.utc).date() - timedelta(days=1)
    start_dt = datetime.now(timezone.utc).date() - timedelta(days=days)
    try:
        import urllib.request
        import time as _time

        def _fetch_json_with_retry(url: str, retries: int = 2, timeout: int = 30) -> dict:
            last_err = None
            for attempt in range(retries):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "AgentWeather/1.0"})
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        return json.loads(resp.read().decode())
                except Exception as exc:
                    last_err = exc
                    if attempt + 1 < retries:
                        _time.sleep(1.5)
            raise last_err

        chunk_frames = []
        chunk_start = start_dt
        while chunk_start <= end_dt:
            chunk_end = min(end_dt, chunk_start + timedelta(days=179))
            s_str = chunk_start.strftime("%Y-%m-%d")
            e_str = chunk_end.strftime("%Y-%m-%d")
            w_url = (
                f"https://archive-api.open-meteo.com/v1/archive?latitude={latitude}&longitude={longitude}"
                f"&start_date={s_str}&end_date={e_str}"
                f"&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m&timezone=UTC"
            )
            a_url = (
                f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={latitude}&longitude={longitude}"
                f"&start_date={s_str}&end_date={e_str}"
                f"&hourly=us_aqi,uv_index&timezone=UTC"
            )
            w_hourly = _fetch_json_with_retry(w_url)["hourly"]
            a_hourly = _fetch_json_with_retry(a_url)["hourly"]

            df_w = pd.DataFrame({
                "timestamp": w_hourly["time"],
                "temperature": w_hourly["temperature_2m"],
                "humidity": w_hourly["relative_humidity_2m"],
                "precipitation": w_hourly["precipitation"],
                "wind_speed": [round(float(x) / 3.6, 2) if x is not None else np.nan for x in w_hourly["wind_speed_10m"]],
                "wind_deg": w_hourly["wind_direction_10m"],
            })
            df_a = pd.DataFrame({
                "timestamp": a_hourly["time"],
                "aqi": a_hourly["us_aqi"],
                "uv_index": a_hourly["uv_index"],
            })
            chunk_frames.append(pd.merge(df_w, df_a, on="timestamp", how="outer"))
            chunk_start = chunk_end + timedelta(days=1)

        df = pd.concat(chunk_frames, ignore_index=True).drop_duplicates(subset=["timestamp"])

        # Bridge any recent 1-48h archive reanalysis lag up to the current UTC hour
        try:
            now_hour_str = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00")
            rw_url = (
                f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}"
                f"&past_days=3&forecast_days=1"
                f"&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,uv_index&timezone=UTC"
            )
            ra_url = (
                f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={latitude}&longitude={longitude}"
                f"&past_days=3&forecast_days=1&hourly=us_aqi,uv_index&timezone=UTC"
            )
            with urllib.request.urlopen(urllib.request.Request(rw_url, headers={"User-Agent": "AgentWeather/1.0"}), timeout=12) as r3:
                rw_h = json.loads(r3.read().decode())["hourly"]
            with urllib.request.urlopen(urllib.request.Request(ra_url, headers={"User-Agent": "AgentWeather/1.0"}), timeout=12) as r4:
                ra_h = json.loads(r4.read().decode())["hourly"]
            df_rw = pd.DataFrame({
                "timestamp": rw_h["time"],
                "temperature": rw_h["temperature_2m"],
                "humidity": rw_h["relative_humidity_2m"],
                "precipitation": rw_h["precipitation"],
                "wind_speed": [round(float(x) / 3.6, 2) if x is not None else np.nan for x in rw_h["wind_speed_10m"]],
                "wind_deg": rw_h["wind_direction_10m"],
                "uv_index": rw_h["uv_index"],
            })
            df_ra = pd.DataFrame({
                "timestamp": ra_h["time"],
                "aqi": ra_h["us_aqi"],
                "uv_index_aq": ra_h["uv_index"],
            })
            df_recent = pd.merge(df_rw, df_ra, on="timestamp", how="outer")
            df_recent["uv_index"] = df_recent["uv_index"].combine_first(df_recent["uv_index_aq"])
            df_recent = df_recent.drop(columns=["uv_index_aq"])
            df_recent = df_recent[df_recent["timestamp"] <= now_hour_str]
            df = df.set_index("timestamp").combine_first(df_recent.set_index("timestamp")).reset_index()
        except Exception:
            pass

        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True).dt.floor("h")
        df = df[df["timestamp"] <= datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)]
        df["city"] = city
        return df.sort_values("timestamp").reset_index(drop=True)
    except Exception as e:
        print(f"[Open-Meteo History Error] {e}")
        return None

def fetch_raw_openweather(
    city: str = "New York",
    api_key: Optional[str] = None,
    sync_cloud: bool = True,
) -> Dict[str, Any]:
    """Fetches fresh OpenWeather data (staleness-checked), falls back to Open-Meteo Live, then simulation."""
    import time
    api_key = api_key or get_secret("OPENWEATHER_API_KEY")
    ow_err: Optional[str] = None
    if api_key:
        t0 = time.time()
        try:
            import requests
            url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
            res = requests.get(url, timeout=8)
            if res.status_code != 200:
                raise RuntimeError(f"OpenWeather HTTP {res.status_code}")
            d = res.json()
            obs_utc = _parse_openweather_timestamp_utc(d)
            if obs_utc is not None:
                age_hours = (datetime.now(timezone.utc) - obs_utc).total_seconds() / 3600.0
                if age_hours > MAX_SENSOR_STALE_HOURS or age_hours < -0.5:
                    raise RuntimeError(f"Stale OpenWeather reading ({age_hours:.1f}h old)")
            temp_val = float(d["main"]["temp"])
            if not math.isfinite(temp_val):
                raise ValueError("Non-finite OpenWeather temperature")
            om_live = fetch_open_meteo_live(city, sync_cloud=sync_cloud)
            ny_hour = datetime.now(ZoneInfo("America/New_York")).hour
            live_uv = om_live["uv_index"] if om_live else max(0.0, round(8.0 * max(0.0, math.sin((ny_hour - 6) * math.pi / 12)), 1))
            return {
                "source": "OpenWeather_Live",
                "temperature": temp_val,
                "humidity": float(d["main"]["humidity"]),
                "wind_speed": float(d["wind"]["speed"]),
                "wind_deg": float(d["wind"].get("deg", 230.0)),
                "precipitation": float(d.get("rain", {}).get("1h", 0.0)),
                "uv_index": float(live_uv),
                "open_meteo_aqi": float(om_live["aqi"]) if om_live and "aqi" in om_live else None,
                "timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).isoformat(),
            }
        except Exception as e:
            ow_err = sanitize_error(e)
            log_agent_call(
                "OpenWeatherAPI",
                f"Fetch live weather for {city}",
                "Fallback to Open-Meteo / Simulation",
                time.time() - t0,
                status="FAILED_FALLBACK",
                error=ow_err,
                sync_cloud=sync_cloud,
            )

    # Fallback to keyless Open-Meteo live API
    live_open_meteo = fetch_open_meteo_live(city, sync_cloud=sync_cloud)
    if live_open_meteo:
        if ow_err:
            live_open_meteo["fallback_reason"] = ow_err
        return live_open_meteo

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    hour = now.astimezone(ZoneInfo("America/New_York")).hour
    temp = 12.0 + 5.0 * math.sin((hour - 9) * math.pi / 12) + random.uniform(-0.8, 0.8)
    hum = max(35.0, min(90.0, 70.0 - (temp - 24.0) * 2.5 + random.uniform(-2, 2)))
    wind_spd = round(random.gauss(5.2, 1.2), 1)
    wind_deg = round(random.uniform(210, 270), 1) # Southwest sea breeze
    precip = round(random.expovariate(1.0) if random.random() < 0.05 else 0.0, 2)
    uv_val = max(0.0, round(9.0 * max(0.0, math.sin((hour - 6) * math.pi / 12)) + random.uniform(-0.3, 0.3), 1))

    out_sim: Dict[str, Any] = {
        "source": "OpenWeather_Simulated",
        "temperature": round(temp, 2),
        "humidity": round(hum, 1),
        "wind_speed": max(1.0, wind_spd),
        "wind_deg": wind_deg,
        "precipitation": precip,
        "uv_index": uv_val,
        "timestamp": now.isoformat(),
    }
    if ow_err:
        out_sim["fallback_reason"] = ow_err
    return out_sim


def fetch_raw_aqicn(
    city: str = "New York",
    api_token: Optional[str] = None,
    sync_cloud: bool = True,
) -> Dict[str, Any]:
    """Fetches real AQICN pollutant data with sensor timestamp staleness rejection (`>3h`), falling back to Open-Meteo."""
    import time
    api_token = api_token or get_secret("AQICN_API_TOKEN")
    aq_err: Optional[str] = None
    if api_token:
        t0 = time.time()
        try:
            import requests
            url = f"https://api.waqi.info/feed/{city}/?token={api_token}"
            res = requests.get(url, timeout=8)
            if res.status_code != 200:
                raise RuntimeError(f"AQICN HTTP {res.status_code}")
            payload = res.json()
            if payload.get("status") != "ok" or not isinstance(payload.get("data"), dict):
                raise RuntimeError(f"AQICN error status={payload.get('status')}")
            data = payload["data"]
            raw_aqi = data.get("aqi")
            if raw_aqi in (None, "-", ""):
                raise ValueError("AQICN sensor reading unavailable ('-')")
            aqi_val = float(raw_aqi)
            if not math.isfinite(aqi_val) or aqi_val <= 0.0 or aqi_val > 500.0:
                raise ValueError(f"Out-of-range AQICN AQI value: {raw_aqi}")

            obs_utc = _parse_aqicn_timestamp_utc(data)
            age_min: Optional[float] = None
            if obs_utc is not None:
                age_hours = (datetime.now(timezone.utc) - obs_utc).total_seconds() / 3600.0
                age_min = round(age_hours * 60.0, 1)
                if age_hours > MAX_SENSOR_STALE_HOURS or age_hours < -0.5:
                    raise RuntimeError(
                        f"Stale AQICN reading ({age_hours:.1f}h old, station_time={obs_utc.isoformat()})"
                    )
            out_live: Dict[str, Any] = {
                "source": "AQICN_Live",
                "aqi": aqi_val,
                "timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).isoformat(),
            }
            if obs_utc is not None:
                out_live["station_time_utc"] = obs_utc.isoformat()
                out_live["age_minutes"] = age_min
            station_name = (data.get("city") or {}).get("name")
            if station_name:
                out_live["station_name"] = str(station_name)
            return out_live
        except Exception as e:
            aq_err = sanitize_error(e)
            log_agent_call(
                "AQICNAPI",
                f"Fetch live AQI for {city}",
                "Fallback to Open-Meteo / Simulation",
                time.time() - t0,
                status="FAILED_FALLBACK",
                error=aq_err,
                sync_cloud=sync_cloud,
            )

    om_live = fetch_open_meteo_live(city, sync_cloud=sync_cloud)
    if om_live and "aqi" in om_live:
        out_om: Dict[str, Any] = {
            "source": "Open-Meteo_Live",
            "aqi": float(om_live["aqi"]),
            "timestamp": om_live["timestamp"],
        }
        if aq_err:
            out_om["fallback_reason"] = aq_err
        return out_om

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    hour = now.astimezone(ZoneInfo("America/New_York")).hour
    base_aqi = 55.0 + 18.0 * math.sin((hour - 8) * math.pi / 8) + random.gauss(0, 6)
    out_sim: Dict[str, Any] = {
        "source": "AQICN_Simulated",
        "aqi": max(30.0, min(350.0, round(base_aqi, 1))),
        "timestamp": now.isoformat(),
    }
    if aq_err:
        out_sim["fallback_reason"] = aq_err
    return out_sim

def _write_observability_record(
    log_type: str, file_path: str, record: Dict[str, Any], sync_cloud: bool = True
) -> None:
    """Thread-safe local JSONL append paired with optional Hopsworks observability sync."""
    with _LOG_FILE_LOCK:
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    if sync_cloud:
        sync_log_to_hopsworks(log_type, record)


def log_forecast_ledger(city: str, forecast_dict: Dict[str, float]) -> None:
    """Logs model forecasts to the Forecast Ledger in PKT."""
    record = {
        "timestamp": get_pkt_now().isoformat(),
        "city": city,
        "horizon": "24h",
        "predictions": forecast_dict
    }
    _write_observability_record("forecast_ledger", FORECAST_LEDGER_FILE, record)


def log_agent_call(
    agent_name: str,
    prompt: str,
    response: str,
    latency_sec: float,
    status: str = "SUCCESS",
    error: Optional[str] = None,
    sync_cloud: bool = True,
) -> None:
    """Logs API and agent calls; failed calls are also recorded in failure_log.jsonl."""
    record = {
        "timestamp": get_pkt_now().isoformat(),
        "agent": agent_name,
        "prompt": prompt[:150],
        "response": response[:200],
        "latency_sec": round(latency_sec, 3),
        "status": status
    }
    if error:
        record["error"] = sanitize_error(error)
    _write_observability_record("agent_call_log", AGENT_CALL_LOG_FILE, record, sync_cloud=sync_cloud)
    if status != "SUCCESS":
        _write_observability_record("failure_log", FAILURE_LOG_FILE, record, sync_cloud=sync_cloud)


def log_drift_event(metric: str, drift_type: str, score: float, threshold: float, action: str, sync_cloud: bool = True) -> None:
    """Logs data drift, model drift, or ingestion source/quality outages in PKT."""
    record = {
        "timestamp": get_pkt_now().isoformat(),
        "metric": metric,
        "drift_type": drift_type,
        "score": round(score, 4),
        "threshold": threshold,
        "action": action
    }
    _write_observability_record("drift_log", DRIFT_LOG_FILE, record, sync_cloud=sync_cloud)


def log_source_provenance(
    hour_utc: str,
    city: str,
    weather_source: str,
    aqi_source: str,
    uv_source: str,
    backup_used: bool,
    anomaly_flags_count: int = 0,
    missing_hours_detected: int = 0,
    aqicn_age_minutes: Optional[float] = None,
    fallback_reason: Optional[str] = None,
    sync_cloud: bool = True,
) -> None:
    """Logs per-hour data provenance, backup-source usage flags, sensor freshness, and anomaly counts."""
    record: Dict[str, Any] = {
        "timestamp": get_pkt_now().isoformat(),
        "hour_utc": hour_utc,
        "city": city,
        "weather_source": weather_source,
        "aqi_source": aqi_source,
        "uv_source": uv_source,
        "backup_used": bool(backup_used),
        "anomaly_flags_count": int(anomaly_flags_count),
        "missing_hours_detected": int(missing_hours_detected),
    }
    if aqicn_age_minutes is not None:
        record["aqicn_age_minutes"] = round(float(aqicn_age_minutes), 1)
    if fallback_reason:
        record["fallback_reason"] = sanitize_error(fallback_reason)
    _write_observability_record("source_provenance", SOURCE_PROVENANCE_FILE, record, sync_cloud=sync_cloud)

def read_ledger_records(file_path: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Reads latest JSONL records from local audit log."""
    if not os.path.exists(file_path):
        return []
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line.strip()))
                except Exception:
                    continue
    return records[-limit:]


def read_hopsworks_logs(log_type: str, limit: int = 20, ttl_sec: int = 300) -> List[Dict[str, Any]]:
    """Reads recent observability logs from Hopsworks agent_observability_logs with short caching."""
    import time
    if not get_secret("HOPSWORKS_API_KEY"):
        return []
    now = time.time()
    with _HOPSWORKS_LOG_LOCK:
        if now - _HOPSWORKS_LOG_CACHE["timestamp"] > ttl_sec:
            try:
                project = get_hopsworks_project()
                if project:
                    fs = project.get_feature_store()
                    fg = fs.get_feature_group(name="agent_observability_logs", version=1)
                    df_logs = safe_fg_read(fg, timeout_sec=10.0)
                    parsed = []
                    if df_logs is not None and not df_logs.empty:
                        for _, r in df_logs.iterrows():
                            try:
                                payload = json.loads(r["payload"]) if isinstance(r["payload"], str) else {}
                                payload["_log_type"] = str(r.get("log_type", ""))
                                parsed.append(payload)
                            except Exception:
                                continue
                    _HOPSWORKS_LOG_CACHE["records"] = parsed
                _HOPSWORKS_LOG_CACHE["timestamp"] = now
            except Exception:
                _HOPSWORKS_LOG_CACHE["timestamp"] = now  # avoid repeated slow failures
        cached = [dict(r) for r in _HOPSWORKS_LOG_CACHE["records"] if r.get("_log_type") == log_type]
    for item in cached:
        item.pop("_log_type", None)
    cached.sort(key=lambda x: str(x.get("timestamp", "")))
    return cached[-limit:]


def read_merged_ledger_records(log_type: str, file_path: str, limit: int = 10, include_cloud: bool = True) -> List[Dict[str, Any]]:
    """Merges local JSONL logs and cloud Hopsworks logs cleanly, deduplicated by timestamp."""
    local_recs = read_ledger_records(file_path, limit=limit * 2)
    cloud_recs = read_hopsworks_logs(log_type, limit=limit * 2) if include_cloud else []
    merged: Dict[str, Dict[str, Any]] = {}
    for rec in cloud_recs + local_recs:
        key = f"{rec.get('timestamp', '')}|{rec.get('agent', rec.get('metric', rec.get('city', '')))}"
        merged[key] = rec
    ordered = sorted(merged.values(), key=lambda r: str(r.get("timestamp", "")))
    return ordered[-limit:]


def _download_latest_hw_joblib(mr, model_name: str, dest_path: str) -> bool:
    """Downloads the latest version of a Hopsworks Model Registry artifact atomically to dest_path."""
    models = mr.get_models(model_name)
    if not models:
        return False
    latest = max(models, key=lambda m: getattr(m, "version", 0))
    dl_dir = latest.download()
    for root, _, files in os.walk(dl_dir):
        for fname in files:
            if fname.endswith(".joblib"):
                _atomic_copy(os.path.join(root, fname), dest_path)
                return True
    return False


def sync_champions_from_hopsworks(
    model_dir: str,
    report_file: str,
    target_metrics: List[str],
    city: str,
    timeout_sec: float = 45.0,
    overwrite: bool = False,
) -> bool:
    """Downloads registered champion models and training_report.joblib from Hopsworks within a hard timeout."""
    import concurrent.futures

    def _run_sync() -> bool:
        project = get_hopsworks_project()
        if not project:
            return False
        import joblib
        mr = project.get_model_registry()
        if overwrite or not os.path.exists(report_file):
            if not _download_latest_hw_joblib(mr, "agentweather_training_report", report_file):
                return False
        meta = joblib.load(report_file)
        trained_city = next(iter(meta.values()), {}).get("city")
        if trained_city and trained_city != city:
            return False

        to_fetch = [
            (m, os.path.join(model_dir, f"{m}_champion.joblib"))
            for m in target_metrics
            if overwrite or not os.path.exists(os.path.join(model_dir, f"{m}_champion.joblib"))
        ]
        if not to_fetch:
            return True
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(to_fetch))) as pool:
            futs = [pool.submit(_download_latest_hw_joblib, mr, f"agentweather_{m}_champion", dest) for m, dest in to_fetch]
            return all(bool(f.result()) for f in futs)

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = ex.submit(_run_sync)
    try:
        return bool(future.result(timeout=timeout_sec))
    except Exception:
        return False
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def trigger_background_mr_sync(model_dir: str, report_file: str, target_metrics: List[str], city: str) -> None:
    """Starts a single non-blocking Hopsworks MR refresh per process so web visitors never wait on cold boot."""
    global _HW_MR_SYNC_STARTED
    if not get_secret("HOPSWORKS_API_KEY"):
        return
    with _THREADS_LOCK:
        if _HW_MR_SYNC_STARTED:
            return
        _HW_MR_SYNC_STARTED = True
    t = threading.Thread(
        target=sync_champions_from_hopsworks,
        kwargs={
            "model_dir": model_dir,
            "report_file": report_file,
            "target_metrics": target_metrics,
            "city": city,
            "timeout_sec": 60.0,
            "overwrite": True,
        },
        daemon=True,
    )
    t.start()


def safe_joblib_load(path: str):
    """Loads joblib artifacts with cross-version scikit-learn `_loss` module compatibility."""
    import sys
    import joblib
    if "_loss" not in sys.modules:
        try:
            import sklearn._loss._loss as _sk_loss
            sys.modules.setdefault("_loss", _sk_loss)
        except Exception:
            pass
    return joblib.load(path)
