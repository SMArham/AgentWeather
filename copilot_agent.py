"""
Grounded Tool-Calling Weather & MLOps Copilot for AgentWeather (New York).
Combines LangChain @tool bindings, explicit tool_calls -> ToolMessage execution loops,
bounded conversation history, and deterministic offline/fallback grounding over
live forecasts, family-native SHAP attributions, 4-family benchmarks, and drift logs.
"""
import os
import re
import json
import time
import contextvars
import joblib
import pandas as pd
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
import importlib
from explainability import compute_shap_full_bundle
from eda import get_eda_dataset, compute_monthly_seasonality, compute_summary_statistics
import utils as _utils
from utils import (
    CACHE_DIR,
    FORECAST_LEDGER_FILE,
    FAILURE_LOG_FILE,
    TARGET_CITY,
    get_pkt_now,
    hydrate_cache_from_bootstrap,
    log_agent_call,
    read_ledger_records,
    sanitize_error,
)

VALID_METRICS = ("temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation")
_COPILOT_CTX: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar("_COPILOT_CTX", default=None)


def _get_ctx() -> Dict[str, Any]:
    """Returns isolated per-request context state without cross-visitor mutation."""
    return _COPILOT_CTX.get() or {}


def _sanitize_user_text(raw: Any, max_len: int = 400) -> str:
    """Strips HTML tags/angle brackets and normalizes whitespace safely."""
    cleaned = re.sub(r"<[^>]+>", " ", str(raw or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).replace("<", "&lt;").replace(">", "&gt;").strip()
    return cleaned[:max_len]


@tool
def get_live_forecast_tool() -> str:
    """Returns New York's current 24h-ahead forecasts (exact units), +/-RMSE uncertainty, and active hazard alerts."""
    hydrate_cache_from_bootstrap(include_models=True)
    ctx = _get_ctx()
    forecast = ctx.get("forecast", {})
    if not forecast:
        ledgers = read_ledger_records(FORECAST_LEDGER_FILE, limit=1)
        forecast = ledgers[-1].get("predictions", {}) if ledgers else {}
    uncertainty = ctx.get("forecast_uncertainty", {})
    alerts = ctx.get("alerts", [])
    payload = {
        "city": ctx.get("city", TARGET_CITY),
        "timestamp_pkt": ctx.get("timestamp", get_pkt_now().isoformat()),
        "units": {
            "temperature": "C",
            "humidity": "%",
            "aqi": "US AQI",
            "uv_index": "UV Index",
            "wind_speed": "m/s",
            "wind_deg": "degrees",
            "precipitation": "mm",
            "rain_probability": "%",
        },
        "forecast_24h": forecast,
        "uncertainty_rmse": uncertainty,
        "active_alerts_count": len(alerts),
        "active_alerts": alerts[:4],
    }
    return json.dumps(payload)


@tool
def get_shap_explainability_tool(metric: str = "temperature") -> str:
    """Returns E[f(x)] baseline, f(x) prediction, and top 5 signed local SHAP feature drivers for one metric."""
    clean_metric = metric.strip().lower()
    if clean_metric not in VALID_METRICS:
        return json.dumps({"error": f"Unknown metric '{metric}'. Choose one of {VALID_METRICS}."})
    bundle = compute_shap_full_bundle(clean_metric, sample_size=40)
    if not bundle:
        return json.dumps({"error": f"SHAP bundle unavailable for {clean_metric}."})
    wf = bundle["waterfall"]
    top_local = bundle["local_df"].head(5).to_dict(orient="records")
    return json.dumps({
        "metric": clean_metric,
        "baseline_expected_value": wf["base_value"],
        "predicted_value": wf["prediction"],
        "top_global_driver": bundle["dependence_feature"],
        "top_5_local_drivers": top_local,
    })


@tool
def get_model_tournament_tool(metric: str = "all") -> str:
    """Returns Champion vs 24h Naive Baseline validation & out-of-sample test scores for one metric or all metrics."""
    hydrate_cache_from_bootstrap(include_models=True)
    report_path = os.path.join(CACHE_DIR, "training_report.joblib")
    if not os.path.exists(report_path):
        return json.dumps({"error": "training_report.joblib not found."})
    report = joblib.load(report_path)
    clean_m = metric.strip().lower()
    targets = VALID_METRICS if clean_m in ("all", "") else ([clean_m] if clean_m in report else [])
    if not targets:
        return json.dumps({"error": f"Metric '{metric}' not found in report."})
    summary = {}
    for m in targets:
        d = report[m]
        summary[m] = {
            "champion_model": d["champion_model"],
            "val_rmse": d["champion_scores"]["rmse"],
            "naive_val_rmse": d["naive_baseline_scores"]["rmse"],
            "val_r2": d["champion_scores"]["r2"],
            "test_rmse": d.get("test_scores", {}).get("rmse"),
            "test_r2": d.get("test_scores", {}).get("r2"),
            "improvement_vs_naive_pct": d["improvement_pct"],
            "test_p_value": d.get("test_p_value"),
            "cal_68_pct": d.get("cal_68_pct"),
            "cal_95_pct": d.get("cal_95_pct"),
            "excluded_imputed_targets": d.get("excluded_imputed_targets", 0),
        }
    return json.dumps(summary)


@tool
def query_telemetry_and_drift_tool(hours: int = 48) -> str:
    """Retrieves real historical telemetry statistics over the last `hours` plus live KS/Model drift and failure status."""
    hydrate_cache_from_bootstrap(include_models=False)
    window = max(1, min(720, int(hours)))
    csv_path = os.path.join(CACHE_DIR, "feature_store_cache.csv")
    stats = {}
    total_rows = 0
    imputed_count = 0
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        total_rows = len(df)
        imputed_count = int(df["is_imputed"].sum()) if "is_imputed" in df.columns else 0
        tail = df.tail(window)
        for col in ("temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"):
            if col in tail.columns:
                stats[col] = {
                    "min": round(float(tail[col].min()), 2),
                    "mean": round(float(tail[col].mean()), 2),
                    "max": round(float(tail[col].max()), 2),
                }
    ctx = _get_ctx()
    failures = read_ledger_records(FAILURE_LOG_FILE, limit=5)
    return json.dumps({
        "window_hours": window,
        "dataset_total_rows": total_rows,
        "imputed_rows_total": imputed_count,
        "telemetry_stats": stats,
        "data_drift_ks": ctx.get("data_drift_score"),
        "data_drift_pvalue": ctx.get("data_drift_pvalue"),
        "worst_drift_metric": ctx.get("worst_drift_metric"),
        "model_drift_ratio": ctx.get("model_drift_score"),
        "drift_detected": ctx.get("drift_detected"),
        "schema_verified": ctx.get("schema_verified", True),
        "recent_failures_logged": len(failures),
    })


@tool
def get_seasonal_summary_tool(metric: str = "all") -> str:
    """Returns 12-month seasonal averages and 2-year summary statistics for New York metrics."""
    hydrate_cache_from_bootstrap(include_models=False)
    try:
        df = get_eda_dataset()
        monthly = compute_monthly_seasonality(df)
        stats = compute_summary_statistics(df)
        clean_metric = str(metric or "all").strip().lower()
        if clean_metric != "all" and clean_metric in monthly.columns:
            monthly = monthly[[clean_metric]]
            stats = stats.loc[[clean_metric]] if clean_metric in stats.index else stats
        month_rows = [{"month": int(idx), **row.to_dict()} for idx, row in monthly.iterrows()]
        return json.dumps({
            "monthly_averages": month_rows,
            "summary_stats": stats.to_dict(orient="index"),
        })
    except Exception as e:
        return json.dumps({"error": sanitize_error(e)})


COPILOT_TOOLS = [
    get_live_forecast_tool,
    get_shap_explainability_tool,
    get_model_tournament_tool,
    query_telemetry_and_drift_tool,
    get_seasonal_summary_tool,
]
_TOOL_MAP = {t.name: t for t in COPILOT_TOOLS}

_SYSTEM_PROMPT = (
    "You are AgentWeather Copilot for New York weather, AQI, SHAP explainability, and MLOps telemetry. "
    "Always call tools to fetch exact numbers before answering questions about forecasts, SHAP drivers, "
    "model benchmarks, historical trends, or drift. Keep units exact (°C, US AQI, %, m/s, mm, UV Index) "
    "and answer concisely in 3-5 clear bullet points or short sentences without HTML tags."
)


def _deterministic_copilot_reply(question: str) -> Dict[str, Any]:
    """Safe zero-LLM grounded fallback using direct tool retrieval when Groq API is unavailable."""
    q = question.lower()
    tools_used = ["get_live_forecast_tool"]
    fc = json.loads(get_live_forecast_tool.invoke({})).get("forecast_24h", {})
    parts = [
        f"**24h Forecast ({TARGET_CITY}):** Temp `{fc.get('temperature', '-')} °C`, "
        f"AQI `{fc.get('aqi', '-')}` (`{fc.get('humidity', '-')}%` humidity), "
        f"Wind `{fc.get('wind_speed', '-')} m/s`, UV `{fc.get('uv_index', '-')}`, "
        f"Precip `{fc.get('precipitation', '-')} mm` ({fc.get('rain_probability', '-')}% rain chance)."
    ]
    matched_extra = False
    if any(k in q for k in ("shap", "why", "driver", "explain")):
        metric = next((m for m in VALID_METRICS if m in q), "temperature")
        tools_used.append("get_shap_explainability_tool")
        sh = json.loads(get_shap_explainability_tool.invoke({"metric": metric}))
        drivers = ", ".join(f"{d['Feature']} ({d['SHAP Contribution']:+.2f})" for d in sh.get("top_5_local_drivers", [])[:3])
        parts.append(f"**Top SHAP Drivers ({metric.upper()}):** E[f(x)] `{sh.get('baseline_expected_value')}` ➔ f(x) `{sh.get('predicted_value')}` | {drivers}")
        matched_extra = True
    if any(k in q for k in ("model", "rmse", "champion", "naive", "benchmark")):
        tools_used.append("get_model_tournament_tool")
        mt = json.loads(get_model_tournament_tool.invoke({"metric": "all"}))
        top_lines = "; ".join(f"{m.upper()}: {v['champion_model']} (Val RMSE {v['val_rmse']} vs Naive {v['naive_val_rmse']})" for m, v in list(mt.items())[:6])
        parts.append(f"**Model Benchmarks:** {top_lines}")
        matched_extra = True
    if any(k in q for k in ("monthly", "season", "summary", "climate", "annual")):
        tools_used.append("get_seasonal_summary_tool")
        sq = json.loads(get_seasonal_summary_tool.invoke({"metric": "all"}))
        rows = sq.get("monthly_averages", [])
        parts.append(
            f"**Monthly Seasonal Summary ({len(rows)} months):** "
            + "; ".join(f"M{r['month']}: {r.get('temperature', '-')}°C, AQI {r.get('aqi', '-')}" for r in rows[:4])
        )
        matched_extra = True
    if not matched_extra or any(k in q for k in ("drift", "telemetry", "history", "48", "hour")):
        tools_used.append("query_telemetry_and_drift_tool")
        td = json.loads(query_telemetry_and_drift_tool.invoke({"hours": 48}))
        parts.append(
            f"**Telemetry & Drift:** {td.get('dataset_total_rows')} hourly rows | "
            f"KS Drift `{td.get('data_drift_ks')}` | Model Residual Ratio `{td.get('model_drift_ratio')}`."
        )
    return {"answer": "\n\n".join(parts), "tools_used": tools_used, "used_llm": False}


def ask_agentweather_copilot(
    question: str,
    state: Optional[Dict[str, Any]] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    skip_llm: bool = False,
) -> Dict[str, Any]:
    """
    Runs a bounded LangChain tool-calling loop with conversation memory (`HumanMessage` / `AIMessage` / `ToolMessage`).
    Returns dict with `answer`, `tools_used`, `used_llm`, and `latency_sec`.
    """
    clean_q = _sanitize_user_text(question, max_len=400)
    if not clean_q:
        return {"answer": "Please enter a question about New York forecasts, SHAP drivers, models, or drift.", "tools_used": [], "used_llm": False, "latency_sec": 0.0}

    ctx_snapshot = dict(state) if state else {}
    ctx_token = _COPILOT_CTX.set(ctx_snapshot)
    t0 = time.time()
    try:
        if not hasattr(_utils, "get_groq_llm"):
            importlib.reload(_utils)
        llm = None if skip_llm else _utils.get_groq_llm(temperature=0.2, max_tokens=700, timeout=15)
        if llm is None:
            out = _deterministic_copilot_reply(clean_q)
            out["latency_sec"] = round(time.time() - t0, 3)
            log_agent_call("WeatherCopilotAgent", clean_q, out["answer"], out["latency_sec"], status="SUCCESS")
            return out

        messages: List[Any] = [SystemMessage(content=_SYSTEM_PROMPT)]
        for turn in (chat_history or [])[-6:]:
            role = turn.get("role", "user")
            content = _sanitize_user_text(turn.get("content", ""), max_len=600)
            if not content:
                continue
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=clean_q))

        tools_used: List[str] = []
        try:
            llm_with_tools = llm.bind_tools(COPILOT_TOOLS)
            for _ in range(3):
                resp = llm_with_tools.invoke(messages)
                messages.append(resp)
                if not getattr(resp, "tool_calls", None):
                    answer = str(resp.content or "").replace("<", "&lt;").replace(">", "&gt;").strip()
                    if not answer:
                        raise ValueError("Empty copilot response")
                    latency = round(time.time() - t0, 3)
                    log_agent_call("WeatherCopilotAgent", clean_q, answer, latency, status="SUCCESS")
                    return {"answer": answer, "tools_used": tools_used, "used_llm": True, "latency_sec": latency}

                for tc in (resp.tool_calls or [])[:4]:
                    t_name = tc.get("name", "") if isinstance(tc, dict) else ""
                    raw_args = tc.get("args", {}) if isinstance(tc, dict) else {}
                    t_args = raw_args if isinstance(raw_args, dict) else {}
                    t_id = tc.get("id", t_name) if isinstance(tc, dict) else t_name
                    fn = _TOOL_MAP.get(t_name)
                    if fn:
                        try:
                            tool_result = fn.invoke(t_args)
                        except Exception as tool_err:
                            tool_result = json.dumps({"error": sanitize_error(tool_err)})
                    else:
                        tool_result = json.dumps({"error": f"Unknown tool {t_name}"})
                    if t_name and t_name not in tools_used:
                        tools_used.append(t_name)
                    messages.append(ToolMessage(content=str(tool_result), tool_call_id=t_id))

            final_resp = llm.invoke(messages)
            answer = str(final_resp.content or "").replace("<", "&lt;").replace(">", "&gt;").strip()
            if not answer:
                raise ValueError("Empty final copilot response")
            latency = round(time.time() - t0, 3)
            log_agent_call("WeatherCopilotAgent", clean_q, answer, latency, status="SUCCESS")
            return {"answer": answer, "tools_used": tools_used, "used_llm": True, "latency_sec": latency}
        except Exception as e:
            out = _deterministic_copilot_reply(clean_q)
            out["latency_sec"] = round(time.time() - t0, 3)
            log_agent_call("WeatherCopilotAgent", clean_q, out["answer"], out["latency_sec"], status="FAILED_FALLBACK", error=sanitize_error(e))
            return out
    finally:
        _COPILOT_CTX.reset(ctx_token)
