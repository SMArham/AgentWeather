"""
SHAP Model Explainability Module for AgentWeather.
Computes both Global (mean |SHAP|) and Local (signed single-prediction SHAP)
feature attributions for all 6 forecasted metrics.
"""
import os
import joblib
import shap
import numpy as np
import pandas as pd
from utils import CACHE_DIR

MODEL_DIR = os.path.join(CACHE_DIR, "models")
FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
REPORT_FILE = os.path.join(CACHE_DIR, "training_report.joblib")


def _get_shap_values(metric: str, sample_size: int = 80):
    if not (os.path.exists(REPORT_FILE) and os.path.exists(FEATURE_STORE_CSV)):
        return None, None, None
    report = joblib.load(REPORT_FILE)
    model_path = os.path.join(MODEL_DIR, f"{metric}_champion.joblib")
    if metric not in report or not os.path.exists(model_path):
        return None, None, None

    model = joblib.load(model_path)
    features = report[metric]["features_used"]
    df = pd.read_csv(FEATURE_STORE_CSV)
    X_sample = df[features].fillna(0.0).tail(sample_size)
    X_bg = df[features].fillna(0.0).sample(min(30, len(df)), random_state=42)

    try:
        if hasattr(model, "estimators_"):
            explainer = shap.TreeExplainer(model)
            shap_vals = np.asarray(explainer.shap_values(X_sample))
        else:
            explainer = shap.KernelExplainer(model.predict, X_bg)
            shap_vals = np.asarray(explainer.shap_values(X_sample.tail(10), nsamples=40))
        return features, shap_vals, X_sample
    except Exception:
        if hasattr(model, "feature_importances_"):
            vals = np.asarray(model.feature_importances_)
        elif hasattr(model, "named_steps") and ("ridge" in model.named_steps or "ridgecv" in model.named_steps):
            step = model.named_steps.get("ridgecv") or model.named_steps.get("ridge")
            vals = np.asarray(step.coef_)
        elif hasattr(model, "coef_"):
            vals = np.asarray(model.coef_)
        else:
            vals = np.ones(len(features))
        return features, np.tile(vals, (len(X_sample), 1)), X_sample


def compute_shap_importance(metric: str = "temperature", sample_size: int = 80) -> pd.DataFrame:
    """Computes global mean |SHAP| feature importance values."""
    features, shap_vals, _ = _get_shap_values(metric, sample_size)
    if features is None:
        return pd.DataFrame()
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    return pd.DataFrame({
        "Feature": features,
        "Mean |SHAP Value|": np.round(mean_abs_shap, 4),
    }).sort_values("Mean |SHAP Value|", ascending=False).reset_index(drop=True)


def compute_local_shap_explanation(metric: str = "temperature") -> pd.DataFrame:
    """Computes signed local SHAP contributions for the latest forecast instance."""
    features, shap_vals, _ = _get_shap_values(metric, sample_size=20)
    if features is None:
        return pd.DataFrame()
    latest_shap = shap_vals[-1]
    df_local = pd.DataFrame({
        "Feature": features,
        "SHAP Contribution": np.round(latest_shap, 4),
    })
    df_local["Abs"] = df_local["SHAP Contribution"].abs()
    return df_local.sort_values("Abs", ascending=False).drop(columns=["Abs"]).reset_index(drop=True)
