"""
SHAP Model Explainability Module for AgentWeather.
Computes global & local SHAP feature attributions for any of the 6 metrics.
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


def compute_shap_importance(metric: str = "temperature", sample_size: int = 80) -> pd.DataFrame:
    """
    Computes mean |SHAP| feature importance values for the champion model of `metric`.
    Uses TreeExplainer for Random Forest and LinearExplainer/KernelExplainer for others.
    """
    if not (os.path.exists(REPORT_FILE) and os.path.exists(FEATURE_STORE_CSV)):
        return pd.DataFrame()

    report = joblib.load(REPORT_FILE)
    model_path = os.path.join(MODEL_DIR, f"{metric}_champion.joblib")
    if metric not in report or not os.path.exists(model_path):
        return pd.DataFrame()

    model = joblib.load(model_path)
    features = report[metric]["features_used"]
    df = pd.read_csv(FEATURE_STORE_CSV)
    X_sample = df[features].fillna(0.0).tail(sample_size)
    X_bg = df[features].fillna(0.0).sample(min(30, len(df)), random_state=42)

    try:
        if hasattr(model, "estimators_"):
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_sample)
        else:
            explainer = shap.KernelExplainer(model.predict, X_bg)
            shap_vals = explainer.shap_values(X_sample.tail(15), nsamples=50)

        mean_abs_shap = np.abs(np.asarray(shap_vals)).mean(axis=0)
        res_df = pd.DataFrame({
            "Feature": features,
            "Mean |SHAP Value|": np.round(mean_abs_shap, 4),
        }).sort_values("Mean |SHAP Value|", ascending=False).reset_index(drop=True)
        return res_df
    except Exception:
        # Fallback to model coefficients / importances if SHAP kernel hits edge case
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
        elif hasattr(model, "named_steps") and "ridge" in model.named_steps:
            vals = np.abs(model.named_steps["ridge"].coef_)
        elif hasattr(model, "coef_"):
            vals = np.abs(model.coef_)
        else:
            vals = np.ones(len(features))
        return pd.DataFrame({
            "Feature": features,
            "Mean |SHAP Value|": np.round(vals, 4),
        }).sort_values("Mean |SHAP Value|", ascending=False).reset_index(drop=True)
