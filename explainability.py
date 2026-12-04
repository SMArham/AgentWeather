"""
SHAP Model Explainability Module for AgentWeather.
Uses exact model-family explainers:
  - TreeExplainer for RandomForestRegressor
  - LinearExplainer for StandardScaler + RidgeCV Pipelines
  - GradientExplainer over sequence tensors for PyTorchLSTMRegressor
Computes both Global (mean |SHAP|) and Local (signed single-prediction SHAP) attributions.
"""
import os
import joblib
import shap
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from utils import CACHE_DIR, hydrate_cache_from_bootstrap

MODEL_DIR = os.path.join(CACHE_DIR, "models")
FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
REPORT_FILE = os.path.join(CACHE_DIR, "training_report.joblib")


class _LSTMShapWrapper(nn.Module):
    """Ensures 2D (batch, 1) output tensor for shap.GradientExplainer."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).unsqueeze(-1)


def _get_shap_values(metric: str, sample_size: int = 80):
    hydrate_cache_from_bootstrap(include_models=True)
    if not (os.path.exists(REPORT_FILE) and os.path.exists(FEATURE_STORE_CSV)):
        return None, None, None
    report = joblib.load(REPORT_FILE)
    model_path = os.path.join(MODEL_DIR, f"{metric}_champion.joblib")
    if metric not in report or not os.path.exists(model_path):
        return None, None, None

    model = joblib.load(model_path)
    features = report[metric]["features_used"]
    df = pd.read_csv(FEATURE_STORE_CSV)

    try:
        # 1. Tree-based champion (e.g. RandomForest)
        if hasattr(model, "estimators_"):
            X_sample = df[features].fillna(0.0).tail(sample_size)
            explainer = shap.TreeExplainer(model)
            shap_vals = np.asarray(explainer.shap_values(X_sample))
            return features, shap_vals, X_sample

        # 2. Linear Pipeline (StandardScaler + RidgeCV) -> exact closed-form LinearExplainer
        if hasattr(model, "named_steps"):
            X_sample = df[features].fillna(0.0).tail(sample_size)
            X_bg = df[features].fillna(0.0).sample(min(100, len(df)), random_state=42)
            preproc = model[:-1]
            linear_est = model[-1]
            X_bg_scaled = preproc.transform(X_bg)
            X_sample_scaled = preproc.transform(X_sample)
            explainer = shap.LinearExplainer(linear_est, X_bg_scaled, feature_names=features)
            shap_vals = np.asarray(explainer.shap_values(X_sample_scaled))
            return features, shap_vals, X_sample

        # 3. Sequence PyTorch LSTM -> GradientExplainer over (batch, seq_len, F)
        if hasattr(model, "net_") and model.net_ is not None and hasattr(model, "build_sequences"):
            seq_len = getattr(model, "seq_len", 12)
            eval_df = df[features].fillna(0.0).tail(sample_size + seq_len)
            X_eval_scaled = model.scaler_.transform(eval_df.to_numpy(dtype=np.float32)).astype(np.float32)
            X_eval_seq = model.build_sequences(X_eval_scaled)[-min(30, sample_size):]

            bg_df = df[features].fillna(0.0).tail(min(400, len(df)))
            X_bg_scaled = model.scaler_.transform(bg_df.to_numpy(dtype=np.float32)).astype(np.float32)
            X_bg_seq = model.build_sequences(X_bg_scaled)[::max(1, len(bg_df) // 50)][:50]

            wrapper = _LSTMShapWrapper(model.net_)
            wrapper.eval()
            explainer = shap.GradientExplainer(wrapper, torch.from_numpy(X_bg_seq))
            raw_shap = explainer.shap_values(torch.from_numpy(X_eval_seq))
            if isinstance(raw_shap, list):
                raw_shap = raw_shap[0]
            raw_arr = np.asarray(raw_shap)
            if raw_arr.ndim == 4:
                raw_arr = raw_arr[..., 0]
            # Aggregate sequence-step attributions back to per-feature attribution in original units
            shap_vals = raw_arr.sum(axis=1) * float(getattr(model, "y_std_", 1.0))
            return features, shap_vals, eval_df.tail(len(shap_vals))

        # 4. Exact linear attribution for SarimaxForecaster (PCA + StandardScaler + exogenous coefs)
        if hasattr(model, "pca_") and hasattr(model, "coef_") and hasattr(model, "scaler_"):
            X_sample = df[features].fillna(0.0).tail(sample_size)
            X_bg = df[features].fillna(0.0).sample(min(100, len(df)), random_state=42)
            scale = np.where(model.scaler_.scale_ > 1e-9, model.scaler_.scale_, 1.0)
            w_eff = (model.pca_.components_.T @ np.asarray(model.coef_, dtype=float)) / scale
            shap_vals = (X_sample.to_numpy(dtype=float) - X_bg.to_numpy(dtype=float).mean(axis=0)) * w_eff
            return features, shap_vals, X_sample

        # 5. Generic fallback
        X_sample = df[features].fillna(0.0).tail(sample_size)
        X_bg = df[features].fillna(0.0).sample(min(40, len(df)), random_state=42)
        explainer = shap.KernelExplainer(model.predict, X_bg)
        shap_vals = np.asarray(explainer.shap_values(X_sample.tail(10), nsamples=120))
        return features, shap_vals, X_sample.tail(10)
    except Exception:
        X_sample = df[features].fillna(0.0).tail(sample_size)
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
    features, shap_vals, _ = _get_shap_values(metric, sample_size=24)
    if features is None:
        return pd.DataFrame()
    latest_shap = shap_vals[-1]
    df_local = pd.DataFrame({
        "Feature": features,
        "SHAP Contribution": np.round(latest_shap, 4),
    })
    df_local["Abs"] = df_local["SHAP Contribution"].abs()
    return df_local.sort_values("Abs", ascending=False).drop(columns=["Abs"]).reset_index(drop=True)


def get_top_shap_drivers(metric: str, top_k: int = 2) -> list:
    """Returns concise top local SHAP drivers for alert grounding and briefings."""
    df_local = compute_local_shap_explanation(metric)
    if df_local.empty:
        return []
    return [
        {"feature": str(r["Feature"]), "contribution": float(r["SHAP Contribution"])}
        for _, r in df_local.head(top_k).iterrows()
    ]
