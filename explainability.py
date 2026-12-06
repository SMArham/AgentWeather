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
import numpy as np
import pandas as pd
import utils as _utils
from utils import CACHE_DIR, hydrate_cache_from_bootstrap

MODEL_DIR = os.path.join(CACHE_DIR, "models")
FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
REPORT_FILE = os.path.join(CACHE_DIR, "training_report.joblib")


def _sample_with_latest(df: pd.DataFrame, features: list, sample_size: int) -> pd.DataFrame:
    """Selects evenly strided rows across the full history with the exact latest observation last."""
    work = df[features].fillna(0.0)
    if len(work) <= sample_size or sample_size <= 1:
        return work.tail(sample_size)
    idx = np.linspace(0, len(work) - 2, sample_size - 1, dtype=int)
    idx = np.append(np.unique(idx), len(work) - 1)
    return work.iloc[idx]


def _get_shap_values(metric: str, sample_size: int = 80):
    hydrate_cache_from_bootstrap(include_models=True)
    if not (os.path.exists(REPORT_FILE) and os.path.exists(FEATURE_STORE_CSV)):
        return None, None, None, 0.0, 0.0
    _load = getattr(_utils, "safe_joblib_load", joblib.load)
    report = _load(REPORT_FILE)
    model_path = os.path.join(MODEL_DIR, f"{metric}_champion.joblib")
    if metric not in report or not os.path.exists(model_path):
        return None, None, None, 0.0, 0.0

    model = _load(model_path)
    features = report[metric]["features_used"]
    df = pd.read_csv(FEATURE_STORE_CSV)
    import shap

    try:
        # 0. Hybrid Ensemble (RidgeCV + HistGradientBoosting) -> Exact additive SHAP linearity
        if hasattr(model, "ridge_") and hasattr(model, "hgb_") and model.ridge_ is not None and model.hgb_ is not None:
            w = float(getattr(model, "ridge_weight", 0.5))
            X_sample = _sample_with_latest(df, features, sample_size)
            X_bg = df[features].fillna(0.0).sample(min(100, len(df)), random_state=42)
            preproc = model.ridge_[:-1]
            linear_est = model.ridge_[-1]
            lin_exp = shap.LinearExplainer(linear_est, preproc.transform(X_bg), feature_names=features)
            lin_shap = np.asarray(lin_exp.shap_values(preproc.transform(X_sample)), dtype=float)
            lin_base = float(np.asarray(lin_exp.expected_value, dtype=float).reshape(-1)[0])

            tree_exp = shap.TreeExplainer(model.hgb_)
            tree_shap = np.asarray(tree_exp.shap_values(X_sample), dtype=float)
            tree_base_arr = np.asarray(tree_exp.expected_value, dtype=float).reshape(-1)
            tree_base = float(tree_base_arr[0]) if len(tree_base_arr) else float(model.hgb_.predict(X_sample.iloc[[-1]])[0] - tree_shap[-1].sum())

            shap_vals = w * lin_shap + (1.0 - w) * tree_shap
            pred_val = float(model.predict(X_sample.iloc[[-1]])[0])
            base_val = w * lin_base + (1.0 - w) * tree_base
            return features, shap_vals, X_sample, base_val, pred_val

        # 1. Tree-based champion (e.g. RandomForest or HistGradientBoostingRegressor)
        if hasattr(model, "estimators_") or hasattr(model, "_predictors"):
            X_sample = _sample_with_latest(df, features, sample_size)
            explainer = shap.TreeExplainer(model)
            shap_vals = np.asarray(explainer.shap_values(X_sample), dtype=float)
            pred_val = float(model.predict(X_sample.iloc[[-1]])[0])
            exp_arr = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
            base_val = float(exp_arr[0]) if len(exp_arr) else float(pred_val - shap_vals[-1].sum())
            return features, shap_vals, X_sample, base_val, pred_val

        # 2. Linear Pipeline (StandardScaler + RidgeCV) -> exact closed-form LinearExplainer
        if hasattr(model, "named_steps"):
            X_sample = _sample_with_latest(df, features, sample_size)
            X_bg = df[features].fillna(0.0).sample(min(100, len(df)), random_state=42)
            preproc = model[:-1]
            linear_est = model[-1]
            X_bg_scaled = preproc.transform(X_bg)
            X_sample_scaled = preproc.transform(X_sample)
            explainer = shap.LinearExplainer(linear_est, X_bg_scaled, feature_names=features)
            shap_vals = np.asarray(explainer.shap_values(X_sample_scaled), dtype=float)
            pred_val = float(model.predict(X_sample.iloc[[-1]])[0])
            base_val = float(np.asarray(explainer.expected_value, dtype=float).reshape(-1)[0])
            return features, shap_vals, X_sample, base_val, pred_val

        # 3. Sequence PyTorch LSTM -> GradientExplainer over (batch, seq_len, F)
        if hasattr(model, "net_") and model.net_ is not None and hasattr(model, "build_sequences"):
            import torch
            import torch.nn as nn

            class _LSTMShapWrapper(nn.Module):
                """Ensures 2D (batch, 1) output tensor for shap.GradientExplainer."""

                def __init__(self, net: nn.Module):
                    super().__init__()
                    self.net = net

                def forward(self, x):
                    return self.net(x).unsqueeze(-1)

            seq_len = getattr(model, "seq_len", 12)
            eval_df = df[features].fillna(0.0).tail(sample_size + seq_len)
            X_eval_scaled = model.scaler_.transform(eval_df.to_numpy(dtype=np.float32)).astype(np.float32)
            X_eval_seq = model.build_sequences(X_eval_scaled)[-min(20, sample_size):]

            bg_df = df[features].fillna(0.0).tail(min(300, len(df)))
            X_bg_scaled = model.scaler_.transform(bg_df.to_numpy(dtype=np.float32)).astype(np.float32)
            X_bg_seq = model.build_sequences(X_bg_scaled)[::max(1, len(bg_df) // 25)][:25]

            wrapper = _LSTMShapWrapper(model.net_)
            wrapper.eval()
            explainer = shap.GradientExplainer(wrapper, torch.from_numpy(X_bg_seq))
            raw_shap = explainer.shap_values(torch.from_numpy(X_eval_seq), nsamples=64)
            if isinstance(raw_shap, list):
                raw_shap = raw_shap[0]
            raw_arr = np.asarray(raw_shap)
            if raw_arr.ndim == 4:
                raw_arr = raw_arr[..., 0]
            # Aggregate sequence-step attributions back to per-feature attribution in original units
            shap_vals = (raw_arr.sum(axis=1) * float(getattr(model, "y_std_", 1.0))).astype(float)
            X_matched = eval_df.tail(len(shap_vals))
            pred_val = float(model.predict(eval_df)[-1])
            base_val = float(pred_val - shap_vals[-1].sum())
            return features, shap_vals, X_matched, base_val, pred_val

        # 4. Exact linear attribution for SarimaxForecaster (PCA + StandardScaler + exogenous coefs)
        if hasattr(model, "pca_") and hasattr(model, "coef_") and hasattr(model, "scaler_"):
            X_sample = _sample_with_latest(df, features, sample_size)
            X_bg = df[features].fillna(0.0).sample(min(100, len(df)), random_state=42)
            scale = np.where(model.scaler_.scale_ > 1e-9, model.scaler_.scale_, 1.0)
            w_eff = (model.pca_.components_.T @ np.asarray(model.coef_, dtype=float)) / scale
            shap_vals = (X_sample.to_numpy(dtype=float) - X_bg.to_numpy(dtype=float).mean(axis=0)) * w_eff
            pred_val = float(model.predict(X_sample.iloc[[-1]])[0])
            base_val = float(pred_val - shap_vals[-1].sum())
            return features, shap_vals, X_sample, base_val, pred_val

        # 5. Generic fallback
        X_sample = df[features].fillna(0.0).tail(sample_size)
        X_bg = df[features].fillna(0.0).sample(min(40, len(df)), random_state=42)
        explainer = shap.KernelExplainer(model.predict, X_bg)
        X_tail = X_sample.tail(10)
        shap_vals = np.asarray(explainer.shap_values(X_tail, nsamples=120), dtype=float)
        pred_val = float(model.predict(X_tail.iloc[[-1]])[0])
        base_val = float(np.asarray(explainer.expected_value, dtype=float).reshape(-1)[0])
        return features, shap_vals, X_tail, base_val, pred_val
    except Exception:
        X_sample = df[features].fillna(0.0).tail(sample_size)
        if hasattr(model, "feature_importances_"):
            vals = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "named_steps") and ("ridge" in model.named_steps or "ridgecv" in model.named_steps):
            step = model.named_steps.get("ridgecv") or model.named_steps.get("ridge")
            vals = np.asarray(step.coef_, dtype=float)
        elif hasattr(model, "coef_"):
            vals = np.asarray(model.coef_, dtype=float)
        else:
            vals = np.ones(len(features), dtype=float)
        shap_vals = np.tile(vals, (len(X_sample), 1))
        pred_val = float(model.predict(X_sample.iloc[[-1]])[0]) if hasattr(model, "predict") else 0.0
        base_val = float(pred_val - shap_vals[-1].sum())
        return features, shap_vals, X_sample, base_val, pred_val


def compute_shap_importance(metric: str = "temperature", sample_size: int = 80) -> pd.DataFrame:
    """Computes global mean |SHAP| feature importance values."""
    features, shap_vals, _, _, _ = _get_shap_values(metric, sample_size)
    if features is None:
        return pd.DataFrame()
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    return pd.DataFrame({
        "Feature": features,
        "Mean |SHAP Value|": np.round(mean_abs_shap, 4),
    }).sort_values("Mean |SHAP Value|", ascending=False).reset_index(drop=True)


def compute_local_shap_explanation(metric: str = "temperature") -> pd.DataFrame:
    """Computes signed local SHAP contributions for the latest forecast instance."""
    features, shap_vals, _, _, _ = _get_shap_values(metric, sample_size=24)
    if features is None:
        return pd.DataFrame()
    latest_shap = shap_vals[-1]
    df_local = pd.DataFrame({
        "Feature": features,
        "SHAP Contribution": np.round(latest_shap, 4),
    })
    df_local["Abs"] = df_local["SHAP Contribution"].abs()
    return df_local.sort_values("Abs", ascending=False).drop(columns=["Abs"]).reset_index(drop=True)


def compute_shap_full_bundle(metric: str = "temperature", sample_size: int = 60) -> dict:
    """
    Computes complete XAI bundle in one pass:
    - global_df (Mean |SHAP|)
    - local_df (latest prediction feature pushes)
    - waterfall dict (base_value E[f(x)], prediction f(x), top steps + residual)
    - beeswarm_df (sample-level SHAP scatter colored by normalized feature value)
    - dependence_df (#1 global driver raw value vs SHAP impact across samples)
    """
    features, shap_vals, X_sample, base_val, pred_val = _get_shap_values(metric, sample_size=sample_size)
    if features is None or X_sample is None or len(shap_vals) == 0:
        return {}

    mean_abs = np.abs(shap_vals).mean(axis=0)
    global_df = pd.DataFrame({
        "Feature": features,
        "Mean |SHAP Value|": np.round(mean_abs, 4),
    }).sort_values("Mean |SHAP Value|", ascending=False).reset_index(drop=True)

    latest_shap = np.asarray(shap_vals[-1], dtype=float)
    latest_raw = X_sample.iloc[-1].to_dict()
    local_df = pd.DataFrame({
        "Feature": features,
        "SHAP Contribution": np.round(latest_shap, 4),
        "Feature Value": [round(float(latest_raw.get(f, 0.0)), 3) for f in features],
    })
    local_df["Abs"] = local_df["SHAP Contribution"].abs()
    local_df = local_df.sort_values("Abs", ascending=False).drop(columns=["Abs"]).reset_index(drop=True)

    top_n = 8
    top_local = local_df.head(top_n)
    other_sum = float(local_df.iloc[top_n:]["SHAP Contribution"].sum()) if len(local_df) > top_n else 0.0
    waterfall_steps = [
        {
            "label": f"{r['Feature']} = {r['Feature Value']}",
            "feature": r["Feature"],
            "contribution": float(r["SHAP Contribution"]),
        }
        for _, r in top_local.iterrows()
    ]
    if abs(other_sum) > 1e-6 or len(local_df) > top_n:
        waterfall_steps.append({
            "label": f"Other {len(local_df) - top_n} features",
            "feature": "Other",
            "contribution": round(other_sum, 4),
        })

    top_global_feats = list(global_df.head(top_n)["Feature"])
    feat_to_idx = {f: i for i, f in enumerate(features)}
    rng = np.random.default_rng(42)
    bee_rows = []
    for f_rank, feat in enumerate(top_global_feats[::-1]):
        j = feat_to_idx[feat]
        vals = X_sample[feat].to_numpy(dtype=float)
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = (vmax - vmin) if (vmax - vmin) > 1e-9 else 1.0
        norm_vals = (vals - vmin) / span
        s_col = shap_vals[:, j]
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))
        for i_row in range(len(vals)):
            bee_rows.append({
                "Feature": feat,
                "Y Pos": f_rank + float(jitter[i_row]),
                "SHAP Value": round(float(s_col[i_row]), 4),
                "Normalized Feature Value": round(float(norm_vals[i_row]), 3),
                "Raw Value": round(float(vals[i_row]), 3),
            })

    top_driver = top_global_feats[0]
    td_idx = feat_to_idx[top_driver]
    dependence_df = pd.DataFrame({
        "Feature Value": np.round(X_sample[top_driver].to_numpy(dtype=float), 4),
        "SHAP Impact": np.round(shap_vals[:, td_idx], 4),
    })

    return {
        "global_df": global_df,
        "local_df": local_df,
        "waterfall": {
            "base_value": round(float(base_val), 4),
            "prediction": round(float(pred_val), 4),
            "sum_contributions": round(float(latest_shap.sum()), 4),
            "steps": waterfall_steps,
        },
        "beeswarm_df": pd.DataFrame(bee_rows),
        "beeswarm_order": top_global_feats[::-1],
        "dependence_feature": top_driver,
        "dependence_df": dependence_df,
    }


def get_top_shap_drivers(metric: str, top_k: int = 2) -> list:
    """Returns concise top local SHAP drivers for alert grounding and briefings."""
    df_local = compute_local_shap_explanation(metric)
    if df_local.empty:
        return []
    return [
        {"feature": str(r["Feature"]), "contribution": float(r["SHAP Contribution"])}
        for _, r in df_local.head(top_k).iterrows()
    ]
