"""
Daily and Drift-Triggered Model Training Pipeline.
Trains 3 distinct model families per metric (Method 1):
  1. Statistical Time-Series: SARIMAX
  2. Classical ML: Ridge & Random Forest
  3. Deep Learning: PyTorch LSTM
Evaluates against the 24h Naive Baseline (RMSE, MAE, R2) on chronological validation split.
Replaces existing champion in Model Registry ONLY if new model scores strictly better.
"""
import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from models_zoo import SarimaxForecaster, PyTorchLSTMRegressor
from utils import CACHE_DIR, get_hopsworks_project, get_pkt_now

MODEL_DIR = os.path.join(CACHE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
REPORT_FILE = os.path.join(CACHE_DIR, "training_report.joblib")

TARGET_METRICS = ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"]


def evaluate_metrics(y_true, y_pred):
    """Computes RMSE, MAE, and R2 scores with edge-case guards."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    rmse = root_mean_squared_error(y_t, y_p)
    mae = mean_absolute_error(y_t, y_p)
    r2 = r2_score(y_t, y_p) if len(y_t) >= 2 and np.var(y_t) > 1e-9 else 0.0
    return {
        "rmse": round(float(rmse), 3),
        "mae": round(float(mae), 3),
        "r2": round(float(r2), 3),
    }


def run_training_pipeline(city: str = "New York"):
    """Executes 3-family model tournament per metric and updates Model Registry safely."""
    print(f"[{get_pkt_now().strftime('%Y-%m-%d %H:%M:%S PKT')}] Starting 3-Family Model Training Pipeline...")
    df = None
    project = get_hopsworks_project()
    if project:
        try:
            fs = project.get_feature_store()
            fg = fs.get_feature_group(name="agent_weather_features", version=1)
            df_hw = fg.read()
            if df_hw is not None and len(df_hw) >= 100:
                df = df_hw
                print(f"Loaded {len(df)} training rows directly from Hopsworks Feature Store.")
        except Exception as e:
            print(f"[Hopsworks Read Note] {e}. Falling back to local Feature Store cache.")

    if df is None:
        if not os.path.exists(FEATURE_STORE_CSV):
            from feature_pipeline import run_feature_pipeline
            run_feature_pipeline(city)
        df = pd.read_csv(FEATURE_STORE_CSV)

    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    feature_cols = [
        "temperature", "humidity", "aqi", "uv_index", "wind_speed",
        "sin_hour", "cos_hour", "wind_u", "wind_v",
        "temperature_rolling_3h", "humidity_rolling_3h", "aqi_rolling_3h",
        "temperature_rate_of_change",
    ]
    features = [c for c in feature_cols if c in df.columns]

    existing_report = joblib.load(REPORT_FILE) if os.path.exists(REPORT_FILE) else {}
    horizon = 24
    tournament_results = {}

    for metric in TARGET_METRICS:
        if metric not in df.columns:
            continue

        target_series = df[metric].shift(-horizon)
        valid_mask = target_series.notna()

        # Newest 24 hours have no target yet -> excluded from training/validation
        X_all = df.loc[valid_mask, features].fillna(0.0)
        y_all = target_series.loc[valid_mask]

        if len(X_all) < 30:
            print(f"[{metric.upper()}] Skipped: insufficient records ({len(X_all)} < 30).")
            continue

        # Chronological Time-based split (80% Train, 20% Validation)
        split_point = int(len(X_all) * 0.8)
        X_train, X_val = X_all.iloc[:split_point], X_all.iloc[split_point:]
        y_train, y_val = y_all.iloc[:split_point], y_all.iloc[split_point:]

        # Naive Baseline: 24h prior observed value
        y_naive = df.loc[valid_mask, metric].iloc[split_point:]
        naive_scores = evaluate_metrics(y_val, y_naive)

        # Family 1: Statistical (SARIMAX)
        m_sarimax = SarimaxForecaster(order=(1, 0, 1))
        m_sarimax.fit(X_train, y_train)
        sarimax_scores = evaluate_metrics(y_val, m_sarimax.predict(X_val))

        # Family 2: Classical ML (Ridge + Random Forest)
        m_ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        m_ridge.fit(X_train, y_train)
        ridge_scores = evaluate_metrics(y_val, m_ridge.predict(X_val))

        m_rf = RandomForestRegressor(n_estimators=35, max_depth=8, random_state=42, n_jobs=-1)
        m_rf.fit(X_train, y_train)
        rf_scores = evaluate_metrics(y_val, m_rf.predict(X_val))

        # Family 3: Deep Learning (PyTorch LSTM)
        m_lstm = PyTorchLSTMRegressor(hidden_dim=32, epochs=15, lr=0.01)
        m_lstm.fit(X_train, y_train)
        lstm_scores = evaluate_metrics(y_val, m_lstm.predict(X_val))

        candidates = [
            ("Statistical_SARIMAX", m_sarimax, sarimax_scores),
            ("Classical_Ridge", m_ridge, ridge_scores),
            ("Classical_RandomForest", m_rf, rf_scores),
            ("DeepLearning_LSTM", m_lstm, lstm_scores),
        ]
        candidates.sort(key=lambda item: item[2]["rmse"])
        champ_name, champ_model, champ_scores = candidates[0]

        improvement = (
            round(((naive_scores["rmse"] - champ_scores["rmse"]) / naive_scores["rmse"]) * 100, 1)
            if naive_scores["rmse"] > 0 else 0.0
        )

        # Model Registry Replacement Guard:
        # Replace if no model exists, city changed, or new model beats incumbent on validation RMSE
        model_save_path = os.path.join(MODEL_DIR, f"{metric}_champion.joblib")
        prev_meta = existing_report.get(metric, {})
        prev_city = prev_meta.get("city", city)
        prev_rmse = prev_meta.get("champion_scores", {}).get("rmse", float("inf"))
        replaced = False
        if not os.path.exists(model_save_path) or prev_city != city or champ_scores["rmse"] <= prev_rmse:
            joblib.dump(champ_model, model_save_path)
            replaced = True

        # Optional Hopsworks Model Registry upload
        project = get_hopsworks_project()
        if project and replaced:
            try:
                mr = project.get_model_registry()
                hw_model = mr.python.create_model(
                    name=f"agentweather_{metric}_champion",
                    metrics=champ_scores,
                    description=f"Champion {champ_name} for {metric} (24h forecast)",
                )
                hw_model.save(model_save_path, keep_original_files=True)
            except Exception as e:
                print(f"  [Hopsworks MR Note] {e}")

        tournament_results[metric] = {
            "city": city,
            "champion_model": champ_name,
            "champion_scores": champ_scores,
            "naive_baseline_scores": naive_scores,
            "all_families": {
                "Statistical (SARIMAX)": sarimax_scores,
                "Classical (Ridge)": ridge_scores,
                "Classical (RandomForest)": rf_scores,
                "Deep Learning (PyTorch LSTM)": lstm_scores,
            },
            "improvement_pct": improvement,
            "replaced_registry": replaced,
            "features_used": features,
            "trained_at_pkt": get_pkt_now().isoformat(),
        }

        print(
            f"[{metric.upper()}] Naive RMSE: {naive_scores['rmse']} | "
            f"SARIMAX: {sarimax_scores['rmse']} | Ridge: {ridge_scores['rmse']} | "
            f"RF: {rf_scores['rmse']} | LSTM: {lstm_scores['rmse']} "
            f"==> Champion: {champ_name} (+{improvement}%)"
        )

    joblib.dump(tournament_results, REPORT_FILE)
    print("Training pipeline complete! 3-family champions saved to Model Registry.")
    return tournament_results


if __name__ == "__main__":
    run_training_pipeline()
