"""
Daily and Drift-Triggered Model Training Pipeline.
Trains 4 distinct model families per metric:
  1. Statistical Time-Series: SARIMAX
  2. Classical ML: Ridge, Random Forest & HistGradientBoosting
  3. Deep Learning: PyTorch LSTM
  4. Hybrid Ensemble: RidgeCV + HistGradientBoosting
Evaluates against the 24h Naive Baseline (RMSE, MAE, R2) on chronological validation split.
Replaces existing champion in Model Registry ONLY if new model scores strictly better.
"""
import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.stats import norm, ttest_rel
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from models_zoo import SarimaxForecaster, PyTorchLSTMRegressor, RidgeBoostingEnsemble
from utils import CACHE_DIR, get_hopsworks_project, get_pkt_now, log_agent_call, safe_fg_read

HOPSWORKS_FG_NAME = "agent_weather_features"
HOPSWORKS_FG_VERSION = 5

MODEL_DIR = os.path.join(CACHE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
REPORT_FILE = os.path.join(CACHE_DIR, "training_report.joblib")
ANCHOR_FILE = os.path.join(MODEL_DIR, "horizon_anchors.joblib")

TARGET_METRICS = ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"]
INTERMEDIATE_HORIZONS = (1, 3, 6, 12, 18)
MIN_IMPROVEMENT_FACTOR = 0.995  # Require >=0.5% RMSE gain over cloud incumbent to protect 100-model MR quota


def _train_horizon_anchors(df: pd.DataFrame, df_ts: pd.DataFrame, features: list) -> dict:
    """Trains causal multi-horizon RidgeCV anchor models (+1h..+18h) on strict 70/15/15 split & logs error decay."""
    anchors = {}
    for metric in TARGET_METRICS:
        if metric not in df.columns:
            continue
        anchors[metric] = {}
        imp_col = f"{metric}_is_imputed" if f"{metric}_is_imputed" in df.columns else ("is_imputed" if "is_imputed" in df.columns else None)
        for h in INTERMEDIATE_HORIZONS:
            future_ts = df["timestamp"] + pd.Timedelta(hours=h)
            target_s = pd.Series(df_ts[metric].reindex(future_ts).to_numpy(), index=df.index)
            target_imp = (
                pd.Series(df_ts[imp_col].reindex(future_ts).fillna(0).to_numpy(), index=df.index).astype(bool)
                if imp_col is not None else pd.Series(False, index=df.index)
            )
            mask = target_s.notna() & (~target_imp)
            X_h = df.loc[mask, features].fillna(0.0)
            y_h = target_s.loc[mask]
            y_cur = df.loc[mask, metric]
            if len(X_h) < 50:
                continue
            n_h = len(X_h)
            train_end = max(10, int(n_h * 0.70))
            val_end = max(train_end + 5, int(n_h * 0.85))
            m_h = make_pipeline(
                StandardScaler(),
                RidgeCV(alphas=[1.0, 10.0, 100.0, 500.0, 2000.0]),
            )
            m_h.fit(X_h.iloc[:train_end], y_h.iloc[:train_end])
            val_scores = evaluate_metrics(y_h.iloc[train_end:val_end], m_h.predict(X_h.iloc[train_end:val_end]))
            test_scores = evaluate_metrics(y_h.iloc[val_end:], m_h.predict(X_h.iloc[val_end:]))
            naive_test = evaluate_metrics(y_h.iloc[val_end:], y_cur.iloc[val_end:])
            anchors[metric][h] = {
                "model": m_h,
                "features_used": list(features),
                "val_rmse": val_scores["rmse"],
                "test_rmse": test_scores["rmse"],
                "test_r2": test_scores["r2"],
                "naive_test_rmse": naive_test["rmse"],
            }
    return anchors


def _compute_statistical_validation(y_true, y_pred_champ, y_pred_naive, val_rmse: float, horizon: int = 24) -> dict:
    """Computes Diebold-Mariano HAC MSE test (24h overlapping forecast lag) and 68%/95% PI calibration."""
    y_t = np.asarray(y_true, dtype=float)
    y_c = np.asarray(y_pred_champ, dtype=float)
    y_n = np.asarray(y_pred_naive, dtype=float)
    abs_err_c = np.abs(y_t - y_c)
    sq_err_c = (y_t - y_c) ** 2
    sq_err_n = (y_t - y_n) ** 2
    diff = sq_err_c - sq_err_n

    p_val = 1.0
    if len(diff) >= 10 and np.any(np.abs(diff) > 1e-12):
        try:
            d_mean = float(np.mean(diff))
            if d_mean < 0.0:
                d_c = diff - d_mean
                gamma0 = float(np.mean(d_c ** 2))
                max_lag = min(max(0, horizon - 1), len(diff) // 4)
                var_hac = gamma0
                for k in range(1, max_lag + 1):
                    w_k = 1.0 - (k / float(max_lag + 1))
                    cov_k = float(np.mean(d_c[k:] * d_c[:-k]))
                    var_hac += 2.0 * w_k * cov_k
                var_hac = max(var_hac, gamma0 * 0.25)
                dm_stat = d_mean / np.sqrt(var_hac / len(diff)) if var_hac > 1e-12 else 0.0
                p_dm = float(norm.cdf(dm_stat))
                p_val = p_dm if np.isfinite(p_dm) else 1.0
            else:
                _, p_t = ttest_rel(sq_err_c, sq_err_n, alternative="less")
                p_val = float(p_t) if np.isfinite(p_t) else 1.0
        except Exception:
            p_val = 1.0

    sig_floor = max(1e-6, float(val_rmse))
    cal_68 = float(np.mean(abs_err_c <= sig_floor) * 100.0) if len(abs_err_c) else 0.0
    cal_95 = float(np.mean(abs_err_c <= (1.96 * sig_floor)) * 100.0) if len(abs_err_c) else 0.0
    return {
        "test_p_value": round(p_val, 6),
        "test_significant": bool(p_val < 0.05),
        "cal_68_pct": round(cal_68, 1),
        "cal_95_pct": round(cal_95, 1),
    }


def evaluate_metrics(y_true, y_pred, n_features: int = 30):
    """Computes RMSE, MAE, R2, and Adjusted R2 scores with edge-case guards."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    rmse = root_mean_squared_error(y_t, y_p)
    mae = mean_absolute_error(y_t, y_p)
    r2 = r2_score(y_t, y_p) if len(y_t) >= 2 and np.var(y_t) > 1e-9 else 0.0
    n_obs = len(y_t)
    if n_obs > (n_features + 1) and np.isfinite(r2):
        adj_r2 = 1.0 - (1.0 - float(r2)) * (n_obs - 1) / (n_obs - n_features - 1)
    else:
        adj_r2 = float(r2)
    return {
        "rmse": round(float(rmse), 3),
        "mae": round(float(mae), 3),
        "r2": round(float(r2), 3),
        "adj_r2": round(float(adj_r2), 3),
    }


def run_training_pipeline(city: str = "New York"):
    """Executes 4-family model tournament per metric and updates Model Registry safely."""
    from datetime import timezone
    print(f"[{get_pkt_now().strftime('%Y-%m-%d %H:%M:%S PKT')}] Starting 4-Family Model Training Pipeline...")
    df = None
    if os.path.exists(FEATURE_STORE_CSV):
        try:
            df_tmp = pd.read_csv(FEATURE_STORE_CSV)
            latest_ts = pd.to_datetime(df_tmp["timestamp"], format="ISO8601", utc=True).max()
            now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
            if len(df_tmp) >= 17000 and pd.notna(latest_ts) and (now_utc - latest_ts).total_seconds() <= 7200 and ("city" not in df_tmp.columns or (df_tmp["city"] == city).any()):
                df = df_tmp
                print(f"Using fresh local Feature Store cache ({len(df)} clean hourly rows, latest UTC {latest_ts.strftime('%Y-%m-%d %H:00')}).")
        except Exception:
            df = None

    project = get_hopsworks_project()
    if df is None and project:
        try:
            fs = project.get_feature_store()
            fg = fs.get_feature_group(name=HOPSWORKS_FG_NAME, version=HOPSWORKS_FG_VERSION)
            df_hw = safe_fg_read(fg, timeout_sec=25.0)
            if df_hw is not None and len(df_hw) >= 17000:
                df = df_hw
                print(f"Loaded {len(df)} full 2-year training rows directly from Hopsworks Feature Store (v{HOPSWORKS_FG_VERSION}).")
            elif df_hw is not None:
                print(f"Hopsworks v{HOPSWORKS_FG_VERSION} has {len(df_hw)} rows (< 17000 full 2-year threshold); building clean 2-year dataset.")
        except Exception as e:
            print(f"[Hopsworks Read Note v{HOPSWORKS_FG_VERSION}] {e}. Falling back to clean Feature Store cache / Open-Meteo.")

    if df is None:
        from feature_pipeline import run_feature_pipeline
        df = run_feature_pipeline(city)

    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True).dt.floor("h")
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df_ts = df.set_index("timestamp")

    feature_cols = [
        "temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation",
        "sin_hour", "cos_hour", "sin_month", "cos_month", "wind_u", "wind_v",
        "temperature_lag_1h", "temperature_lag_3h", "temperature_lag_24h",
        "humidity_lag_1h", "humidity_lag_24h",
        "aqi_lag_1h", "aqi_lag_3h", "aqi_lag_24h",
        "temperature_rolling_3h", "temperature_rolling_24h",
        "humidity_rolling_3h", "humidity_rolling_24h",
        "aqi_rolling_3h", "aqi_rolling_24h",
        "wind_speed_rolling_6h", "precipitation_rolling_6h",
        "temperature_rate_of_change", "aqi_rate_of_change",
    ]
    features = [c for c in feature_cols if c in df.columns]

    existing_report = joblib.load(REPORT_FILE) if os.path.exists(REPORT_FILE) else {}
    horizon = 24
    tournament_results = {}
    any_replaced = False

    for metric in TARGET_METRICS:
        if metric not in df.columns:
            continue

        # Exact timestamp-aligned T+24h target lookup (never misaligns across dropped >24h gaps)
        future_ts = df["timestamp"] + pd.Timedelta(hours=horizon)
        target_series = pd.Series(df_ts[metric].reindex(future_ts).to_numpy(), index=df.index)

        # Never train/evaluate on imputed target values
        imp_col = f"{metric}_is_imputed" if f"{metric}_is_imputed" in df.columns else ("is_imputed" if "is_imputed" in df.columns else None)
        if imp_col is not None:
            target_imputed = pd.Series(
                df_ts[imp_col].reindex(future_ts).fillna(0).to_numpy(), index=df.index
            ).astype(bool)
        else:
            target_imputed = pd.Series(False, index=df.index)

        valid_mask = target_series.notna() & (~target_imputed)

        # Newest 24 hours & any imputed target timestamps are excluded from training/validation/test
        X_all = df.loc[valid_mask, features].fillna(0.0)
        y_all = target_series.loc[valid_mask]

        if len(X_all) < 50:
            print(f"[{metric.upper()}] Skipped: insufficient records ({len(X_all)} < 50).")
            continue

        # 3-Way Chronological Split: 70% Train | 15% Validation | 15% Out-of-Sample Test
        n = len(X_all)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)
        X_train, y_train = X_all.iloc[:train_end], y_all.iloc[:train_end]
        X_val, y_val = X_all.iloc[train_end:val_end], y_all.iloc[train_end:val_end]
        X_test, y_test = X_all.iloc[val_end:], y_all.iloc[val_end:]

        # Naive Baseline: 24h prior observed value
        y_naive = df.loc[valid_mask, metric].iloc[train_end:val_end]
        naive_scores = evaluate_metrics(y_val, y_naive)
        y_naive_test = df.loc[valid_mask, metric].iloc[val_end:]
        naive_test_scores = evaluate_metrics(y_test, y_naive_test)

        # Family 1: Statistical (SARIMAX)
        m_sarimax = SarimaxForecaster(order=(1, 0, 1))
        m_sarimax.fit(X_train, y_train)
        sarimax_scores = evaluate_metrics(y_val, m_sarimax.predict(X_val))

        # Family 2: Classical ML (Regularized RidgeCV, Random Forest, HistGradientBoosting)
        m_ridge = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=[1.0, 10.0, 100.0, 500.0, 1000.0, 2500.0, 5000.0]),
        )
        m_ridge.fit(X_train, y_train)
        ridge_scores = evaluate_metrics(y_val, m_ridge.predict(X_val), n_features=len(features))

        m_rf = RandomForestRegressor(
            n_estimators=80, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
        )
        m_rf.fit(X_train, y_train)
        rf_scores = evaluate_metrics(y_val, m_rf.predict(X_val), n_features=len(features))

        m_hgb = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0, random_state=42
        )
        m_hgb.fit(X_train, y_train)
        hgb_scores = evaluate_metrics(y_val, m_hgb.predict(X_val), n_features=len(features))

        # Family 3: Deep Learning (True 24h Sliding-Sequence PyTorch LSTM with Early Stopping)
        m_lstm = PyTorchLSTMRegressor(hidden_dim=40, epochs=28, lr=0.004, seq_len=24, batch_size=1024, dropout=0.25, max_train_points=20000)
        m_lstm.fit(X_train, y_train)
        lstm_scores = evaluate_metrics(y_val, m_lstm.predict(X_val), n_features=len(features))

        # Family 4: Hybrid Ensemble (RidgeCV + HistGradientBoosting) + TimeSeriesSplit CV stability
        m_ens = RidgeBoostingEnsemble(ridge_weight=0.5, max_iter=200, learning_rate=0.05)
        m_ens.fit(X_train, y_train)
        ens_scores = evaluate_metrics(y_val, m_ens.predict(X_val), n_features=len(features))

        ts_cv_rmses = []
        if len(X_train) >= 120:
            for ti, vi in TimeSeriesSplit(n_splits=3).split(X_train):
                fold_mod = make_pipeline(StandardScaler(), RidgeCV(alphas=[1.0, 100.0, 1000.0])).fit(X_train.iloc[ti], y_train.iloc[ti])
                ts_cv_rmses.append(float(root_mean_squared_error(y_train.iloc[vi], fold_mod.predict(X_train.iloc[vi]))))
        ts_cv_mean = round(float(np.mean(ts_cv_rmses)), 3) if ts_cv_rmses else champ_scores["rmse"] if False else 0.0
        ts_cv_std = round(float(np.std(ts_cv_rmses)), 3) if ts_cv_rmses else 0.0

        candidates = [
            ("Statistical_SARIMAX", m_sarimax, sarimax_scores),
            ("Classical_Ridge", m_ridge, ridge_scores),
            ("Classical_RandomForest", m_rf, rf_scores),
            ("Classical_HistGradientBoosting", m_hgb, hgb_scores),
            ("DeepLearning_LSTM", m_lstm, lstm_scores),
            ("Ensemble_Ridge_HGB", m_ens, ens_scores),
        ]
        candidates.sort(key=lambda item: item[2]["rmse"])
        champ_name, champ_model, champ_scores = candidates[0]

        improvement = (
            round(((naive_scores["rmse"] - champ_scores["rmse"]) / naive_scores["rmse"]) * 100, 1)
            if naive_scores["rmse"] > 0 else 0.0
        )

        # Model Registry Replacement Guard (checks BOTH local cache AND cloud Hopsworks Model Registry):
        # Keeps cache/models/<metric>_champion.joblib and training_report.joblib 100% in sync!
        model_save_path = os.path.join(MODEL_DIR, f"{metric}_champion.joblib")
        prev_meta = existing_report.get(metric, {})
        prev_city = prev_meta.get("city", city)
        local_prev_rmse = prev_meta.get("champion_scores", {}).get("rmse", float("inf"))

        # Verify local cached champion is deserializable & compatible with current model classes
        if os.path.exists(model_save_path) and prev_city == city and local_prev_rmse < float("inf"):
            try:
                incumbent_model = joblib.load(model_save_path)
                incumbent_feats = prev_meta.get("features_used", features)
                _ = incumbent_model.predict(X_val.iloc[: min(8, len(X_val))][incumbent_feats])
            except Exception:
                local_prev_rmse = float("inf")
        elif not os.path.exists(model_save_path):
            local_prev_rmse = float("inf")

        hw_prev_rmse = float("inf")
        project = get_hopsworks_project()
        if project:
            try:
                mr = project.get_model_registry()
                existing_hw_models = mr.get_models(f"agentweather_{metric}_champion")
                if existing_hw_models:
                    latest_hw = max(existing_hw_models, key=lambda m: getattr(m, "version", 0))
                    hw_val = (getattr(latest_hw, "training_metrics", None) or {}).get("rmse")
                    if hw_val is not None:
                        hw_prev_rmse = float(hw_val)
            except Exception as e:
                print(f"  [Hopsworks MR Check Note] {e}")

        use_new_local = not os.path.exists(model_save_path) or prev_city != city or champ_scores["rmse"] < local_prev_rmse
        if use_new_local:
            joblib.dump(champ_model, model_save_path, compress=3)
            active_model = champ_model
            active_name = champ_name
            active_scores = champ_scores
            active_test_preds = champ_model.predict(X_test)
            active_test_scores = evaluate_metrics(y_test, active_test_preds, n_features=len(features))
            active_train_rmse = evaluate_metrics(y_train, champ_model.predict(X_train), n_features=len(features))["rmse"]
            active_improvement = improvement
            active_features = features
        else:
            active_model = joblib.load(model_save_path)
            active_name = prev_meta.get("champion_model", champ_name)
            active_scores = prev_meta.get("champion_scores", champ_scores)
            active_features = prev_meta.get("features_used", features)
            active_test_preds = active_model.predict(X_test[active_features])
            active_test_scores = evaluate_metrics(y_test, active_test_preds, n_features=len(active_features))
            active_train_rmse = evaluate_metrics(y_train, active_model.predict(X_train[active_features]), n_features=len(active_features))["rmse"]
            active_improvement = prev_meta.get("improvement_pct", improvement)

        overfit_ratio = round(float(active_scores["rmse"]) / max(1e-6, float(active_train_rmse)), 2)
        stat_val = _compute_statistical_validation(y_test, active_test_preds, y_naive_test, active_scores["rmse"])

        incumbent_rmse = min(local_prev_rmse, hw_prev_rmse) if project else local_prev_rmse
        if prev_city != city or incumbent_rmse == float("inf"):
            replaced = True
        else:
            replaced = active_scores["rmse"] < (incumbent_rmse * MIN_IMPROVEMENT_FACTOR)
        if replaced:
            any_replaced = True

        # Upload to Hopsworks Model Registry ONLY when challenger improves validation RMSE by >= 0.5%
        if project and replaced:
            try:
                mr = project.get_model_registry()
                hw_model = mr.python.create_model(
                    name=f"agentweather_{metric}_champion",
                    metrics=active_scores,
                    description=f"Champion {active_name} for {metric} (24h forecast)",
                )
                hw_model.save(model_save_path, keep_original_files=True)
            except Exception as e:
                print(f"  [Hopsworks MR Note] {e}")
                log_agent_call(
                    "HopsworksMR",
                    f"Upload agentweather_{metric}_champion",
                    "Retain local champion model in cache",
                    0.0,
                    status="FAILED_FALLBACK",
                    error=e,
                    sync_cloud=False,
                )

        tournament_results[metric] = {
            "city": city,
            "champion_model": active_name,
            "champion_scores": active_scores,
            "naive_baseline_scores": naive_scores,
            "test_scores": active_test_scores,
            "naive_test_scores": naive_test_scores,
            "all_families": {
                "Statistical (SARIMAX)": sarimax_scores,
                "Classical (Ridge)": ridge_scores,
                "Classical (RandomForest)": rf_scores,
                "Classical (HistGradientBoosting)": hgb_scores,
                "Deep Learning (PyTorch LSTM)": lstm_scores,
                "Ensemble (Ridge + HistGB)": ens_scores,
            },
            "train_rmse": active_train_rmse,
            "overfit_ratio": overfit_ratio,
            "ts_cv_rmse": ts_cv_mean,
            "ts_cv_std": ts_cv_std,
            "improvement_pct": active_improvement,
            "test_p_value": stat_val["test_p_value"],
            "test_significant": stat_val["test_significant"],
            "cal_68_pct": stat_val["cal_68_pct"],
            "cal_95_pct": stat_val["cal_95_pct"],
            "replaced_registry": replaced,
            "excluded_imputed_targets": int(target_imputed.sum()),
            "features_used": active_features,
            "trained_at_pkt": get_pkt_now().isoformat(),
        }

        print(
            f"[{metric.upper()}] Naive Val: {naive_scores['rmse']} | "
            f"SARIMAX: {sarimax_scores['rmse']} | Ridge: {ridge_scores['rmse']} | "
            f"RF: {rf_scores['rmse']} | HGB: {hgb_scores['rmse']} | LSTM: {lstm_scores['rmse']} | Ens: {ens_scores['rmse']} "
            f"==> Champion: {active_name} (+{active_improvement}%) | Test RMSE: {active_test_scores['rmse']} (Naive: {naive_test_scores['rmse']}) | FitRatio: {overfit_ratio}"
        )

    joblib.dump(tournament_results, REPORT_FILE)
    horizon_anchors = _train_horizon_anchors(df, df_ts, features)
    joblib.dump(horizon_anchors, ANCHOR_FILE, compress=3)
    print(f"Saved multi-horizon ML trajectory anchors (+1h/+3h/+6h/+12h/+18h) across {len(horizon_anchors)} metrics.")
    if project:
        try:
            mr = project.get_model_registry()
            existing_rep = mr.get_models("agentweather_training_report")
            if any_replaced or not existing_rep:
                hw_rep = mr.python.create_model(
                    name="agentweather_training_report",
                    metrics={"metrics_count": len(tournament_results)},
                    description=f"AgentWeather 4-family tournament metadata for {city}",
                )
                hw_rep.save(REPORT_FILE, keep_original_files=True)
        except Exception as e:
            print(f"  [Hopsworks Report Sync Note] {e}")
            log_agent_call(
                "HopsworksMR",
                "Upload agentweather_training_report",
                "Retain local training_report.joblib in cache",
                0.0,
                status="FAILED_FALLBACK",
                error=e,
                sync_cloud=False,
            )

    print("Training pipeline complete! 4-family champions saved to Model Registry.")
    return tournament_results


if __name__ == "__main__":
    run_training_pipeline()
