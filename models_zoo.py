"""
Custom Model Wrappers for AgentWeather 4-Family Tournament:
1. Statistical Time-Series: SarimaxForecaster (4-season PCA + contiguous 1h SARIMAX dynamics)
2. Deep Learning: PyTorchLSTMRegressor (Multi-step 24h sliding-sequence torch.nn.LSTM with early stopping)
"""
import copy
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


class SarimaxForecaster(BaseEstimator, RegressorMixin):
    """Statistical SARIMAX wrapper fitting 4-season PCA features with contiguous 1-hour ARMA estimation."""

    def __init__(self, order=(1, 0, 1), max_train_points: int = 1500, n_components: int = 12):
        self.order = order
        self.max_train_points = max_train_points
        self.n_components = n_components
        self.mean_val_ = 0.0
        self.coef_ = None
        self.ar_coef_ = 0.0
        self.intercept_ = 0.0
        self.pca_ = None

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.mean_val_ = float(np.mean(y_arr))

        # Fit scaler + PCA across the entire multi-season training split
        self.scaler_ = StandardScaler()
        X_scaled_all = self.scaler_.fit_transform(X_arr)
        n_comp = max(1, min(self.n_components, X_scaled_all.shape[1], len(X_scaled_all) - 2))
        self.pca_ = PCA(n_components=n_comp)
        Z_all = self.pca_.fit_transform(X_scaled_all)

        # Fit SARIMAX on a contiguous 1-hour block (preserving true hourly AR(1)/MA(1) lag structure)
        Z_block = Z_all[-self.max_train_points:]
        y_block = y_arr[-self.max_train_points:]
        block_mean = float(np.mean(y_block))
        y_centered_block = y_block - block_mean

        try:
            model = SARIMAX(
                y_centered_block,
                exog=Z_block,
                order=self.order,
                trend="n",
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=50, cov_type="none")
            coef = np.asarray(res.params[:n_comp], dtype=float)
            if not np.all(np.isfinite(coef)) or np.max(np.abs(coef)) > 25.0:
                raise ValueError("Exogenous SARIMAX coefficients unstable; applying ridge stabilization")
            self.coef_ = coef
            self.ar_coef_ = float(res.params[n_comp]) if len(res.params) > n_comp and np.isfinite(res.params[n_comp]) else 0.0
            self.intercept_ = float(np.mean(y_arr - Z_all @ self.coef_))
        except Exception:
            y_centered_all = y_arr - self.mean_val_
            gram = Z_all.T @ Z_all + 50.0 * np.eye(n_comp)
            self.coef_ = np.linalg.solve(gram, Z_all.T @ y_centered_all)
            self.ar_coef_ = 0.0
            self.intercept_ = self.mean_val_
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        Z_pred = self.pca_.transform(self.scaler_.transform(X_arr))
        return self.intercept_ + Z_pred @ self.coef_


class _LSTMNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 40, dropout: float = 0.25):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


class PyTorchLSTMRegressor(BaseEstimator, RegressorMixin):
    """Multi-step Sliding-Sequence PyTorch LSTM with internal chronological early stopping & regularization."""

    def __init__(
        self,
        hidden_dim: int = 40,
        epochs: int = 28,
        lr: float = 0.004,
        seq_len: int = 24,
        batch_size: int = 1024,
        dropout: float = 0.25,
        max_train_points: int = 20000,
    ):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.dropout = dropout
        self.max_train_points = max_train_points
        self.scaler_ = StandardScaler()
        self.y_mean_ = 0.0
        self.y_std_ = 1.0
        self.net_ = None

    def build_sequences(self, X_scaled: np.ndarray) -> np.ndarray:
        """Vectorized sliding sequence builder returning shape (N, seq_len, F) with left edge padding."""
        if len(X_scaled) == 0:
            return np.empty((0, self.seq_len, X_scaled.shape[1]), dtype=np.float32)
        if self.seq_len <= 1:
            return X_scaled[:, None, :].astype(np.float32)
        pad = np.repeat(X_scaled[:1], self.seq_len - 1, axis=0)
        padded = np.vstack([pad, X_scaled])
        windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=self.seq_len, axis=0)
        return np.ascontiguousarray(windows.transpose(0, 2, 1), dtype=np.float32)

    def fit(self, X, y):
        torch.manual_seed(42)
        X_arr = np.asarray(X, dtype=np.float32)[-self.max_train_points:]
        y_arr = np.asarray(y, dtype=np.float32)[-self.max_train_points:]

        # Standardize features AND targets strictly inside training split (zero leakage)
        X_scaled = self.scaler_.fit_transform(X_arr).astype(np.float32)
        self.y_mean_ = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self.y_std_ = y_std if y_std > 1e-6 else 1.0
        y_scaled = ((y_arr - self.y_mean_) / self.y_std_).astype(np.float32)

        X_seq = self.build_sequences(X_scaled)
        # Internal 12% chronological early-stopping split inside training data (no external validation leakage)
        split_idx = max(1, int(len(X_seq) * 0.88)) if len(X_seq) >= 60 else len(X_seq)
        X_tr, y_tr = X_seq[:split_idx], y_scaled[:split_idx]
        X_es, y_es = X_seq[split_idx:], y_scaled[split_idx:]

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=min(self.batch_size, max(1, len(X_tr))),
            shuffle=True,
        )

        self.net_ = _LSTMNet(input_dim=X_scaled.shape[1], hidden_dim=self.hidden_dim, dropout=self.dropout)
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=2e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))
        loss_fn = nn.MSELoss()

        best_loss = float("inf")
        best_state = copy.deepcopy(self.net_.state_dict())
        patience = 6
        no_improve = 0

        for _ in range(self.epochs):
            self.net_.train()
            for bx, by in loader:
                optimizer.zero_grad()
                preds = self.net_(bx)
                loss = loss_fn(preds, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            if len(X_es) > 0:
                self.net_.eval()
                with torch.no_grad():
                    es_loss = float(loss_fn(self.net_(torch.from_numpy(X_es)), torch.from_numpy(y_es)).item())
                if es_loss < best_loss - 1e-4:
                    best_loss = es_loss
                    best_state = copy.deepcopy(self.net_.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break
            else:
                best_state = copy.deepcopy(self.net_.state_dict())

        self.net_.load_state_dict(best_state)
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler_.transform(X_arr).astype(np.float32)
        X_seq = self.build_sequences(X_scaled)
        self.net_.eval()
        preds_chunks = []
        with torch.no_grad():
            for start in range(0, len(X_seq), 2048):
                xb = torch.from_numpy(X_seq[start : start + 2048])
                preds_chunks.append(self.net_(xb).cpu().numpy())
        preds_scaled = np.concatenate(preds_chunks, axis=0) if preds_chunks else np.array([], dtype=np.float32)
        return preds_scaled * self.y_std_ + self.y_mean_


class RidgeBoostingEnsemble(BaseEstimator, RegressorMixin):
    """Hybrid linear + gradient-boosted ensemble combining regularized RidgeCV with HistGradientBoosting."""

    def __init__(self, ridge_weight: float = 0.5, max_iter: int = 200, learning_rate: float = 0.05):
        self.ridge_weight = ridge_weight
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.ridge_ = None
        self.hgb_ = None

    def fit(self, X, y):
        self.ridge_ = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=[1.0, 10.0, 100.0, 500.0, 1000.0, 2500.0, 5000.0]),
        )
        self.hgb_ = HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=42,
        )
        self.ridge_.fit(X, y)
        self.hgb_.fit(X, y)
        return self

    def predict(self, X):
        w = float(self.ridge_weight)
        return w * self.ridge_.predict(X) + (1.0 - w) * self.hgb_.predict(X)
