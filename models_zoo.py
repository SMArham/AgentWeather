"""
Custom Model Wrappers for AgentWeather 3-Family Tournament:
1. Statistical Time-Series: SarimaxForecaster (statsmodels SARIMAX)
2. Deep Learning: PyTorchLSTMRegressor (torch.nn.LSTM)
"""
import warnings
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


class SarimaxForecaster(BaseEstimator, RegressorMixin):
    """Statistical SARIMAX wrapper compatible with scikit-learn predict() interface."""

    def __init__(self, order=(1, 0, 1), max_train_points: int = 900, n_components: int = 12):
        self.order = order
        self.max_train_points = max_train_points
        self.n_components = n_components
        self.mean_val_ = 0.0
        self.coef_ = None
        self.intercept_ = 0.0
        self.pca_ = None

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        # Sample evenly across training history so all four seasons remain represented without O(T^2) slowdown
        step = max(1, len(X_arr) // self.max_train_points)
        X_sub = X_arr[::step]
        y_sub = y_arr[::step]
        self.mean_val_ = float(np.mean(y_sub))
        y_centered = y_sub - self.mean_val_

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_sub)
        n_comp = max(1, min(self.n_components, X_scaled.shape[1], len(X_scaled) - 2))
        self.pca_ = PCA(n_components=n_comp)
        Z_train = self.pca_.fit_transform(X_scaled)

        try:
            model = SARIMAX(
                y_centered,
                exog=Z_train,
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
            self.intercept_ = float(np.mean(y_sub - Z_train @ self.coef_))
        except Exception:
            gram = Z_train.T @ Z_train + 50.0 * np.eye(n_comp)
            self.coef_ = np.linalg.solve(gram, Z_train.T @ y_centered)
            self.intercept_ = self.mean_val_
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        Z_pred = self.pca_.transform(self.scaler_.transform(X_arr))
        return self.intercept_ + Z_pred @ self.coef_


class _LSTMNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x shape: (batch, seq_len=1, input_dim)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class PyTorchLSTMRegressor(BaseEstimator, RegressorMixin):
    """Deep Learning PyTorch LSTM Regressor with train-only X/y standardization and CPU training."""

    def __init__(self, hidden_dim: int = 48, epochs: int = 55, lr: float = 0.01, max_train_points: int = 20000):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.max_train_points = max_train_points
        self.scaler_ = StandardScaler()
        self.y_mean_ = 0.0
        self.y_std_ = 1.0
        self.net_ = None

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

        X_tensor = torch.from_numpy(X_scaled).unsqueeze(1)  # (N, 1, F)
        y_tensor = torch.from_numpy(y_scaled)

        self.net_ = _LSTMNet(input_dim=X_scaled.shape[1], hidden_dim=self.hidden_dim)
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))
        loss_fn = nn.MSELoss()

        self.net_.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            preds = self.net_(X_tensor)
            loss = loss_fn(preds, y_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler_.transform(X_arr).astype(np.float32)
        X_tensor = torch.from_numpy(X_scaled).unsqueeze(1)
        self.net_.eval()
        with torch.no_grad():
            preds_scaled = self.net_(X_tensor).cpu().numpy()
        return preds_scaled * self.y_std_ + self.y_mean_
