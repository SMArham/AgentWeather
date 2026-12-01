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
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


class SarimaxForecaster(BaseEstimator, RegressorMixin):
    """Statistical SARIMAX wrapper compatible with scikit-learn predict() interface."""

    def __init__(self, order=(1, 0, 1), max_train_points: int = 240):
        self.order = order
        self.max_train_points = max_train_points
        self.mean_val_ = 0.0
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.mean_val_ = float(np.mean(y_arr))
        # Use recent window for fast, stable SARIMAX state estimation
        X_sub = X_arr[-self.max_train_points:]
        y_sub = y_arr[-self.max_train_points:]
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_sub)
        try:
            model = SARIMAX(
                y_sub,
                exog=X_scaled,
                order=self.order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=50)
            # Extract exogenous regression weights for point-in-time exogenous forecasting
            n_exog = X_scaled.shape[1]
            self.coef_ = np.asarray(res.params[:n_exog], dtype=float)
            self.intercept_ = float(np.mean(y_sub - X_scaled @ self.coef_))
        except Exception:
            # Deterministic fallback to regularized OLS if SARIMAX fails to converge
            self.coef_ = np.linalg.pinv(X_scaled) @ (y_sub - self.mean_val_)
            self.intercept_ = self.mean_val_
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        X_scaled = self.scaler_.transform(X_arr)
        return self.intercept_ + X_scaled @ self.coef_


class _LSTMNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x shape: (batch, seq_len=1, input_dim)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class PyTorchLSTMRegressor(BaseEstimator, RegressorMixin):
    """Deep Learning PyTorch LSTM Regressor with StandardScaler and CPU training."""

    def __init__(self, hidden_dim: int = 32, epochs: int = 15, lr: float = 0.01, max_train_points: int = 1000):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.max_train_points = max_train_points
        self.scaler_ = StandardScaler()
        self.net_ = None

    def fit(self, X, y):
        torch.manual_seed(42)
        X_arr = np.asarray(X, dtype=np.float32)[-self.max_train_points:]
        y_arr = np.asarray(y, dtype=np.float32)[-self.max_train_points:]

        X_scaled = self.scaler_.fit_transform(X_arr).astype(np.float32)
        X_tensor = torch.from_numpy(X_scaled).unsqueeze(1)  # (N, 1, F)
        y_tensor = torch.from_numpy(y_arr)

        self.net_ = _LSTMNet(input_dim=X_scaled.shape[1], hidden_dim=self.hidden_dim)
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        self.net_.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            preds = self.net_(X_tensor)
            loss = loss_fn(preds, y_tensor)
            loss.backward()
            optimizer.step()
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler_.transform(X_arr).astype(np.float32)
        X_tensor = torch.from_numpy(X_scaled).unsqueeze(1)
        self.net_.eval()
        with torch.no_grad():
            preds = self.net_(X_tensor).cpu().numpy()
        return preds
