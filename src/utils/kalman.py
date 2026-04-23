"""
Kalman Filter — Price Trend & Noise Separation
State vector: [price, velocity, acceleration]
Uses constant-acceleration (CA) kinematic model.
"""

import numpy as np
import pandas as pd


class KalmanPriceFilter:
    """
    3-state Kalman Filter for financial time series.

    State:   x = [price, velocity, acceleration]
    Model:   x_t = F @ x_{t-1} + w_t,  w ~ N(0, Q)
             z_t = H @ x_t + v_t,       v ~ N(0, R)
    """

    def __init__(self, dt: float = 1.0,
                 process_noise: float = 1e-4,
                 measurement_noise: float = 1e-2):
        self.dt = dt
        self.q  = process_noise
        self.r  = measurement_noise

        # State transition matrix (constant-acceleration)
        self.F = np.array([
            [1, dt, 0.5 * dt**2],
            [0,  1,          dt],
            [0,  0,           1],
        ], dtype=np.float64)

        # Observation matrix (we only observe price)
        self.H = np.array([[1, 0, 0]], dtype=np.float64)

        # Process noise covariance Q (position-focused)
        G = np.array([[0.5 * dt**2], [dt], [1]], dtype=np.float64)
        self.Q = (self.q**2) * (G @ G.T)

        # Measurement noise covariance R
        self.R = np.array([[self.r**2]], dtype=np.float64)

        # Initial state
        self.x = np.zeros((3, 1), dtype=np.float64)  # [price, vel, acc]
        self.P = np.eye(3, dtype=np.float64) * 1.0   # initial covariance

    def reset(self, initial_price: float):
        self.x = np.array([[initial_price], [0.0], [0.0]], dtype=np.float64)
        self.P = np.eye(3, dtype=np.float64) * 1.0

    def predict(self):
        """Predict step."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy(), self.P.copy()

    def update(self, z: float):
        """Update (correction) step with observation z (price)."""
        z_arr = np.array([[z]], dtype=np.float64)
        # Innovation
        y = z_arr - self.H @ self.x
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        # State update
        self.x = self.x + K @ y
        # Covariance update (Joseph form — numerically stable)
        I_KH = np.eye(3) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x.copy(), self.P.copy(), y[0, 0], S[0, 0]

    def step(self, z: float):
        """One full predict+update step. Returns feature dict."""
        self.predict()
        x, P, innovation, S = self.update(z)
        return {
            "kalman_price":        x[0, 0],
            "kalman_velocity":     x[1, 0],
            "kalman_acceleration": x[2, 0],
            "kalman_residual":     innovation,
            "kalman_uncertainty":  P[0, 0],   # price variance
            "kalman_innovation_std": np.sqrt(max(S, 1e-12)),
        }


def apply_kalman_filter(close_series: pd.Series,
                        process_noise: float = 1e-4,
                        measurement_noise: float = 1e-2,
                        dt: float = 1.0) -> pd.DataFrame:
    """
    Apply Kalman filter to a price series.

    Parameters
    ----------
    close_series : pd.Series   Price (close) series, sorted ascending.
    process_noise : float      Process noise scaling (Q).
    measurement_noise : float  Measurement noise (R).
    dt : float                 Time step between observations.

    Returns
    -------
    pd.DataFrame with Kalman features indexed like close_series.
    """
    kf = KalmanPriceFilter(dt=dt,
                           process_noise=process_noise,
                           measurement_noise=measurement_noise)

    prices = close_series.values
    kf.reset(prices[0])

    records = []
    for price in prices:
        rec = kf.step(price)
        records.append(rec)

    df = pd.DataFrame(records, index=close_series.index)
    return df
