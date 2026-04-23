"""
XAUUSD Quantum Prediction Engine — Central Configuration
All hyperparameters, paths, and constants in one place.
"""

import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(r"d:\Dev\Trading\datatickbar")
DATA_DIR    = BASE_DIR / "data"
MODEL_DIR   = BASE_DIR / "models"
REPORT_DIR  = BASE_DIR / "reports"
SRC_DIR     = BASE_DIR / "src"

RAW_BARS_CSV  = BASE_DIR / "XAUUSD_mt5_bars.csv"
RAW_TICKS_CSV = BASE_DIR / "XAUUSD_mt5_ticks.csv"

# Phase 0 outputs
TICK_FEATURES_PKL  = DATA_DIR / "tick_features.parquet"
BARS_CLEAN_PKL     = DATA_DIR / "bars_clean.parquet"

# Phase 1 output
FEATURES_MATRIX_PKL = DATA_DIR / "features_matrix.parquet"

# Phase 2 output
MATH_FEATURES_PKL = DATA_DIR / "math_model_features.parquet"

# Phase 3 output
LABELED_DATASET_PKL = DATA_DIR / "labeled_dataset.parquet"

# Phase 4/5 outputs
LSTM_PRED_PKL   = DATA_DIR / "lstm_predictions.parquet"
ENSEMBLE_PKL    = DATA_DIR / "ensemble_predictions.parquet"

# Create directories
for d in [DATA_DIR, MODEL_DIR, REPORT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Random Seed ──────────────────────────────────────────────────────────────
SEED = 42

# ─── Phase 0: Tick Aggregation ────────────────────────────────────────────────
TICK_CHUNK_SIZE    = 500_000      # rows per chunk (~500MB)
TICK_COL_NAMES     = ["date", "time", "bid", "ask", "last", "flags"]
BARS_COL_NAMES     = ["date", "time", "open", "high", "low", "close",
                       "tick_volume", "real_volume", "spread"]

# ─── Phase 1: Feature Engineering ─────────────────────────────────────────────
# Rolling windows for multi-period features
ROLLING_WINDOWS    = [5, 14, 21, 50, 100, 200]

# MACD periods
MACD_FAST          = 12
MACD_SLOW          = 26
MACD_SIGNAL        = 9

# Bollinger Bands multiplier
BB_STD_MULT        = 2.0

# ATR period
ATR_PERIOD         = 14

# RSI periods
RSI_PERIODS        = [14, 21]

# ─── Phase 2: Math Models ─────────────────────────────────────────────────────

# Kalman Filter
KALMAN_PROCESS_NOISE    = 1e-4    # Q covariance scale
KALMAN_MEASUREMENT_NOISE = 1e-2  # R covariance scale
KALMAN_DT               = 1.0    # time step (1 bar)

# Hidden Markov Model
HMM_N_STATES       = 4
HMM_COVARIANCE_TYPE = "full"
HMM_N_ITER         = 200
HMM_TOL            = 1e-4

# Gaussian Mixture Model
GMM_N_COMPONENTS   = 5
GMM_COVARIANCE_TYPE = "full"
GMM_MAX_ITER       = 200

# Change Point Detection
CPD_MODEL          = "rbf"        # cost model: rbf, l2, l1, normal
CPD_PEN_VALUE      = 3            # BIC penalty multiplier
CPD_MIN_SIZE       = 60           # minimum segment size (bars)
# BOCPD hazard rate (expected regime length in bars)
BOCPD_HAZARD       = 1 / 500.0

# Particle Filter
PF_N_PARTICLES     = 1000
PF_PHI             = 0.97         # AR(1) persistence of log-vol
PF_SIGMA_ETA       = 0.20         # volatility of log-vol innovations
PF_RESAMPLE_THRESH = 0.5          # ESS threshold for resampling

# ─── Phase 3: Labeling ────────────────────────────────────────────────────────
# Triple Barrier
TB_ATR_MULT_PROFIT  = 1.5         # profit barrier = ATR × mult
TB_ATR_MULT_STOP    = 1.0         # stop barrier   = ATR × mult
TB_MAX_HOLDING      = 60          # bars (60 min for M1)
TB_ATR_PERIOD       = 14

# Fixed-horizon labels
FH_HORIZONS         = [5, 15, 60]

# Trend-strength DC threshold
DC_ATR_MULT         = 0.5

# ─── Phase 4: LSTM ────────────────────────────────────────────────────────────
LSTM_SEQ_LEN        = 30          # lookback bars (30→60 on GPU; 30 saves 2× memory)
LSTM_BATCH_SIZE     = 512         # larger batch = more GPU/CPU utilization
LSTM_EPOCHS         = 50
LSTM_PATIENCE       = 8
LSTM_LR             = 1e-3
LSTM_WEIGHT_DECAY   = 1e-4
LSTM_HIDDEN_DIM     = 64          # 128 on GPU; 64 is 4× faster on CPU
LSTM_NUM_LAYERS     = 1          # 2 on GPU; 1 layer = 2× faster on CPU
LSTM_DROPOUT        = 0.3
LSTM_FOCAL_GAMMA    = 2.0

# Max training sequences per fold (stratified sampling).
# Caps CPU training time to ~10-15 min/fold instead of 58 min/epoch.
# Set None to disable (full data, needed if using GPU).
LSTM_MAX_TRAIN_SEQ  = 50_000      # ~4-6h total on 8-core CPU; set None for GPU

# Walk-forward splits (year boundaries)
WF_SPLITS = [
    ("2015-01-01", "2018-01-01", "2019-01-01"),
    ("2015-01-01", "2019-01-01", "2020-01-01"),
    ("2015-01-01", "2020-01-01", "2021-01-01"),
    ("2015-01-01", "2021-01-01", "2023-01-01"),
    ("2015-01-01", "2023-01-01", "2026-01-01"),
]

# Feature correlation filter threshold
CORR_THRESHOLD      = 0.95

# ─── Phase 5: Ensemble ────────────────────────────────────────────────────────
# XGBoost base model
XGB_PARAMS = {
    "n_estimators":     500,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder": False,
    "eval_metric":      "mlogloss",
    "random_state":     SEED,
    "n_jobs":           -1,
    "tree_method":      "hist",
}

# Meta-learner thresholds for signal generation
SIGNAL_BUY_THRESH   = 0.65
SIGNAL_SELL_THRESH  = 0.65
SIGNAL_CPD_MAX_PROB = 0.30

# ─── Phase 6: Backtest ────────────────────────────────────────────────────────
BACKTEST_SLIPPAGE   = 2           # extra points on top of spread
BACKTEST_COMMISSION = 7.0         # USD per lot round-trip
BACKTEST_LOT_SIZE   = 0.1
BACKTEST_SESSIONS   = ["London", "NewYork"]  # sessions to trade

# Session UTC hour ranges
SESSIONS = {
    "Asian":   (0,  8),
    "London":  (7, 16),
    "NewYork": (12, 21),
}
