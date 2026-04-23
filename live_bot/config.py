"""
Live Trading Bot - Configuration
"""
from pathlib import Path

BASE_DIR = Path(__file__).parent.absolute()
MODELS_DIR = BASE_DIR / "models"

# ─── MT5 Settings ─────────────────────────────────────────────────────────────
SYMBOL = "XAUUSD"
TIMEFRAME = "M1"         # M1 timeframe as used in training
MAGIC_NUMBER = 777999    # Unique ID for the bot's trades
INITIAL_LOT_SIZE = 0.01  # Hardcoded initial lot per user request
MAX_POSITIONS = 1        # Only hold 1 direction at a time

# ─── Feature Window Settings ──────────────────────────────────────────────────
# We need at least 200 bars for SMA_200 + 30 bars for LSTM sequence
# So we fetch 300 bars from MT5 at a time to be safe
FETCH_BARS = 300

# ─── Model Thresholds ─────────────────────────────────────────────────────────
# Matches phase5_ensemble.py
SIGNAL_BUY_THRESH = 0.65
SIGNAL_SELL_THRESH = 0.65
SIGNAL_CPD_MAX_PROB = 0.30
MIN_HOLD_BARS = 5        # From backtest: minimum bars to hold before reversing

# ─── Feature Engineering Settings (Copied from Training Config) ───────────────
ROLLING_WINDOWS    = [5, 14, 21, 50, 100, 200]
MACD_FAST          = 12
MACD_SLOW          = 26
MACD_SIGNAL        = 9
BB_STD_MULT        = 2.0
ATR_PERIOD         = 14
RSI_PERIODS        = [14, 21]

# Kalman Filter
KALMAN_PROCESS_NOISE    = 1e-4
KALMAN_MEASUREMENT_NOISE = 1e-2
KALMAN_DT               = 1.0

# Hidden Markov Model
HMM_N_STATES       = 4

# Gaussian Mixture Model
GMM_N_COMPONENTS   = 5

# Particle Filter
PF_N_PARTICLES     = 1000
PF_PHI             = 0.97
PF_SIGMA_ETA       = 0.20
PF_RESAMPLE_THRESH = 0.5

# LSTM
LSTM_SEQ_LEN       = 30
LSTM_HIDDEN_DIM    = 64
LSTM_NUM_LAYERS    = 1

# Session mapping
SESSIONS = {
    "Asian":   (0,  8),
    "London":  (7, 16),
    "NewYork": (12, 21),
}
