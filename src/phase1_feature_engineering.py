"""
Phase 1: Professional Feature Engineering
Produces 130+ features from M1 bars + tick microstructure data.
Output: features_matrix.parquet
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    BARS_CLEAN_PKL, TICK_FEATURES_PKL, FEATURES_MATRIX_PKL,
    ROLLING_WINDOWS, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_STD_MULT, ATR_PERIOD, SESSIONS
)


# ??? Helpers ?????????????????????????????????????????????????????????????????

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def _rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's Moving Average (used in ATR, RSI)."""
    return series.ewm(alpha=1.0 / period, adjust=False).mean()

def _true_range(df: pd.DataFrame) -> pd.Series:
    h, l, pc = df["high"], df["low"], df["close"].shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)

def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return _rma(_true_range(df), period)

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = _rma(gain, period)
    avg_loss = _rma(loss, period)
    rs   = avg_gain / (avg_loss + 1e-9)
    return 100.0 - 100.0 / (1.0 + rs)

def _bollinger(series: pd.Series, window: int, mult: float = 2.0):
    sma   = series.rolling(window).mean()
    std   = series.rolling(window).std()
    upper = sma + mult * std
    lower = sma - mult * std
    pctb  = (series - lower) / (upper - lower + 1e-9)
    return upper, lower, pctb

def _stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3):
    hh  = df["high"].rolling(k_period).max()
    ll  = df["low"].rolling(k_period).min()
    k   = 100 * (df["close"] - ll) / (hh - ll + 1e-9)
    d   = k.rolling(d_period).mean()
    return k, d

def _cci(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp  = (df["high"] + df["low"] + df["close"]) / 3.0
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad + 1e-9)

def _obv(df: pd.DataFrame) -> pd.Series:
    sign = np.sign(df["close"].diff().fillna(0))
    return (df["tick_volume"] * sign).cumsum()

def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr   = _true_range(df)
    dm_p = (df["high"].diff().clip(lower=0)).where(
             df["high"].diff() > -df["low"].diff(), 0)
    dm_m = (-df["low"].diff().clip(upper=0)).where(
             -df["low"].diff() > df["high"].diff(), 0)
    atr_s = _rma(tr, period)
    di_p  = 100 * _rma(dm_p, period) / (atr_s + 1e-9)
    di_m  = 100 * _rma(dm_m, period) / (atr_s + 1e-9)
    dx    = 100 * (di_p - di_m).abs() / (di_p + di_m + 1e-9)
    return _rma(dx, period)

def _mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp      = (df["high"] + df["low"] + df["close"]) / 3.0
    raw_mf  = tp * df["tick_volume"]
    pos_mf  = raw_mf.where(tp > tp.shift(1), 0).rolling(period).sum()
    neg_mf  = raw_mf.where(tp < tp.shift(1), 0).rolling(period).sum()
    return 100 - 100 / (1 + pos_mf / (neg_mf + 1e-9))

def _hurst_exponent(series: np.ndarray, min_lag: int = 2, max_lag: int = 100) -> float:
    """Hurst exponent via R/S analysis."""
    lags, rs_vals = [], []
    for lag in range(min_lag, min(max_lag, len(series) // 2)):
        n_segments = len(series) // lag
        if n_segments < 2:
            continue
        rs_list = []
        for i in range(n_segments):
            seg = series[i * lag: (i + 1) * lag]
            mean = np.mean(seg)
            deviations = np.cumsum(seg - mean)
            r = np.max(deviations) - np.min(deviations)
            s = np.std(seg, ddof=1)
            if s > 0:
                rs_list.append(r / s)
        if rs_list:
            lags.append(np.log(lag))
            rs_vals.append(np.log(np.mean(rs_list)))
    if len(lags) < 2:
        return 0.5
    h = np.polyfit(lags, rs_vals, 1)[0]
    return float(np.clip(h, 0.0, 1.0))

def _rolling_hurst(series: pd.Series, window: int = 200,
                   step: int = 100) -> pd.Series:
    """
    Rolling Hurst exponent — subsampled every `step` bars then forward-filled.
    ~100x faster than computing every bar.
    """
    vals   = series.values
    n      = len(vals)
    result = np.full(n, np.nan)
    # Only compute at every `step`-th bar to save time
    for i in range(window, n, step):
        result[i] = _hurst_exponent(vals[i - window: i])
    # Forward-fill the gaps
    out = pd.Series(result, index=series.index)
    out = out.ffill().bfill()
    return out

def _garman_klass_vol(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Garman-Klass volatility estimator."""
    log_hl = np.log(df["high"] / df["low"])
    log_co = np.log(df["close"] / df["open"])
    gk = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
    m = gk.rolling(window).mean().values
    return pd.Series(np.sqrt(np.maximum(m, 0)), index=df.index)

def _rogers_satchell_vol(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Rogers-Satchell volatility (handles drift)."""
    log_ho = np.log(df["high"] / df["open"])
    log_hc = np.log(df["high"] / df["close"])
    log_lo = np.log(df["low"]  / df["open"])
    log_lc = np.log(df["low"]  / df["close"])
    rs = log_ho * log_hc + log_lo * log_lc
    m = rs.rolling(window).mean().values
    return pd.Series(np.sqrt(np.maximum(m, 0)), index=df.index)

def _parkinson_vol(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Parkinson's high-low volatility estimator."""
    log_hl = np.log(df["high"] / df["low"])
    pk = (log_hl**2) / (4 * np.log(2))
    m = pk.rolling(window).mean().values
    return pd.Series(np.sqrt(np.maximum(m, 0)), index=df.index)

def _yang_zhang_vol(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Yang-Zhang combined volatility estimator."""
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    log_oc  = np.log(df["open"] / df["close"].shift(1))
    log_co  = np.log(df["close"] / df["open"])
    log_hl  = np.log(df["high"] / df["low"])
    log_ho  = np.log(df["high"] / df["open"])
    log_lo  = np.log(df["low"]  / df["open"])

    overnight_var = log_oc.rolling(window).var()
    open_close_var = log_co.rolling(window).var()
    rs_component = (log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)).rolling(window).mean()

    yz = overnight_var + k * open_close_var + (1 - k) * rs_component
    return pd.Series(np.sqrt(np.maximum(yz.values, 0)), index=df.index)

def _session_label(hour: int) -> int:
    """0=Asian, 1=London, 2=NewYork, 3=Overlap"""
    in_london = SESSIONS["London"][0] <= hour < SESSIONS["London"][1]
    in_ny     = SESSIONS["NewYork"][0] <= hour < SESSIONS["NewYork"][1]
    if in_london and in_ny:
        return 3
    elif in_ny:
        return 2
    elif in_london:
        return 1
    else:
        return 0

def _vwap(df: pd.DataFrame, window: int = 390) -> pd.Series:
    """Rolling VWAP (typical price × volume / cumulative volume)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    tpv = tp * df["tick_volume"]
    return tpv.rolling(window, min_periods=1).sum() / \
           df["tick_volume"].rolling(window, min_periods=1).sum()

def _max_drawdown_rolling(series: pd.Series, window: int = 20) -> pd.Series:
    """Rolling max drawdown within a window."""
    def _mdd(x):
        cummax = np.maximum.accumulate(x)
        dd = (cummax - x) / (cummax + 1e-9)
        return float(dd.max())
    return series.rolling(window).apply(_mdd, raw=True)

def _ulcer_index(series: pd.Series, window: int = 14) -> pd.Series:
    """Ulcer Index = sqrt(mean(drawdown²))."""
    cummax = series.rolling(window, min_periods=1).max()
    dd_pct = 100 * (series - cummax) / (cummax + 1e-9)
    return (dd_pct**2).rolling(window).mean().apply(np.sqrt)

def _resample_to_tf(bars: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Resample M1 OHLCV bars to a higher timeframe."""
    agg = {
        "open":        "first",
        "high":        "max",
        "low":         "min",
        "close":       "last",
        "tick_volume": "sum",
    }
    return bars.resample(tf).agg(agg).dropna()


# ??? Main Feature Builder ???????????????????????????????????????????????????

def build_features(bars: pd.DataFrame,
                   tick_feats: pd.DataFrame) -> pd.DataFrame:
    print("[BUILD] Building feature matrix...")
    df = bars.copy()
    close = df["close"].astype(np.float64)
    high  = df["high"].astype(np.float64)
    low   = df["low"].astype(np.float64)
    open_ = df["open"].astype(np.float64)

    feats = pd.DataFrame(index=df.index)

    # ?? 1. Price Action ??????????????????????????????????????????????????????
    print("   [1/7] Price action features...")
    feats["log_return"]    = np.log(close / close.shift(1))
    feats["range_pct"]     = (high - low) / (close + 1e-9)
    hl                     = (high - low).clip(lower=1e-9)
    feats["body_ratio"]    = (close - open_).abs() / hl
    feats["upper_shadow"]  = (high - pd.concat([open_, close], axis=1).max(axis=1)) / hl
    feats["lower_shadow"]  = (pd.concat([open_, close], axis=1).min(axis=1) - low) / hl
    feats["gap"]           = open_ - close.shift(1)
    feats["gap_pct"]       = feats["gap"] / (close.shift(1) + 1e-9)

    # Volatility estimators
    feats["parkinson_vol"]      = _parkinson_vol(df, 14)
    feats["garman_klass_vol"]   = _garman_klass_vol(df, 14)
    feats["rogers_satchell_vol"]= _rogers_satchell_vol(df, 14)
    feats["yang_zhang_vol"]     = _yang_zhang_vol(df, 14)

    # ATR
    atr14 = _atr(df, ATR_PERIOD)
    feats["atr_14"]        = atr14
    feats["atr_pct"]       = atr14 / (close + 1e-9)

    # ?? 2. Technical Indicators ?????????????????????????????????????????????
    print("   [2/7] Technical indicators (multi-window)...")
    for w in ROLLING_WINDOWS:
        # SMA & EMA
        feats[f"sma_{w}"]    = close.rolling(w).mean()
        feats[f"ema_{w}"]    = _ema(close, w)
        feats[f"close_sma_{w}_ratio"] = close / (feats[f"sma_{w}"] + 1e-9)
        feats[f"close_ema_{w}_ratio"] = close / (feats[f"ema_{w}"] + 1e-9)

        # RSI
        if w <= 50:  # RSI for shorter windows only
            feats[f"rsi_{w}"] = _rsi(close, w)

        # Bollinger Bands
        bbu, bbl, bbpctb = _bollinger(close, w, BB_STD_MULT)
        feats[f"bb_upper_{w}"]  = bbu
        feats[f"bb_lower_{w}"]  = bbl
        feats[f"bb_pctb_{w}"]   = bbpctb
        feats[f"bb_width_{w}"]  = (bbu - bbl) / (feats[f"sma_{w}"] + 1e-9)

        # ATR at multiple windows
        feats[f"atr_{w}"]       = _atr(df, w)

        # Rolling statistics of returns
        ret_ser = feats["log_return"]
        feats[f"rolling_std_{w}"]  = ret_ser.rolling(w).std()
        feats[f"rolling_skew_{w}"] = ret_ser.rolling(w).skew()
        feats[f"rolling_kurt_{w}"] = ret_ser.rolling(w).kurt()

    # MACD
    feats["macd"]         = _ema(close, MACD_FAST) - _ema(close, MACD_SLOW)
    feats["macd_signal"]  = _ema(feats["macd"], MACD_SIGNAL)
    feats["macd_hist"]    = feats["macd"] - feats["macd_signal"]

    # ADX
    feats["adx_14"]       = _adx(df, 14)

    # CCI
    feats["cci_14"]       = _cci(df, 14)

    # Williams %R
    feats["williams_r"]   = -100 * (
        high.rolling(14).max() - close
    ) / (high.rolling(14).max() - low.rolling(14).min() + 1e-9)

    # Stochastic
    stoch_k, stoch_d = _stochastic(df, 14, 3)
    feats["stoch_k"] = stoch_k
    feats["stoch_d"] = stoch_d

    # MFI
    feats["mfi_14"] = _mfi(df, 14)

    # OBV
    feats["obv"] = _obv(df)
    feats["obv_sma_ratio"] = feats["obv"] / (feats["obv"].rolling(20).mean() + 1e-9)

    # ?? 3. Volume Features ??????????????????????????????????????????????????
    print("   [3/7] Volume features...")
    vol = df["tick_volume"].astype(np.float64)
    feats["volume"]          = vol
    feats["volume_sma_ratio"]= vol / (vol.rolling(20).mean() + 1e-9)
    feats["volume_momentum"] = vol / (vol.shift(5) + 1e-9) - 1.0
    feats["volume_zscore"]   = (vol - vol.rolling(20).mean()) / \
                               (vol.rolling(20).std() + 1e-9)
    feats["vwap"]            = _vwap(df)
    feats["close_vwap_ratio"]= close / (feats["vwap"] + 1e-9)
    feats["price_vol_corr"]  = feats["log_return"].rolling(20).corr(
                               vol.pct_change().fillna(0))
    feats["spread_raw"]      = df["spread"].astype(np.float32)

    # ?? 4. Statistical & Fractal Features ??????????????????????????????????
    print("   [4/7] Statistical & fractal features...")
    ret = feats["log_return"]
    # Vectorized autocorrelation via numpy (much faster than rolling apply+pd.Series)
    def _np_autocorr(arr: np.ndarray, lag: int) -> float:
        if len(arr) <= lag + 1:
            return 0.0
        x = arr[:-lag] - arr[:-lag].mean()
        y = arr[lag:]  - arr[lag:].mean()
        denom = np.std(arr[:-lag]) * np.std(arr[lag:])
        return float(np.dot(x, y) / (len(x) * denom)) if denom > 1e-10 else 0.0

    feats["autocorr_1"] = ret.rolling(30).apply(
        lambda x: _np_autocorr(x, 1), raw=True)
    feats["autocorr_5"] = ret.rolling(60).apply(
        lambda x: _np_autocorr(x, 5), raw=True)
    feats["max_dd_20"]       = _max_drawdown_rolling(close, 20)
    feats["ulcer_index"]     = _ulcer_index(close, 14)

    # Hurst (expensive — compute on 200-bar rolling)
    print("      Computing rolling Hurst exponent (slow)...")
    feats["hurst"]           = _rolling_hurst(close, 200)

    # ?? 5. Time / Session Features ??????????????????????????????????????????
    print("   [5/7] Time & session features...")
    feats["hour"]        = df.index.hour.astype(np.int8)
    feats["minute"]      = df.index.minute.astype(np.int8)
    feats["dow"]         = df.index.dayofweek.astype(np.int8)
    # Vectorized session labeling (avoids slow .apply)
    hour_arr = df.index.hour
    in_london = (hour_arr >= SESSIONS["London"][0])  & (hour_arr < SESSIONS["London"][1])
    in_ny     = (hour_arr >= SESSIONS["NewYork"][0]) & (hour_arr < SESSIONS["NewYork"][1])
    sess = np.zeros(len(hour_arr), dtype=np.int8)
    sess[in_london & ~in_ny]  = 1
    sess[in_ny     & ~in_london] = 2
    sess[in_london & in_ny]   = 3
    feats["session"] = sess
    feats["hour_sin"]    = np.sin(2 * np.pi * df.index.hour / 24)
    feats["hour_cos"]    = np.cos(2 * np.pi * df.index.hour / 24)
    feats["dow_sin"]     = np.sin(2 * np.pi * df.index.dayofweek / 5)
    feats["dow_cos"]     = np.cos(2 * np.pi * df.index.dayofweek / 5)
    feats["is_london"]   = (
        (df.index.hour >= SESSIONS["London"][0]) &
        (df.index.hour <  SESSIONS["London"][1])
    ).astype(np.int8)
    feats["is_ny"]       = (
        (df.index.hour >= SESSIONS["NewYork"][0]) &
        (df.index.hour <  SESSIONS["NewYork"][1])
    ).astype(np.int8)

    # ?? 6. Multi-Timeframe Features ?????????????????????????????????????????
    print("   [6/7] Multi-timeframe aggregation...")
    tf_map = {"M5": "5min", "M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h"}

    for tf_name, tf_rule in tf_map.items():
        tf_df = _resample_to_tf(df, tf_rule)
        tf_ret = np.log(tf_df["close"] / tf_df["close"].shift(1))
        tf_atr = _atr(tf_df, 14)
        tf_rsi = _rsi(tf_df["close"], 14)
        _, _, tf_pctb = _bollinger(tf_df["close"], 20, 2.0)

        # Forward-fill to M1 index
        tf_feats = pd.DataFrame({
            f"ret_{tf_name}":   tf_ret,
            f"atr_{tf_name}":   tf_atr,
            f"rsi_{tf_name}":   tf_rsi,
            f"bb_pctb_{tf_name}": tf_pctb,
        }, index=tf_df.index)

        tf_feats = tf_feats.reindex(df.index, method="ffill")
        for col in tf_feats.columns:
            feats[col] = tf_feats[col].values

    # ?? 7. Merge Tick Microstructure ????????????????????????????????????????
    print("   [7/7] Merging tick microstructure features...")
    if tick_feats is not None and len(tick_feats) > 0:
        tick_aligned = tick_feats.reindex(feats.index)
        for col in tick_feats.columns:
            feats[f"tick_{col}"] = tick_aligned[col].values
    else:
        print("   [WARN]  No tick features to merge — skipping.")

    # ?? Finalize ?????????????????????????????????????????????????????????????
    # Add raw OHLCV for labeling reference (drop later before model training)
    feats["close"] = close.values
    feats["high"]  = high.values
    feats["low"]   = low.values

    # Replace inf with NaN then forward-fill
    feats.replace([np.inf, -np.inf], np.nan, inplace=True)
    feats.ffill(inplace=True)
    feats.bfill(inplace=True)
    feats.fillna(0, inplace=True)

    # Cast float64 ? float32 to save RAM
    for col in feats.select_dtypes(include=[np.float64]).columns:
        feats[col] = feats[col].astype(np.float32)

    print(f"\n   Feature matrix shape: {feats.shape}")
    feats.to_parquet(FEATURES_MATRIX_PKL, index=True)
    print(f"   Saved ? {FEATURES_MATRIX_PKL}")
    return feats


def run():
    print("\n" + "=" * 60)
    print("  PHASE 1: FEATURE ENGINEERING")
    print("=" * 60)

    bars = pd.read_parquet(BARS_CLEAN_PKL)

    if TICK_FEATURES_PKL.exists():
        tick_feats = pd.read_parquet(TICK_FEATURES_PKL)
    else:
        print("  [WARN]  tick_features.parquet not found — run Phase 0 first.")
        tick_feats = None

    feats = build_features(bars, tick_feats)
    print(f"\n[OK] Phase 1 complete — {feats.shape[1]} features built.")
    return feats


if __name__ == "__main__":
    run()
