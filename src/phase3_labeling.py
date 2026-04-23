"""
Phase 3: Intelligent Labeling
- Triple Barrier Method (López de Prado)
- Fixed-horizon labels (5, 15, 60 bars)
- Trend-strength via Directional Change
- Meta-labels
Output: labeled_dataset.parquet
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    FEATURES_MATRIX_PKL, MATH_FEATURES_PKL, LABELED_DATASET_PKL,
    TB_ATR_MULT_PROFIT, TB_ATR_MULT_STOP, TB_MAX_HOLDING, TB_ATR_PERIOD,
    FH_HORIZONS, DC_ATR_MULT
)


# ??? Triple Barrier Method ????????????????????????????????????????????????????

def triple_barrier_label(close: np.ndarray,
                          high: np.ndarray,
                          low: np.ndarray,
                          atr: np.ndarray,
                          profit_mult: float = 1.5,
                          stop_mult: float = 1.0,
                          max_hold: int = 60) -> np.ndarray:
    """
    Vectorized Triple Barrier labeling.

    For bar t:
      Upper barrier: close[t] + profit_mult × ATR[t]
      Lower barrier: close[t] - stop_mult  × ATR[t]
      Vertical:      t + max_hold

    Label:
      +1 ? upper hit first (BUY wins)
      -1 ? lower hit first (SELL wins)
       0 ? vertical hit (time exit)

    Returns np.ndarray of int8 labels, length n.
    """
    n      = len(close)
    labels = np.zeros(n, dtype=np.int8)

    for t in tqdm(range(n - max_hold), desc="Triple Barrier", leave=False,
                  miniters=50000):
        price_t = close[t]
        atr_t   = atr[t]
        if atr_t <= 0 or np.isnan(atr_t):
            continue

        upper = price_t + profit_mult * atr_t
        lower = price_t - stop_mult  * atr_t

        end   = min(t + max_hold, n)
        future_high = high[t + 1: end]
        future_low  = low[t + 1:  end]

        # Find first bar where high >= upper OR low <= lower
        upper_hit = np.where(future_high >= upper)[0]
        lower_hit = np.where(future_low  <= lower)[0]

        first_upper = upper_hit[0] if len(upper_hit) > 0 else max_hold + 1
        first_lower = lower_hit[0] if len(lower_hit) > 0 else max_hold + 1

        if first_upper < first_lower:
            labels[t] = 1
        elif first_lower < first_upper:
            labels[t] = -1
        else:
            labels[t] = 0  # vertical barrier or simultaneous ? hold

    return labels


# ??? Fixed-Horizon Labels ????????????????????????????????????????????????????

def fixed_horizon_labels(close: np.ndarray,
                          horizons: list) -> dict:
    """
    Returns dict of horizon ? label array (int8).
    +1 if close[t+h] > close[t], -1 if < close[t], 0 if equal.
    """
    n = len(close)
    result = {}
    for h in horizons:
        labels = np.zeros(n, dtype=np.int8)
        labels[:n - h] = np.sign(close[h:] - close[:n - h]).astype(np.int8)
        result[f"fh_{h}_label"]  = labels
        # Also regression target
        returns = np.zeros(n, dtype=np.float32)
        returns[:n - h] = (close[h:] - close[:n - h]) / (close[:n - h] + 1e-9)
        result[f"fh_{h}_return"] = returns
    return result


# ??? Trend-Strength via Directional Change ???????????????????????????????????

def dc_trend_labels(close: np.ndarray,
                     atr: np.ndarray,
                     dc_mult: float = 0.5) -> np.ndarray:
    """
    Directional Change (DC) event-driven trend labeling.

    For each bar:
      ±2 = strong trend (move > 2? from last confirmed extreme)
      ±1 = weak trend   (move > ?)
       0 = ranging

    ? = dc_mult × ATR (adaptive threshold)
    """
    n = len(close)
    labels = np.zeros(n, dtype=np.int8)

    extreme_high = close[0]
    extreme_low  = close[0]
    trend_dir    = 0  # +1 or -1

    for t in range(1, n):
        theta = dc_mult * atr[t] if atr[t] > 0 else 1.0
        price = close[t]

        if trend_dir >= 0:
            if price > extreme_high:
                extreme_high = price
                extreme_low  = price
            move_down = (extreme_high - price) / (extreme_high + 1e-9)
            if move_down > 2 * theta:
                labels[t] = -2
                trend_dir  = -1
                extreme_low  = price
                extreme_high = price
            elif move_down > theta:
                labels[t] = -1
            else:
                move_up = (price - extreme_low) / (extreme_low + 1e-9)
                if move_up > 2 * theta:
                    labels[t] = 2
                elif move_up > theta:
                    labels[t] = 1
        else:
            if price < extreme_low:
                extreme_low  = price
                extreme_high = price
            move_up = (price - extreme_low) / (extreme_low + 1e-9)
            if move_up > 2 * theta:
                labels[t] = 2
                trend_dir  = 1
                extreme_high = price
                extreme_low  = price
            elif move_up > theta:
                labels[t] = 1
            else:
                move_down = (extreme_high - price) / (extreme_high + 1e-9)
                if move_down > 2 * theta:
                    labels[t] = -2
                elif move_down > theta:
                    labels[t] = -1

    return labels


# ??? Meta-Labels ?????????????????????????????????????????????????????????????

def meta_labels(primary_labels: np.ndarray,
                actual_labels: np.ndarray) -> np.ndarray:
    """
    Binary meta-label: 1 if primary signal is correct, 0 otherwise.
    Requires primary_labels and actual_labels to be in {-1, 0, +1}.
    Meta-label is 0 when primary says HOLD (0).
    """
    meta = np.zeros(len(primary_labels), dtype=np.int8)
    for i in range(len(primary_labels)):
        if primary_labels[i] != 0:
            meta[i] = int(primary_labels[i] == actual_labels[i])
    return meta


# ??? Main ????????????????????????????????????????????????????????????????????

def run():
    print("\n" + "=" * 60)
    print("  PHASE 3: INTELLIGENT LABELING")
    print("=" * 60)

    print("[LOAD] Loading features...")
    feats      = pd.read_parquet(FEATURES_MATRIX_PKL)
    math_feats = pd.read_parquet(MATH_FEATURES_PKL)

    # Merge feature sets
    full = pd.concat([feats, math_feats], axis=1)
    full = full[~full.index.duplicated(keep="last")]
    full.replace([np.inf, -np.inf], np.nan, inplace=True)
    full.ffill(inplace=True)
    full.fillna(0, inplace=True)

    close = full["close"].values.astype(np.float64)
    high  = full["high"].values.astype(np.float64)
    low   = full["low"].values.astype(np.float64)

    # ATR for barrier sizing
    if "atr_14" in full.columns:
        atr = full["atr_14"].values.astype(np.float64)
    else:
        # Compute simple ATR proxy
        hl = np.abs(high - low)
        atr = pd.Series(hl).rolling(TB_ATR_PERIOD).mean().fillna(
            pd.Series(hl).mean()).values

    # ?? Triple Barrier ???????????????????????????????????????????????????????
    print("\n[1/4] Triple Barrier Method (López de Prado)...")
    tb_labels = triple_barrier_label(
        close, high, low, atr,
        profit_mult=TB_ATR_MULT_PROFIT,
        stop_mult=TB_ATR_MULT_STOP,
        max_hold=TB_MAX_HOLDING,
    )
    full["tb_label"] = tb_labels

    buy_pct  = np.mean(tb_labels == 1)  * 100
    sell_pct = np.mean(tb_labels == -1) * 100
    hold_pct = np.mean(tb_labels == 0)  * 100
    print(f"   Distribution ? BUY: {buy_pct:.1f}%  SELL: {sell_pct:.1f}%  HOLD: {hold_pct:.1f}%")

    # ?? Fixed-Horizon Labels ?????????????????????????????????????????????????
    print("\n[2/4] Fixed-horizon labels...")
    fh = fixed_horizon_labels(close, FH_HORIZONS)
    for k, v in fh.items():
        full[k] = v

    # ?? Trend-Strength DC Labels ?????????????????????????????????????????????
    print("\n[3/4] Directional Change trend labels...")
    dc_labels = dc_trend_labels(close, atr, dc_mult=DC_ATR_MULT)
    full["dc_trend_label"] = dc_labels

    # Binarize for primary signal: +1 (up), 0 (hold), -1 (down)
    dc_binary = np.sign(dc_labels).astype(np.int8)
    full["dc_binary_label"] = dc_binary

    # ?? Meta-Labels ??????????????????????????????????????????????????????????
    print("\n[4/4] Meta-labels (signal quality filter)...")
    # Use fh_15 as the "ground truth" for primary signal quality
    tb_signal = tb_labels.copy()
    actual_15 = fh.get("fh_15_label", np.zeros(len(close), dtype=np.int8))
    full["meta_label_tb"]  = meta_labels(tb_signal, actual_15)
    full["meta_label_fh5"] = meta_labels(
        fh.get("fh_5_label", np.zeros(len(close), dtype=np.int8)), actual_15
    )

    # ?? Drop raw price cols (keep as reference) ???????????????????????????
    # Drop from model training later; keep for now
    label_cols = ["tb_label", "dc_trend_label", "dc_binary_label",
                  "meta_label_tb", "meta_label_fh5"] + \
                 [f"fh_{h}_label" for h in FH_HORIZONS] + \
                 [f"fh_{h}_return" for h in FH_HORIZONS]

    print(f"\n[CHART] Label Statistics:")
    for c in ["tb_label", "fh_5_label", "fh_15_label", "fh_60_label", "dc_binary_label"]:
        if c in full.columns:
            counts = pd.Series(full[c]).value_counts().sort_index()
            print(f"   {c}: {dict(counts)}")

    print(f"\n[LINK] Final dataset shape: {full.shape}")
    full.to_parquet(LABELED_DATASET_PKL, index=True)
    print(f"   Saved ? {LABELED_DATASET_PKL}")

    print("\n[OK] Phase 3 complete.")
    return full


if __name__ == "__main__":
    run()
