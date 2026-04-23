"""
Phase 0: Tick Aggregation
Processes 21.8GB tick CSV in memory-safe 500K-row chunks.
Outputs per-M1-bar microstructure features ? tick_features.parquet
Also loads & cleans bars ? bars_clean.parquet
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq
import gc

from src.config import (
    RAW_BARS_CSV, RAW_TICKS_CSV, DATA_DIR,
    TICK_FEATURES_PKL, BARS_CLEAN_PKL,
    TICK_CHUNK_SIZE, TICK_COL_NAMES, BARS_COL_NAMES
)


# ??? Step 1: Load & Clean Bars ????????????????????????????????????????????????

def load_bars() -> pd.DataFrame:
    print("[CHART] Loading M1 bars...")
    df = pd.read_csv(
        RAW_BARS_CSV,
        header=None,
        names=BARS_COL_NAMES,
        dtype={
            "date": str, "time": str,
            "open": np.float32, "high": np.float32,
            "low": np.float32, "close": np.float32,
            "tick_volume": np.int32, "real_volume": np.int32,
            "spread": np.int32,
        }
    )
    # Parse datetime
    df["datetime"] = pd.to_datetime(df["date"] + " " + df["time"],
                                     format="%Y%m%d %H:%M:%S")
    df = df.drop(columns=["date", "time"])
    df = df.set_index("datetime").sort_index()

    # Remove weekends
    df = df[df.index.dayofweek < 5]

    # Remove zero-volume bars
    df = df[df["tick_volume"] > 0]

    # Remove obvious bad data (price = 0 or negative)
    for col in ["open", "high", "low", "close"]:
        df = df[df[col] > 0]

    print(f"   Bars loaded: {len(df):,} rows | {df.index[0]} ? {df.index[-1]}")
    df.to_parquet(BARS_CLEAN_PKL, index=True)
    print(f"   Saved ? {BARS_CLEAN_PKL}")
    return df


# ??? Step 2: Aggregate Ticks to M1 Microstructure Features ??????????????????

def _aggregate_tick_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    Given a chunk of tick rows (with a 'datetime_min' column = floor to minute),
    group by 'datetime_min' and compute microstructure features.
    """
    chunk = chunk.copy()
    chunk["mid"]    = (chunk["bid"] + chunk["ask"]) / 2.0
    chunk["spread"] = chunk["ask"] - chunk["bid"]
    chunk["ret"]    = chunk["mid"].pct_change().fillna(0)

    # Mark uptick / downtick
    chunk["uptick"]   = (chunk["mid"].diff() > 0).astype(np.int8)
    chunk["downtick"] = (chunk["mid"].diff() < 0).astype(np.int8)

    grp = chunk.groupby("datetime_min")

    agg = pd.DataFrame(index=grp.groups.keys())
    agg.index.name = "datetime"

    agg["tick_count"]           = grp["mid"].count()
    agg["bid_ask_spread_mean"]  = grp["spread"].mean()
    agg["bid_ask_spread_std"]   = grp["spread"].std().fillna(0)
    agg["tick_intensity"]       = agg["tick_count"] / 60.0   # ticks/sec
    agg["price_open_tick"]      = grp["mid"].first()
    agg["price_close_tick"]     = grp["mid"].last()
    agg["price_velocity"]       = (
        (grp["mid"].last() - grp["mid"].first()) /
        (agg["tick_count"] + 1e-9)
    )
    agg["order_flow_imbalance"] = (
        (grp["uptick"].sum() - grp["downtick"].sum()) /
        (agg["tick_count"] + 1e-9)
    )
    agg["tick_return_skew"]     = grp["ret"].skew().fillna(0)
    agg["tick_return_kurt"]     = grp["ret"].apply(
        lambda x: x.kurt() if len(x) >= 4 else 0.0
    ).fillna(0)

    # Realized volatility = sqrt(sum of squared returns)
    agg["realized_vol_ticks"]   = grp["ret"].apply(
        lambda x: float(np.sqrt((x**2).sum()))
    )

    # Tick entropy on discretized returns (5 bins)
    def _entropy(x):
        if len(x) < 5:
            return 0.0
        cuts = pd.cut(x, bins=5, labels=False)
        counts = cuts.value_counts(normalize=True)
        p = counts[counts > 0].values
        return float(-np.sum(p * np.log(p + 1e-12)))

    agg["tick_entropy"]         = grp["ret"].apply(_entropy)

    # Max intra-bar drawdown (ticks)
    def _max_dd(x):
        prices = x.values
        peaks  = np.maximum.accumulate(prices)
        dds    = (peaks - prices) / (peaks + 1e-9)
        return float(dds.max())

    agg["max_drawdown_ticks"]   = grp["mid"].apply(_max_dd)

    return agg.astype(np.float32)


def aggregate_ticks(bars_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Chunk-process the tick CSV and aggregate to M1 microstructure features.
    Only keeps minutes that exist in the bars index.
    """
    print(f"[PROC] Processing ticks in chunks of {TICK_CHUNK_SIZE:,}...")

    bars_set = set(bars_index)
    writer   = None
    schema   = None
    tmp_path = DATA_DIR / "_tick_tmp.parquet"

    total_rows = 0
    chunk_no   = 0

    reader = pd.read_csv(
        RAW_TICKS_CSV,
        header=None,
        names=TICK_COL_NAMES,
        dtype={"date": str, "time": str,
               "bid": np.float32, "ask": np.float32,
               "last": np.float32, "flags": np.int8},
        chunksize=TICK_CHUNK_SIZE,
        low_memory=False,
    )

    # We keep a partial minute buffer across chunks
    partial_buf = None

    all_agg = []  # collect small DataFrames (memory-safe since each is tiny)

    for chunk in tqdm(reader, desc="Tick chunks", unit="chunk"):
        chunk_no += 1
        total_rows += len(chunk)

        # Parse datetime and floor to minute
        chunk["datetime"] = pd.to_datetime(
            chunk["date"] + " " + chunk["time"],
            format="%Y%m%d %H:%M:%S",
            errors="coerce"
        )
        chunk = chunk.dropna(subset=["datetime"])
        chunk["datetime_min"] = chunk["datetime"].dt.floor("min")  # floor to minute

        # Prepend partial buffer from previous chunk
        if partial_buf is not None:
            chunk = pd.concat([partial_buf, chunk], ignore_index=True)

        # The last minute group may be incomplete — save it for next chunk
        last_min = chunk["datetime_min"].iloc[-1]
        complete = chunk[chunk["datetime_min"] < last_min]
        partial_buf = chunk[chunk["datetime_min"] == last_min].reset_index(drop=True)

        if len(complete) == 0:
            continue

        # Aggregate
        try:
            agg = _aggregate_tick_chunk(complete)
        except Exception as e:
            print(f"   [WARN]  Chunk {chunk_no} aggregation error: {e}")
            continue

        # Filter to only minutes in bars
        agg = agg[agg.index.isin(bars_set)]

        if len(agg) > 0:
            all_agg.append(agg)

        # Flush to disk every 100 chunks to avoid memory buildup
        if len(all_agg) >= 100:
            combined = pd.concat(all_agg)
            combined = combined[~combined.index.duplicated(keep="last")]
            all_agg = [combined]
            gc.collect()

    # Process last partial buffer
    if partial_buf is not None and len(partial_buf) > 0:
        try:
            agg = _aggregate_tick_chunk(partial_buf)
            agg = agg[agg.index.isin(bars_set)]
            if len(agg) > 0:
                all_agg.append(agg)
        except Exception:
            pass

    print(f"   Total tick rows processed: {total_rows:,}")

    # Combine all aggregated chunks
    print("   Combining aggregated chunks...")
    if not all_agg:
        print("   [WARN]  No tick features produced!")
        return pd.DataFrame()

    final = pd.concat(all_agg)
    final = final[~final.index.duplicated(keep="last")]
    final = final.sort_index()

    print(f"   Tick features: {len(final):,} rows")
    final.to_parquet(TICK_FEATURES_PKL, index=True)
    print(f"   Saved ? {TICK_FEATURES_PKL}")
    return final


# ??? Main ????????????????????????????????????????????????????????????????????

def run():
    print("\n" + "=" * 60)
    print("  PHASE 0: TICK AGGREGATION")
    print("=" * 60)

    # Load bars first (fast)
    bars = load_bars()

    # Check if tick features already exist
    if TICK_FEATURES_PKL.exists():
        print(f"\n[FAST] tick_features.parquet already exists — skipping tick processing.")
        print(f"   Delete {TICK_FEATURES_PKL} to reprocess.")
        tick_feats = pd.read_parquet(TICK_FEATURES_PKL)
    else:
        tick_feats = aggregate_ticks(bars.index)

    print(f"\n[OK] Phase 0 complete.")
    print(f"   Bars shape:      {bars.shape}")
    print(f"   Tick feats shape: {tick_feats.shape}")
    return bars, tick_feats


if __name__ == "__main__":
    run()
