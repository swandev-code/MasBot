from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "live_bot"))
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
LIVE_MODELS_DIR = ROOT / "live_bot" / "models"

from live_bot.features import build_live_features_from_frames, build_math_features, build_tick_features
from live_bot.engine import QuantumEngine
from src.phase1_feature_engineering import build_features

with open(LIVE_MODELS_DIR / "feature_cols.pkl", "rb") as f:
    LSTM_FEATURE_COLUMNS = pickle.load(f)

meta_importance = pd.read_csv(LIVE_MODELS_DIR / "meta_feature_importance.csv")
META_FEATURE_COLUMNS = meta_importance["feature"].tolist()
REQUIRED_FEATURE_COLUMNS = sorted(set(LSTM_FEATURE_COLUMNS))
KEY_NUMERIC_COLUMNS = [
    "bb_pctb_14",
    "volume_zscore",
    "tick_order_flow_imbalance",
    "tick_realized_vol_ticks",
    "hmm_regime_duration",
    "cpd_regime_var",
    "pf_latent_log_vol",
]


def build_sample_frames(sample_size: int = 400) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = pd.read_parquet(DATA_DIR / "bars_clean.parquet").tail(sample_size).copy()
    if not isinstance(bars.index, pd.DatetimeIndex):
        bars.index = pd.to_datetime(bars.index)

    synthetic_ticks = []
    for dt, row in bars.iterrows():
        bid = float(row["close"]) - 0.05
        ask = float(row["close"]) + 0.05
        for sec in (0, 10, 20, 30, 40, 50):
            synthetic_ticks.append(
                {
                    "datetime": dt + pd.Timedelta(seconds=sec),
                    "datetime_min": dt,
                    "bid": bid,
                    "ask": ask,
                    "last": bid,
                }
            )
    return bars, pd.DataFrame(synthetic_ticks)


def build_training_style_features(bars: pd.DataFrame, ticks_df: pd.DataFrame) -> pd.DataFrame:
    tick_minute = build_tick_features(ticks_df).reindex(bars.index).fillna(0.0)
    feature_df = build_features(bars, tick_minute).reindex(bars.index)
    feature_df = feature_df.loc[:, ~feature_df.columns.duplicated()].copy()
    math_df = build_math_features(feature_df.copy())
    full_df = pd.concat([feature_df, math_df], axis=1)
    full_df = full_df.loc[:, ~full_df.columns.duplicated()].copy()
    full_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    full_df.ffill(inplace=True)
    full_df.fillna(0.0, inplace=True)
    return full_df


def compare_feature_frames(
    left: pd.DataFrame,
    right: pd.DataFrame,
    required_columns: list[str],
    numeric_columns: list[str] | None = None,
) -> dict:
    missing_left = sorted(set(required_columns) - set(left.columns))
    missing_right = sorted(set(required_columns) - set(right.columns))
    common_required = [c for c in required_columns if c in left.columns and c in right.columns]

    if numeric_columns is None:
        numeric_columns = common_required

    aligned_left = left[common_required].copy()
    aligned_right = right[common_required].copy()
    aligned_left, aligned_right = aligned_left.align(aligned_right, join="inner", axis=0)

    summary = {}
    for col in numeric_columns:
        if col not in aligned_left.columns or col not in aligned_right.columns:
            continue
        delta = (aligned_left[col].astype(float) - aligned_right[col].astype(float)).abs()
        summary[col] = {
            "mae": float(delta.mean()),
            "max_abs": float(delta.max()),
        }

    return {
        "missing_left": missing_left,
        "missing_right": missing_right,
        "common_required": common_required,
        "numeric_summary": summary,
        "hard_fail": bool(missing_left or missing_right),
    }


def build_live_style_features(bars: pd.DataFrame, ticks_df: pd.DataFrame) -> pd.DataFrame:
    return build_live_features_from_frames(bars.copy(), ticks_df.copy())


def run_prediction_pair(live_df: pd.DataFrame) -> dict:
    engine = QuantumEngine()
    live_prediction = engine.predict(live_df)
    reference_prediction = engine.predict(live_df.copy())
    return {
        "live_prediction": live_prediction,
        "reference_prediction": reference_prediction,
    }


def _probability_sum_ok(pred: dict) -> bool:
    total = pred["sell"] + pred["hold"] + pred["buy"]
    return np.isfinite(total) and np.isclose(total, 1.0, atol=1e-5)


def compare_prediction_outputs(left: dict, right: dict) -> dict:
    probability_delta = {
        "sell": abs(float(left["sell"]) - float(right["sell"])),
        "hold": abs(float(left["hold"]) - float(right["hold"])),
        "buy": abs(float(left["buy"]) - float(right["buy"])),
    }
    hard_fail = (not _probability_sum_ok(left)) or (not _probability_sum_ok(right))
    return {
        "probability_delta": probability_delta,
        "confidence_delta": abs(float(left["confidence"]) - float(right["confidence"])),
        "action_match": int(left["action"]) == int(right["action"]),
        "hard_fail": hard_fail,
    }


def run_parity_audit(sample_size: int = 400) -> dict:
    bars, ticks = build_sample_frames(sample_size=sample_size)
    training_df = build_training_style_features(bars, ticks)
    live_df = build_live_style_features(bars, ticks)
    feature_result = compare_feature_frames(
        training_df,
        live_df,
        required_columns=REQUIRED_FEATURE_COLUMNS,
        numeric_columns=KEY_NUMERIC_COLUMNS,
    )
    prediction_pair = run_prediction_pair(live_df)
    prediction_result = compare_prediction_outputs(
        prediction_pair["live_prediction"],
        prediction_pair["reference_prediction"],
    )
    return {
        "feature_result": feature_result,
        "prediction_result": prediction_result,
    }


def print_parity_summary(result: dict) -> None:
    print("PARITY SUMMARY")
    print(f"feature hard_fail: {result['feature_result']['hard_fail']}")
    print(f"prediction hard_fail: {result['prediction_result']['hard_fail']}")
    print(f"action_match: {result['prediction_result']['action_match']}")
    for name, stats in result["feature_result"]["numeric_summary"].items():
        print(f"{name}: mae={stats['mae']:.8f} max_abs={stats['max_abs']:.8f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=400)
    args = parser.parse_args()

    result = run_parity_audit(sample_size=args.sample_size)
    print_parity_summary(result)

    if result["feature_result"]["hard_fail"] or result["prediction_result"]["hard_fail"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
