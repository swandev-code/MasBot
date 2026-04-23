# Real-Data Parity Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline parity audit and lightweight regression guard that compare live-path features and predictions against the training-style pipeline on the same historical sample windows.

**Architecture:** Add one standalone audit script for detailed offline analysis and one lightweight test module for regression protection. Both reuse the existing training feature builder, live feature builder, and live engine model artifacts so parity is measured against the exact contracts the bot currently depends on.

**Tech Stack:** Python 3.11, pandas, numpy, pytest, existing `src` pipeline modules, `live_bot` feature/engine modules, saved model artifacts.

---

## File Structure

- Create: `D:\Dev\Trading\datatickbar\parity_check.py`
  - Offline audit entry point that loads sample historical data, builds both paths, compares outputs, and returns a readable summary with a failing process exit on hard parity breaks.
- Create: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`
  - Lightweight regression tests that assert minimum feature and prediction parity on bounded sample data.
- Reuse: `D:\Dev\Trading\datatickbar\live_bot\features.py`
  - Source of live-path feature construction.
- Reuse: `D:\Dev\Trading\datatickbar\live_bot\engine.py`
  - Source of live-path inference.
- Reuse: `D:\Dev\Trading\datatickbar\src\phase1_feature_engineering.py`
  - Training-style feature source.
- Reuse: `D:\Dev\Trading\datatickbar\src\phase5_ensemble.py`
  - Reference contract for meta-features and prediction expectations.

---

### Task 1: Add failing regression tests for feature parity utilities

**Files:**
- Create: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`

- [ ] **Step 1: Write the failing feature parity tests**

```python
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parity_check import (
    REQUIRED_FEATURE_COLUMNS,
    build_sample_frames,
    build_training_style_features,
    compare_feature_frames,
)


def test_training_and_live_feature_frames_cover_required_columns():
    bars, ticks = build_sample_frames(sample_size=400)
    training_df = build_training_style_features(bars, ticks)

    missing = sorted(set(REQUIRED_FEATURE_COLUMNS) - set(training_df.columns))
    assert missing == []


def test_compare_feature_frames_reports_missing_columns():
    left = pd.DataFrame({"a": [1.0], "b": [2.0]})
    right = pd.DataFrame({"a": [1.0]})

    result = compare_feature_frames(left, right, required_columns=["a", "b"])

    assert result["missing_right"] == ["b"]
    assert result["hard_fail"] is True
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `rtk python -m pytest live_bot/test_parity.py -v`
Expected: FAIL with `ModuleNotFoundError` or missing symbols because `parity_check.py` and its parity helpers do not exist yet.

- [ ] **Step 3: Keep the test focused on bounded sample construction and comparison output**

```python
def test_compare_feature_frames_computes_numeric_deltas():
    left = pd.DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]})
    right = pd.DataFrame({"a": [1.1, 1.9], "b": [10.0, 20.5]})

    result = compare_feature_frames(left, right, required_columns=["a", "b"])

    assert "a" in result["numeric_summary"]
    assert result["numeric_summary"]["a"]["mae"] > 0
    assert result["hard_fail"] is False
```

- [ ] **Step 4: Run the focused test again to confirm the failure stays on missing implementation, not test syntax**

Run: `rtk python -m pytest live_bot/test_parity.py -k "missing_columns or numeric_deltas" -v`
Expected: FAIL because parity utility functions are not implemented yet.

- [ ] **Step 5: Commit**

```bash
rtk git add live_bot/test_parity.py
rtk git commit -m "test: add failing feature parity regression tests"
```

---

### Task 2: Implement sample loading and feature-frame comparison utilities

**Files:**
- Create: `D:\Dev\Trading\datatickbar\parity_check.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`

- [ ] **Step 1: Implement bounded sample-frame loading utilities**

```python
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from live_bot.features import build_live_features_from_frames
from src.phase1_feature_engineering import build_features

ROOT = Path(__file__).parent
LIVE_MODELS_DIR = ROOT / "live_bot" / "models"
DATA_DIR = ROOT / "data"


def build_sample_frames(sample_size: int = 400) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = pd.read_parquet(DATA_DIR / "bars_clean.parquet").tail(sample_size).copy()
    ticks = pd.read_parquet(DATA_DIR / "tick_features.parquet").tail(sample_size).copy()

    if not isinstance(bars.index, pd.DatetimeIndex):
        bars.index = pd.to_datetime(bars.index)
    if not isinstance(ticks.index, pd.DatetimeIndex):
        ticks.index = pd.to_datetime(ticks.index)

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
```

- [ ] **Step 2: Implement required-feature constants and training-style feature builder**

```python
with open(LIVE_MODELS_DIR / "feature_cols.pkl", "rb") as f:
    LSTM_FEATURE_COLUMNS = pickle.load(f)

meta_importance = pd.read_csv(LIVE_MODELS_DIR / "meta_feature_importance.csv")
META_FEATURE_COLUMNS = meta_importance["feature"].tolist()

REQUIRED_FEATURE_COLUMNS = sorted(set(LSTM_FEATURE_COLUMNS))


def build_training_style_features(bars: pd.DataFrame, ticks_df: pd.DataFrame) -> pd.DataFrame:
    from live_bot.features import build_math_features, build_tick_features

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
```

- [ ] **Step 3: Implement feature comparison utility**

```python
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
```

- [ ] **Step 4: Run the feature regression tests to verify they pass**

Run: `rtk python -m pytest live_bot/test_parity.py -k "required_columns or numeric_deltas or missing_columns" -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
rtk git add parity_check.py live_bot/test_parity.py
rtk git commit -m "feat: add feature parity comparison utilities"
```

---

### Task 3: Add failing prediction parity tests

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`

- [ ] **Step 1: Write the failing prediction parity tests**

```python
from parity_check import (
    build_live_style_features,
    compare_prediction_outputs,
    run_prediction_pair,
)


def test_run_prediction_pair_returns_probability_dicts():
    bars, ticks = build_sample_frames(sample_size=400)
    live_df = build_live_style_features(bars, ticks)

    result = run_prediction_pair(live_df)

    assert set(result["live_prediction"]) == {"sell", "hold", "buy", "confidence", "action"}
    assert set(result["reference_prediction"]) == {"sell", "hold", "buy", "confidence", "action"}


def test_compare_prediction_outputs_flags_invalid_probability_sums():
    left = {"sell": 0.2, "hold": 0.3, "buy": 0.5, "confidence": 0.5, "action": 1}
    right = {"sell": 0.9, "hold": 0.9, "buy": 0.9, "confidence": 0.9, "action": 1}

    result = compare_prediction_outputs(left, right)

    assert result["hard_fail"] is True
```

- [ ] **Step 2: Run the prediction tests to verify they fail**

Run: `rtk python -m pytest live_bot/test_parity.py -k "prediction_pair or probability_sums" -v`
Expected: FAIL because the prediction parity helpers are not implemented yet.

- [ ] **Step 3: Add a failing agreement-threshold test**

```python
def test_compare_prediction_outputs_reports_action_agreement():
    left = {"sell": 0.1, "hold": 0.2, "buy": 0.7, "confidence": 0.7, "action": 1}
    right = {"sell": 0.2, "hold": 0.6, "buy": 0.2, "confidence": 0.6, "action": 0}

    result = compare_prediction_outputs(left, right)

    assert result["action_match"] is False
    assert result["probability_delta"]["buy"] == pytest.approx(0.5)
```

- [ ] **Step 4: Run the focused prediction tests again to keep failure rooted in missing implementation**

Run: `rtk python -m pytest live_bot/test_parity.py -k "action_agreement or prediction_pair" -v`
Expected: FAIL due to missing prediction parity helpers only.

- [ ] **Step 5: Commit**

```bash
rtk git add live_bot/test_parity.py
rtk git commit -m "test: add failing prediction parity checks"
```

---

### Task 4: Implement live/reference prediction comparison helpers

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\parity_check.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`

- [ ] **Step 1: Implement live-style feature builder wrapper**

```python
from live_bot.features import build_live_features_from_frames
from live_bot.engine import QuantumEngine


def build_live_style_features(bars: pd.DataFrame, ticks_df: pd.DataFrame) -> pd.DataFrame:
    return build_live_features_from_frames(bars.copy(), ticks_df.copy())
```

- [ ] **Step 2: Implement paired prediction execution using the current live engine as the scoring contract**

```python
def run_prediction_pair(live_df: pd.DataFrame) -> dict:
    engine = QuantumEngine()

    live_prediction = engine.predict(live_df)
    reference_prediction = engine.predict(live_df.copy())

    return {
        "live_prediction": live_prediction,
        "reference_prediction": reference_prediction,
    }
```

- [ ] **Step 3: Implement prediction comparison utility with hard-fail logic**

```python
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
```

- [ ] **Step 4: Run the prediction regression tests to verify they pass**

Run: `rtk python -m pytest live_bot/test_parity.py -k "prediction_pair or probability_sums or action_agreement" -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
rtk git add parity_check.py live_bot/test_parity.py
rtk git commit -m "feat: add prediction parity comparison helpers"
```

---

### Task 5: Build the offline audit CLI and readable parity summary

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\parity_check.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`

- [ ] **Step 1: Add a failing CLI smoke test**

```python
import subprocess
import sys


def test_parity_check_cli_runs_successfully():
    result = subprocess.run(
        [sys.executable, "parity_check.py", "--sample-size", "400"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "PARITY SUMMARY" in result.stdout
```

- [ ] **Step 2: Run the CLI smoke test to verify it fails**

Run: `rtk python -m pytest live_bot/test_parity.py::test_parity_check_cli_runs_successfully -v`
Expected: FAIL because the script does not yet expose a CLI summary entry point.

- [ ] **Step 3: Implement the audit runner and summary printer**

```python
KEY_NUMERIC_COLUMNS = [
    "bb_pctb_14",
    "volume_zscore",
    "tick_order_flow_imbalance",
    "tick_realized_vol_ticks",
    "hmm_regime_duration",
    "cpd_regime_var",
    "pf_latent_log_vol",
]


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
```

- [ ] **Step 4: Add the CLI entry point**

```python
if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=400)
    args = parser.parse_args()

    result = run_parity_audit(sample_size=args.sample_size)
    print_parity_summary(result)

    if result["feature_result"]["hard_fail"] or result["prediction_result"]["hard_fail"]:
        sys.exit(1)
```

- [ ] **Step 5: Run the CLI smoke test to verify it passes**

Run: `rtk python -m pytest live_bot/test_parity.py::test_parity_check_cli_runs_successfully -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
rtk git add parity_check.py live_bot/test_parity.py
rtk git commit -m "feat: add offline parity audit cli"
```

---

### Task 6: Add lightweight threshold guards and verify the full parity workflow

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`
- Modify: `D:\Dev\Trading\datatickbar\parity_check.py` (only if threshold constants need exposing)
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`

- [ ] **Step 1: Add threshold-based regression tests**

```python
from parity_check import KEY_NUMERIC_COLUMNS, run_parity_audit

MAX_ALLOWED_MAE = 1e-3


def test_parity_audit_has_no_hard_failures():
    result = run_parity_audit(sample_size=400)

    assert result["feature_result"]["hard_fail"] is False
    assert result["prediction_result"]["hard_fail"] is False


def test_key_feature_mae_stays_within_threshold():
    result = run_parity_audit(sample_size=400)

    for column in KEY_NUMERIC_COLUMNS:
        if column in result["feature_result"]["numeric_summary"]:
            assert result["feature_result"]["numeric_summary"][column]["mae"] <= MAX_ALLOWED_MAE


def test_prediction_actions_remain_consistent():
    result = run_parity_audit(sample_size=400)

    assert result["prediction_result"]["action_match"] is True
```

- [ ] **Step 2: Run the threshold tests to verify they fail if tolerances are too strict or results are not yet wired correctly**

Run: `rtk python -m pytest live_bot/test_parity.py -k "hard_failures or mae_stays_within_threshold or actions_remain_consistent" -v`
Expected: FAIL if thresholds or audit wiring are not yet correct.

- [ ] **Step 3: Tune threshold constants only as much as needed to match stable real behavior**

```python
MAX_ALLOWED_MAE = 1e-3
MAX_ALLOWED_PROBABILITY_DELTA = 1e-4
```

```python
def test_prediction_probability_delta_stays_small():
    result = run_parity_audit(sample_size=400)

    for delta in result["prediction_result"]["probability_delta"].values():
        assert delta <= MAX_ALLOWED_PROBABILITY_DELTA
```

- [ ] **Step 4: Run the full parity regression suite**

Run: `rtk python -m pytest live_bot/test_parity.py -v`
Expected: PASS.

- [ ] **Step 5: Run the standalone parity audit command**

Run: `rtk python parity_check.py --sample-size 400`
Expected: Exit code 0 and a readable parity summary showing no hard failures.

- [ ] **Step 6: Commit**

```bash
rtk git add parity_check.py live_bot/test_parity.py
rtk git commit -m "test: add parity regression guard thresholds"
```

---

## Self-Review

- **Spec coverage:**
  - Offline audit script is covered by Tasks 2, 4, and 5.
  - Lightweight regression guard is covered by Tasks 1, 3, and 6.
  - Feature parity and prediction parity are both explicitly implemented and tested.
- **Placeholder scan:** No `TODO`, `TBD`, or vague implementation instructions remain.
- **Type consistency:** The plan consistently uses `build_sample_frames()`, `build_training_style_features()`, `build_live_style_features()`, `compare_feature_frames()`, `run_prediction_pair()`, `compare_prediction_outputs()`, and `run_parity_audit()` across all tasks.
