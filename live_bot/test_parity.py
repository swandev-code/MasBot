import os
import sys
from pathlib import Path
import subprocess

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parity_check import (
    REQUIRED_FEATURE_COLUMNS,
    build_sample_frames,
    build_training_style_features,
    compare_feature_frames,
    build_live_style_features,
    compare_prediction_outputs,
    run_prediction_pair,
    KEY_NUMERIC_COLUMNS,
    run_parity_audit,
)

MAX_ALLOWED_MAE = 1e-3
MAX_ALLOWED_PROBABILITY_DELTA = 1e-4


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



def test_compare_feature_frames_computes_numeric_deltas():
    left = pd.DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]})
    right = pd.DataFrame({"a": [1.1, 1.9], "b": [10.0, 20.5]})

    result = compare_feature_frames(left, right, required_columns=["a", "b"])

    assert "a" in result["numeric_summary"]
    assert result["numeric_summary"]["a"]["mae"] > 0
    assert result["hard_fail"] is False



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



def test_compare_prediction_outputs_reports_action_agreement():
    left = {"sell": 0.1, "hold": 0.2, "buy": 0.7, "confidence": 0.7, "action": 1}
    right = {"sell": 0.2, "hold": 0.6, "buy": 0.2, "confidence": 0.6, "action": 0}

    result = compare_prediction_outputs(left, right)

    assert result["action_match"] is False
    assert result["probability_delta"]["buy"] == pytest.approx(0.5)



def test_parity_check_cli_runs_successfully():
    result = subprocess.run(
        [sys.executable, "parity_check.py", "--sample-size", "400"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "PARITY SUMMARY" in result.stdout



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



def test_prediction_probability_delta_stays_small():
    result = run_parity_audit(sample_size=400)

    for delta in result["prediction_result"]["probability_delta"].values():
        assert delta <= MAX_ALLOWED_PROBABILITY_DELTA
