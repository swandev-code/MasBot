# Real-Data Parity Check Design

## Goal
Add an offline historical parity check that compares the live inference path against the training-style pipeline on the same sample data, then keep a lightweight automated guard so future changes do not silently drift the live bot away from the trained model contract.

## Scope
This design covers two layers:
1. A detailed parity audit script for feature and prediction comparison on historical sample windows.
2. A lightweight automated regression guard that fails when required parity minimums are broken.

This design does not include retraining models, changing trading logic, or validating live MT5 execution behavior.

## Architecture
The parity check will run fully offline against local historical bars/ticks and saved model artifacts. It will construct two comparable paths over the same sample window:
- a training-style feature path based on the shared feature engineering logic in `src`
- the live-style feature and inference path based on `live_bot`

The system will then compare both paths in two stages:
- **Feature parity**: required columns, aligned indices, numeric deltas for selected features
- **Prediction parity**: sell/hold/buy probabilities and final action agreement

The audit script will provide rich diagnostics for investigation. The lightweight test guard will assert that parity stays above minimum acceptable thresholds.

## Files
- **Create** `D:\Dev\Trading\datatickbar\parity_check.py`
  - Entry point for offline parity analysis.
  - Loads sample data, builds both paths, computes comparisons, prints summary.
- **Create or modify** `D:\Dev\Trading\datatickbar\live_bot\test_parity.py`
  - Houses lightweight regression tests for feature and prediction parity thresholds.
  - Kept separate from `live_bot/test_live.py` so contract tests and parity tolerance tests stay focused.
- **Reuse** `D:\Dev\Trading\datatickbar\live_bot\features.py`
  - Source of live-style feature construction.
- **Reuse** `D:\Dev\Trading\datatickbar\live_bot\engine.py`
  - Source of live-style prediction generation.
- **Reuse** `D:\Dev\Trading\datatickbar\src\phase1_feature_engineering.py`
  - Source of training-style feature construction.
- **Reuse** `D:\Dev\Trading\datatickbar\src\phase5_ensemble.py`
  - Reference for meta-feature expectations and output shape.

## Data Flow
1. Select a historical sample window from the local datasets.
2. Build a canonical bars frame and tick frame for that sample.
3. Generate the **training-style feature frame** using the training-oriented shared logic.
4. Generate the **live-style feature frame** using `build_live_features_from_frames()`.
5. Align both outputs to the same timestamps.
6. Compare required feature coverage and numeric values for key columns.
7. Run prediction parity:
   - live path through `QuantumEngine`
   - reference path through equivalent feature frame and model expectations
8. Produce summary metrics and pass/fail judgments.

## Comparison Strategy
### Feature parity
The script will report:
- missing required columns on either side
- extra columns that exist only in one path
- max absolute error and mean absolute error on selected numeric features
- a ranked list of the worst feature mismatches

Required features include at least:
- all LSTM contract columns from `feature_cols.pkl`
- all meta-learner feature dependencies from `meta_feature_importance.csv`
- high-sensitivity direct and math features such as `bb_pctb_14`, `volume_zscore`, `hmm_regime_duration`, `cpd_regime_var`, `pf_latent_log_vol`, `tick_order_flow_imbalance`, and `tick_realized_vol_ticks`

### Prediction parity
The script will report:
- sell/hold/buy probability deltas
- confidence delta
- final action agreement rate across evaluated rows/windows
- worst-case prediction mismatch examples

The comparison does not require bitwise identity. It does require that the live path remain close enough to the training-style reference to preserve stable model decisions.

## Thresholds
### Hard failures
- Any required feature missing from either path
- Any invalid probability output (NaN, Inf, negative, sum not close to 1)
- Action agreement below the chosen minimum threshold

### Soft failures / warnings
- Numeric feature delta above tolerance
- Probability delta above tolerance while action still matches

### Initial threshold direction
The implementation should start with conservative but realistic thresholds suitable for floating-point and model variability:
- exact match for required column presence
- small numeric tolerance for stable engineered features
- action agreement threshold as the main behavioral guard

Threshold constants should live in the parity test/script so they can be adjusted intentionally if needed.

## Testing Strategy
### Audit script
The audit script is meant for human diagnosis. It should:
- run from the command line
- print a readable summary
- exit non-zero if hard-fail conditions are hit

### Automated guard
The automated test should stay lightweight:
- use a bounded historical sample, not the full dataset
- verify required features exist in both paths
- assert parity thresholds for a limited set of critical features and prediction outputs
- fail fast with a readable mismatch summary

## Error Handling
- If required local artifacts are missing, the script should fail clearly and name the missing file.
- If sample windows cannot be built from local data, the script should fail clearly and state the dataset gap.
- If live and training outputs cannot be aligned on timestamp, the script should fail with index diagnostics rather than silently comparing the wrong rows.

## Why this design
This design balances immediate diagnosis with long-term protection:
- The audit script answers whether live and training are meaningfully aligned right now.
- The regression guard prevents future edits from silently breaking parity again.
- The scope stays tight: compare offline data paths without changing the model or the trading strategy.
