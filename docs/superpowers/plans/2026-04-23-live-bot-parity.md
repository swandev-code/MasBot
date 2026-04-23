# Live Bot Parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align the MT5 live bot’s feature generation and execution safety with the training pipeline so live inference uses the same feature contract as the saved LSTM and XGBoost models.

**Architecture:** Keep `live_bot/bot.py` as the polling/execution loop, but replace the custom live feature engineering path with a parity-oriented adapter that reuses training formulas and output names from `src`. The live engine should validate model contracts explicitly, fail closed when critical inputs are missing, and only manage positions owned by this bot via `MAGIC_NUMBER`.

**Tech Stack:** Python 3.11, pandas, numpy, MetaTrader5, torch, xgboost, hmmlearn, ruptures, existing `src` training modules/utilities.

---

## File Structure

- Modify: `D:\Dev\Trading\datatickbar\live_bot\features.py`
  - Replace the reduced live-only feature builder with a parity-focused pipeline that mirrors training feature names and math outputs.
- Modify: `D:\Dev\Trading\datatickbar\live_bot\engine.py`
  - Enforce LSTM/meta feature contract validation, stop silently zero-filling critical features, and make LSTM load failures explicit.
- Modify: `D:\Dev\Trading\datatickbar\live_bot\bot.py`
  - Restrict position management to this bot’s `MAGIC_NUMBER`, improve MT5 order diagnostics, and skip trading when inference is invalid.
- Modify: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`
  - Replace the dummy-shape dry run with parity/inference contract tests driven by generated feature frames.
- Optional create: `D:\Dev\Trading\datatickbar\live_bot\exceptions.py`
  - Only if needed to keep feature-contract and inference-skip errors focused and reusable. Skip if simple local exceptions keep files clearer.

---

### Task 1: Add feature-contract tests before changing live feature generation

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`

- [ ] **Step 1: Write the failing feature parity tests**

```python
import os
import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from live_bot.features import build_live_features_from_frames
from live_bot.engine import QuantumEngine
from live_bot.config import LSTM_SEQ_LEN

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"


def _sample_bars(n_rows: int = 400) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=n_rows, freq="1min")
    base = np.linspace(2600.0, 2620.0, n_rows)
    close = base + np.sin(np.arange(n_rows) / 8.0)
    open_ = close - 0.2
    high = close + 0.4
    low = close - 0.4
    tick_volume = np.full(n_rows, 150, dtype=np.int32)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": tick_volume,
            "real_volume": tick_volume,
            "spread": np.full(n_rows, 20, dtype=np.int32),
        },
        index=index,
    )


def _sample_ticks(bar_index: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for dt, close in zip(bar_index, np.linspace(2600.0, 2620.0, len(bar_index))):
        for sec in (0, 10, 20, 30, 40, 50):
            bid = close + sec * 1e-4
            ask = bid + 0.15
            rows.append(
                {
                    "datetime": dt + pd.Timedelta(seconds=sec),
                    "bid": bid,
                    "ask": ask,
                    "last": bid,
                }
            )
    ticks = pd.DataFrame(rows)
    ticks["datetime_min"] = ticks["datetime"].dt.floor("min")
    return ticks


def test_live_features_cover_lstm_contract():
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)

    with open(MODELS_DIR / "feature_cols.pkl", "rb") as f:
        feature_cols = pickle.load(f)

    missing = sorted(set(feature_cols) - set(features.columns))
    assert missing == []
    assert len(features) >= LSTM_SEQ_LEN


def test_live_features_cover_meta_contract():
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)

    engine = QuantumEngine()
    meta_df = engine.build_meta_features(features.iloc[-1], {"sell": 0.2, "hold": 0.3, "buy": 0.5})

    missing = sorted(set(engine.meta_feature_cols) - set(meta_df.columns))
    assert missing == []


def test_engine_predict_returns_normalized_probabilities():
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)

    engine = QuantumEngine()
    result = engine.predict(features)

    assert set(result) == {"sell", "hold", "buy", "confidence", "action"}
    assert np.isclose(result["sell"] + result["hold"] + result["buy"], 1.0, atol=1e-5)
    assert result["action"] in {-1, 0, 1}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `rtk python -m pytest live_bot/test_live.py -v`
Expected: FAIL with missing feature columns such as `hmm_regime_duration`, `cpd_regime_var`, `tick_order_flow_imbalance`, or similar live/training contract mismatches.

- [ ] **Step 3: Keep the test focused on the true contract**

```python
# If QuantumEngine() is too heavy during collection, move model loading behind fixtures:

import pytest


@pytest.fixture(scope="module")
def engine():
    return QuantumEngine()


def test_live_features_cover_meta_contract(engine):
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)
    meta_df = engine.build_meta_features(features.iloc[-1], {"sell": 0.2, "hold": 0.3, "buy": 0.5})
    missing = sorted(set(engine.meta_feature_cols) - set(meta_df.columns))
    assert missing == []
```

- [ ] **Step 4: Run test again to keep the failure targeted**

Run: `rtk python -m pytest live_bot/test_live.py -k contract -v`
Expected: FAIL only on feature parity assertions, not on import or syntax errors.

- [ ] **Step 5: Commit**

```bash
rtk git add live_bot/test_live.py
rtk git commit -m "test: lock live model feature contracts"
```

---

### Task 2: Port training-style price, volume, session, and tick features into live feature generation

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\live_bot\features.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`

- [ ] **Step 1: Add a failing focused test for training-named direct features**

```python
def test_live_features_include_training_named_direct_columns():
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)

    expected = {
        "bb_pctb_14",
        "rolling_std_14",
        "tick_order_flow_imbalance",
        "tick_realized_vol_ticks",
        "hour_sin",
        "hour_cos",
        "session",
        "is_london",
        "is_ny",
        "ret_M15",
        "rsi_M15",
    }

    assert expected.issubset(features.columns)
```

- [ ] **Step 2: Run the focused test to verify it fails**

Run: `rtk python -m pytest live_bot/test_live.py::test_live_features_include_training_named_direct_columns -v`
Expected: FAIL because the current live builder emits names like `bb_pctb_20`, `order_flow_imbalance`, and `realized_vol_ticks` instead of the training names.

- [ ] **Step 3: Refactor `features.py` to expose a frame-based builder and align direct feature names**

```python
from src.phase1_feature_engineering import build_features


def _prepare_bars_frame(rates: np.ndarray) -> pd.DataFrame:
    bars = pd.DataFrame(rates)
    bars["datetime"] = pd.to_datetime(bars["time"], unit="s")
    bars = bars.set_index("datetime").drop(columns=["time"])
    for col in ("open", "high", "low", "close", "tick_volume"):
        bars[col] = bars[col].astype(np.float64)
    if "real_volume" not in bars:
        bars["real_volume"] = bars["tick_volume"]
    if "spread" not in bars:
        bars["spread"] = 0
    return bars


def _build_tick_feature_frame(ticks_df: pd.DataFrame) -> pd.DataFrame:
    base = build_tick_features(ticks_df)
    renamed = base.rename(
        columns={
            "order_flow_imbalance": "tick_order_flow_imbalance",
            "realized_vol_ticks": "tick_realized_vol_ticks",
            "tick_count": "tick_tick_count",
            "bid_ask_spread_mean": "tick_bid_ask_spread_mean",
            "bid_ask_spread_std": "tick_bid_ask_spread_std",
            "tick_intensity": "tick_tick_intensity",
            "price_velocity": "tick_price_velocity",
            "tick_return_skew": "tick_return_skew",
            "tick_return_kurt": "tick_return_kurt",
            "tick_entropy": "tick_entropy",
            "max_drawdown_ticks": "tick_max_drawdown_ticks",
        }
    )
    return renamed


def build_live_features_from_frames(bars: pd.DataFrame, ticks_df: pd.DataFrame | None) -> pd.DataFrame:
    tick_feats = _build_tick_feature_frame(ticks_df) if ticks_df is not None and len(ticks_df) else pd.DataFrame(index=bars.index)
    features = build_features(bars, tick_feats)
    features = features.reindex(bars.index)
    features[["open", "high", "low", "close", "tick_volume", "real_volume", "spread"]] = bars[["open", "high", "low", "close", "tick_volume", "real_volume", "spread"]]
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.ffill(inplace=True)
    features.fillna(0.0, inplace=True)
    return features
```

- [ ] **Step 4: Update `fetch_live_data()` to use the new builder**

```python
def fetch_live_data(symbol: str, num_bars: int = FETCH_BARS) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, num_bars + 1)
    if rates is None or len(rates) == 0:
        raise ValueError("Failed to fetch rates from MT5")

    bars = _prepare_bars_frame(rates)
    bars = bars.iloc[:-1].copy()

    start_time = bars.index[0]
    end_time = bars.index[-1] + pd.Timedelta(minutes=1)
    ticks = mt5.copy_ticks_range(symbol, start_time, end_time, mt5.COPY_TICKS_ALL)

    ticks_df = None
    if ticks is not None and len(ticks) > 0:
        ticks_df = pd.DataFrame(ticks)
        ticks_df["datetime"] = pd.to_datetime(ticks_df["time"], unit="s")
        ticks_df["datetime_min"] = ticks_df["datetime"].dt.floor("min")

    return build_live_features_from_frames(bars, ticks_df)
```

- [ ] **Step 5: Run the direct-feature tests to verify they pass**

Run: `rtk python -m pytest live_bot/test_live.py -k "direct_columns or lstm_contract" -v`
Expected: PASS for direct/training-named feature coverage; meta-contract tests may still fail on math features.

- [ ] **Step 6: Commit**

```bash
rtk git add live_bot/features.py live_bot/test_live.py
rtk git commit -m "feat: align live direct features with training names"
```

---

### Task 3: Port full training math-model outputs into live feature generation

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\live_bot\features.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`

- [ ] **Step 1: Add a failing test for the missing math-model columns**

```python
def test_live_features_include_training_math_columns():
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)

    expected = {
        "hmm_regime_duration",
        "cpd_run_length",
        "cpd_regime_mean",
        "cpd_regime_var",
        "cpd_pelt_segment",
        "pf_latent_log_vol",
        "pf_vol_trend",
        "pf_particle_spread",
        "pf_eff_particles",
    }

    assert expected.issubset(features.columns)
```

- [ ] **Step 2: Run the focused test to verify it fails**

Run: `rtk python -m pytest live_bot/test_live.py::test_live_features_include_training_math_columns -v`
Expected: FAIL because the current live builder only emits a reduced subset such as `cpd_change_prob`, `pf_latent_vol`, and `hmm_transition_prob`.

- [ ] **Step 3: Replace the reduced live math builder with training-style reusable helpers**

```python
from src.utils.kalman import apply_kalman_filter
from src.utils.cpd import apply_bocpd, run_pelt, pelt_segment_labels
from src.utils.particle_filter import apply_particle_filter
from src.config import (
    KALMAN_PROCESS_NOISE,
    KALMAN_MEASUREMENT_NOISE,
    KALMAN_DT,
    HMM_N_STATES,
    HMM_COVARIANCE_TYPE,
    HMM_N_ITER,
    HMM_TOL,
    GMM_N_COMPONENTS,
    GMM_COVARIANCE_TYPE,
    GMM_MAX_ITER,
    CPD_MODEL,
    CPD_PEN_VALUE,
    CPD_MIN_SIZE,
    BOCPD_HAZARD,
    PF_N_PARTICLES,
    PF_PHI,
    PF_SIGMA_ETA,
    PF_RESAMPLE_THRESH,
    SEED,
)


def build_math_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(np.float64)
    returns = df["log_return"].fillna(0).astype(np.float64)

    kalman_df = apply_kalman_filter(
        close,
        process_noise=KALMAN_PROCESS_NOISE,
        measurement_noise=KALMAN_MEASUREMENT_NOISE,
        dt=KALMAN_DT,
    )

    hmm_df = _run_live_hmm(df)
    gmm_df = _run_live_gmm(df)
    cpd_df = _run_live_cpd(df, returns)
    pf_df = apply_particle_filter(
        returns,
        n_particles=PF_N_PARTICLES,
        phi=PF_PHI,
        sigma_eta=PF_SIGMA_ETA,
        resample_thresh=PF_RESAMPLE_THRESH,
        seed=SEED,
    )

    return pd.concat([kalman_df, hmm_df, gmm_df, cpd_df, pf_df], axis=1)
```

- [ ] **Step 4: Implement live HMM/GMM/CPD helpers by copying the training-time output contract, not the simplified live proxy**

```python
def _run_live_cpd(feats: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    bocpd_df = apply_bocpd(returns, hazard_rate=BOCPD_HAZARD, obs_noise=0.01)
    signal_2d = np.column_stack([
        returns.values,
        feats["atr_14"].fillna(0).values if "atr_14" in feats.columns else returns.values,
    ])
    breakpoints = run_pelt(signal_2d, model=CPD_MODEL, pen=CPD_PEN_VALUE, min_size=CPD_MIN_SIZE)
    pelt_labels = pelt_segment_labels(len(feats), breakpoints)
    out = bocpd_df.copy()
    out["cpd_pelt_segment"] = pelt_labels.astype(np.int32)
    return out
```

```python
def _run_live_hmm(feats: pd.DataFrame) -> pd.DataFrame:
    from hmmlearn.hmm import GaussianHMM

    cols = [c for c in ["log_return", "rolling_std_14", "volume_zscore"] if c in feats.columns]
    X = np.nan_to_num(feats[cols].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    hmm_path = MODELS_DIR / "hmm_model.pkl"
    if hmm_path.exists():
        with open(hmm_path, "rb") as f:
            model = pickle.load(f)
    else:
        model = GaussianHMM(
            n_components=HMM_N_STATES,
            covariance_type=HMM_COVARIANCE_TYPE,
            n_iter=HMM_N_ITER,
            tol=HMM_TOL,
            random_state=SEED,
            verbose=False,
        )
        model.fit(X)

    states = model.predict(X)
    probs = model.predict_proba(X)
    out = pd.DataFrame(index=feats.index)
    out["hmm_state"] = states.astype(np.int8)
    for i in range(probs.shape[1]):
        out[f"hmm_prob_{i}"] = probs[:, i].astype(np.float32)

    durations = np.zeros(len(states), dtype=np.int32)
    run_length = 0
    for i in range(len(states)):
        if i == 0 or states[i] != states[i - 1]:
            run_length = 0
        else:
            run_length += 1
        durations[i] = run_length
    out["hmm_regime_duration"] = durations
    out["hmm_transition_prob"] = np.array([1.0 - model.transmat_[s, s] for s in states], dtype=np.float32)
    return out
```

```python
def _run_live_gmm(feats: pd.DataFrame) -> pd.DataFrame:
    gmm_path = MODELS_DIR / "gmm_model.pkl"
    X = np.nan_to_num(
        feats[["log_return", "atr_14", "volume_zscore"]].values.astype(np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if gmm_path.exists():
        with open(gmm_path, "rb") as f:
            gmm_dict = pickle.load(f)
        model = gmm_dict["model"]
        scaler = gmm_dict["scaler"]
    else:
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(X)
        model = GaussianMixture(
            n_components=GMM_N_COMPONENTS,
            covariance_type=GMM_COVARIANCE_TYPE,
            max_iter=GMM_MAX_ITER,
            random_state=SEED,
            verbose=0,
        )
        model.fit(scaler.transform(X))

    X_scaled = scaler.transform(X)
    labels = model.predict(X_scaled).astype(np.int8)
    probs = model.predict_proba(X_scaled).astype(np.float32)
    anomaly = (-model.score_samples(X_scaled)).astype(np.float32)

    mahal = np.zeros(len(X_scaled), dtype=np.float32)
    for i, k in enumerate(labels):
        diff = X_scaled[i] - model.means_[k]
        cov_inv = np.linalg.pinv(model.covariances_[k])
        mahal[i] = float(diff @ cov_inv @ diff)

    out = pd.DataFrame(index=feats.index)
    out["gmm_cluster"] = labels
    for i in range(probs.shape[1]):
        out[f"gmm_prob_{i}"] = probs[:, i]
    out["gmm_anomaly_score"] = anomaly
    out["gmm_mahalanobis"] = mahal
    return out
```

- [ ] **Step 5: Merge math outputs into the live feature frame and normalize the final dataset**

```python
def build_live_features_from_frames(bars: pd.DataFrame, ticks_df: pd.DataFrame | None) -> pd.DataFrame:
    tick_feats = _build_tick_feature_frame(ticks_df) if ticks_df is not None and len(ticks_df) else pd.DataFrame(index=bars.index)
    features = build_features(bars, tick_feats).reindex(bars.index)
    math_features = build_math_features(pd.concat([bars, features], axis=1))
    full_df = pd.concat([bars, features, math_features], axis=1)
    full_df = full_df.loc[:, ~full_df.columns.duplicated()].copy()
    full_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    full_df.ffill(inplace=True)
    full_df.fillna(0.0, inplace=True)
    return full_df
```

- [ ] **Step 6: Run the parity test suite to verify it passes**

Run: `rtk python -m pytest live_bot/test_live.py -v`
Expected: PASS for direct feature, math feature, LSTM contract, meta contract, and normalized probability tests.

- [ ] **Step 7: Commit**

```bash
rtk git add live_bot/features.py live_bot/test_live.py
rtk git commit -m "feat: port training math features into live inference"
```

---

### Task 4: Make engine contract validation explicit and fail closed on critical mismatches

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\live_bot\engine.py`
- Modify: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`
- Optional create: `D:\Dev\Trading\datatickbar\live_bot\exceptions.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`

- [ ] **Step 1: Add failing tests for contract enforcement**

```python
import pytest


def test_engine_raises_for_missing_lstm_columns():
    engine = QuantumEngine()
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)
    broken = features.drop(columns=[engine.feature_cols[0]])

    with pytest.raises(ValueError, match="Missing LSTM features"):
        engine.predict(broken)


def test_engine_raises_for_missing_meta_columns():
    engine = QuantumEngine()
    row = pd.Series({"log_return": 0.1})

    with pytest.raises(ValueError, match="Missing meta features"):
        engine.build_meta_features(row, {"sell": 0.2, "hold": 0.3, "buy": 0.5}, strict=True)
```

- [ ] **Step 2: Run the focused tests to verify they fail**

Run: `rtk python -m pytest live_bot/test_live.py -k "missing_lstm_columns or missing_meta_columns" -v`
Expected: FAIL because the current engine silently fills missing columns with `0.0` instead of rejecting broken input.

- [ ] **Step 3: Add explicit validators and remove silent zero-fill for required features**

```python
class QuantumEngine:
    def _require_columns(self, frame: pd.DataFrame, required: list[str], label: str) -> None:
        missing = sorted(set(required) - set(frame.columns))
        if missing:
            raise ValueError(f"Missing {label}: {missing}")

    def _require_series_keys(self, row: pd.Series, required: list[str], label: str) -> None:
        missing = sorted(set(required) - set(row.index))
        if missing:
            raise ValueError(f"Missing {label}: {missing}")
```

```python
def build_meta_features(self, df_row: pd.Series, lstm_probs: dict, strict: bool = True) -> pd.DataFrame:
    meta = {
        "lstm_prob_sell": lstm_probs["sell"],
        "lstm_prob_hold": lstm_probs["hold"],
        "lstm_prob_buy": lstm_probs["buy"],
        "lstm_confidence": max(lstm_probs.values()),
    }

    for c in df_row.index:
        if c.startswith(("hmm_", "kalman_", "gmm_", "cpd_", "pf_")):
            meta[c] = df_row[c]

    key_feats = [
        "log_return", "rsi_14", "atr_pct", "bb_pctb_14", "macd_hist",
        "adx_14", "volume_zscore", "hour_sin", "hour_cos", "session",
        "ret_M15", "rsi_M15", "is_london", "is_ny",
        "tick_order_flow_imbalance", "tick_realized_vol_ticks",
    ]

    if strict:
        self._require_series_keys(df_row, key_feats, "meta features")

    for name in key_feats:
        meta[f"feat_{name}"] = float(df_row[name])

    meta_df = pd.DataFrame([meta])
    missing_meta = sorted(set(self.meta_feature_cols) - set(meta_df.columns))
    if missing_meta:
        raise ValueError(f"Missing meta features: {missing_meta}")
    return meta_df[self.meta_feature_cols]
```

```python
def predict(self, recent_df: pd.DataFrame) -> dict:
    self._require_columns(recent_df, self.feature_cols, "LSTM features")
    if len(recent_df) < LSTM_SEQ_LEN:
        raise ValueError(f"Need at least {LSTM_SEQ_LEN} rows for live inference")

    seq_df = recent_df.iloc[-LSTM_SEQ_LEN:].copy()
    seq_scaled = self.scaler.transform(seq_df[self.feature_cols].values)
    x_tensor = torch.tensor(seq_scaled, dtype=torch.float32).unsqueeze(0).to(self.device)

    with torch.no_grad():
        logits = self.lstm(x_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    lstm_probs = {"sell": probs[0], "hold": probs[1], "buy": probs[2]}
    current_row = recent_df.iloc[-1]
    meta_df = self.build_meta_features(current_row, lstm_probs, strict=True)
    raw_probs = self.meta_learner.predict_proba(meta_df.values.astype(np.float32))[0]
    ...
```

- [ ] **Step 4: Make LSTM load failure fatal instead of silently degrading to hold-biased fallback**

```python
if not lstm_path.exists():
    raise FileNotFoundError(f"Missing LSTM weights: {lstm_path}")

from config import LSTM_HIDDEN_DIM, LSTM_NUM_LAYERS
self.lstm = BiLSTMModel(
    input_dim=len(self.feature_cols),
    hidden_dim=LSTM_HIDDEN_DIM,
    num_layers=LSTM_NUM_LAYERS,
)
self.lstm.load_state_dict(torch.load(lstm_path, map_location=self.device))
self.lstm.to(self.device)
self.lstm.eval()
```

- [ ] **Step 5: Run engine contract tests to verify they pass**

Run: `rtk python -m pytest live_bot/test_live.py -k "missing_lstm_columns or missing_meta_columns or normalized_probabilities" -v`
Expected: PASS, with explicit `ValueError` on contract violations and valid normalized output on correct frames.

- [ ] **Step 6: Commit**

```bash
rtk git add live_bot/engine.py live_bot/test_live.py
rtk git commit -m "fix: enforce live inference feature contracts"
```

---

### Task 5: Restrict MT5 position management to this bot and improve trade diagnostics

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\live_bot\bot.py`
- Modify: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`

- [ ] **Step 1: Add failing unit tests for position filtering and fail-closed behavior**

```python
from collections import namedtuple
from unittest.mock import Mock, patch

Position = namedtuple("Position", ["ticket", "symbol", "magic", "type", "volume"])


def test_get_active_position_filters_by_magic_number():
    from live_bot.bot import LiveBot

    bot = LiveBot.__new__(LiveBot)
    with patch("live_bot.bot.mt5.positions_get", return_value=[
        Position(1, "XAUUSD", 111111, 0, 0.01),
        Position(2, "XAUUSD", 777999, 0, 0.01),
    ]):
        pos = bot.get_active_position()

    assert pos.ticket == 2


def test_run_skips_trade_when_inference_raises():
    from live_bot.bot import LiveBot

    bot = LiveBot.__new__(LiveBot)
    bot.last_bar_time = None
    bot.bars_since_entry = 0
    bot.engine = Mock()
    bot.engine.predict.side_effect = ValueError("Missing LSTM features")
    bot.get_active_position = Mock(return_value=None)
    bot.open_position = Mock()

    with patch("live_bot.bot.fetch_live_data", return_value=pd.DataFrame({"close": [1.0]}, index=pd.date_range("2026-01-01", periods=1, freq="1min"))), \
         patch("live_bot.bot.mt5.copy_rates_from_pos", return_value=[{"time": 1}]), \
         patch("live_bot.bot.mt5.shutdown"), \
         patch("live_bot.bot.time.sleep", side_effect=KeyboardInterrupt):
        try:
            bot.run()
        except KeyboardInterrupt:
            pass

    bot.open_position.assert_not_called()
```

- [ ] **Step 2: Run the focused tests to verify they fail**

Run: `rtk python -m pytest live_bot/test_live.py -k "filters_by_magic_number or skips_trade_when_inference_raises" -v`
Expected: FAIL because `get_active_position()` currently returns the first symbol position without checking `magic`, and `run()` has no explicit inference-skip contract.

- [ ] **Step 3: Filter active positions by `MAGIC_NUMBER` and treat multiple owned positions as abnormal**

```python
def get_active_position(self):
    positions = mt5.positions_get(symbol=SYMBOL)
    if positions is None:
        print(f"[BOT] positions_get failed: {mt5.last_error()}")
        return None

    owned = [p for p in positions if getattr(p, "magic", None) == MAGIC_NUMBER]
    if not owned:
        return None
    if len(owned) > 1:
        print(f"[BOT] Multiple bot-owned positions detected for {SYMBOL}: {[p.ticket for p in owned]}")
    return owned[0]
```

- [ ] **Step 4: Improve order diagnostics and skip trading on inference errors instead of acting on partial state**

```python
def _log_trade_error(self, action: str, request: dict, result) -> None:
    print(
        f"[BOT] {action} failed | retcode={getattr(result, 'retcode', None)} "
        f"| request={request} | last_error={mt5.last_error()}"
    )


def close_position(self, position):
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        print(f"[BOT] symbol_info_tick failed: {mt5.last_error()}")
        return False
    ...
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        self._log_trade_error("close", request, result)
        return False
    print(f"[BOT] Closed position {position.ticket}")
    return True
```

```python
def run(self):
    print(f"=== Bot starting execution loop for {SYMBOL} ===")
    try:
        while True:
            ...
            try:
                df = fetch_live_data(SYMBOL)
                result = self.engine.predict(df)
            except Exception as exc:
                print(f"[BOT] Inference skipped: {exc}")
                continue
            ...
```

- [ ] **Step 5: Run the bot safety tests to verify they pass**

Run: `rtk python -m pytest live_bot/test_live.py -k "filters_by_magic_number or skips_trade_when_inference_raises" -v`
Expected: PASS, confirming the bot ignores foreign/manual positions and does not trade when inference is invalid.

- [ ] **Step 6: Commit**

```bash
rtk git add live_bot/bot.py live_bot/test_live.py
rtk git commit -m "fix: harden live bot position and trade handling"
```

---

### Task 6: Run the end-to-end verification suite and inspect live readiness

**Files:**
- Modify: `D:\Dev\Trading\datatickbar\live_bot\test_live.py` (only if minor assertion cleanup is needed)
- Test: `D:\Dev\Trading\datatickbar\live_bot\test_live.py`

- [ ] **Step 1: Run the full live bot test suite**

Run: `rtk python -m pytest live_bot/test_live.py -v`
Expected: PASS for feature parity, math parity, engine contract, and bot safety tests.

- [ ] **Step 2: Run a direct dry inference smoke test**

Run: `rtk python live_bot/test_live.py`
Expected: Prints a valid prediction dict with probabilities summing to ~1.0 and no missing-feature warnings.

- [ ] **Step 3: Run a code search to confirm the old mismatched feature names are gone from the live path**

Run: `rtk python - <<'PY'
from pathlib import Path
root = Path(r'D:/Dev/Trading/datatickbar/live_bot')
for needle in ['bb_pctb_20', 'order_flow_imbalance', 'realized_vol_ticks']:
    hits = []
    for path in root.glob('*.py'):
        text = path.read_text(encoding='utf-8')
        if needle in text:
            hits.append(path.name)
    print(needle, hits)
PY`
Expected: either empty results or occurrences only in compatibility/rename code that maps into the training-prefixed names.

- [ ] **Step 4: Inspect git diff before final handoff**

Run: `rtk git diff -- live_bot/features.py live_bot/engine.py live_bot/bot.py live_bot/test_live.py`
Expected: Diff shows only parity, validation, and execution-safety changes — no unrelated refactors.

- [ ] **Step 5: Commit**

```bash
rtk git add live_bot/features.py live_bot/engine.py live_bot/bot.py live_bot/test_live.py
rtk git commit -m "feat: align live bot inference with training pipeline"
```

---

## Self-Review

- **Spec coverage:**
  - Training/live feature parity is covered by Tasks 1-3.
  - Meta-feature and LSTM contract enforcement is covered by Task 4.
  - `MAGIC_NUMBER` position ownership and MT5 diagnostics are covered by Task 5.
  - Verification before handoff is covered by Task 6.
- **Placeholder scan:** No `TODO`/`TBD` placeholders remain; every task includes concrete code and commands.
- **Type consistency:** The plan consistently uses `build_live_features_from_frames()`, `build_math_features()`, `build_meta_features(..., strict=True)`, and the training feature names expected by the saved model artifacts.
