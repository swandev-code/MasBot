import os
import sys
import pickle
from collections import namedtuple
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

# Add the parent directory to sys.path so it acts like a module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from live_bot.engine import QuantumEngine
from live_bot.features import build_live_features_from_frames
from live_bot.config import LSTM_SEQ_LEN, MAGIC_NUMBER

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
Position = namedtuple("Position", ["ticket", "symbol", "magic", "type", "volume"])


@pytest.fixture(scope="module")
def engine():
    return QuantumEngine()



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



def test_live_features_cover_meta_contract(engine):
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)

    meta_df = engine.build_meta_features(features.iloc[-1], {"sell": 0.2, "hold": 0.3, "buy": 0.5})
    missing = sorted(set(engine.meta_feature_cols) - set(meta_df.columns))
    assert missing == []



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



def test_engine_predict_returns_normalized_probabilities(engine):
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)

    result = engine.predict(features)

    assert set(result) == {"sell", "hold", "buy", "confidence", "action"}
    assert np.isclose(result["sell"] + result["hold"] + result["buy"], 1.0, atol=1e-5)
    assert result["action"] in {-1, 0, 1}



def test_engine_raises_for_missing_lstm_columns(engine):
    bars = _sample_bars()
    ticks = _sample_ticks(bars.index)
    features = build_live_features_from_frames(bars, ticks)
    broken = features.drop(columns=[engine.feature_cols[0]])

    with pytest.raises(ValueError, match="Missing LSTM features"):
        engine.predict(broken)



def test_engine_raises_for_missing_meta_columns(engine):
    row = pd.Series({"log_return": 0.1})

    with pytest.raises(ValueError, match="Missing meta features"):
        engine.build_meta_features(row, {"sell": 0.2, "hold": 0.3, "buy": 0.5}, strict=True)



def test_get_active_position_filters_by_magic_number():
    from live_bot.bot import LiveBot

    bot = LiveBot.__new__(LiveBot)
    with patch(
        "live_bot.bot.mt5.positions_get",
        return_value=[
            Position(1, "XAUUSD", 111111, 0, 0.01),
            Position(2, "XAUUSD", MAGIC_NUMBER, 0, 0.01),
        ],
    ):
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

    with patch(
        "live_bot.bot.fetch_live_data",
        return_value=pd.DataFrame({"close": [1.0]}, index=pd.date_range("2026-01-01", periods=1, freq="1min")),
    ), patch("live_bot.bot.mt5.copy_rates_from_pos", return_value=[{"time": 1}]), patch(
        "live_bot.bot.mt5.shutdown"
    ), patch("live_bot.bot.time.sleep", side_effect=KeyboardInterrupt):
        try:
            bot.run()
        except KeyboardInterrupt:
            pass

    bot.open_position.assert_not_called()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
