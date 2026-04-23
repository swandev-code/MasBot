import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import LSTM_HIDDEN_DIM, LSTM_NUM_LAYERS, LSTM_SEQ_LEN
from src.phase4_lstm import BiLSTMModel

BASE_DIR = Path(__file__).parent.absolute()
MODELS_DIR = BASE_DIR / "models"


class QuantumEngine:
    def __init__(self):
        print("[ENGINE] Loading brains into memory...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        meta_path = MODELS_DIR / "meta_learner.pkl"
        if not meta_path.exists():
            raise FileNotFoundError("meta_learner.pkl not found!")
        with open(meta_path, "rb") as f:
            self.meta_learner = pickle.load(f)

        cal_path = MODELS_DIR / "calibrator.pkl"
        if cal_path.exists():
            with open(cal_path, "rb") as f:
                self.calibrators = pickle.load(f)
        else:
            self.calibrators = None
            print("[WARN] calibrator.pkl not found. Using raw XGBoost probabilities.")

        scaler_path = MODELS_DIR / "scaler_fold_4.pkl"
        feats_path = MODELS_DIR / "feature_cols.pkl"
        if not scaler_path.exists() or not feats_path.exists():
            raise FileNotFoundError("LSTM scaler or feature_cols missing!")

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
        with open(feats_path, "rb") as f:
            self.feature_cols = pickle.load(f)

        fi_path = MODELS_DIR / "meta_feature_importance.csv"
        if not fi_path.exists():
            raise FileNotFoundError("meta_feature_importance.csv missing! Cannot infer feature order.")
        fi_df = pd.read_csv(fi_path)
        self.meta_feature_cols = fi_df["feature"].tolist()

        lstm_path = MODELS_DIR / "lstm_fold_4.pt"
        if not lstm_path.exists():
            raise FileNotFoundError(f"Missing LSTM weights: {lstm_path}")

        self.lstm = BiLSTMModel(
            input_dim=len(self.feature_cols),
            hidden_dim=LSTM_HIDDEN_DIM,
            num_layers=LSTM_NUM_LAYERS,
        )
        self.lstm.load_state_dict(torch.load(lstm_path, map_location=self.device))
        self.lstm.to(self.device)
        self.lstm.eval()

        print("[ENGINE] Initialization complete. Ready for live inference.")

    def _require_columns(self, frame: pd.DataFrame, required: list[str], label: str) -> None:
        missing = sorted(set(required) - set(frame.columns))
        if missing:
            raise ValueError(f"Missing {label}: {missing}")

    def _require_series_keys(self, row: pd.Series, required: list[str], label: str) -> None:
        missing = sorted(set(required) - set(row.index))
        if missing:
            raise ValueError(f"Missing {label}: {missing}")

    def build_meta_features(self, df_row: pd.Series, lstm_probs: dict, strict: bool = False) -> pd.DataFrame:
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
            "log_return",
            "rsi_14",
            "atr_pct",
            "bb_pctb_14",
            "macd_hist",
            "adx_14",
            "volume_zscore",
            "hour_sin",
            "hour_cos",
            "session",
            "ret_M15",
            "rsi_M15",
            "is_london",
            "is_ny",
            "tick_order_flow_imbalance",
            "tick_realized_vol_ticks",
        ]

        if strict:
            self._require_series_keys(df_row, key_feats, "meta features")

        for name in key_feats:
            if name in df_row:
                meta[f"feat_{name}"] = float(df_row[name])

        meta_df = pd.DataFrame([meta])
        missing_meta = sorted(set(self.meta_feature_cols) - set(meta_df.columns))
        if missing_meta:
            raise ValueError(f"Missing meta features: {missing_meta}")
        return meta_df[self.meta_feature_cols]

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

        final_probs = raw_probs.copy()
        if self.calibrators is not None:
            calibrated = np.zeros(3)
            for k in range(3):
                cal = self.calibrators[k]
                if cal is not None:
                    calibrated[k] = cal.predict_proba(raw_probs[k].reshape(-1, 1))[0, 1]
                else:
                    calibrated[k] = raw_probs[k]
            total = np.sum(calibrated)
            if total > 0:
                final_probs = calibrated / total

        return {
            "sell": float(final_probs[0]),
            "hold": float(final_probs[1]),
            "buy": float(final_probs[2]),
            "confidence": float(np.max(final_probs)),
            "action": int(np.argmax(final_probs) - 1),
        }
