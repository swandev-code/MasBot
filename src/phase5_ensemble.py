"""
Phase 5: Ensemble Meta-Learner
Stacks all model outputs with XGBoost meta-learner + probability calibration.
Output: ensemble_predictions.parquet + meta_learner.pkl
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report
import xgboost as xgb

from src.config import (
    LABELED_DATASET_PKL, MATH_FEATURES_PKL, LSTM_PRED_PKL,
    ENSEMBLE_PKL, MODEL_DIR, XGB_PARAMS,
    SIGNAL_BUY_THRESH, SIGNAL_SELL_THRESH, SIGNAL_CPD_MAX_PROB,
    SEED, WF_SPLITS
)


# ??? Build Meta-Feature Matrix ???????????????????????????????????????????????

def build_meta_features(labeled_df: pd.DataFrame,
                         math_df: pd.DataFrame,
                         lstm_pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    Stack all base model outputs into a meta-feature matrix.
    """
    meta = pd.DataFrame(index=labeled_df.index)

    # ?? LSTM predictions ??
    if lstm_pred_df is not None:
        for col in ["lstm_prob_sell", "lstm_prob_hold", "lstm_prob_buy", "lstm_confidence"]:
            if col in lstm_pred_df.columns:
                meta[col] = lstm_pred_df[col].reindex(meta.index).fillna(0)

    # ?? HMM features ??
    hmm_cols = [c for c in math_df.columns if c.startswith("hmm_")]
    for c in hmm_cols:
        meta[c] = math_df[c].reindex(meta.index).fillna(0)

    # ?? Kalman features ??
    kalman_cols = [c for c in math_df.columns if c.startswith("kalman_")]
    for c in kalman_cols:
        meta[c] = math_df[c].reindex(meta.index).fillna(0)

    # ?? GMM features ??
    gmm_cols = [c for c in math_df.columns if c.startswith("gmm_")]
    for c in gmm_cols:
        meta[c] = math_df[c].reindex(meta.index).fillna(0)

    # ?? CPD features ??
    cpd_cols = [c for c in math_df.columns if c.startswith("cpd_")]
    for c in cpd_cols:
        meta[c] = math_df[c].reindex(meta.index).fillna(0)

    # ?? Particle Filter features ??
    pf_cols = [c for c in math_df.columns if c.startswith("pf_")]
    for c in pf_cols:
        meta[c] = math_df[c].reindex(meta.index).fillna(0)

    # ?? Direct feature signals (top N by importance from Phase 4 intuition) ??
    key_feats = [
        "log_return", "rsi_14", "atr_pct", "bb_pctb_14",
        "macd_hist", "adx_14", "volume_zscore", "hour_sin", "hour_cos",
        "session", "ret_M15", "rsi_M15", "is_london", "is_ny",
        "tick_order_flow_imbalance", "tick_realized_vol_ticks",
    ]
    for f in key_feats:
        if f in labeled_df.columns:
            meta[f"feat_{f}"] = labeled_df[f].reindex(meta.index).fillna(0)

    meta.replace([np.inf, -np.inf], np.nan, inplace=True)
    meta.fillna(0, inplace=True)
    return meta


# ??? XGBoost Base & Meta-Learner ?????????????????????????????????????????????

def train_xgb_base(X: np.ndarray, y: np.ndarray,
                   feat_names: list) -> xgb.XGBClassifier:
    """Train XGBoost base model on the full feature matrix."""
    # Map labels: -1?0, 0?1, +1?2
    y_mapped = (y + 1).astype(int)

    # Class weights
    classes, counts = np.unique(y_mapped, return_counts=True)
    weight_map = {cls: len(y_mapped) / (3 * cnt)
                  for cls, cnt in zip(classes, counts)}
    sample_weights = np.array([weight_map.get(yi, 1.0) for yi in y_mapped])

    params = XGB_PARAMS.copy()
    params.pop("use_label_encoder", None)
    model = xgb.XGBClassifier(
        **params,
        num_class=3,
        objective="multi:softprob",
    )
    model.fit(
        X, y_mapped,
        sample_weight=sample_weights,
        eval_set=[(X, y_mapped)],
        verbose=False,
    )
    return model


# ??? Walk-Forward Ensemble ???????????????????????????????????????????????????

def walk_forward_ensemble(meta_df: pd.DataFrame,
                           labels: np.ndarray,
                           df_index: pd.DatetimeIndex) -> tuple:
    """
    Walk-forward XGBoost meta-learner training.
    Returns (oof_probs, oof_preds) arrays.
    """
    X = meta_df.values.astype(np.float32)
    y = labels  # {-1, 0, +1}

    oof_probs = np.full((len(X), 3), np.nan, dtype=np.float32)
    oof_preds = np.full(len(X), np.nan, dtype=np.float32)

    for fold_idx, (train_start, train_end, val_end) in enumerate(WF_SPLITS):
        print(f"   Fold {fold_idx+1}/{len(WF_SPLITS)}: "
              f"train?{train_end} | val?{val_end}")

        train_mask = (df_index >= train_start) & (df_index < train_end)
        val_mask   = (df_index >= train_end)   & (df_index < val_end)

        if train_mask.sum() < 100 or val_mask.sum() == 0:
            print("   [WARN]  Skipping — insufficient data.")
            continue

        X_train, y_train = X[train_mask], y[train_mask]
        X_val,   y_val   = X[val_mask],   y[val_mask]

        y_train_mapped = (y_train + 1).astype(int)

        # Class weights
        classes, counts = np.unique(y_train_mapped, return_counts=True)
        weight_map = {cls: len(y_train_mapped) / (3 * cnt)
                      for cls, cnt in zip(classes, counts)}
        sw = np.array([weight_map.get(yi, 1.0) for yi in y_train_mapped])

        params = XGB_PARAMS.copy()
        params.pop("use_label_encoder", None)
        model = xgb.XGBClassifier(
            **params,
            num_class=3,
            objective="multi:softprob",
        )
        model.fit(
            X_train, y_train_mapped,
            sample_weight=sw,
            eval_set=[(X_val, (y_val + 1).astype(int))],
            verbose=False,
        )

        # Predict
        probs = model.predict_proba(X_val)   # (n_val, 3) ? [sell, hold, buy]
        preds = probs.argmax(axis=1) - 1     # back to {-1, 0, +1}

        oof_probs[val_mask] = probs
        oof_preds[val_mask] = preds

        # Report
        valid_val = (y_val != 0) | True  # all
        acc = np.mean(y_val == preds)
        win = np.mean(y_val[preds != 0] == preds[preds != 0]) if (preds != 0).sum() > 0 else 0
        print(f"      Accuracy={acc:.4f} | Win Rate (excl. hold)={win:.4f}")

    # Save final model trained on all data
    print("\n   Training final meta-learner on all data...")
    y_mapped = (y + 1).astype(int)
    classes, counts = np.unique(y_mapped, return_counts=True)
    weight_map = {cls: len(y_mapped) / (3 * cnt)
                  for cls, cnt in zip(classes, counts)}
    sw_all = np.array([weight_map.get(yi, 1.0) for yi in y_mapped])

    params = XGB_PARAMS.copy()
    params.pop("use_label_encoder", None)
    final_model = xgb.XGBClassifier(
        **params,
        num_class=3,
        objective="multi:softprob",
    )
    final_model.fit(X, y_mapped, sample_weight=sw_all, verbose=False)

    with open(MODEL_DIR / "meta_learner.pkl", "wb") as f:
        pickle.dump(final_model, f)
    print(f"   Meta-learner saved ? {MODEL_DIR}/meta_learner.pkl")

    # Feature importances
    fi = pd.DataFrame({
        "feature": meta_df.columns.tolist(),
        "importance": final_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    fi.to_csv(MODEL_DIR / "meta_feature_importance.csv", index=False)

    return oof_probs, oof_preds


# ??? Probability Calibration ?????????????????????????????????????????????????

def calibrate_probs(X: np.ndarray,
                     y: np.ndarray,
                     raw_probs: np.ndarray) -> np.ndarray:
    """
    Platt Scaling: fit a logistic regression on raw probabilities.
    Returns calibrated probabilities.
    """
    from sklearn.linear_model import LogisticRegression

    # Only calibrate on non-NaN predictions
    valid = ~np.isnan(raw_probs[:, 0])
    if valid.sum() < 100:
        return raw_probs

    calibrators = []
    calibrated  = raw_probs.copy()
    y_mapped    = y + 1  # {0, 1, 2}

    for k in range(3):
        # Binary calibration per class (one-vs-rest)
        y_bin = (y_mapped == k).astype(int)
        X_cal = raw_probs[valid, k].reshape(-1, 1)
        y_cal = y_bin[valid]
        try:
            cal = LogisticRegression(max_iter=1000)
            cal.fit(X_cal, y_cal)
            calibrated[valid, k] = cal.predict_proba(X_cal)[:, 1]
            calibrators.append(cal)
        except Exception:
            calibrators.append(None)

    with open(MODEL_DIR / "calibrator.pkl", "wb") as f:
        pickle.dump(calibrators, f)
    print(f"   Calibrator saved ? {MODEL_DIR}/calibrator.pkl")

    # Renormalize
    row_sums = calibrated.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    calibrated /= row_sums

    return calibrated


# ??? Signal Generator ????????????????????????????????????????????????????????

def generate_signals(probs: np.ndarray,
                      cpd_change_prob: np.ndarray = None,
                      hmm_state: np.ndarray = None) -> np.ndarray:
    """
    Trading signal with multi-model confirmation filters.
    +1=BUY, -1=SELL, 0=HOLD
    """
    prob_sell = probs[:, 0]
    prob_buy  = probs[:, 2]
    signals   = np.zeros(len(probs), dtype=np.int8)

    buy_cond  = prob_buy  > SIGNAL_BUY_THRESH
    sell_cond = prob_sell > SIGNAL_SELL_THRESH

    # Optional CPD filter: don't trade during high change-point probability
    if cpd_change_prob is not None:
        cpd_filter = cpd_change_prob < SIGNAL_CPD_MAX_PROB
        buy_cond  &= cpd_filter
        sell_cond &= cpd_filter

    # Optional HMM state filter
    # State 2 = high vol / chaotic ? avoid
    if hmm_state is not None:
        hmm_filter = hmm_state != 2
        buy_cond  &= hmm_filter
        sell_cond &= hmm_filter

    signals[buy_cond]  =  1
    signals[sell_cond] = -1
    return signals


# ??? Main ????????????????????????????????????????????????????????????????????

def run():
    print("\n" + "=" * 60)
    print("  PHASE 5: ENSEMBLE META-LEARNER")
    print("=" * 60)

    print("[LOAD] Loading data...")
    labeled_df = pd.read_parquet(LABELED_DATASET_PKL)
    math_df    = pd.read_parquet(MATH_FEATURES_PKL)

    lstm_pred_df = None
    if LSTM_PRED_PKL.exists():
        lstm_pred_df = pd.read_parquet(LSTM_PRED_PKL)
    else:
        print("  [WARN]  LSTM predictions not found — ensemble will run without them.")

    # Build meta-feature matrix
    print("\n[LINK] Building meta-feature matrix...")
    meta_df = build_meta_features(labeled_df, math_df, lstm_pred_df)
    print(f"   Meta-features: {meta_df.shape}")

    labels = labeled_df["tb_label"].values.astype(np.int8)

    # Walk-forward ensemble training
    print("\n[AI] Walk-forward XGBoost meta-learner:")
    oof_probs, oof_preds = walk_forward_ensemble(
        meta_df, labels, labeled_df.index
    )

    # Calibrate
    print("\n[AIM] Calibrating probabilities...")
    valid = ~np.isnan(oof_probs[:, 0])
    cal_probs = oof_probs.copy()
    if valid.sum() > 1000:
        cal_probs = calibrate_probs(
            meta_df.values, labels, oof_probs
        )

    # Generate trading signals
    cpd_prob  = math_df["cpd_change_prob"].values  if "cpd_change_prob"  in math_df.columns else None
    hmm_state = math_df["hmm_state"].values.astype(int) if "hmm_state" in math_df.columns else None

    signals = generate_signals(cal_probs, cpd_prob, hmm_state)

    # Compile results
    out = pd.DataFrame(index=labeled_df.index)
    out["ensemble_prob_sell"] = cal_probs[:, 0]
    out["ensemble_prob_hold"] = cal_probs[:, 1]
    out["ensemble_prob_buy"]  = cal_probs[:, 2]
    out["ensemble_pred"]      = np.where(np.isnan(oof_preds), 0, oof_preds.astype(int))
    out["signal"]             = signals
    out["confidence"]         = np.nanmax(cal_probs, axis=1)
    out["tb_label"]           = labels

    # Compute overall stats
    valid_mask = ~np.isnan(oof_preds)
    if valid_mask.sum() > 0:
        acc = np.mean(labels[valid_mask] == oof_preds[valid_mask].astype(int))
        print(f"\n[CHART] Overall OOF Accuracy: {acc:.4f}")

        # Win rate for non-HOLD signals
        sig_mask = signals != 0
        if sig_mask.sum() > 0:
            wins = np.sum(labels[sig_mask] == signals[sig_mask])
            wr   = wins / sig_mask.sum()
            print(f"   Signal Win Rate (non-HOLD): {wr:.4f} | "
                  f"Signals issued: {sig_mask.sum():,}")

    out.to_parquet(ENSEMBLE_PKL, index=True)
    print(f"\n[OK] Phase 5 complete — ensemble saved ? {ENSEMBLE_PKL}")
    return out


if __name__ == "__main__":
    run()
