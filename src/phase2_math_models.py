"""
Phase 2: Mathematical Models Layer
Applies: Kalman Filter, HMM, GMM, CPD (PELT + BOCPD), Particle Filter
Output:  math_model_features.parquet
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    FEATURES_MATRIX_PKL, MATH_FEATURES_PKL, MODEL_DIR,
    KALMAN_PROCESS_NOISE, KALMAN_MEASUREMENT_NOISE, KALMAN_DT,
    HMM_N_STATES, HMM_COVARIANCE_TYPE, HMM_N_ITER, HMM_TOL,
    GMM_N_COMPONENTS, GMM_COVARIANCE_TYPE, GMM_MAX_ITER,
    CPD_MODEL, CPD_PEN_VALUE, CPD_MIN_SIZE, BOCPD_HAZARD,
    PF_N_PARTICLES, PF_PHI, PF_SIGMA_ETA, PF_RESAMPLE_THRESH,
    SEED
)
from src.utils.kalman import apply_kalman_filter
from src.utils.cpd import apply_bocpd, run_pelt, pelt_segment_labels
from src.utils.particle_filter import apply_particle_filter


# ??? 1. Kalman Filter ????????????????????????????????????????????????????????

def run_kalman(feats: pd.DataFrame) -> pd.DataFrame:
    print("   [B] Kalman Filter...")
    close = feats["close"].astype(np.float64)
    kdf   = apply_kalman_filter(
        close,
        process_noise=KALMAN_PROCESS_NOISE,
        measurement_noise=KALMAN_MEASUREMENT_NOISE,
        dt=KALMAN_DT,
    )
    return kdf


# ??? 2. Hidden Markov Model ??????????????????????????????????????????????????

def run_hmm(feats: pd.DataFrame) -> pd.DataFrame:
    print("   [G] Hidden Markov Model...")
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        raise ImportError("pip install hmmlearn")

    # Feature vector for HMM: log_return, rolling_std_14, volume_zscore
    hmm_cols = ["log_return", "rolling_std_14", "volume_zscore"]
    # Use only available columns
    available = [c for c in hmm_cols if c in feats.columns]
    if not available:
        available = ["log_return"]

    X = feats[available].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    model = GaussianHMM(
        n_components=HMM_N_STATES,
        covariance_type=HMM_COVARIANCE_TYPE,
        n_iter=HMM_N_ITER,
        tol=HMM_TOL,
        random_state=SEED,
        verbose=False,
    )
    print("      Training HMM (Baum-Welch)...")
    model.fit(X)

    # Viterbi decoding
    states = model.predict(X)

    # Posterior probabilities
    log_probs  = model.predict_proba(X)  # (n, n_states)

    out = pd.DataFrame(index=feats.index)
    out["hmm_state"] = states.astype(np.int8)
    for k in range(HMM_N_STATES):
        out[f"hmm_prob_{k}"] = log_probs[:, k].astype(np.float32)

    # Regime duration (bars since last state change)
    diffs = np.diff(states, prepend=states[0])
    change_flags = (diffs != 0).astype(int)
    run_lens = np.zeros(len(states), dtype=np.int32)
    cur = 0
    for i, flag in enumerate(change_flags):
        cur = 0 if flag else cur + 1
        run_lens[i] = cur
    out["hmm_regime_duration"] = run_lens

    # P(transition) = P(state at t+1 != state at t)
    # Estimated from transition matrix A
    A = model.transmat_
    trans_probs = np.array([1.0 - A[s, s] for s in states], dtype=np.float32)
    out["hmm_transition_prob"] = trans_probs

    # Save model
    with open(MODEL_DIR / "hmm_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"      HMM saved ? {MODEL_DIR}/hmm_model.pkl")

    return out


# ??? 3. Gaussian Mixture Model ???????????????????????????????????????????????

def run_gmm(feats: pd.DataFrame) -> pd.DataFrame:
    print("   [Y] Gaussian Mixture Model...")
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    gmm_cols = ["log_return", "atr_14", "volume_zscore"]
    available = [c for c in gmm_cols if c in feats.columns]
    X = feats[available].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = GaussianMixture(
        n_components=GMM_N_COMPONENTS,
        covariance_type=GMM_COVARIANCE_TYPE,
        max_iter=GMM_MAX_ITER,
        random_state=SEED,
        verbose=0,
    )
    print("      Training GMM (EM)...")
    model.fit(X_scaled)

    labels  = model.predict(X_scaled).astype(np.int8)
    probs   = model.predict_proba(X_scaled).astype(np.float32)
    log_p   = model.score_samples(X_scaled)             # log P(x)
    anomaly = -log_p                                     # negative log-likelihood

    # Mahalanobis distance to nearest cluster centroid
    def _mahal_to_component(x, mu, cov):
        diff = x - mu
        cov_inv = np.linalg.pinv(cov)
        return float(diff @ cov_inv @ diff)

    mahal = np.zeros(len(X_scaled), dtype=np.float32)
    k_star = labels
    for i in range(len(X_scaled)):
        k = k_star[i]
        mahal[i] = _mahal_to_component(
            X_scaled[i],
            model.means_[k],
            model.covariances_[k]
        )

    out = pd.DataFrame(index=feats.index)
    out["gmm_cluster"]  = labels
    for k in range(GMM_N_COMPONENTS):
        out[f"gmm_prob_{k}"] = probs[:, k]
    out["gmm_anomaly_score"]  = anomaly.astype(np.float32)
    out["gmm_mahalanobis"]    = mahal

    # Save model & scaler
    with open(MODEL_DIR / "gmm_model.pkl", "wb") as f:
        pickle.dump({"model": model, "scaler": scaler}, f)
    print(f"      GMM saved ? {MODEL_DIR}/gmm_model.pkl")

    return out


# ??? 4. Change Point Detection ???????????????????????????????????????????????

def run_cpd(feats: pd.DataFrame) -> pd.DataFrame:
    print("   [R] Change Point Detection...")
    returns = feats["log_return"].fillna(0)

    # --- BOCPD (online) ---
    print("      BOCPD (online, bar-by-bar)...")
    bocpd_df = apply_bocpd(
        returns,
        hazard_rate=BOCPD_HAZARD,
        obs_noise=0.01,
    )

    # --- PELT (offline) — downsample to avoid O(n²) OOM on large datasets ---
    print("      PELT (offline)...")
    PELT_MAX_BARS = 100_000   # ruptures is O(n²) memory; cap safely
    try:
        full_len = len(feats)
        if full_len > PELT_MAX_BARS:
            step = max(1, full_len // PELT_MAX_BARS)
            print(f"      Downsampling {full_len:,} → {full_len // step:,} bars for PELT (step={step})")
            ret_down = returns.values[::step]
            atr_col  = feats["atr_14"].fillna(0).values if "atr_14" in feats.columns else returns.values
            atr_down = atr_col[::step]
            signal_ds = np.column_stack([ret_down, atr_down])
            breakpoints_ds = run_pelt(signal_ds, model=CPD_MODEL,
                                      pen=CPD_PEN_VALUE, min_size=max(10, CPD_MIN_SIZE // step))
            # Map downsampled breakpoints back to full-resolution indices
            # breakpoints_ds are indices into down-sampled array → multiply by step
            bp_full   = [min(bp * step, full_len) for bp in breakpoints_ds]
            bp_full[-1] = full_len          # ensure last breakpoint == full length
            pelt_labels = pelt_segment_labels(full_len, bp_full)
            print(f"      PELT found {len(bp_full)-1} change points.")
        else:
            signal_2d = np.column_stack([
                returns.values,
                feats["atr_14"].fillna(0).values if "atr_14" in feats.columns else returns.values,
            ])
            breakpoints = run_pelt(signal_2d, model=CPD_MODEL,
                                   pen=CPD_PEN_VALUE, min_size=CPD_MIN_SIZE)
            pelt_labels = pelt_segment_labels(full_len, breakpoints)
            print(f"      PELT found {len(breakpoints)-1} change points.")
    except Exception as e:
        print(f"      [WARN]  PELT failed: {e}")
        pelt_labels = np.zeros(len(feats), dtype=np.int32)

    out = bocpd_df.copy()
    out["cpd_pelt_segment"] = pelt_labels.astype(np.int32)
    return out


# ??? 5. Particle Filter ??????????????????????????????????????????????????????

def run_particle_filter(feats: pd.DataFrame) -> pd.DataFrame:
    print("   [P] Particle Filter (SIR — Stochastic Volatility)...")
    log_ret = feats["log_return"].fillna(0).astype(np.float64)

    pf_df = apply_particle_filter(
        log_ret,
        n_particles=PF_N_PARTICLES,
        phi=PF_PHI,
        sigma_eta=PF_SIGMA_ETA,
        resample_thresh=PF_RESAMPLE_THRESH,
        seed=SEED,
    )
    return pf_df


# ??? Main ????????????????????????????????????????????????????????????????????

def run():
    print("\n" + "=" * 60)
    print("  PHASE 2: MATHEMATICAL MODELS")
    print("=" * 60)

    print("[LOAD] Loading feature matrix...")
    feats = pd.read_parquet(FEATURES_MATRIX_PKL)
    print(f"   Loaded: {feats.shape}")

    print("\n[MATH] Applying mathematical models:")
    kalman_df = run_kalman(feats)
    hmm_df    = run_hmm(feats)
    gmm_df    = run_gmm(feats)
    cpd_df    = run_cpd(feats)
    pf_df     = run_particle_filter(feats)

    # Combine all model outputs
    print("\n[LINK] Merging all model features...")
    math_feats = pd.concat([kalman_df, hmm_df, gmm_df, cpd_df, pf_df], axis=1)

    # Ensure no index misalignment
    math_feats = math_feats.reindex(feats.index)
    math_feats.replace([np.inf, -np.inf], np.nan, inplace=True)
    math_feats.ffill(inplace=True)
    math_feats.fillna(0, inplace=True)

    # Cast to float32
    for col in math_feats.select_dtypes(include=[np.float64]).columns:
        math_feats[col] = math_feats[col].astype(np.float32)

    math_feats.to_parquet(MATH_FEATURES_PKL, index=True)
    print(f"\n[OK] Phase 2 complete — math features shape: {math_feats.shape}")
    print(f"   Saved ? {MATH_FEATURES_PKL}")
    return math_feats


if __name__ == "__main__":
    run()
