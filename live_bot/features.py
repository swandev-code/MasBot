import pickle
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

from config import FETCH_BARS
from src.config import (
    BOCPD_HAZARD,
    CPD_MIN_SIZE,
    CPD_MODEL,
    CPD_PEN_VALUE,
    GMM_COVARIANCE_TYPE,
    GMM_MAX_ITER,
    GMM_N_COMPONENTS,
    HMM_COVARIANCE_TYPE,
    HMM_N_ITER,
    HMM_N_STATES,
    HMM_TOL,
    KALMAN_DT,
    KALMAN_MEASUREMENT_NOISE,
    KALMAN_PROCESS_NOISE,
    PF_N_PARTICLES,
    PF_PHI,
    PF_RESAMPLE_THRESH,
    PF_SIGMA_ETA,
    SEED,
)
from src.phase1_feature_engineering import build_features
from src.utils.cpd import apply_bocpd, pelt_segment_labels, run_pelt
from src.utils.kalman import apply_kalman_filter
from src.utils.particle_filter import apply_particle_filter

BASE_DIR = Path(__file__).parent.absolute()
MODELS_DIR = BASE_DIR / "models"


def _prepare_bars_frame(rates) -> pd.DataFrame:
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


def build_tick_features(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.copy()
    chunk["mid"] = (chunk["bid"] + chunk["ask"]) / 2.0
    chunk["spread"] = chunk["ask"] - chunk["bid"]
    chunk["ret"] = chunk["mid"].pct_change().fillna(0)

    chunk["uptick"] = (chunk["mid"].diff() > 0).astype(np.int8)
    chunk["downtick"] = (chunk["mid"].diff() < 0).astype(np.int8)

    grp = chunk.groupby("datetime_min")
    agg = pd.DataFrame(index=grp.groups.keys())
    agg.index.name = "datetime"

    agg["tick_count"] = grp["mid"].count()
    agg["bid_ask_spread_mean"] = grp["spread"].mean()
    agg["bid_ask_spread_std"] = grp["spread"].std().fillna(0)
    agg["tick_intensity"] = agg["tick_count"] / 60.0
    agg["price_velocity"] = (grp["mid"].last() - grp["mid"].first()) / (agg["tick_count"] + 1e-9)
    agg["order_flow_imbalance"] = (grp["uptick"].sum() - grp["downtick"].sum()) / (agg["tick_count"] + 1e-9)
    agg["tick_return_skew"] = grp["ret"].skew().fillna(0)
    agg["tick_return_kurt"] = grp["ret"].apply(lambda x: x.kurt() if len(x) >= 4 else 0.0).fillna(0)
    agg["realized_vol_ticks"] = grp["ret"].apply(lambda x: float(np.sqrt((x**2).sum())))

    def _entropy(x):
        if len(x) < 5:
            return 0.0
        cuts = pd.cut(x, bins=5, labels=False)
        counts = cuts.value_counts(normalize=True)
        p = counts[counts > 0].values
        return float(-np.sum(p * np.log(p + 1e-12)))

    def _max_dd(x):
        prices = x.values
        peaks = np.maximum.accumulate(prices)
        dds = (peaks - prices) / (peaks + 1e-9)
        return float(dds.max())

    agg["tick_entropy"] = grp["ret"].apply(_entropy)
    agg["max_drawdown_ticks"] = grp["mid"].apply(_max_dd)
    return agg.astype(np.float32)


def _build_tick_feature_frame(ticks_df: pd.DataFrame | None, bar_index: pd.Index) -> pd.DataFrame:
    if ticks_df is None or len(ticks_df) == 0:
        return pd.DataFrame(index=bar_index)

    base = build_tick_features(ticks_df)
    return base.reindex(bar_index).fillna(0.0)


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


def _run_live_gmm(feats: pd.DataFrame) -> pd.DataFrame:
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    X = np.nan_to_num(
        feats[["log_return", "atr_14", "volume_zscore"]].values.astype(np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    gmm_path = MODELS_DIR / "gmm_model.pkl"
    if gmm_path.exists():
        with open(gmm_path, "rb") as f:
            gmm_dict = pickle.load(f)
        model = gmm_dict["model"]
        scaler = gmm_dict["scaler"]
    else:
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


def _run_live_cpd(feats: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    bocpd_df = apply_bocpd(returns, hazard_rate=BOCPD_HAZARD, obs_noise=0.01)
    signal_2d = np.column_stack(
        [
            returns.values,
            feats["atr_14"].fillna(0).values if "atr_14" in feats.columns else returns.values,
        ]
    )
    try:
        breakpoints = run_pelt(signal_2d, model=CPD_MODEL, pen=CPD_PEN_VALUE, min_size=CPD_MIN_SIZE)
        pelt_labels = pelt_segment_labels(len(feats), breakpoints)
    except Exception:
        pelt_labels = np.zeros(len(feats), dtype=np.int32)
    out = bocpd_df.copy()
    out["cpd_pelt_segment"] = pelt_labels.astype(np.int32)
    return out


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


def build_live_features_from_frames(bars: pd.DataFrame, ticks_df: pd.DataFrame | None) -> pd.DataFrame:
    tick_feats = _build_tick_feature_frame(ticks_df, bars.index)
    features = build_features(bars, tick_feats).reindex(bars.index)
    features = features.loc[:, ~features.columns.duplicated()].copy()
    math_input = features.copy()
    math_features = build_math_features(math_input)
    full_df = pd.concat([features, math_features], axis=1)
    full_df = full_df.loc[:, ~full_df.columns.duplicated()].copy()
    full_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    full_df.ffill(inplace=True)
    full_df.fillna(0.0, inplace=True)
    return full_df
