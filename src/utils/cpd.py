"""
Change Point Detection (CPD)
- PELT: offline, exact O(n) via ruptures
- BOCPD: Bayesian Online CPD (Adams & MacKay 2007)
"""

import numpy as np
import pandas as pd
from typing import List


# ─── PELT (Offline) ───────────────────────────────────────────────────────────

def run_pelt(signal: np.ndarray,
             model: str = "rbf",
             pen: float = 10.0,
             min_size: int = 60) -> List[int]:
    """
    Run PELT change point detection using the `ruptures` library.

    Parameters
    ----------
    signal   : 1D or 2D numpy array (time × features)
    model    : cost model — 'rbf', 'l2', 'l1', 'normal'
    pen      : penalty value (higher → fewer change points)
    min_size : minimum segment length

    Returns
    -------
    List of change point indices (end of each segment).
    """
    try:
        import ruptures as rpt
    except ImportError:
        raise ImportError("pip install ruptures")

    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)

    algo = rpt.Pelt(model=model, min_size=min_size, jump=1).fit(signal)
    breakpoints = algo.predict(pen=pen)
    return breakpoints


def pelt_segment_labels(n: int, breakpoints: List[int]) -> np.ndarray:
    """
    Convert PELT breakpoint indices to per-bar segment labels.

    Parameters
    ----------
    n            : total number of bars
    breakpoints  : output of run_pelt()

    Returns
    -------
    np.ndarray of shape (n,) with integer segment IDs.
    """
    labels = np.zeros(n, dtype=np.int32)
    starts = [0] + breakpoints[:-1]
    ends   = breakpoints
    for seg_id, (s, e) in enumerate(zip(starts, ends)):
        labels[s:e] = seg_id
    return labels


# ─── BOCPD (Online) ───────────────────────────────────────────────────────────

class BayesianOnlineCPD:
    """
    Bayesian Online Change Point Detection.
    Adams & MacKay (2007) — constant hazard + Gaussian predictive.

    Reference: https://arxiv.org/abs/0710.3742
    """

    def __init__(self, hazard_rate: float = 1 / 500.0,
                 prior_mean: float = 0.0,
                 prior_var: float = 1.0,
                 obs_noise: float = 0.01):
        """
        Parameters
        ----------
        hazard_rate : P(change at any bar) — 1/expected_run_length
        prior_mean  : prior mean of observations
        prior_var   : prior variance of observations
        obs_noise   : Gaussian observation noise variance
        """
        self.h   = hazard_rate
        self.mu0 = prior_mean
        self.v0  = prior_var
        self.s0  = obs_noise

        # Run-length distribution: P(r_t = k | x_{1:t})
        # Represented as unnormalized weights indexed by run length k
        self._reset()

    def _reset(self):
        # Initial: run length = 0, weight = 1.0
        self.R = np.array([1.0])   # P(run_length = 0)
        # Sufficient statistics per run-length hypothesis
        self.means  = np.array([self.mu0])
        self.vars   = np.array([self.v0])
        self.run_lengths = np.array([0], dtype=np.int32)
        self.t      = 0

    def _gaussian_pdf(self, x: float, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
        """Evaluate N(x | mu, var) for each run-length hypothesis."""
        var = np.maximum(var, 1e-12)
        return np.exp(-0.5 * ((x - mu)**2) / var) / np.sqrt(2 * np.pi * var)

    def update(self, x: float) -> dict:
        """
        Process one new observation.

        Returns
        -------
        dict with:
          run_length_pmf   : full PMF over run lengths
          map_run_length   : most probable run length
          change_prob      : P(change point at this step)
          regime_mean      : expected mean of current regime
          regime_var       : expected variance of current regime
        """
        # Predictive probability under each run-length hypothesis
        pred_prob = self._gaussian_pdf(x, self.means, self.vars)

        # Growth probabilities: run continues (multiply by (1-h))
        growth = self.R * pred_prob * (1.0 - self.h)

        # Change-point probability: run resets to 0
        cp_prob = np.sum(self.R * pred_prob * self.h)

        # New run-length distribution
        new_R = np.append(cp_prob, growth)

        # Update sufficient statistics (Bayesian update for Gaussian conjugate)
        # For the new run-length = 0 (change point), reset to prior
        new_means = np.append(self.mu0, self.means)
        new_vars  = np.append(self.v0,  self.vars)
        new_run_lengths = np.append(0, self.run_lengths + 1)

        # Normalize
        total = np.sum(new_R)
        if total < 1e-300:
            new_R = np.ones(len(new_R)) / len(new_R)
        else:
            new_R /= total

        # Prune unlikely run-lengths to prevent O(N^2) complexity
        PRUNE_THRESH = 1e-8
        keep_mask = new_R > PRUNE_THRESH
        keep_mask[0] = True  # Always keep the latest hypothesis (run length 0)

        new_R = new_R[keep_mask]
        new_R /= np.sum(new_R)  # Re-normalize after pruning
        new_means = new_means[keep_mask]
        new_vars = new_vars[keep_mask]
        new_run_lengths = new_run_lengths[keep_mask]

        # Update for run lengths > 0 (sequential update)
        # Using online mean/variance update
        n = new_run_lengths[1:]
        # Weighted update: posterior mean
        new_means[1:] = (new_means[1:] * (n - 1) + x) / n + \
                        (self.mu0 - new_means[1:]) / (n + 1)  # shrink to prior
        # Posterior variance (simple VB approximation)
        new_vars[1:] = new_vars[1:] * (n - 1) / n + self.s0 / n

        self.R      = new_R
        self.means  = new_means
        self.vars   = new_vars
        self.run_lengths = new_run_lengths
        self.t     += 1

        map_idx = int(np.argmax(self.R))
        map_rl = int(self.run_lengths[map_idx])

        return {
            "cpd_run_length":  map_rl,
            "cpd_change_prob": float(new_R[0]),        # P(run_length=0)
            "cpd_regime_mean": float(self.means[map_idx]),
            "cpd_regime_var":  float(self.vars[map_idx]),
        }


def apply_bocpd(series: pd.Series,
                hazard_rate: float = 1 / 500.0,
                obs_noise: float = 0.01) -> pd.DataFrame:
    """
    Apply BOCPD to a 1D series (typically log-returns or close prices).

    Returns pd.DataFrame of BOCPD features indexed like series.
    """
    from tqdm import tqdm
    
    det = BayesianOnlineCPD(hazard_rate=hazard_rate, obs_noise=obs_noise)
    records = []
    for x in tqdm(series.values, desc="      BOCPD", leave=False):
        rec = det.update(float(x))
        records.append(rec)
    return pd.DataFrame(records, index=series.index)
