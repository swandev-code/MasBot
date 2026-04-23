"""
Particle Filter (Sequential Monte Carlo)
Stochastic Volatility Model:
  log-vol process: h_t = φ·h_{t-1} + σ_η·η_t,   η ~ N(0,1)
  observation:     r_t | h_t ~ N(0, exp(h_t))
"""

import numpy as np
import pandas as pd
from typing import Tuple


class StochasticVolParticleFilter:
    """
    SIR Particle Filter for a stochastic volatility model.

    State:   h_t = log-variance (latent)
    Model:   h_t = φ·h_{t-1} + σ_η·η_t      (AR(1) log-vol)
             r_t ~ N(0, exp(h_t))             (observed returns)

    Parameters
    ----------
    n_particles      : number of particles (default 1000)
    phi              : AR(1) persistence coefficient (0 < φ < 1)
    sigma_eta        : Std dev of log-vol innovations
    resample_thresh  : ESS/N threshold below which resampling occurs
    """

    def __init__(self,
                 n_particles: int = 1000,
                 phi: float = 0.97,
                 sigma_eta: float = 0.20,
                 resample_thresh: float = 0.5,
                 seed: int = 42):
        self.N     = n_particles
        self.phi   = phi
        self.sig   = sigma_eta
        self.thr   = resample_thresh

        rng = np.random.default_rng(seed)
        # Initialize particles from stationary distribution
        # Stationary variance for AR(1): σ²/(1-φ²)
        stat_std = sigma_eta / np.sqrt(max(1 - phi**2, 1e-6))
        self.particles = rng.normal(0.0, stat_std, size=n_particles)
        self.weights   = np.ones(n_particles) / n_particles
        self._rng      = rng

    @staticmethod
    def _log_normal_pdf(r: float, h: np.ndarray) -> np.ndarray:
        """
        log N(r | 0, exp(h)) = -0.5·[log(2π) + h + r²·exp(-h)]
        Returns unnormalized log-weights.
        """
        return -0.5 * (np.log(2 * np.pi) + h + r**2 * np.exp(-h))

    def _systematic_resample(self) -> np.ndarray:
        """O(N) systematic resampling."""
        cumsum = np.cumsum(self.weights)
        cumsum[-1] = 1.0  # fix numerical issues
        positions = (self._rng.random() + np.arange(self.N)) / self.N
        return np.searchsorted(cumsum, positions)

    def _ess(self) -> float:
        """Effective Sample Size = 1 / Σ(w_i²)"""
        return 1.0 / (np.sum(self.weights**2) + 1e-300)

    def step(self, r: float) -> dict:
        """
        One SIR step for observation r (log return).

        Returns
        -------
        dict with particle filter features.
        """
        # 1. Propagate particles through state transition
        noise = self._rng.normal(0.0, self.sig, size=self.N)
        self.particles = self.phi * self.particles + noise

        # 2. Compute log-likelihood weights
        log_w = self._log_normal_pdf(r, self.particles)
        # Numerical stability: subtract max
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w *= self.weights          # incorporate prior weights
        total = w.sum()
        if total < 1e-300:
            w = np.ones(self.N) / self.N
        else:
            w /= total
        self.weights = w

        ess = self._ess()

        # 3. Resample if ESS drops below threshold
        if ess < self.thr * self.N:
            idx = self._systematic_resample()
            self.particles = self.particles[idx]
            self.weights   = np.ones(self.N) / self.N
            ess_after = float(self.N)
        else:
            ess_after = ess

        # 4. Compute estimates
        mean_h = float(np.sum(self.weights * self.particles))
        var_h  = float(np.sum(self.weights * (self.particles - mean_h)**2))

        # Latent volatility (annualized, for XAUUSD daily ~ 252 bars M1 → but keep raw)
        latent_vol = float(np.exp(0.5 * mean_h))

        return {
            "pf_latent_log_vol":   mean_h,
            "pf_latent_vol":       latent_vol,
            "pf_vol_uncertainty":  float(np.sqrt(var_h)),
            "pf_eff_particles":    float(ess_after / self.N),  # normalized [0,1]
            "pf_particle_spread":  float(np.std(self.particles)),
        }


def apply_particle_filter(returns: pd.Series,
                           n_particles: int = 1000,
                           phi: float = 0.97,
                           sigma_eta: float = 0.20,
                           resample_thresh: float = 0.5,
                           seed: int = 42) -> pd.DataFrame:
    """
    Apply particle filter to a log-return series.

    Parameters
    ----------
    returns : pd.Series of log-returns, sorted ascending.

    Returns
    -------
    pd.DataFrame of particle filter features.
    """
    pf = StochasticVolParticleFilter(
        n_particles=n_particles,
        phi=phi,
        sigma_eta=sigma_eta,
        resample_thresh=resample_thresh,
        seed=seed,
    )

    records = []
    prev_vol = None
    for r in returns.values:
        rec = pf.step(float(r))
        # vol trend = change in latent vol estimate
        if prev_vol is not None:
            rec["pf_vol_trend"] = rec["pf_latent_vol"] - prev_vol
        else:
            rec["pf_vol_trend"] = 0.0
        prev_vol = rec["pf_latent_vol"]
        records.append(rec)

    return pd.DataFrame(records, index=returns.index)
