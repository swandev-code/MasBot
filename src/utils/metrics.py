"""
Performance Metrics for Trading Strategy Evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def compute_all_metrics(equity_curve: pd.Series,
                        trades: pd.DataFrame,
                        risk_free_rate: float = 0.0,
                        periods_per_year: int = 252 * 1440) -> Dict[str, float]:
    """
    Compute comprehensive trading performance metrics.

    Parameters
    ----------
    equity_curve : pd.Series  Daily (or bar-level) equity values.
    trades       : pd.DataFrame  Must have columns: ['pnl', 'direction'].
    risk_free_rate : float       Annual risk-free rate.
    periods_per_year : int       Bars per year (1440 M1 bars/day × 252 days).

    Returns
    -------
    dict of metric_name → value
    """
    results = {}

    # ── Basic trade stats ───────────────────────────────────────────────────
    if trades is not None and len(trades) > 0:
        pnl = trades["pnl"].values
        wins  = pnl[pnl > 0]
        losses = pnl[pnl < 0]

        results["total_trades"]   = len(pnl)
        results["win_rate"]       = len(wins) / len(pnl) if len(pnl) > 0 else 0
        results["avg_win"]        = float(wins.mean()) if len(wins) > 0 else 0
        results["avg_loss"]       = float(losses.mean()) if len(losses) > 0 else 0
        results["profit_factor"]  = (
            float(wins.sum() / abs(losses.sum()))
            if len(losses) > 0 and abs(losses.sum()) > 0
            else np.inf
        )
        results["expectancy"]     = (
            results["win_rate"] * results["avg_win"]
            + (1 - results["win_rate"]) * results["avg_loss"]
        )
        results["total_pnl"]      = float(pnl.sum())

    # ── Equity curve metrics ─────────────────────────────────────────────────
    if equity_curve is not None and len(equity_curve) > 1:
        eq = equity_curve.values.astype(float)
        returns = np.diff(eq) / eq[:-1]
        returns = returns[np.isfinite(returns)]

        if len(returns) == 0:
            return results

        rf_bar = (1 + risk_free_rate) ** (1 / periods_per_year) - 1

        # Sharpe Ratio (annualized)
        excess = returns - rf_bar
        sr_std = returns.std()
        results["sharpe_ratio"] = (
            float(excess.mean() / sr_std * np.sqrt(periods_per_year))
            if sr_std > 0 else 0.0
        )

        # Sortino Ratio (annualized)
        downside_ret = returns[returns < rf_bar]
        downside_std = downside_ret.std() if len(downside_ret) > 0 else 1e-9
        results["sortino_ratio"] = (
            float(excess.mean() / downside_std * np.sqrt(periods_per_year))
            if downside_std > 0 else 0.0
        )

        # Max Drawdown
        peaks = np.maximum.accumulate(eq)
        drawdowns = (peaks - eq) / peaks
        results["max_drawdown"]  = float(drawdowns.max())

        # Calmar Ratio
        ann_return = (eq[-1] / eq[0]) ** (periods_per_year / len(eq)) - 1
        results["annual_return"] = float(ann_return)
        results["calmar_ratio"]  = (
            float(ann_return / results["max_drawdown"])
            if results["max_drawdown"] > 0 else np.inf
        )

        # Recovery Factor
        results["recovery_factor"] = (
            float(results.get("total_pnl", 0) / results["max_drawdown"])
            if results["max_drawdown"] > 0 else np.inf
        )

        # Ulcer Index
        results["ulcer_index"] = float(np.sqrt(np.mean(drawdowns**2)))

        # Volatility (annualized)
        results["vol_annual"] = float(returns.std() * np.sqrt(periods_per_year))

    return results


def monte_carlo_metrics(pnl_series: pd.Series,
                        n_simulations: int = 1000,
                        seed: int = 42) -> Dict[str, np.ndarray]:
    """
    Monte Carlo simulation: shuffle trade sequence and compute metrics.

    Returns dict with 'win_rate', 'max_drawdown', 'profit_factor'
    distributions (arrays of length n_simulations).
    """
    rng = np.random.default_rng(seed)
    pnl = pnl_series.values.copy()

    win_rates, drawdowns, profit_factors = [], [], []

    for _ in range(n_simulations):
        shuffled = rng.permutation(pnl)
        wins   = shuffled[shuffled > 0]
        losses = shuffled[shuffled < 0]

        win_rates.append(len(wins) / len(shuffled))
        profit_factors.append(
            float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else np.inf
        )

        # Cumulative equity for drawdown
        eq = np.cumsum(shuffled)
        peaks = np.maximum.accumulate(eq)
        dd = (peaks - eq) / (peaks + 1e-9)
        drawdowns.append(float(dd.max()))

    return {
        "win_rate_dist":      np.array(win_rates),
        "max_dd_dist":        np.array(drawdowns),
        "profit_factor_dist": np.array(profit_factors),
    }


def print_metrics(metrics: Dict[str, float]) -> None:
    """Pretty-print metrics table."""
    print("\n" + "=" * 50)
    print("   STRATEGY PERFORMANCE REPORT")
    print("=" * 50)
    order = [
        "total_trades", "win_rate", "avg_win", "avg_loss",
        "profit_factor", "expectancy", "total_pnl",
        "annual_return", "sharpe_ratio", "sortino_ratio",
        "max_drawdown", "calmar_ratio", "recovery_factor",
        "ulcer_index", "vol_annual",
    ]
    for k in order:
        if k in metrics:
            v = metrics[k]
            if k in ("win_rate", "max_drawdown", "annual_return", "vol_annual"):
                print(f"  {k:<22}: {v * 100:>8.2f}%")
            elif isinstance(v, float):
                print(f"  {k:<22}: {v:>8.4f}")
            else:
                print(f"  {k:<22}: {v:>8}")
    print("=" * 50 + "\n")
