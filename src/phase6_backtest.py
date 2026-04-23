"""
Phase 6: Backtesting & Evaluation
Full historical simulation with realistic trading costs.
Outputs: reports/backtest_results.html, model_performance.json
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    ENSEMBLE_PKL, LABELED_DATASET_PKL, REPORT_DIR, MODEL_DIR,
    BACKTEST_SLIPPAGE, BACKTEST_COMMISSION, BACKTEST_LOT_SIZE,
    SESSIONS, SEED
)
from src.utils.metrics import compute_all_metrics, monte_carlo_metrics, print_metrics


# ??? Constants ???????????????????????????????????????????????????????????????
XAUUSD_TICKSIZE  = 0.01   # 1 pip = $0.01 for XAUUSD
CONTRACT_SIZE    = 100    # oz per standard lot
DEFAULT_SPREAD_USD = 0.30 # fallback: ~$0.30 typical XAUUSD spread
MIN_HOLD_BARS    = 5      # minimum bars to hold a position (avoid 1-bar flips)


def _get_spreads(df: pd.DataFrame) -> np.ndarray:
    """
    Return spread in USD from labeled_df.
    Priority: tick_bid_ask_spread_mean (dollars) > spread (dollars) > constant default.
    """
    # Best source: tick_bid_ask_spread_mean is already in dollar units
    for col in ("tick_bid_ask_spread_mean", "spread"):
        if col in df.columns:
            vals = df[col].values.astype(np.float64)
            # Sanity check: should be in [0.01, 5.0] dollar range for XAUUSD
            med = float(np.nanmedian(vals[vals > 0])) if (vals > 0).any() else 0
            if 0.01 <= med <= 20.0:  # plausible dollar spread
                return np.nan_to_num(vals, nan=DEFAULT_SPREAD_USD)
    print(f"   [WARN] No usable spread column found; using default ${DEFAULT_SPREAD_USD}")
    return np.full(len(df), DEFAULT_SPREAD_USD, dtype=np.float64)


def pnl_per_move(price_diff: float, lot_size: float) -> float:
    """PnL in USD for a price move price_diff on lot_size lots.
    XAUUSD: 1 oz move = $1 per 1 oz. CONTRACT_SIZE oz per lot.
    e.g. 0.1 lot, $1 move = 100 * 0.1 * $1 = $10
    """
    return price_diff * CONTRACT_SIZE * lot_size


# ??? Backtest Engine ?????????????????????????????????????????????????????????

class BacktestEngine:
    def __init__(self, lot_size: float = 0.1,
                 slippage_usd: float = 0.02,
                 commission_usd: float = 7.0):
        self.lot_size       = lot_size
        self.slippage_usd   = slippage_usd   # slippage per fill in dollars
        self.commission     = commission_usd

        self.trades   = []
        self.equity   = []
        self.balance  = 100000.0

        # Current position state
        self.position    = 0      # +1 = long, -1 = short, 0 = flat
        self.entry_price = 0.0
        self.entry_time  = None
        self.trade_id    = 0
        self.bars_held   = 0      # bar counter for MIN_HOLD_BARS

    def _close_position(self, exit_price: float, exit_time: pd.Timestamp,
                         spread_usd: float):
        """Close current position and record trade."""
        if self.position == 0:
            return

        # Actual fill price (slippage + half spread in dollars)
        fill_adj = self.slippage_usd + spread_usd * 0.5
        if self.position == 1:   # long exit — fill below market
            fill_exit = exit_price - fill_adj
        else:                    # short exit — fill above market
            fill_exit = exit_price + fill_adj

        # PnL = direction * price_move * CONTRACT_SIZE * lot_size
        raw_pnl = self.position * (fill_exit - self.entry_price) * CONTRACT_SIZE * self.lot_size
        net_pnl = raw_pnl - self.commission

        duration = (exit_time - self.entry_time).total_seconds() / 60  # minutes

        self.trades.append({
            "trade_id":    self.trade_id,
            "entry_time":  self.entry_time,
            "exit_time":   exit_time,
            "direction":   self.position,
            "entry_price": self.entry_price,
            "exit_price":  fill_exit,
            "raw_pnl":     raw_pnl,
            "pnl":         net_pnl,
            "duration_min":duration,
        })
        self.balance += net_pnl
        self.trade_id += 1
        self.position    = 0
        self.entry_price = 0.0
        self.entry_time  = None

    def _open_position(self, direction: int, price: float,
                        timestamp: pd.Timestamp, spread_usd: float):
        """Open a new position."""
        fill_adj = self.slippage_usd + spread_usd * 0.5
        if direction == 1:    # buy — fill above market
            fill_price = price + fill_adj
        else:                  # sell — fill below market
            fill_price = price - fill_adj

        self.position    = direction
        self.entry_price = fill_price
        self.entry_time  = timestamp
        self.bars_held   = 0

    def run(self, df: pd.DataFrame,
            signals: np.ndarray,
            prices: np.ndarray,
            spreads: np.ndarray,
            session_filter: list = None) -> pd.DataFrame:
        """
        Main backtest loop.

        Parameters
        ----------
        df        : DataFrame with DatetimeIndex
        signals   : array of {-1, 0, +1}
        prices    : close prices in USD
        spreads   : spread in USD per trade
        session_filter : list of session names to trade in ['London','NewYork']
        """
        print(f"   Running backtest over {len(df):,} bars...")
        equity_curve = []

        for i, (ts, signal) in enumerate(zip(df.index, signals)):
            price    = float(prices[i])
            spread   = float(spreads[i])
            hour     = ts.hour

            # Determine session
            in_session = True
            if session_filter:
                in_session = any(
                    SESSIONS[s][0] <= hour < SESSIONS[s][1]
                    for s in session_filter
                )

            # Track bars held
            if self.position != 0:
                self.bars_held += 1

            # Force-close position held beyond max (60 bars)
            if self.position != 0 and self.bars_held >= 60:
                self._close_position(price, ts, spread)

            # Execute signal (only after minimum hold period)
            if signal != 0 and in_session:
                if self.position == 0:
                    self._open_position(signal, price, ts, spread)
                elif self.position != signal and self.bars_held >= MIN_HOLD_BARS:
                    # Reverse position — only if held long enough
                    self._close_position(price, ts, spread)
                    self._open_position(signal, price, ts, spread)
                # Same direction or hold period not met: hold

            # Mark equity at current bar
            if self.position != 0:
                unrealized = self.position * (price - self.entry_price) * \
                             CONTRACT_SIZE * self.lot_size
            else:
                unrealized = 0.0
            equity_curve.append(self.balance + unrealized)

        # Close any open position at end
        if self.position != 0:
            self._close_position(
                float(prices[-1]), df.index[-1], float(spreads[-1])
            )
            equity_curve[-1] = self.balance

        self.equity = equity_curve
        return pd.DataFrame(self.trades) if self.trades else pd.DataFrame()


# ??? Walk-Forward Window Evaluation ??????????????????????????????????????????

def evaluate_oos_window(ensemble_df: pd.DataFrame,
                         labeled_df: pd.DataFrame,
                         start: str, end: str,
                         engine: BacktestEngine) -> dict:
    """Run backtest on a specific out-of-sample window."""
    mask = (ensemble_df.index >= start) & (ensemble_df.index < end)
    sub_ens = ensemble_df[mask]
    sub_lab = labeled_df[mask]

    if len(sub_ens) == 0:
        return {}

    signals = sub_ens["signal"].values.astype(np.int8)
    prices  = sub_lab["close"].values.astype(np.float64)
    spreads = _get_spreads(sub_lab)

    trades_df = engine.run(sub_ens, signals, prices, spreads,
                            session_filter=["London", "NewYork"])
    eq = pd.Series(engine.equity, index=sub_ens.index[:len(engine.equity)])

    if len(trades_df) == 0:
        return {"start": start, "end": end, "total_trades": 0}

    metrics = compute_all_metrics(eq, trades_df)
    metrics["start"]     = start
    metrics["end"]       = end
    metrics["n_signals"] = int((signals != 0).sum())
    return metrics


# ??? HTML Report Generator ???????????????????????????????????????????????????

def generate_html_report(overall_metrics: dict,
                          trades_df: pd.DataFrame,
                          equity_series: pd.Series,
                          mc_results: dict) -> str:
    """Generate a standalone HTML performance report."""

    def fmt(v, pct=False):
        if isinstance(v, float):
            if pct:
                return f"{v*100:.2f}%"
            return f"{v:.4f}"
        return str(v)

    rows = ""
    for k, v in overall_metrics.items():
        is_pct = k in ("win_rate", "max_drawdown", "annual_return", "vol_annual")
        rows += f"<tr><td>{k}</td><td><b>{fmt(v, pct=is_pct)}</b></td></tr>"

    mc_win_mean  = float(np.mean(mc_results.get("win_rate_dist", [0]))) * 100
    mc_win_p5    = float(np.percentile(mc_results.get("win_rate_dist", [0]), 5)) * 100
    mc_win_p95   = float(np.percentile(mc_results.get("win_rate_dist", [0]), 95)) * 100
    mc_dd_mean   = float(np.mean(mc_results.get("max_dd_dist", [0]))) * 100

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>XAUUSD Quantum Engine — Backtest Report</title>
<style>
  body {{ font-family: 'Arial', sans-serif; background: #0d0d14; color: #e0e0e0; margin: 0; padding: 20px; }}
  h1 {{ color: #ffd700; text-align: center; font-size: 2em; }}
  h2 {{ color: #61dafb; border-bottom: 1px solid #333; padding-bottom: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0; }}
  .card {{ background: #1a1a2e; border-radius: 10px; padding: 16px; text-align: center;
           border: 1px solid #333; }}
  .card .label {{ font-size: 0.8em; color: #aaa; }}
  .card .value {{ font-size: 1.8em; font-weight: bold; color: #ffd700; }}
  table {{ width: 100%; border-collapse: collapse; background: #161625; }}
  th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #2a2a3e; }}
  th {{ background: #1a1a35; color: #61dafb; }}
  tr:hover {{ background: #1e1e30; }}
  .pos {{ color: #4caf50; }} .neg {{ color: #f44336; }}
  .mc-box {{ background: #1a1a2e; border-radius: 8px; padding: 14px; margin: 10px 0;
             border: 1px solid #333; }}
</style>
</head>
<body>
<h1>[WIN] XAUUSD Quantum Prediction Engine</h1>
<p style="text-align:center;color:#aaa">Backtest Report — Generated automatically</p>

<div class="grid">
  <div class="card">
    <div class="label">Win Rate</div>
    <div class="value">{overall_metrics.get('win_rate', 0)*100:.1f}%</div>
  </div>
  <div class="card">
    <div class="label">Profit Factor</div>
    <div class="value">{overall_metrics.get('profit_factor', 0):.2f}</div>
  </div>
  <div class="card">
    <div class="label">Sharpe Ratio</div>
    <div class="value">{overall_metrics.get('sharpe_ratio', 0):.2f}</div>
  </div>
  <div class="card">
    <div class="label">Max Drawdown</div>
    <div class="value neg">{overall_metrics.get('max_drawdown', 0)*100:.1f}%</div>
  </div>
  <div class="card">
    <div class="label">Total Trades</div>
    <div class="value">{overall_metrics.get('total_trades', 0):,}</div>
  </div>
  <div class="card">
    <div class="label">Annual Return</div>
    <div class="value pos">{overall_metrics.get('annual_return', 0)*100:.1f}%</div>
  </div>
  <div class="card">
    <div class="label">Sortino Ratio</div>
    <div class="value">{overall_metrics.get('sortino_ratio', 0):.2f}</div>
  </div>
  <div class="card">
    <div class="label">Expectancy</div>
    <div class="value">${overall_metrics.get('expectancy', 0):.2f}</div>
  </div>
</div>

<h2>[CHART] Full Performance Metrics</h2>
<table><tr><th>Metric</th><th>Value</th></tr>{rows}</table>

<h2>? Monte Carlo Analysis (1000 simulations)</h2>
<div class="mc-box">
  <b>Win Rate:</b> Mean={mc_win_mean:.1f}% | 5th pct={mc_win_p5:.1f}% | 95th pct={mc_win_p95:.1f}%<br>
  <b>Max Drawdown:</b> Mean={mc_dd_mean:.1f}%
</div>

<h2>? Recent Trades (last 50)</h2>
<table>
  <tr><th>Entry Time</th><th>Exit Time</th><th>Dir</th>
      <th>Entry</th><th>Exit</th><th>PnL ($)</th><th>Duration (min)</th></tr>
"""
    if trades_df is not None and len(trades_df) > 0:
        for _, row in trades_df.tail(50).iterrows():
            pnl_cls = "pos" if row.get("pnl", 0) > 0 else "neg"
            dir_str = "BUY" if row.get("direction", 0) == 1 else "SELL"
            html += f"""
  <tr>
    <td>{row.get('entry_time','')}</td>
    <td>{row.get('exit_time','')}</td>
    <td>{dir_str}</td>
    <td>{row.get('entry_price', 0):.3f}</td>
    <td>{row.get('exit_price', 0):.3f}</td>
    <td class="{pnl_cls}">{row.get('pnl', 0):.2f}</td>
    <td>{row.get('duration_min', 0):.0f}</td>
  </tr>"""

    html += "</table>\n</body>\n</html>"
    return html


# ??? Main ????????????????????????????????????????????????????????????????????

def run():
    print("\n" + "=" * 60)
    print("  PHASE 6: BACKTESTING & EVALUATION")
    print("=" * 60)

    print("[LOAD] Loading ensemble predictions & labeled data...")
    ensemble_df = pd.read_parquet(ENSEMBLE_PKL)
    labeled_df  = pd.read_parquet(LABELED_DATASET_PKL)

    # Align indices
    common_idx  = ensemble_df.index.intersection(labeled_df.index)
    ensemble_df = ensemble_df.loc[common_idx]
    labeled_df  = labeled_df.loc[common_idx]

    # ?? Full Backtest ????????????????????????????????????????????????????????
    print("\n[PROC] Running full backtest (OOS window: 2023-2025)...")
    engine = BacktestEngine(
        lot_size=BACKTEST_LOT_SIZE,
        slippage_usd=BACKTEST_SLIPPAGE * XAUUSD_TICKSIZE,  # convert pts to USD
        commission_usd=BACKTEST_COMMISSION,
    )

    # Use only OOS period (last fold) for primary backtest
    oos_start = "2023-01-01"
    oos_end   = "2026-01-01"
    oos_mask  = (ensemble_df.index >= oos_start) & (ensemble_df.index < oos_end)

    sub_ens = ensemble_df[oos_mask]
    sub_lab = labeled_df[oos_mask]

    signals = sub_ens["signal"].values.astype(np.int8)
    prices  = sub_lab["close"].values.astype(np.float64)
    spreads = _get_spreads(sub_lab)

    trades_df = engine.run(sub_ens, signals, prices, spreads,
                            session_filter=["London", "NewYork"])

    eq_series = pd.Series(
        engine.equity, index=sub_ens.index[:len(engine.equity)]
    )

    print(f"   Total trades in OOS: {len(trades_df):,}")

    # ?? Metrics ??????????????????????????????????????????????????????????????
    overall = compute_all_metrics(eq_series, trades_df)
    print_metrics(overall)

    # ?? Monte Carlo ??????????????????????????????????????????????????????????
    print("? Monte Carlo simulation (1000 shuffles)...")
    mc_results = {}
    if trades_df is not None and len(trades_df) > 10:
        mc_results = monte_carlo_metrics(trades_df["pnl"], n_simulations=1000, seed=SEED)
        mc_wr_mean = np.mean(mc_results["win_rate_dist"]) * 100
        mc_wr_p5   = np.percentile(mc_results["win_rate_dist"], 5) * 100
        mc_wr_p95  = np.percentile(mc_results["win_rate_dist"], 95) * 100
        print(f"   Win Rate: mean={mc_wr_mean:.1f}% | 5th={mc_wr_p5:.1f}% | 95th={mc_wr_p95:.1f}%")
    else:
        print("   [WARN]  Not enough trades for Monte Carlo.")

    # ?? Save JSON Metrics ?????????????????????????????????????????????????????
    metrics_path = REPORT_DIR / "model_performance.json"
    # Convert numpy types to Python native
    def _convert(obj):
        if isinstance(obj, (np.integer, np.int8, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        return obj

    json_metrics = {k: _convert(v) for k, v in overall.items()}
    json_metrics["oos_period"] = f"{oos_start} to {oos_end}"
    with open(metrics_path, "w") as f:
        json.dump(json_metrics, f, indent=2)
    print(f"   Metrics saved ? {metrics_path}")

    # ?? HTML Report ??????????????????????????????????????????????????????????
    print("[NOTE] Generating HTML report...")
    html = generate_html_report(overall, trades_df, eq_series, mc_results)
    html_path = REPORT_DIR / "backtest_results.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"   Report saved ? {html_path}")

    # ?? Per-Trade CSV ?????????????????????????????????????????????????????????
    if trades_df is not None and len(trades_df) > 0:
        trades_path = REPORT_DIR / "trades.csv"
        trades_df.to_csv(trades_path, index=False)
        print(f"   Trades CSV ? {trades_path}")

    print("\n[OK] Phase 6 complete.")
    return overall, trades_df


if __name__ == "__main__":
    run()
