"""
XAUUSD Quantum Prediction Engine — Master Pipeline Orchestrator
Runs all 6 phases sequentially with checkpoint support.

Usage:
  python run_pipeline.py                    # Run all phases
  python run_pipeline.py --phase 0          # Run only Phase 0
  python run_pipeline.py --start-from 2    # Start from Phase 2
  python run_pipeline.py --skip 0          # Skip Phase 0 (use cached)
"""

import sys
import os
import argparse
import time
import traceback
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATA_DIR, MODEL_DIR, REPORT_DIR,
    TICK_FEATURES_PKL, BARS_CLEAN_PKL,
    FEATURES_MATRIX_PKL, MATH_FEATURES_PKL,
    LABELED_DATASET_PKL, LSTM_PRED_PKL, ENSEMBLE_PKL
)


# ??? Phase Registry ??????????????????????????????????????????????????????????

PHASES = [
    {
        "id":          0,
        "name":        "Tick Aggregation",
        "module":      "src.phase0_tick_aggregation",
        "checkpoints": [TICK_FEATURES_PKL, BARS_CLEAN_PKL],
        "est_time":    "45-60 min",
        "est_ram":     "4 GB",
    },
    {
        "id":          1,
        "name":        "Feature Engineering",
        "module":      "src.phase1_feature_engineering",
        "checkpoints": [FEATURES_MATRIX_PKL],
        "est_time":    "15-20 min",
        "est_ram":     "6 GB",
    },
    {
        "id":          2,
        "name":        "Mathematical Models",
        "module":      "src.phase2_math_models",
        "checkpoints": [MATH_FEATURES_PKL],
        "est_time":    "30-45 min",
        "est_ram":     "5 GB",
    },
    {
        "id":          3,
        "name":        "Intelligent Labeling",
        "module":      "src.phase3_labeling",
        "checkpoints": [LABELED_DATASET_PKL],
        "est_time":    "10-15 min",
        "est_ram":     "4 GB",
    },
    {
        "id":          4,
        "name":        "LSTM Training",
        "module":      "src.phase4_lstm",
        "checkpoints": [LSTM_PRED_PKL],
        "est_time":    "2-4 hours",
        "est_ram":     "8 GB",
    },
    {
        "id":          5,
        "name":        "Ensemble Meta-Learner",
        "module":      "src.phase5_ensemble",
        "checkpoints": [ENSEMBLE_PKL],
        "est_time":    "20-30 min",
        "est_ram":     "5 GB",
    },
    {
        "id":          6,
        "name":        "Backtesting & Evaluation",
        "module":      "src.phase6_backtest",
        "checkpoints": [REPORT_DIR / "model_performance.json"],
        "est_time":    "15-20 min",
        "est_ram":     "4 GB",
    },
]


# ??? Helpers ??????????????????????????????????????????????????????????????????

def banner():
    print("""
+==============================================================+
?   ?  XAUUSD QUANTUM PREDICTION ENGINE                      ?
?   Institutional-Grade ML Pipeline for XAUUSD Price Movement ?
+==============================================================+
""")

def phase_header(phase: dict):
    print(f"""
{'='*65}
  [FAST] PHASE {phase['id']}: {phase['name'].upper()}
  Estimated time: {phase['est_time']} | RAM: ~{phase['est_ram']}
{'='*65}""")

def check_checkpoints(phase: dict) -> bool:
    """Returns True if all output checkpoints already exist."""
    return all(p.exists() for p in phase["checkpoints"])

def format_elapsed(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    return f"{m}m {s}s"


# ??? Pipeline Runner ?????????????????????????????????????????????????????????

def run_phase(phase: dict, force: bool = False) -> bool:
    """
    Run a single phase. Returns True on success.
    Skips if checkpoints exist and force=False.
    """
    if not force and check_checkpoints(phase):
        print(f"   [FAST] Phase {phase['id']} output already exists — skipping.")
        print(f"      (delete {phase['checkpoints'][0].name} to re-run)")
        return True

    phase_header(phase)
    start = time.time()

    try:
        # Dynamic import and run
        import importlib
        mod = importlib.import_module(phase["module"])
        mod.run()
        elapsed = time.time() - start
        print(f"\n   [OK] Phase {phase['id']} completed in {format_elapsed(elapsed)}")
        return True

    except Exception as e:
        elapsed = time.time() - start
        print(f"\n   [FAIL] Phase {phase['id']} FAILED after {format_elapsed(elapsed)}")
        print(f"   Error: {e}")
        traceback.print_exc()
        return False


def run_pipeline(start_from: int = 0,
                 only_phase: int = None,
                 skip_phases: list = None,
                 force: bool = False):
    """
    Main pipeline orchestrator.

    Parameters
    ----------
    start_from   : Start from this phase ID (skip earlier ones).
    only_phase   : Run only this specific phase.
    skip_phases  : List of phase IDs to skip.
    force        : Force re-run even if checkpoints exist.
    """
    banner()
    skip_phases = skip_phases or []

    # Determine which phases to run
    if only_phase is not None:
        phases_to_run = [p for p in PHASES if p["id"] == only_phase]
    else:
        phases_to_run = [p for p in PHASES if p["id"] >= start_from]

    # Print execution plan
    print("? Execution Plan:")
    print(f"   {'Phase':<4} {'Name':<30} {'Est. Time':<15} {'RAM'}")
    print("   " + "?" * 60)
    for p in PHASES:
        skip = p["id"] in skip_phases or p["id"] < start_from
        tag  = "(SKIP)" if skip else ("(RUN)" if p in phases_to_run else "(SKIP)")
        if only_phase is not None and p["id"] != only_phase:
            tag = "(SKIP)"
        exists = "? cached" if check_checkpoints(p) else ""
        print(f"   {p['id']:<4} {p['name']:<30} {p['est_time']:<15} "
              f"~{p['est_ram']}  {tag} {exists}")
    print()

    # Confirm with user
    if only_phase is None and start_from == 0 and not force:
        total_est = "4-6 hours (mostly LSTM training)"
        print(f"??  Total estimated time: {total_est}")
        print(f"? Peak RAM usage: ~8 GB")
        resp = input("\n>  Start pipeline? [Y/n]: ").strip().lower()
        if resp not in ("", "y", "yes"):
            print("Aborted.")
            return

    # Run phases
    pipeline_start = time.time()
    results = {}

    for phase in phases_to_run:
        if phase["id"] in skip_phases:
            print(f"\n   [SKIP]  Skipping Phase {phase['id']}: {phase['name']}")
            continue

        force_this = force
        success    = run_phase(phase, force=force_this)
        results[phase["id"]] = success

        if not success:
            print(f"\n[FAIL] Pipeline halted at Phase {phase['id']}.")
            print("   Fix the error and re-run with: "
                  f"python run_pipeline.py --start-from {phase['id']}")
            break
    else:
        elapsed = time.time() - pipeline_start
        print(f"""
+==============================================================+
?   [WIN] PIPELINE COMPLETE in {format_elapsed(elapsed):<30}   ?
+==============================================================+

[LOAD] Outputs:
   Models    ? {MODEL_DIR}
   Reports   ? {REPORT_DIR}
   Data      ? {DATA_DIR}

? View results:
   open {REPORT_DIR / 'backtest_results.html'}
""")


# ??? CLI ????????????????????????????????????????????????????????????????????

def main():
    parser = argparse.ArgumentParser(
        description="XAUUSD Quantum Prediction Engine — Pipeline Runner"
    )
    parser.add_argument("--phase",      type=int, default=None,
                        help="Run only this phase number (0-6)")
    parser.add_argument("--start-from", type=int, default=0,
                        help="Start from this phase number (default: 0)")
    parser.add_argument("--skip",       type=int, nargs="+", default=[],
                        help="Phase IDs to skip")
    parser.add_argument("--force",      action="store_true",
                        help="Force re-run even if outputs exist")

    args = parser.parse_args()

    run_pipeline(
        start_from=args.start_from,
        only_phase=args.phase,
        skip_phases=args.skip,
        force=args.force,
    )


if __name__ == "__main__":
    main()
