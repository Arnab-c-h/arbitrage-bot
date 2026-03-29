"""
Zenom Loop — Entry Point

Run the autonomous arbitrage strategy discovery pipeline.

Usage:
    python run_zenom.py                     # Default: 100 iterations
    python run_zenom.py --iterations 500    # Custom iteration count
    python run_zenom.py --sharpe 2.0        # Stricter Sharpe filter
    python run_zenom.py --relaxed           # Relaxed filters for exploration
"""

from __future__ import annotations

import argparse
import sys

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from datetime import datetime
from engine.runner import AgentRunner, RunConfig, SurvivalCriteria


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zenom Loop — Arbitrage Strategy Discovery")
    p.add_argument("-n", "--iterations", type=int, default=100,
                   help="Number of random strategy iterations (default: 100)")
    p.add_argument("--start", type=str, default="2023-01-01",
                   help="Backtest start date YYYY-MM-DD (default: 2023-01-01)")
    p.add_argument("--end", type=str, default="2024-12-31",
                   help="Backtest end date YYYY-MM-DD (default: 2024-12-31)")
    p.add_argument("--capital", type=float, default=25_00_000,
                   help="Initial capital in INR (default: 2500000)")
    p.add_argument("--sharpe", type=float, default=1.5,
                   help="Minimum Sharpe ratio to survive (default: 1.5)")
    p.add_argument("--min-trades", type=int, default=10,
                   help="Minimum trades for statistical significance (default: 10)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducibility (default: 42)")
    p.add_argument("--slippage", type=float, default=0.0005,
                   help="Slippage pct (default: 0.0005 = 0.05%%; use 0.0001 for co-location)")
    p.add_argument("--relaxed", action="store_true",
                   help="Use relaxed filters (Sharpe >= 0.5, PnL > -5000)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.relaxed:
        survival = SurvivalCriteria(
            min_net_pnl=-5000,
            min_sharpe=0.5,
            min_trades=5,
            min_profit_factor=0.8,
            max_drawdown_pct=50.0,   # effectively disabled for exploration
        )
    else:
        survival = SurvivalCriteria(
            min_net_pnl=0.0,
            min_sharpe=args.sharpe,
            min_trades=args.min_trades,
        )

    config = RunConfig(
        n_iterations=args.iterations,
        start_date=datetime.strptime(args.start, "%Y-%m-%d"),
        end_date=datetime.strptime(args.end, "%Y-%m-%d"),
        initial_capital=args.capital,
        slippage_pct=args.slippage,
        seed=args.seed,
        survival=survival,
    )

    runner = AgentRunner(config)
    survivors = runner.run()

    sys.exit(0 if survivors else 1)


if __name__ == "__main__":
    main()
