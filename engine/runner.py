"""
AgentRunner — The Autonomous Zenom Loop.

This is the meta-engine that:
1. Preloads market data for multiple pairs and timeframes.
2. Generates strategy parameter combinations (random or grid).
3. Runs each through the ExecutionEngine.
4. Applies brutal survival filters.
5. Persists survivors to a registry; discards losers.

Usage:
    from engine.runner import AgentRunner, RunConfig
    runner = AgentRunner(RunConfig(n_iterations=200))
    runner.run()
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from engine.data_loader import align_by_timestamp, load_multi
from engine.entities import Segment, TickData
from engine.execution import EngineConfig, ExecutionEngine
from engine.fees import ZerodhaFeeModel
from strategies.pairs_mean_reversion import PairsConfig, PairsMeanReversion


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Available pairs — (symbol_a, symbol_b, qty_a, qty_b)
# Quantities are approximate lot sizes for notional balance
PAIR_UNIVERSE: list[tuple[str, str, int, int]] = [
    ("NIFTY50", "BANKNIFTY", 75, 30),
    ("NIFTY50", "NIFTY_FIN_SERVICE", 75, 60),
    ("NIFTY50", "NIFTY_IT", 75, 50),
    ("NIFTY50", "NIFTY100", 75, 75),
    ("BANKNIFTY", "NIFTY_FIN_SERVICE", 30, 60),
    ("NIFTY50", "NIFTY_ENERGY", 75, 50),
    ("NIFTY50", "NIFTY_AUTO", 75, 50),
    ("BANKNIFTY", "NIFTY_INFRA", 30, 50),
    ("NIFTY50", "NIFTY_FMCG", 75, 50),
    ("NIFTY50", "NIFTY_HEALTHCARE", 75, 50),
]

# Symbol name -> CSV filename stem mapping
SYMBOL_TO_FILE: dict[str, str] = {
    "NIFTY50": "NIFTY 50",
    "BANKNIFTY": "NIFTY BANK",
    "NIFTY_FIN_SERVICE": "NIFTY FIN SERVICE",
    "NIFTY_IT": "NIFTY IT",
    "NIFTY100": "NIFTY 100",
    "NIFTY_ENERGY": "NIFTY ENERGY",
    "NIFTY_AUTO": "NIFTY AUTO",
    "NIFTY_INFRA": "NIFTY INFRA",
    "NIFTY_FMCG": "NIFTY FMCG",
    "NIFTY_HEALTHCARE": "NIFTY HEALTHCARE",
    "NIFTY_COMMODITIES": "NIFTY COMMODITIES",
    "NIFTY200": "NIFTY 200",
    "NIFTY500": "NIFTY 500",
}

TIMEFRAMES = ["5minute", "15minute", "30minute"]

# Parameter search space
PARAM_SPACE = {
    "lookback": [30, 60, 90, 120, 180, 240, 360],
    "entry_z": [1.5, 1.8, 2.0, 2.2, 2.5, 3.0],
    "exit_z": [0.1, 0.2, 0.3, 0.5, 0.8],
    "stop_z": [3.0, 3.5, 4.0, 5.0, 6.0],
    "cooldown_bars": [3, 5, 10, 15, 20],
}


@dataclass
class SurvivalCriteria:
    """A strategy must pass ALL of these to survive."""
    min_net_pnl: float = 0.0            # Must be profitable
    min_sharpe: float = 1.5             # Risk-adjusted return threshold
    min_trades: int = 10                # Statistical significance
    min_win_rate: float = 0.0           # No floor by default (arb can win rarely but big)
    min_profit_factor: float = 1.0      # Wins must exceed losses
    max_drawdown_pct: float = 0.50      # Max DD < 50% of net PnL (if profitable)


@dataclass
class RunConfig:
    """Top-level configuration for the Zenom Loop."""
    n_iterations: int = 100
    archive_dir: str = "archive"
    results_dir: str = "results"
    strategies_dir: str = "strategies/generated"
    survivors_file: str = "results/survivors.json"
    run_log_file: str = "results/run_log.json"

    # Data window
    start_date: datetime = field(default_factory=lambda: datetime(2023, 1, 1))
    end_date: datetime = field(default_factory=lambda: datetime(2024, 12, 31))

    # Engine defaults
    initial_capital: float = 25_00_000.0     # 25 lakh
    margin_pct_futures: float = 0.15
    slippage_pct: float = 0.0005             # 0.05% default; lower for co-location

    # Survival
    survival: SurvivalCriteria = field(default_factory=SurvivalCriteria)

    # Reproducibility
    seed: int = 42


# ---------------------------------------------------------------------------
# Data cache
# ---------------------------------------------------------------------------

class DataCache:
    """Preloads and caches aligned datasets for all (pair, timeframe) combos."""

    def __init__(self, archive_dir: str, start_date: datetime, end_date: datetime):
        self.archive_dir = Path(archive_dir)
        self.start_date = start_date
        self.end_date = end_date
        self._cache: dict[str, list[dict[str, TickData]]] = {}
        self._raw_cache: dict[str, list[TickData]] = {}

    def get_aligned(
        self, sym_a: str, sym_b: str, timeframe: str
    ) -> list[dict[str, TickData]] | None:
        """Get aligned data for a pair at a timeframe.  Returns None if unavailable."""
        cache_key = f"{sym_a}|{sym_b}|{timeframe}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Load raw data if not cached
        data_a = self._load_symbol(sym_a, timeframe)
        data_b = self._load_symbol(sym_b, timeframe)

        if data_a is None or data_b is None:
            self._cache[cache_key] = []
            return None

        aligned = align_by_timestamp({sym_a: data_a, sym_b: data_b})
        self._cache[cache_key] = aligned
        return aligned if aligned else None

    def _load_symbol(self, symbol: str, timeframe: str) -> list[TickData] | None:
        raw_key = f"{symbol}|{timeframe}"
        if raw_key in self._raw_cache:
            return self._raw_cache[raw_key]

        file_stem = SYMBOL_TO_FILE.get(symbol)
        if file_stem is None:
            return None

        filepath = self.archive_dir / f"{file_stem}_{timeframe}.csv"
        if not filepath.exists():
            return None

        from engine.data_loader import load_csv
        ticks = load_csv(
            filepath, symbol=symbol,
            start_date=self.start_date, end_date=self.end_date,
        )
        self._raw_cache[raw_key] = ticks
        return ticks

    def preload_pairs(self, pairs: list[tuple[str, str, int, int]], timeframes: list[str]) -> dict[str, int]:
        """Preload all pair/timeframe combos.  Returns bar counts."""
        stats = {}
        for sym_a, sym_b, _, _ in pairs:
            for tf in timeframes:
                aligned = self.get_aligned(sym_a, sym_b, tf)
                key = f"{sym_a}/{sym_b}@{tf}"
                stats[key] = len(aligned) if aligned else 0
        return stats


# ---------------------------------------------------------------------------
# Strategy generator
# ---------------------------------------------------------------------------

class StrategyGenerator:
    """Generates strategy instances by sampling the parameter space."""

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._iteration = 0

    def sample(self) -> tuple[PairsConfig, str, str]:
        """Generate a random strategy config.

        Returns:
            (PairsConfig, timeframe, unique_id)
        """
        self._iteration += 1

        # Pick a pair
        pair = self._rng.choice(PAIR_UNIVERSE)
        sym_a, sym_b, qty_a, qty_b = pair

        # Pick a timeframe
        timeframe = self._rng.choice(TIMEFRAMES)

        # Sample parameters
        lookback = self._rng.choice(PARAM_SPACE["lookback"])
        entry_z = self._rng.choice(PARAM_SPACE["entry_z"])
        exit_z = self._rng.choice(PARAM_SPACE["exit_z"])
        stop_z = self._rng.choice(PARAM_SPACE["stop_z"])
        cooldown = self._rng.choice(PARAM_SPACE["cooldown_bars"])

        # Sanity: exit_z < entry_z < stop_z
        if exit_z >= entry_z:
            exit_z = entry_z * 0.3
        if stop_z <= entry_z:
            stop_z = entry_z + 1.5

        config = PairsConfig(
            symbol_a=sym_a,
            symbol_b=sym_b,
            lookback=lookback,
            entry_z=entry_z,
            exit_z=round(exit_z, 2),
            stop_z=round(stop_z, 2),
            quantity_a=qty_a,
            quantity_b=qty_b,
            segment=Segment.FUTURES,
            cooldown_bars=cooldown,
        )

        uid = f"iter{self._iteration:04d}_{sym_a}_{sym_b}_{timeframe}_lb{lookback}_ez{entry_z}_xz{exit_z}"
        return config, timeframe, uid


# ---------------------------------------------------------------------------
# AgentRunner
# ---------------------------------------------------------------------------

class AgentRunner:
    """The Zenom Loop — autonomous strategy generation and filtering."""

    def __init__(self, config: RunConfig | None = None):
        self.config = config or RunConfig()
        self.fee_model = ZerodhaFeeModel()
        self.generator = StrategyGenerator(seed=self.config.seed)
        self.data_cache: DataCache | None = None

        # Results
        self.survivors: list[dict[str, Any]] = []
        self.run_log: list[dict[str, Any]] = []
        self.stats = {
            "total_iterations": 0,
            "survived": 0,
            "killed": 0,
            "skipped_no_data": 0,
            "skipped_no_trades": 0,
            "errors": 0,
        }

    def run(self) -> list[dict[str, Any]]:
        """Execute the full Zenom Loop.

        Returns:
            List of survivor summaries.
        """
        cfg = self.config
        print("=" * 70)
        print("  ZENOM LOOP — Autonomous Arbitrage Strategy Discovery")
        print("=" * 70)
        print(f"  Iterations:    {cfg.n_iterations}")
        print(f"  Data window:   {cfg.start_date.date()} to {cfg.end_date.date()}")
        print(f"  Capital:       INR {cfg.initial_capital:,.0f}")
        print(f"  Survival:      Sharpe >= {cfg.survival.min_sharpe}, "
              f"Net PnL > {cfg.survival.min_net_pnl}, "
              f"Min trades >= {cfg.survival.min_trades}")
        print("=" * 70)

        # --- Phase A: Preload data ---
        print("\n[1/3] Preloading market data...")
        t0 = time.time()
        self.data_cache = DataCache(
            cfg.archive_dir, cfg.start_date, cfg.end_date,
        )
        bar_stats = self.data_cache.preload_pairs(PAIR_UNIVERSE, TIMEFRAMES)
        t_load = time.time() - t0

        available = {k: v for k, v in bar_stats.items() if v > 0}
        print(f"      Loaded {len(available)} pair/timeframe combos in {t_load:.1f}s")
        for k, v in sorted(available.items(), key=lambda x: -x[1])[:5]:
            print(f"      {k}: {v:,} bars")
        if len(available) > 5:
            print(f"      ... and {len(available) - 5} more")

        # --- Phase B: Sweep ---
        print(f"\n[2/3] Running {cfg.n_iterations} iterations...")
        t0 = time.time()

        for i in range(cfg.n_iterations):
            self.stats["total_iterations"] += 1
            self._run_single_iteration(i)

            # Progress every 10 iterations
            if (i + 1) % 10 == 0 or i == cfg.n_iterations - 1:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                print(f"      [{i+1}/{cfg.n_iterations}] "
                      f"survivors={self.stats['survived']}, "
                      f"killed={self.stats['killed']}, "
                      f"skipped={self.stats['skipped_no_data'] + self.stats['skipped_no_trades']}, "
                      f"rate={rate:.1f} iter/s")

        t_sweep = time.time() - t0

        # --- Phase C: Persist ---
        print(f"\n[3/3] Persisting results...")
        self._persist()

        # --- Summary ---
        print("\n" + "=" * 70)
        print("  ZENOM LOOP COMPLETE")
        print("=" * 70)
        print(f"  Total iterations:  {self.stats['total_iterations']}")
        print(f"  Survivors:         {self.stats['survived']}")
        print(f"  Killed:            {self.stats['killed']}")
        print(f"  Skipped (no data): {self.stats['skipped_no_data']}")
        print(f"  Skipped (no trds): {self.stats['skipped_no_trades']}")
        print(f"  Errors:            {self.stats['errors']}")
        print(f"  Sweep time:        {t_sweep:.1f}s")
        print(f"  Kill rate:         {self.stats['killed'] / max(self.stats['total_iterations'], 1):.1%}")

        if self.survivors:
            print(f"\n  TOP SURVIVORS:")
            top = sorted(self.survivors, key=lambda x: x["metrics"]["sharpe_ratio"], reverse=True)[:5]
            for j, s in enumerate(top):
                m = s["metrics"]
                print(f"    {j+1}. {s['strategy_id']}")
                print(f"       Sharpe={m['sharpe_ratio']:.2f}, Net={m['net_pnl']:,.0f}, "
                      f"WR={m['win_rate']:.1%}, PF={m['profit_factor']:.2f}, "
                      f"Trades={m['total_trades']}")
        else:
            print("\n  No survivors. Adjust parameters or data window.")

        print(f"\n  Results: {cfg.survivors_file}")
        print("=" * 70)

        return self.survivors

    # ------------------------------------------------------------------
    # Single iteration
    # ------------------------------------------------------------------

    def _run_single_iteration(self, iteration: int) -> None:
        """Generate, backtest, and filter one strategy."""
        cfg = self.config

        try:
            # Generate
            strat_config, timeframe, uid = self.generator.sample()

            # Get data
            aligned = self.data_cache.get_aligned(
                strat_config.symbol_a, strat_config.symbol_b, timeframe
            )
            if not aligned or len(aligned) < strat_config.lookback * 2:
                self.stats["skipped_no_data"] += 1
                self._log_result(uid, strat_config, timeframe, None, "SKIP_NO_DATA")
                return

            # Build strategy
            strategy = PairsMeanReversion(strat_config)

            # Build engine
            engine_cfg = EngineConfig(
                initial_capital=cfg.initial_capital,
                margin_pct_futures=cfg.margin_pct_futures,
                default_slippage_pct=cfg.slippage_pct,
                reject_outside_hours=False,
            )
            engine = ExecutionEngine(fee_model=self.fee_model, config=engine_cfg)

            # Run backtest
            result = engine.run(aligned, strategy)

            if result.total_trades < 1:
                self.stats["skipped_no_trades"] += 1
                self._log_result(uid, strat_config, timeframe, result, "SKIP_NO_TRADES")
                return

            # Filter
            if self._survives(result):
                self.stats["survived"] += 1
                summary = self._build_survivor(uid, strat_config, timeframe, result, strategy)
                self.survivors.append(summary)
                self._log_result(uid, strat_config, timeframe, result, "SURVIVED")
            else:
                self.stats["killed"] += 1
                self._log_result(uid, strat_config, timeframe, result, "KILLED")

        except Exception as e:
            self.stats["errors"] += 1
            self.run_log.append({
                "iteration": iteration,
                "status": "ERROR",
                "error": str(e),
            })

    # ------------------------------------------------------------------
    # Survival filter
    # ------------------------------------------------------------------

    def _survives(self, result) -> bool:
        """Apply all survival criteria.  ALL must pass."""
        s = self.config.survival
        r = result

        if r.net_pnl <= s.min_net_pnl:
            return False
        if r.sharpe_ratio < s.min_sharpe:
            return False
        if r.total_trades < s.min_trades:
            return False
        if r.win_rate < s.min_win_rate:
            return False
        if r.profit_factor < s.min_profit_factor:
            return False
        # Max drawdown check (only meaningful if profitable)
        if r.net_pnl > 0 and r.max_drawdown > r.net_pnl * s.max_drawdown_pct:
            return False

        return True

    # ------------------------------------------------------------------
    # Result building
    # ------------------------------------------------------------------

    def _build_survivor(
        self, uid: str, config: PairsConfig, timeframe: str,
        result, strategy: PairsMeanReversion,
    ) -> dict[str, Any]:
        """Build a full survivor record."""
        return {
            "strategy_id": uid,
            "timestamp": datetime.now().isoformat(),
            "config": {
                "symbol_a": config.symbol_a,
                "symbol_b": config.symbol_b,
                "lookback": config.lookback,
                "entry_z": config.entry_z,
                "exit_z": config.exit_z,
                "stop_z": config.stop_z,
                "quantity_a": config.quantity_a,
                "quantity_b": config.quantity_b,
                "cooldown_bars": config.cooldown_bars,
                "segment": config.segment.name,
                "timeframe": timeframe,
            },
            "metrics": result.summary(),
            "diagnostics": strategy.diagnostics(),
            "data_window": {
                "start": self.config.start_date.isoformat(),
                "end": self.config.end_date.isoformat(),
            },
        }

    def _log_result(
        self, uid: str, config: PairsConfig, timeframe: str,
        result, status: str,
    ) -> None:
        """Append to run log."""
        entry = {
            "strategy_id": uid,
            "status": status,
            "pair": f"{config.symbol_a}/{config.symbol_b}",
            "timeframe": timeframe,
            "lookback": config.lookback,
            "entry_z": config.entry_z,
            "exit_z": config.exit_z,
        }
        if result and hasattr(result, "total_trades"):
            entry["trades"] = result.total_trades
            entry["net_pnl"] = round(result.net_pnl, 2)
            entry["sharpe"] = round(result.sharpe_ratio, 4)
            entry["win_rate"] = round(result.win_rate, 4)
            entry["fees"] = round(result.total_fees, 2)
            entry["profit_factor"] = round(result.profit_factor, 4)
            entry["max_drawdown"] = round(result.max_drawdown, 2)
            entry["gross_pnl"] = round(result.gross_pnl, 2)
        self.run_log.append(entry)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist(self) -> None:
        """Save survivors and run log to disk."""
        cfg = self.config

        # Ensure directories exist
        os.makedirs(cfg.results_dir, exist_ok=True)
        os.makedirs(cfg.strategies_dir, exist_ok=True)

        # Save survivors registry
        with open(cfg.survivors_file, "w", encoding="utf-8") as f:
            json.dump({
                "generated_at": datetime.now().isoformat(),
                "total_iterations": self.stats["total_iterations"],
                "survival_criteria": {
                    "min_net_pnl": cfg.survival.min_net_pnl,
                    "min_sharpe": cfg.survival.min_sharpe,
                    "min_trades": cfg.survival.min_trades,
                    "min_profit_factor": cfg.survival.min_profit_factor,
                    "max_drawdown_pct": cfg.survival.max_drawdown_pct,
                },
                "survivors": self.survivors,
                "stats": self.stats,
            }, f, indent=2)

        # Save run log
        with open(cfg.run_log_file, "w", encoding="utf-8") as f:
            json.dump(self.run_log, f, indent=2)

        # Save individual strategy configs for survivors
        for s in self.survivors:
            filepath = os.path.join(cfg.strategies_dir, f"{s['strategy_id']}.json")
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2)

        print(f"      Saved {len(self.survivors)} survivors to {cfg.survivors_file}")
        print(f"      Saved {len(self.run_log)} log entries to {cfg.run_log_file}")
        if self.survivors:
            print(f"      Saved strategy configs to {cfg.strategies_dir}/")
