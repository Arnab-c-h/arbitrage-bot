"""
Data ingestion module — converts raw CSV files into TickData streams.

Handles the specific format found in the archive/ folder:
    date,open,high,low,close,volume

Supports loading single symbols, multiple symbols (for pairs/arb),
and time-aligned multi-symbol datasets.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Optional

from engine.entities import TickData


def load_csv(
    filepath: str | Path,
    symbol: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> list[TickData]:
    """Load a single CSV file into a list of TickData.

    Args:
        filepath: Path to the CSV file.
        symbol: Override symbol name.  If None, inferred from filename
                (e.g. "NIFTY 50_minute.csv" -> "NIFTY 50").
        start_date: Filter bars on or after this datetime.
        end_date: Filter bars on or before this datetime.

    Returns:
        Sorted list of TickData (ascending by timestamp).
    """
    filepath = Path(filepath)
    if symbol is None:
        # "NIFTY 50_minute.csv" -> "NIFTY 50"
        symbol = filepath.stem.rsplit("_", 1)[0]

    ticks: list[TickData] = []

    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = datetime.strptime(row["date"], "%Y-%m-%d %H:%M:%S")

            if start_date and ts < start_date:
                continue
            if end_date and ts > end_date:
                continue

            ticks.append(
                TickData(
                    symbol=symbol,
                    timestamp=ts,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row.get("volume", 0)),
                )
            )

    ticks.sort(key=lambda t: t.timestamp)
    return ticks


def load_multi(
    filepaths: dict[str, str | Path],
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> dict[str, list[TickData]]:
    """Load multiple CSVs keyed by symbol name.

    Args:
        filepaths: Mapping of symbol -> filepath.
        start_date: Global filter.
        end_date: Global filter.

    Returns:
        Dict of symbol -> sorted TickData list.
    """
    return {
        sym: load_csv(fp, symbol=sym, start_date=start_date, end_date=end_date)
        for sym, fp in filepaths.items()
    }


def align_by_timestamp(
    datasets: dict[str, list[TickData]],
) -> list[dict[str, TickData]]:
    """Time-align multiple symbol datasets into synchronised slices.

    Only timestamps present in ALL symbols are retained.
    Each slice is a dict: {symbol: TickData} for that timestamp.

    This is critical for pairs/arb strategies that need simultaneous
    prices across instruments.
    """
    if not datasets:
        return []

    # Build timestamp -> TickData index for each symbol
    indexed: dict[str, dict[datetime, TickData]] = {}
    all_timestamps: set[datetime] | None = None

    for sym, ticks in datasets.items():
        ts_map = {t.timestamp: t for t in ticks}
        indexed[sym] = ts_map
        if all_timestamps is None:
            all_timestamps = set(ts_map.keys())
        else:
            all_timestamps &= set(ts_map.keys())

    if not all_timestamps:
        return []

    sorted_ts = sorted(all_timestamps)
    symbols = list(datasets.keys())

    return [
        {sym: indexed[sym][ts] for sym in symbols}
        for ts in sorted_ts
    ]
