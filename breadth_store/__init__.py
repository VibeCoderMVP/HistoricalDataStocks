"""breadth_store -- stored per-minute market and sector breadth (stocks above / at / below their ATP).

    from breadth_store import breadth_at, series, day_table
    breadth_at("2026-10-01 10:00", "N200")                       # knowable at 10:00
    breadth_at("2026-10-01 10:00", "Banks", exclude_symbol="SBIN")
    series("2026-10-01", "NN50")                                 # every minute, indexed by known_at
    day_table("10:00", "N200", start="2026-01-01")               # one row per session

Build: `python -m breadth_store` (full) / `--refresh` / `--check`. Times are KNOWABLE times (see api.py).
Docs: HistoricalDataStocks CLAUDE.md, "Breadth Store".
"""
from .api import StaleStoreError, breadth_at, day_table, days, resolve_group, series, symbol_status

__all__ = ["StaleStoreError", "breadth_at", "series", "day_table", "symbol_status", "days", "resolve_group"]
