"""
sector_map.py -- the sector classifications sector mode (`--group sector`) can read.

* `TradingCoreSectorMap` (default, `--sector-map trading_core`): `trading_core.sectors`, the shared
  point-in-time map. Covers every Nifty 200 ever-member since 2021-09-01; `sector_ok` is evaluated
  on the trade's entry date (>= 6 PIT N200 members of the sector that day).
* `CsvSectorMap` (`--sector-map <csv>`): the legacy static `HistoricalDataStocks/sector_primary.csv`
  (today's 200 HDS symbols, static `sector_ok`). Kept so every committed study reproduces exactly.
* `TradingCoreSectorMap(restrict=<legacy csv>)` (`--sector-map trading_core --sector-restrict <csv>`):
  legacy-equivalence mode. Sectors come from trading_core but only for the symbols in the legacy CSV,
  with the legacy CSV's static `sector_ok`; every output must then equal the CSV run's. Used to prove
  the trading_core map reproduces the old assignments.

All three expose the same four calls, so `sector.enrich_sector` has one code path:
    sector(symbol) -> str | None
    ok(sector, symbol, date) -> bool
    members(n200, sector, date) -> frozenset      # the PIT N200 members of that sector
    unclassified(n200, date) -> int               # PIT N200 members the map does not classify
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TRADING_CORE = "trading_core"
_SHARE_CLASS = frozenset({"TATAMTRDVR"})     # extra N100/N200 line Sep 2023 - Aug 2024, not a stock


def is_trading_core(spec) -> bool:
    return spec is not None and str(spec) == TRADING_CORE


class CsvSectorMap:
    """Legacy static map: one (sector, sector_ok) per symbol."""
    kind = "csv"
    legacy_text = True

    def __init__(self, path: Path | str):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        need = {"symbol", "primary_sector", "sector_ok"}
        if not need <= set(df.columns):
            raise ValueError(f"{path}: needs columns {sorted(need)}")
        bad = df[~df["sector_ok"].isin(["True", "False"])]
        if len(bad):
            raise ValueError(f"{path}: sector_ok must be True/False, got {bad['sector_ok'].unique()[:5]}")
        if df["symbol"].duplicated().any():
            raise ValueError(f"{path}: duplicate symbols {df.loc[df['symbol'].duplicated(), 'symbol'].tolist()}")
        self.path = Path(path)
        self._m = {s: (sec, ok == "True") for s, sec, ok in zip(df["symbol"], df["primary_sector"], df["sector_ok"])}

    def symbols(self) -> frozenset[str]:
        return frozenset(self._m)

    def sector(self, symbol: str) -> str | None:
        v = self._m.get(symbol)
        return v[0] if v else None

    def ok(self, sector: str, symbol: str, date) -> bool:
        return self._m[symbol][1]

    def members(self, n200, sector: str, date) -> frozenset[str]:
        return frozenset(s for s in n200 if s in self._m and self._m[s][0] == sector)

    def unclassified(self, n200, date) -> int:
        return sum(1 for s in n200 if s not in self._m)


class TradingCoreSectorMap:
    """trading_core.sectors: point-in-time `sector_ok`, every N200 ever-member classified."""
    kind = "trading_core"

    def __init__(self, restrict: Path | str | None = None):
        from trading_core import sectors  # noqa: PLC0415
        self._sec = sectors
        self._restrict: CsvSectorMap | None = CsvSectorMap(restrict) if restrict else None
        self.legacy_text = self._restrict is not None

    def symbols(self) -> frozenset[str]:
        return self._restrict.symbols() if self._restrict else self._sec.all_symbols()

    def sector(self, symbol: str) -> str | None:
        if self._restrict is not None and symbol not in self._restrict._m:
            return None
        return self._sec.primary_sector(symbol)

    def ok(self, sector: str, symbol: str, date) -> bool:
        if self._restrict is not None:
            return self._restrict.ok(sector, symbol, date)
        return self._sec.sector_ok(sector, date)

    def members(self, n200, sector: str, date) -> frozenset[str]:
        return frozenset(s for s in n200 if self.sector(s) == sector)

    def unclassified(self, n200, date) -> int:
        if self._restrict is not None:
            return self._restrict.unclassified(n200, date)
        return sum(1 for s in n200 if s not in _SHARE_CLASS and self._sec.primary_sector(s) is None)


def load_sector_map(spec: Path | str | None, restrict: Path | str | None = None):
    """spec: a legacy CSV path, or "trading_core" (default when None)."""
    if spec is None or is_trading_core(spec):
        return TradingCoreSectorMap(restrict)
    if restrict:
        raise ValueError("--sector-restrict only applies to --sector-map trading_core")
    return CsvSectorMap(spec)
