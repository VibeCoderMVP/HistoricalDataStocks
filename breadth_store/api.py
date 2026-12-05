"""Query API of the breadth store.

TIME RULE (look-ahead safe by default): every time you pass in, and every `known_at` you get back,
is the moment the number is KNOWABLE. A row's `candle_start` is 1 minute earlier; its values are the
close vs ATP at that candle's close (= known_at). `breadth_at("2026-10-01 10:00", ...)` therefore
returns the 09:59 candle's row, the same reference atp_breadth uses for a fill in the 10:00 minute.
A naive time is IST. Nothing carries over from a previous day; before 09:16 there is no row.

Groups: "N200", "N50", "NN50", "R200" (aliases "Nifty50", "NiftyNext50", "Rest200"), or any
trading_core.sectors sector name ("Banks", "Information Technology", ...; N200 members only).
`exclude_symbol` removes one stock from members and counts (a trade's own stock).
`source`: None = the day's preferred source (real ATP when adequate, else estimate); "est" or "real"
force one (None result if the day does not have it). Results report it as `atp_source`.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import common as C
from .build import breadth_path, day_num, stocks_path

_ALIASES = {"nifty50": "N50", "niftynext50": "NN50", "rest200": "R200", "nifty200": "N200",
            "n50": "N50", "nn50": "NN50", "r200": "R200", "n200": "N200"}
_STATUS = {C.CODE_UP: "above", C.CODE_AT: "at", C.CODE_DN: "below"}
_COUNTS = ("up", "at", "dn", "n_with_data", "members")


class StaleStoreError(RuntimeError):
    """The membership / sector map changed since the day was built: run --refresh."""


class _Cache:
    def __init__(self) -> None:
        self.items: dict[Path, tuple[float, object]] = {}

    def get(self, path: Path, loader):
        try:
            mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            return None
        hit = self.items.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        value = loader(path)
        self.items[path] = (mtime, value)
        return value


_cache = _Cache()


def _strings(table, name: str) -> np.ndarray:
    return np.asarray(table.column(name).to_pandas().astype(str))


def _load_breadth(path: Path) -> tuple[dict, dict]:
    t = pq.read_table(path)
    day = t.column("date").cast("int32").to_numpy()
    src, grp = _strings(t, "atp_source"), _strings(t, "grp")
    cols = {c: t.column(c).to_numpy().astype(np.int32) for c in _COUNTS}
    n = len(day)
    new = np.ones(n, dtype=bool)
    new[1:] = (day[1:] != day[:-1]) | (src[1:] != src[:-1]) | (grp[1:] != grp[:-1])
    starts = np.flatnonzero(new)
    stops = np.append(starts[1:], n)
    index = {(int(day[a]), src[a], grp[a]): (int(a), int(b)) for a, b in zip(starts, stops)}
    return index, cols


def _load_stocks(path: Path) -> dict:
    t = pq.read_table(path)
    day = t.column("date").cast("int32").to_pylist()
    return dict(zip(zip(day, _strings(t, "atp_source"), _strings(t, "symbol")), t.column("codes").to_pylist()))


def _load_days(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pq.read_table(path).to_pandas()
    return df, {r["date"]: r for r in df.to_dict("records")}


def _days(store: Path) -> tuple[pd.DataFrame, dict]:
    got = _cache.get(Path(store) / "days.parquet", _load_days)
    if got is None:
        raise FileNotFoundError(f"no breadth store at {store}: run python -m breadth_store")
    return got


def days(store: Path = C.STORE_DIR) -> pd.DataFrame:
    """One row per date: session_type, stored, preferred_source, coverage, flags. Includes the flagged
    non-sessions (Muhurat, Dhan junk Saturdays), which have no breadth rows."""
    return _days(store)[0].copy()


def resolve_group(group: str) -> str:
    key = "".join(ch for ch in group.lower() if ch.isalnum())
    if key in _ALIASES:
        return _ALIASES[key]
    _, sec = C.membership_modules()
    for name in sec.sectors():
        if "".join(ch for ch in name.lower() if ch.isalnum()) == key:
            return name
    raise ValueError(f"unknown group {group!r}; use one of {C.INDEX_GROUPS} or {sec.sectors()}")


def _date(d) -> dt.date:
    return pd.Timestamp(d).date()


def _as_of(date_time) -> tuple[dt.date, int]:
    """(IST date, grid index of the latest candle knowable at that instant; negative = none yet)."""
    t = pd.Timestamp(date_time)
    t = t.tz_localize(C.IST) if t.tzinfo is None else t.tz_convert(C.IST)
    return t.date(), t.hour * 60 + t.minute - 1 - C.OPEN_MIN


class _Block:
    """The rows of one (date, source, group), with the optional excluded stock taken out."""

    def __init__(self, store: Path, day: dt.date, group: str, source: str | None, exclude: str | None):
        self.ok = False
        info = _days(store)[1].get(day)
        if info is None or not info["stored"]:
            return
        src = source or info["preferred_source"]
        got = _cache.get(breadth_path(Path(store), day.year), _load_breadth)
        if got is None:
            return
        index, cols = got
        span = index.get((day_num(day), src, group))
        if span is None:
            return
        a, b = span
        self.ok, self.day, self.group, self.source, self.info = True, day, group, src, info
        self.length = b - a
        self.cols = {c: cols[c][a:b] for c in _COUNTS}
        members0 = int(self.cols["members"][0])
        self.sector_ok = None if group in C.INDEX_GROUPS else members0 >= C.sector_min_size()
        self.excluded = None
        if exclude:
            self._exclude(Path(store), exclude.strip().upper(), members0)

    def _exclude(self, store: Path, symbol: str, members0: int) -> None:
        members = C.groups_on(self.day).get(self.group, frozenset())
        if len(members) != members0:
            raise StaleStoreError(f"{self.day} {self.group}: {members0} members stored, {len(members)} now; "
                                  "run python -m breadth_store --refresh")
        if symbol not in members:
            return
        self.excluded = symbol
        self.cols = {c: v.copy() for c, v in self.cols.items()}
        self.cols["members"] -= 1
        stocks = _cache.get(stocks_path(store, self.day.year), _load_stocks)
        raw = stocks.get((day_num(self.day), self.source, symbol))
        if raw is None:
            return
        codes = np.frombuffer(raw, dtype=np.int8)
        for name, code in (("up", C.CODE_UP), ("at", C.CODE_AT), ("dn", C.CODE_DN)):
            self.cols[name] -= (codes == code)
        self.cols["n_with_data"] -= (codes > 0)


def _stamp(day: dt.date, grid_idx: int) -> pd.Timestamp:
    return pd.Timestamp(day.year, day.month, day.day, tz=C.IST) + pd.Timedelta(minutes=C.OPEN_MIN + grid_idx)


def _point(blk: _Block, i: int) -> dict:
    v = {c: int(blk.cols[c][i]) for c in _COUNTS}
    return {
        "date": blk.day, "group": blk.group, "atp_source": blk.source,
        "candle_start": _stamp(blk.day, i), "known_at": _stamp(blk.day, i + 1), **v,
        "pct_up": v["up"] / v["n_with_data"] if v["n_with_data"] else float("nan"),
        "coverage": v["n_with_data"] / v["members"] if v["members"] else float("nan"),
        "sector_ok": blk.sector_ok, "session_type": blk.info["session_type"],
        "excluded_symbol": blk.excluded,
    }


def breadth_at(date_time, group: str, exclude_symbol: str | None = None, source: str | None = None,
               store: Path = C.STORE_DIR) -> dict | None:
    """Latest breadth of `group` knowable at `date_time`; None if the day is not stored, nothing is
    knowable yet (before 09:16) or the group had no members. After the day's last candle the last
    row is returned (check `known_at`)."""
    day, i = _as_of(date_time)
    if i < 0:
        return None
    blk = _Block(store, day, resolve_group(group), source, exclude_symbol)
    return _point(blk, min(i, blk.length - 1)) if blk.ok else None


def series(date, group: str, exclude_symbol: str | None = None, source: str | None = None,
           store: Path = C.STORE_DIR) -> pd.DataFrame:
    """One day, every minute, indexed by `known_at` (so a merge_asof on the index cannot look ahead)."""
    blk = _Block(store, _date(date), resolve_group(group), source, exclude_symbol)
    if not blk.ok:
        return pd.DataFrame(columns=["candle_start", *_COUNTS, "pct_up", "atp_source"])
    start = _stamp(blk.day, 0)
    starts = pd.date_range(start, periods=blk.length, freq="min")
    df = pd.DataFrame({"candle_start": starts, **blk.cols},
                      index=pd.Index(starts + pd.Timedelta(minutes=1), name="known_at"))
    df["pct_up"] = df["up"] / df["n_with_data"].where(df["n_with_data"] > 0)
    df["atp_source"] = blk.source
    return df


def day_table(hh_mm: str, group: str, start=None, end=None, exclude_symbol: str | None = None,
              source: str | None = None, store: Path = C.STORE_DIR) -> pd.DataFrame:
    """One row per stored session: what was knowable about `group` at clock time `hh_mm` (IST)."""
    h, m = (int(x) for x in hh_mm.split(":"))
    i = h * 60 + m - 1 - C.OPEN_MIN
    grp = resolve_group(group)
    rows = []
    table = _days(store)[0]
    lo = _date(start) if start is not None else None
    hi = _date(end) if end is not None else None
    for d in table.loc[table["stored"], "date"]:
        if i < 0 or (lo and d < lo) or (hi and d > hi):
            continue
        blk = _Block(store, d, grp, source, exclude_symbol)
        if blk.ok:
            rows.append(_point(blk, min(i, blk.length - 1)))
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def symbol_status(date_time, symbol: str, source: str | None = None, store: Path = C.STORE_DIR) -> str | None:
    """'above' | 'at' | 'below' its own ATP as knowable at `date_time`; None = no data."""
    day, i = _as_of(date_time)
    info = _days(store)[1].get(day)
    if i < 0 or info is None or not info["stored"]:
        return None
    stocks = _cache.get(stocks_path(Path(store), day.year), _load_stocks)
    raw = stocks.get((day_num(day), source or info["preferred_source"], symbol.strip().upper()))
    return None if raw is None else _STATUS.get(raw[min(i, len(raw) - 1)])


__all__ = ["StaleStoreError", "breadth_at", "series", "day_table", "symbol_status", "days", "resolve_group"]
