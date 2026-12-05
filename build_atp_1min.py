"""
build_atp_1min.py — estimated intraday ATP (Dhan's "average traded price") per 1-minute candle.

ATP = the day's cumulative VWAP from the first trade. Dhan's historical API has no ATP field, so
it is reconstructed from the 1min OHLCV store (data/1min) as

    atp_est(t) = sum(tp * volume) / sum(volume)   over the day's candles up to and including t

valued as of candle t's CLOSE (candle start + 1 min), the same moment Dhan's live ATP is read at
in VPS_Scanner's bars_1m. tp = (open + high + low + close) / 4 — picked from three candidates
(hlc3, ohlc4, close) as the lowest median error against real Dhan ATP by validate_atp_1min.py
(see HDS CLAUDE.md "Estimated ATP store (1min)" for the numbers).

Session rules (consistent with what Dhan's live ATP covers):
  * pre-open candles (< 09:15, present only in the 2021-22 data) are included: NSE's ATP counts
    the pre-open auction trade. Later data has NO pre-open volume at all (the 09:15 candle starts
    at the continuous open), so the estimate misses that trade: the main early-session error.
  * candles starting at/after 15:30 (post-close session, 2021-22 data) are excluded.
  * F&O stocks since the closing auction (2026-08-03) have no Dhan candles after 15:14, and Dhan
    sends no ticks for the auction, so their ATP ends at the 15:14 candle with no special casing.
    Non-F&O stocks keep trading, and their ATP runs, to 15:29.
  * skipped days (listed in the coverage report): a day whose first candle starts at/after 12:00
    (Muhurat sessions; 2021-08-06's lone 15:59 candle), and a Sat/Sun whose first candle starts
    at/after 09:30 (2021-08-07, 2022-04-09, 2022-04-30: no NSE session, Dhan source artefacts).
    Real weekend sessions (2024-01-20, 2024-03-02, 2024-05-18, 2025-02-01, 2026-02-01) start
    at 09:15 and are kept.

Prices are on the raw 1min store's scale (NOT corporate-action adjusted). The adjustment factor
(intraday_adjust.py) is one constant per session, so close/atp_est is scale-free, and adjusted
levels are both columns times that day's factor.

Output: data/atp_1min/{SYMBOL}.parquet, columns
    time       datetime64[ms, Asia/Kolkata]  candle START (same moment as the 1min store's timestamp)
    timestamp  int64   epoch seconds UTC, candle start (joins to data/1min)
    close      float64 candle close (raw scale)
    volume     float64 candle volume
    cum_vol    float64 day's cumulative volume through this candle
    atp_est    float64 estimated ATP at this candle's close (NaN until the day's first traded volume)
Plus data/atp_1min_coverage.csv (per symbol: date range, days, missing days) and
data/atp_1min_uncovered_members.csv (Nifty 200 ever-members since 2021-09 with no 1min data).

Usage (HDS venv; `uv run` can't build this project, same as INGEST_DAILY_BARS.bat):
    .venv/Scripts/python.exe build_atp_1min.py                 # full rebuild, all symbols
    .venv/Scripts/python.exe build_atp_1min.py --refresh       # append only new days (resume-safe)
    .venv/Scripts/python.exe build_atp_1min.py --symbol RELIANCE
    .venv/Scripts/python.exe build_atp_1min.py --coverage-only
Run after `fetch_1min.py --refresh`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
SRC_DIR = ROOT / "data" / "1min"
OUT_DIR = ROOT / "data" / "atp_1min"
COVERAGE_CSV = ROOT / "data" / "atp_1min_coverage.csv"
UNCOVERED_CSV = ROOT / "data" / "atp_1min_uncovered_members.csv"
TRADING_CORE = Path("D:/Trading/trading_core")

IST = "Asia/Kolkata"
SESSION_END_MIN = 15 * 60 + 30      # candles starting at/after 15:30 = post-close session, excluded
SPECIAL_START_MIN = 12 * 60         # first candle at/after 12:00 = Muhurat session, day skipped
WEEKEND_START_MAX = 9 * 60 + 30     # a Sat/Sun counts as a session only if it starts before 09:30
TP_METHOD = "ohlc4"
COLUMNS = ["time", "timestamp", "close", "volume", "cum_vol", "atp_est"]


def typical_price(df: pd.DataFrame, method: str = TP_METHOD) -> pd.Series:
    if method == "hlc3":
        return (df["high"] + df["low"] + df["close"]) / 3.0
    if method == "ohlc4":
        return (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    if method == "close":
        return df["close"]
    raise ValueError(f"unknown tp method {method!r}")


def session_bars(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dt.date]]:
    """Raw 1min rows -> rows inside the ATP session, plus the days skipped (see module doc).
    Adds `time` (IST candle start) and `date`."""
    df = raw.copy()
    df["timestamp"] = df["timestamp"].astype("int64")
    df = df.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    df["time"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert(IST)
    df["date"] = df["time"].dt.date
    minute = df["time"].dt.hour * 60 + df["time"].dt.minute
    first = minute.groupby(df["date"]).transform("min")
    weekend = df["time"].dt.weekday >= 5
    special = (first >= SPECIAL_START_MIN) | (weekend & (first >= WEEKEND_START_MAX))
    skipped = sorted(set(df.loc[special, "date"]))
    df = df[~special & (minute < SESSION_END_MIN)]
    return df.reset_index(drop=True), skipped


def estimate_atp(raw: pd.DataFrame, method: str = TP_METHOD) -> tuple[pd.DataFrame, list[dt.date]]:
    """Raw 1min OHLCV (timestamp epoch s, open/high/low/close/volume) -> per-candle ATP estimate.
    Returns (frame with COLUMNS + date, skipped days)."""
    df, skipped = session_bars(raw)
    vol = df["volume"].fillna(0.0).clip(lower=0.0)
    pv = typical_price(df, method) * vol
    g = df["date"]
    df["volume"] = vol
    df["cum_vol"] = vol.groupby(g).cumsum()
    cum_pv = pv.groupby(g).cumsum()
    df["atp_est"] = np.where(df["cum_vol"] > 0, cum_pv / df["cum_vol"].where(df["cum_vol"] > 0), np.nan)
    return df[COLUMNS + ["date"]], skipped


def _write_atomic(df: pd.DataFrame, out: Path) -> None:
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, out)


def build_symbol(symbol: str, refresh: bool) -> tuple[str, int, list[dt.date]]:
    """Returns (status, new_days, skipped_days)."""
    src = SRC_DIR / f"{symbol}.parquet"
    out = OUT_DIR / f"{symbol}.parquet"
    raw = pd.read_parquet(src, columns=["timestamp", "open", "high", "low", "close", "volume"])
    existing = None
    if refresh and out.exists():
        existing = pd.read_parquet(out)
        if existing.empty:
            existing = None
    if existing is not None:
        # recompute from the last stored day inclusive: it may have been built from a partial day
        last_day = existing["time"].dt.tz_convert(IST).dt.date.max()
        start_ts = pd.Timestamp(last_day, tz=IST).tz_convert("UTC").timestamp()
        raw = raw[raw["timestamp"] >= start_ts]
        existing = existing[existing["time"].dt.tz_convert(IST).dt.date < last_day]
    est, skipped = estimate_atp(raw)
    new_days = est["date"].nunique()
    est = est.drop(columns="date")
    if existing is not None:
        est = pd.concat([existing[COLUMNS], est], ignore_index=True)
    if est.empty:
        return "empty", 0, skipped
    _write_atomic(est, out)
    return ("refreshed" if existing is not None else "built"), new_days, skipped


def _days(path: Path, col: str) -> set[dt.date]:
    s = pd.read_parquet(path, columns=[col])[col]
    t = pd.to_datetime(s, unit="s", utc=True) if col == "timestamp" else s
    return set(t.dt.tz_convert(IST).dt.date.unique())


def coverage_report() -> pd.DataFrame:
    """Per-symbol date range and missing days vs the store-wide trading calendar (a day counts as
    a trading day if at least half the symbols have it). `skipped_days` = days in the 1min source
    that are not in the store (Muhurat sessions, weekend source artefacts)."""
    days_by_sym = {p.stem: _days(p, "time") for p in sorted(OUT_DIR.glob("*.parquet"))}
    counts = pd.Series([d for s in days_by_sym.values() for d in s]).value_counts()
    calendar = sorted(counts[counts >= len(days_by_sym) / 2].index)
    rows = []
    for sym, days in days_by_sym.items():
        lo, hi = min(days), max(days)
        missing = [d for d in calendar if lo <= d <= hi and d not in days]
        skipped = sorted(_days(SRC_DIR / f"{sym}.parquet", "timestamp") - days)
        rows.append({
            "symbol": sym, "first_date": lo, "last_date": hi, "days": len(days),
            "missing_days": len(missing),
            "missing_list": ";".join(d.isoformat() for d in missing),
            "skipped_days": ";".join(d.isoformat() for d in skipped),
        })
    rep = pd.DataFrame(rows)
    rep.to_csv(COVERAGE_CSV, index=False)
    return rep


def uncovered_members(start: str = "2021-09-01") -> pd.DataFrame | None:
    """Nifty 200 ever-members since `start` with no 1min data in this store (not fetched by design)."""
    try:
        sys.path.insert(0, str(TRADING_CORE))
        from trading_core import index_membership as im
    except ImportError as exc:
        print(f"[coverage] trading_core.index_membership not importable ({exc}); skipped member gap")
        return None
    a, end = dt.date.fromisoformat(start), im.coverage()[1]
    have = {p.stem for p in OUT_DIR.glob("*.parquet")}
    ever = im.ever_members("N200", a, end)
    rows = []
    for sym in sorted(ever - have):
        spans = [(s, e) for x, s, e in im.membership_intervals("N200") if x == sym and (e is None or e > a)]
        first = max(min(s for s, _ in spans), a)
        rows.append({
            "symbol": sym,
            "n200_spans": ";".join(f"{max(s, a)}..{e - dt.timedelta(days=1) if e else 'now'}" for s, e in spans),
            "member_days": sum(((e or end) - max(s, a)).days for s, e in spans),
            "tier_at_first": im.tier_on(sym, first),
        })
    df = pd.DataFrame(rows, columns=["symbol", "n200_spans", "member_days", "tier_at_first"])
    df.to_csv(UNCOVERED_CSV, index=False)
    print(f"[coverage] N200 ever-members {a}..{end}: {len(ever)}; with 1min/ATP data: "
          f"{len(ever & have)}; uncovered: {len(df)} -> {UNCOVERED_CSV.name}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refresh", action="store_true", help="append only new days (recomputes the last stored day)")
    ap.add_argument("--symbol", help="one symbol")
    ap.add_argument("--coverage-only", action="store_true", help="only rewrite the coverage reports")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.coverage_only:
        syms = [args.symbol] if args.symbol else sorted(p.stem for p in SRC_DIR.glob("*.parquet"))
        for i, sym in enumerate(syms, 1):
            if not (SRC_DIR / f"{sym}.parquet").exists():
                print(f"[{i:3d}/{len(syms)}] {sym:14s} no 1min source")
                continue
            status, n, _ = build_symbol(sym, args.refresh)
            print(f"[{i:3d}/{len(syms)}] {sym:14s} {status:9s} {n:5d} day(s)")
    rep = coverage_report()
    print(f"[coverage] {len(rep)} symbols, {rep['first_date'].min()} .. {rep['last_date'].max()}; "
          f"{(rep['missing_days'] > 0).sum()} with missing days -> {COVERAGE_CSV.name}")
    uncovered_members()


if __name__ == "__main__":
    main()
