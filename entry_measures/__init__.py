"""
entry_measures -- per-stock measures evaluated at a trade's entry reference candle.

Input: any trade CSV in the common schema (the `atp_breadth` input schema; `tier` computed point-in-time
when missing). "At entry" = the last COMPLETED candle before `entry_minute` on the same IST day, using
only candles from 09:15 on (no pre-open, no look-ahead): candle time <= entry_minute - candle length.

A measure is a module with `NAME`, `COLUMNS`, `KEY` (the column that must exist for a trade to be usable),
`per_candle(candles) -> DataFrame` and `plain(rows) -> dict`: `candles` is one symbol's session candles
(open, high, low, close, volume, day; sorted by time) and the result, aligned row by row, is each COLUMNS
value as known at that candle's close. `plain` recomputes the values from one day's candles up to the
reference candle, for the self-check. This package does the loading, the as-of lookup, the 1-min and
5-min variants, the set assignment (`em_group`) and the self-check. To add a measure: write the module and
list it in MEASURES.

    python -m entry_measures --trades <csv> [--trades <csv2> ...] --out <dir> [--measure cv] [--selfcheck 5]
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from atp_breadth.breadth_at_entry import _epoch_s, load_trades
from trade_audit import checks

from . import cv

MEASURES = {cv.NAME: cv}
DATA = Path(__file__).resolve().parents[1] / "data"
TFS = {"1m": ("1min", 60), "5m": ("5min", 300)}     # suffix: (store folder, candle seconds); 1m is primary
IST_OFFSET_S = 19800
OPEN_S = 9 * 3600 + 15 * 60
EARLY_BEFORE = "09:30"
SCALE_LO, SCALE_HI = checks.SCALE_LO, checks.SCALE_HI
WRAP_BELOW = -1e9       # a volume this negative is a 2^32 wrap in the vendor data (IDEA)


def clean_volume(v: np.ndarray) -> np.ndarray:
    """Vendor volume defects: wrapped values get 2^32 back, any other negative volume counts as 0."""
    v = np.where(v < WRAP_BELOW, v + 2.0**32, v)
    return np.where(v < 0, 0.0, v)


def load_candles(symbol: str, tf: str) -> pd.DataFrame | None:
    p = DATA / TFS[tf][0] / f"{symbol}.parquet"
    if not p.exists():
        return None
    c = pd.read_parquet(p, columns=["timestamp", "open", "high", "low", "close", "volume"])
    c["ts"] = c["timestamp"].round().astype("int64")
    c = c[(c.ts + IST_OFFSET_S) % 86400 >= OPEN_S].sort_values("ts").reset_index(drop=True)
    c["day"] = (c.ts + IST_OFFSET_S) // 86400
    c["volume"] = clean_volume(c["volume"].to_numpy(float))
    return c


def _asof(ts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Index of the last candle with time <= q on q's own IST day; -1 if none."""
    idx = np.searchsorted(ts, q, side="right") - 1
    ok = idx >= 0
    same = np.zeros(len(q), bool)
    same[ok] = (ts[idx[ok]] + IST_OFFSET_S) // 86400 == (q[ok] + IST_OFFSET_S) // 86400
    idx[~same] = -1
    return idx


def enrich(df: pd.DataFrame, measure=cv, sessions=None) -> pd.DataFrame:
    """`df` (from `load_trades`) plus <column>_1m / <column>_5m, `ref_time_<tf>`, `scale_ratio_em`,
    `non_session` and `em_group`."""
    df = df.reset_index(drop=True).copy()
    n = len(df)
    em = _epoch_s(df["entry_minute"])
    matched = em > 0
    out = {f"{c}_{tf}": np.full(n, np.nan) for tf in TFS for c in measure.COLUMNS}
    ref_t = {tf: np.full(n, -1, "int64") for tf in TFS}
    entry_close = np.full(n, np.nan)
    ref_close = np.full(n, np.nan)
    has_file = np.zeros(n, bool)
    for sym, index in df[matched].groupby("symbol").groups.items():
        rows = np.asarray(index)
        for tf, (_, secs) in TFS.items():
            c = load_candles(sym, tf)
            if c is None:
                continue
            ts = c.ts.to_numpy()
            values = measure.per_candle(c)
            idx = _asof(ts, em[rows] - secs)
            ok = idx >= 0
            for col in measure.COLUMNS:
                out[f"{col}_{tf}"][rows[ok]] = values[col].to_numpy(float)[idx[ok]]
            ref_t[tf][rows[ok]] = ts[idx[ok]]
            if tf == "1m":
                has_file[rows] = True
                close = c.close.to_numpy(float)
                ref_close[rows[ok]] = close[idx[ok]]
                at = np.minimum(np.searchsorted(ts, em[rows]), len(ts) - 1)
                hit = ts[at] == em[rows]
                entry_close[rows[hit]] = close[at[hit]]

    for k, v in out.items():
        df[k] = v
    for tf, t in ref_t.items():
        s = pd.Series(pd.to_datetime(np.where(t > 0, t, 0), unit="s", utc=True)).dt.tz_convert("Asia/Kolkata")
        df[f"ref_time_{tf}"] = s.astype(str).where(t > 0, "")
    # price scale: fill price vs the entry minute's close (the reference close when that minute is absent)
    ratio = df["entry_price"].to_numpy(float) / np.where(np.isfinite(entry_close), entry_close, ref_close)
    df["scale_ratio_em"] = ratio

    ns = checks.non_sessions(df, sessions if sessions is not None else checks.reference_sessions())
    ns = ns[ns.ns_reason != checks.SPECIAL]
    df["non_session"] = ""
    df.loc[ns.index, "non_session"] = ns.ns_reason

    hhmm = pd.to_datetime(df["entry_minute"], format="ISO8601", utc=True).dt.tz_convert("Asia/Kolkata")
    hhmm = hhmm.dt.strftime("%H:%M")
    first = df[f"{measure.COLUMNS[0]}_1m"]
    conds = [   # first matching condition wins
        (~matched, "excl_unmatched"),
        (df.tier.isna() | df.tier.eq("NA"), "excl_tier_NA"),
        (df.tier.eq("NonMember"), "excl_tier_NonMember"),
        (df.non_session.ne(""), "excl_non_session"),
        ((ratio < SCALE_LO) | (ratio > SCALE_HI), "excl_scale_mismatch"),
        (~has_file, "excl_no_1min_file"),
        (first.isna() & hhmm.eq("09:15"), "excl_0915_fill"),
        (first.isna(), "excl_no_prior_candle_other"),
        (df[f"{measure.KEY}_1m"].isna(), "excl_no_volume"),
        (hhmm < EARLY_BEFORE, "early"),
    ]
    df["em_group"] = np.select([np.asarray(c, bool) for c, _ in conds], [g for _, g in conds], default="main")
    return df


def selfcheck(e: pd.DataFrame, measure=cv, k: int = 5, seed: int = 7) -> list[str]:
    """Recompute k random trades by a separate plain path (read, filter by date and clock, loop) and
    abort on any mismatch."""
    pool = e[e.em_group.isin(["main", "early"])]
    pick = pool.sample(n=min(k, len(pool)), random_state=seed)
    lines = []
    for _, t in pick.iterrows():
        em = pd.Timestamp(t["entry_minute"]).tz_convert("Asia/Kolkata")
        shown = []
        for tf, (folder, secs) in TFS.items():
            m = pd.read_parquet(DATA / folder / f"{t['symbol']}.parquet")
            when = pd.to_datetime(m["timestamp"].round(), unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
            keep = ((when.dt.date == em.date()) & (when.dt.time >= dt.time(9, 15))
                    & (when <= em - pd.Timedelta(seconds=secs)))
            rows = m[keep].assign(_t=when[keep]).sort_values("_t")
            if rows.empty:
                assert not np.isfinite(t[f"{measure.COLUMNS[0]}_{tf}"]), f"{t['symbol']} {em} {tf}: no plain candles"
                shown.append(f"{tf}: no candle (both)")
                continue
            exp = measure.plain(rows)
            for col in measure.COLUMNS:
                got = float(t[f"{col}_{tf}"])
                same = (np.isnan(got) and np.isnan(exp[col])) or abs(got - exp[col]) <= 1e-9 * max(1.0, abs(exp[col]))
                assert same, f"self-check {t['symbol']} {em} {tf} {col}: {got} != {exp[col]}"
            shown.append(f"{tf}: {measure.KEY}={exp[measure.KEY]:+.4f} (n={len(rows)})")
        lines.append(f"  selfcheck {t['symbol']:<12} {em:%Y-%m-%d %H:%M} {'; '.join(shown)}")
    lines.append(f"  selfcheck: {len(pick)}/{len(pick)} trades match")
    return lines


__all__ = ["MEASURES", "TFS", "DATA", "clean_volume", "load_candles", "load_trades", "enrich", "selfcheck", "cv"]
