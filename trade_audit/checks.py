"""
checks.py -- structural checks (d)-(g) of the trade audit. Each takes one (book, source) frame in the
common schema and returns a dict of counts plus a small DataFrame of the offending rows.

(d) trades on non-sessions       weekend, Muhurat date, no regular session in the 1-min store, or an
                                 entry clock outside 09:15-15:30 (real weekend special sessions are
                                 listed under their own label)
(e) duplicate / overlapping rows same symbol: identical rows, the same entry booked twice with different
                                 exits, or a second entry before the first exit
(f) price-scale mismatch         entry_price / 1-min close of the entry minute (rows without a matched
                                 minute: that day's median 1-min close) outside [0.8, 1.25]
(g) pnl_pct vs prices            pnl_pct differs from the % move implied by entry_price and exit_price
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .entry_time import HDS_1MIN, side_sign, to_ist

# Special (Muhurat) trading sessions on Diwali. NSE lists these as holidays for the normal session, so the
# date is a non-session for any strategy that trades the regular 09:15-15:30 day. 2021-2025 per the NSE
# circulars; add new years here (2026: 2026-11-08 is a Sunday, confirm against the circular when issued).
MUHURAT = {
    "2021-11-04": "Muhurat (18:15-19:15)",
    "2022-10-24": "Muhurat (18:15-19:15)",
    "2023-11-12": "Muhurat (Sunday, 18:15-19:15)",
    "2024-11-01": "Muhurat (18:00-19:00)",
    "2025-10-21": "Muhurat (13:45-14:45)",
}
# Weekend dates on which NSE really did hold a (special or full) live session. A weekend date not listed
# here had no session: 2021-08-07, 2022-04-09 and 2022-04-30 are vendor artefacts in the Dhan history (their
# candles start around 11:00). Trades on a listed date are still reported, so the strategy's author can say
# whether it meant to trade them. Add new dates from the NSE circulars.
WEEKEND_SESSIONS = {"2024-01-20", "2024-03-02", "2024-05-18", "2025-02-01", "2026-02-01"}
SPECIAL = "weekend, real NSE special session"
REF_SYMBOLS = ["RELIANCE", "HDFCBANK", "INFY", "TCS", "ICICIBANK", "SBIN"]
SCALE_LO, SCALE_HI = 0.8, 1.25
IST_OFFSET_S = 19800
PNL_TOL = 0.01          # percentage points of pnl_pct
OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30


def entry_stamp(df: pd.DataFrame) -> pd.Series:
    """Best entry timestamp per row (tz-aware IST): entry_minute when matched, else entry_time."""
    em = to_ist(df["entry_minute"]) if "entry_minute" in df else pd.Series(pd.NaT, index=df.index)
    if "entry_time" in df:
        em = em.fillna(to_ist(df["entry_time"]))
    return em


def reference_sessions(store: Path = HDS_1MIN) -> tuple[set[str], str, str] | None:
    """IST dates on which the 1-min store has regular-session candles for at least one reference
    symbol, with the first and last such date. None when the store is missing."""
    days: set[str] = set()
    for s in REF_SYMBOLS:
        p = Path(store) / f"{s}.parquet"
        if not p.exists():
            continue
        ts = pd.read_parquet(p, columns=["timestamp"])["timestamp"].round().astype("int64")
        t = pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
        mod_ = t.dt.hour * 60 + t.dt.minute
        days |= set(t[(mod_ >= OPEN_MIN) & (mod_ < CLOSE_MIN)].dt.strftime("%Y-%m-%d"))
    if not days:
        return None
    return days, min(days), max(days)


def non_sessions(df: pd.DataFrame, sessions: tuple[set[str], str, str] | None,
                 holidays: set[str] | None = None) -> pd.DataFrame:
    """Rows whose entry date is not a normal trading session. Adds `ns_reason` (first matching reason)."""
    em = entry_stamp(df)
    day = em.dt.strftime("%Y-%m-%d")
    wd = em.dt.dayofweek
    mod_ = em.dt.hour * 60 + em.dt.minute
    reason = pd.Series("", index=df.index, dtype=object)
    reason[day.isin(list(MUHURAT))] = "Muhurat date"
    reason[reason.eq("") & (wd >= 5) & day.isin(list(WEEKEND_SESSIONS))] = SPECIAL
    reason[reason.eq("") & (wd >= 5)] = "weekend, no NSE session"
    if holidays:
        reason[reason.eq("") & day.isin(list(holidays))] = "listed exchange holiday"
    if sessions is not None:
        days, lo, hi = sessions
        miss = reason.eq("") & day.between(lo, hi) & ~day.isin(list(days)) & em.notna()
        reason[miss] = "no regular session in 1-min store"
    out_clock = reason.eq("") & em.notna() & ((mod_ < OPEN_MIN) | (mod_ >= CLOSE_MIN))
    reason[out_clock] = "entry clock outside 09:15-15:30"
    r = df.assign(ns_day=day, ns_reason=reason)
    return r[r.ns_reason != ""]


def duplicates_overlaps(df: pd.DataFrame) -> dict:
    """Same-symbol duplicates (identical symbol, entry stamp, entry price and exit stamp), re-booked
    entries (same symbol, entry stamp and price, different exit stamp) and overlaps
    (a later entry before the previous same-symbol position's exit). Overlap is normal for strategies
    that pyramid; for one-position-per-symbol strategies it flags an engine or extraction fault."""
    d = df.assign(_en=entry_stamp(df))
    ex = to_ist(d["exit_time"]) if "exit_time" in d else pd.Series(pd.NaT, index=d.index)
    d["_ex"] = ex
    key = ["symbol", "_en", "entry_price"] + (["_ex"] if "exit_time" in d else [])
    dup_mask = d.duplicated(key, keep="first")
    ekey = ["symbol", "_en", "entry_price"]
    rebooked = d[~dup_mask & d._en.notna()]
    rebooked = rebooked[rebooked.duplicated(ekey, keep=False)].sort_values(ekey)
    n_rebooked = int(rebooked.duplicated(ekey, keep="first").sum())
    n_overlap = 0
    ov_rows = d.iloc[0:0]
    if "exit_time" in d:
        d2 = d[d._en.notna() & d._ex.notna()].sort_values(["symbol", "_en", "_ex"])
        prev_end = d2.groupby("symbol")["_ex"].transform(lambda s: s.cummax().shift())
        ov = (d2._en < prev_end) & ~d2.duplicated(key, keep="first")
        n_overlap = int(ov.sum())
        ov_rows = d2.assign(_prev_exit=prev_end)[ov]
    return {"n_dup": int(dup_mask.sum()), "dup_rows": d[dup_mask], "n_overlap": n_overlap, "ov_rows": ov_rows,
            "n_rebooked": n_rebooked, "rebooked_rows": rebooked,
            "dup_pnl": float(d.loc[dup_mask, "pnl_pct"].sum()) if dup_mask.any() else 0.0}


def day_median_close(df: pd.DataFrame, store: Path = HDS_1MIN) -> pd.Series:
    """Median 1-min close of each row's symbol on its entry date (NaN when the store has no such day)."""
    # IST day number (days since 1970-01-01) on both sides: integer maths, no per-candle date strings
    em = entry_stamp(df).dt.tz_localize(None).dt.normalize()
    day = (em - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)
    out = pd.Series(np.nan, index=df.index)
    for sym, idx in df.groupby("symbol").groups.items():
        p = Path(store) / f"{sym}.parquet"
        if not p.exists():
            continue
        m = pd.read_parquet(p, columns=["timestamp", "close"])
        d = (m.timestamp.round().astype("int64") + IST_OFFSET_S) // 86400
        keep = d.isin(day.loc[idx].dropna().astype("int64"))
        med = m.close[keep].groupby(d[keep]).median()
        out.loc[idx] = med.reindex(day.loc[idx]).to_numpy()
    return out


def scale_mismatch(df: pd.DataFrame) -> dict:
    """ratio = entry_price / reference close. Reference = close of the entry minute (close_1m, see
    entry_time.load_minute_fields); rows without one (an unmatched entry minute is often unmatched BECAUSE
    the scales differ) fall back to day_close (see day_median_close)."""
    ref = df.close_1m
    fallback = pd.Series(False, index=df.index)
    if "day_close" in df:
        fallback = ref.isna() & df.day_close.notna()
        ref = ref.fillna(df.day_close)
    ok = ref.notna() & (ref > 0)
    ratio = (df.entry_price / ref).where(ok)
    bad = ok & ((ratio < SCALE_LO) | (ratio > SCALE_HI))
    out = df[bad].assign(scale_ratio_chk=ratio[bad])
    return {"n_checked": int(ok.sum()), "n_bad": int(bad.sum()), "n_bad_fallback": int((bad & fallback).sum()),
            "rows": out}


def pnl_consistency(df: pd.DataFrame) -> dict | None:
    """Compare pnl_pct with 100 * side * (exit / entry - 1). None when exit_price is missing."""
    if "exit_price" not in df:
        return None
    sg = side_sign(df)
    calc = sg * (df.exit_price / df.entry_price - 1) * 100
    diff = (df.pnl_pct - calc)
    ok = diff.notna()
    ad = diff.abs()
    return {"n_checked": int(ok.sum()), "n_gt_tol": int((ad > PNL_TOL).sum()), "n_gt_10x": int((ad > 10 * PNL_TOL).sum()),
            "n_gt_1": int((ad > 1.0).sum()), "median_abs": float(ad.median()) if ok.any() else float("nan"),
            "mean_signed": float(diff.mean()) if ok.any() else float("nan"),
            "rows": df.assign(pnl_calc=calc, pnl_diff=diff)[ad > PNL_TOL].sort_values("pnl_diff", key=abs, ascending=False)}
