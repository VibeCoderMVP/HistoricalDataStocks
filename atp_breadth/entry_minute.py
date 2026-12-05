"""
entry_minute.py -- derive the `entry_minute` column the breadth tool needs from a TF-bar entry.

Most strategies log an entry against a TF bar (25/30/60... min) rather than an exact minute. The
breadth study needs the 1-min candle in which the fill happened. This helper finds it from the
1-min store (HistoricalDataStocks/data/1min, candle START timestamps) and writes it as a tz-aware
IST ISO string, ready for `python -m atp_breadth`.

Rules (`fill_rule`, one value per trade or one rule for all):
    touch_high_ge_level   first 1-min candle in the fill bar whose high >= entry_price   (long, level touched from below)
    retest_low_le_level   first 1-min candle in the fill bar whose low  <= entry_price   (long, retest of a level from above)
    bar_close             last 1-min candle of the fill bar

Usage:

    from atp_breadth.entry_minute import attach_entry_minute
    trades = attach_entry_minute(trades, bar_start_col="entry_bar_start", tf_minutes=30,
                                 fill_rule="touch_high_ge_level")
    # adds entry_minute (ISO string, +05:30; blank = unmatched) and entry_time_basis

`bar_start_col` holds the START of the TF bar in which the fill happened (IST; tz-aware or naive
IST). `tf_minutes` and `fill_rule` may each be a single value or the name of a column. Unmatched
trades (no 1-min file, no candles in the bar, no candle touches the level) get a blank
entry_minute and an `entry_time_basis` starting with "unmatched_"; the breadth tool reports them as
excl_unmatched. Logic is the one validated in DCVWAP/analysis/atp_breadth/extract_trades.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .breadth_at_entry import ONEMIN_DIR

IST = "Asia/Kolkata"
IST_OFFSET_S = 19800
RULES = ("touch_high_ge_level", "retest_low_le_level", "bar_close")
BASIS = {
    "touch_high_ge_level": "1min_first_high_ge_level_in_fill_bar",
    "retest_low_le_level": "1min_first_low_le_level_in_fill_bar",
    "bar_close": "1min_last_candle_of_fill_bar",
}


def _load_1min(symbol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    p = ONEMIN_DIR / f"{symbol}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=["timestamp", "high", "low"]).sort_values("timestamp")
    ist_secs = d["timestamp"].to_numpy(dtype="int64") + IST_OFFSET_S   # UTC epoch -> IST wall clock as naive epoch
    return ist_secs, d["high"].to_numpy(), d["low"].to_numpy()


def _naive_ist(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s)
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert(IST).dt.tz_localize(None)
    return t


def attach_entry_minute(df: pd.DataFrame, bar_start_col: str = "entry_bar_start",
                        tf_minutes: int | str = "tf_minutes", fill_rule: str = "touch_high_ge_level",
                        price_col: str = "entry_price") -> pd.DataFrame:
    """Return a copy of df with `entry_minute` (tz-aware IST ISO string, blank = unmatched) and
    `entry_time_basis` added. See the module docstring."""
    df = df.copy()
    bar0 = _naive_ist(df[bar_start_col])
    tf = df[tf_minutes] if isinstance(tf_minutes, str) else pd.Series(tf_minutes, index=df.index)
    rules = df[fill_rule] if fill_rule not in RULES else pd.Series(fill_rule, index=df.index)
    bad = sorted(set(rules.dropna().unique()) - set(RULES))
    if bad:
        raise ValueError(f"unknown fill_rule value(s) {bad}; expected one of {RULES}")
    minute = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    basis = pd.Series("", index=df.index, dtype=object)
    for sym, idx in df.groupby("symbol").groups.items():
        m = _load_1min(sym)
        for i in idx:
            if m is None:
                basis[i] = "unmatched_no_1min_file"
                continue
            secs, hi, lo = m
            rule = rules[i]
            b0 = int(bar0[i].value // 10**9)
            lo_i, hi_i = np.searchsorted(secs, b0), np.searchsorted(secs, b0 + int(tf[i]) * 60)
            if hi_i <= lo_i:
                basis[i] = "unmatched_no_1min_rows_in_bar"
                continue
            if rule == "bar_close":
                k = hi_i - 1
            else:
                lvl = float(df.at[i, price_col])
                cond = hi[lo_i:hi_i] >= lvl if rule == "touch_high_ge_level" else lo[lo_i:hi_i] <= lvl
                if not cond.any():
                    basis[i] = "unmatched_no_candle_touches_level"
                    continue
                k = lo_i + int(np.argmax(cond))
            minute[i] = pd.Timestamp(int(secs[k]), unit="s")
            basis[i] = BASIS[rule]
    df["entry_minute"] = minute.dt.tz_localize(IST).map(lambda t: t.isoformat() if pd.notna(t) else "")
    df["entry_time_basis"] = basis
    return df
