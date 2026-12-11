"""
fetch_5min_twt.py - 5min OHLCV for the TWT cash-market list (instruments.TWT_CM_STOCKS), 2026-12-12.

Same Dhan call and 88-day chunking as fetch_5min.py (imports its fetch_one), but reads the TWT list and
goes back to 2021-06-28 like the Nifty 200 files (--years 5.45). Skips symbols that already have a file.
Each new file is checked against data/daily: the last intraday close must be within 2% of the daily close
for the same date, otherwise the id is probably stale or reused (DH-905 / renamed scrip) and the file is
NOT written. Run after market close; ~22 calls per symbol at 4 calls/sec.

    .venv\Scripts\python.exe fetch_5min_twt.py [--symbol X] [--years 5.45]
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import pandas as pd

import fetch_5min as f5
from instruments import TWT_CM_STOCKS


def agrees_with_daily(symbol: str, df: pd.DataFrame) -> tuple[bool, str]:
    """Session closes of the new 5min file vs the last 10 rows of data/daily. The daily store's date label
    can sit one calendar day early (bug_hds_daily_date_offset), so the best of shift 0 / +1 day is used."""
    p = f5.DATA_DIR.parent / "daily" / f"{symbol}.parquet"
    if not p.is_file():
        return True, "no daily file to compare"
    d = pd.read_parquet(p).tail(10)
    ist = pd.to_datetime(df["timestamp"], unit="s") + pd.Timedelta(hours=5, minutes=30)
    sess = df.assign(day=ist.dt.normalize().values).sort_values("timestamp").groupby("day")["close"].last()
    best = None
    for shift in (0, 1):
        errs = []
        for dt_, c in zip(pd.to_datetime(d["date"]), d["close"]):
            k = dt_.normalize() + pd.Timedelta(days=shift)
            if k in sess.index:
                errs.append(abs(sess[k] / c - 1))
        if errs and (best is None or sum(errs) / len(errs) < best[0]):
            best = (sum(errs) / len(errs), len(errs), shift)
    if best is None:
        return False, "no overlapping dates"
    return best[0] < 0.02, f"mean |5min/daily-1| {best[0]*100:.2f}% over {best[1]} days (shift {best[2]})"


def main(years: float, only: str | None) -> None:
    f5.DATA_DIR.mkdir(parents=True, exist_ok=True)
    client = f5._client()
    syms = {only: TWT_CM_STOCKS[only]} if only else TWT_CM_STOCKS
    todo = {s: i for s, i in syms.items() if not (f5.DATA_DIR / f"{s}.parquet").exists()}
    print(f"{len(syms)} on the list, {len(todo)} to fetch", flush=True)
    bad = []
    for n, (sym, sid) in enumerate(todo.items(), 1):
        t0 = time.time()
        try:
            df = f5.fetch_one(client, sym, sid, years=years)
        except Exception as e:  # keep going; report at the end
            print(f"[{n}/{len(todo)}] {sym} ERROR {e}", flush=True); bad.append(sym); continue
        if df is None or df.empty:
            print(f"[{n}/{len(todo)}] {sym} EMPTY", flush=True); bad.append(sym); continue
        ok, why = agrees_with_daily(sym, df)
        if not ok:
            print(f"[{n}/{len(todo)}] {sym} MISMATCH vs daily ({why}) - not written", flush=True)
            bad.append(sym); continue
        df.to_parquet(f5.DATA_DIR / f"{sym}.parquet", index=False)
        a = datetime.utcfromtimestamp(int(df.timestamp.min())).date(); b = datetime.utcfromtimestamp(int(df.timestamp.max())).date()
        print(f"[{n}/{len(todo)}] {sym:14s} {len(df):6d} bars {a}..{b} {why} {time.time()-t0:.0f}s", flush=True)
    print("DONE. problems:", bad, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol"); ap.add_argument("--years", type=float, default=5.45)
    a = ap.parse_args()
    main(a.years, a.symbol)
