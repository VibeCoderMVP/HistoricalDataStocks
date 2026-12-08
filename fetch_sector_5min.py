"""
fetch_sector_5min.py — Download 5min OHLCV for NSE sector indices from Dhan.

Sibling to fetch_5min.py, same chunking/resume-safe approach, but for
exchange_segment=IDX_I / instrument_type=INDEX (Dhan's index feed) instead of
NSE_EQ/EQUITY. See instruments.py's SECTOR_INDICES dict and its docstring for
where these security_ids came from and the NIFTY FINANCIAL SERVICES proxy caveat.

Usage:
    uv run python fetch_sector_5min.py                    # all sector indices, 5yr
    uv run python fetch_sector_5min.py --sector "NIFTY IT" # single index
    uv run python fetch_sector_5min.py --years 1
    uv run python fetch_sector_5min.py --refresh           # incremental

Stored timestamps are Unix seconds UTC, same schema as data/5min/*.parquet
(symbol/timestamp/open/high/low/close/volume) except `symbol` holds the sector
index name (e.g. "NIFTY IT"), not an equity ticker.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import truststore

truststore.inject_into_ssl()

from dhanhq import DhanContext, dhanhq
from dotenv import load_dotenv

from instruments import SECTOR_INDICES

DATA_DIR = Path(__file__).parent / "data" / "sector_5min"
ENV_PATH = Path("D:/Trading/TradingWebSockets/.env")
CHUNK_DAYS = 88
SLEEP = 0.25
OVERLAP_DAYS = 5   # --refresh re-reads this many days, so a half-built or missed bar is replaced
ATTEMPTS = 3


def _client() -> dhanhq:
    load_dotenv(dotenv_path=ENV_PATH)
    ctx = DhanContext(os.environ["DHAN_CLIENT_ID"], os.environ["DHAN_ACCESS_TOKEN"])
    return dhanhq(ctx)


def _make_chunks(from_dt: datetime, to_dt: datetime) -> list[tuple[str, str]]:
    chunks = []
    cur = from_dt
    while cur < to_dt:
        end = min(cur + timedelta(days=CHUNK_DAYS), to_dt)
        chunks.append((cur.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
        cur = end
    return chunks


def _last_stored_ts(path: Path) -> datetime | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=["timestamp"])
    if df.empty:
        return None
    return datetime.utcfromtimestamp(int(df["timestamp"].max()))


def fetch_one(client: dhanhq, sector: str, security_id: str, years: int = 5,
              refresh: bool = False) -> pd.DataFrame | None:
    out = DATA_DIR / f"{sector}.parquet"
    today = datetime.now()

    if refresh and out.exists():
        last_ts = _last_stored_ts(out)
        from_dt = last_ts - timedelta(days=OVERLAP_DAYS) if last_ts else today - timedelta(days=years * 365)
    else:
        from_dt = today - timedelta(days=years * 365)

    chunks = _make_chunks(from_dt, today)
    if not chunks:
        return None

    frames = []
    for from_str, to_str in chunks:
        for attempt in range(ATTEMPTS):
            r = client.intraday_minute_data(
                security_id=security_id,
                exchange_segment="IDX_I",
                instrument_type="INDEX",
                from_date=from_str,
                to_date=to_str,
                interval=5,
            )
            time.sleep(SLEEP)
            if r.get("status") == "success" and isinstance(r.get("data"), dict):
                break
            time.sleep(1 + attempt)
        else:
            # A skipped chunk would leave a hole that no later --refresh goes back for.
            # An index that did not exist yet answers like an error, so only --refresh gives up.
            if refresh:
                print(f"  {sector}: chunk {from_str}..{to_str} failed: {r.get('remarks')}")
                return None
            continue
        data = r["data"]
        if data.get("timestamp"):
            frames.append(pd.DataFrame({
                "timestamp": data["timestamp"],
                "open":      data["open"],
                "high":      data["high"],
                "low":       data["low"],
                "close":     data["close"],
                "volume":    data["volume"],
            }))

    if not frames:
        return None

    new_df = drop_close_snapshot(pd.concat(frames, ignore_index=True))
    if refresh and out.exists():
        new_df = pd.concat([pd.read_parquet(out), new_df], ignore_index=True)
    return merge_bars(new_df, sector)


def drop_close_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the flat zero-volume bar Dhan appends when asked after the close (freshly fetched
    rows only; what is already on disk is left alone)."""
    ist = pd.to_datetime(df["timestamp"], unit="s") + pd.Timedelta(hours=5, minutes=30)
    stub = (df["volume"] == 0) & (df["high"] == df["low"]) & (ist.dt.hour * 60 + ist.dt.minute >= 15 * 60 + 30)
    return df[~stub]


def merge_bars(df: pd.DataFrame, sector: str) -> pd.DataFrame:
    """One row per timestamp, the later (freshly fetched) row winning; symbol always filled."""
    df = df.drop_duplicates("timestamp", keep="last").sort_values("timestamp").copy()
    df["symbol"] = sector
    return df[["symbol", "timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def main(sectors: dict[str, str] | None = None, years: int = 5, refresh: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    client = _client()
    universe = sectors or SECTOR_INDICES
    total = len(universe)
    failed = []

    for i, (sector, sec_id) in enumerate(universe.items(), 1):
        out = DATA_DIR / f"{sector}.parquet"
        if out.exists() and not refresh:
            print(f"[{i:2d}/{total}] {sector:28s} — exists, skip  (--refresh for incremental update)")
            continue

        df = fetch_one(client, sector, sec_id, years=years, refresh=refresh)
        if df is not None and not df.empty:
            df.to_parquet(out, index=False)
            start = datetime.utcfromtimestamp(int(df["timestamp"].min())).strftime("%Y-%m-%d")
            end   = datetime.utcfromtimestamp(int(df["timestamp"].max())).strftime("%Y-%m-%d")
            print(f"[{i:2d}/{total}] {sector:28s} - {len(df):6d} bars  ({start} to {end})")
        else:
            print(f"[{i:2d}/{total}] {sector:28s} — FAILED")
            failed.append(sector)

    print(f"\nDone. {total - len(failed)}/{total} sector indices saved.")
    if failed:
        print("Failed:", failed)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NSE sector index 5min OHLCV from Dhan")
    parser.add_argument("--sector", help='Single sector name (e.g. "NIFTY IT")')
    parser.add_argument("--years", type=int, default=5, help="Years of history (default 5)")
    parser.add_argument("--refresh", action="store_true", help="Incremental: only fetch new bars")
    args = parser.parse_args()

    syms = {args.sector: SECTOR_INDICES[args.sector]} if args.sector else None
    if args.sector and args.sector not in SECTOR_INDICES:
        print(f"ERROR: {args.sector!r} not in SECTOR_INDICES in instruments.py")
        sys.exit(1)
    main(sectors=syms, years=args.years, refresh=args.refresh)
