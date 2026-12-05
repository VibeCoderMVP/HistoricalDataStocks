"""`python -m breadth_store --check`: invariants of the stored tables and freshness vs the sources."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import common as C
from .build import Collector, breadth_path, day_num, read_days, scan_real, stocks_path


def check(store: Path = C.STORE_DIR, reaggregate_days: int = 5) -> int:
    store = Path(store)
    fails: list[str] = []
    warns: list[str] = []
    days = read_days(store)
    if days is None:
        print(f"FAIL no store at {store}")
        return 1
    stored = days[days["stored"]]
    info = {r["date"]: r for r in stored.to_dict("records")}
    rng = np.random.default_rng(1)
    sample = set(rng.choice(list(info), size=min(reaggregate_days, len(info)), replace=False))
    sample.add(max(info))
    seen: set = set()
    rows_total = 0
    for year in sorted({d.year for d in info}):
        df = pq.read_table(breadth_path(store, year)).to_pandas()
        rows_total += len(df)
        for c in ("atp_source", "grp", "candle_start", "known_at"):
            df[c] = df[c].astype(str)
        if not (df["up"] + df["at"] + df["dn"] == df["n_with_data"]).all():
            fails.append(f"{year}: up+at+dn != n_with_data")
        if not (df["n_with_data"] <= df["members"]).all():
            fails.append(f"{year}: n_with_data > members")
        if df.duplicated(["date", "atp_source", "grp", "candle_start"]).any():
            fails.append(f"{year}: duplicate (date, atp_source, group, minute) rows")
        pref = df[df["preferred"]]
        if pref.duplicated(["date", "grp", "candle_start"]).any():
            fails.append(f"{year}: two preferred sources for one minute")
        if (pref.groupby("date")["atp_source"].nunique() > 1).any():
            fails.append(f"{year}: sources mixed within a day")
        for (d, s), g in df.groupby(["date", "atp_source"]):
            r = info.get(d)
            if r is None:
                fails.append(f"{d}: rows in the store but not in days.parquet")
                continue
            seen.add(d)
            n = r[f"n_minutes_{s}"]
            if not (g.groupby("grp").size() == n).all():
                fails.append(f"{d} {s}: a group does not have {n} minutes")
        # re-aggregate some days from the per-stock codes: both tables must agree
        stocks = pq.read_table(stocks_path(store, year)).to_pandas()
        for d in sorted(x for x in sample if x.year == year):
            for s, g in df[df["date"] == d].groupby("atp_source"):
                part = stocks[(stocks["date"] == d) & (stocks["atp_source"].astype(str) == s)]
                symbols = [str(x) for x in part["symbol"]]
                raw = np.vstack([np.frombuffer(b, dtype=np.int8) for b in part["codes"]])
                full = np.zeros((len(symbols), C.N_MIN), dtype=np.int8)
                full[:, :raw.shape[1]] = raw
                out = Collector()
                out.add(d, s, True, full, symbols, {x: j for j, x in enumerate(symbols)})
                again = out.breadth_table(year).to_pandas()
                for c in ("grp", "candle_start"):
                    again[c] = again[c].astype(str)
                keys = ["grp", "candle_start"]
                m = g.merge(again, on=keys, suffixes=("", "_re"))
                cols = ("up", "at", "dn", "n_with_data", "members")
                if len(m) != len(g) or any((m[c] != m[f"{c}_re"]).any() for c in cols):
                    fails.append(f"{d} {s}: aggregates do not match the per-stock codes "
                                 "(membership changed since the build? run --refresh)")
    for d in sorted(set(info) - seen):
        fails.append(f"{d}: marked stored but has no breadth rows")
    stale = [d for d, r in info.items() if r["membership_fp"] != C.membership_fingerprint(d)]
    if stale:
        warns.append(f"{len(stale)} day(s) built with an older membership/sector map ({min(stale)} .. "
                     f"{max(stale)}): run --refresh")
    last = max(info)
    atp_last = _last_day_in(C.ATP_DIR)
    if atp_last and atp_last > day_num(last):
        warns.append(f"estimated ATP store is newer than the breadth store (last stored {last}): run --refresh")
    real_new = [k for k in scan_real(C.REAL_DBS) if k > day_num(last)]
    if real_new:
        warns.append(f"{len(real_new)} real-ATP day(s) after {last}: run --refresh")
    after = int(stored["membership_after_last_build"].sum())
    if after:
        warns.append(f"{after} day(s) use the latest known membership (after the last index_membership build)")
    flagged = days[~days["stored"]]
    size = sum(p.stat().st_size for p in store.rglob("*.parquet"))
    print(f"store {store}: {len(stored)} sessions {min(info)} .. {last}, {rows_total:,} breadth rows, "
          f"{size / 1e6:.1f} MB")
    print(f"  preferred source: {stored['preferred_source'].value_counts().to_dict()}; "
          f"days with real rows: {int((stored['n_minutes_real'] > 0).sum())}")
    print(f"  session types stored: {stored['session_type'].value_counts().to_dict()}")
    print(f"  not stored: {flagged.groupby(['reason', 'session_type']).size().to_dict()}")
    for w in warns:
        print("WARN", w)
    for f in fails[:20]:
        print("FAIL", f)
    print("FAIL" if fails else "PASS", f"({len(fails)} failure(s), {len(warns)} warning(s))")
    return 1 if fails else 0


def _last_day_in(atp_dir: Path) -> int | None:
    """Latest IST day number in a few large, liquid symbols' ATP files (cheap freshness probe)."""
    best = None
    for sym in ("RELIANCE", "HDFCBANK", "INFY"):
        p = Path(atp_dir) / f"{sym}.parquet"
        if p.exists():
            ts = pq.read_table(p, columns=["timestamp"]).column("timestamp").to_numpy()
            d = int((ts.max() + C.IST_OFFSET_S) // 86400)
            best = d if best is None else max(best, d)
    return best
