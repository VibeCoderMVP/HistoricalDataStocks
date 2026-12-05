"""Independent verification of the breadth store (read-only).

    python -m breadth_store.verify [--cells 300] [--seed 11] [--trades <enriched *_breadth.csv>]

1. Recomputes random (date, minute, group) cells with a deliberately plain pandas / sqlite path that
   shares nothing with build.py (per-stock "last row at or before the minute" lookups, membership taken
   straight from index_membership / primary_sector) and requires exact equality with the API, with and
   without an excluded stock.
2. With --trades: for every main-set trade of an atp_breadth `*_breadth.csv`, queries the store at
   the entry minute with the traded stock excluded and compares tier and N200 counts and own status.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from .api import breadth_at, days, symbol_status


def _plain_status(close: float, atp: float) -> str:
    d = close / atp - 1.0
    if abs(d) <= 0.0005:
        return "at"
    return "up" if d > 0 else "dn"


def _plain_members(group: str, day: dt.date) -> list[str]:
    im, sec = C.membership_modules()
    if group in ("N200", "N50", "NN50", "R200"):
        return sorted(im.members_on(group, day))
    return sorted(s for s in im.members_on("N200", day) if s != "TATAMTRDVR" and sec.primary_sector(s) == group)


def verify_cells(store: Path, n_cells: int, seed: int) -> bool:
    rng = np.random.default_rng(seed)
    table = days(store)
    table = table[table["stored"]]
    by_date = {r["date"]: r for r in table.to_dict("records")}
    all_dates = sorted(by_date)
    # random days, plus forced ones: off-minute stamps, weekend sessions, real-ATP days
    forced = []
    for mask in (table["off_minute_stamps"], table["session_type"] == "weekend_session",
                 table["n_minutes_real"] > 0):
        pool = list(table.loc[mask, "date"])
        if pool:
            forced += list(rng.choice(pool, size=min(4, len(pool)), replace=False))
    per_day = 6
    extra = max(n_cells // per_day - len(set(forced)), 0)
    chosen = sorted(set(forced) | set(rng.choice(all_dates, size=extra, replace=False)))
    cells = []
    for d in chosen:
        r = by_date[d]
        sources = [s for s in ("est", "real") if r[f"n_minutes_{s}"] > 0]
        groups = ["N200", "N50", "NN50", "R200"]
        _, sec = C.membership_modules()
        groups += [g for g in sec.sectors() if _plain_members(g, d)]
        for k in range(per_day):
            src = sources[k % len(sources)]
            minute = int(rng.integers(0, r[f"n_minutes_{src}"]))
            group = groups[int(rng.integers(0, len(groups)))] if k >= 2 else ("N200" if k == 0 else groups[1 + k])
            members = _plain_members(group, d)
            excl = members[int(rng.integers(0, len(members)))] if k % 2 else None
            cells.append({"date": d, "source": src, "minute": minute, "group": group, "excl": excl,
                          "members": [m for m in members if m != excl]})
    print(f"cell check: {len(cells)} cells on {len(chosen)} days "
          f"({sum(c['source'] == 'real' for c in cells)} real-source, "
          f"{sum(bool(c['excl']) for c in cells)} with an excluded stock)")

    for c in cells:
        start = dt.datetime.combine(c["date"], dt.time(9, 15)) + dt.timedelta(minutes=c["minute"])
        c["start"] = start
        c["counts"] = {"up": 0, "at": 0, "dn": 0}

    # estimated cells: one pass over the symbol files, plain pandas on the `time` column
    wanted: dict[str, list[dict]] = {}
    for c in cells:
        if c["source"] == "est":
            for s in c["members"]:
                wanted.setdefault(s, []).append(c)
    dates = {c["date"] for c in cells}
    for sym, its in sorted(wanted.items()):
        p = C.ATP_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        a = pd.read_parquet(p, columns=["time", "close", "atp_est"])
        a["wall"] = a["time"].dt.tz_localize(None)
        a = a[a["atp_est"].notna()]
        a["day"] = a["wall"].dt.date
        a = a[a["day"].isin(dates)]
        groups = {d: g.sort_values("wall") for d, g in a.groupby("day")}
        for c in its:
            g = groups.get(c["date"])
            if g is None:
                continue
            first = dt.datetime.combine(c["date"], dt.time(9, 15))
            rows = g[(g["wall"] >= first) & (g["wall"] <= c["start"])]
            if len(rows):
                last = rows.iloc[-1]
                c["counts"][_plain_status(last["close"], last["atp_est"])] += 1

    # real cells: one sqlite "latest row at or before the minute" query per member
    info_db = {name: (path, tbl) for name, path, tbl in C.REAL_DBS}
    for c in cells:
        if c["source"] != "real":
            continue
        path, tbl = info_db[by_date[c["date"]]["real_db"]]
        con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
        iso = c["date"].isoformat()
        for s in c["members"]:
            row = con.execute(
                f"SELECT close, atp FROM {tbl} WHERE symbol = ? AND candle_time >= ? AND candle_time <= ? "
                "AND atp > 0 AND close > 0 ORDER BY candle_time DESC LIMIT 1",
                (s, f"{iso}T09:15", f"{iso}T{c['start']:%H:%M}:00+05:30")).fetchone()
            if row:
                c["counts"][_plain_status(*row)] += 1
        con.close()

    bad = 0
    for c in cells:
        known = c["start"] + dt.timedelta(minutes=1)
        got = breadth_at(known, c["group"], exclude_symbol=c["excl"], source=c["source"], store=store)
        exp = (c["counts"]["up"], c["counts"]["at"], c["counts"]["dn"], sum(c["counts"].values()),
               len(c["members"]))
        have = None if got is None else (got["up"], got["at"], got["dn"], got["n_with_data"], got["members"])
        if got is not None and got["candle_start"].tz_localize(None) != c["start"]:
            have = ("wrong row", str(got["candle_start"]))
        if have != exp:
            bad += 1
            if bad <= 10:
                print(f"  MISMATCH {c['date']} {c['start']:%H:%M} {c['group']} {c['source']} excl={c['excl']}: "
                      f"store={have} plain={exp}")
    print(f"cell check: {len(cells) - bad}/{len(cells)} exact matches")
    return bad == 0


def _plain_counts(members: list[str], cutoff: pd.Timestamp, cache: dict) -> tuple[int, int, int, int]:
    """(up, at, dn, n): each member's last estimated candle of the day with 09:15 <= start <= cutoff."""
    counts = {"up": 0, "at": 0, "dn": 0}
    day = cutoff.date()
    for sym in members:
        if (sym, day) not in cache:
            p = C.ATP_DIR / f"{sym}.parquet"
            if p.exists():
                a = pd.read_parquet(p, columns=["time", "close", "atp_est"])
                a = a[(a["time"].dt.date == day) & a["atp_est"].notna()]
                cache[(sym, day)] = a.sort_values("time")
            else:
                cache[(sym, day)] = None
        a = cache[(sym, day)]
        if a is None:
            continue
        rows = a[(a["time"] >= cutoff.normalize() + pd.Timedelta("09:15:00")) & (a["time"] <= cutoff)]
        if len(rows):
            counts[_plain_status(rows.iloc[-1]["close"], rows.iloc[-1]["atp_est"])] += 1
    return counts["up"], counts["at"], counts["dn"], sum(counts.values())


def explain(bad: list[dict]) -> int:
    """A mismatch is explained by sub-minute candle stamps when the plain counts at the study's cutoff
    (entry_minute - 60 s) reproduce the CSV AND at the store's cutoff (whole minute) reproduce the store."""
    cache: dict = {}
    done = 0
    for b in bad:
        em = pd.Timestamp(b["entry_minute"]).tz_convert("Asia/Kolkata")
        ok = True
        for group, key in ((b["tier_group"], "tier"), ("N200", "n200")):
            members = [m for m in _plain_members(group, em.date()) if m != b["symbol"]]
            study = _plain_counts(members, em - pd.Timedelta(minutes=1), cache)
            grid = _plain_counts(members, em.floor("min") - pd.Timedelta(minutes=1), cache)
            csv_up, csv_n = b[f"csv_{key}"]
            ok = ok and (study[0], study[3]) == (csv_up, csv_n) and grid == b[f"store_{key}"]
        done += ok
    return done


def verify_trades(store: Path, path: Path) -> bool:
    t = pd.read_csv(path, low_memory=False)
    t = t[t["analysis_group"] == "main"].reset_index(drop=True)
    tier_group = {"Nifty50": "N50", "NiftyNext50": "NN50", "Rest200": "R200"}
    stored = {r["date"]: r for r in days(store).to_dict("records")}
    bad: list[dict] = []
    for r in t.itertuples():
        em = pd.Timestamp(r.entry_minute)
        info = stored.get(em.date())
        tier = breadth_at(em, tier_group[r.tier], exclude_symbol=r.symbol, source="est", store=store)
        n200 = breadth_at(em, "N200", exclude_symbol=r.symbol, source="est", store=store)
        own = symbol_status(em, r.symbol, source="est", store=store)
        diffs, detail = [], {}
        if tier is not None and n200 is not None:
            for key, got_, up, n in (("tier", tier, r.peers_up, r.peers_n), ("n200", n200, r.n200_up, r.n200_n)):
                detail[f"store_{key}"] = (got_["up"], got_["at"], got_["dn"], got_["n_with_data"])
                detail[f"csv_{key}"] = (int(up), int(n))
        if tier is None or n200 is None:
            diffs.append("no store row")
        else:
            for name, got, exp in (
                    ("tier_up", tier["up"], r.peers_up), ("tier_at", tier["at"], r.peers_at),
                    ("tier_dn", tier["dn"], r.peers_dn), ("tier_n", tier["n_with_data"], r.peers_n),
                    ("tier_members", tier["members"], r.tier_members), ("n200_up", n200["up"], r.n200_up),
                    ("n200_n", n200["n_with_data"], r.n200_n), ("n200_members", n200["members"], r.n200_members)):
                if got != int(exp):
                    diffs.append(name)
            if own != r.own_status:
                diffs.append("own_status")
        if diffs:
            bad.append({**detail, "tier_group": tier_group[r.tier], "symbol": r.symbol, "entry_minute": r.entry_minute, "date": em.date(),
                        "off_minute_day": bool(info and info["off_minute_stamps"]),
                        "off_minute_entry": em.second != 0, "diffs": ",".join(diffs)})
    print(f"trade check {path.name}: {len(t) - len(bad)}/{len(t)} main-set trades match exactly "
          f"({(len(t) - len(bad)) / max(len(t), 1):.4%}) on tier up/at/dn/n/members, N200 up/n/members, own status")
    if bad:
        b = pd.DataFrame(bad)
        print("  mismatches by (off-minute day, off-minute entry stamp):",
              b.groupby(["off_minute_day", "off_minute_entry"]).size().to_dict())
        print("  mismatch dates:", b["date"].astype(str).value_counts().sort_index().to_dict())
        print(b[["symbol", "entry_minute", "diffs"]].to_string(index=False))
        n_ok = explain([x for x in bad if "store_tier" in x])
        print(f"  explained by sub-minute candle stamps (study cutoff entry-60s reproduces the CSV, whole-minute "
              f"cutoff reproduces the store): {n_ok}/{len(bad)}")
        return n_ok == len(bad)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m breadth_store.verify")
    ap.add_argument("--cells", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--trades", type=Path, action="append", default=[])
    ap.add_argument("--store", type=Path, default=C.STORE_DIR)
    a = ap.parse_args()
    ok = verify_cells(a.store, a.cells, a.seed) if a.cells else True
    for p in a.trades:
        ok = verify_trades(a.store, p) and ok
    print("PASS" if ok else "DIFFERENCES FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
