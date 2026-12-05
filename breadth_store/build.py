"""Build / refresh the per-minute breadth store.

Source rows are per-stock 1-min candles: the estimated ATP store (data/atp_1min) and the real Dhan
ATP DBs (read-only). Each stock-minute becomes a status code (above / at / below its ATP) on a
09:15..15:29 grid of candle-start minutes, carried forward within the day, exactly as atp_breadth
reads "the most recent candle with time <= q on the same day". Group rows are sums of those codes
over the point-in-time members.

Grid minute M holds every candle with start <= M:00, so a candle stamped off the minute
(2021-08-04..09-17, e.g. 09:36:01) belongs to grid minute 09:37: it is never visible early.

Outputs (see HDS CLAUDE.md "Breadth Store"):
    breadth/breadth_<year>.parquet   one row per (date, atp_source, group, minute)
    stocks/stocks_<year>.parquet     one row per (date, atp_source, symbol): status byte per minute
    days.parquet                     one row per date, incl. flagged non-sessions; written LAST
A crash before days.parquet is written is healed by the next --refresh (those days are rebuilt).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import common as C

EPOCH = dt.date(1970, 1, 1)
DICT = pa.dictionary(pa.int32(), pa.string())
BREADTH_SCHEMA = pa.schema([
    ("date", pa.date32()), ("atp_source", DICT), ("preferred", pa.bool_()), ("grp", DICT),
    ("candle_start", DICT), ("known_at", DICT), ("up", pa.int16()), ("at", pa.int16()),
    ("dn", pa.int16()), ("n_with_data", pa.int16()), ("members", pa.int16()), ("sector_ok", pa.bool_()),
])
STOCK_SCHEMA = pa.schema([("date", pa.date32()), ("atp_source", DICT), ("symbol", DICT), ("codes", pa.binary())])


def day_num(d: dt.date) -> int:
    return (d - EPOCH).days


def num_day(n: int) -> dt.date:
    return EPOCH + dt.timedelta(days=int(n))


# ---------------------------------------------------------------- sources

def _read_est(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(epoch s, close, atp_est) of one symbol, in-session candles with an ATP, time order."""
    t = pq.read_table(path, columns=["timestamp", "close", "atp_est"])
    ts = t.column("timestamp").to_numpy().astype(np.int64)
    close = t.column("close").to_numpy(zero_copy_only=False).astype(float)
    atp = t.column("atp_est").to_numpy(zero_copy_only=False).astype(float)
    tod = (ts + C.IST_OFFSET_S) % 86400
    keep = np.isfinite(close) & np.isfinite(atp) & (tod >= C.OPEN_S) & (tod < C.CLOSE_S)
    ts, close, atp = ts[keep], close[keep], atp[keep]
    order = np.argsort(ts, kind="stable")
    return ts[order], close[order], atp[order]


def scan_est(files: list[Path]) -> dict[int, dict]:
    """Per day: candle count, close sum, atp sum, symbol count (the change-detection fingerprint)."""
    out: dict[int, dict] = {}
    for p in files:
        ts, close, atp = _read_est(p)
        if not len(ts):
            continue
        day = (ts + C.IST_OFFSET_S) // 86400
        off = ((ts % 60) != 0).astype(float)
        u, inv = np.unique(day, return_inverse=True)
        n = np.bincount(inv)
        sc = np.bincount(inv, weights=close)
        sa = np.bincount(inv, weights=atp)
        so = np.bincount(inv, weights=off)
        for i, d in enumerate(u.tolist()):
            r = out.setdefault(d, {"rows": 0, "sum_close": 0.0, "sum_atp": 0.0, "symbols": 0, "off": 0})
            r["rows"] += int(n[i])
            r["sum_close"] += float(sc[i])
            r["sum_atp"] += float(sa[i])
            r["off"] += int(so[i])
            r["symbols"] += 1
    return out


def _open_ro(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True, timeout=30)


_REAL_WHERE = ("atp > 0 AND close > 0 AND substr(candle_time, 12, 5) >= '09:15' "
               "AND substr(candle_time, 12, 5) < '15:30'")


def scan_real(dbs) -> dict[int, dict]:
    """Per day: fingerprint of the first DB (priority order) that has real ATP rows that day."""
    out: dict[int, dict] = {}
    for name, path, table in dbs:
        if not Path(path).exists():
            continue
        con = _open_ro(path)
        try:
            if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                continue
            q = (f"SELECT substr(candle_time, 1, 10) d, count(*), sum(close), sum(atp), count(DISTINCT symbol) "
                 f"FROM {table} WHERE {_REAL_WHERE} GROUP BY d")
            for d, n, sc, sa, ns in con.execute(q):
                k = day_num(dt.date.fromisoformat(d))
                if k not in out:
                    out[k] = {"rows": n, "sum_close": sc, "sum_atp": sa, "symbols": ns,
                              "db": name, "path": str(path), "table": table}
        finally:
            con.close()
    return out


def load_real(real: dict[int, dict], days: list[int]) -> pd.DataFrame:
    """Real rows for `days`: symbol, day (int), idx (grid minute), close, atp."""
    by_db: dict[tuple[str, str], list[str]] = {}
    for d in days:
        if d in real:
            by_db.setdefault((real[d]["path"], real[d]["table"]), []).append(num_day(d).isoformat())
    frames = []
    for (path, table), isos in by_db.items():
        con = _open_ro(path)
        try:
            marks = ",".join("?" * len(isos))
            frames.append(pd.read_sql_query(
                f"SELECT symbol, candle_time, close, atp FROM {table} WHERE {_REAL_WHERE} "
                f"AND substr(candle_time, 1, 10) IN ({marks}) ORDER BY symbol, candle_time", con, params=isos))
        finally:
            con.close()
    if not frames:
        return pd.DataFrame(columns=["symbol", "day", "idx", "close", "atp"])
    df = pd.concat(frames, ignore_index=True)
    ct = df["candle_time"]
    df["day"] = [day_num(dt.date.fromisoformat(x)) for x in ct.str[:10]]
    df["idx"] = ct.str[11:13].astype(int) * 60 + ct.str[14:16].astype(int) - C.OPEN_MIN
    return df[["symbol", "day", "idx", "close", "atp"]]


# ---------------------------------------------------------------- codes

def codes_of(close: np.ndarray, atp: np.ndarray) -> np.ndarray:
    d = close / atp - 1.0
    return np.where(d > C.BAND, C.CODE_UP, np.where(d < -C.BAND, C.CODE_DN, C.CODE_AT)).astype(np.int8)


def _place(M: np.ndarray, di: np.ndarray, sj, mi: np.ndarray, code: np.ndarray) -> None:
    """Put codes into M[day, symbol, minute]; rows are in time order, the last one per cell wins."""
    keep = mi < C.N_MIN
    di, mi, code = di[keep], mi[keep], code[keep]
    sj = np.broadcast_to(sj, keep.shape)[keep]
    if not len(di):
        return
    cell = (di.astype(np.int64) * M.shape[1] + sj) * C.N_MIN + mi
    _, first_rev = np.unique(cell[::-1], return_index=True)
    last = len(cell) - 1 - first_rev
    M[di[last], sj[last], mi[last]] = code[last]


def carry_forward(raw: np.ndarray) -> np.ndarray:
    """raw[symbol, minute] (0 = no candle) -> each minute holds the latest code at or before it."""
    pos = np.where(raw > 0, np.arange(raw.shape[1])[None, :], 0)
    np.maximum.accumulate(pos, axis=1, out=pos)
    return np.take_along_axis(raw, pos, axis=1)


def real_coverage(raw: np.ndarray, member_rows: np.ndarray, n_members: int) -> float:
    """Worst minute (09:15..15:14) share of members with a real candle in the last REAL_FRESH_MIN minutes."""
    if not n_members:
        return 0.0
    has = np.zeros((len(member_rows), C.REAL_WINDOW_MIN), dtype=np.int32)
    has[:] = raw[member_rows, :C.REAL_WINDOW_MIN] > 0
    cs = np.concatenate([np.zeros((len(member_rows), 1), dtype=np.int32), has.cumsum(axis=1)], axis=1)
    hi = np.arange(1, C.REAL_WINDOW_MIN + 1)
    lo = np.maximum(hi - C.REAL_FRESH_MIN, 0)
    fresh = (cs[:, hi] - cs[:, lo]) > 0
    return float(fresh.sum(axis=0).min() / n_members)


# ---------------------------------------------------------------- one day

class Collector:
    """Accumulates the columns of the two output tables for the days being built."""

    def __init__(self) -> None:
        self.breadth: dict[int, list[dict]] = {}
        self.stocks: dict[int, list[tuple]] = {}

    def add(self, day: dt.date, source: str, preferred: bool, raw: np.ndarray, symbols: list[str],
            col: dict[str, int]) -> int:
        """raw[symbol, 375] codes without carry-forward. Returns the number of grid minutes stored
        (up to the last candle any symbol has that day: no manufactured rows after the data ends)."""
        with_candle = np.flatnonzero(raw.any(axis=0))
        if not len(with_candle):
            return 0
        L = int(with_candle[-1]) + 1
        full = carry_forward(raw[:, :L])
        starts = [C.hhmm(i) for i in range(L)]
        knowns = [C.hhmm(i + 1) for i in range(L)]
        groups = C.groups_on(day)
        min_size = C.sector_min_size()
        for grp, members in groups.items():
            rows = np.array(sorted(col[s] for s in members if s in col), dtype=int)
            sub = full[rows]
            up = (sub == C.CODE_UP).sum(axis=0)
            at = (sub == C.CODE_AT).sum(axis=0)
            dn = (sub == C.CODE_DN).sum(axis=0)
            self.breadth.setdefault(day.year, []).append({
                "date": day, "atp_source": source, "preferred": preferred, "grp": grp, "n": L,
                "candle_start": starts, "known_at": knowns, "up": up, "at": at, "dn": dn,
                "n_with_data": up + at + dn, "members": len(members),
                "sector_ok": None if grp in C.INDEX_GROUPS else len(members) >= min_size,
            })
        for j in np.flatnonzero(full.any(axis=1)):
            self.stocks.setdefault(day.year, []).append((day, source, symbols[j], full[j].tobytes()))
        return L

    def breadth_table(self, year: int) -> pa.Table:
        blocks = self.breadth.get(year, [])
        if not blocks:
            return BREADTH_SCHEMA.empty_table()

        def rep(key):
            return [b[key] for b in blocks for _ in range(b["n"])]

        def cat(key):
            return np.concatenate([b[key] for b in blocks]).astype(np.int16)

        cols = {
            "date": rep("date"), "atp_source": rep("atp_source"), "preferred": rep("preferred"), "grp": rep("grp"),
            "candle_start": [x for b in blocks for x in b["candle_start"]],
            "known_at": [x for b in blocks for x in b["known_at"]],
            "up": cat("up"), "at": cat("at"), "dn": cat("dn"), "n_with_data": cat("n_with_data"),
            "members": np.array(rep("members"), dtype=np.int16), "sector_ok": rep("sector_ok"),
        }
        return pa.table({f.name: pa.array(cols[f.name], type=f.type) for f in BREADTH_SCHEMA},
                        schema=BREADTH_SCHEMA)

    def stock_table(self, year: int) -> pa.Table:
        rows = self.stocks.get(year, [])
        cols = list(zip(*rows)) if rows else [[], [], [], []]
        return pa.table({f.name: pa.array(list(cols[i]), type=f.type) for i, f in enumerate(STOCK_SCHEMA)},
                        schema=STOCK_SCHEMA)


# ---------------------------------------------------------------- files

def breadth_path(store: Path, year: int) -> Path:
    return store / "breadth" / f"breadth_{year}.parquet"


def stocks_path(store: Path, year: int) -> Path:
    return store / "stocks" / f"stocks_{year}.parquet"


def _write_atomic(table: pa.Table, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=9)
    os.replace(tmp, out)


def _merge(path: Path, new: pa.Table, drop_days: list[dt.date], keep_existing: bool) -> pa.Table:
    if keep_existing and path.exists():
        old = pq.read_table(path, schema=new.schema)
        old = old.filter(pc.invert(pc.is_in(old["date"], value_set=pa.array(drop_days, type=pa.date32()))))
        new = pa.concat_tables([old.cast(new.schema), new]).unify_dictionaries().combine_chunks()
    # stable sort on date keeps each day's (atp_source, group, minute) order
    order = np.argsort(new["date"].cast(pa.int32()).to_numpy(), kind="stable")
    return new.take(pa.array(order))


# ---------------------------------------------------------------- build

def read_days(store: Path) -> pd.DataFrame | None:
    p = store / "days.parquet"
    return pq.read_table(p).to_pandas() if p.exists() else None


def _same(a, b) -> bool:
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))


def _changed(old: dict, est: dict | None, real: dict | None, mfp: str) -> bool:
    for prefix, new in (("est", est), ("real", real)):
        n = new["rows"] if new else 0
        if int(old[f"{prefix}_rows"]) != n:
            return True
        if n and not (_same(old[f"{prefix}_sum_close"], new["sum_close"])
                      and _same(old[f"{prefix}_sum_atp"], new["sum_atp"])):
            return True
    return old["membership_fp"] != mfp


def build(store: Path = C.STORE_DIR, refresh: bool = False, until: dt.date | None = None,
          atp_dir: Path = C.ATP_DIR, real_dbs=C.REAL_DBS, now: dt.datetime | None = None,
          log=print) -> dict:
    """Full build, or with refresh=True only new / changed days (plus the last stored day)."""
    t0 = time.time()
    store = Path(store)
    now = now or dt.datetime.now(C.IST)
    old_days = read_days(store) if refresh else None
    meta_path = store / "meta.json"
    if refresh and old_days is not None:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["schema_version"] != C.SCHEMA_VERSION or meta["band"] != C.BAND:
            raise SystemExit("store was built with another schema version or band: run a full build")
    old = {} if old_days is None else {r["date"]: r for r in old_days.to_dict("records")}

    files = sorted(Path(atp_dir).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no ATP files in {atp_dir}")
    log(f"scanning {len(files)} estimated-ATP files and the real ATP DBs ...")
    est = scan_est(files)
    real = scan_real(real_dbs)
    im, _ = C.membership_modules()
    cov_lo, cov_hi = im.coverage()

    last_final = now.date() if now.time() >= C.FINAL_AFTER else now.date() - dt.timedelta(days=1)
    if until:
        last_final = min(last_final, until)
    all_days = sorted(d for d in set(est) | set(real) if num_day(d) <= last_final)

    todo: list[int] = []
    flagged: dict[dt.date, dict] = {}
    fps: dict[int, str] = {}
    stored_dates = [d for d, r in old.items() if r["stored"]]
    last_stored = max(stored_dates) if stored_dates else None
    for d in all_days:
        day = num_day(d)
        st = C.session_type(day)
        reason = None
        if st not in C.STORED_TYPES:
            reason = "non_session"
            if st == "weekend_unlisted":
                log(f"WARN {day}: weekend data not in trade_audit.checks.WEEKEND_SESSIONS; not stored")
        elif day < cov_lo:
            reason = "no_point_in_time_membership"
        if reason:
            flagged[day] = {"date": day, "session_type": st, "stored": False, "reason": reason}
            continue
        fps[d] = C.membership_fingerprint(day)
        o = old.get(day)
        if o is None or not o["stored"]:
            todo.append(d)
            continue
        e, r = est.get(d), real.get(d)
        # never let a pruned / missing source destroy rows already stored from it
        if any(o[f"n_minutes_{k}"] and (new["rows"] if new else 0) < o[f"{k}_rows"]
               for k, new in (("est", e), ("real", r))):
            log(f"WARN {day}: a source now has FEWER rows than the stored breadth was built from; keeping the "
                "stored day (a full build would rebuild it)")
            continue
        if day == last_stored or _changed(o, e, r, fps[d]):
            todo.append(d)
    for iso, st in C.known_non_sessions().items():
        day = dt.date.fromisoformat(iso)
        if all_days and num_day(all_days[0]) <= day <= num_day(all_days[-1]):
            flagged.setdefault(day, {"date": day, "session_type": st, "stored": False, "reason": "non_session"})
    log(f"{len(all_days)} source day(s); {len(todo)} to build")

    # raw code matrices [day, symbol, minute] for the days to build
    real_rows = load_real(real, todo)
    symbols = sorted({p.stem for p in files} | set(real_rows["symbol"]))
    col = {s: j for j, s in enumerate(symbols)}
    todo_arr = np.array(todo, dtype=np.int64)
    M_est = np.zeros((len(todo), len(symbols), C.N_MIN), dtype=np.int8)
    M_real = np.zeros_like(M_est)
    if len(todo):
        for p in files:
            ts, close, atp = _read_est(p)
            day = (ts + C.IST_OFFSET_S) // 86400
            hit = np.isin(day, todo_arr)
            if not hit.any():
                continue
            ts, close, atp, day = ts[hit], close[hit], atp[hit], day[hit]
            tod = (ts + C.IST_OFFSET_S) % 86400
            minute = (tod - C.OPEN_S + 59) // 60          # ceil: off-minute stamps never show early
            _place(M_est, np.searchsorted(todo_arr, day), col[p.stem], minute, codes_of(close, atp))
        if len(real_rows):
            real_rows = real_rows.sort_values(["day", "symbol", "idx"], kind="stable")
            _place(M_real, np.searchsorted(todo_arr, real_rows["day"].to_numpy(np.int64)),
                   real_rows["symbol"].map(col).to_numpy(np.int64), real_rows["idx"].to_numpy(np.int64),
                   codes_of(real_rows["close"].to_numpy(float), real_rows["atp"].to_numpy(float)))

    out = Collector()
    built: dict[dt.date, dict] = {}
    stamp = now.strftime("%Y-%m-%dT%H:%M:%S+05:30")
    for i, d in enumerate(todo):
        day = num_day(d)
        e, r = est.get(d), real.get(d)
        coverage, adequate = None, False
        if r:
            members = C.groups_on(day)["N200"]
            rows = np.array([col[s] for s in members if s in col], dtype=int)
            coverage = real_coverage(M_real[i], rows, len(members))
            adequate = coverage >= C.REAL_MIN_COVERAGE
        n_real = out.add(day, "real", True, M_real[i], symbols, col) if adequate else 0
        n_est = out.add(day, "est", not n_real, M_est[i], symbols, col) if e else 0
        pref = "real" if n_real else ("est" if n_est else None)
        built[day] = {
            "date": day, "session_type": C.session_type(day), "stored": pref is not None,
            "reason": None if pref else "no_adequate_source", "preferred_source": pref,
            "n_minutes_est": n_est, "n_minutes_real": n_real,
            "n_symbols_est": e["symbols"] if e else 0, "n_symbols_real": r["symbols"] if r else 0,
            "real_db": r["db"] if r else None, "real_min_coverage": coverage,
            "est_rows": e["rows"] if e else 0, "est_sum_close": e["sum_close"] if e else 0.0,
            "est_sum_atp": e["sum_atp"] if e else 0.0,
            "real_rows": r["rows"] if r else 0, "real_sum_close": r["sum_close"] if r else 0.0,
            "real_sum_atp": r["sum_atp"] if r else 0.0,
            "membership_fp": fps[d], "membership_after_last_build": day > cov_hi,
            "off_minute_stamps": bool(e and e["off"]), "built_at": stamp,
        }

    # also drop rows of any previously stored day that is now flagged as not storable
    todo_dates = [num_day(d) for d in todo] + [d for d in flagged if d in old and old[d]["stored"]]
    years = sorted({d.year for d in todo_dates})
    for y in years:
        drop = [d for d in todo_dates if d.year == y]
        _write_atomic(_merge(breadth_path(store, y), out.breadth_table(y), drop, refresh), breadth_path(store, y))
        _write_atomic(_merge(stocks_path(store, y), out.stock_table(y), drop, refresh), stocks_path(store, y))
    if not refresh:                       # a full build leaves no partition of an earlier run behind
        for sub in ("breadth", "stocks"):
            for p in (store / sub).glob("*.parquet"):
                if int(p.stem.rsplit("_", 1)[1]) not in years:
                    p.unlink()

    table = {d: r for d, r in old.items()}
    table.update(flagged)
    table.update(built)
    days_df = pd.DataFrame([table[d] for d in sorted(table)], columns=DAY_COLUMNS)
    for c in ("n_minutes_est", "n_minutes_real", "n_symbols_est", "n_symbols_real", "est_rows", "real_rows"):
        days_df[c] = days_df[c].fillna(0).astype("int64")
    for c in ("stored", "membership_after_last_build", "off_minute_stamps"):
        days_df[c] = days_df[c].fillna(False).astype(bool)
    for c in ("est_sum_close", "est_sum_atp", "real_sum_close", "real_sum_atp", "real_min_coverage"):
        days_df[c] = days_df[c].astype(float)
    _write_atomic(pa.Table.from_pandas(days_df, preserve_index=False), store / "days.parquet")
    secs = time.time() - t0
    size = sum(p.stat().st_size for p in store.rglob("*.parquet"))
    meta = {"schema_version": C.SCHEMA_VERSION, "band": C.BAND, "built_at": stamp,
            "mode": "refresh" if refresh else "full", "days_built": len(todo), "seconds": round(secs, 1),
            "bytes": size}
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    stored = days_df[days_df["stored"]]
    log(f"done: built {len(todo)} day(s) in {secs:.0f} s; store has {len(stored)} day(s) "
        f"{stored['date'].min()} .. {stored['date'].max()}, "
        f"{int((stored['preferred_source'] == 'real').sum())} preferring real ATP; {size / 1e6:.1f} MB at {store}")
    return meta


DAY_COLUMNS = [
    "date", "session_type", "stored", "reason", "preferred_source", "n_minutes_est", "n_minutes_real",
    "n_symbols_est", "n_symbols_real", "real_db", "real_min_coverage", "est_rows", "est_sum_close",
    "est_sum_atp", "real_rows", "real_sum_close", "real_sum_atp", "membership_fp",
    "membership_after_last_build", "off_minute_stamps", "built_at",
]
