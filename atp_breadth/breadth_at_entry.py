"""
breadth_at_entry.py -- own-ATP status and index-tier ATP breadth at each trade's entry minute.

Part of the shared `atp_breadth` package (HistoricalDataStocks). Works on any intraday strategy's
trade CSV with the common schema: `symbol`, `entry_minute` (tz-aware ISO, IST, start of the 1-min
candle in which the fill happened; blank = unmatched), `entry_price`, `pnl_pct` (gross %),
`source`, `book`, and optionally `tier` (Nifty50 | NiftyNext50 | Rest200 | NonMember | NA) and
`n200_member`, both computed with trading_core.index_membership when the column is missing.

Normally driven by the CLI (`python -m atp_breadth`, see cli.py); `enrich()` / `selfcheck()` can
also be called directly.

Rules (fixed before looking at outcomes, see README.md):
* "At entry" = the last COMPLETED 1-min candle before `entry_minute`: for every symbol (own and
  peers) take its most recent candle with time <= entry_minute - 1 min on the same day that has
  an `atp_est` (carry forward). A symbol with no such candle that day has no data and is not
  counted. `atp_est` belongs to the candle CLOSE (time + 1 min), i.e. at or before entry_minute.
* Status: d = close / atp_est - 1. |d| <= 0.05% -> "at", d > 0.05% -> "above", else "below".
* Pre-open candles (time < 09:15, present in 2021-23 data) are never used as the reference candle
  (own or peer). A 09:15 fill therefore has no prior candle and is excluded (excl_0915_fill). Other
  trades with no own candle before entry that day (Dhan artefact Saturdays, Muhurat sessions,
  which the ATP store skips, or a data gap) are excl_no_prior_candle_other.
* Price scale: if entry_price / the entry minute's 1-min close is outside [1/SCALE_MISMATCH,
  SCALE_MISMATCH], the 1-min series is on a different (corporate-action adjusted) scale, so the
  entry minute itself was matched on the wrong scale and is unreliable: excl_scale_mismatch
  (e.g. TECHM 2026, 1-min ~780 vs trade ~1550).
* Own status (primary) = the traded stock's own previous-candle close vs its atp_est.
  Fill status (secondary) = entry_price vs that same atp_est, only when entry_price lies within
  the entry minute's [low, high] widened by SCALE_TOL; otherwise "outside_range" (a backtest fill
  at a level the minute never traded at, e.g. after a gap through the level).
* Tier breadth = peers above / peers with data, peers = members_on(tier index, entry date) minus
  the traded stock. "at" peers count in the denominator, not the numerator.
  coverage = peers with data / tier members (excluding self). breadth_n200 is the same over all
  Nifty 200 members on that date (excluding self).
* early = entry_minute 09:16-09:29 (ATP estimate less reliable there).

Data: HistoricalDataStocks/data/atp_1min/{SYMBOL}.parquet (estimated ATP; validated vs real Dhan
ATP, sign agreement 98.15% overall, 86-95% before 09:30) and data/1min (entry-minute high/low).
"""
from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

TRADING_ROOT = Path(os.environ.get("TRADING_ROOT", "D:/Trading"))
HDS_ROOT = Path(__file__).resolve().parents[1]      # HistoricalDataStocks (this package's parent)
HDS_DATA = HDS_ROOT / "data"
ATP_DIR = HDS_DATA / "atp_1min"
ONEMIN_DIR = HDS_DATA / "1min"

BAND = 0.0005            # |close/atp - 1| <= 0.05% -> "at"
SCALE_TOL = 0.01         # entry_price may sit up to 1% outside the entry minute's [low, high]
SCALE_MISMATCH = 1.25    # entry_price / entry-minute close beyond this (either way) = other price scale
SESSION_OPEN_S = 9 * 3600 + 15 * 60   # candles before 09:15 IST (pre-open) are not reference candles
EARLY_BEFORE = "09:30"   # entry_minute < 09:30 -> early
COVERAGE_MIN = 0.80
IST_OFFSET_S = 19800
TIER_INDEX = {"Nifty50": "N50", "NiftyNext50": "NN50", "Rest200": "R200"}

NEW_COLS = [
    "own_status", "own_dist_pct", "own_prev_candle", "fill_status", "fill_dist_pct",
    "fill_scale_ok", "scale_ratio", "breadth_tier", "peers_up", "peers_at", "peers_dn", "peers_n",
    "tier_members", "coverage", "breadth_n200", "n200_up", "n200_n", "n200_members",
    "n200_coverage", "early", "analysis_group",
]


def _membership():
    sys.path.insert(0, str(TRADING_ROOT / "trading_core"))
    from trading_core import index_membership as im  # noqa: PLC0415
    return im


def status_of(d: float) -> str | None:
    if d is None or not np.isfinite(d):
        return None
    if abs(d) <= BAND:
        return "at"
    return "above" if d > 0 else "below"


def _epoch_s(s: pd.Series) -> np.ndarray:
    """ISO strings / tz-aware timestamps -> int64 epoch seconds (NaT -> -1)."""
    t = pd.to_datetime(s, format="ISO8601", utc=True)
    out = ((t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1))
    return out.fillna(-1).astype("int64").to_numpy()


def _day(epoch: np.ndarray) -> np.ndarray:
    return (epoch + IST_OFFSET_S) // 86400


REQUIRED_COLS = ["symbol", "entry_minute", "entry_price", "pnl_pct", "source", "book"]
_TZ_SUFFIX = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")


def load_trades(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=[""])
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    # entry_minute must carry a UTC offset: a naive string would be silently read as UTC and the
    # reference candle would land 5.5 h off
    em = df["entry_minute"].dropna().astype(str)
    naive = em[~em.str.strip().str.contains(_TZ_SUFFIX)]
    if len(naive):
        raise ValueError(f"{path}: entry_minute must be tz-aware ISO (e.g. 2026-11-09T10:12:00+05:30); "
                         f"{len(naive)} value(s) have no UTC offset, first: {naive.iloc[0]!r}")
    if "tier" not in df.columns:
        im = _membership()
        lo, _ = im.coverage()
        tiers = []
        for sym, em in zip(df["symbol"], df["entry_minute"]):
            if pd.isna(em):
                tiers.append("NA")
                continue
            d = pd.Timestamp(em).tz_convert("Asia/Kolkata").date()
            tiers.append("NA" if d < lo else (im.tier_on(sym, d) or "NonMember"))
        df["tier"] = tiers
    if "n200_member" not in df.columns:
        df["n200_member"] = pd.array(
            [pd.NA if t == "NA" else t != "NonMember" for t in df["tier"]], dtype="boolean")
    return df


def _load_atp(symbol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    p = ATP_DIR / f"{symbol}.parquet"
    if not p.exists():
        return None
    a = pd.read_parquet(p, columns=["timestamp", "close", "atp_est"])
    tod = (a["timestamp"].to_numpy(np.int64) + IST_OFFSET_S) % 86400
    a = a[a["atp_est"].notna() & a["close"].notna() & (tod >= SESSION_OPEN_S)]
    a = a.sort_values("timestamp")
    return (a["timestamp"].to_numpy(np.int64), a["close"].to_numpy(float),
            a["atp_est"].to_numpy(float))


def _asof(t_sym: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Index of each symbol's last candle with time <= q on q's own day; -1 if none."""
    idx = np.searchsorted(t_sym, q, side="right") - 1
    ok = idx >= 0
    same_day = np.zeros(len(q), dtype=bool)
    same_day[ok] = _day(t_sym[idx[ok]]) == _day(q[ok])
    idx[~same_day] = -1
    return idx


def build_matrix(query_epochs: np.ndarray, symbols: list[str], verbose: bool = True):
    """dist[q, s] = close/atp_est - 1 of symbol s at its as-of candle for query q (NaN = no data).
    Also returns per-symbol (close, atp, candle_epoch) lookups for own-status use."""
    q = np.asarray(query_epochs, dtype=np.int64)
    dist = np.full((len(q), len(symbols)), np.nan, dtype=np.float64)
    own = {}
    for j, sym in enumerate(symbols):
        data = _load_atp(sym)
        if data is None:
            continue
        t, c, a = data
        idx = _asof(t, q)
        ok = idx >= 0
        dist[ok, j] = c[idx[ok]] / a[idx[ok]] - 1.0
        cc = np.full(len(q), np.nan)
        aa = np.full(len(q), np.nan)
        tt = np.full(len(q), -1, dtype=np.int64)
        cc[ok], aa[ok], tt[ok] = c[idx[ok]], a[idx[ok]], t[idx[ok]]
        own[sym] = (cc, aa, tt)
        if verbose and (j + 1) % 50 == 0:
            print(f"  atp matrix: {j + 1}/{len(symbols)} symbols", flush=True)
    return dist, own


def _entry_minute_range(df: pd.DataFrame, em_epoch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1-min low/high/close of the entry-minute candle itself (for the price-scale checks)."""
    lo = np.full(len(df), np.nan)
    hi = np.full(len(df), np.nan)
    cl = np.full(len(df), np.nan)
    for sym, rows in df.groupby("symbol").indices.items():
        p = ONEMIN_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        m = pd.read_parquet(p, columns=["timestamp", "high", "low", "close"])
        m["timestamp"] = m["timestamp"].astype("int64")
        m = m.drop_duplicates("timestamp").set_index("timestamp")
        e = em_epoch[rows]
        hit = m.reindex(e)
        lo[rows] = hit["low"].to_numpy(float)
        hi[rows] = hit["high"].to_numpy(float)
        cl[rows] = hit["close"].to_numpy(float)
    return lo, hi, cl


def enrich(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    im = _membership()
    df = df.copy().reset_index(drop=True)
    em = _epoch_s(df["entry_minute"])
    matched = em > 0
    q_all = np.where(matched, em - 60, -1)

    # universe = every symbol in the ATP store (peers outside it count as "no data")
    store_syms = sorted(p.stem for p in ATP_DIR.glob("*.parquet"))
    col = {s: j for j, s in enumerate(store_syms)}
    uq, inv = np.unique(q_all[matched], return_inverse=True)
    if verbose:
        print(f"  {matched.sum()} matched trades, {len(uq)} unique query minutes, "
              f"{len(store_syms)} store symbols", flush=True)
    dist, own = build_matrix(uq, store_syms, verbose=verbose)
    qrow = np.full(len(df), -1)
    qrow[matched] = inv

    lo, hi, cl = _entry_minute_range(df[matched], em[matched])
    lo_all = np.full(len(df), np.nan)
    hi_all = np.full(len(df), np.nan)
    cl_all = np.full(len(df), np.nan)
    lo_all[matched], hi_all[matched], cl_all[matched] = lo, hi, cl

    n = len(df)
    out = {c: [None] * n for c in NEW_COLS}
    member_cache: dict = {}

    def members_cols(index: str, d, self_sym: str):
        key = (index, d)
        if key not in member_cache:
            mem = im.members_on(index, d)
            member_cache[key] = (mem, np.array([col[s] for s in mem if s in col], dtype=int))
        mem, cols = member_cache[key]
        if self_sym in col and self_sym in mem:
            cols = cols[cols != col[self_sym]]
        n_members = len(mem) - (1 if self_sym in mem else 0)
        return cols, n_members

    lo_cov, _ = im.coverage()
    entry_hhmm = (pd.to_datetime(df["entry_minute"], format="ISO8601", utc=True)
                  .dt.tz_convert("Asia/Kolkata").dt.strftime("%H:%M"))
    for i in range(n):
        sym = df.at[i, "symbol"]
        tier = df.at[i, "tier"]
        if not matched[i]:
            out["analysis_group"][i] = "excl_unmatched"
            continue
        out["early"][i] = bool(entry_hhmm.iat[i] < EARLY_BEFORE)
        r = qrow[i]
        d = pd.Timestamp(em[i], unit="s", tz="UTC").tz_convert("Asia/Kolkata").date()

        ep = float(df.at[i, "entry_price"])
        ratio = ep / cl_all[i] if np.isfinite(cl_all[i]) and cl_all[i] > 0 else np.nan
        out["scale_ratio"][i] = round(ratio, 4) if np.isfinite(ratio) else None
        scale_mismatch = bool(np.isfinite(ratio) and not (1 / SCALE_MISMATCH <= ratio <= SCALE_MISMATCH))

        # own status
        if sym in own:
            cc, aa, tt = own[sym]
            od = cc[r] / aa[r] - 1.0 if np.isfinite(aa[r]) else np.nan
            if np.isfinite(od):
                out["own_status"][i] = status_of(od)
                out["own_dist_pct"][i] = round(od * 100, 5)
                out["own_prev_candle"][i] = pd.Timestamp(tt[r], unit="s", tz="UTC").tz_convert(
                    "Asia/Kolkata").isoformat()
                in_range = (np.isfinite(lo_all[i]) and lo_all[i] * (1 - SCALE_TOL) <= ep
                            <= hi_all[i] * (1 + SCALE_TOL))
                out["fill_scale_ok"][i] = bool(in_range)
                if scale_mismatch:
                    out["fill_status"][i] = "scale_mismatch"
                elif in_range:
                    fd = ep / aa[r] - 1.0
                    out["fill_status"][i] = status_of(fd)
                    out["fill_dist_pct"][i] = round(fd * 100, 5)
                else:
                    out["fill_status"][i] = "outside_range"

        # market-wide N200 breadth (comparison); needs coverage dates
        if d >= lo_cov:
            cols, n_mem = members_cols("N200", d, sym)
            v = dist[r, cols]
            v = v[np.isfinite(v)]
            if len(v):
                out["n200_up"][i] = int((v > BAND).sum())
                out["n200_n"][i] = int(len(v))
                out["breadth_n200"][i] = round(float((v > BAND).sum() / len(v)), 6)
            out["n200_members"][i] = n_mem
            out["n200_coverage"][i] = round(len(v) / n_mem, 6) if n_mem else None

        if tier not in TIER_INDEX:
            out["analysis_group"][i] = "excl_tier_" + str(tier)
            continue
        cols, n_mem = members_cols(TIER_INDEX[tier], d, sym)
        v = dist[r, cols]
        v = v[np.isfinite(v)]
        up, dn = int((v > BAND).sum()), int((v < -BAND).sum())
        at = int(len(v) - up - dn)
        out["peers_up"][i], out["peers_dn"][i], out["peers_at"][i] = up, dn, at
        out["peers_n"][i] = int(len(v))
        out["tier_members"][i] = n_mem
        cov = len(v) / n_mem if n_mem else 0.0
        out["coverage"][i] = round(cov, 6)
        out["breadth_tier"][i] = round(up / len(v), 6) if len(v) else None

        if scale_mismatch:
            grp = "excl_scale_mismatch"
        elif out["own_status"][i] is None:
            if sym not in own:
                grp = "excl_no_own_atp_file"
            elif entry_hhmm.iat[i] == "09:15":
                grp = "excl_0915_fill"          # no completed in-session candle before entry
            else:
                grp = "excl_no_prior_candle_other"   # session absent from ATP store / data gap
        elif len(v) == 0:
            grp = "excl_no_peer_data"
        elif out["early"][i]:
            grp = "early"
        elif cov < COVERAGE_MIN:
            grp = "low_coverage"
        else:
            grp = "main"
        out["analysis_group"][i] = grp

    for c in NEW_COLS:
        df[c] = out[c]
    return df


# --------------------------------------------------------------------------------------
# Self-check: a separate, deliberately simple pandas path for a few random trades
# --------------------------------------------------------------------------------------


def _simple_status_at(symbol: str, entry_minute: pd.Timestamp) -> tuple[str | None, float | None]:
    p = ATP_DIR / f"{symbol}.parquet"
    if not p.exists():
        return None, None
    a = pd.read_parquet(p, columns=["time", "close", "atp_est"])
    day = a["time"].dt.date == entry_minute.date()
    in_session = (a["time"].dt.hour * 60 + a["time"].dt.minute) >= 9 * 60 + 15
    prev = a[day & in_session & (a["time"] <= entry_minute - pd.Timedelta(minutes=1)) & a["atp_est"].notna()]
    if prev.empty:
        return None, None
    last = prev.iloc[-1]
    d = last["close"] / last["atp_est"] - 1.0
    st = "at" if abs(d) <= BAND else ("above" if d > 0 else "below")
    return st, float(last["atp_est"])


def selfcheck(enriched: pd.DataFrame, k: int = 5, seed: int = 7) -> list[str]:
    """Recompute k random trades through `_simple_status_at` (a separate, plain-pandas path) and
    assert they equal the vectorised result. Returns the printed lines."""
    im = _membership()
    lines: list[str] = []
    pool = enriched[enriched["analysis_group"].isin(["main", "early", "low_coverage"])]
    pick = pool.sample(n=min(k, len(pool)), random_state=seed)
    for _, t in pick.iterrows():
        em = pd.Timestamp(t["entry_minute"]).tz_convert("Asia/Kolkata")
        peers = sorted(im.members_on(TIER_INDEX[t["tier"]], em.date()) - {t["symbol"]})
        up = at = dn = 0
        for p in peers:
            st, _ = _simple_status_at(p, em)
            if st == "above":
                up += 1
            elif st == "at":
                at += 1
            elif st == "below":
                dn += 1
        own_st, _ = _simple_status_at(t["symbol"], em)
        got = (int(t["peers_up"]), int(t["peers_at"]), int(t["peers_dn"]), t["own_status"])
        exp = (up, at, dn, own_st)
        lines.append(f"  selfcheck {t['symbol']:<12} {em:%Y-%m-%d %H:%M} {t['tier']:<11} "
                     f"vectorised={got} simple={exp}")
        print(lines[-1])
        assert got == exp, f"self-check mismatch for {t['symbol']} {em}: {got} != {exp}"
        n = up + at + dn
        assert abs(float(t["breadth_tier"]) - up / n) < 1e-6
    lines.append(f"  selfcheck: {len(pick)}/{len(pick)} trades match")
    print(lines[-1])
    return lines
