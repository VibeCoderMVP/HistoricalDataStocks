"""
sector.py -- optional SECTOR mode of the ATP-breadth tool (`python -m atp_breadth --group sector
--sector-map sector_primary.csv ...`). Adds, for every main-set trade of the default (tier) study, the
share of the traded stock's SECTOR peers above their ATP at the same reference minute, the relative
sector breadth R = sector breadth - N200 breadth (points), and writes SECTOR_REPORT.md with the
pre-registered within-day test. The default mode (REPORT.md, `<stem>_breadth.csv`) is not touched.

Rules (pre-registered by the owner and controller 2026-12-05, before any outcome was seen; quoted
verbatim at the top of SECTOR_REPORT.md, see RULES_MD):
* reference candle, look-ahead rule, +-0.05% "at" band, ATP source and the main-set exclusions are the
  default mode's (`breadth_at_entry`); sector mode starts from the default main set
  (`analysis_group == main`) and only adds columns;
* sector peers = same `primary_sector` (static map, today's classification) AND Nifty 200 member on
  the entry date (trading_core.index_membership, point in time) AND data at the reference minute,
  excluding the traded stock; breadth_sector = peers above / peers with data ("at" peers in the
  denominator only);
* sector_not_ok sectors (fewer than 6 stocks) get no sector breadth; fewer than 5 peers with data =
  thin_sector; sector coverage (peers with data / PIT sector members) < 80% = low_sector_coverage;
  all three are reported separately;
* primary test: day-demeaned pnl (pnl_pct minus the mean pnl_pct of the set's main-set trades of the
  same day), days with trades on both sides only, R >= 0 vs R < 0, day-cluster bootstrap CI.

Columns written to `<stem>_sector.csv` (key columns of the default enriched CSV plus): primary_sector,
sector_ok, sec_up / sec_at / sec_dn / sec_n (peers with data), sec_members (PIT N200 members of the
sector in the map, excluding self), n200_unclassified (PIT N200 members on the date that are not in
the sector map: former members, no sector and no ATP data), sec_coverage, breadth_sector, rel_sector_pts
(R), sector_group (sector_main | thin_sector | low_sector_coverage | sector_not_ok |
excl_sector_unmapped | excl_no_n200 | not_main).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import breadth_at_entry as bae
from . import report as R
from . import sector_map as _sector_map

SECTOR_MIN_PEERS = 5
SECTOR_COV_MIN = 0.80
MATERIAL = 0.05          # abs(diff) >= 0.05% per trade, about one round-trip cost
N_SEEDS = 40             # bootstrap-seed stability (>= 20 required)
N_INFLUENCE = 3          # few-days influence check: drop the 3 most influential days
R_BANDS = ["< -20", "-20..-5", "-5..+5", "+5..+20", "> +20"]
KEEP = ["symbol", "entry_minute", "entry_price", "pnl_pct", "source", "book", "tier", "analysis_group",
        "own_status", "breadth_tier", "breadth_n200", "n200_up", "n200_n", "n200_coverage"]
SECTOR_COLS = ["primary_sector", "sector_ok", "sec_up", "sec_at", "sec_dn", "sec_n", "sec_members",
               "n200_unclassified", "sec_coverage", "breadth_sector", "rel_sector_pts", "sector_group"]

RULES_MD = """## Pre-registered rules (verbatim, fixed by the owner and controller before any outcome was seen)

1. Reference candle, look-ahead rule, the ±0.05% "at" band, ATP source, early/09:15/coverage/scale exclusions: all exactly as in the existing tool.
2. Sector peers:
   - same primary_sector;
   - N200 member on the entry date, point in time via trading_core.index_membership;
   - has data at the reference minute;
   - excluding the traded stock.
   - sector_breadth = peers above / peers with data.
   - Require >= 5 peers with data; otherwise the trade is reported separately as "thin sector".
   - Sector coverage = peers with data / PIT sector members in the universe. Report it; trades below 80% are reported separately.
3. Primary measure: RELATIVE sector breadth R = sector_breadth - N200 breadth at the same reference minute (in points).
   - Secondary measure: raw sector_breadth.
4. PRIMARY TEST (within-day):
   - Within each book, compute day-demeaned pnl: pnl_pct minus the mean pnl_pct of that book's main-set trades on the same day.
   - Use only days that have trades on both sides.
   - Compare R >= 0 vs R < 0 on day-demeaned pnl.
   - Day-clustered bootstrap 95% CI (resample days).
   Also report the raw (not demeaned) R >= 0 vs R < 0 comparison and raw sector_breadth >= 50% vs < 50%, both for information.
5. Fixed R bands for the descriptive tables: < -20, -20..-5, -5..+5, +5..+20, > +20 points. Show mean pnl, mean day-demeaned pnl, PF and n per band.
6. Candidate rule:
   - Books with forward data (DCVWAP, HAE13-5, DCSEP-25, DCSEP-30): the backtest within-day difference has the same sign in >= 2/3 of years; the forward within-day difference has the same sign and its CI excludes 0; it survives dropping |pnl| > 8% trades; AND |difference| >= 0.05% per trade (material).
   - Backtest-only books (PDC, ORB v3 all, ORB v3 filtered, InsideCandle):
     - discovery = 2021-07-12..2024-12-31, holdout = 2025-01-01..2026-08-07;
     - discovery sign consistent in >= 2/3 of discovery years;
     - holdout same sign with CI excluding 0;
     - survives the |pnl| > 8% drop;
     - material (>= 0.05%).
   - Report how many comparisons were run and the expected number of chance passes.
   - Report the bootstrap-seed stability of any pass (run at least 20 seeds).
   - Run a few-days influence check on any pass (drop the 3 most influential days).
7. Descriptive extras: per-sector table of n, own-above share, and mean within-day difference; Spearman of sector breadth vs N200 breadth (expected well below 0.93).
8. No threshold optimisation, no new bands, no sector cherry-picking. A per-sector result is descriptive only.
"""

IMPL_MD = f"""## How the rules are implemented

* **Start set.** Sector mode starts from the default study's main set (`analysis_group == main`: entries 09:30
  on, tier coverage >= 80%, Nifty 200 members, no 09:15 / scale-mismatch / no-prior-candle trades). The
  enriched `<stem>_breadth.csv` of the previous round is reused when present (checked row by row against the
  input), so the main set is identical to the previous round.
* **Sector map.** `HistoricalDataStocks/sector_primary.csv`, one `primary_sector` per stock (NSE Industry
  level; Financial Services split into Banks / Other Financials). **The map is static: today's
  (2026-12-05) classification is applied to 2021-2026**; a stock that changed sector is not handled. It
  holds today's 200 HDS symbols only, so former Nifty 200 members are unclassified (they also have no ATP
  data); `n200_unclassified` counts them per trade and section 1 shows them by year. Sector coverage is
  therefore peers with data / PIT N200 members of the sector *that the map classifies*: a former member of
  the sector is not in the denominator, and early-year coverage reads higher than the true sector share.
* **Order of the separate sets:** sector_not_ok (sector has < 6 stocks; no breadth computed), then
  thin_sector (< {SECTOR_MIN_PEERS} peers with data), then low_sector_coverage (< {SECTOR_COV_MIN:.0%}).
  The rest is the sector main set.
* **R** = 100 x (sector peers above / sector peers with data - N200 peers above / N200 peers with data),
  both at the same reference candle, both excluding the traded stock; the N200 side is the default
  study's `n200_up / n200_n`. R >= 0 and the band edges are evaluated in exact integer arithmetic. Bands:
  `< -20` | `-20..-5` = [-20, -5) | `-5..+5` = [-5, +5] | `+5..+20` = (+5, +20] | `> +20`.
* **Day-demeaned pnl** = pnl_pct minus the mean pnl_pct of all main-set trades (default `analysis_group ==
  main`, sector exclusions included) of the same set on the same day. Only sector-main trades on days with at
  least one R >= 0 and one R < 0 sector-main trade enter the test. Difference = mean demeaned pnl (R >= 0)
  minus mean demeaned pnl (R < 0), trades pooled. A robustness line demeans over the sector-main trades
  only (information, not used for the verdict).
* **Year test:** years where both groups have >= {R.MIN_YEAR_N} trades (as in the default tool); same sign as
  the overall backtest/discovery difference in >= 2/3 of them.
* **Bootstrap:** {R.N_BOOT} day resamples, the tool's seed {R.SEED}; seed stability = {N_SEEDS} further seeds.
* **|pnl| > 8% run:** those trades are dropped from the main set, day means recomputed, the whole rule re-run.
* **Material** (as in the previous round's summary): abs(difference) >= {MATERIAL}% per trade in the
  backtest/discovery set AND the confirmation set (forward primary or holdout), in both runs.
* **Influence check:** leave-one-day-out on the confirmation set; the {N_INFLUENCE} days whose removal moves
  the difference most toward zero are dropped together and the difference and CI recomputed.
* pnl_pct is gross (no costs). ATP is the estimate `atp_est` (sign agreement with real Dhan ATP 98.15%
  overall, 96.7% at 09:30-09:59).
"""


# --------------------------------------------------------------------------------------
# enrichment
# --------------------------------------------------------------------------------------


def load_sector_map(path: Path | str | None, restrict: Path | str | None = None):
    """Sector map object (see sector_map.py): "trading_core" (default, point-in-time) or a legacy CSV path."""
    return _sector_map.load_sector_map(path, restrict)


def check_aligned(inp: pd.DataFrame, enr: pd.DataFrame, name: str) -> None:
    """The reused enriched CSV must be the same trades in the same order as the input."""
    if len(inp) != len(enr):
        raise SystemExit(f"{name}: enriched CSV has {len(enr)} rows, input {len(inp)}; re-run the default mode")
    for c in ["symbol", "entry_minute", "source", "book"]:
        a, b = (x[c].fillna("").astype(str).to_numpy() for x in (inp, enr))
        if not (a == b).all():
            raise SystemExit(f"{name}: column {c} differs between input and enriched CSV; re-run the default mode")
    if not np.allclose(inp["pnl_pct"].to_numpy(float), enr["pnl_pct"].to_numpy(float), equal_nan=True):
        raise SystemExit(f"{name}: pnl_pct differs between input and enriched CSV; re-run the default mode")


def enrich_sector(df: pd.DataFrame, smap, verbose: bool = True) -> pd.DataFrame:
    """df = default-enriched trades. Returns KEEP columns + SECTOR_COLS (sector columns only on main rows)."""
    im = bae._membership()
    out = df[KEEP].copy().reset_index(drop=True)
    n = len(out)
    cols = {c: [None] * n for c in SECTOR_COLS}
    main = (out["analysis_group"] == "main").to_numpy()
    em = bae._epoch_s(out["entry_minute"])
    q = np.where(main, em - 60, -1)
    store_syms = sorted(p.stem for p in bae.ATP_DIR.glob("*.parquet"))
    col = {s: j for j, s in enumerate(store_syms)}
    uq, inv = np.unique(q[main], return_inverse=True)
    if verbose:
        print(f"  sector: {main.sum()} main-set trades, {len(uq)} unique reference minutes", flush=True)
    dist, _ = bae.build_matrix(uq, store_syms, verbose=verbose) if len(uq) else (np.zeros((0, 0)), {})
    qrow = np.full(n, -1)
    qrow[main] = inv
    mem_cache: dict = {}

    def sector_members(d, sector):
        key = (d, sector)
        if key not in mem_cache:
            n200 = im.members_on("N200", d)
            mem_cache[key] = (smap.members(n200, sector, d), smap.unclassified(n200, d))
        return mem_cache[key]

    for i in np.flatnonzero(~main):
        cols["sector_group"][i] = "not_main"
    for i in np.flatnonzero(main):
        sym = out.at[i, "symbol"]
        sector = smap.sector(sym)
        if sector is None:
            cols["sector_group"][i] = "excl_sector_unmapped"
            continue
        d = pd.Timestamp(em[i], unit="s", tz="UTC").tz_convert("Asia/Kolkata").date()
        ok = smap.ok(sector, sym, d)           # trading_core map: point in time on the entry date
        cols["primary_sector"][i], cols["sector_ok"][i] = sector, ok
        if not ok:
            cols["sector_group"][i] = "sector_not_ok"
            continue
        mem, uncl = sector_members(d, sector)
        peers = mem - {sym}
        cidx = np.array([col[s] for s in peers if s in col], dtype=int)
        v = dist[qrow[i], cidx]
        v = v[np.isfinite(v)]
        up, dn = int((v > bae.BAND).sum()), int((v < -bae.BAND).sum())
        nn = int(len(v))
        cols["sec_up"][i], cols["sec_dn"][i], cols["sec_at"][i], cols["sec_n"][i] = up, dn, nn - up - dn, nn
        cols["sec_members"][i] = len(peers)
        cols["n200_unclassified"][i] = uncl
        cov = nn / len(peers) if peers else 0.0
        cols["sec_coverage"][i] = round(cov, 6)
        cols["breadth_sector"][i] = round(up / nn, 6) if nn else None
        n2u, n2n = out.at[i, "n200_up"], out.at[i, "n200_n"]
        if nn and pd.notna(n2n) and n2n > 0:
            cols["rel_sector_pts"][i] = round(100.0 * (up / nn - float(n2u) / float(n2n)), 6)
        if pd.isna(n2n) or n2n <= 0:
            grp = "excl_no_n200"
        elif nn < SECTOR_MIN_PEERS:
            grp = "thin_sector"
        elif cov < SECTOR_COV_MIN:
            grp = "low_sector_coverage"
        else:
            grp = "sector_main"
        cols["sector_group"][i] = grp
    for c in SECTOR_COLS:
        out[c] = cols[c]
    return out


# --------------------------------------------------------------------------------------
# self-check: independent recompute (csv-module map, plain pandas per symbol, no matrix)
# --------------------------------------------------------------------------------------


def selfcheck_sector(sec: pd.DataFrame, map_path: Path | str, k: int = 5, seed: int = 7, smap=None) -> list[str]:
    im = bae._membership()
    if smap is None or smap.kind == "csv":      # legacy CSV: independent csv-module read
        with open(map_path, newline="", encoding="utf-8") as fh:
            smap_d = {r["symbol"]: (r["primary_sector"], r["sector_ok"] == "True") for r in csv.DictReader(fh)}

        def sector_of(s):
            return smap_d.get(s, ("",))[0]
    else:
        sector_of = smap.sector
    pool = sec[sec["sector_group"].isin(["sector_main", "thin_sector", "low_sector_coverage"])]
    pick = pool.sample(n=min(k, len(pool)), random_state=seed)
    cache: dict[str, pd.DataFrame | None] = {}

    def status(sym: str, em: pd.Timestamp):
        if sym not in cache:
            p = bae.ATP_DIR / f"{sym}.parquet"
            cache[sym] = pd.read_parquet(p, columns=["time", "close", "atp_est"]) if p.exists() else None
        a = cache[sym]
        if a is None:
            return None
        session_open = em.normalize() + pd.Timedelta(hours=9, minutes=15)   # same day, 09:15 on
        sel = (a["time"] >= session_open) & (a["time"] < em) & a["atp_est"].notna()
        prev = a[sel]
        if prev.empty:
            return None
        last = prev.iloc[-1]
        d = last["close"] / last["atp_est"] - 1.0
        return "at" if abs(d) <= bae.BAND else ("above" if d > 0 else "below")

    lines = []
    for _, t in pick.iterrows():
        em = pd.Timestamp(t["entry_minute"]).tz_convert("Asia/Kolkata")
        n200 = im.members_on("N200", em.date())
        sector = sector_of(t["symbol"])
        peers = sorted(s for s in n200 if sector_of(s) == sector and s != t["symbol"])
        st = [status(p, em) for p in peers]
        up, at, dn = st.count("above"), st.count("at"), st.count("below")
        nn = up + at + dn
        n2 = [status(p, em) for p in sorted(n200 - {t["symbol"]})]
        n2u, n2n = n2.count("above"), len(n2) - n2.count(None)
        r_exp = 100.0 * (up / nn - n2u / n2n)
        got = (sector, int(t["sec_up"]), int(t["sec_at"]), int(t["sec_dn"]), int(t["sec_members"]),
               int(t["n200_up"]), int(t["n200_n"]))
        exp = (t["primary_sector"], up, at, dn, len(peers), n2u, n2n)
        lines.append(f"  sector selfcheck {t['symbol']:<12} {em:%Y-%m-%d %H:%M} {sector:<30} "
                     f"vectorised={got[1:]} simple={exp[1:]} R={float(t['rel_sector_pts']):+.2f}/{r_exp:+.2f}")
        print(lines[-1], flush=True)
        assert got == exp, f"sector self-check mismatch for {t['symbol']} {em}: {got} != {exp}"
        assert abs(float(t["breadth_sector"]) - up / nn) < 1e-6
        assert abs(float(t["rel_sector_pts"]) - r_exp) < 1e-4
    lines.append(f"  sector selfcheck: {len(pick)}/{len(pick)} trades match (sector peers, N200 peers, breadth, R)")
    print(lines[-1])
    return lines


# --------------------------------------------------------------------------------------
# report helpers
# --------------------------------------------------------------------------------------


def _ratio_cmp(df: pd.DataFrame, k: float) -> np.ndarray:
    """sign of (R - k) in exact integers: R = 100*(a/b - c/d); returns -1/0/+1 (0 where R undefined)."""
    a, b = df["sec_up"].to_numpy(float), df["sec_n"].to_numpy(float)
    c, d = df["n200_up"].to_numpy(float), df["n200_n"].to_numpy(float)
    lhs = 100 * (a * d - c * b)          # exact in float64 for these magnitudes (all integers < 2^53)
    rhs = k * b * d
    return np.sign(lhs - rhs)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    em = pd.to_datetime(df["entry_minute"], format="ISO8601", utc=True).dt.tz_convert("Asia/Kolkata")
    df["date"] = em.dt.date.astype(str)
    df["year"] = em.dt.year.astype("Int64")
    sm = (df["sector_group"] == "sector_main").to_numpy()
    r_ge0 = np.where(sm, _ratio_cmp(df, 0) >= 0, False)
    df["r_side"] = np.where(sm, np.where(r_ge0, "R>=0", "R<0"), None)
    lo20, lo5, hi5, hi20 = (_ratio_cmp(df, k) for k in (-20, -5, 5, 20))
    bands = np.select([lo20 < 0, lo5 < 0, hi5 <= 0, hi20 <= 0], R_BANDS[:4], R_BANDS[4])
    df["r_band"] = np.where(sm, bands, None)
    up, nn = df["sec_up"].to_numpy(float), df["sec_n"].to_numpy(float)
    df["sec_hi"] = np.where(sm, np.where(2 * up >= nn, ">=50%", "<50%"), None)
    return df


def demean(main: pd.DataFrame) -> pd.Series:
    """pnl_pct minus the mean pnl_pct of the set's main-set trades on the same day."""
    return main["pnl_pct"] - main.groupby("date")["pnl_pct"].transform("mean")


def test_frame(main: pd.DataFrame, trim: bool = False, own_demean: bool = False) -> pd.DataFrame:
    """Sector-main trades on days with both sides, `dm` = day-demeaned pnl (column pnl_pct kept)."""
    m = main[main["pnl_pct"].abs() <= R.TRIM_PNL] if trim else main
    m = m.assign(dm=demean(m))
    t = m[m["sector_group"] == "sector_main"].copy()
    if own_demean:
        t["dm"] = demean(t)
    g = t.groupby("date")["r_side"].agg(lambda x: (x == "R>=0").any() and (x == "R<0").any())
    return t[t["date"].map(g).astype(bool)]


def _boot_frame(t: pd.DataFrame, col: str) -> pd.DataFrame:
    return pd.DataFrame({"date": t["date"].to_numpy(), "pnl_pct": t[col].to_numpy(float)})


def diff_ci(t: pd.DataFrame, col: str, ma: np.ndarray, mb: np.ndarray, seed: int = R.SEED):
    a, b = t.loc[ma, col], t.loc[mb, col]
    d = a.mean() - b.mean() if len(a) and len(b) else np.nan
    if len(a) < 5 or len(b) < 5:
        return d, (np.nan, np.nan), len(a), len(b)
    ci = R.DayBoot(_boot_frame(t, col), seed=seed).diff(np.asarray(ma), np.asarray(mb))
    return d, ci, len(a), len(b)


def _excl0(ci) -> bool:
    return bool(np.isfinite(ci[0]) and (ci[0] > 0 or ci[1] < 0))


def within_day(main: pd.DataFrame, trim: bool = False, own_demean: bool = False, boot: bool = True) -> dict:
    t = test_frame(main, trim, own_demean)
    ma, mb = (t["r_side"] == "R>=0").to_numpy(), (t["r_side"] == "R<0").to_numpy()
    if boot:
        d, ci, na, nb = diff_ci(t, "dm", ma, mb)
    else:
        a, b = t.loc[ma, "dm"], t.loc[mb, "dm"]
        d, ci, na, nb = (a.mean() - b.mean() if len(a) and len(b) else np.nan), (np.nan, np.nan), len(a), len(b)
    return {"t": t, "d": d, "ci": ci, "na": na, "nb": nb, "days": int(t["date"].nunique())}


def year_test(t: pd.DataFrame, d_all: float) -> tuple[int, int, list[str]]:
    same = elig = 0
    yrs = []
    for y, x in t.groupby("year"):
        a, b = x.loc[x["r_side"] == "R>=0", "dm"], x.loc[x["r_side"] == "R<0", "dm"]
        if len(a) >= R.MIN_YEAR_N and len(b) >= R.MIN_YEAR_N:
            dy = a.mean() - b.mean()
            elig += 1
            same += int(np.sign(dy) == np.sign(d_all))
            yrs.append(f"{y}:{dy:+.4f} ({len(a)}/{len(b)})")
        else:
            yrs.append(f"{y}:n<{R.MIN_YEAR_N} ({len(a)}/{len(b)})")
    return same, elig, yrs


def period_diffs(t: pd.DataFrame, period: str) -> list[str]:
    out = []
    for k, x in t.groupby(R._period_key(t, period)):
        a, b = x.loc[x["r_side"] == "R>=0", "dm"], x.loc[x["r_side"] == "R<0", "dm"]
        k = k if period != "month" else k
        out.append(f"{k}:{a.mean() - b.mean():+.3f} ({len(a)}/{len(b)})" if len(a) and len(b) else f"{k}:-")
    return out


def run_rule(first_main: pd.DataFrame, conf_main: pd.DataFrame, trim: bool) -> dict:
    f = within_day(first_main, trim, boot=False)
    c = within_day(conf_main, trim)
    same, elig, yrs = year_test(f["t"], f["d"])
    first_ok = elig > 0 and same >= math.ceil(2 * elig / 3)
    sign_ok = bool(np.isfinite(c["d"]) and np.isfinite(f["d"]) and np.sign(c["d"]) == np.sign(f["d"]))
    ci_ok = _excl0(c["ci"]) and sign_ok
    material = bool(np.isfinite(f["d"]) and np.isfinite(c["d"]) and abs(f["d"]) >= MATERIAL
                    and abs(c["d"]) >= MATERIAL)
    if first_ok and sign_ok and ci_ok:
        v = "PASS"
    elif first_ok and sign_ok:
        v = "unconfirmed (direction consistent, confirmation CI includes 0)"
    elif not first_ok:
        v = "FAIL: first-period difference not sign-stable across years"
    else:
        v = "FAIL: confirmation sign opposite to first period"
    return {"first": f, "conf": c, "same": same, "elig": elig, "yrs": yrs, "first_ok": first_ok,
            "sign_ok": sign_ok, "ci_ok": ci_ok, "material": material, "verdict": v}


def combine(full: dict, trim: dict) -> str:
    if full["verdict"] == "PASS" and trim["verdict"] == "PASS":
        if full["material"] and trim["material"]:
            return "CANDIDATE"
        return "not material (passes statistically, abs(diff) < 0.05% per trade)"
    if full["verdict"] == "PASS":
        return "not robust: passes on all trades, fails without abs(pnl) > 8% trades"
    if trim["verdict"] == "PASS":
        return "not robust: passes only without abs(pnl) > 8% trades"
    return full["verdict"]


def seed_stability(t: pd.DataFrame, n: int = N_SEEDS) -> dict:
    ma, mb = (t["r_side"] == "R>=0").to_numpy(), (t["r_side"] == "R<0").to_numpy()
    if ma.sum() < 5 or mb.sum() < 5:
        return {"n": 0}
    bf = _boot_frame(t, "dm")
    cis = [R.DayBoot(bf, seed=R.SEED + k).diff(ma, mb) for k in range(1, n + 1)]
    lo, hi = np.array([c[0] for c in cis]), np.array([c[1] for c in cis])
    excl = np.array([_excl0(c) for c in cis])
    return {"n": n, "lo_min": float(lo.min()), "lo_max": float(lo.max()), "hi_min": float(hi.min()),
            "hi_max": float(hi.max()), "excl_share": float(excl.mean())}


def influence(t: pd.DataFrame, d_full: float) -> dict:
    """Drop the N_INFLUENCE days whose leave-one-out removal moves the difference most toward zero."""
    if not np.isfinite(d_full) or t["date"].nunique() <= N_INFLUENCE + 2:
        return {}
    a = (t["r_side"] == "R>=0")
    g = pd.DataFrame({"sa": t["dm"].where(a, 0.0), "na": a.astype(float),
                      "sb": t["dm"].where(~a, 0.0), "nb": (~a).astype(float), "date": t["date"]}).groupby("date").sum()
    SA, NA, SB, NB = g.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = (SA - g["sa"]) / (NA - g["na"]) - (SB - g["sb"]) / (NB - g["nb"])
    drop = (np.sign(d_full) * loo).sort_values().index[:N_INFLUENCE].tolist()
    t2 = t[~t["date"].isin(drop)]
    ma, mb = (t2["r_side"] == "R>=0").to_numpy(), (t2["r_side"] == "R<0").to_numpy()
    d, ci, na, nb = diff_ci(t2, "dm", ma, mb)
    return {"dropped": drop, "d": float(d), "ci": [float(ci[0]), float(ci[1])], "na": na, "nb": nb,
            "excl0": _excl0(ci) and np.sign(d) == np.sign(d_full)}


def _f(x, nd=3):
    return R.fmt(float(x), nd) if x is not None and np.isfinite(x) else "-"


def _ci(ci):
    return f"[{_f(ci[0])}, {_f(ci[1])}]"


def spearman_within_share(x: pd.DataFrame, col: str) -> float:
    """Share of the column's variance that is within-day (1 = all same-day variation)."""
    v = x[col].astype(float)
    if len(v) < 3 or v.var(ddof=0) == 0:
        return np.nan
    w = v - v.groupby(x["date"]).transform("mean")
    return float((w ** 2).mean() / v.var(ddof=0))


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------


def load_sector_csvs(paths: list[Path]) -> dict[str, pd.DataFrame]:
    parts: dict[str, list[pd.DataFrame]] = {}
    for p in paths:
        df = pd.read_csv(p, low_memory=False, keep_default_na=False, na_values=[""])
        for src, x in df.groupby("source", sort=False):
            parts.setdefault(str(src), []).append(x)
    return {k: add_derived(pd.concat(v, ignore_index=True) if len(v) > 1 else v[0].reset_index(drop=True))
            for k, v in parts.items()}


TC_MAP_BULLET = """* **Sector map.** `trading_core.sectors` (the shared, point-in-time-aware map; NSE Industry level, Financial
  Services split into Banks / Other Financials). It classifies every Nifty 200 ever-member since 2021-09-01,
  so former members are in the sector's membership and in the coverage denominator (they have no ATP data
  here, so they lower coverage instead of vanishing); `n200_unclassified` should be 0. **The label is
  static: today's NSE classification is applied to 2021-2026**; a stock that changed sector is not handled.
  `sector_ok` is evaluated per trade on its entry date: the sector has >= 6 PIT N200 members that day, so
  it can differ between years.
"""


def impl_md(smap=None) -> str:
    """IMPL_MD, with the trading_core variant of the sector-map bullet (legacy CSV runs keep the old text)."""
    if smap is None or getattr(smap, "legacy_text", True):
        return IMPL_MD
    i, j = IMPL_MD.index("* **Sector map.**"), IMPL_MD.index("* **Order of the separate sets:**")
    return IMPL_MD[:i] + TC_MAP_BULLET + IMPL_MD[j:]


def unclassified_note(smap=None) -> str:
    if smap is None or getattr(smap, "legacy_text", True):
        return ("that are not in the static map, i.e. former members, never in the denominator")
    return "that the trading_core map does not classify (expected none)"


def build_sector_report(paths: list[Path], out_md: Path, label: str, map_path: Path | str,
                        bt_source="backtest", fw_source="forward", bt_book=None, fw_book=None,
                        fw2_book=None, holdout_start=None, holdout_end=None,
                        notes: Path | None = None, notes_end: Path | None = None, smap=None) -> dict:
    d = load_sector_csvs(paths)
    cfg = R.configure(d, label, bt_source, fw_source, bt_book, fw_book, fw2_book)
    full = {n: d[src][d[src]["book"] == b].copy() for n, src, b in cfg.groups}
    mains = {n: x[x["analysis_group"] == "main"].copy() for n, x in full.items()}
    holdout = bool(holdout_start)
    if holdout:
        if cfg.bt is None:
            raise SystemExit("holdout test needs a backtest set")
        hs = R.holdout_split(mains[cfg.bt], holdout_start, holdout_end)
        first_name, conf_name = "BT discovery", "BT holdout"
        desc = dict(hs)
        desc.update({n: x for n, x in mains.items() if n != cfg.bt})
        period, mode = "quarter", "holdout"
    else:
        first_name, conf_name = cfg.bt, cfg.fw
        desc = dict(mains)
        period, mode = "month", "forward"
    can_test = first_name is not None and conf_name is not None
    res: dict = {"label": label, "mode": mode, "first": first_name, "conf": conf_name,
                 "map": str(map_path), "sets": {}}

    P = []
    names = " | ".join(f"{n} = {src}/{b}" for n, src, b in cfg.groups)
    P.append(f"""# {label}: sector ATP breadth at entry (relative to N200)

Built {pd.Timestamp.now():%Y-%m-%d %H:%M} by `atp_breadth.sector` (`python -m atp_breadth --group sector`) from
{", ".join(f"`{Path(p).name}`" for p in paths)}; sector map `{Path(map_path).name}`. Descriptive study; no live
filter is proposed. Companion of `REPORT.md` (the default tier-breadth study of the same trades).

Sets: {names}. Test sets: first period = {first_name or 'none'}, confirmation = {conf_name or 'none'}
({'pre-registered discovery / holdout split' if holdout else 'backtest -> forward primary set'}).
{'' if holdout else f'Secondary forward set (information only): {cfg.fw2 or "none"}.'}
""")
    P.append(RULES_MD.strip())
    P.append(impl_md(smap).strip())
    if notes:
        P.append(Path(notes).read_text(encoding="utf-8").strip())

    # 1. funnel ---------------------------------------------------------------------------
    order = ["sector_not_ok", "excl_sector_unmapped", "excl_no_n200", "thin_sector", "low_sector_coverage",
             "sector_main"]
    rows = []
    funnel = {}
    for n, x in list(full.items()) + ([(k, v) for k, v in desc.items() if k.startswith("BT disc")
                                       or k.startswith("BT hold")] if holdout else []):
        m = x[x["analysis_group"] == "main"]
        vc = m["sector_group"].value_counts()
        r = [n, len(x), len(m)] + [int(vc.get(k, 0)) for k in order]
        funnel[n] = dict(zip(["total", "main"] + order, r[1:]))
        rows.append(r)
    res["funnel"] = funnel
    sec1 = "## 1. Exclusion funnel\n\nStarts from the default study's main set (`REPORT.md` section 1 has the earlier steps).\n\n"
    sec1 += R.md_table(rows, ["set", "total trades", "main set (default)"] + order)
    nok = []
    for n, x in desc.items():
        m = x[x["sector_group"] == "sector_not_ok"]
        if len(m):
            nok.append(f"{n}: " + ", ".join(f"{k} {v}" for k, v in m["primary_sector"].value_counts().items()))
    if nok:
        sec1 += "\n\nsector_not_ok trades by sector: " + "; ".join(nok)
    covsets = [(k, v) for k, v in desc.items() if k in (first_name, conf_name)]
    rows = []
    for n, x in covsets:
        m = x[x["sector_group"].isin(["sector_main", "thin_sector", "low_sector_coverage"])]
        for y, g in m.groupby("year"):
            rows.append([n, y, len(g), _f(g["sec_coverage"].median(), 2),
                         f"{(g['sec_coverage'] < SECTOR_COV_MIN).mean() * 100:.0f}%",
                         _f(g["sec_n"].median(), 0), f"{(g['sec_n'] < SECTOR_MIN_PEERS).mean() * 100:.0f}%",
                         _f(g["n200_unclassified"].median(), 0), _f(g["n200_coverage"].median(), 2)])
    sec1 += ("\n\nSector coverage by year (trades with a sector_ok sector; coverage = peers with data / PIT N200 "
             "members of the sector that the map classifies; `unclassified` = PIT N200 members on the entry date "
             + unclassified_note(smap) + "):\n\n"
             + R.md_table(rows, ["set", "year", "n", "median sector coverage", "coverage < 80%",
                                 "median peers with data", "peers < 5", "median unclassified N200 members",
                                 "median N200 coverage"]))
    P.append(sec1)

    # 2. descriptive ----------------------------------------------------------------------
    rows = []
    res["sets"] = {}
    for n, x in desc.items():
        s = x[x["sector_group"] == "sector_main"]
        if not len(s):
            rows.append([n, 0] + ["-"] * 9)
            continue
        rv = s["rel_sector_pts"].astype(float)
        rho = R.spearman(s["breadth_sector"], s["breadth_n200"])
        rho_t = R.spearman(s["breadth_tier"], s["breadth_n200"])
        ws = spearman_within_share(s, "breadth_sector")
        wt = spearman_within_share(s, "breadth_tier")
        wn = spearman_within_share(s, "breadth_n200")
        res["sets"][n] = {"n_sector_main": int(len(s)), "spearman_sector_n200": rho, "spearman_tier_n200": rho_t,
                          "mean_pnl": float(s["pnl_pct"].mean()), "share_r_ge0": float((s["r_side"] == "R>=0").mean()),
                          "within_day_var_sector": ws, "within_day_var_tier": wt}
        rows.append([n, len(s), _f(rho), _f(rho_t), _f(rv.mean(), 1), _f(rv.std(), 1),
                     f"{_f(rv.quantile(0.1), 1)} / {_f(rv.median(), 1)} / {_f(rv.quantile(0.9), 1)}",
                     f"{(s['r_side'] == 'R>=0').mean() * 100:.0f}%",
                     _f(ws, 2), _f(wt, 2), _f(wn, 2)])
    P.append("## 2. Sector breadth vs N200 breadth (sector main set)\n\n"
             + R.md_table(rows, ["set", "n", "Spearman sector vs N200", "Spearman tier vs N200 (same trades)",
                                 "R mean (pts)", "R sd", "R p10 / p50 / p90", "R >= 0",
                                 "within-day share of variance: sector breadth", "tier breadth", "N200 breadth"])
             + "\n\n`within-day share of variance` = mean squared deviation from the same day's mean over the "
               "total variance, across trades of the set (1 = all variation is between trades of the same day, "
               "0 = none). It measures how much same-day information the measure can carry; days with one trade "
               "contribute 0.")

    # 3. primary test ---------------------------------------------------------------------
    if can_test:
        f_main, c_main = desc[first_name], desc[conf_name]
        full_r = run_rule(f_main, c_main, trim=False)
        trim_r = run_rule(f_main, c_main, trim=True)
        verdict = combine(full_r, trim_r)
        # first-period CI for information
        fci = within_day(f_main)
        own = {k: within_day(v, own_demean=True) for k, v in [(first_name, f_main), (conf_name, c_main)]}
        seeds = seed_stability(full_r["conf"]["t"])
        infl = influence(full_r["conf"]["t"], full_r["conf"]["d"])
        rows = []
        for lab, rr in [("all trades", full_r), (f"excl. abs(pnl) > {R.TRIM_PNL:g}%", trim_r)]:
            f, c = rr["first"], rr["conf"]
            rows.append([lab, f"{_f(f['d'], 4)} ({f['na']}/{f['nb']}; {f['days']} days)",
                         f"{rr['same']}/{rr['elig']}", " ".join(rr["yrs"]),
                         f"{_f(c['d'], 4)} ({c['na']}/{c['nb']}; {c['days']} days)", _ci(c["ci"]),
                         " ".join(period_diffs(c["t"], period)), "yes" if rr["material"] else "no", rr["verdict"]])
        fl = "backtest" if not holdout else "discovery"
        cl = "forward" if not holdout else "holdout"
        sec3 = f"""## 3. Primary test: within-day, R >= 0 vs R < 0 (day-demeaned pnl)

First period = {first_name}, confirmation = {conf_name}. Difference = mean day-demeaned pnl_pct of R >= 0 trades
minus that of R < 0 trades, on days with both sides. {fl.capitalize()} 95% CI (information): {_ci(fci['ci'])}.

""" + R.md_table(rows, ["run", f"{fl} diff (nA/nB; days)", f"{fl} years same sign", f"{fl} per-year diff (nA/nB)",
                        f"{cl} diff (nA/nB; days)", f"{cl} 95% CI", f"{cl} diff by {period} (nA/nB)",
                        "material (>= 0.05 both sets)", "rule result"])
        sec3 += f"\n\n**Verdict: {verdict}.**\n\n"
        sec3 += (f"Robustness (information, not used for the verdict): demeaning over sector-main trades only gives "
                 f"{first_name} {_f(own[first_name]['d'], 4)} ({own[first_name]['days']} days), "
                 f"{conf_name} {_f(own[conf_name]['d'], 4)} {_ci(own[conf_name]['ci'])}.\n\n")
        if seeds.get("n"):
            sec3 += (f"Bootstrap-seed stability ({seeds['n']} further seeds, {cl} CI, all-trades run): lower bound "
                     f"{_f(seeds['lo_min'])}..{_f(seeds['lo_max'])}, upper bound {_f(seeds['hi_min'])}.."
                     f"{_f(seeds['hi_max'])}; CI excludes 0 in {seeds['excl_share'] * 100:.0f}% of seeds.\n\n")
        if infl:
            sec3 += (f"Few-days influence check ({cl}, all-trades run): dropping the {N_INFLUENCE} most influential days "
                     f"({', '.join(infl['dropped'])}) gives {_f(infl['d'], 4)} {_ci(infl['ci'])} "
                     f"({infl['na']}/{infl['nb']}).")
        P.append(sec3)
        res["test"] = {
            "verdict": verdict, "first_d": full_r["first"]["d"], "first_ci": list(fci["ci"]),
            "first_n": [full_r["first"]["na"], full_r["first"]["nb"]], "first_days": full_r["first"]["days"],
            "years_same": full_r["same"], "years_elig": full_r["elig"], "years": full_r["yrs"],
            "conf_d": full_r["conf"]["d"], "conf_ci": list(full_r["conf"]["ci"]),
            "conf_n": [full_r["conf"]["na"], full_r["conf"]["nb"]], "conf_days": full_r["conf"]["days"],
            "trim_first_d": trim_r["first"]["d"], "trim_conf_d": trim_r["conf"]["d"],
            "trim_conf_ci": list(trim_r["conf"]["ci"]), "trim_years_same": trim_r["same"],
            "trim_years_elig": trim_r["elig"], "full_verdict": full_r["verdict"], "trim_verdict": trim_r["verdict"],
            "material": full_r["material"] and trim_r["material"],
            "own_demean_first_d": own[first_name]["d"], "own_demean_conf_d": own[conf_name]["d"],
            "own_demean_conf_ci": list(own[conf_name]["ci"]), "seeds": seeds, "influence": infl,
            "n_trim_dropped_conf": int((c_main["pnl_pct"].abs() > R.TRIM_PNL).sum()),
            "n_trim_dropped_first": int((f_main["pnl_pct"].abs() > R.TRIM_PNL).sum()),
        }
        if not holdout and cfg.fw2:
            w2 = within_day(desc[cfg.fw2])
            P.append(f"Secondary forward set {cfg.fw2} (information only): {_f(w2['d'], 4)} {_ci(w2['ci'])} "
                     f"({w2['na']}/{w2['nb']}; {w2['days']} days).")
            res["test"]["fw2"] = {"d": w2["d"], "ci": list(w2["ci"]), "n": [w2["na"], w2["nb"]]}
    else:
        P.append("## 3. Primary test\n\nNot run: it needs a first-period and a confirmation set.")

    # 4. information-only raw comparisons -------------------------------------------------
    rows = []
    info = {}
    for n in [k for k in (first_name, conf_name) if k] + ([cfg.fw2] if (not holdout and cfg.fw2) else []):
        s = desc[n][desc[n]["sector_group"] == "sector_main"]
        for lab, col, a_, b_ in [("raw R >= 0 vs R < 0", "r_side", "R>=0", "R<0"),
                                 ("raw sector breadth >= 50% vs < 50%", "sec_hi", ">=50%", "<50%")]:
            ma, mb = (s[col] == a_).to_numpy(), (s[col] == b_).to_numpy()
            dd, ci, na, nb = diff_ci(s, "pnl_pct", ma, mb)
            pa, pb = R.pf(s.loc[ma, "pnl_pct"].to_numpy()), R.pf(s.loc[mb, "pnl_pct"].to_numpy())
            rows.append([n, lab, f"{_f(dd, 4)} ({na}/{nb})", _ci(ci), f"{_f(pa, 2)} vs {_f(pb, 2)}"])
            info[f"{n}|{lab}"] = {"d": dd, "ci": list(ci), "n": [na, nb]}
    res["info"] = info
    P.append("## 4. Information only: raw (not demeaned) comparisons, all days (sector main set)\n\n"
             + R.md_table(rows, ["set", "comparison (A vs B)", "diff mean pnl % (nA/nB)", "95% CI (day-cluster)",
                                 "PF A vs B"])
             + "\n\nThe raw comparisons mix the between-day effect (the previous round's finding: on up days every "
               "trade does better) with any same-day effect; they are not candidate tests.")

    # 5. R bands --------------------------------------------------------------------------
    rows = []
    for n, x in desc.items():
        xm = x.assign(dm=demean(x))
        s = xm[xm["sector_group"] == "sector_main"]
        for b in R_BANDS:
            g = s[s["r_band"] == b]
            st = R.stats(g["pnl_pct"])
            rows.append([n, b, st["n"], _f(st["mean"]), _f(g["dm"].mean() if len(g) else np.nan),
                         _f(st["pf"], 2), _f(st["win"], 1)])
    P.append("## 5. Outcome by fixed R band (sector main set, all days)\n\n"
             + R.md_table(rows, ["set", "R band (pts)", "n", "mean pnl %", "mean day-demeaned pnl %", "PF", "win %"]))

    # 6. per sector -----------------------------------------------------------------------
    rows = []
    for n in [k for k in (first_name, conf_name) if k]:
        x = desc[n]
        s = x[x["sector_group"] == "sector_main"]
        t = test_frame(x)
        for sec, g in s.groupby("primary_sector"):
            tg = t[t["primary_sector"] == sec]
            a, b = tg.loc[tg["r_side"] == "R>=0", "dm"], tg.loc[tg["r_side"] == "R<0", "dm"]
            rows.append([n, sec, len(g), f"{(g['own_status'] == 'above').mean() * 100:.0f}%",
                         _f(g["rel_sector_pts"].astype(float).mean(), 1), _f(g["pnl_pct"].mean()),
                         f"{_f(a.mean() - b.mean() if len(a) and len(b) else np.nan)} ({len(a)}/{len(b)})"])
    P.append("## 6. Per sector (descriptive only; no sector is selected)\n\n"
             + R.md_table(rows, ["set", "primary_sector", "n", "own above ATP", "mean R (pts)", "mean pnl %",
                                 "within-day diff R>=0 vs R<0 (nA/nB on both-sided days)"]))

    # 7. reported separately --------------------------------------------------------------
    rows = []
    for n, x in desc.items():
        for g in ["sector_not_ok", "thin_sector", "low_sector_coverage", "excl_sector_unmapped", "excl_no_n200"]:
            st = R.stats(x.loc[x["sector_group"] == g, "pnl_pct"])
            if st["n"]:
                rows.append([n, g, st["n"], _f(st["mean"]), _f(st["pf"], 2), _f(st["win"], 1)])
    P.append("## 7. Reported separately (outcome only)\n\n"
             + (R.md_table(rows, ["set", "group", "n", "mean pnl %", "PF", "win %"]) if rows else "None."))
    if notes_end:
        P.append(Path(notes_end).read_text(encoding="utf-8").strip())
    Path(out_md).write_text("\n\n".join(P) + "\n", encoding="utf-8")
    js = Path(out_md).with_name("sector_result.json")
    js.write_text(json.dumps(res, indent=1, default=_json_default), encoding="utf-8")
    print(f"wrote {out_md} and {js.name}")
    if "test" in res:
        print(f"verdict: {res['test']['verdict']}")
    return res


def _json_default(o):
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


# --------------------------------------------------------------------------------------
# driver (called from cli.py)
# --------------------------------------------------------------------------------------


def run(a) -> None:
    spec = a.sector_map or _sector_map.TRADING_CORE      # default: the shared trading_core map
    smap = load_sector_map(spec, getattr(a, "sector_restrict", None))
    print(f"sector map: {spec}" + (f" restricted to {a.sector_restrict}" if getattr(a, "sector_restrict", None) else ""))
    stems = [p.stem for p in a.trades]
    outs = [a.out / f"{s}_sector.csv" for s in stems]
    if not a.report_only:
        sc: list[str] = []
        for src, stem, dst in zip(a.trades, stems, outs):
            t0 = pd.Timestamp.now()
            inp = bae.load_trades(src)
            prev = a.out / f"{stem}_breadth.csv"
            if prev.exists():
                enr = pd.read_csv(prev, low_memory=False, keep_default_na=False, na_values=[""])
                check_aligned(inp, enr, prev.name)
                print(f"{src}: {len(inp)} trades; reusing {prev.name} (aligned)")
            else:
                print(f"{src}: {len(inp)} trades; no {prev.name}, running the default enrichment in memory")
                enr = bae.enrich(inp)
            res = enrich_sector(enr, smap)
            res.to_csv(dst, index=False)
            print(res["sector_group"].value_counts().to_string())
            print(f"wrote {dst} ({(pd.Timestamp.now() - t0).total_seconds():.0f}s)")
            if a.selfcheck:
                sc.append(f"{dst.name}:")
                sc += selfcheck_sector(res, spec, a.selfcheck, smap=smap)
        if sc:
            (a.out / "SECTOR_SELFCHECK.txt").write_text("\n".join(sc) + "\n", encoding="utf-8")
    build_sector_report(outs, a.out / "SECTOR_REPORT.md", a.label, spec, a.bt_source, a.fw_source,
                        a.bt_book, a.fw_book, a.fw2_book, a.holdout_start, a.holdout_end,
                        notes=a.notes, notes_end=a.notes_end, smap=smap)
