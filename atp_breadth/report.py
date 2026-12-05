"""
report.py -- REPORT.md for an ATP-breadth study, from the enriched trade CSVs written by
breadth_at_entry.py (one `<stem>_breadth.csv` per input trade CSV). Part of the shared
`atp_breadth` package; driven by the CLI (`python -m atp_breadth`, see cli.py).

All rules below were fixed before any outcome was looked at (owner's brief, 2026-12-05):
descriptive tables only, fixed breadth bands, no threshold search. A pattern is a "candidate"
only if (1) the backtest difference has the same sign overall and in at least 2/3 of the years
where both groups have >= 30 trades, (2) the forward primary set shows the same sign, and (3) its
95% day-cluster bootstrap CI of the difference excludes 0. Sign agreement without (3) is reported
as "unconfirmed (direction consistent)". Nothing here is a live filter.

Sets come from the `source` and `book` columns: the primary backtest set is one (backtest source,
book) pair, the primary forward set one (forward source, book) pair, a secondary forward set is
shown for information only. Nothing is specific to one strategy; strategy-specific commentary is
supplied with --notes / --notes-end.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ["0-20", "20-40", "40-60", "60-80", "80-100"]
N_BOOT = 2000
SEED = 20261205
MIN_YEAR_N = 30
TRIM_PNL = 8.0   # standard sensitivity run: drop trades with abs(pnl_pct) > 8%
TIERS = ["Nifty50", "NiftyNext50", "Rest200"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def band(x: pd.Series) -> pd.Series:
    idx = np.digitize(x.to_numpy(float), [0.2, 0.4, 0.6, 0.8])
    out = pd.Series([BANDS[i] for i in idx], index=x.index)
    return out.where(x.notna())


def spearman(a: pd.Series, b: pd.Series) -> float:
    ok = a.notna() & b.notna()
    return float(a[ok].rank().corr(b[ok].rank())) if ok.sum() > 2 else np.nan


def pf(p: np.ndarray) -> float:
    pos, neg = p[p > 0].sum(), -p[p < 0].sum()
    return float(pos / neg) if neg > 0 else float("inf")


def stats(p: pd.Series) -> dict:
    a = p.to_numpy(float)
    if len(a) == 0:
        return {"n": 0, "win": np.nan, "mean": np.nan, "pf": np.nan}
    return {"n": len(a), "win": (a > 0).mean() * 100, "mean": a.mean(), "pf": pf(a)}


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and (math.isnan(x))):
        return "-"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def md_table(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


class DayBoot:
    """Day-cluster bootstrap: resample trading days with replacement (trades on one day share the
    same market tape, so they are not independent)."""

    def __init__(self, df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED):
        self.df = df
        days = df["date"].to_numpy()
        self.uniq, self.code = np.unique(days, return_inverse=True)
        d = len(self.uniq)
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(d, np.full(d, 1.0 / d), size=n_boot).astype(float)

    def _sums(self, mask: np.ndarray):
        d = len(self.uniq)
        p = self.df["pnl_pct"].to_numpy(float)[mask]
        c = self.code[mask]
        s = np.bincount(c, weights=p, minlength=d)
        n = np.bincount(c, minlength=d).astype(float)
        pos = np.bincount(c, weights=np.clip(p, 0, None), minlength=d)
        neg = np.bincount(c, weights=np.clip(-p, 0, None), minlength=d)
        return self.W @ s, self.W @ n, self.W @ pos, self.W @ neg

    def cell(self, mask: np.ndarray) -> dict:
        s, n, pos, neg = self._sums(mask)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = s / n
            pfs = pos / neg
        mean, pfs = mean[np.isfinite(mean)], pfs[np.isfinite(pfs)]
        q = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)  # noqa: E731
        return {"mean_ci": q(mean), "pf_ci": q(pfs)}

    def diff(self, mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
        sa, na, _, _ = self._sums(mask_a)
        sb, nb, _, _ = self._sums(mask_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd = sa / na - sb / nb
        dd = dd[np.isfinite(dd)]
        return (np.percentile(dd, 2.5), np.percentile(dd, 97.5)) if len(dd) else (np.nan, np.nan)

    def stratified_diff(self, strata: pd.Series, mask_a: np.ndarray, mask_b: np.ndarray):
        """Precision-weighted (nA*nB/(nA+nB)) average over strata of (mean A - mean B)."""
        num = np.zeros(self.W.shape[0])
        den = np.zeros(self.W.shape[0])
        for s in strata.dropna().unique():
            m = (strata == s).to_numpy()
            sa, na, _, _ = self._sums(mask_a & m)
            sb, nb, _, _ = self._sums(mask_b & m)
            with np.errstate(divide="ignore", invalid="ignore"):
                dd = sa / na - sb / nb
            with np.errstate(divide="ignore", invalid="ignore"):
                w = na * nb / (na + nb)
            ok = np.isfinite(dd) & np.isfinite(w)
            num[ok] += (dd * w)[ok]
            den[ok] += w[ok]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = num / den
        r = r[np.isfinite(r)]
        return (np.percentile(r, 2.5), np.percentile(r, 97.5)) if len(r) else (np.nan, np.nan)


def stratified_point(df: pd.DataFrame, strata: pd.Series, ma: pd.Series, mb: pd.Series) -> float:
    num = den = 0.0
    for s in strata.dropna().unique():
        m = strata == s
        a, b = df.loc[ma & m, "pnl_pct"], df.loc[mb & m, "pnl_pct"]
        if len(a) and len(b):
            w = len(a) * len(b) / (len(a) + len(b))
            num += (a.mean() - b.mean()) * w
            den += w
    return num / den if den else np.nan


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------


@dataclass
class Cfg:
    """Which (source, book) pairs play which role. Names are the set labels used in the tables."""
    label: str
    bt_source: str = "backtest"
    fw_source: str = "forward"
    groups: list = field(default_factory=list)   # [(set name, source, book)] in report order
    bt: str | None = None                        # primary backtest set name
    fw: str | None = None                        # primary forward set name
    fw2: str | None = None                       # secondary forward set name (information only)
    fw_names: list = field(default_factory=list)  # every forward-role set (these get bootstraps)


def _short(book: str) -> str:
    return book[: -len("_intraday")] if book.endswith("_intraday") else book


def load(paths: list[Path | str]) -> dict[str, pd.DataFrame]:
    """Read enriched CSVs and split by the `source` column (rows of one source from several CSVs
    are concatenated in the order given)."""
    parts: dict[str, list[pd.DataFrame]] = {}
    for p in paths:
        df = pd.read_csv(p, low_memory=False, keep_default_na=False, na_values=[""])
        for src, x in df.groupby("source", sort=False):
            parts.setdefault(str(src), []).append(x)
    out = {}
    for name, xs in parts.items():
        df = pd.concat(xs, ignore_index=True) if len(xs) > 1 else xs[0].reset_index(drop=True)
        em = pd.to_datetime(df["entry_minute"], format="ISO8601", utc=True).dt.tz_convert("Asia/Kolkata")
        df["date"] = em.dt.date.astype(str)
        df["year"] = em.dt.year.astype("Int64")
        df["tier_band"] = band(df["breadth_tier"])
        df["n200_band"] = band(df["breadth_n200"])
        df["tier_hi"] = np.where(df["breadth_tier"].isna(), None,
                                 np.where(df["breadth_tier"] >= 0.5, ">=50%", "<50%"))
        df["n200_hi"] = np.where(df["breadth_n200"].isna(), None,
                                 np.where(df["breadth_n200"] >= 0.5, ">=50%", "<50%"))
        out[name] = df
    return out


def configure(d: dict[str, pd.DataFrame], label: str, bt_source: str = "backtest",
              fw_source: str = "forward", bt_book: str | None = None, fw_book: str | None = None,
              fw2_book: str | None = None) -> Cfg:
    """Decide the sets. Default primary = the book with most trades in that source."""
    cfg = Cfg(label=label, bt_source=bt_source, fw_source=fw_source)

    def books(src):
        return d[src]["book"].value_counts().sort_index().sort_values(ascending=False, kind="stable") \
            if src in d else pd.Series(dtype=int)

    def pick(src, want):
        b = books(src)
        if want is not None:
            if want not in b.index:
                raise SystemExit(f"book {want!r} not found in source {src!r} (has {list(b.index)})")
            return want
        return b.index[0] if len(b) else None

    bt_b, fw_b = pick(bt_source, bt_book), pick(fw_source, fw_book)
    fw_rest = [b for b in books(fw_source).index if b != fw_b]
    fw2_b = pick(fw_source, fw2_book) if fw2_book else (fw_rest[0] if fw_rest else None)
    order = []
    if bt_b is not None:
        order.append((f"BT {_short(bt_b)}", bt_source, bt_b))
    if fw_b is not None:
        order.append((f"FW {_short(fw_b)}", fw_source, fw_b))
    order += [(f"FW {_short(b)}", fw_source, b) for b in fw_rest]
    order += [(f"BT {_short(b)}", bt_source, b) for b in books(bt_source).index if b != bt_b]
    for src in d:
        if src not in (bt_source, fw_source):
            order += [(f"{src} {_short(b)}", src, b) for b in books(src).index]
    names = [n for n, _, _ in order]
    if len(set(names)) != len(names):      # two books shorten to the same label: use the full book
        order = [(n if names.count(n) == 1 else f"{n.split(' ')[0]} {b}", src, b) for n, src, b in order]
    cfg.groups = order
    by = {(src, b): n for n, src, b in order}
    cfg.bt = by.get((bt_source, bt_b))
    cfg.fw = by.get((fw_source, fw_b))
    cfg.fw2 = by.get((fw_source, fw2_b)) if fw2_b else None
    cfg.fw_names = [n for n, src, _ in order if src == fw_source]
    return cfg


def sets(d: dict[str, pd.DataFrame], cfg: Cfg) -> dict[str, pd.DataFrame]:
    out = {}
    for name, src, book in cfg.groups:
        df = d[src]
        out[name] = df[(df["analysis_group"] == "main") & (df["book"] == book)].copy()
    return out


# --------------------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------------------


def funnel(d: dict[str, pd.DataFrame], cfg: Cfg) -> str:
    order = ["total", "excl_unmatched", "excl_tier_NA", "excl_tier_NonMember", "excl_scale_mismatch",
             "excl_no_own_atp_file", "excl_0915_fill", "excl_no_prior_candle_other", "excl_no_peer_data",
             "early", "low_coverage", "main"]
    rows = []
    for _, src, book in cfg.groups:
        x = d[src][d[src]["book"] == book]
        vc = x["analysis_group"].value_counts()
        r = [f"{src} {book}", len(x)] + [int(vc.get(k, 0)) for k in order[1:]]
        rows.append(r)
    txt = md_table(rows, ["set"] + order)
    off = []
    for name, df in d.items():
        sm = df[df["analysis_group"] == "excl_scale_mismatch"]
        mm = df[df["analysis_group"] == "main"]
        orr = mm[mm["fill_status"] == "outside_range"]
        off.append(f"{name}: excl_scale_mismatch {len(sm)} "
                   f"({', '.join(f'{k} {v}' for k, v in sm['symbol'].value_counts().items()) or 'none'}); "
                   f"main trades whose fill price is outside the entry minute's range (fill_status NA): "
                   f"{len(orr)}")
        o = df[df["analysis_group"] == "excl_no_prior_candle_other"]
        if len(o):
            dates = pd.Series(o["date"]).value_counts()
            off.append(f"{name}: excl_no_prior_candle_other by date: "
                       + ", ".join(f"{k} {v}" for k, v in dates.items()))
    if cfg.bt is None:
        return txt + "\n\n" + "\n".join(f"* {o}" for o in off)
    bsrc, bbook = next((src, book) for n, src, book in cfg.groups if n == cfg.bt)
    bt = d[bsrc][d[bsrc]["book"] == bbook]
    x = bt[bt["analysis_group"].isin(["main", "low_coverage"])]
    cov = x.groupby(["tier", "year"])["coverage"].median().unstack()
    low = x.assign(lc=x["analysis_group"] == "low_coverage").groupby(["tier", "year"])["lc"].mean().unstack()
    rows = [[t] + [f"{cov.loc[t, y]:.2f} / {low.loc[t, y] * 100:.0f}%" for y in cov.columns]
            for t in cov.index]
    covtxt = ("Backtest tier coverage by year (median peers-with-data / tier members, and share of "
              "trades with coverage < 80%). The ATP store holds only today's 200 HDS symbols, so past "
              "members that have since left the Nifty 200 have no data:\n\n"
              + md_table(rows, ["tier"] + [str(y) for y in cov.columns]))
    m = bt[bt["analysis_group"] == "main"]
    ncov = m.groupby("year")["n200_coverage"].agg(["median", lambda v: (v < 0.8).mean()])
    covtxt += ("\n\nBacktest N200 coverage in the main set, by year (median, and share of trades with N200 "
               "coverage < 80%). The main-set filter checks tier coverage only, so the N200 comparison "
               "breadth in 2021-23 rests on roughly three quarters of the index:\n\n"
               + md_table([[y, f"{r['median']:.2f}", f"{r.iloc[1] * 100:.0f}%"] for y, r in ncov.iterrows()],
                          ["year", "median N200 coverage", "< 80%"]))
    return txt + "\n\n" + "\n".join(f"* {o}" for o in off) + "\n\n" + covtxt


def mix_table(s: dict[str, pd.DataFrame], col: str, cats: list[str]) -> str:
    rows = []
    for name, df in s.items():
        for tier in ["all"] + TIERS:
            x = df if tier == "all" else df[df["tier"] == tier]
            vc = x[col].value_counts()
            n = len(x)
            rows.append([name, tier, n] + [f"{vc.get(c, 0) / n * 100:.1f}%" if n else "-" for c in cats])
    return md_table(rows, ["set", "tier", "n"] + cats)


def breadth_dist(s: dict[str, pd.DataFrame]) -> str:
    rows = []
    for name, df in s.items():
        for tier in ["all"] + TIERS:
            x = df if tier == "all" else df[df["tier"] == tier]
            b = x["breadth_tier"] * 100
            vc = x["tier_band"].value_counts()
            rows.append([name, tier, len(x), fmt(b.mean(), 1), fmt(b.median(), 1),
                         fmt(b.quantile(0.1), 1), fmt(b.quantile(0.9), 1),
                         fmt((x["breadth_n200"] * 100).mean(), 1)]
                        + [f"{vc.get(c, 0) / len(x) * 100:.1f}%" if len(x) else "-" for c in BANDS])
    return md_table(rows, ["set", "tier", "n", "mean %", "median %", "p10", "p90", "N200 mean %"] + BANDS)


def outcome_table(s: dict[str, pd.DataFrame], groupcol: str, cats: list[str], boot: dict,
                  label: str) -> str:
    rows = []
    for name, df in s.items():
        for c in ["(all)"] + cats:
            m = np.ones(len(df), bool) if c == "(all)" else (df[groupcol] == c).to_numpy()
            st = stats(df.loc[m, "pnl_pct"])
            ci = ""
            if name in boot and st["n"] >= 5:
                b = boot[name].cell(m)
                ci = (f"[{fmt(b['mean_ci'][0])}, {fmt(b['mean_ci'][1])}] / "
                      f"[{fmt(b['pf_ci'][0], 2)}, {fmt(b['pf_ci'][1], 2)}]")
            rows.append([name, c, st["n"], fmt(st["win"], 1), fmt(st["mean"]), fmt(st["pf"], 2), ci])
    return md_table(rows, ["set", label, "n", "win %", "mean pnl %", "PF",
                           "95% CI mean / PF (forward, day-cluster)"])


def two_by_two(df: pd.DataFrame) -> pd.Series:
    own = df["own_status"].map({"above": "own above", "below": "own below"})
    return (own + " & tier " + df["tier_hi"].astype(str)).where(own.notna() & df["tier_hi"].notna())


CELLS_2X2 = ["own above & tier >=50%", "own above & tier <50%",
             "own below & tier >=50%", "own below & tier <50%"]


def by_tier_2x2(s: dict[str, pd.DataFrame], boot: dict) -> str:
    rows = []
    for name, df in s.items():
        for tier in TIERS:
            for c in CELLS_2X2 + ["tier >=50%", "tier <50%"]:
                if c.startswith("own"):
                    m = ((df["cell"] == c) & (df["tier"] == tier)).to_numpy()
                else:
                    m = ((df["tier_hi"] == c.split()[-1]) & (df["tier"] == tier)).to_numpy()
                st = stats(df.loc[m, "pnl_pct"])
                ci = ""
                if name in boot and st["n"] >= 5:
                    b = boot[name].cell(m)
                    ci = f"[{fmt(b['mean_ci'][0])}, {fmt(b['mean_ci'][1])}]"
                rows.append([name, tier, c, st["n"], fmt(st["win"], 1), fmt(st["mean"]),
                             fmt(st["pf"], 2), ci])
    return md_table(rows, ["set", "tier", "cell", "n", "win %", "mean pnl %", "PF", "95% CI mean"])


def per_year(bt: pd.DataFrame, groupcol: str, cats: list[str]) -> str:
    rows = []
    for y, x in bt.groupby("year"):
        r = [y, len(x)]
        for c in cats:
            p = x.loc[x[groupcol] == c, "pnl_pct"]
            r.append(f"{fmt(p.mean())} / {fmt(pf(p.to_numpy()), 2)} ({len(p)})" if len(p) else "-")
        rows.append(r)
    return md_table(rows, ["year", "n"] + [f"{c}: mean / PF (n)" for c in cats])


# pre-registered comparisons: (label, mask A, mask B)
def comparisons(df: pd.DataFrame) -> list[tuple[str, pd.Series, pd.Series]]:
    c = [
        ("C1 own above vs own below", df["own_status"] == "above", df["own_status"] == "below"),
        ("C2 tier breadth >=50% vs <50%", df["tier_hi"] == ">=50%", df["tier_hi"] == "<50%"),
        ("C3 tier breadth 80-100 vs 0-20", df["tier_band"] == "80-100", df["tier_band"] == "0-20"),
        ("C4 own above & tier>=50% vs own below & tier<50%",
         df["cell"] == CELLS_2X2[0], df["cell"] == CELLS_2X2[3]),
        ("C5 N200 breadth >=50% vs <50% (market-wide)", df["n200_hi"] == ">=50%", df["n200_hi"] == "<50%"),
        ("C5b C5 restricted to N200 coverage >= 80%",
         (df["n200_hi"] == ">=50%") & (df["n200_coverage"] >= 0.8),
         (df["n200_hi"] == "<50%") & (df["n200_coverage"] >= 0.8)),
        ("C7 fill price above vs below ATP (secondary)", df["fill_status"] == "above", df["fill_status"] == "below"),
    ]
    for t in TIERS:
        c.append((f"C6 {t}: tier breadth >=50% vs <50%",
                  (df["tier"] == t) & (df["tier_hi"] == ">=50%"), (df["tier"] == t) & (df["tier_hi"] == "<50%")))
    return c


def diff_of(df, ma, mb):
    a, b = df.loc[ma, "pnl_pct"], df.loc[mb, "pnl_pct"]
    if len(a) == 0 or len(b) == 0:
        return np.nan, len(a), len(b), np.nan, np.nan
    return a.mean() - b.mean(), len(a), len(b), pf(a.to_numpy()), pf(b.to_numpy())


WORDS_FW = {"bt": "backtest", "fw": "forward primary-set", "fwci": "forward CI"}
WORDS_HO = {"bt": "discovery", "fw": "holdout", "fwci": "holdout CI"}


def _period_key(df: pd.DataFrame, period: str) -> pd.Series:
    if period == "month":
        return df["date"].str[:7]
    d = pd.to_datetime(df["date"])
    return d.dt.year.astype(str) + "Q" + d.dt.quarter.astype(str)


def evaluate(s: dict[str, pd.DataFrame], boot: dict, cfg: Cfg, period: str = "month",
             words: dict | None = None) -> list[dict]:
    """Apply the pre-registered candidate rule to every comparison on one version of the sets.
    `period` / `words` only change the forward-side breakdown and the verdict wording (used by the
    optional holdout test, where cfg.bt = discovery and cfg.fw = holdout)."""
    w = words or WORDS_FW
    bt, f30 = s[cfg.bt], s[cfg.fw]
    f25 = s[cfg.fw2] if cfg.fw2 else None
    res = []
    comps25 = comparisons(f25) if f25 is not None else [(None, None, None)] * len(comparisons(bt))
    for (lab, ma, mb), (_, fa, fb), (_, ga, gb) in zip(comparisons(bt), comparisons(f30), comps25):
        d_bt, na, nb, pfa, pfb = diff_of(bt, ma, mb)
        same, elig = 0, 0
        yrs = []
        for y, x in bt.groupby("year"):
            mya, myb = ma.loc[x.index], mb.loc[x.index]
            dy, nya, nyb, _, _ = diff_of(x, mya, myb)
            if nya >= MIN_YEAR_N and nyb >= MIN_YEAR_N:
                elig += 1
                same += int(np.sign(dy) == np.sign(d_bt))
                yrs.append(f"{y}:{dy:+.4f}")
        d_f, fna, fnb, fpa, fpb = diff_of(f30, fa, fb)
        ci = boot[cfg.fw].diff(fa.to_numpy(), fb.to_numpy()) if fna >= 5 and fnb >= 5 else (np.nan, np.nan)
        months = []
        for mo, x in f30.groupby(_period_key(f30, period)):
            dm, nma, nmb, _, _ = diff_of(x, fa.loc[x.index], fb.loc[x.index])
            mo = mo[5:] if period == "month" else mo
            months.append(f"{mo}:{dm:+.3f} ({nma}/{nmb})" if np.isfinite(dm) else f"{mo}:-")
        d_g, gna, gnb, _, _ = diff_of(f25, ga, gb) if f25 is not None else (np.nan, 0, 0, np.nan, np.nan)
        bt_ok = elig > 0 and same >= math.ceil(2 * elig / 3)
        fw_sign = bool(np.isfinite(d_f) and np.sign(d_f) == np.sign(d_bt))
        fw_ci = bool(np.isfinite(ci[0]) and (ci[0] > 0 or ci[1] < 0))
        if bt_ok and fw_sign and fw_ci:
            v = "PASS"
        elif bt_ok and fw_sign:
            v = f"unconfirmed (direction consistent, {w['fwci']} includes 0)"
        elif not bt_ok:
            v = f"FAIL: {w['bt']} not stable across years"
        else:
            v = f"FAIL: {w['fw']} sign opposite to {w['bt']}"
        res.append({"label": lab, "verdict": v, "pass": v == "PASS", "d_bt": d_bt, "d_fw": d_f, "ci": ci,
                    "same": same, "elig": elig, "n_fw": (fna, fnb),
                    "row": [f"{d_bt:+.4f} ({na}/{nb}; PF {fmt(pfa, 2)} vs {fmt(pfb, 2)})" if np.isfinite(d_bt) else "-",
                            f"{same}/{elig}", " ".join(yrs),
                            f"{fmt(d_f)} ({fna}/{fnb}; PF {fmt(fpa, 2)} vs {fmt(fpb, 2)})",
                            f"[{fmt(ci[0])}, {fmt(ci[1])}]", " ".join(months), f"{fmt(d_g)} ({gna}/{gnb})" if f25 is not None else "-", v]})
    return res


CAND_HEADERS = ["comparison (A vs B)", "run", "BT diff mean pnl % (nA/nB; PF A vs B)",
                "BT years same sign", "BT per-year diff", "FW primary diff (nA/nB; PF)",
                "FW primary 95% CI diff", "FW primary diff by month (nA/nB)",
                "FW secondary diff (nA/nB)", "rule result"]
HOLDOUT_HEADERS = ["comparison (A vs B)", "run", "discovery diff mean pnl % (nA/nB; PF A vs B)",
                   "discovery years same sign", "discovery per-year diff", "holdout diff (nA/nB; PF)",
                   "holdout 95% CI diff", "holdout diff by quarter (nA/nB)", "-", "rule result"]


def candidate_table(s: dict[str, pd.DataFrame], boot: dict, s_trim: dict[str, pd.DataFrame],
                    boot_trim: dict, cfg: Cfg, period: str = "month", words: dict | None = None,
                    headers: list[str] | None = None) -> tuple[str, list[str]]:
    full = evaluate(s, boot, cfg, period, words)
    trim = evaluate(s_trim, boot_trim, cfg, period, words)
    rows, verdicts = [], []
    for f, t in zip(full, trim):
        rows.append([f["label"], "all trades"] + f["row"])
        rows.append(["", f"sensitivity: excl. abs(pnl) > {TRIM_PNL:g}%"] + t["row"])
        if f["pass"] and t["pass"]:
            v = "CANDIDATE (passes in full and sensitivity run)"
        elif f["pass"]:
            v = f"not robust: passes on all trades, fails without abs(pnl) > {TRIM_PNL:g}% trades"
        elif t["pass"]:
            v = f"not robust: passes only without abs(pnl) > {TRIM_PNL:g}% trades"
        else:
            v = f["verdict"].replace("PASS", "CANDIDATE")
        verdicts.append(f"{f['label']}: {v}")
    return md_table(rows, headers or CAND_HEADERS), verdicts


def tier_vs_n200(s: dict[str, pd.DataFrame], boot: dict) -> str:
    out = []
    rows = []
    for name, df in s.items():
        rho = spearman(df["breadth_tier"], df["breadth_n200"])
        rows.append([name, len(df), fmt(rho, 3)] + [
            fmt(spearman(df.loc[df["tier"] == t, "breadth_tier"], df.loc[df["tier"] == t, "breadth_n200"]), 3)
            for t in TIERS])
    out.append("Spearman correlation, tier breadth vs N200 breadth (same minute):\n\n"
               + md_table(rows, ["set", "n", "all"] + TIERS))

    rows = []
    for name, df in s.items():
        for nb in BANDS:
            r = [name, nb]
            for th in [">=50%", "<50%"]:
                m = (df["n200_band"] == nb) & (df["tier_hi"] == th)
                st = stats(df.loc[m, "pnl_pct"])
                r.append(f"{fmt(st['mean'])} / {fmt(st['pf'], 2)} ({st['n']})")
            a = df.loc[(df["n200_band"] == nb) & (df["tier_hi"] == ">=50%"), "pnl_pct"]
            b = df.loc[(df["n200_band"] == nb) & (df["tier_hi"] == "<50%"), "pnl_pct"]
            r.append(fmt(a.mean() - b.mean()) if len(a) and len(b) else "-")
            rows.append(r)
    out.append("Outcome by tier breadth (>=50% / <50%) WITHIN each N200-breadth band "
               "(mean pnl % / PF (n)):\n\n"
               + md_table(rows, ["set", "N200 band", "tier >=50%", "tier <50%", "diff"]))

    rows = []
    for name, df in s.items():
        for lab, strata, ma, mb in [
            ("tier >=50% vs <50%, stratified by N200 band", df["n200_band"],
             df["tier_hi"] == ">=50%", df["tier_hi"] == "<50%"),
            ("N200 >=50% vs <50%, stratified by tier band", df["tier_band"],
             df["n200_hi"] == ">=50%", df["n200_hi"] == "<50%"),
        ]:
            pt = stratified_point(df, strata, ma, mb)
            ci = boot[name].stratified_diff(strata, ma.to_numpy(), mb.to_numpy()) if name in boot else None
            rows.append([name, lab, fmt(pt), f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else ""])
    out.append("Stratified difference in mean pnl % (average of within-band differences, weight "
               "nA*nB/(nA+nB), so a band where one side has a handful of trades counts little; forward "
               "CI by day-cluster bootstrap):\n\n"
               + md_table(rows, ["set", "comparison", "diff", "95% CI (forward)"]))

    rows = []
    for name, df in s.items():
        dv = df["breadth_tier"] - df["breadth_n200"]
        g = pd.cut(dv, [-1.01, -0.15, 0.15, 1.01], labels=["tier < N200 by >15pp", "within 15pp",
                                                             "tier > N200 by >15pp"])
        for lab in g.cat.categories:
            m = (g == lab).to_numpy()
            st = stats(df.loc[m, "pnl_pct"])
            ci = ""
            if name in boot and st["n"] >= 5:
                b = boot[name].cell(m)
                ci = f"[{fmt(b['mean_ci'][0])}, {fmt(b['mean_ci'][1])}]"
            rows.append([name, lab, st["n"], fmt(st["win"], 1), fmt(st["mean"]), fmt(st["pf"], 2), ci])
    out.append("Outcome by tier-minus-market divergence (tier breadth - N200 breadth):\n\n"
               + md_table(rows, ["set", "divergence", "n", "win %", "mean pnl %", "PF", "95% CI mean"]))
    return "\n\n".join(out)


def side_sets(d: dict[str, pd.DataFrame], group: str, cfg: Cfg) -> str:
    rows = []
    for name, src, book in cfg.groups:
        x = d[src][(d[src]["analysis_group"] == group) & (d[src]["book"] == book)].copy()
        if not group.startswith("excl_"):
            for col, cats in [("own_status", ["above", "at", "below"]), ("tier_band", BANDS)]:
                for c in cats:
                    st = stats(x.loc[x[col] == c, "pnl_pct"])
                    rows.append([name, col, c, st["n"], fmt(st["win"], 1), fmt(st["mean"]), fmt(st["pf"], 2)])
        st = stats(x["pnl_pct"])
        rows.append([name, "all", "", st["n"], fmt(st["win"], 1), fmt(st["mean"]), fmt(st["pf"], 2)])
    return md_table(rows, ["set", "split", "group", "n", "win %", "mean pnl %", "PF"])


# --------------------------------------------------------------------------------------
# optional: pre-registered discovery / holdout test for backtest-only strategies
# --------------------------------------------------------------------------------------


def holdout_split(bt: pd.DataFrame, start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Split the primary backtest main set by entry date: discovery = date < start, holdout =
    start <= date <= end (end inclusive, None = to the end of the data)."""
    disc = bt[bt["date"] < start]
    hold = bt[(bt["date"] >= start) & ((bt["date"] <= end) if end else True)]
    return {"BT discovery": disc.copy(), "BT holdout": hold.copy()}


def holdout_cfg(label: str) -> Cfg:
    return Cfg(label=label, bt="BT discovery", fw="BT holdout", fw2=None, fw_names=["BT holdout"])


def holdout_section(s: dict[str, pd.DataFrame], cfg: Cfg, start: str, end: str | None) -> tuple[str, list[str]]:
    """Section 8b: the same ten comparisons, discovery years -> holdout period. Rule (fixed before
    results, owner's brief 2026-12-05): (a) the discovery difference has the same sign in at least 2/3
    of the discovery years where both groups have >= MIN_YEAR_N trades; (b) the holdout difference has
    the same sign and its 95% day-cluster bootstrap CI excludes 0; (c) both hold again after dropping
    abs(pnl) > TRIM_PNL trades."""
    sh = holdout_split(s[cfg.bt], start, end)
    hc = holdout_cfg(cfg.label)
    boot = {"BT holdout": DayBoot(sh["BT holdout"])}
    sh_trim = {k: v[v["pnl_pct"].abs() <= TRIM_PNL] for k, v in sh.items()}
    boot_trim = {"BT holdout": DayBoot(sh_trim["BT holdout"])}
    txt, verdicts = candidate_table(sh, boot, sh_trim, boot_trim, hc, period="quarter",
                                    words=WORDS_HO, headers=HOLDOUT_HEADERS)
    verdicts = [v.replace("forward CI", "holdout CI") for v in verdicts]
    rng = lambda x: f"{x['date'].min()}..{x['date'].max()}" if len(x) else "empty"  # noqa: E731
    head = f"""## 8b. Pre-registered holdout test (backtest only)

Discovery = {cfg.bt} main-set trades dated before {start} ({len(sh['BT discovery'])} trades,
{rng(sh['BT discovery'])}); holdout = {start}..{end or 'end of data'} ({len(sh['BT holdout'])} trades,
{rng(sh['BT holdout'])}). Rule (fixed before results): a comparison A - B (mean pnl_pct) is a CANDIDATE
only if (a) its discovery difference has the same sign in at least 2/3 of the discovery years where both
groups have >= {MIN_YEAR_N} trades, (b) the holdout difference has the same sign and its 95% day-cluster
bootstrap CI ({N_BOOT} resamples) excludes 0, and (c) (a) and (b) hold again after dropping trades with
abs(pnl_pct) > {TRIM_PNL:g}% (discovery {len(sh['BT discovery']) - len(sh_trim['BT discovery'])}, holdout
{len(sh['BT holdout']) - len(sh_trim['BT holdout'])} trades dropped). Same ten comparisons as section 8. The holdout
difference is also split by calendar quarter.

Outcome by own status and by tier breadth band, discovery vs holdout (holdout CI by day-cluster bootstrap):

"""
    tabs = (outcome_table(sh, "own_status", ["above", "at", "below"], boot, "own status") + "\n\n"
            + outcome_table(sh, "tier_band", BANDS, boot, "tier breadth"))
    tail = "\n\n".join(["", txt, "\n".join(f"* {v}" for v in verdicts), ""])
    if not any(v.split(": ", 1)[1].startswith("CANDIDATE") for v in verdicts):
        tail += "**No holdout candidate is robust.** "
    tail += "A CANDIDATE here is a descriptive pattern only; nothing in this report is a live filter."
    return head + tabs + tail, verdicts


def _read_notes(path: Path | str | None) -> str:
    return Path(path).read_text(encoding="utf-8").strip() if path else ""


def build_report(enriched: list[Path | str], out_md: Path | str, label: str, notes: Path | str | None = None,
                 notes_end: Path | str | None = None, bt_source: str = "backtest",
                 fw_source: str = "forward", bt_book: str | None = None, fw_book: str | None = None,
                 fw2_book: str | None = None, holdout_start: str | None = None,
                 holdout_end: str | None = None) -> list[str]:
    """Write REPORT.md from enriched CSVs. Returns the candidate verdict lines (empty if the
    candidate test could not run)."""
    d = load(enriched)
    cfg = configure(d, label, bt_source, fw_source, bt_book, fw_book, fw2_book)
    s = sets(d, cfg)
    for df in s.values():
        df["cell"] = two_by_two(df)
    boot = {k: DayBoot(v) for k, v in s.items() if k in cfg.fw_names}
    s_trim = {k: v[v["pnl_pct"].abs() <= TRIM_PNL] for k, v in s.items()}
    boot_trim = {k: DayBoot(v) for k, v in s_trim.items() if k in cfg.fw_names}
    can_test = cfg.bt is not None and cfg.fw is not None
    cand_txt, verdicts = candidate_table(s, boot, s_trim, boot_trim, cfg) if can_test else ("", [])
    n_trim = {k: len(v) - len(s_trim[k]) for k, v in s.items()}
    names = " | ".join(f"{n} = {src}/{book}" for n, src, book in cfg.groups)
    roles = (f"Primary backtest set: {cfg.bt or 'none'}. Primary forward set: {cfg.fw or 'none'}. "
             f"Secondary forward set (information only): {cfg.fw2 or 'none'}.")

    parts = []
    parts.append(f"""# {label}: own ATP status and index-tier ATP breadth at entry

Built {pd.Timestamp.now():%Y-%m-%d %H:%M} by `atp_breadth.report` from {", ".join(f"`{Path(e).name}`" for e in enriched)}
(written by `breadth_at_entry`). Descriptive study; no live filter is proposed. Rules were fixed before
outcomes were examined (see the `breadth_at_entry` module docstring and the candidate rule in `report.py`).

Sets (from the `source` / `book` columns): {names}.
{roles}

pnl_pct is gross (no costs) unless the input says otherwise. ATP is an estimate (`atp_est`, ohlc4 cumulative VWAP from 1-min bars; sign
agreement with real Dhan ATP 98.15% overall, 96.7% at 09:30-09:59, 86-95% before 09:30).

Definitions: status uses the last completed 1-min candle before the entry minute (close vs its
atp_est; within +-0.05% = "at"). Tier breadth = tier peers above ATP / tier peers with data,
excluding the traded stock; peers = point-in-time members of the stock's own tier on the entry date
(Nifty50 -> N50, NiftyNext50 -> NN50, Rest200 -> N200 minus N100). Breadth bands are
[0,20), [20,40), [40,60), [60,80), [80,100] %. PF = sum of positive pnl_pct / |sum of negative|.
Forward CIs: 95%, day-cluster bootstrap ({N_BOOT} resamples of trading days).
""")
    if notes:
        parts.append(_read_notes(notes))
    parts.append("## 1. Exclusion funnel\n\n" + funnel(d, cfg) + """

`excl_0915_fill` = fills in the 09:15 candle: no completed in-session candle before entry (pre-open
candles before 09:15, present in 2021-23 data, are never used as the reference candle).
`excl_no_prior_candle_other` = no own candle before entry that day because the session is not in the
ATP store (Dhan artefact Saturdays 2022-04-09 / 2022-04-30, the 2025-10-21 Muhurat session) or a
data gap. `excl_scale_mismatch` = entry_price / entry-minute 1-min close outside [0.8, 1.25]: the
1-min series is on another (corporate-action adjusted) scale, so the entry minute was matched on the
wrong scale and is unreliable (e.g. TECHM 2026, 1-min ~780 vs trade ~1550).
`early` = entry 09:16-09:29 (reported in section 7, not in the main tables). `low_coverage` = tier
coverage < 80% (section 7). NonMember / NA tiers are excluded by rule.""")
    parts.append("## 2. Own status at entry (main set)\n\nPrimary (previous candle close vs ATP):\n\n"
                 + mix_table(s, "own_status", ["above", "at", "below"])
                 + "\n\nSecondary (fill price vs previous candle's ATP; outside_range = fill price "
                 "outside the entry minute's 1-min range +-1%, e.g. a backtest fill at a level the "
                 "price gapped through):\n\n"
                 + mix_table(s, "fill_status", ["above", "at", "below", "outside_range"]))
    parts.append("## 3. Tier breadth distribution at entry (main set)\n\n" + breadth_dist(s))
    parts.append("## 4. Outcome tables\n\n### 4a. By own status\n\n"
                 + outcome_table(s, "own_status", ["above", "at", "below"], boot, "own status")
                 + "\n\n### 4b. By tier breadth band\n\n"
                 + outcome_table(s, "tier_band", BANDS, boot, "tier breadth")
                 + "\n\n### 4b'. By N200 (market-wide) breadth band, for comparison\n\n"
                 + outcome_table(s, "n200_band", BANDS, boot, "N200 breadth")
                 + "\n\n### 4c. Own above/below x tier breadth >=50%/<50%\n\n"
                 + outcome_table(s, "cell", CELLS_2X2, boot, "cell")
                 + "\n\n### 4d. Same, split by tier\n\n" + by_tier_2x2(s, boot)
                 + "\n\n### 4e. Secondary: by fill price vs ATP\n\n"
                 + outcome_table(s, "fill_status", ["above", "at", "below"], boot, "fill status"))
    if cfg.bt is not None:
        bt = s[cfg.bt]
        parts.append("## 5. Backtest stability by year (mean pnl % / PF (n))\n\n### Own status\n\n"
                     + per_year(bt, "own_status", ["above", "at", "below"])
                     + "\n\n### Tier breadth band\n\n" + per_year(bt, "tier_band", BANDS)
                     + "\n\n### 2x2\n\n" + per_year(bt, "cell", CELLS_2X2))
    else:
        parts.append("## 5. Backtest stability by year\n\nNot run: no backtest set in the input "
                     f"(source `{bt_source}`).")
    parts.append("## 6. Tier breadth vs market-wide (N200) breadth\n\n" + tier_vs_n200(s, boot))
    parts.append("## 7. Reported separately\n\n### Early entries (09:16-09:29)\n\n" + side_sets(d, "early", cfg)
                 + "\n\n### Low coverage (< 80% of tier peers with data)\n\n" + side_sets(d, "low_coverage", cfg)
                 + "\n\n### 09:15 fills (no completed candle before entry; outcome only)\n\n"
                 + side_sets(d, "excl_0915_fill", cfg)
                 + "\n\n### No prior candle for other reasons (artefact Saturdays, Muhurat, data gap; "
                 "outcome only)\n\n" + side_sets(d, "excl_no_prior_candle_other", cfg))
    if can_test:
        sec8 = f"""## 8. Pre-registered candidate test

Rule (fixed before results): difference A - B in mean pnl_pct. Backtest ({cfg.bt}): same sign overall and in at
least 2/3 of the years where both groups have >= {MIN_YEAR_N} trades. Forward primary set ({cfg.fw}): same sign AND the
95% day-cluster bootstrap CI of the difference excludes 0 -> CANDIDATE. Same sign without the CI
condition -> unconfirmed. The secondary forward set ({cfg.fw2 or 'none'}) is shown for information only.

Standard sensitivity run: the same rule re-applied
after dropping trades with abs(pnl_pct) > {TRIM_PNL:g}% (main-set trades dropped: backtest {n_trim[cfg.bt]}, forward primary
{n_trim[cfg.fw]}, forward secondary {n_trim[cfg.fw2] if cfg.fw2 else 'n/a'}). A comparison counts as a
candidate only if it passes both runs. The forward primary set is also split by calendar month. C5b repeats C5
on trades whose N200 breadth covers at least 80% of the index (see the N200 coverage by year in section 1).

""" + cand_txt + "\n\n" + "\n".join(f"* {v}" for v in verdicts) + "\n\n"
        if not any(v.split(": ", 1)[1].startswith("CANDIDATE") for v in verdicts):
            sec8 += "**No candidate is robust.** "
        sec8 += "A CANDIDATE here is a descriptive pattern only; nothing in this report is a live filter."
        parts.append(sec8)
    else:
        parts.append("## 8. Pre-registered candidate test\n\nNot run: it needs both a backtest set "
                     f"(source `{bt_source}`) and a forward set (source `{fw_source}`) in the input.")
    if holdout_start and cfg.bt is not None:
        sec8b, hverdicts = holdout_section(s, cfg, holdout_start, holdout_end)
        parts.append(sec8b)
        verdicts = verdicts + [f"holdout {v}" for v in hverdicts]
    if notes_end:
        parts.append(_read_notes(notes_end))
    Path(out_md).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {out_md}")
    print("\n".join(verdicts))
    return verdicts
