"""
research_stats -- the pre-registered evaluation conventions of the fleet's trade studies, in one place.

Used by `atp_breadth` (report.py, sector.py) and `trade_audit`. Every helper works on a plain
DataFrame of one-row-per-trade with these columns (names are parameters where it matters):

    date     IST entry date as 'YYYY-MM-DD' (the bootstrap cluster key: trades of one day share one tape)
    year     int entry year (year rule)
    pnl_pct  gross pnl, % of entry

Conventions (fixed before any outcome was looked at; do not re-tune per strategy):

    day-clustered bootstrap   DayBoot: resample TRADING DAYS with replacement, N_BOOT=2000, seed SEED
    year rule                 year_stability: the effect has the same sign as the overall one in >= 2/3 of
                              the years in which both groups have >= MIN_YEAR_N=30 trades (`year_rule_ok`)
    holdout split             holdout_split: discovery = entries before a date, holdout = from it on;
                              a rule must hold in discovery, then again in the holdout
    sensitivity run           trim: re-run after dropping trades with abs(pnl_pct) > TRIM_PNL=8%
    materiality bar           MATERIAL=0.05 %/trade (about one round-trip cost): a statistically
                              significant difference below it is "not material"
    seed stability            seed_stability: the CI re-drawn with N_SEEDS=40 seeds; report the spread
    few-days influence        influence: drop the N_INFLUENCE=3 days whose removal moves the effect most
                              toward zero and re-test
    day-demeaning             demean: pnl minus that day's mean, so a comparison is WITHIN day and market
                              direction cancels

Nothing here knows about ATP, sectors or any strategy. Changing a default changes every study that
imports it: the atp_breadth reports are checked byte-identical (minus the "Built" line) after a change.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

N_BOOT = 2000
SEED = 20261205
MIN_YEAR_N = 30       # year rule: a year counts only if both groups have at least this many trades
TRIM_PNL = 8.0        # sensitivity run: drop trades with abs(pnl_pct) > this
MATERIAL = 0.05       # materiality bar, abs(diff) in % per trade
N_BOOT_QUICK = 1000   # many-cell descriptive tables (trade_audit buckets): 1000 resamples per cell
N_SEEDS = 40          # bootstrap-seed stability (>= 20 required)
N_INFLUENCE = 3       # few-days influence check

__all__ = ["N_BOOT", "SEED", "MIN_YEAR_N", "TRIM_PNL", "MATERIAL", "N_SEEDS", "N_INFLUENCE",
           "pf", "stats", "fmt", "md_table", "DayBoot", "boot_frame", "diff_ci", "excludes_zero",
           "trim", "demean", "holdout_split", "year_stability", "year_rule_ok", "seed_stability",
           "influence", "day_mean_ci", "N_BOOT_QUICK"]


# --------------------------------------------------------------------------------------
# small formatting / summary helpers
# --------------------------------------------------------------------------------------


def pf(p: np.ndarray) -> float:
    """Profit factor: sum of gains / |sum of losses|; inf when there are no losses."""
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


# --------------------------------------------------------------------------------------
# day-clustered bootstrap
# --------------------------------------------------------------------------------------


class DayBoot:
    """Day-cluster bootstrap: resample trading days with replacement (trades on one day share the
    same market tape, so they are not independent). `df` needs `date` and `pnl_pct`."""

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


def day_mean_ci(day: pd.Series, pnl: pd.Series, rng: np.random.Generator, n_boot: int = N_BOOT_QUICK,
                min_days: int = 5, min_n: int = 20) -> tuple[float, float]:
    """95% day-clustered bootstrap CI of the mean of `pnl` (resample trading days, draws taken from the
    caller's generator so a report that makes many cells consumes one reproducible stream). NaN below
    `min_days` trading days or `min_n` trades."""
    g = pd.DataFrame({"day": day.to_numpy(), "pnl": pnl.to_numpy(float)}).groupby("day").pnl.agg(["sum", "count"])
    nd = len(g)
    if nd < min_days or len(pnl) < min_n:
        return (float("nan"), float("nan"))
    w = rng.multinomial(nd, np.full(nd, 1.0 / nd), size=n_boot).astype(float)
    m = (w @ g["sum"].to_numpy()) / (w @ g["count"].to_numpy())
    return tuple(np.percentile(m, [2.5, 97.5]))  # type: ignore[return-value]


def boot_frame(t: pd.DataFrame, col: str) -> pd.DataFrame:
    """The two-column frame DayBoot needs, with `col` playing the role of pnl_pct."""
    return pd.DataFrame({"date": t["date"].to_numpy(), "pnl_pct": t[col].to_numpy(float)})


def excludes_zero(ci) -> bool:
    return bool(np.isfinite(ci[0]) and (ci[0] > 0 or ci[1] < 0))


def diff_ci(t: pd.DataFrame, col: str, ma: np.ndarray, mb: np.ndarray, seed: int = SEED):
    """(point difference of `col` means A - B, day-cluster 95% CI, nA, nB); CI is NaN below 5 trades a side."""
    a, b = t.loc[ma, col], t.loc[mb, col]
    d = a.mean() - b.mean() if len(a) and len(b) else np.nan
    if len(a) < 5 or len(b) < 5:
        return d, (np.nan, np.nan), len(a), len(b)
    ci = DayBoot(boot_frame(t, col), seed=seed).diff(np.asarray(ma), np.asarray(mb))
    return d, ci, len(a), len(b)


# --------------------------------------------------------------------------------------
# sensitivity, demeaning, holdout
# --------------------------------------------------------------------------------------


def trim(df: pd.DataFrame, thr: float = TRIM_PNL, col: str = "pnl_pct") -> pd.DataFrame:
    """Sensitivity run: the trades with abs(pnl) <= thr."""
    return df[df[col].abs() <= thr]


def demean(df: pd.DataFrame, col: str = "pnl_pct", by: str = "date") -> pd.Series:
    """`col` minus the mean of `col` over the same `by` group (default: same day)."""
    return df[col] - df.groupby(by)[col].transform("mean")


def holdout_split(df: pd.DataFrame, start: str, end: str | None = None,
                  date_col: str = "date") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(discovery, holdout): discovery = date < start, holdout = start <= date <= end (inclusive;
    None = to the end of the data). Dates are 'YYYY-MM-DD' strings."""
    disc = df[df[date_col] < start]
    hold = df[(df[date_col] >= start) & ((df[date_col] <= end) if end else True)]
    return disc.copy(), hold.copy()


# --------------------------------------------------------------------------------------
# year rule
# --------------------------------------------------------------------------------------


def year_stability(df: pd.DataFrame, ma, mb, col: str, d_all: float, year_col: str = "year",
                   min_n: int = MIN_YEAR_N) -> tuple[int, int, list[dict]]:
    """Year rule ingredients: for each year, diff = mean(col | A) - mean(col | B). A year is
    eligible when both groups have >= min_n trades; it agrees when sign(diff) == sign(d_all).
    Returns (n_agree, n_eligible, per-year dicts {year, d, na, nb, eligible})."""
    ma, mb = np.asarray(ma, bool), np.asarray(mb, bool)
    vals = df[col].to_numpy(float)
    same = elig = 0
    out = []
    for y, idx in df.groupby(year_col).indices.items():
        a = pd.Series(vals[idx][ma[idx]])
        b = pd.Series(vals[idx][mb[idx]])
        ok = len(a) >= min_n and len(b) >= min_n
        dy = a.mean() - b.mean() if len(a) and len(b) else np.nan
        if ok:
            elig += 1
            same += int(np.sign(dy) == np.sign(d_all))
        out.append({"year": y, "d": dy, "na": len(a), "nb": len(b), "eligible": ok})
    return same, elig, out


def year_rule_ok(same: int, elig: int) -> bool:
    """>= 2/3 of the eligible years agree (and at least one year is eligible)."""
    return elig > 0 and same >= math.ceil(2 * elig / 3)


# --------------------------------------------------------------------------------------
# seed stability and few-days influence (difference of two groups, day-demeaned or not)
# --------------------------------------------------------------------------------------


def seed_stability(t: pd.DataFrame, ma: np.ndarray, mb: np.ndarray, col: str = "pnl_pct",
                   n: int = N_SEEDS) -> dict:
    """Re-draw the day-cluster CI of mean(col|A) - mean(col|B) with n different seeds."""
    if ma.sum() < 5 or mb.sum() < 5:
        return {"n": 0}
    bf = boot_frame(t, col)
    cis = [DayBoot(bf, seed=SEED + k).diff(ma, mb) for k in range(1, n + 1)]
    lo, hi = np.array([c[0] for c in cis]), np.array([c[1] for c in cis])
    excl = np.array([excludes_zero(c) for c in cis])
    return {"n": n, "lo_min": float(lo.min()), "lo_max": float(lo.max()), "hi_min": float(hi.min()),
            "hi_max": float(hi.max()), "excl_share": float(excl.mean())}


def influence(t: pd.DataFrame, in_a: pd.Series, col: str, d_full: float,
              n_drop: int = N_INFLUENCE) -> dict:
    """Drop the n_drop days whose leave-one-out removal moves the A - B difference of `col` most
    toward zero, then re-estimate it with a day-cluster CI. `in_a` = membership in group A (the
    rest of `t` is group B)."""
    if not np.isfinite(d_full) or t["date"].nunique() <= n_drop + 2:
        return {}
    a = in_a
    g = pd.DataFrame({"sa": t[col].where(a, 0.0), "na": a.astype(float),
                      "sb": t[col].where(~a, 0.0), "nb": (~a).astype(float), "date": t["date"]}).groupby("date").sum()
    SA, NA, SB, NB = g.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = (SA - g["sa"]) / (NA - g["na"]) - (SB - g["sb"]) / (NB - g["nb"])
    drop = (np.sign(d_full) * loo).sort_values().index[:n_drop].tolist()
    keep = ~t["date"].isin(drop)
    t2, in2 = t[keep], in_a[keep]
    ma, mb = in2.to_numpy(), (~in2).to_numpy()
    d, ci, na, nb = diff_ci(t2, col, ma, mb)
    return {"dropped": drop, "d": float(d), "ci": [float(ci[0]), float(ci[1])], "na": na, "nb": nb,
            "excl0": excludes_zero(ci) and np.sign(d) == np.sign(d_full)}
