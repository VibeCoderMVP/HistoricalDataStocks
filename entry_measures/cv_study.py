r"""
cv_study.py -- the pre-registered "CV at entry" study on the 8 strategy-books of the ATP-breadth work.

    cd D:\Trading\HistoricalDataStocks
    .venv\Scripts\python.exe -m entry_measures.cv_study [--report-only]

Writes enriched CSVs and SELFCHECK.txt to data\entry_measures\ (gitignored) and rewrites only the block
between the GENERATED markers of D:\Trading\docs\CV_AT_ENTRY_SUMMARY.md (rules and prose are outside it).
The rules are quoted at the top of that file; do not change them here after outcomes have been seen.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from research_stats import (
    MATERIAL, MIN_YEAR_N, N_INFLUENCE, N_SEEDS, SEED, TRIM_PNL, DayBoot, boot_frame, demean, diff_ci,
    excludes_zero, fmt, holdout_split, influence, md_table, pf, seed_stability, year_rule_ok, year_stability,
)
from trade_audit import checks

from . import DATA, cv, enrich, load_trades, selfcheck

ROOT = Path("D:/Trading")
OUT = DATA / "entry_measures"
DOC = ROOT / "docs" / "CV_AT_ENTRY_SUMMARY.md"
HOLDOUT = ("2025-01-01", "2026-08-07")
DISCOVERY_FROM = "2021-07-12"
A = "analysis/atp_breadth"
RATIO_BANDS = ["< -0.25", "-0.25..-0.05", "-0.05..0.05", "0.05..0.25", "> 0.25"]
MOVE_BANDS = ["< -0.5", "-0.5..0", "0..0.5", "0.5..1.5", "> 1.5"]
FUNNEL = ["excl_unmatched", "excl_tier_NA", "excl_tier_NonMember", "excl_non_session", "excl_scale_mismatch",
          "excl_no_1min_file", "excl_0915_fill", "excl_no_prior_candle_other", "excl_no_volume", "early", "main"]

# name: (inputs, kind, {set label: (source, book)})
BOOKS = {
    "DCVWAP": ([f"DCVWAP/{A}/trades_backtest.csv", f"DCVWAP/{A}/trades_forward.csv"], "forward",
               {"BT": ("backtest", "30min_intraday"), "FW": ("forward", "30min_intraday")}),
    "HAE13-5": ([f"HA-EMA13-Intraday/{A}/trades_backtest_study.csv",
                 f"HA-EMA13-Intraday/{A}/trades_forward_study.csv"], "forward",
                {"BT": ("backtest", "HAE13-5"), "FW": ("forward", "HAE13-5")}),
    "DCSEP-25": ([f"DC-Separate/{A}/book_25min/trades_backtest.csv",
                  f"DC-Separate/{A}/book_25min/trades_forward.csv"], "forward",
                 {"BT": ("backtest", "25min_intraday"), "FW": ("forward", "25min_intraday")}),
    "DCSEP-30": ([f"DC-Separate/{A}/book_30min/trades_backtest.csv",
                  f"DC-Separate/{A}/book_30min/trades_forward.csv"], "forward",
                 {"BT": ("backtest", "30min_intraday"), "FW": ("forward", "30min_intraday")}),
    "PDCLevelBreakout": ([f"backtesting/PDCLevelBreakout/{A}/trades_backtest.csv"], "holdout",
                         {"BT": ("backtest", "PDCLevelBreakout_5min_v2_off0.41_hs2.0")}),
    "ORB v3 all": ([f"backtesting/ORB-Intraday-Test/{A}/v3_all/trades_backtest.csv"], "holdout",
                   {"BT": ("backtest", "ORB_v3_5min")}),
    "ORB v3 filtered": ([f"backtesting/ORB-Intraday-Test/{A}/v3_filtered/trades_backtest.csv"], "holdout",
                        {"BT": ("backtest", "ORB_v3_5min_filtered")}),
    "InsideCandle": ([f"backtesting/InsideCandleBreakout/{A}/trades_backtest.csv"], "holdout",
                     {"BT": ("backtest", "InsideCandleBreakout_15min_v3_close_mother_low")}),
}


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def enriched_path(name: str, src: str) -> Path:
    return OUT / f"{slug(name)}__{Path(src).stem}_cv.csv"


# --------------------------------------------------------------------------------------
# enrichment
# --------------------------------------------------------------------------------------


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = checks.reference_sessions()
    log = []
    for name, (paths, _, _) in BOOKS.items():
        for p in paths:
            e = enrich(load_trades(ROOT / p), cv, sessions)
            e.to_csv(enriched_path(name, p), index=False)
            lines = selfcheck(e, cv, k=5)
            log += [f"{name}: {p}"] + lines
            print(f"{name}: {Path(p).name} {len(e)} rows; {lines[-1].strip()}", flush=True)
    (OUT / "SELFCHECK.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


def read_book(name: str) -> pd.DataFrame:
    parts = [pd.read_csv(enriched_path(name, p), low_memory=False, keep_default_na=False, na_values=[""])
             for p in BOOKS[name][0]]
    d = pd.concat(parts, ignore_index=True)
    em = pd.to_datetime(d["entry_minute"], format="ISO8601", utc=True).dt.tz_convert("Asia/Kolkata")
    d["date"] = em.dt.strftime("%Y-%m-%d")
    d["year"] = em.dt.year
    d["state"] = cv.state(d["cv_ratio_1m"])
    d["state5"] = cv.state(d["cv_ratio_5m"])
    m = d["move_pct_1m"]
    d["move_band"] = pd.Series(np.select([m < -0.5, m <= 0, m <= 0.5, m <= 1.5, m > 1.5], MOVE_BANDS, default=""),
                               index=d.index).where(m.notna())
    r = d["cv_ratio_1m"]
    d["ratio_band"] = np.select([r < -0.25, r < -cv.BAND, r <= cv.BAND, r <= 0.25, r > 0.25], RATIO_BANDS, default="")
    return d


def periods(name: str, d: pd.DataFrame, group: str = "main") -> dict[str, pd.DataFrame]:
    """The two periods of a book: backtest / forward, or discovery / holdout."""
    _, kind, sets = BOOKS[name]
    got = {lab: d[(d.source == s) & (d.book == b) & (d.em_group == group)].copy() for lab, (s, b) in sets.items()}
    if kind == "forward":
        return {"backtest": got["BT"], "forward": got["FW"]}
    disc, hold = holdout_split(got["BT"], *HOLDOUT)
    return {"discovery": disc[disc.date >= DISCOVERY_FROM], "holdout": hold}


# --------------------------------------------------------------------------------------
# the two tests
# --------------------------------------------------------------------------------------


def test_frame(main: pd.DataFrame, trim: bool = False, state_col: str = "state") -> pd.DataFrame:
    """`dm` = pnl minus the set's main-set mean of that day; only days with positive AND negative trades."""
    m = main[main.pnl_pct.abs() <= TRIM_PNL] if trim else main
    m = m.assign(dm=demean(m))
    both = (m[state_col].eq("positive").groupby(m.date).transform("any")
            & m[state_col].eq("negative").groupby(m.date).transform("any"))
    return m[both.astype(bool)].reset_index(drop=True)


def masks(t: pd.DataFrame, state_col: str = "state") -> tuple[np.ndarray, np.ndarray]:
    return t[state_col].eq("positive").to_numpy(), t[state_col].eq("negative").to_numpy()


def strat_point(t: pd.DataFrame) -> float:
    """Precision-weighted (nP*nN/(nP+nN)) mean over move bands of the positive - negative `dm` difference."""
    num = den = 0.0
    for _, g in t.groupby("move_band"):
        a, b = g.dm[g.state == "positive"], g.dm[g.state == "negative"]
        if len(a) and len(b):
            w = len(a) * len(b) / (len(a) + len(b))
            num += w * (a.mean() - b.mean())
            den += w
    return num / den if den else np.nan


def strat_ci(t: pd.DataFrame, seed: int = SEED):
    return DayBoot(boot_frame(t, "dm"), seed=seed).stratified_diff(t["move_band"], *masks(t))


def estimate(t: pd.DataFrame, measure: str) -> dict:
    a, b = masks(t)
    out = {"na": int(a.sum()), "nb": int(b.sum()), "days": t.date.nunique(), "ci": (np.nan, np.nan)}
    if measure == "primary":
        out["d"], out["ci"], _, _ = diff_ci(t, "dm", a, b)
    else:
        out["d"] = strat_point(t)
        if out["na"] >= 5 and out["nb"] >= 5:
            out["ci"] = strat_ci(t)
    return out


def years(t: pd.DataFrame, measure: str, d_all: float) -> tuple[int, int, list]:
    if measure == "primary":
        same, elig, rows = year_stability(t, *masks(t), "dm", d_all)
        return same, elig, [(r["year"], r["d"], r["eligible"]) for r in rows]
    same = elig = 0
    rows = []
    for y, g in t.groupby("year"):
        a, b = masks(g)
        ok = a.sum() >= MIN_YEAR_N and b.sum() >= MIN_YEAR_N
        d = strat_point(g)
        if ok:
            elig += 1
            same += int(np.sign(d) == np.sign(d_all))
        rows.append((y, d, ok))
    return same, elig, rows


def run_rule(first: pd.DataFrame, conf: pd.DataFrame, measure: str, trim: bool) -> dict:
    tf, tc = test_frame(first, trim), test_frame(conf, trim)
    f, c = estimate(tf, measure), estimate(tc, measure)
    same, elig, yrs = years(tf, measure, f["d"])
    year_ok = year_rule_ok(same, elig)
    same_sign = bool(np.sign(c["d"]) == np.sign(f["d"]))
    conf_ok = same_sign and excludes_zero(c["ci"])
    material = bool(abs(f["d"]) >= MATERIAL and abs(c["d"]) >= MATERIAL)
    return {"first": f, "conf": c, "same": same, "elig": elig, "years": yrs, "year_ok": year_ok,
            "same_sign": same_sign, "conf_ok": conf_ok, "material": material,
            "passed": year_ok and conf_ok and material, "tc": tc}


def why(full: dict, trimmed: dict) -> str:
    bad = []
    if not full["year_ok"]:
        bad.append("years")
    if not full["same_sign"]:
        bad.append("sign flips")
    elif not full["conf_ok"]:
        bad.append("CI incl. 0")
    if not full["material"]:
        bad.append("< 0.05%")
    if not bad and not trimmed["passed"]:
        bad.append("trim run")
    return "pass" if not bad else "fail: " + ", ".join(bad)


def stability(rule: dict, measure: str) -> str:
    """Seed stability and drop-3-days influence for a passing test (reported, not gates)."""
    t, d = rule["tc"], rule["conf"]["d"]
    a, b = masks(t)
    if measure == "primary":
        s = seed_stability(t, a, b, "dm")
        ab = t[a | b].reset_index(drop=True)
        inf = influence(ab, ab.state == "positive", "dm", d)
    else:
        cis = [strat_ci(t, seed=SEED + k) for k in range(1, N_SEEDS + 1)]
        s = {"n": N_SEEDS, "lo_min": min(c[0] for c in cis), "lo_max": max(c[0] for c in cis),
             "hi_min": min(c[1] for c in cis), "hi_max": max(c[1] for c in cis),
             "excl_share": float(np.mean([excludes_zero(c) for c in cis]))}
        loo = pd.Series({day: strat_point(t[t.date != day]) for day in t.date.unique()})
        drop = (np.sign(d) * loo).sort_values().index[:N_INFLUENCE].tolist()
        e = estimate(t[~t.date.isin(drop)].reset_index(drop=True), measure)
        inf = {"dropped": drop, "d": e["d"], "ci": e["ci"]}
    return (f"CI excludes 0 in {s['excl_share'] * 100:.0f}% of {s['n']} seeds (lower {s['lo_min']:+.3f}.."
            f"{s['lo_max']:+.3f}, upper {s['hi_min']:+.3f}..{s['hi_max']:+.3f}); without days "
            f"{', '.join(inf['dropped'])}: {inf['d']:+.3f} [{inf['ci'][0]:+.3f}, {inf['ci'][1]:+.3f}]")


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------


def sg(x, nd=3) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def dci(e: dict) -> str:
    return f"{sg(e['d'])} [{sg(e['ci'][0])}, {sg(e['ci'][1])}]"


def pct(a: int, n: int) -> str:
    return f"{100 * a / n:.1f}%" if n else "-"


def mn(s: pd.Series) -> str:
    return f"{sg(s.mean())} ({len(s)})" if len(s) else "- (0)"


def report() -> str:
    t_main, t_test, t_years, t_raw, t_bands, t_dis, t_early, t_five, t_fun = ([] for _ in range(9))
    passes, shorts, notes, verdicts = [], 0, [], []
    n_pass_tests = 0
    for name in BOOKS:
        d = read_book(name)
        if "side" in d:
            shorts += int(d.side.astype(str).str.lower().isin(["short", "sell", "-1"]).sum())
        ps = periods(name, d)
        for per, x in ps.items():
            n = len(x)
            vc = x.state.value_counts()
            rho = x.cv_ratio_1m.rank().corr(x.move_pct_1m.rank())
            t_main.append([name, per, n, x.date.nunique(), sg(x.pnl_pct.mean()),
                           pct(vc.get("positive", 0), n), pct(vc.get("neutral", 0), n),
                           pct(vc.get("negative", 0), n), fmt(float(rho), 2)])
            row = [name, per]
            for s in ["positive", "neutral", "negative"]:
                p = x.pnl_pct[x.state == s]
                row.append(f"{sg(p.mean())} / {fmt(pf(p.to_numpy(float)), 2)} / "
                           f"{(p > 0).mean() * 100:.1f}% ({len(p)})" if len(p) else "-")
            t_raw.append(row)
            t_bands.append([name, per] + [mn(x.pnl_pct[x.ratio_band == b]) for b in RATIO_BANDS])
            dm = demean(x)
            up = x.move_pct_1m > 0
            cell, other = up & (x.state == "negative"), up & (x.state == "positive")
            t_dis.append([name, per, int(cell.sum()), pct(int(cell.sum()), n), pct(int(cell.sum()), int(up.sum())),
                          sg(x.pnl_pct[cell].mean()), sg(x.pnl_pct[other].mean()),
                          sg(dm[cell].mean()), sg(dm[other].mean())])
            has5 = x[x.state5 != ""]
            if len(has5):
                t5 = test_frame(has5, state_col="state5")
                a5, b5 = masks(t5, "state5")
                d5, ci5, _, _ = diff_ci(t5, "dm", a5, b5)
                t_five.append([name, per, len(has5), pct(int((has5.state5 == has5.state).sum()), len(has5)),
                               f"{a5.sum()}/{b5.sum()}", dci({"d": d5, "ci": ci5})])
            else:
                t_five.append([name, per, 0, "-", "-", "-"])
        for per, x in periods(name, d, "early").items():
            if not len(x):
                t_early.append([name, per, 0, "-", "-", "-", "-", "-"])
                continue
            e = estimate(test_frame(x), "primary")
            t_early.append([name, per, len(x), pct(int((x.state == "positive").sum()), len(x)),
                            mn(x.pnl_pct[x.state == "positive"]), mn(x.pnl_pct[x.state == "negative"]),
                            f"{e['na']}/{e['nb']}", dci(e)])

        first_lab, conf_lab = list(ps)
        book_ok = []
        for measure in ["primary", "price-controlled"]:
            full = run_rule(ps[first_lab], ps[conf_lab], measure, trim=False)
            trimmed = run_rule(ps[first_lab], ps[conf_lab], measure, trim=True)
            ok = full["passed"] and trimmed["passed"]
            book_ok.append(ok)
            n_pass_tests += ok
            f, c = full["first"], full["conf"]
            t_test.append([name, measure, f"{dci(f)} ({f['na']}/{f['nb']}, {f['days']} d)",
                           f"{full['same']}/{full['elig']}", f"{dci(c)} ({c['na']}/{c['nb']}, {c['days']} d)",
                           f"{sg(trimmed['first']['d'])} ({trimmed['same']}/{trimmed['elig']}) / "
                           f"{dci(trimmed['conf'])}", why(full, trimmed)])
            by_year = {y: sg(v) + ("" if ok_ else "*") for y, v, ok_ in full["years"]}
            t_years.append([name, measure] + [by_year.get(y, "-") for y in range(2021, 2027)])
            if ok:
                passes.append(f"* {name}, {measure}: {stability(full, measure)}")
        verdicts.append([name] + ["pass" if o else "fail" for o in book_ok]
                        + ["CANDIDATE" if all(book_ok) else "not a candidate"])

        for (src, book), x in d.groupby(["source", "book"], sort=False):
            vc = x.em_group.value_counts()
            t_fun.append([name, f"{src} / {book}", len(x)] + [int(vc.get(k, 0)) for k in FUNNEL])
        bad = d.non_session[d.em_group == "excl_non_session"].value_counts()
        if len(bad):
            notes.append(f"{name}: " + ", ".join(f"{k} {v}" for k, v in bad.items()))

    body = [
        "### Table 1. Main set: size, CV state shares, Spearman(CV_ratio, move)", "",
        md_table(t_main, ["book", "period", "n", "days", "mean pnl %", "positive", "neutral", "negative",
                          "Spearman"]), "",
        "### Table 2. Primary and price-controlled differences (positive minus negative CV, day-demeaned, "
        "% per trade)", "",
        "First = backtest (forward books) or discovery (backtest-only); confirmation = forward or holdout. "
        "95% day-clustered bootstrap CI; (positive n / negative n, days); only days with both. Years = "
        "first-period years with the same sign as the overall first-period figure. Trim run = abs(pnl) > "
        f"{TRIM_PNL:g}% dropped: first difference (years) / confirmation difference [CI]. The result column "
        "names what failed in the all-trades run.", "",
        md_table(t_test, ["book", "test", "first [CI] (n)", "years", "confirmation [CI] (n)", "trim run",
                          "result"]), "",
        "### Table 3. Verdicts", "",
        md_table(verdicts, ["book", "primary", "price-controlled", "verdict"]), "",
        f"Tests passing: {n_pass_tests} of {2 * len(BOOKS)}; candidate books: "
        f"{sum(v[-1] == 'CANDIDATE' for v in verdicts)} of {len(BOOKS)}.", "",
        "Seed stability and drop-3-days influence of every passing test:", "",
        "\n".join(passes) if passes else "(no passing test, so none run)", "",
        "### Table 4. First-period difference by year (* = year not eligible, fewer than "
        f"{MIN_YEAR_N} trades a side)", "",
        md_table(t_years, ["book", "test"] + [str(y) for y in range(2021, 2027)]), "",
        "## Descriptive only", "",
        "### Table 5. Raw outcomes by CV state: mean pnl % / PF / win rate (n)", "",
        md_table(t_raw, ["book", "period", "positive", "neutral", "negative"]), "",
        "### Table 6. Raw mean pnl % (n) by fixed CV_ratio band", "",
        md_table(t_bands, ["book", "period"] + RATIO_BANDS), "",
        "### Table 7. Disagreement cell: price up since the open (move > 0) but CV negative", "",
        md_table(t_dis, ["book", "period", "n", "share of all", "share of price-up", "raw mean",
                         "raw mean, price up & CV positive", "day-demeaned",
                         "day-demeaned, price up & CV positive"]), "",
        "### Table 8. Entries 09:16-09:29 (separate; day-demeaned within this set)", "",
        md_table(t_early, ["book", "period", "n", "positive share", "raw mean positive (n)",
                           "raw mean negative (n)", "test n", "positive - negative [CI]"]), "",
        "### Table 9. 5-min CV (information only): primary difference using the 5-min state", "",
        "Main-set trades with at least one completed 5-min candle in the 5min store (it ends 2026-08-07, so "
        "forward periods are partly or wholly missing).", "",
        md_table(t_five, ["book", "period", "n with 5-min", "state agrees with 1-min", "test n",
                          "positive - negative [CI]"]), "",
        f"Short trades found in the inputs: {shorts}.", "",
        "### Table 10. Exclusion funnel (every set)", "",
        md_table(t_fun, ["book", "source / book", "total"] + FUNNEL), "",
        "Reasons of the non-session exclusions: " + ("; ".join(notes) if notes else "none") + ".",
    ]
    return "\n".join(body)


def main() -> None:
    ap = argparse.ArgumentParser(prog="entry_measures.cv_study")
    ap.add_argument("--report-only", action="store_true", help="reuse data/entry_measures/*.csv")
    a = ap.parse_args()
    if not a.report_only:
        build()
    text = DOC.read_text(encoding="utf-8")
    begin, end = "<!-- BEGIN GENERATED (entry_measures.cv_study) -->", "<!-- END GENERATED -->"
    head, rest = text.split(begin, 1)
    tail = rest.split(end, 1)[1]
    DOC.write_text(head + begin + "\n" + report() + "\n" + end + tail, encoding="utf-8", newline="\n")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
