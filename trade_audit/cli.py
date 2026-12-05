"""
cli.py -- `python -m trade_audit`: audit any trade CSV in the common schema and write AUDIT.md.

Run from the HistoricalDataStocks folder with its venv (needs pyarrow; `uv run` fails here):

    cd D:\\Trading\\HistoricalDataStocks
    .venv\\Scripts\\python.exe -m trade_audit --trades <csv> [--trades <csv2> ...] --label <name> --out <dir>

(from another folder set PYTHONPATH=D:\\Trading\\HistoricalDataStocks).

Input = the common trade schema of `atp_breadth`: required `symbol, entry_minute, entry_price, pnl_pct,
source, book`. `entry_minute` is the tz-aware IST START of the 1-min fill candle (blank = unmatched).
Optional columns switch checks on: `exit_price`, `exit_time`, `exit_reason`, `side`, `tf_minutes`,
`entry_bar_start`, `exit_bar_start` / `exit_time_basis` / `exit_fill`, `entry_time`, `tier`.
A check whose columns are missing is skipped and says so in AUDIT.md.

Checks, per (source, book) set:
  (a) entry-time buckets with day-clustered CIs and big-winner shares
  (b) gap-through hindsight fills: re-price to max(level, candle open) (min for shorts)
  (c) same-bar entry/exit rate and its P&L share
  (d) trades on non-sessions: weekends, Muhurat dates, days with no session in the 1-min store
  (e) duplicate / overlapping same-symbol rows
  (f) price-scale mismatch against the 1-min store
  (g) pnl_pct consistency with entry/exit prices
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from research_stats import SEED, md_table

from . import checks as K
from . import entry_time as ET

REQUIRED = ["symbol", "entry_minute", "entry_price", "pnl_pct", "source", "book"]


def load(paths: list[Path], where: str | None) -> pd.DataFrame:
    parts = []
    for p in paths:
        df = pd.read_csv(p, low_memory=False, float_precision="round_trip")
        miss = [c for c in REQUIRED if c not in df.columns]
        if miss:
            sys.exit(f"{p}: missing required column(s) {miss}")
        df["_file"] = p.name
        parts.append(df)
    df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    if where:
        df = df.query(where, engine="python").reset_index(drop=True)
    return df


def _fmt_ts(s: pd.Series) -> pd.Series:
    return s.dt.strftime("%Y-%m-%d %H:%M").fillna("-")


def example_rows(rows: pd.DataFrame, cols: list[str], n: int = 8) -> str:
    if rows.empty:
        return ""
    r = rows.head(n)
    out = []
    for _, x in r.iterrows():
        out.append([("-" if pd.isna(x[c]) else (f"{x[c]:.4f}" if isinstance(x[c], float) else x[c])) for c in cols])
    return md_table(out, cols)


def ns_table(ns: pd.DataFrame, total_pnl: float, n_set: int) -> str:
    g = (ns.groupby(["ns_day", "ns_reason"]).pnl_pct.agg(["count", "sum", "mean"]).reset_index()
         .sort_values("count", ascending=False))
    rows = []
    for _, r in g.head(15).iterrows():
        wd = pd.Timestamp(r.ns_day).strftime("%a")
        rows.append([r.ns_day, wd, r.ns_reason, int(r["count"]), f"{r['sum']:.1f}", f"{r['mean']:.3f}"])
    t = md_table(rows, ["date", "day", "reason", "trades", "sum pnl %", "mean pnl %"])
    if len(g) > 15:
        t += f"\n\n({len(g) - 15} more dates not shown.)"
    return t


def audit_set(book: str, source: str, df: pd.DataFrame, rng, sessions, holidays, with_gap: bool,
              tf_default: int | None) -> dict:
    """Run every check on one (book, source) set; returns markdown pieces and the glance row."""
    res: dict = {"book": book, "source": source, "n_rows": len(df)}
    md: list[str] = []
    has_min = df.entry_minute.notna() & df.pnl_pct.notna()
    res["n_min"] = int(has_min.sum())
    # ---- (a)(b)(c)
    if has_min.sum() >= 5:
        pre = ET.prep(df, tf_default)
        sec = ET.set_sections(book, source, pre, rng, with_gap, note_basis=True)
        p = pre if not with_gap else sec["df"]
        md.append("#### (a) entry-time buckets, (b) gap-through, (c) same-bar\n")
        md += sec["parts"]
        res["same_n"] = int(p.same_bar.sum())
        res["same_pct"] = float(p.same_bar.mean() * 100)
        tot = p.pnl_pct.sum()
        res["same_pnl_share"] = float(p.loc[p.same_bar, "pnl_pct"].sum() / tot * 100) if tot > 0 else float("nan")
        res["same_pnl_sum"], res["tot_pnl"] = float(p.loc[p.same_bar, "pnl_pct"].sum()), float(tot)
        res["same_basis"] = p.same_bar_basis.iloc[0]
        share = (f"{res['same_pnl_share']:.1f}% of the set's total pnl" if tot > 0 else
                 f"{res['same_pnl_sum']:+.1f} %-points against a set total of {res['tot_pnl']:+.1f}")
        md.append(f"Same-bar trades: {res['same_n']} of {len(p)} ({res['same_pct']:.1f}%), carrying "
                  f"{share} (mean pnl % same-bar "
                  f"{ET.f2(p.loc[p.same_bar, 'pnl_pct'].mean()) if res['same_n'] else '-'} vs other "
                  f"{ET.f2(p.loc[~p.same_bar, 'pnl_pct'].mean())}; basis: {res['same_basis']}).\n")
        if with_gap and "pnl_repriced" in p and p.pnl_repriced.notna().any():
            g = p[p.open_1m.notna()]
            res["gap_n"] = len(g)
            res["gap_share"] = float(g.gap_through.mean() * 100)
            res["mean_logged"] = float(g.pnl_pct.mean())
            res["mean_repriced"] = float(g.pnl_repriced.mean())
            res["edge_lost"] = float((1 - g.pnl_repriced.mean() / g.pnl_pct.mean()) * 100) if g.pnl_pct.mean() > 0 else float("nan")
            e = g[g.bucket == "09:15"]
            if len(e) and e.pnl_pct.mean() > 0:
                res["edge_lost_0915"] = float((1 - e.pnl_repriced.mean() / e.pnl_pct.mean()) * 100)
                res["gap_share_0915"] = float(e.gap_through.mean() * 100)
                res["n_0915"] = len(e)
            ge, gr = g[g.mom < 570], g[g.mom >= 570]
            if len(ge) and len(gr):
                a_log = ge.pnl_pct.mean() - gr.pnl_pct.mean()
                a_rep = ge.pnl_repriced.mean() - gr.pnl_repriced.mean()
                res["early_adv"], res["early_adv_rep"] = float(a_log), float(a_rep)
                res["early_adv_lost"] = float((1 - a_rep / a_log) * 100) if a_log > 0 else float("nan")
            sl = g[g.gap_through]
            md.append(f"Gap-through summary: {res['gap_share']:.1f}% of {len(g)} fills had the entry candle open beyond the level "
                      f"(mean slippage on those {sl.gap_slip_pct.mean():.2f}% of the level); mean pnl % {res['mean_logged']:.3f} as "
                      f"logged -> {res['mean_repriced']:.3f} re-priced (share of the mean edge that was gap-through inflation: "
                      f"{lost(res['edge_lost'])})"
                      + (f"; at 09:15 ({res['n_0915']} trades) {res['gap_share_0915']:.1f}% gapped and {lost(res['edge_lost_0915'])} of the "
                         f"mean edge was inflation" if "edge_lost_0915" in res else "")
                      + (f". Early (<09:30) minus later entries: {res['early_adv']:+.3f} as logged -> {res['early_adv_rep']:+.3f} re-priced"
                         + (f" ({lost(res['early_adv_lost'])} of the early advantage disappears)" if res['early_adv_lost'] == res['early_adv_lost'] else "")
                         if "early_adv" in res else "") + ".\n")
    else:
        md.append("#### (a)-(c) skipped: fewer than 5 rows with an entry_minute.\n")
    if not with_gap:
        reason = "source not in --gap-sources" if "exit_price" in df else "no exit_price column"
        md.append(f"(b) gap-through not run for this set ({reason}).\n")

    # ---- (d)
    ns = K.non_sessions(df, sessions, holidays)
    res["ns_n"] = int((ns.ns_reason != K.SPECIAL).sum())
    res["ns_special"] = int((ns.ns_reason == K.SPECIAL).sum())
    res["ns_pnl"] = float(ns.pnl_pct.sum()) if len(ns) else 0.0
    tot = df.pnl_pct.sum()
    md.append("#### (d) trades on non-sessions\n")
    if len(ns):
        by = ns.ns_reason.value_counts()
        share = f" ({res['ns_pnl'] / tot:.1%} of total pnl)" if tot != 0 else ""
        md.append(f"{len(ns)} of {len(df)} trades ({len(ns)/len(df):.2%}) entered on a weekend, Muhurat date or other non-session: "
                  + ", ".join(f"{k} {v}" for k, v in by.items())
                  + f". Their pnl sum is {res['ns_pnl']:.1f} %-points of the set's {tot:.1f}{share}"
                  + f"; mean pnl {ns.pnl_pct.mean():.3f}% vs {df.pnl_pct.mean():.3f}% overall.\n")
        md.append(ns_table(ns, tot, len(df)) + "\n")
    else:
        md.append("None found.\n")

    # ---- (e)
    do = K.duplicates_overlaps(df)
    res["n_dup"], res["n_overlap"], res["n_rebooked"] = do["n_dup"], do["n_overlap"], do["n_rebooked"]
    md.append("#### (e) duplicate / overlapping same-symbol rows\n")
    md.append("Exact duplicates (same symbol, entry stamp, entry price" + (", exit stamp" if "exit_time" in df else "")
              + f"): {do['n_dup']}. Same entry booked again with a different exit: {do['n_rebooked']}. "
              + "Overlaps (a second same-symbol entry before the previous exit): "
              + (f"{do['n_overlap']}" if "exit_time" in df else "not checked (no exit_time)")
              + ". Overlap is legitimate only for strategies that pyramid or re-enter a live position.\n")
    for lab, rows in (("duplicates", do["dup_rows"]), ("re-booked entries", do["rebooked_rows"]),
                      ("overlaps", do["ov_rows"])):
        if len(rows):
            cols = [c for c in ["symbol", "_en", "entry_price", "_ex", "_prev_exit", "pnl_pct", "exit_reason", "journal_flag"]
                    if c in rows]
            ex = rows.copy()
            for c in ("_en", "_ex", "_prev_exit"):
                if c in ex:
                    ex[c] = _fmt_ts(ex[c])
            md.append(f"First rows of the {lab}:\n\n" + example_rows(ex, cols) + "\n")

    # ---- (f)
    md.append("#### (f) price-scale mismatch vs the 1-min store\n")
    if "close_1m" in df and (df.close_1m.notna().any() or df.day_close.notna().any()):
        sm = K.scale_mismatch(df)
        res["scale_checked"], res["scale_bad"] = sm["n_checked"], sm["n_bad"]
        md.append(f"entry_price / 1-min close of the entry minute, outside [{K.SCALE_LO}, {K.SCALE_HI}]: "
                  f"{sm['n_bad']} of {sm['n_checked']} checkable rows ({sm['n_bad_fallback']} of them have no matched "
                  "entry minute and were compared with that day's median 1-min close).\n")
        if sm["n_bad"]:
            r = sm["rows"].assign(year=lambda x: to_year(x))
            g = (r.groupby(["symbol", "year"]).agg(n=("pnl_pct", "size"), ratio_median=("scale_ratio_chk", "median"))
                 .reset_index().sort_values("n", ascending=False).head(15))
            md.append(md_table([[x.symbol, x.year, x.n, f"{x.ratio_median:.3f}"] for x in g.itertuples()],
                               ["symbol", "year", "rows", "median entry/close"]) + "\n")
    else:
        res["scale_checked"], res["scale_bad"] = 0, 0
        md.append("Not run: no row could be looked up in the 1-min store.\n")

    # ---- (g)
    md.append("#### (g) pnl_pct vs entry/exit prices\n")
    pc = K.pnl_consistency(df)
    if pc is None:
        md.append("Not run: no exit_price column.\n")
        res["pnl_bad"] = None
    else:
        res["pnl_bad"], res["pnl_checked"] = pc["n_gt_tol"], pc["n_checked"]
        md.append(f"pnl_pct vs 100 x side x (exit_price / entry_price - 1), {pc['n_checked']} rows: "
                  f"{pc['n_gt_tol']} differ by more than {K.PNL_TOL} points, {pc['n_gt_10x']} by more than {10 * K.PNL_TOL:g}, "
                  f"{pc['n_gt_1']} by more than 1.0; median abs diff {pc['median_abs']:.5f}, mean signed diff {pc['mean_signed']:+.5f} "
                  f"(pnl_pct minus recomputed).\n")
        if pc["n_gt_tol"]:
            cols = [c for c in ["symbol", "entry_minute", "entry_price", "exit_price", "pnl_pct", "pnl_calc", "pnl_diff", "exit_reason"]
                    if c in pc["rows"]]
            md.append("Largest differences:\n\n" + example_rows(pc["rows"], cols) + "\n")
    res["md"] = md
    return res


def to_year(x: pd.DataFrame) -> pd.Series:
    return K.entry_stamp(x).dt.year


def lost(x: float) -> str:
    """Share of an edge that was inflation; above 100% means the sign flips once re-priced."""
    if x is None or np.isnan(x):
        return "-"
    return "all (sign flips)" if x > 100 else f"{x:.0f}%"


def glance(results: list[dict]) -> str:
    def pct(r, k, d=1):
        x = r.get(k)
        return "-" if x is None or np.isnan(x) else f"{x:.{d}f}%"
    rows = []
    for r in results:
        rows.append([f"{r['book']} ({r['source']})", r["n_rows"], r["n_min"],
                     pct(r, "gap_share"), lost(r.get("edge_lost")), lost(r.get("edge_lost_0915")),
                     lost(r.get("early_adv_lost")), pct(r, "same_pct"), pct(r, "same_pnl_share"),
                     r["ns_n"], r["ns_special"], r["n_dup"], r["n_rebooked"], r["n_overlap"], r["scale_bad"],
                     "-" if r.get("pnl_bad") is None else r["pnl_bad"]])
    return md_table(rows, ["set", "rows", "with entry_minute", "(b) gap-through fills", "(b) mean edge that was gap inflation",
                           "(b) 09:15 mean edge that was gap inflation", "(b) early (<09:30) advantage that disappears", "(c) same-bar", "(c) same-bar share of pnl", "(d) non-session / Muhurat trades", "(d) real weekend-session trades",
                           "(e) duplicates", "(e) re-booked entries", "(e) overlaps", "(f) scale mismatch", "(g) pnl != prices"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m trade_audit", description=__doc__.split("\n\n")[0])
    ap.add_argument("--trades", action="append", required=True, type=Path, help="trade CSV (repeat for several)")
    ap.add_argument("--label", required=True, help="name used in the AUDIT.md title")
    ap.add_argument("--out", required=True, type=Path, help="output folder (created); AUDIT.md goes here")
    ap.add_argument("--where", help="pandas query applied to the concatenated CSVs, e.g. \"not pre_fix_exit_logic\"")
    ap.add_argument("--tf-minutes", type=int, help="bar length when the CSV has no tf_minutes column (check c)")
    ap.add_argument("--gap-sources", default="backtest",
                    help="comma list of `source` values whose fills are resting-level fills to be re-priced "
                         "(default: backtest; forward fills are real and are not re-priced)")
    ap.add_argument("--store", type=Path, default=ET.HDS_1MIN, help="1-min store folder (default HDS data/1min)")
    ap.add_argument("--holidays", type=Path, help="optional file with one YYYY-MM-DD exchange-holiday date per line")
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the bucket-CI bootstrap stream")
    ap.add_argument("--no-store", action="store_true", help="skip every check that reads the 1-min store (b, f, session list)")
    a = ap.parse_args(argv)

    df = load(a.trades, a.where)
    a.out.mkdir(parents=True, exist_ok=True)
    gap_sources = {s.strip() for s in a.gap_sources.split(",") if s.strip()}
    holidays = {ln.strip() for ln in a.holidays.read_text().splitlines() if ln.strip()} if a.holidays else None
    sessions = None if a.no_store else K.reference_sessions(a.store)
    if not a.no_store:
        m = df.entry_minute.notna()
        sub = ET.load_minute_fields(df[m], a.store)
        for c in ("open_1m", "high_1m", "low_1m", "close_1m"):
            df[c] = np.nan
            df.loc[sub.index, c] = sub[c]
        df["day_close"] = np.nan
        need = df.close_1m.isna()
        if need.any():
            df.loc[need, "day_close"] = K.day_median_close(df[need], a.store)
    rng = np.random.default_rng(a.seed)
    order = {"backtest": 0, "forward": 1}
    keys = sorted(df.groupby(["source", "book"]).groups, key=lambda k: (order.get(k[0], 2), k[0], k[1]))
    results = []
    for src, book in keys:
        s = df[(df.source == src) & (df.book == book)].reset_index(drop=True)
        print(f"{src}/{book}: {len(s)} rows", flush=True)
        with_gap = src in gap_sources and "exit_price" in s and not a.no_store
        results.append(audit_set(book, src, s, rng, sessions, holidays, with_gap, a.tf_minutes))
    head = f"""# {a.label}: trade audit

Built {pd.Timestamp.now():%Y-%m-%d %H:%M} by `trade_audit` (`python -m trade_audit`) from {", ".join(f"`{p.name}`" for p in a.trades)}
({len(df)} rows{', filter: ' + a.where if a.where else ''}). Sets = (`source`, `book`) pairs. All checks use the
trades as given: pnl_pct is gross unless the input says otherwise. Bucket CIs are 95% day-clustered bootstraps
(1000 resamples of trading days, one random stream seeded {a.seed} shared by all sets in the order listed).

Checks: (a) entry-time buckets, (b) gap-through hindsight fills re-priced to max(level, candle open) (a candle that opened
more than 0.05% beyond the level counts as gap-through; min for shorts), (c) same-bar entry/exit, (d) non-session trades (weekends and
Muhurat dates; real weekend special sessions are counted apart), (e) duplicate, re-booked and overlapping same-symbol rows, (f) price scale vs the 1-min store (entry_price / entry-minute close outside
[{K.SCALE_LO}, {K.SCALE_HI}]), (g) pnl_pct vs entry/exit prices (tolerance {K.PNL_TOL} points). (b) is run for sources
{sorted(gap_sources)} only: a forward fill is a real fill. Rows without an `entry_minute` (unmatched to the 1-min store) are
outside (a)-(c) and (f) but are still checked by (d), (e) and (g).

## At a glance

""" + glance(results) + "\n"
    body = []
    for r in results:
        body.append(f"## {r['book']} - {r['source']}\n")
        body += r["md"]
    (a.out / "AUDIT.md").write_text(head + "\n" + "\n".join(body) + "\n", encoding="utf-8")
    print("wrote", a.out / "AUDIT.md")


if __name__ == "__main__":
    main()
