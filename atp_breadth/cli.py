"""
cli.py -- `python -m atp_breadth`: own-ATP status and index-tier ATP breadth at every trade's entry
minute, for any intraday strategy, plus the full study report.

Run from the HistoricalDataStocks folder with its venv (needs pyarrow; `uv run` fails here):

    cd D:\Trading\HistoricalDataStocks
    .venv\Scripts\python.exe -m atp_breadth --trades <csv> [--trades <csv2> ...] --label <strategy> --out <dir>

(from another folder: set PYTHONPATH=D:\Trading\HistoricalDataStocks).

For each --trades file it writes `<out>/<stem>_breadth.csv` (the input plus the breadth columns),
runs the self-check (5 random trades recomputed by an independent pandas path), then writes
`<out>/REPORT.md` and `<out>/SELFCHECK.txt`. Sets in the report come from the `source` and `book`
columns of the CSVs (see HistoricalDataStocks/CLAUDE.md, "ATP breadth tool").
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import breadth_at_entry as bae
from . import report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m atp_breadth", description=__doc__.split("\n\n")[0])
    ap.add_argument("--trades", action="append", required=True, type=Path,
                    help="trade CSV (repeat for several); needs symbol, entry_minute, entry_price, "
                         "pnl_pct, source, book")
    ap.add_argument("--label", required=True, help="strategy name used in the report title")
    ap.add_argument("--out", required=True, type=Path, help="output folder (created)")
    ap.add_argument("--selfcheck", type=int, default=5, help="random trades to recompute (0 = off)")
    ap.add_argument("--notes", type=Path, help="markdown file inserted after the report header "
                                               "(strategy-specific findings / caveats)")
    ap.add_argument("--notes-end", type=Path, help="markdown file appended at the end of the report")
    ap.add_argument("--bt-source", default="backtest", help="`source` value that marks backtest rows")
    ap.add_argument("--fw-source", default="forward", help="`source` value that marks forward rows")
    ap.add_argument("--bt-book", help="primary backtest book (default: most trades)")
    ap.add_argument("--fw-book", help="primary forward book (default: most trades)")
    ap.add_argument("--fw2-book", help="secondary forward book, information only (default: next largest)")
    ap.add_argument("--holdout-start", help="optional, backtest-only strategies: YYYY-MM-DD; adds section 8b, "
                                            "the pre-registered discovery (before this date) / holdout test "
                                            "on the primary backtest set")
    ap.add_argument("--holdout-end", help="last holdout date, inclusive (default: end of data)")
    ap.add_argument("--report-only", action="store_true",
                    help="skip enrichment; rebuild REPORT.md from existing <out>/<stem>_breadth.csv files "
                         "(sector mode: SECTOR_REPORT.md from <stem>_sector.csv)")
    ap.add_argument("--group", choices=["tier", "sector"], default="tier",
                    help="tier (default): the index-tier study, REPORT.md. sector: optional sector-breadth "
                         "study on the default main set, writes <stem>_sector.csv, SECTOR_SELFCHECK.txt and "
                         "SECTOR_REPORT.md; reuses <out>/<stem>_breadth.csv when present; never touches "
                         "the default outputs")
    ap.add_argument("--sector-map", type=Path, help="sector mode: `trading_core` (default: the shared "
                                                    "point-in-time trading_core.sectors map) or a legacy "
                                                    "primary-sector CSV (HistoricalDataStocks/sector_primary.csv)")
    ap.add_argument("--sector-restrict", type=Path, help="with --sector-map trading_core: legacy-equivalence mode, "
                                                         "only the symbols of this legacy CSV, with its static "
                                                         "sector_ok (output must equal the CSV run's)")
    a = ap.parse_args(argv)

    stems = [p.stem for p in a.trades]
    if len(set(stems)) != len(stems):
        sys.exit(f"--trades file names must be unique (they name the outputs): {stems}")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.group == "sector":
        from . import sector  # noqa: PLC0415
        sector.run(a)
        return
    enriched = [a.out / f"{s}_breadth.csv" for s in stems]

    sc_lines: list[str] = []
    if not a.report_only:
        for src, dst in zip(a.trades, enriched):
            t0 = pd.Timestamp.now()
            df = bae.load_trades(src)
            print(f"{src}: {len(df)} trades")
            res = bae.enrich(df)
            res.to_csv(dst, index=False)
            print(res["analysis_group"].value_counts().to_string())
            print(f"wrote {dst} ({(pd.Timestamp.now() - t0).total_seconds():.0f}s)")
            if a.selfcheck:
                sc_lines.append(f"{dst.name}:")
                sc_lines += bae.selfcheck(res, a.selfcheck)
        if sc_lines:
            (a.out / "SELFCHECK.txt").write_text("\n".join(sc_lines) + "\n", encoding="utf-8")

    report.build_report(enriched, a.out / "REPORT.md", a.label, notes=a.notes, notes_end=a.notes_end,
                        bt_source=a.bt_source, fw_source=a.fw_source, bt_book=a.bt_book,
                        fw_book=a.fw_book, fw2_book=a.fw2_book, holdout_start=a.holdout_start,
                        holdout_end=a.holdout_end)


if __name__ == "__main__":
    main()
