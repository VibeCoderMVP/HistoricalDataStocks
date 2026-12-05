"""CLI: python -m breadth_store [--refresh | --check | --at "YYYY-MM-DD HH:MM" --group G]"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from . import common as C


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m breadth_store", description="Per-minute breadth store. "
                                 "No option = full build.")
    ap.add_argument("--refresh", action="store_true", help="only new / changed days plus the last stored day")
    ap.add_argument("--check", action="store_true", help="integrity and freshness checks (read-only)")
    ap.add_argument("--at", help="print the breadth knowable at this IST time, e.g. \"2026-10-01 10:00\"")
    ap.add_argument("--group", default="N200")
    ap.add_argument("--exclude", help="symbol to leave out (with --at)")
    ap.add_argument("--until", type=dt.date.fromisoformat, help="ignore days after this date (testing)")
    ap.add_argument("--store", type=Path, default=C.STORE_DIR, help="store folder (default data/breadth_store)")
    a = ap.parse_args()
    if a.check:
        from .check import check  # noqa: PLC0415
        return check(a.store)
    if a.at:
        from .api import breadth_at  # noqa: PLC0415
        print(breadth_at(a.at, a.group, exclude_symbol=a.exclude, store=a.store))
        return 0
    from .build import build  # noqa: PLC0415
    build(a.store, refresh=a.refresh, until=a.until)
    return 0


if __name__ == "__main__":
    sys.exit(main())
