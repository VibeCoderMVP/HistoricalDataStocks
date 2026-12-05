"""Enrich any common-schema trade CSV with an entry measure: writes <out>/<stem>_<measure>.csv."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import MEASURES, enrich, load_trades, selfcheck


def main() -> None:
    ap = argparse.ArgumentParser(prog="entry_measures", description=__doc__)
    ap.add_argument("--trades", action="append", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--measure", default="cv", choices=sorted(MEASURES))
    ap.add_argument("--selfcheck", type=int, default=5)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    measure = MEASURES[a.measure]
    for p in a.trades:
        e = enrich(load_trades(p), measure)
        e.to_csv(a.out / f"{p.stem}_{a.measure}.csv", index=False)
        print(p, len(e), e.em_group.value_counts().to_dict())
        print("\n".join(selfcheck(e, measure, k=a.selfcheck)))


if __name__ == "__main__":
    main()
