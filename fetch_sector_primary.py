"""
LEGACY (2026-12-05): superseded by `trading_core.sectors_build` (python -m trading_core.sectors_build), which writes
the canonical map for every Nifty 200 ever-member into trading_core. This script and sector_primary.csv are frozen
so the committed ATP-sector-breadth studies reproduce byte for byte; do not re-run it to refresh anything.

fetch_sector_primary.py -- build the PRIMARY-SECTOR map (every stock in exactly one sector)
for the "sector ATP breadth" study.

Rules (owner-approved 2026-12-05):
  1. Base = NSE's own classification, one sector per stock: the `Industry` column of NSE's
     Nifty 200 constituent CSV (ind_nifty200list.csv). That column is NSE's "Sector" level
     (~20 groups). Symbols not in the Nifty 200 CSV fall back to the Nifty 500 CSV
     (ind_nifty500list.csv, same column) -- covers ex-members.
  2. Financial Services is split into "Banks" and "Other Financials". NSE's finer levels
     (Industry / Basic Industry) live only in the quote API (industryInfo), which sits behind
     Akamai bot protection and returned 403 to a scripted client on 2026-12-05, so this
     script does NOT call it. Fallback used: Banks = NIFTY BANK U NIFTY PSU BANK members in
     sector_membership.json. nse_industry / nse_basic_industry are therefore blank.
     A name-based sanity check (company name contains "Bank") flags any mismatch.
  3. sector_ok = the primary sector has >= 6 stocks in today's HDS universe
     (symbols/nifty200.txt, == data/atp_1min/*.parquet). Small sectors are NOT merged.
  4. Coverage = HDS universe U every symbol in any ATP-breadth trade CSV
     (<project>/analysis/atp_breadth/**/trades_*.csv). Renames from trading_core's
     index_membership/renames.csv are reported.
  5. The map is STATIC: today's classification applied to 2021-2026. `fetched_on` records
     the fetch date.

Raw downloads are UNTRUSTED data: each goes in its own folder
data/sector_primary_raw/<name>/<YYYY-MM-DD>/ (gitignored via data/), is parsed only with the
csv module, and is validated (header, symbol pattern, row count) before use.

Usage (HDS venv; `uv run` fails here):
    .venv\\Scripts\\python.exe fetch_sector_primary.py               # fetch + write sector_primary.csv
    .venv\\Scripts\\python.exe fetch_sector_primary.py --check-only  # fetch + report drift, write nothing
    .venv\\Scripts\\python.exe fetch_sector_primary.py --use-cache   # no network; newest cached download
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import requests
import truststore

truststore.inject_into_ssl()

HERE = Path(__file__).parent
TRADING_ROOT = HERE.parent
OUT_PATH = HERE / "sector_primary.csv"
UNIVERSE_PATH = HERE / "symbols" / "nifty200.txt"
ATP_DIR = HERE / "data" / "atp_1min"
MEMBERSHIP_PATH = HERE / "sector_membership.json"
RENAMES_PATH = TRADING_ROOT / "trading_core" / "trading_core" / "reference" / "index_membership" / "renames.csv"
RAW_DIR = HERE / "data" / "sector_primary_raw"

SOURCES = {
    "nifty200_csv": "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
    "nifty500_csv": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
}
HEADERS = {"User-Agent": "Mozilla/5.0"}
SLEEP = 1.0
MIN_SECTOR_SIZE = 6
BANK_INDICES = ("NIFTY BANK", "NIFTY PSU BANK")
SYMBOL_RE = re.compile(r"^[A-Z0-9&-]{1,20}$")
MIN_ROWS = {"nifty200_csv": 150, "nifty500_csv": 400}
COLUMNS = ["symbol", "nse_sector", "nse_industry", "nse_basic_industry", "primary_sector",
           "sector_ok", "source", "fetched_on"]


# ---------------------------------------------------------------- download / parse
def _download(name: str, url: str, today: str) -> Path:
    folder = RAW_DIR / name / today
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / url.rsplit("/", 1)[1]
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def _newest_cached(name: str) -> Path | None:
    files = sorted((RAW_DIR / name).glob("*/*.csv"))
    return files[-1] if files else None


def _parse(name: str, path: Path) -> dict[str, dict]:
    """Parse + validate an NSE constituent CSV -> {symbol: {company, industry}}."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rdr = csv.DictReader(fh)
        need = {"Company Name", "Industry", "Symbol"}
        if not need <= set(rdr.fieldnames or []):
            raise ValueError(f"{path}: unexpected header {rdr.fieldnames}")
        out: dict[str, dict] = {}
        for row in rdr:
            sym = (row["Symbol"] or "").strip()
            ind = (row["Industry"] or "").strip()
            if not SYMBOL_RE.match(sym) or not ind:
                raise ValueError(f"{path}: bad row {row}")
            out[sym] = {"company": row["Company Name"].strip(), "industry": ind}
    if len(out) < MIN_ROWS[name]:
        raise ValueError(f"{path}: only {len(out)} rows, expected >= {MIN_ROWS[name]}")
    return out


def load_sources(use_cache: bool, today: str) -> tuple[dict[str, dict[str, dict]], dict[str, Path]]:
    data, paths = {}, {}
    for i, (name, url) in enumerate(SOURCES.items()):
        if use_cache:
            p = _newest_cached(name)
            if p is None:
                sys.exit(f"--use-cache: nothing cached for {name}")
        else:
            if i:
                time.sleep(SLEEP)
            p = _download(name, url, today)
        data[name] = _parse(name, p)
        paths[name] = p
    return data, paths


# ---------------------------------------------------------------- coverage
def read_universe() -> list[str]:
    uni = UNIVERSE_PATH.read_text().split()
    atp = {p.stem for p in ATP_DIR.glob("*.parquet")}
    if set(uni) != atp:
        print(f"WARNING: nifty200.txt vs atp_1min differ: only-txt={sorted(set(uni) - atp)} "
              f"only-atp={sorted(atp - set(uni))}")
    return sorted(set(uni) | atp)


def read_trade_symbols() -> dict[str, set[str]]:
    """symbol -> set of trade-CSV project folders it appears in."""
    out: dict[str, set[str]] = defaultdict(set)
    pats = ["*/analysis/atp_breadth/**/trades_*.csv", "backtesting/*/analysis/atp_breadth/**/trades_*.csv"]
    for pat in pats:
        for f in TRADING_ROOT.glob(pat):
            with f.open(newline="", encoding="utf-8-sig") as fh:
                rdr = csv.DictReader(fh)
                col = "symbol" if "symbol" in (rdr.fieldnames or []) else (
                    "stock" if "stock" in (rdr.fieldnames or []) else None)
                if col is None:
                    continue
                proj = f.relative_to(TRADING_ROOT).parts[0]
                for row in rdr:
                    s = (row[col] or "").strip()
                    if s:
                        out[s].add(proj)
    return out


def read_renames() -> dict[str, str]:
    if not RENAMES_PATH.exists():
        return {}
    with RENAMES_PATH.open(newline="") as fh:
        return {r["old"]: r["new"] for r in csv.DictReader(fh)}


# ---------------------------------------------------------------- build
def build(data, universe, trade_syms, today):
    bank_set: set[str] = set()
    members = json.loads(MEMBERSHIP_PATH.read_text())
    for idx in BANK_INDICES:
        bank_set |= set(members[idx])

    symbols = sorted(set(universe) | set(trade_syms))
    rows, unclassified, flags = [], [], []
    for s in symbols:
        if s in data["nifty200_csv"]:
            src, rec = "nifty200_csv", data["nifty200_csv"][s]
        elif s in data["nifty500_csv"]:
            src, rec = "nifty500_csv", data["nifty500_csv"][s]
        else:
            unclassified.append(s)
            continue
        sector = rec["industry"]
        primary = sector
        if sector == "Financial Services":
            primary = "Banks" if s in bank_set else "Other Financials"
            src += "+bank_split:sector_membership.json"
            is_bank_name = bool(re.search(r"\bBank\b", rec["company"]))
            if is_bank_name != (primary == "Banks"):
                flags.append(f"{s} ({rec['company']}): name says bank={is_bank_name} but primary={primary}")
        rows.append({"symbol": s, "nse_sector": sector, "nse_industry": "", "nse_basic_industry": "",
                     "primary_sector": primary, "sector_ok": None, "source": src, "fetched_on": today})

    uni_counts = Counter(r["primary_sector"] for r in rows if r["symbol"] in set(universe))
    for r in rows:
        r["sector_ok"] = uni_counts[r["primary_sector"]] >= MIN_SECTOR_SIZE
    return rows, unclassified, flags, uni_counts


def write_csv(rows):
    with OUT_PATH.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def diff_vs_existing(rows):
    if not OUT_PATH.exists():
        return ["no existing sector_primary.csv"]
    with OUT_PATH.open(newline="") as fh:
        old = {r["symbol"]: r for r in csv.DictReader(fh)}
    new = {r["symbol"]: r for r in rows}
    out = []
    for s in sorted(set(old) | set(new)):
        if s not in old:
            out.append(f"{s}: new symbol -> {new[s]['primary_sector']}")
        elif s not in new:
            out.append(f"{s}: dropped (was {old[s]['primary_sector']})")
        else:
            for k in ("nse_sector", "primary_sector", "sector_ok"):
                if str(old[s][k]) != str(new[s][k]):
                    out.append(f"{s}: {k} {old[s][k]} -> {new[s][k]}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true", help="report drift/disagreements, write nothing")
    ap.add_argument("--use-cache", action="store_true", help="no network: newest cached download")
    args = ap.parse_args()
    today = date.today().isoformat()

    data, paths = load_sources(args.use_cache, today)
    for n, p in paths.items():
        print(f"{n}: {len(data[n])} rows  <- {p}")

    universe = read_universe()
    trade = read_trade_symbols()
    renames = read_renames()
    rows, unclassified, flags, uni_counts = build(data, universe, trade, today)

    print(f"\nuniverse={len(universe)}  trade-CSV symbols={len(trade)}  "
          f"trade-only (not in universe)={sorted(set(trade) - set(universe))}")
    print(f"unclassified: {unclassified or 'none'}")
    old_names = sorted((set(universe) | set(trade)) & set(renames))
    print(f"symbols using a pre-rename ticker (renames.csv old): {old_names or 'none'}")
    print("bank-split name-check flags:", *(flags or ["none"]), sep="\n  ")

    dis = [(s, data["nifty200_csv"][s]["industry"], data["nifty500_csv"][s]["industry"])
           for s in sorted(set(data["nifty200_csv"]) & set(data["nifty500_csv"]))
           if data["nifty200_csv"][s]["industry"] != data["nifty500_csv"][s]["industry"]]
    print(f"nifty200 vs nifty500 CSV Industry disagreements: {dis or 'none'}")
    print("quote-API (industryInfo) cross-check: NOT RUN (Akamai 403 to scripted clients)")

    print("\nper-sector count (today's universe):")
    for sec, n in sorted(uni_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {sec:36s} {n:3d}  sector_ok={n >= MIN_SECTOR_SIZE}")

    if args.check_only:
        d = diff_vs_existing(rows)
        print(f"\ndrift vs existing sector_primary.csv: {d or 'none'}")
        return 1 if (unclassified or d) else 0
    if unclassified:
        print("\nREFUSING to write: unclassified symbols present")
        return 1
    write_csv(rows)
    print(f"\nwrote {OUT_PATH} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
