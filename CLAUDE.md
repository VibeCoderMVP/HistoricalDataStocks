# CLAUDE.md — HistoricalDataStocks

> Independent NSE equity OHLCV data store for backtesting.
> No imports from any strategy project. Any project that needs price history
> points at this folder's Parquet files — nothing else required.

---

## What This Is

A self-contained data pipeline for Nifty 200 equity OHLCV history:

| Layer | Source | Lookback | Storage |
|---|---|---|---|
| **Daily** | Dhan `historical_daily_data` | 5 years in 1 API call | `data/daily/{SYMBOL}.parquet` |
| **5min** | Dhan `intraday_minute_data` (interval=5) | 5 years in 88-day chunks | `data/5min/{SYMBOL}.parquet` |
| **1min** | Dhan `intraday_minute_data` (interval=1) | 5 years in 88-day chunks (confirmed live 2026-07-11) | `data/1min/{SYMBOL}.parquet` |
| **Estimated ATP (1min)** | Derived from the 1min store (Dhan's API has no ATP field) | Same as 1min | `data/atp_1min/{SYMBOL}.parquet` — see "Estimated ATP Store (1min)" |
| **Any other TF** | Rolled from 5min | Same as 5min | Not stored — computed on demand |
| **Sector indices (5min)** | Dhan `intraday_minute_data`, `exchange_segment=IDX_I` | 5 years where available, most back to 2021-08 (see below) | `data/sector_5min/{SECTOR_NAME}.parquet` |
| **Sector indices (daily)** | Dhan `historical_daily_data`, `exchange_segment=IDX_I` | 2021-08-31 onward for most; a few from 2023-07 (see below) | `data/sector_daily/{SECTOR_NAME}.parquet` |

Derived TFs (15min, 25min, 75min, 125min, or any N that is a multiple of 5) are
computed by `rollup.py` with session-based bin anchoring at 09:15 IST. No separate
fetch or storage needed. Volume is always **summed** across constituent bars.

---

## Project Layout

```
HistoricalDataStocks/
├── instruments.py    — NIFTY_200 dict: symbol -> Dhan security_id
│                        + SECTOR_INDICES dict: sector name -> Dhan security_id (IDX_I)
├── fetch_daily.py    — Download 5yr daily OHLCV (1 call/symbol)
├── fetch_5min.py     — Download 5yr 5min OHLCV (88-day chunks, resume-safe)
├── fetch_1min.py     — Download 5yr 1min OHLCV (88-day chunks, resume-safe)
├── fetch_sector_5min.py — Download 5yr 5min OHLCV for NSE sector indices (IDX_I segment)
├── fetch_sector_daily.py — Download daily OHLC for NSE sector indices (IDX_I segment)
├── fetch_sector_membership.py — Refresh sector_membership.json from NSE's constituent CSVs
├── sector_membership.json — symbol -> [sector(s)] map (relocated here 2026-08-31; refreshed 2026-12-05)
├── fetch_sector_primary.py — LEGACY builder of sector_primary.csv (superseded by `trading_core.sectors_build`, see "Primary Sector Map")
├── sector_primary.csv — FROZEN legacy map (200 symbols, static sector_ok); canonical map is `trading_core.sectors`
├── rollup.py         — Resample 5min to any N-min TF; session-aligned to 09:15 IST
├── query.py          — Public API: daily(), intraday(), universe_daily(), to_csv()
├── build_atp_1min.py — Estimated intraday ATP per 1min candle from data/1min (--refresh)
├── validate_atp_1min.py — ATP estimate vs real Dhan ATP (VPS bars_1m) + bhavcopy AVG_PRICE
├── atp_breadth/      — shared ATP-breadth-at-entry study tool (`python -m atp_breadth`, see "ATP Breadth Tool")
├── pyproject.toml    — uv-managed dependencies
├── symbols/
│   └── nifty200.txt  — 200 NSE symbols, one per line
└── data/
    ├── daily/        — {SYMBOL}.parquet  (~200 files, ~50 MB)
    ├── sector_5min/  — {SECTOR_NAME}.parquet (13 files, e.g. "NIFTY IT.parquet")
    ├── sector_daily/ — {SECTOR_NAME}.parquet (13 files)
    ├── 5min/         — {SYMBOL}.parquet  (~200 files, ~2-3 GB)
    ├── 1min/         — {SYMBOL}.parquet  (200 files, ~1.4 GB)
    └── atp_1min/     — {SYMBOL}.parquet  (200 files, ~1.9 GB, zstd) + atp_1min_*.csv/.txt reports
```

---

## Initial Data Fetch

**One-time setup (run once, takes ~20 minutes total):**

```
# Step 1 — Daily bars for all 200 symbols (~1 minute)
uv run python fetch_daily.py

# Step 2 — 5min bars for all 200 symbols (~18 minutes)
uv run python fetch_5min.py

# Step 3 (optional) — 1min bars for all 200 symbols (~18 min in API calls;
# ~5x the row count of 5min, so allow more time for parquet writes)
uv run python fetch_1min.py
```

**Incremental refresh (run weekly or before a backtest):**

```
uv run python fetch_daily.py --force          # re-fetch all daily (1 min)
uv run python fetch_5min.py --refresh         # fetch only new 5min bars
uv run python fetch_1min.py --refresh         # fetch only new 1min bars
.venv/Scripts/python.exe build_atp_1min.py --refresh   # then extend the estimated-ATP store
```

`uv run` currently fails in this project (it tries to build it with hatchling, which has no
`packages` config, and the TLS-intercepted pypi fetch also fails) — run scripts with
`.venv/Scripts/python.exe <script>` instead, as `trading_core\INGEST_DAILY_BARS.bat` does.

**`--refresh` bug fixed 2026-12-05 (fetch_5min.py and fetch_1min.py):** the refresh merge appended
new rows without the `symbol` column, so every refreshed bar was stored with a null `symbol`
(RELIANCE's 5min file had 2,240 such rows), and on overlap it kept the older, possibly partial,
bar. Now `symbol` is set before the merge (existing rows re-stamped too, which heals old nulls
on the next refresh) and the re-fetched bar wins. 5min files refreshed before the fix still carry
null-symbol rows until their next `--refresh`; filter on the file name, not the column.

**Single symbol:**

```
uv run python fetch_daily.py --symbol RELIANCE
uv run python fetch_5min.py --symbol RELIANCE
uv run python fetch_1min.py --symbol RELIANCE
```

---

## API Rate Limits (confirmed live 2026-06-28)

| Limit | Value | Notes |
|---|---|---|
| Requests per second | 5 | DH-904 error on 6th rapid call |
| Reset window | 1 second | Instant recovery after 1s |
| Daily TF lookback | 5+ years in single call | No chunking needed |
| 5min TF lookback | 5+ years exist; 90 days per call | DH-905 if window > 90 days |
| Type | Rate-based (req/sec) | NOT quota-based; Monday trading unaffected |

Scripts sleep 0.25s between calls (4 req/sec — safely under limit).

**The 5 req/sec limit is account-wide, not per-process (confirmed live 2026-08-19).**
`fetch_daily.py`'s 4 req/sec budget only accounts for itself — it does not know about
(or coordinate with) any other Dhan-calling process sharing the same
`DHAN_ACCESS_TOKEN`. Running `INGEST_DAILY_BARS.bat`/`fetch_daily.py --force` while any
live fleet poller is also active on Dhan (most commonly `TradingCommodities`' P1C, which
polls MCX every ~4.5min through its own 23:55 session end — see
`trading_core/CLAUDE.md`'s "Daily Bars Store" section for the ingestion pipeline this
feeds) can push the combined call rate over 5/sec and produce real `DH-904 Rate_Limit`
rejections on this script's own calls, even though `fetch_daily.py` itself never
exceeds 4/sec. This is timing-dependent, not deterministic — a run can succeed cleanly
one day and hit rejections the next with no code or config change, purely because the
1-minute fetch window happened to overlap another poller's own burst. See
`bug_fetch_daily_dh904_rate_limit_contention` in project memory for the incident that
surfaced this.

**Fix (2026-08-19): `fetch_one()` now retries up to 3 times (1s backoff) on any
non-success response, and logs Dhan's actual `remarks`/`data` on each failed attempt
and on final give-up** — previously a rejection (rate-limit or otherwise) silently
became `None` → `— FAILED` with zero diagnostic info. This self-heals the common
rate-limit-contention case (confirmed live: every retried symbol from a real
90-failure run succeeded on attempt 2) without needing a cross-process rate
coordinator. A symbol that still fails after 3 attempts is a genuine problem worth a
closer look — re-run `fetch_daily.py --symbol SYMBOL --force` standalone once
contention has cleared, or check the printed error for a different root cause (bad
security_id, auth, etc.).

---

## Using Data in a Backtest

### From any project folder — no imports needed

```python
import duckdb
import pandas as pd

BASE = "D:/Trading/HistoricalDataStocks"

# Daily bars for one symbol
df = pd.read_parquet(f"{BASE}/data/daily/RELIANCE.parquet")

# Full Nifty 200 daily — DuckDB single pass
# NOTE: MOTHERSON has known-corrupted daily data (duplicate rows, see Known
# Limitations below) — excluded here explicitly since this glob bypasses
# query.py's automatic exclusion.
df = duckdb.query(f"""
    SELECT symbol, date, open, high, low, close, volume
    FROM read_parquet('{BASE}/data/daily/*.parquet')
    WHERE date >= '2024-01-01' AND symbol != 'MOTHERSON'
    ORDER BY symbol, date
""").df()
```

### Using query.py (recommended — handles TF rollups)

```python
import sys
sys.path.insert(0, "D:/Trading/HistoricalDataStocks")
from query import daily, intraday, universe_daily, to_csv

# Daily bars
df = daily("RELIANCE", from_date="2023-01-01")

# 125min bars (rolled from 5min, volume summed, 09:15 IST anchored)
df = intraday("RELIANCE", minutes=125)

# 25min bars for a date range
df = intraday("RELIANCE", minutes=25, from_date="2025-01-01", to_date="2025-12-31")

# All 200 symbols — daily (DuckDB pass, returns flat DataFrame with 'symbol' column)
universe = universe_daily(from_date="2024-01-01")

# Export to CSV
to_csv(df, "reliance_125min.csv")
```

### Supported timeframes

| TF | minutes | Bars/day | Notes |
|---|---|---|---|
| 5min | 5 | 75 | Raw Dhan data |
| 15min | 15 | 25 | 3 × 5min |
| 25min | 25 | 15 | 5 × 5min |
| 75min | 75 | 5 | 15 × 5min |
| 125min | 125 | 3 | 25 × 5min; same as MCIC-125 in TradingWebSockets |
| Any N | N | varies | N must be multiple of 5 |

---

## Rollup Details

`rollup.py` uses **session-based binning**, not pandas resample with a fixed origin.

Why: `pandas.resample(origin=...)` drifts for intervals that don't divide 1440
evenly (e.g. 125min: 1440 % 125 = 115 ≠ 0). Each day is binned independently,
anchored to 09:15 IST. Bins: 09:15, 09:15+N, 09:15+2N, ...

Volume aggregation: `SUM` of all constituent 5min volumes. This is required for
any volume-based indicator (VWAP, VWMA, OBV, volume ratio). Confirmed: 5min
volume sum == 25min sum == 125min sum for the same session.

**Non-session and no-trade bars are dropped by `load_5min()` (2026-12-08, `drop_non_session_bars`):** weekend
dates NSE did not open, Muhurat dates, and rows with zero or negative volume. Real weekend sessions are kept. The
dates live in `nse_special_sessions.py` (shared with `trade_audit`); add new Muhurat and weekend dates there.
`query.intraday()` and `rollup()` inherit this. Not covered: code that reads the parquet files directly, and cached
`data/{N}min` files until rebuilt (`precompute_tf.py --force`).

---

## Dhan Date Shift (Daily TF)

Dhan's daily API consistently returns OHLCV for trading date T under a
timestamp one day earlier (T-1). This is documented in
`TradingWebSockets/brokers/dhan.py` (fetch_daily_data docstring).

**Impact for backtesting:**
- Purely technical (indicator-based): **no impact** — all bars shift equally,
  relative analysis is correct
- Event-driven (earnings, dividends, index rebalancing by date): apply +1
  trading day correction before matching dates

The stored `date` column in `data/daily/*.parquet` carries the Dhan-returned
(shifted) date. No auto-correction is applied — be aware when doing date-event work.

**Root cause (confirmed 2026-12-01):** Dhan's daily `timestamp` is IST midnight of the
true trading date (e.g. 2026-11-30 00:00 +05:30). `fetch_one()` parses it with
`pd.to_datetime(..., unit="s")`, which is UTC — 18:30 on the previous day — so every bar
is stamped one day early. Not fixed at the source on purpose:
`trading_core.daily_bars.backfill_from_hds()` compensates with a flat +1 calendar day,
so fixing the parse alone would double-shift the shared store. Fix both together or neither.

**`toDate` is exclusive (confirmed 2026-12-01).** Probe on RELIANCE: `to_date=2026-11-30`
returns bars through 11-27, `to_date=2026-12-01` through 11-30. `fetch_one()` used to pass
`to_date=today`, so today's candle was never requested even after the close; it now passes
tomorrow. Separately, Dhan had not yet published 12-01's daily candle at ~18:10 IST that
day, so an evening `INGEST_DAILY_BARS.bat` run can still end at the previous trading day on
the HDS layer — the bhavcopy row covers today, and the next run overlays the adjusted one.

---

## Authentication

Scripts read Dhan credentials from `D:/Trading/TradingWebSockets/.env`:
- `DHAN_CLIENT_ID`
- `DHAN_ACCESS_TOKEN`

Token is auto-renewed daily at 08:50 IST by Windows Task Scheduler
("DhanTokenCheck") via `D:/Trading/renew_token.py`. No separate `.env` needed
for this project — it reuses TW's token.

If you get `DH-901 Invalid_Authentication`, run:
```
uv run python D:/Trading/renew_token.py --force-new
```

---

## Nifty 500

**Daily TF: DONE (2026-09-08).** `instruments.py::NIFTY_500` (500 symbols, superset of
`NIFTY_200` with identical ids) built from NSE `ind_nifty500list.csv`
(`symbols/ind_nifty500list.csv`) matched against `trading_core/data/dhan_instruments_master.csv`
(NSE / EQUITY / EQ|BE series). `symbols/nifty500.txt` written. `DUMMYHEG` (an NSE placeholder
scrip) dropped → 500 real names, 300 new vs Nifty200.

- Fetch: `uv run python fetch_daily.py --nifty500` (existing 200 files skipped unless `--force`).
  All 300 new fetched clean, 0 failures; 222 have full ~5yr history, 78 are recent IPOs with
  shorter history (expected).
- **Split-adjustment verified**: Dhan's `historical_daily_data` back-adjusts the mid-cap daily
  series exactly as it does large-caps — 64 split/bonus events across 55 of the new 300,
  cross-checked against NSE's own corporate-actions feed (`data/corporate_actions_raw.parquet`),
  every one shows a normal price transition across the ex-date, none shows the split ratio.
  A pure daily-TF backtest on the full Nifty500 is safe.
- Downstream: `trading_core.daily_bars.backfill_from_hds()` globs all `data/daily/*.parquet`, so
  `python -m trading_core.daily_bars backfill-hds <dir>` picks up all 500 with no code change —
  done, DailyBarStore now has full 5yr for the new 300.
- **Refreshed nightly since 2026-11-10**: `trading_core\INGEST_DAILY_BARS.bat` runs
  `fetch_daily.py --force --nifty500`. Before that only the Nifty 200 was refreshed, so the
  other 300 files stopped at 2026-09-08.
- **Symbol renames are not picked up automatically.** `NIFTY_500` is a static snapshot from
  2026-09-08. 2026-12-01: HEG was renamed **HEGAM** (HEG Advanced Materials) on NSE from
  2026-09-22, and its old id `7368` was re-used by Dhan for a currency option, so every nightly
  fetch failed with DH-905 and its adjusted history in the store was frozen at 2026-09-07. Fixed:
  `"HEGAM": "1336"` (Dhan id 1336 carries the continuous 5yr history; closes match the old HEG
  rows). The demerged **HEGRAPHITE** (listed 2026-11-27, BE series) was deliberately NOT added.
  The stale `data/daily/HEG.parquet` (ends 2026-09-07) was left in place. A symbol that fails
  every night with DH-905 is most likely a rename — look it up in
  `trading_core/data/dhan_instruments_master.csv` and the latest bhavcopy.
- Tier tagging: `HurdleCheck/nifty500_symbols.csv` + `load_tiers()` adds an `SMCS` tier
  (Nifty500 − Nifty200, ~300); `PnF_Charts/config/universes.json` got a `nifty_500` set.

**5min TF: NOT done** — deferred by the user 2026-09-08. The blocker
(`bug_hds_5min_daily_split_adjustment_mismatch`) is fixed on read since 2026-10-26 (see
"Intraday Corporate-Action Adjustment"); a Nifty500 5min fetch would also need
`build_intraday_adjustment.py` re-run over the new symbols. `fetch_5min.py` has no
`--nifty500` flag yet.

**TWT cash-market list: 5min DONE for 287 of 288 new symbols (2026-12-12).** The owner's TRADE WITH TRUST quote export
(369 cash symbols; `symbols/twt_cm_stocks.txt`, `instruments.py::TWT_CM_STOCKS`) has 81 names in the Nifty 200, 221 more in the
Nifty 500 and 67 in neither. `fetch_5min_twt.py` fetched 2021-06-28 to 2026-12-11 for the 288 missing from `data/5min` (now 487
files), skipping existing files, and refuses to write a file whose session closes differ from `data/daily` by more than 2%
(guards a stale or reused Dhan id, see the HEG note above). Results: 287 written, **HFCL dropped** (id 21954 returns nothing; the
instrument master lists 21951, not pursued). Caveats:
- **Update 2026-12-12 (same day):** the 67 symbols outside the Nifty 500 now have `data/daily` files (`fetch_daily.py --twt`, Dhan,
  same adjusted source as the rest; 2021-12-12 onward), and `build_intraday_adjustment.py --tf 5min` was re-run over all 487
  (9 of the 67 carry a real factor: MAHSEAMLES x0.5, RAYMOND x0.20 + demerger step, QUESS x0.47, RATNAMANI, SKFINDIA, TRIVENI,
  DBREALTY, MAHLIFE; backup `data/intraday_adjustment_5min.parquet.bak_2026-12-12_pre_twt67`). 11 symbols still show a >35% single-bar
  jump in NTD-TScan and stay excluded from its clean numbers: AFFLE ALOKINDS CESC CGPOWER DBREALTY GPIL IRB KPRMILL MAHLIFE OLECTRA REDINGTON.
- **Refresh set up 2026-12-12:** `fetch_5min.py --refresh --twt` extends all 487 files (Nifty 200 + TWT, ~4 min). The HDS 5min store
  was NOT refreshed nightly before (RELIANCE ended 12-04). `trading_core\REFRESH_HDS_INTRADAY.bat` (5min refresh + adjustment table) and
  `fetch_daily.py --force --twt` are now called from `INGEST_DAILY_BARS.bat` (evening, after the close, from its next run).
  `fetch_5min_twt.py` is still the only way to add a NEW symbol.
- HFCL still missing (id 21954 returns nothing).
- 1min was not fetched for these symbols.

**Nifty 50 index 5min, 2017-04-03 to 2026-12-11** (`data/index_5min/NIFTY 50.parquet`, 181,736 bars, Dhan security id 13,
IDX_I, written 2026-12-12 by a one-off probe in the NTD-TScan study). Dhan serves index 5min back to 2017-04-03 (empty before),
far deeper than the live store `trading_core/data/index_five_min_bars.db` (from 2025-01-01). The columns are the raw Dhan fields
(`timestamp` epoch UTC, `open`..`volume`, `time` IST), not the HDS schema. Not refreshed.

---

## Sector Indices (added 2026-07-12, GapDC-Test sector-correlation build)

> **2026-12-08:** both sector fetches now run every evening via `trading_core\REFRESH_SECTOR_DATA.bat`.
> `fetch_sector_5min.py --refresh` re-reads the last 5 days (it used to keep a half-built last bar and leave
> `symbol` blank on appended rows) and exits 1 on any failure. `fetch_sector_daily.py` now asks for tomorrow
> as `to_date`, keeps history older than its window, and still stamps dates one day early.
> The older notes below about manual refresh and a paused P1 poller are superseded.

Dhan's instrument master (`https://images.dhan.co/api-data/api-scrip-master.csv`)
lists every NSE sector index (NIFTY IT, NIFTY BANK, NIFTY METAL, NIFTY AUTO,
NIFTY PHARMA, NIFTY FMCG, NIFTY REALTY, NIFTY MEDIA, NIFTY PSU BANK, NIFTY
HEALTHCARE, NIFTY CONSUMER DURABLES, NIFTY OIL AND GAS, plus a NIFTY FINANCIAL
SERVICES proxy — see caveat below) under `SEM_EXCH_INSTRUMENT_TYPE=INDEX`,
`SEM_EXM_EXCH_ID=NSE`. This was previously assumed to be unavailable/unresearched
— it is available, and fetchable through the exact same
`dhanhq.intraday_minute_data()` call already used for equities, just with
`exchange_segment="IDX_I"` / `instrument_type="INDEX"` (`dhanhq.dhanhq.INDEX =
'IDX_I'`, a real package constant) instead of `NSE_EQ`/`EQUITY`.

- **security_ids**: `instruments.py`'s `SECTOR_INDICES` dict, 13 sectors.
- **OHLC fetch**: `fetch_sector_5min.py` (sibling to `fetch_5min.py`, same
  chunking/resume-safe logic) → `data/sector_5min/{SECTOR_NAME}.parquet`.
  4 of the 13 sectors (NIFTY FINANCIAL SERVICES proxy, NIFTY HEALTHCARE, NIFTY
  CONSUMER DURABLES, NIFTY OIL AND GAS) only have Dhan history from 2024 onward
  — these are newer index variants, not a fetch failure; trades/analysis before
  each sector's own data-start date should be treated as unknown for that
  sector, not backfilled or assumed flat.
- **Constituent membership** (which equities belong to which sector — separate
  from the OHLC above) comes from NSE's public archive, NOT from Dhan:
  `https://nsearchives.nseindia.com/content/indices/ind_<name>list.csv`, same
  fetch pattern already used once in this repo for `DC-Separate/symbols/
  niftynext50.txt`. **Relocated here 2026-08-31** (was
  `D:\Trading\backtesting\GapDC-Test\symbols\sector_membership.json`,
  project-local — moved once a second consumer, the daily/5min sector bar
  store work, needed the same mapping, per the original file's own "move it
  here if a second project needs it" comment). New
  `fetch_sector_membership.py` (this repo) rebuilds `sector_membership.json`
  (also this repo, sibling to `instruments.py`) from NSE's live CSVs and
  reports drift against the current `symbols/nifty200.txt` universe in the
  same run (`--check-only` to just report, not write) — `GapDC-Test/
  sector_correlation.py` now reads this repo's copy directly, not its own.
  As of the 2026-08-31 refresh: covers 115 of the 200 universe symbols; 85 are
  uncovered (industrials, telecom, power, cement, AMCs, new listings — not
  part of any of these 13 sectors) and 48 rows are stale (mapped symbols no
  longer in the current universe, e.g. delisted/renamed/replaced) — same
  counts as the original 2026-07-12 fetch, confirming NSE's own constituent
  lists genuinely haven't been revised since then (their own reconstitution
  reviews are periodic, not continuous — re-run this script periodically,
  it won't self-trigger). **A same-day refresh does not make a brand-new IPO
  sector-correct instantly** — e.g. HYUNDAI (an auto company) still shows as
  uncovered as of this refresh, because NSE's own NIFTY AUTO constituent list
  predates its listing; that only resolves at NSE's next reconstitution
  review, not by refreshing this script sooner.
  **Filename gotchas** (NSE's URLs aren't perfectly systematic): financial
  services is `ind_niftyfinancelist.csv`, NOT `ind_niftyfinancialserviceslist.csv`;
  `ind_niftyprivatebanklist.csv` does not exist as a standalone file (private
  banks are folded into `ind_niftybanklist.csv`). `fetch_sector_membership.py`
  tries a candidate-slug list per sector and verifies each response actually
  has a `Symbol` column before trusting it — never guesses blind.
- **Caveat — "NIFTY FINANCIAL SERVICES" name mismatch**: Dhan does not expose
  the classic full Financial Services index under that name in `IDX_I`. `NIFTY
  FINSRV25 50` (security_id 469, a newer 25/50-stock derivatives-linked variant)
  is used as the closest available OHLC proxy in `SECTOR_INDICES`, while
  membership still comes from NSE's classic `ind_niftyfinancelist.csv`
  constituent list — the OHLC series and the membership list are not from
  perfectly matching index definitions for this one sector. Re-verify before
  leaning on this sector specifically for anything precision-sensitive.
- **What this does NOT cover**: no pre-market/pre-open (09:00-09:15 IST call
  auction) index data has been investigated or fetched — `intraday_minute_data`
  history above starts from the 09:15 regular session same as equities. No live
  tick subscription for sector indices exists in TradingWebSockets' P1/P2 either
  — this is historical-only, offline-backtest infrastructure so far. See
  `reference_dhan_sector_index_data` and `reference_dhan_premarket_data` in
  project memory for the live/pre-market research thread if picking this up.

**Daily added 2026-08-31** (`fetch_sector_daily.py`, sibling to `fetch_index_daily.py` but
reads `SECTOR_INDICES` instead of `BROAD_INDICES`) → `data/sector_daily/{SECTOR_NAME}.parquet`,
one `historical_daily_data()` call per sector, no chunking needed (unlike the 5min endpoint's
90-day window limit). **Daily history goes back further than 5min for some sectors** — e.g.
NIFTY CONSUMER DURABLES and NIFTY OIL AND GAS have full 2021-08-31 daily history despite only
having 5min data from 2024 onward; Dhan's daily endpoint isn't bound by the same per-index
history-start limit as the 5min intraday one. Live-side counterpart:
`trading_core.sector_daily_bars.SectorDailyBarStore` (`data/sector_daily_bars.db`, backfill-only,
no live poller — see `trading_core/CLAUDE.md`'s own entry).

**5min store found stale 2026-08-31** (last refreshed at its original 2026-07-12 build) — the
same session's sector-data audit found `TradingWebSockets/rest_candle_service.py`'s live sector
poll paused (`POLL_SECTORS=0` since PR-04, no live consumer) and this offline parquet never
re-run since. Caught up via `fetch_sector_5min.py --refresh`, now current through today; also
found the real per-index 5min history-start is 2021-08-04 for most sectors, not just ~5yr as
originally documented.

**Extending coverage**: the same instrument-master CSV has ~100 more niche/
strategy indices (NIFTY INFRA, NIFTYPSE, NIFTY COMMODITIES, etc.) that could
close some of the 85-symbol gap above — re-run the same
filter-by-`SEM_EXCH_INSTRUMENT_TYPE=INDEX` approach, then check NSE for a
matching constituent CSV before assuming one exists.

---

## Primary Sector Map (added 2026-12-05)

> **Canonical map moved to `trading_core.sectors` (2026-12-05)**: all 288 Nifty 200 ever-members since 2021-09-01, point-in-time
> `sector_ok`, builder `python -m trading_core.sectors_build`; docs in `trading_core/CLAUDE.md`. Everything below describes the
> legacy `sector_primary.csv` (frozen, 200 symbols, static `sector_ok`; kept so committed studies reproduce byte for byte).
> `fetch_sector_primary.py` is no longer the builder and `sector_primary.csv` is no longer refreshed.

`sector_primary.csv` puts every stock in exactly ONE sector, for the "sector ATP breadth" study
(share of the traded stock's sector peers above their ATP at the entry minute). It is different
from `sector_membership.json`, which is the multi-index membership of NSE's 13 sector indices
(a stock can be in several, 85 of the 200 are in none).

```
.venv\Scripts\python.exe fetch_sector_primary.py               # fetch + rewrite sector_primary.csv
.venv\Scripts\python.exe fetch_sector_primary.py --check-only  # fetch + report drift, write nothing
.venv\Scripts\python.exe fetch_sector_primary.py --use-cache   # no network, newest cached download
```

**Rules (owner-approved):**
1. Base = NSE's `Industry` column in `ind_nifty200list.csv` (NSE's "Sector" level, ~20 groups) from
   `nsearchives.nseindia.com`. Symbols not in that file fall back to `ind_nifty500list.csv` (same
   column); 7 of today's universe are in that case (ALKEM, COROMANDEL, HUDCO, KPITTECH, SHREECEM,
   TATAELXSI, TATAINVEST: the HDS universe predates the 2026-09-30 Nifty 200 review). Column
   `nse_sector` holds it.
2. `Financial Services` is split into `Banks` / `Other Financials` (`primary_sector`). NSE's finer
   Industry / Basic Industry exist only in the quote API (`industryInfo`), which is behind Akamai
   bot protection and returned 403 to a scripted client (2026-12-05), so it is NOT used and
   `nse_industry` / `nse_basic_industry` are blank. Fallback in force: Banks = members of
   NIFTY BANK U NIFTY PSU BANK in `sector_membership.json` (itself dated 2026-08-31; refresh it
   with `fetch_sector_membership.py` first if banks change). A company-name check ("Bank") flags any
   mismatch; none on 2026-12-05.
3. `sector_ok` = the primary sector has >= 6 stocks in today's HDS universe. Smaller sectors
   (Construction Materials 4, Services 4, Telecommunication 4, Construction 2, Textiles 1) get
   `sector_ok=False`: no sector breadth, and they are never merged into another sector.
4. Coverage = HDS universe (`symbols/nifty200.txt` == `data/atp_1min`) plus every symbol in any
   ATP-breadth trade CSV (`<project>/analysis/atp_breadth/**/trades_*.csv`); on 2026-12-05 the two
   sets are identical (200). No pre-rename tickers appear (`trading_core` `renames.csv` old names).
5. STATIC: today's classification applied to 2021-2026; `fetched_on` is the fetch date. A stock that
   changed sector in the past is not handled. Ex-members outside the 200 are not in the file; the
   script classifies them (N500 fallback) automatically if they ever show up in a trade CSV.
6. Raw downloads are untrusted: `data/sector_primary_raw/<name>/<date>/` (gitignored), parsed with
   `csv` only and validated (header, symbol pattern, row count). The script refuses to write if any
   symbol is unclassified.

**Cross-checks 2026-12-05:** N200 CSV vs N500 CSV Industry: 0 disagreements; Sep-8 vs today's N500
CSV (`symbols/ind_nifty500list.csv`): 0 Industry changes; quote-API comparison NOT possible (403).

---

## How Other Projects Use This

**Pattern A — Read Parquet directly (no dependency):**
Any script anywhere can do `pd.read_parquet("D:/Trading/HistoricalDataStocks/data/daily/RELIANCE.parquet")`.
No imports, no coupling. DuckDB can glob `data/daily/*.parquet` for universe scans.

**Pattern B — Import query.py (one sys.path line):**
```python
sys.path.insert(0, "D:/Trading/HistoricalDataStocks")
from query import daily, intraday
```
This gives access to rollup TFs without duplicating the rollup logic.

**Pattern C — Run as subprocess from a notebook or script:**
```python
import subprocess
subprocess.run(["uv", "run", "--project", "D:/Trading/HistoricalDataStocks",
                "python", "fetch_daily.py", "--symbol", "RELIANCE"])
```

**Do NOT:**
- Import `instruments.py` or copy security IDs into other projects — they must come from here
- Store rolled-up TFs (15min, 25min, etc.) as separate Parquet files — derive them on demand
- Use this project's venv for strategy execution — keep it data-only

---

## Intraday Corporate-Action Adjustment (added 2026-10-26)

Fix for `bug_hds_5min_daily_split_adjustment_mismatch` (SEV1). The intraday parquet is left
untouched (raw ingest target); a per-session **factor table** puts it on the daily store's
adjusted scale, applied on read:

```python
sys.path.insert(0, "D:/Trading/HistoricalDataStocks")
from query import intraday
df = intraday("360ONE", minutes=125, adjusted=True)          # via query.py
from intraday_adjust import apply_intraday_adjustment          # or on any frame you loaded
df = apply_intraday_adjustment(df, symbol="360ONE", tf="5min")  # tf="1min" for 1min data
```

- **Why reconcile to daily, not apply NSE ratios:** the "raw" intraday is not consistently raw —
  Dhan returned some events already adjusted at fetch time (RELIANCE 2024 bonus, POWERGRID 2021
  bonus) and others not (360ONE, IOC, SRF...). `factor = daily_high / intraday_high` per session
  (+1-day daily date fix), constant within a corporate-action segment (e.g. 360ONE 0.25000,
  BSE 0.33333, IOC 0.66667, ITC demerger 0.94600). Boundaries land on the NSE ex-date.
- Sessions before the daily store's first date (2021-06-28..10-26) use NSE ratios from
  `confirmed_splits.json`, only where the stored bars show the unadjusted jump (SRF, APLAPOLLO).
- **Rebuild after every 5min/1min refresh that crosses a new corporate action:**
  `.venv/Scripts/python.exe build_intraday_adjustment.py --tf 5min` (and `--tf 1min`), then
  `validate_intraday_adjustment.py --tf 5min`. Output: `data/intraday_adjustment_<tf>.parquet`
  (+ `_segments.csv` audit, `_validation.csv`). Sessions newer than the table get factor 1.0.
- Validated 2026-10-26: daily/intraday ratio spread >1.3x went 8 symbols -> 1 (MOTHERSON); 71/78
  NSE events clean after adjustment; 360ONE's remaining +10.47% bonus-day gap equals Kite's
  independently adjusted gap (a real move). 125min rollup-then-adjust == precomputed-then-adjust.
- **Still excluded:** MOTHERSON (corrupt daily reference -> not in the table). NMDC 2022-10-27
  and GMRAIRPORT 2022-01-11 demergers are unadjusted in the *daily* store too, so both stores
  agree but the price series carries the demerger gap.
- Volume is not adjusted (daily volume isn't either). Default `adjusted=False` keeps existing
  callers unchanged — consumers must opt in and can then drop the 11+5 symbol exclusions
  (except MOTHERSON).

---

## Estimated ATP Store (1min) (added 2026-12-05)

Dhan's "ATP" (average traded price) = the day's cumulative VWAP since the first trade. The live
feed carries it; Dhan's historical API does not, so `build_atp_1min.py` reconstructs it from
`data/1min` for the 5-year ATP-breadth study (how many stocks close each minute above their ATP).

```
.venv/Scripts/python.exe build_atp_1min.py              # full rebuild (~5 min, 200 symbols)
.venv/Scripts/python.exe build_atp_1min.py --refresh    # after fetch_1min.py --refresh: new days only
.venv/Scripts/python.exe validate_atp_1min.py           # re-run both checks (~8 min)
```

**Store:** `data/atp_1min/{SYMBOL}.parquet` (zstd, ~1.9 GB), 200 symbols (the current Nifty 200
`data/1min` set), 2021-07-12 .. 2026-12-04, 251,028 symbol-days. Columns: `time` (IST tz-aware,
candle START, same moment as the 1min store's `timestamp`), `timestamp` (int epoch s UTC, joins to
`data/1min`), `close`, `volume`, `cum_vol`, `atp_est`. **`atp_est` is the value at the candle's
CLOSE** (time + 1 min), the moment the live `bars_1m` reads Dhan's ATP. It is NaN only on
zero-volume pre-open candles. `--refresh` recomputes from the last stored day inclusive, so a
partial day is healed (verified: refresh output == full build, byte for byte).

**Estimator:** `atp_est = cumsum(tp * vol) / cumsum(vol)` per day, `tp = (O+H+L+C)/4`. Three
candidates were declared up front (hlc3, ohlc4, close); ohlc4 had the lowest median error vs
real ATP (rule fixed before looking) and also wins on the bhavcopy check. Prices are on the raw
1min scale: the corporate-action factor (`intraday_adjust.py`) is one constant per session, so
VWAP of adjusted bars = factor x VWAP of raw bars, and `close / atp_est` is scale-free.

**Session rules:** pre-open candles (< 09:15, only in 2021-22 data) included; post-close candles
(>= 15:30, 2021-22 data) excluded. Post-CAS (2026-08-03) F&O stocks have no Dhan candles after
15:14 (and Dhan sends no ticks for the auction), so their ATP ends at the 15:14 candle; non-F&O
stocks run to 15:29. The data itself defines the session, so no F&O list is needed (IREDA,
BAJAJHLDNG, ENRIN, COROMANDEL switch mid-period and are handled). Skipped days, listed per symbol
in `skipped_days`: Muhurat sessions (first candle >= 12:00) and Dhan source artefacts (2021-08-06's
single 15:59 candle; Saturdays 2021-08-07, 2022-04-09, 2022-04-30 with ~150-250 candles from
~11:15 and no NSE session). Real weekend sessions (2024-01-20, 2024-03-02, 2024-05-18,
2025-02-01, 2026-02-01) start 09:15 and are kept.

**Validation A — vs real Dhan ATP** (VPS_Scanner `bars_1m`, WebSocket Quote packets, 8 weekdays
2026-11-09..19, 199 symbols, 534,325 stock-minutes; 8 symbol-days dropped on price scale).
Sign = (close >= ATP), estimate side uses the HDS close, real side the `bars_1m` close:

| tp | median err | p95 | p99 | sign agree | sign agree, same close |
|---|---|---|---|---|---|
| **ohlc4** | **0.0102%** | 0.058% | 0.116% | **98.15%** | 98.51% |
| hlc3 | 0.0109% | 0.062% | 0.122% | 98.11% | 98.48% |
| close | 0.0177% | 0.094% | 0.197% | 97.21% | 97.48% |

ohlc4 by time of day (candle start): 09:15 0.073% / 86.3% sign · 09:16-19 0.045% / 90.3% ·
09:20-29 0.028% / 94.7% · 09:30-59 0.018% / 96.7% · 10:00-11:59 0.012% / 98.0% · 12:00-13:59
0.009% / 98.8% · 14:00-15:14 0.008% / 98.9%. From 09:30 on: 98.4%; from 10:00 on: 98.5%.
By tier: Nifty50 0.0086% / 98.0% · NiftyNext50 0.0105% / 98.1% · Rest200 0.0108% / 98.2%.
Sign agreement by distance |close - atp_est| / atp_est: <=0.02% (3.3% of minutes) 68.5% ·
0.02-0.05% (5.0%) 89.4% · 0.05-0.1% (8.0%) 97.4% · 0.1-0.2% (15.1%) 99.6% · >0.2% (68.6%)
99.96-100%. Worst symbols (median err): LGEINDIA 0.061%, TATAINVEST 0.051%, IDEA 0.045%.

**Acceptance (median <= ~0.05% AND sign >= 98%): PASS overall** (0.0102%, 98.15%), but sign
agreement is below 98% before ~10:00 and only 86% in the first minute.

**Validation B — end of day vs NSE bhavcopy AVG_PRICE** (every `D:/Trading/BhavCopy` file,
476 sessions 2025-01-01..2026-12-04, 200 symbols, 90,040 symbol-days). Expected AVG_PRICE =
`(atp_end x V + CLOSE_PRICE x (TTL_TRD_QNTY - V)) / TTL_TRD_QNTY` with V = the day's 1min volume
(closing-auction / post-close trades are at CLOSE_PRICE; see memory
`reference_dhan_atp_vs_nse_avg_price`). ohlc4: median **0.0065%**, p95 0.036%, p99 0.080%,
97.4% within 0.05% (pre-CAS 0.0063%; post-CAS F&O 0.0073%; post-CAS non-F&O 0.0077%). Real Dhan
ATP through the same formula: 218/218 within 0.023%. Without the auction correction, post-CAS F&O
`atp_end` alone is off by a median 0.013%. 3,192 symbol-days were excluded because the 1min history
is Dhan-adjusted for a later split (both day high and low off by an exact ratio: TRENT, KOTAKBANK,
MCX, HDFCAMC, TATAINVEST, PIDILITIND, ADANIPOWER, HDFCBANK, NESTLEIND, ... ~20 symbols); this is
a price-scale difference, not an ATP error.

**Where the error comes from (and why it was not tuned away):**
- **Pre-open trade missing.** Dhan's live ATP and cumulative volume include the 09:08 pre-open
  auction trade (RELIANCE 2026-11-18: live 09:15 volume 265,435 vs HDS 231,108; the 34,327
  difference equals the whole-day volume gap). The HDS 1min data has no pre-open volume except
  on a few 2021-23 days (RELIANCE: 186 pre-open candles, only 24 with volume), so the estimate
  starts without it. That error is largest in the first minutes and
  decays as volume accumulates. It cannot be fixed from 1min data (pre-open volume is not in
  it), so no correction was fitted.
- **Intra-candle distribution.** One tp per candle approximates where inside the bar the volume
  traded. This matters most for the large, wide 09:15-09:20 candles that dominate early
  cumulative volume.
- **Reference noise.** `bars_1m` candles are cut by packet arrival, a few seconds behind the
  exchange minute: its close equals the HDS close in only 71% of minutes, and the alignment test
  cannot tell "this candle's close" from "the previous one's" (0.0109% vs 0.0107%). Some sign
  disagreements are this timing difference, not ATP error ("same close" column).

**For downstream breadth work:** treat 09:15-09:29 (and ideally to 09:59) as unreliable for
per-stock above/below-ATP, and count a stock within ~0.05% of `atp_est` as "at ATP"/uncertain
rather than forcing a side. Above a 0.1% distance the side agrees >=99.6%.

**Coverage:** `data/atp_1min_coverage.csv` (first/last date, days, missing days vs the store
calendar, skipped days). 171/200 start 2021-07-12; later starts are listings, plus two with short
Dhan history (ADANIPOWER from 2024-03-18, TATAINVEST from 2024-06-03). 26 symbols have missing
days, mostly 1-3 early-Aug-2021 days; large gaps: PATANJALI 356, ATGL 112, ADANIENSOL 102,
CGPOWER 74, COCHINSHIP 63 (missing in Dhan's 1min source).
**Former members not covered (accepted gap, not fetched):** `data/atp_1min_uncovered_members.csv`.
88 of the 288 Nifty 200 ever-members over 2021-09-01..2026-10-10 (`trading_core.index_membership`)
have no 1min data (HDFC, ZEEL, BANDHANBNK, ACC, IGL, PETRONET, TORNTPOWER, ...). Seven of the 88
are CURRENT members added at the 2026-09-30 review (APARINDS, HINDCOPPER, LICI, MAHABANK, MEESHO,
NLCINDIA, VAML): `instruments.py::NIFTY_200` predates that review, and still holds 7 names that
left then (ALKEM, COROMANDEL, HUDCO, KPITTECH, SHREECEM, TATAELXSI, TATAINVEST). The store is
the HDS Nifty 200 list, not a point-in-time universe, so a historical breadth series is
survivorship-biased: gate each day's count on `index_membership.members_on("N200", day)`.

---

## ATP Breadth Tool (added 2026-12-05)

Shared home of the "ATP breadth at entry" study first built for DCVWAP
(`DCVWAP/analysis/atp_breadth/`, commit c652863, independently validated). For any intraday
long strategy's trade list it answers: at the minute of each entry, was the traded stock above its
own ATP, and what share of its index-tier peers were? Reads `data/atp_1min` (estimated ATP, see
above), `data/1min` and `trading_core.index_membership` (point-in-time tiers). Package:
`atp_breadth/` (`breadth_at_entry.py` enrichment + self-check, `report.py` REPORT.md,
`entry_minute.py` helper, `cli.py`).

**Run** (HDS venv, from this folder; `uv run` fails here; ~1 min per 40k trades, ~6 min for the
DCVWAP pair):

```
cd D:\Trading\HistoricalDataStocks
.venv\Scripts\python.exe -m atp_breadth --trades <csv> [--trades <csv2> ...] --label <strategy> --out <dir>
    [--notes front.md] [--notes-end end.md] [--selfcheck 5] [--report-only]
    [--bt-source backtest] [--fw-source forward] [--bt-book B] [--fw-book B] [--fw2-book B]
    [--holdout-start YYYY-MM-DD [--holdout-end YYYY-MM-DD]]
```

From another folder set `PYTHONPATH=D:\Trading\HistoricalDataStocks`.

**Input schema** (one row per round trip, long side; several CSVs may be given):

| Column | Required | Meaning |
|---|---|---|
| `symbol` | yes | NSE symbol as in `data/1min` / `data/atp_1min` |
| `entry_minute` | yes | **tz-aware ISO, IST**, START of the 1-min candle in which the fill happened (e.g. `2026-11-09T10:12:00+05:30`). Blank = unmatched (reported as `excl_unmatched`). A string without UTC offset is rejected. |
| `entry_price` | yes | fill price (checked against the entry minute's range / scale) |
| `pnl_pct` | yes | gross P&L, % of entry (no costs) |
| `source` | yes | `backtest` or `forward` (override with `--bt-source/--fw-source`); other values are reported as extra sets |
| `book` | yes | variant label, e.g. `30min_intraday`; each (source, book) is one set in the report |
| `tier` | optional | `Nifty50` / `NiftyNext50` / `Rest200` / `NonMember` / `NA`; computed on the entry date from `index_membership` if absent |
| `n200_member` | optional | bool; derived from `tier` if absent |
| `exit_time`, `fill_rule`, other columns | optional | carried through to the enriched CSV untouched |

**Sets in the report:** primary backtest set = the `--bt-source` book with most trades (or
`--bt-book`); primary forward set = same for `--fw-source` (or `--fw-book`); the next forward book
(or `--fw2-book`) is a secondary, information-only set. Every other (source, book) is still
tabulated. The candidate test (section 8) needs both a backtest and a forward set; without both it
is skipped with a note and the rest still runs. Set labels drop a trailing `_intraday`.

**Output** in `--out`: `<stem>_breadth.csv` per input (input + 21 columns: `own_status`,
`own_dist_pct`, `fill_status`, `breadth_tier`, `peers_*`, `coverage`, `breadth_n200`, `n200_*`,
`early`, `analysis_group`, ...; column meanings in `DCVWAP/analysis/atp_breadth/README.md`),
`REPORT.md`, `SELFCHECK.txt`. `--notes` / `--notes-end` are optional markdown files inserted after
the header / appended at the end: put strategy-specific findings and caveats there, never in the
code (DCVWAP's are `DCVWAP/analysis/atp_breadth/notes_front.md` and `notes_end.md`).

**Rules (fixed, do not re-tune):** reference = previous COMPLETED 1-min candle (`time <=
entry_minute - 1 min`, same day, carried forward); pre-open candles (< 09:15) never a reference;
status = close vs `atp_est`, within +-0.05% = "at"; peers = point-in-time members of the traded
stock's own tier (N50 / NN50 / R200) minus the stock itself, "at" peers in the denominator only; main
set excludes 09:15 fills, other no-prior-candle trades, scale mismatches (entry_price / 1-min close
outside [0.8, 1.25]), entries 09:16-09:29 (`early`), tier coverage < 80% (`low_coverage`),
NonMember / NA tiers. Report: exclusion funnel, own-status mix, fixed breadth bands, own x tier
2x2, per tier, per-year stability, tier vs N200, day-clustered bootstrap (2000 resamples), the
pre-registered candidate rule plus the abs(pnl) > 8% sensitivity run, N200 coverage by year.
`SELFCHECK.txt` = 5 random trades recomputed through an independent plain-pandas path (the run
aborts on a mismatch). The ATP estimate is unreliable before ~10:00 (sign agreement 86-95% before
09:30), and the store only holds today's 200 HDS symbols: read the coverage tables before trusting
a backtest year.

**Deriving `entry_minute` from a TF-bar entry** (most strategies only know the bar):

```python
from atp_breadth.entry_minute import attach_entry_minute   # run with HDS on sys.path
trades = attach_entry_minute(trades, bar_start_col="entry_bar_start",   # START of the fill bar, IST
                             tf_minutes=30,                 # int, or name of a column
                             fill_rule="touch_high_ge_level")  # or retest_low_le_level / bar_close, or a column
trades.to_csv("trades.csv", index=False)                    # entry_minute is now tz-aware ISO
```

`touch_high_ge_level` = first 1-min candle in the bar with high >= entry_price (long breakout);
`retest_low_le_level` = first with low <= entry_price (retest of a level from above); `bar_close` =
last candle of the bar. Unmatched trades get a blank entry_minute and `entry_time_basis` =
`unmatched_*`. Same logic as `DCVWAP/analysis/atp_breadth/extract_trades.py` (verified identical on
all 2,663 DCVWAP forward trades).

**Equivalence (2026-12-05):** the tool re-run on DCVWAP's `trades_backtest.csv` (38,375 rows) and
`trades_forward.csv` (2,663 rows) reproduces the enriched CSVs byte for byte (0 differing cells) and
every table number of the original REPORT.md; only prose/labels differ.

**Optional holdout test (added 2026-12-05, for backtest-only strategies):** `--holdout-start` (and
`--holdout-end`, inclusive) adds section 8b: the primary backtest main set is split into discovery
(entries before the start) and holdout, and the same ten comparisons are run with discovery in the
backtest role and holdout in the forward role (`report.holdout_section`, reusing `evaluate()`):
CANDIDATE only if (a) the discovery difference has the same sign in >= 2/3 of the discovery years with
>= 30 trades per group, (b) the holdout difference has the same sign and its day-cluster bootstrap 95%
CI excludes 0, (c) both again after dropping abs(pnl) > 8% trades. The holdout breakdown is by quarter.
Without the flags the output is unchanged: DCVWAP re-run after the change is byte-identical
(enriched CSVs and REPORT.md except the "Built" timestamp line). Same commit: `breadth_dist` no longer
divides by zero when a tier has no trades in a set (forward books of a single-tier universe such as
DC-Separate's NiftyNext50). Fleet-wide results: `D:\Trading\docs\ATP_BREADTH_SUMMARY.md`.

**Optional sector mode (added 2026-12-05, `atp_breadth/sector.py`):** `--group sector --sector-map
trading_core` (default when the flag is omitted: the shared `trading_core.sectors` map, point-in-time `sector_ok`; a legacy CSV path such as
`sector_primary.csv` still works and reproduces every committed result; `--sector-restrict sector_primary.csv` = legacy-equivalence mode) (same `--trades/--out/--label/--bt-book/--fw-book/--holdout-*` flags). Starts from the
default main set: reuses `<out>/<stem>_breadth.csv` when present (checked row by row against the input; else
the default enrichment runs in memory, not written) and writes `<stem>_sector.csv` (key columns + `primary_sector`,
`sec_up/at/dn/n`, `sec_members`, `n200_unclassified`, `sec_coverage`, `breadth_sector`, `rel_sector_pts`,
`sector_group`), `SECTOR_SELFCHECK.txt`, `SECTOR_REPORT.md` and `sector_result.json`. Never touches REPORT.md
or the breadth CSVs. Rules (pre-registered, quoted verbatim in each SECTOR_REPORT.md): sector peers = same
`primary_sector`, PIT N200 member on the entry date, data at the reference minute, self excluded;
R = sector breadth - N200 breadth (points); sector_not_ok, < 5 peers (thin) and coverage < 80% reported
separately; primary test = R >= 0 vs R < 0 on day-demeaned pnl (day mean over the set's main-set trades),
days with both sides only, day-cluster bootstrap; candidate rule with year test, confirmation CI, abs(pnl)
> 8% rerun, materiality 0.05%/trade, 40-seed stability and a drop-3-days influence check. Limitation of the legacy CSV: it
holds today's 200 symbols only, so former members are never in the coverage denominator and the 80%
coverage rule never fires (the trading_core map has no such gap). Default-mode output verified byte-identical after the change (DCVWAP and
DCSEP-30 re-runs). Example (DCVWAP; other books: `run_breadth_study.py --sector` in their folders):

```
.venv\Scripts\python.exe -m atp_breadth --group sector --sector-map sector_primary.csv --label DCVWAP ^
    --trades D:\Trading\DCVWAP\analysis\atp_breadth\trades_backtest.csv ^
    --trades D:\Trading\DCVWAP\analysis\atp_breadth\trades_forward.csv --out D:\Trading\DCVWAP\analysis\atp_breadth
```

Fleet-wide result: `D:\Trading\docs\ATP_SECTOR_BREADTH_SUMMARY.md` (no candidate).

---

## Trade Audit + research_stats (added 2026-12-05)

`trade_audit/` is the general audit of ANY trade CSV in the common schema (the `atp_breadth` input schema);
`research_stats/` is the one small module holding the fleet's pre-registered evaluation conventions, imported
by `atp_breadth` (report.py, sector.py) and `trade_audit`. Built from the ATP-breadth study, where the
checks found that about 60% of DCVWAP's early-entry backtest edge was gap-through inflation.

```
cd D:\Trading\HistoricalDataStocks
.venv\Scripts\python.exe -m trade_audit --trades <csv> [--trades <csv2> ...] --label <name> --out <dir>
    [--where "<pandas query>"] [--tf-minutes N] [--gap-sources backtest] [--holidays file] [--no-store]
```

Writes `<out>\AUDIT.md` (an "at a glance" table, then per (source, book) set):
(a) entry-time buckets (09:15 | 09:16-09:29 | 09:30-09:59 | 10:00-10:59 | 11:00-12:59 | 13:00-15:14) with
day-clustered 95% CIs and big-winner shares; (b) gap-through hindsight fills, re-priced to max(level, entry
candle open) (min for a `side` = short), a candle counting as gap-through when it opened > 0.05% beyond the
level, run for `--gap-sources` (default backtest: forward fills are real); (c) same-bar entry/exit rate and its
P&L share; (d) trades on non-sessions: weekends, Muhurat dates (2021-2026 in `nse_special_sessions.MUHURAT`, add new
years), days with no regular session in the 1-min store (six reference symbols), entry clock outside 09:15-15:30,
plus `--holidays`. Real NSE weekend sessions (2024-01-20, 2024-03-02, 2024-05-18, 2025-02-01, 2026-02-01,
`nse_special_sessions.WEEKEND_SESSIONS`, add new ones) are counted apart; 2021-08-07, 2022-04-09, 2022-04-30 are Dhan artefacts
with no NSE session, and the 1-min store does contain candles for them; (e) exact duplicates, the same entry booked
twice with different exits, and overlapping same-symbol rows; (f) price scale vs the 1-min store
(entry_price / entry-minute close outside [0.8, 1.25], the TECHM case; rows without a matched minute are compared
with that day's median 1-min close); (g) pnl_pct vs exit_price / entry_price.
Same-bar convention for backtest rows without `exit_bar_start`: `exit_time` is read as the exit bar's END stamp
(unless `exit_time_basis` / `exit_fill` marks a bar start), so write `exit_bar_start`.
Required columns as for `atp_breadth`; `exit_price`, `exit_time`, `exit_reason`, `side`, `tf_minutes`,
`entry_bar_start`, `exit_bar_start` are optional and switch checks on (a skipped check says so). Rows without an
`entry_minute` are outside (a)-(c) but still go through (d)-(g). Bucket CIs draw from ONE random
stream (seed 20261205) shared by all sets in the order listed, so a set's CI depends on the sets before it; point
numbers do not. `D:\Trading\tools\entry_time_check.py` (-> `docs\ATP_ENTRY_TIME_CHECK.md`) is now a thin wrapper over
`trade_audit.entry_time` and regenerates the doc byte-identically. Per-book audits: `AUDIT.md` next to each
book's `REPORT.md` (list in `D:\Trading\docs\ATP_BREADTH_ROLLOUT.md`). Backtest scaffold rule: new backtests emit
this schema directly (`backtesting\STRATEGY_TESTING_SCAFFOLD.md` section 1b).

`research_stats` (constants + helpers; no strategy knowledge): `DayBoot` (day-clustered bootstrap, 2000 draws,
seed 20261205), `day_mean_ci`, `year_stability` / `year_rule_ok` (>= 2/3 of years with >= 30 trades per group
agree), `holdout_split`, `trim` (abs(pnl) > 8% sensitivity run), `MATERIAL` = 0.05 %/trade, `seed_stability` (40
seeds), `influence` (drop the 3 most influential days), `demean` (within-day). Changing a default changes every
study that imports it: after any edit re-run DCVWAP default + sector mode into a temp folder and diff against
the committed outputs (the atp_breadth refactor onto research_stats was proven byte-identical this way).

---

## Entry Measures (added 2026-12-06)

`entry_measures/` evaluates a per-stock measure at each trade's entry reference candle (last completed candle
before `entry_minute`, same day, 09:15 on) for any trade CSV in the common schema. 1-min is primary, 5-min is
computed alongside. First measure: `cv.py`, the owner's Cumulative Volume (close > open adds the candle's
volume, close < open subtracts it; `cv_ratio` = CV / total volume; `move_pct` = price change since the 09:15 open).

```
cd D:\Trading\HistoricalDataStocks
.venv\Scripts\python.exe -m entry_measures --trades <csv> --out <dir> [--measure cv] [--selfcheck 5]
.venv\Scripts\python.exe -m entry_measures.cv_study [--report-only]     # the 8-book study
```

A new measure = one module with `NAME`, `COLUMNS`, `KEY`, `per_candle(candles)` and `plain(rows)` (self-check),
listed in `MEASURES`. Output adds `<column>_1m` / `_5m` and `em_group` (main / early / exclusion reason). Vendor
volume defects are repaired on read (`clean_volume`: 2^32 wrap, other negatives = 0). Study outputs: enriched CSVs
in `data/entry_measures/` (gitignored); result `D:\Trading\docs\CV_AT_ENTRY_SUMMARY.md` (2026-12-06: no candidate,
0 of 8 books). The ATP-breadth and trade-audit helpers it imports are unchanged.

---

## Breadth Store (added 2026-12-06)

`breadth_store/` keeps per-minute market and sector breadth (stocks above / at / below their own ATP) as a stored
table, so "how was the market / Banks at 10:00" is a lookup, not a recompute over ~1.9 GB of per-stock files.
Output: `data/breadth_store/` (gitignored, ~23 MB; 1,299 sessions 2021-09-01..2026-12-04, 11.6M rows). **Not wired
into any monitor or bat.**

```
cd D:\Trading\HistoricalDataStocks
.venv\Scripts\python.exe -m breadth_store --refresh      # new / changed days + the last stored day (~1 min)
.venv\Scripts\python.exe -m breadth_store                # full rebuild (~2 min)
.venv\Scripts\python.exe -m breadth_store --check        # invariants + staleness (~40 s)
.venv\Scripts\python.exe -m breadth_store --at "2026-10-01 10:00" --group Banks [--exclude SBIN]
.venv\Scripts\python.exe -m breadth_store.verify [--trades <atp_breadth *_breadth.csv>]   # independent recompute
```

Estimated-source days appear only after `fetch_1min.py --refresh` + `build_atp_1min.py --refresh`; real-source days
need neither. Today is built only after 15:35 IST.

**API** (other folders: `PYTHONPATH=D:\Trading\HistoricalDataStocks`; needs pandas + pyarrow):

```python
from breadth_store import breadth_at, series, day_table, symbol_status, days
breadth_at("2026-10-01 10:00", "N200")                    # dict or None: up/at/dn/n_with_data/members/pct_up/coverage
breadth_at(entry_minute, "NN50", exclude_symbol="DLF")    # a trade's peers, no look-ahead
series("2026-10-01", "Banks")                             # one day, indexed by known_at
day_table("10:00", "N200", start="2026-01-01")            # one row per session
symbol_status("2026-10-01 10:00", "SBIN")                 # above | at | below
days()                                                    # per-date flags and source choice
```

**Time rule:** every time passed in, and `known_at`, is when the number is KNOWABLE; `candle_start` = known_at - 1 min.
`breadth_at("... 10:00")` is the 09:59 candle (= the atp_breadth reference for a fill in the 10:00 minute). Naive time
= IST. Before 09:16 = None; nothing carries over days; after the day's last candle the last row is returned (check
`known_at`). Raw-file users: filter on `known_at`, never `candle_start`.

**Tables** (`breadth/breadth_<year>.parquet`, one row per date, atp_source, group, minute): `date`, `atp_source`
(est|real), `preferred` (bool; **raw queries must filter on it**, real days hold both sources), `grp` (N200, N50, NN50,
R200, or a sector name; `grp` because `group` is an SQL keyword), `candle_start`, `known_at` ("HH:MM"), `up`, `at`
(|close/atp - 1| <= 0.05%; **quote `"at"` in DuckDB SQL**, and use `df["at"]` in pandas), `dn`, `n_with_data`,
`members` (point in time), `sector_ok` (>= 6 members; null for index groups). `stocks/stocks_<year>.parquet`: `date`,
`atp_source`, `symbol`, `codes` (one byte per grid minute from 09:15: 0 none, 1 up, 2 at, 3 dn; this is what makes
`exclude_symbol` exact and lets a custom basket be summed). `days.parquet`: session_type, stored, reason,
preferred_source, real_min_coverage, source fingerprints, membership_fp, membership_after_last_build,
off_minute_stamps.

**Rules.** Same carry-forward as `atp_breadth` (latest candle of the day at or before the minute, no pre-open, nothing
at/after 15:30). Grid ends at the day's last candle. Groups come from `index_membership.members_on` (N200 includes the
TATAMTRDVR line in 2023-24, as atp_breadth counts it) and `sectors.sectors_on(..., "N200")` (which excludes it).
**Source:** real Dhan ATP (`TradingWebSockets/data/atp_1m/atp_1m.db`, else `VPS_Scanner/data/bars.db`) is stored and
preferred only if in EVERY minute 09:15..15:14 >= 90% of that day's N200 members have a real candle in the last 5
minutes; otherwise the estimate. One row never mixes sources. The 2026-11-09..19 VPS days qualify, **but that capture
stops at 15:14** (13 non-F&O members trade to 15:29; use `source="est"` for the last 15 minutes). Backtest
comparisons on those days should pass `source="est"`.
**Non-sessions** (Muhurat, junk Saturdays 2021-08-07 / 2022-04-09 / 2022-04-30) are flagged in `days.parquet` and have
no breadth rows. Real weekend sessions are stored as `weekend_session`; a new one must be added to
`nse_special_sessions.WEEKEND_SESSIONS` (and a new Muhurat date to `MUHURAT`), or it is skipped with a WARN.
**Off-minute stamps** (2021-08-04..09-17, e.g. 09:36:01; 11 stored days): the candle goes to the NEXT grid minute, so
it is never visible early; a query at an off-minute time on those days can differ from atp_breadth by that candle.
**Refresh** rebuilds days that are new or whose source row counts / sums or membership+sector map changed (so run it
after `index_membership_build` / `sectors_build`); a source that now has fewer rows never erases a stored day. A
**full** build drops anything its sources no longer hold (e.g. VPS real days if bars.db is deleted).

**Limits.** Estimated ATP is weak before ~10:00 (see above). The estimate covers today's 200 HDS symbols only: mean
N200 coverage at 10:00 is 72% (2021), 75% (2022), 78% (2023), 83% (2024), 91% (2025), 98% (2026), so older breadth is
survivor-tilted; read `coverage`. No data before 2021-09-01 (no point-in-time membership). Days after the last
membership build use the latest list (`membership_after_last_build`). Sector labels are static (see
`trading_core.sectors`).

**Verified 2026-12-06:** 360 + 240 random cells recomputed by a plain pandas/sqlite path: all exact (incl. real-source
and excluded-stock cells). DCVWAP backtest main set: 13,904 / 13,923 trades identical (tier up/at/dn/n/members, N200
up/n/members, own status); all 19 others are 2021-09 off-minute entry stamps. `--refresh` from a store cut at
2026-11-25 equals the full build row for row.

---

## Known Limitations

- **Nifty 500:** Daily TF built 2026-09-08 (`instruments.py::NIFTY_500`, `data/daily/` now 500
  files, split-adjustment verified — see "Nifty 500" section above). 5min/1min TF still Nifty 200
  only (deferred by the user; the intraday split-adjustment blocker is fixed on read since 2026-10-26).
  **Exception, 2026-12-12:** 5min also covers 287 more symbols (the TWT list), see "Nifty 500" above.
- **Corporate actions:** the **daily** store IS split/bonus-adjusted throughout its history
  (confirmed 2026-07-26 against NSE's real corporate-action ex-dates via
  `fetch_corporate_actions.py` — no price discontinuity at any confirmed split/bonus date).
  The **intraday** stores (5min and derived 15/25/75/125min) are NOT adjusted before a
  corporate action — see `bug_hds_5min_daily_split_adjustment_mismatch` in project memory.
  Any backtest that mixes a daily/longer-TF structural signal with an intraday execution
  clock is exposed to this; a pure daily-TF backtest is not.
  **Fixed on read since 2026-10-26** — see "Intraday Corporate-Action Adjustment" above.
- **MOTHERSON daily data is corrupted — excluded by default, do not re-add:** 704 duplicate-date
  rows (57% of its history) at two conflicting price scales ~1.35x apart. Not worth fixing
  (one symbol out of 200 doesn't materially change a universe-level backtest decision).
  `query.py`'s `universe_daily()` excludes it automatically (`KNOWN_BAD_DAILY_SYMBOLS`); `daily()`
  still allows direct access with a warning. **If reading `data/daily/*.parquet` directly**
  (Pattern A below, bypassing `query.py`) **you must filter it out yourself** — the exclusion
  only exists in `query.py`. See `bug_hds_mothersonso_daily_duplicate_rows` in project memory.
- **Survivorship bias:** Symbols reflect current Nifty 200 composition. Delisted or replaced stocks are not included.
- **5min weekends/holidays:** Dhan returns empty for non-trading days. Gaps are natural — no rows for those dates.
- **`data/daily/*.parquet` is a true rolling 5-year window, not an accumulating archive
  (clarified 2026-07-27).** `fetch_daily.py --force` calls `df.to_parquet(out, index=False)` —
  a full overwrite of each symbol's file with only the freshly-fetched `today - 5yrs` to `today`
  range, no merge with whatever was there before. Anything older than 5 years back silently
  drops out of this store as time passes. This is fine for HDS's own direct consumers (5yr is
  the documented lookback everywhere), but used to matter for `trading_core.daily_bars.
  DailyBarStore` (`daily_bars.duckdb`), which treats this parquet as an authoritative daily-TF
  overlay run fresh every day (see `trading_core/CLAUDE.md`'s "Daily Bars Store" section) —
  that consumer previously only ever upserted, never deleted, so its own history kept
  accumulating past 5 years even as this store's own rolling window moved forward. **This was
  wrong, not benign** (fixed 2026-08-20, see `bug_daily_bars_rolling_window_split_boundary`,
  memory): a bar that ages out of THIS store's window is never re-fetched/re-adjusted again, so
  if a symbol's split ex-date falls after one of its old bars has already aged out of this
  parquet, `daily_bars.duckdb`'s copy of that old bar was frozen on the pre-split scale
  permanently, with no code path left to fix it — confirmed live (6,898 already-orphaned rows
  across 182 symbols existed at fix time). `trading_core.daily_bars.backfill_from_hds()` now
  purges any of its own rows older than this store's current window floor on every run, so
  `daily_bars.duckdb` stays correctly bounded to this rolling ~5yr window going forward — any
  backtest wanting deeper daily history than that needs its own separately-sourced dataset, not
  an assumption that the shared store still has it.

---

## Settled Decisions

**#1 — Store only 5min, derive everything else (superseded 2026-07-01 for hot TFs).**
Original rule: no 15/25/75/125min Parquets, rollup on demand. In practice, repeated
on-demand rollup across 200 symbols is slow enough that hot TFs get precomputed and
cached: `data/125min/` (built by `precompute_125min.py`) and, as of 2026-07-01,
`data/15min/`, `data/25min/`, `data/75min/` (built by `precompute_tf.py --minutes N`,
the generalized version). Same schema as 125min: `datetime, open, high, low, close,
volume, symbol`. Re-run `precompute_tf.py --minutes N --refresh` after a 5min data
refresh to keep these caches current. Any TF not in this list is still derived on
demand via `rollup.py` — no need to precompute everything.

**#2 — session-based binning, not pandas resample.**
pandas resample with fixed origin drifts for non-1440-factor intervals. Session grouping is correct and simple.

**#3 — Volume is always SUM in rollups.**
VWAP, VWMA, OBV, and all volume-ratio indicators require correct aggregated volume. Never average or last-tick volume.

**#4 — Auth from TW .env, not a separate .env.**
Token is managed by the existing auto-renewal infrastructure. No duplication.
