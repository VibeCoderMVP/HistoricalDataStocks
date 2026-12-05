"""Paths, constants, session rules and group membership shared by the breadth store's builder,
query API and checks. See HistoricalDataStocks CLAUDE.md, "Breadth Store"."""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path

TRADING_ROOT = Path(os.environ.get("TRADING_ROOT", "D:/Trading"))
HDS_ROOT = Path(__file__).resolve().parents[1]
ATP_DIR = HDS_ROOT / "data" / "atp_1min"
STORE_DIR = Path(os.environ.get("BREADTH_STORE_DIR") or HDS_ROOT / "data" / "breadth_store")
# real Dhan ATP, in priority order: the home fleet's capture first, then the 2026-11 VPS scanner test
REAL_DBS = (
    ("tw_atp_1m", TRADING_ROOT / "TradingWebSockets" / "data" / "atp_1m" / "atp_1m.db", "atp_1m"),
    ("vps_bars_1m", TRADING_ROOT / "VPS_Scanner" / "data" / "bars.db", "bars_1m"),
)

SCHEMA_VERSION = 1
BAND = 0.0005                   # |close/atp - 1| <= 0.05% -> "at" (same as atp_breadth)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
IST_OFFSET_S = 19800
OPEN_S = 9 * 3600 + 15 * 60     # candle starts before 09:15 (pre-open) are never used
CLOSE_S = 15 * 3600 + 30 * 60   # candle starts at/after 15:30 are never used
OPEN_MIN = 9 * 60 + 15
N_MIN = 375                     # grid minutes, candle starts 09:15 .. 15:29

CODE_NONE, CODE_UP, CODE_AT, CODE_DN = 0, 1, 2, 3

# real-source adequacy: in EVERY grid minute 09:15..15:14 at least REAL_MIN_COVERAGE of the day's
# N200 members have a real candle within the last REAL_FRESH_MIN minutes
REAL_MIN_COVERAGE = 0.90
REAL_FRESH_MIN = 5
REAL_WINDOW_MIN = 360           # grid minutes 0..359 = 09:15..15:14
FINAL_AFTER = dt.time(15, 35)   # today's date is built only after this wall-clock time

INDEX_GROUPS = ("N200", "N50", "NN50", "R200")

# Non-sessions the trade_audit list does not carry
EXTRA_MUHURAT = {"2026-11-08"}
ARTEFACT_DAYS = {"2021-08-07", "2022-04-09", "2022-04-30"}   # Dhan junk Saturdays, no NSE session
STORED_TYPES = ("regular", "weekend_session")


def hhmm(grid_idx: int) -> str:
    m = OPEN_MIN + int(grid_idx)
    return f"{m // 60:02d}:{m % 60:02d}"


def _trading_core_on_path() -> None:
    p = str(TRADING_ROOT / "trading_core")
    if p not in sys.path:
        sys.path.insert(0, p)


def membership_modules():
    _trading_core_on_path()
    from trading_core import index_membership as im  # noqa: PLC0415
    from trading_core import sectors as sec  # noqa: PLC0415
    return im, sec


@lru_cache(maxsize=4096)
def groups_on(day: dt.date) -> dict[str, frozenset[str]]:
    """{group: point-in-time members}. Index groups use index_membership.members_on exactly as
    atp_breadth does (N200 includes the TATAMTRDVR share-class line in 2023-24); sector groups are
    N200 members by trading_core.sectors (which excludes that line)."""
    im, sec = membership_modules()
    out = {g: im.members_on(g, day) for g in INDEX_GROUPS}
    for name, mem in sorted(sec.sectors_on(day, "N200").items()):
        out[name] = mem
    return out


def membership_fingerprint(day: dt.date) -> str:
    g = groups_on(day)
    text = ";".join(f"{k}={','.join(sorted(v))}" for k, v in sorted(g.items()))
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def sector_min_size() -> int:
    return membership_modules()[1].MIN_SECTOR_SIZE


def session_type(day: dt.date) -> str:
    """'regular' | 'weekend_session' (stored) | 'muhurat' | 'artefact' (flagged, never stored)."""
    from trade_audit.checks import MUHURAT, WEEKEND_SESSIONS  # noqa: PLC0415
    iso = day.isoformat()
    if iso in MUHURAT or iso in EXTRA_MUHURAT:
        return "muhurat"
    if iso in ARTEFACT_DAYS:
        return "artefact"
    if day.weekday() >= 5:
        return "weekend_session" if iso in WEEKEND_SESSIONS else "weekend_unlisted"
    return "regular"


def known_non_sessions() -> dict[str, str]:
    from trade_audit.checks import MUHURAT  # noqa: PLC0415
    out = {d: "muhurat" for d in set(MUHURAT) | EXTRA_MUHURAT}
    out.update({d: "artefact" for d in ARTEFACT_DAYS})
    return out
