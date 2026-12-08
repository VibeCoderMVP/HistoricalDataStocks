"""NSE special-session dates, shared by the 5-min loader (rollup.py) and trade_audit."""

# Special (Muhurat) trading sessions on Diwali. NSE lists these as holidays for the normal session, so the
# date is a non-session for any strategy that trades the regular 09:15-15:30 day. 2021-2025 per the NSE
# circulars, 2026 as traded; add new years here.
MUHURAT = {
    "2021-11-04": "Muhurat (18:15-19:15)",
    "2022-10-24": "Muhurat (18:15-19:15)",
    "2023-11-12": "Muhurat (Sunday, 18:15-19:15)",
    "2024-11-01": "Muhurat (18:00-19:00)",
    "2025-10-21": "Muhurat (13:45-14:45)",
    "2026-11-08": "Muhurat (Sunday)",
}
# Weekend dates on which NSE really did hold a (special or full) live session. A weekend date not listed
# here had no session: 2021-08-07, 2022-04-09 and 2022-04-30 are vendor artefacts in the Dhan history (their
# candles start around 11:00). Trades on a listed date are still reported, so the strategy's author can say
# whether it meant to trade them. Add new dates from the NSE circulars.
WEEKEND_SESSIONS = {"2024-01-20", "2024-03-02", "2024-05-18", "2025-02-01", "2026-02-01"}
