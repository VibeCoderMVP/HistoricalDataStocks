"""
cv_hae_5m_fill.py -- 5-min CV for HAE13-5, with the 5-min candles built from the 1-min store.

The stored 5-min history ends 2026-08-07, before HAE13-5's paper trades. Buckets are aligned to 09:15;
the reference is the last bucket that had closed by `entry_minute`. The backtest period, where both
sources exist, shows how closely the built candles reproduce the stored ones. Information only.

    .venv\\Scripts\\python.exe -m entry_measures.cv_hae_5m_fill     (after entry_measures.cv_study)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from entry_measures import IST_OFFSET_S, OPEN_S, _asof, cv, load_candles
from entry_measures.cv_study import estimate, periods, read_book, test_frame

BOOK = "HAE13-5"
STEP = 300


def five_from_one(c: pd.DataFrame) -> pd.DataFrame:
    since_open = (c.ts + IST_OFFSET_S) % 86400 - OPEN_S
    start = c.ts - since_open % STEP
    g = c.groupby(start, sort=True)
    out = g.agg(open=("open", "first"), close=("close", "last"), volume=("volume", "sum"), day=("day", "first"))
    return out.rename_axis("ts").reset_index()


def built_ratio(d: pd.DataFrame) -> np.ndarray:
    em = pd.to_datetime(d["entry_minute"], format="ISO8601", utc=True)
    q = ((em - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).to_numpy("int64")
    ratio = np.full(len(d), np.nan)
    checked = 0
    for sym, rows in d.reset_index(drop=True).groupby("symbol").indices.items():
        c = load_candles(sym, "1m")
        if c is None:
            continue
        five = five_from_one(c)
        values = cv.per_candle(five)["cv_ratio"].to_numpy(float)
        idx = _asof(five.ts.to_numpy(), q[rows] - STEP)
        ok = idx >= 0
        ratio[rows[ok]] = values[idx[ok]]
        if checked < 5 and ok.any():        # plain path: sum the 1-min candles bucket by bucket
            i = np.flatnonzero(ok)[0]
            ref = five.iloc[idx[i]]
            day = c[(c.day == ref.day) & (c.ts < ref.ts + STEP)]
            cum = total = 0.0
            for _, b in day.groupby((day.ts + IST_OFFSET_S - OPEN_S) % 86400 // STEP):
                v = b.volume.sum()
                total += v
                cum += v * np.sign(b.close.iloc[-1] - b.open.iloc[0])
            assert np.isclose(values[idx[i]], cum / total), f"{sym}: self-check mismatch"
            checked += 1
    return ratio


def main() -> None:
    d = read_book(BOOK)
    for period, x in periods(BOOK, d).items():
        x = x.reset_index(drop=True)
        r = built_ratio(x)
        built = cv.state(pd.Series(r))
        have = x.cv_ratio_5m.notna() & np.isfinite(r)
        if have.any():
            same = (built[have] == x.state5[have]).mean()
            print(f"{period}: built vs stored 5-min state agree {same:.1%} of {int(have.sum())} trades")
        with_5 = x.assign(state5b=built)[np.isfinite(r)]
        agree_1 = (with_5.state5b == with_5.state).mean()
        t = test_frame(with_5, state_col="state5b").assign(state=lambda f: f.state5b)
        for measure in ("primary", "price-controlled"):
            e = estimate(t, measure)
            print(f"{period} {measure}: n={len(with_5)} days={e['days']} pos/neg={e['na']}/{e['nb']} "
                  f"diff={e['d']:+.4f} CI=[{e['ci'][0]:+.4f}, {e['ci'][1]:+.4f}] agrees-with-1min={agree_1:.1%}")


if __name__ == "__main__":
    main()
