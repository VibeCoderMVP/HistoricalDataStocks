"""
cv.py -- owner's Cumulative Volume (CV), reset every day from 09:15.

Each candle adds its volume when close > open, subtracts it when close < open, adds 0 when equal.
cv_ratio = CV / total volume of the same candles. move_pct (the price control) = this candle's close /
the day's first 09:15+ candle open - 1, in %. State: positive if cv_ratio > +0.05, negative if
< -0.05, else neutral.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "cv"
COLUMNS = ["cv", "cv_vol", "cv_ratio", "move_pct"]
KEY = "cv_ratio"
BAND = 0.05


def per_candle(c: pd.DataFrame) -> pd.DataFrame:
    signed = np.sign(c["close"] - c["open"]) * c["volume"]
    cum = signed.groupby(c["day"]).cumsum()
    vol = c["volume"].groupby(c["day"]).cumsum()
    first_open = c.groupby("day")["open"].transform("first")
    return pd.DataFrame({"cv": cum, "cv_vol": vol, "cv_ratio": cum / vol.where(vol > 0),
                         "move_pct": (c["close"] / first_open - 1.0) * 100.0})


def plain(rows: pd.DataFrame) -> dict:
    """Self-check path: a plain loop over the day's candles up to the reference candle."""
    cum = total = 0.0
    for o, c, v in zip(rows["open"], rows["close"], rows["volume"]):
        if v < -1e9:
            v += 4294967296.0
        v = max(v, 0.0)
        total += v
        if c > o:
            cum += v
        elif c < o:
            cum -= v
    return {"cv": cum, "cv_vol": total, "cv_ratio": cum / total if total > 0 else np.nan,
            "move_pct": (rows["close"].iloc[-1] / rows["open"].iloc[0] - 1.0) * 100.0}


def state(ratio: pd.Series) -> pd.Series:
    s = np.select([ratio.isna(), ratio > BAND, ratio < -BAND], ["", "positive", "negative"], default="neutral")
    return pd.Series(s, index=ratio.index)
