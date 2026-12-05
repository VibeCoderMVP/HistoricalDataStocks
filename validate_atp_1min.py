"""
validate_atp_1min.py — check build_atp_1min.py's ATP estimate against real ATP.

A) Real Dhan ATP per 1-minute candle: VPS_Scanner's bars_1m (data/bars.db, Dhan WebSocket
   Quote packets, 2026-11-09..11-19 weekdays; candle_time = candle START, atp = value at the
   candle's close). Joined on candle start to the estimate from this store's data/1min.
   Reports |atp_est - atp| / atp (median/p95/p99) and agreement of (close >= ATP) between
   estimate (HDS close vs atp_est) and real (bars_1m close vs atp), overall, by time of day and
   by tier, for each typical-price candidate. Also an alignment check (estimate shifted one
   candle earlier/later) to confirm the at-close convention.
B) End of day vs NSE bhavcopy AVG_PRICE (D:/Trading/BhavCopy, every file present):
   expected = (atp_end * V + CLOSE_PRICE * (TTL_TRD_QNTY - V)) / TTL_TRD_QNTY, V = the day's
   1min volume inside the ATP session (the closing auction / post-close trades are not in
   Dhan's ATP; they trade at CLOSE_PRICE). Reference: memory note
   reference_dhan_atp_vs_nse_avg_price (real Dhan ATP: 218/218 within 0.023%).

Prices: data/1min is raw-scale; bars_1m and bhavcopy are raw exchange prices. Symbol-days whose
price levels differ (Dhan-adjusted history) are excluded and counted, not rescaled.

    .venv/Scripts/python.exe validate_atp_1min.py [--out data/atp_1min_validation.txt]
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import sqlite3
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from build_atp_1min import IST, SRC_DIR, TRADING_CORE, estimate_atp, session_bars

BARS_DB = Path("D:/Trading/VPS_Scanner/data/bars.db")
BHAV_DIR = Path("D:/Trading/BhavCopy")
BHAV_FROM = dt.date(2025, 1, 1)
CAS_DATE = dt.date(2026, 8, 3)
METHODS = ("hlc3", "ohlc4", "close")
SCALE_TOL = 0.005          # symbol-day excluded if price levels differ by more than 0.5%
TOD_BUCKETS = [            # (label, start minute incl, end minute excl), candle START times
    ("09:15 (1st min)", 555, 556), ("09:16-09:19", 556, 560), ("09:20-09:29", 560, 570),
    ("09:30-09:59", 570, 600), ("10:00-11:59", 600, 720), ("12:00-13:59", 720, 840),
    ("14:00-15:14", 840, 915), ("15:15-15:29", 915, 930),
]


def pct(s: pd.Series, q: float) -> float:
    return float(np.nanpercentile(s, q)) if len(s) else float("nan")


def err_row(e: pd.Series, extra: dict | None = None) -> dict:
    return {**(extra or {}), "n": len(e), "median%": e.median(), "p95%": pct(e, 95), "p99%": pct(e, 99)}


def load_real() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{BARS_DB.as_posix()}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT symbol, candle_time, close, volume, atp, source FROM bars_1m WHERE atp > 0 AND close > 0", con)
    con.close()
    t = pd.to_datetime(df["candle_time"], format="ISO8601")
    df["timestamp"] = (t.dt.tz_convert("UTC") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    df["date"] = t.dt.tz_convert(IST).dt.date
    df = df[[d.weekday() < 5 for d in df["date"]]]          # no Muhurat / weekend sessions
    return df.rename(columns={"close": "real_close", "volume": "real_vol", "atp": "real_atp"})


def tier_lookup(pairs: pd.DataFrame) -> pd.Series:
    sys.path.insert(0, str(TRADING_CORE))
    import logging
    logging.disable(logging.WARNING)                          # "after last build" warning is expected
    from trading_core import index_membership as im
    cache = {(s, d): (im.tier_on(s, d) or "not N200") for s, d in set(zip(pairs["symbol"], pairs["date"]))}
    return pd.Series([cache[(s, d)] for s, d in zip(pairs["symbol"], pairs["date"])], index=pairs.index)


def part_a(symbols: list[str]) -> pd.DataFrame:
    real = load_real()
    days = sorted(real["date"].unique())
    lo = pd.Timestamp(days[0], tz=IST).tz_convert("UTC").timestamp()
    frames = []
    for sym in symbols:
        r = real[real["symbol"] == sym]
        if r.empty:
            continue
        raw = pd.read_parquet(SRC_DIR / f"{sym}.parquet")
        raw = raw[raw["timestamp"] >= lo]
        if raw.empty:
            continue
        m = None
        for meth in METHODS:
            est, _ = estimate_atp(raw, meth)
            est = est[["timestamp", "date", "close", "atp_est"]].rename(columns={"atp_est": f"est_{meth}"})
            g = est.groupby("date")[f"est_{meth}"]
            est[f"est_{meth}_prev"] = g.shift(1)
            est[f"est_{meth}_next"] = g.shift(-1)
            m = est if m is None else m.merge(est.drop(columns=["close", "date"]), on="timestamp")
        j = r.merge(m.drop(columns="date"), on="timestamp", how="inner")
        j["symbol"] = sym
        frames.append(j)
    return pd.concat(frames, ignore_index=True)


def report_a(j: pd.DataFrame) -> str:
    out = io.StringIO()
    with redirect_stdout(out):
        n_all = len(j)
        ratio = (j["close"] / j["real_close"]).groupby([j["symbol"], j["date"]]).transform("median")
        bad = (ratio - 1).abs() > SCALE_TOL
        nbad_days = j.loc[bad, ["symbol", "date"]].drop_duplicates().shape[0]
        j = j[~bad].copy()
        print("=== A) estimate vs real Dhan ATP (VPS_Scanner bars_1m) ===")
        print(f"days {sorted(j['date'].unique())[0]}..{sorted(j['date'].unique())[-1]} "
              f"({j['date'].nunique()} weekdays), symbols {j['symbol'].nunique()}, joined stock-minutes {n_all}; "
              f"excluded {nbad_days} symbol-days on price-scale mismatch")
        print(f"bars_1m source mix: {j['source'].value_counts().to_dict()}")
        cdiff = (j["close"] - j["real_close"]).abs() / j["real_close"] * 100
        print(f"HDS close vs bars_1m close: identical {np.mean(cdiff < 1e-9) * 100:.2f}% of minutes, "
              f"median {cdiff.median():.4f}%, p99 {pct(cdiff, 99):.4f}%")
        j["tod"] = None
        mins = pd.to_datetime(j["timestamp"], unit="s", utc=True).dt.tz_convert(IST)
        mins = mins.dt.hour * 60 + mins.dt.minute
        for lab, a, b in TOD_BUCKETS:
            j.loc[(mins >= a) & (mins < b), "tod"] = lab
        j["tier"] = tier_lookup(j)
        real_up = j["real_close"] >= j["real_atp"]

        print("\nAlignment (median abs % error, hlc3): estimate at this candle's close vs previous/next candle's")
        for suf, lab in (("", "same candle close (t+1min)"), ("_prev", "previous candle close (t)"),
                         ("_next", "next candle close (t+2min)")):
            e = ((j[f"est_hlc3{suf}"] - j["real_atp"]).abs() / j["real_atp"] * 100).dropna()
            print(f"  {lab:30s} median {e.median():.4f}%  p95 {pct(e, 95):.4f}%")

        rows = []
        for meth in METHODS:
            e = (j[f"est_{meth}"] - j["real_atp"]).abs() / j["real_atp"] * 100
            est_up = j["close"] >= j[f"est_{meth}"]
            same_close_up = j["real_close"] >= j[f"est_{meth}"]
            rows.append(err_row(e, {"tp": meth}) | {
                "sign_agree%": (est_up == real_up).mean() * 100,
                "sign_agree_same_close%": (same_close_up == real_up).mean() * 100,
            })
        print("\nBy typical-price candidate (all minutes):")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        meth = min(rows, key=lambda r: (r["median%"], -r["sign_agree%"]))["tp"]
        print(f"\nChosen (lowest median error, tie-break sign agreement): {meth}")
        j["err"] = (j[f"est_{meth}"] - j["real_atp"]).abs() / j["real_atp"] * 100
        j["agree"] = (j["close"] >= j[f"est_{meth}"]) == real_up
        j["agree_same_close"] = (j["real_close"] >= j[f"est_{meth}"]) == real_up
        dist = (j["real_close"] - j["real_atp"]).abs() / j["real_atp"] * 100
        for key in ("tod", "tier", "date"):
            print(f"\n{meth} by {key}:")
            t = j.groupby(key, sort=True).agg(
                n=("err", "size"), median=("err", "median"),
                p95=("err", lambda s: pct(s, 95)), p99=("err", lambda s: pct(s, 99)),
                sign_agree=("agree", lambda s: s.mean() * 100),
                sign_agree_same_close=("agree_same_close", lambda s: s.mean() * 100))
            if key == "tod":
                t = t.reindex([b[0] for b in TOD_BUCKETS]).dropna(how="all")
            print(t.to_string(float_format=lambda x: f"{x:.4f}"))
        gap = (j["close"] - j[f"est_{meth}"]).abs() / j[f"est_{meth}"] * 100
        band = pd.cut(gap, [-0.001, 0.02, 0.05, 0.1, 0.2, 0.5, 1000],
                      labels=["<=0.02%", "0.02-0.05%", "0.05-0.1%", "0.1-0.2%", "0.2-0.5%", ">0.5%"])
        print(f"\n{meth} sign agreement by estimated distance |close - atp_est| / atp_est:")
        print(j.groupby(band, observed=True)["agree"].agg(
            share_of_minutes=lambda s: len(s) / len(j) * 100, sign_agree=lambda s: s.mean() * 100)
            .to_string(float_format=lambda x: f"{x:.2f}"))
        dis = j[~j["agree"]]
        print(f"\nDisagreements ({len(dis)}): real |close-ATP| median {dist[~j['agree']].median():.4f}% "
              f"(all minutes {dist.median():.4f}%); share within 0.05% of ATP: "
              f"{(dist[~j['agree']] <= 0.05).mean() * 100:.1f}%")
        e1 = j.loc[j["tod"] == TOD_BUCKETS[0][0]]
        if len(e1):
            print(f"first minute: real ATP vs real close median gap {((e1['real_atp'] - e1['real_close']).abs() / e1['real_close'] * 100).median():.4f}%")
        worst = j.groupby("symbol")["err"].median().sort_values(ascending=False).head(10)
        print("\nWorst 10 symbols by median error:\n" + worst.to_string(float_format=lambda x: f"{x:.4f}"))
        j.attrs["chosen"] = meth
    return out.getvalue()


def load_bhav() -> pd.DataFrame:
    frames = []
    for p in sorted(BHAV_DIR.glob("sec_bhavdata_full_*.csv")):
        d = dt.datetime.strptime(p.stem[-8:], "%d%m%Y").date()
        if d < BHAV_FROM:
            continue
        b = pd.read_csv(p, skipinitialspace=True)
        b.columns = [c.strip() for c in b.columns]
        b = b[b["SERIES"].astype(str).str.strip() == "EQ"]
        b = b[["SYMBOL", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "AVG_PRICE", "TTL_TRD_QNTY"]].copy()
        b["SYMBOL"] = b["SYMBOL"].astype(str).str.strip()
        b["date"] = d
        frames.append(b)
    return pd.concat(frames, ignore_index=True).rename(columns={"SYMBOL": "symbol"})


def part_b(symbols: list[str]) -> str:
    bhav = load_bhav()
    lo = pd.Timestamp(BHAV_FROM, tz=IST).tz_convert("UTC").timestamp()
    frames = []
    for sym in symbols:
        b = bhav[bhav["symbol"] == sym]
        if b.empty:
            continue
        raw = pd.read_parquet(SRC_DIR / f"{sym}.parquet")
        raw = raw[raw["timestamp"] >= lo]
        if raw.empty:
            continue
        day = None
        for meth in METHODS:
            est, _ = estimate_atp(raw, meth)
            last = est.groupby("date").last()
            col = last[["atp_est"]].rename(columns={"atp_est": f"atp_{meth}"})
            day = col if day is None else day.join(col)
            if meth == METHODS[0]:
                day["V"] = last["cum_vol"]
                minute = est["time"].dt.hour * 60 + est["time"].dt.minute
                day["last_min"] = minute.groupby(est["date"]).max()
        sb, _ = session_bars(raw)
        day["hds_high"] = sb.groupby("date")["high"].max()
        day["hds_low"] = sb.groupby("date")["low"].min()
        day = day.reset_index().merge(b, on="date", how="inner")
        day["symbol"] = sym
        frames.append(day)
    d = pd.concat(frames, ignore_index=True)
    out = io.StringIO()
    with redirect_stdout(out):
        n0 = len(d)
        # a scale mismatch (Dhan-adjusted history) moves both extremes; a closing-auction print
        # outside the continuous range moves only one of them, and is not a scale problem
        scale_bad = (((d["hds_high"] / d["HIGH_PRICE"] - 1).abs() > SCALE_TOL)
                     & ((d["hds_low"] / d["LOW_PRICE"] - 1).abs() > SCALE_TOL))
        vol_bad = d["V"] > d["TTL_TRD_QNTY"] * 1.001
        d = d[~scale_bad & ~vol_bad & (d["TTL_TRD_QNTY"] > 0)].copy()
        print("\n=== B) end-of-day estimate vs NSE bhavcopy AVG_PRICE ===")
        print(f"days {d['date'].min()}..{d['date'].max()} ({d['date'].nunique()} sessions), symbols "
              f"{d['symbol'].nunique()}, symbol-days {n0}; excluded {int(scale_bad.sum())} on price scale, "
              f"{int((vol_bad & ~scale_bad).sum())} on 1min volume > bhavcopy volume")
        d["era"] = np.where(d["date"] < CAS_DATE, "pre-CAS (to 15:30)", "post-CAS")
        d.loc[(d["era"] == "post-CAS") & (d["last_min"] < 915), "era"] = "post-CAS, ends 15:14 (F&O)"
        d.loc[(d["era"] == "post-CAS") & (d["last_min"] >= 915), "era"] = "post-CAS, to 15:29 (non-F&O)"
        d["vshare"] = d["V"] / d["TTL_TRD_QNTY"] * 100
        print("1min-session volume as % of bhavcopy TTL_TRD_QNTY (median by era):")
        print(d.groupby("era")["vshare"].describe(percentiles=[0.05, 0.5]).to_string(float_format=lambda x: f"{x:.2f}"))
        rows = []
        for meth in METHODS:
            a = d[f"atp_{meth}"]
            exp = (a * d["V"] + d["CLOSE_PRICE"] * (d["TTL_TRD_QNTY"] - d["V"])) / d["TTL_TRD_QNTY"]
            d[f"err_{meth}"] = (exp - d["AVG_PRICE"]).abs() / d["AVG_PRICE"] * 100
            d[f"rawerr_{meth}"] = (a - d["AVG_PRICE"]).abs() / d["AVG_PRICE"] * 100
            for era, g in d.groupby("era"):
                rows.append(err_row(g[f"err_{meth}"], {"tp": meth, "era": era}) | {
                    "within_0.05%": (g[f"err_{meth}"] <= 0.05).mean() * 100,
                    "raw_atp_end_median%": g[f"rawerr_{meth}"].median()})
            rows.append(err_row(d[f"err_{meth}"], {"tp": meth, "era": "ALL"}) | {
                "within_0.05%": (d[f"err_{meth}"] <= 0.05).mean() * 100,
                "raw_atp_end_median%": d[f"rawerr_{meth}"].median()})
        print("\n|expected AVG_PRICE (auction-corrected estimate) - AVG_PRICE| / AVG_PRICE, %:")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        by_month = d.groupby(d["date"].astype(str).str[:7])["err_hlc3"].median()
        print("\nhlc3 median error by month:\n" + by_month.to_string(float_format=lambda x: f"{x:.4f}"))
    return out.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "data" / "atp_1min_validation.txt"))
    ap.add_argument("--skip-bhav", action="store_true")
    args = ap.parse_args()
    symbols = sorted(p.stem for p in SRC_DIR.glob("*.parquet"))
    text = report_a(part_a(symbols))
    print(text, flush=True)
    if not args.skip_bhav:
        tb = part_b(symbols)
        print(tb)
        text += tb
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
