"""
entry_time.py -- checks (a) entry-time buckets, (b) gap-through hindsight fills, (c) same-bar entry/exit.

Logic moved here from D:\\Trading\\tools\\entry_time_check.py (which now imports it and regenerates
docs/ATP_ENTRY_TIME_CHECK.md byte-identically). Works on any trade frame in the common schema.

Buckets (fixed): 09:15 | 09:16-09:29 | 09:30-09:59 | 10:00-10:59 | 11:00-12:59 | 13:00-15:14.
Big winners = pnl_pct above the 95th percentile of the (book, source) set. CI = 95% day-clustered
bootstrap of the mean (1000 resamples of trading days). All pnl as given in the input (gross unless noted).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from research_stats import day_mean_ci

HDS_1MIN = Path(__file__).resolve().parents[1] / "data" / "1min"
BUCKETS = ["09:15", "09:16-09:29", "09:30-09:59", "10:00-10:59", "11:00-12:59", "13:00-15:14"]
EDGES = [555, 556, 570, 600, 660, 780, 915]  # minute-of-day lower edges; last bucket < 915
GAP_TOL = 0.0005     # gap-through = candle opened more than 0.05% beyond the level
TARGET_REASONS = {"target", "TARGET2"}
STOP_REASONS = {"stop", "STOP", "SL", "sl_close", "stop_loss", "TRAIL_SL", "DC_LOW", "TRAIL_CLOSE",
                "GAP_DOWN_SL"}
LONG_WORDS = {"long", "buy", "b", "l", "1"}
SHORT_WORDS = {"short", "sell", "s", "-1"}


def side_sign(df: pd.DataFrame) -> pd.Series:
    """+1 for long rows, -1 for short rows. No `side` column (or an unknown word) = long."""
    if "side" not in df:
        return pd.Series(1, index=df.index)
    w = df["side"].astype(str).str.strip().str.lower()
    return pd.Series(np.where(w.isin(SHORT_WORDS), -1, 1), index=df.index)


def to_ist(s: pd.Series) -> pd.Series:
    """Parse ISO strings to tz-aware IST; a string without offset is taken as IST wall clock."""
    t = pd.to_datetime(s, format="ISO8601", errors="coerce")
    if t.dt.tz is None:
        return t.dt.tz_localize("Asia/Kolkata", ambiguous="NaT", nonexistent="NaT")
    return t.dt.tz_convert("Asia/Kolkata")


def prep(df: pd.DataFrame, tf_default: int | None = None) -> pd.DataFrame:
    """Keep rows with a matched entry_minute and a pnl; add day/year/month, minute-of-day (`mom`),
    `bucket`, `same_bar` (+ `same_bar_basis`), `is_target`, `is_stop`. One (book, source) set at a time."""
    df = df[df.entry_minute.notna() & df.pnl_pct.notna()].copy()
    em = pd.to_datetime(df.entry_minute, utc=True).dt.tz_convert("Asia/Kolkata")
    df["day"] = em.dt.strftime("%Y-%m-%d")
    df["year"] = em.dt.year
    df["month"] = em.dt.strftime("%Y-%m")
    mod_ = em.dt.hour * 60 + em.dt.minute
    df["mom"] = mod_
    idx = np.digitize(mod_, EDGES) - 1  # -1 = before 09:15, 6 = 15:15 or later
    df["bucket"] = [BUCKETS[i] if 0 <= i < 6 else ("pre-09:15" if i < 0 else "15:15+") for i in idx]
    df["same_bar"], df["same_bar_basis"] = same_bar(df, em, tf_default)
    df["is_target"] = df.exit_reason.isin(TARGET_REASONS) if "exit_reason" in df else False
    df["is_stop"] = df.exit_reason.isin(STOP_REASONS) if "exit_reason" in df else False
    return df.reset_index(drop=True)


def same_bar(df: pd.DataFrame, em: pd.Series, tf_default: int | None) -> tuple[pd.Series, str]:
    """Did the trade exit in the bar it entered? Needs exit_time. With tf_minutes (column or default)
    and entry_bar_start it compares bars; forward rows carry a real exit time, backtest rows an engine
    stamp: exit_bar_start if given, else exit_time read as the exit bar's END unless exit_time_basis /
    exit_fill marks it as a bar start. Write exit_bar_start to avoid the guess. Without a TF it falls back to
    'exit within the entry minute'."""
    none = pd.Series(False, index=df.index)
    if "exit_time" not in df or df.exit_time.isna().all():
        return none, "n/a (no exit_time)"
    et = pd.to_datetime(df.exit_time, utc=True)
    has_tf = "tf_minutes" in df or tf_default
    if not (has_tf and "entry_bar_start" in df):
        return (et - em.dt.tz_convert("UTC")) < pd.Timedelta(minutes=1), "same minute (no tf_minutes/entry_bar_start)"
    tf = (df.tf_minutes if "tf_minutes" in df else pd.Series(tf_default, index=df.index)).astype(int)
    ebs = pd.to_datetime(df.entry_bar_start, utc=True)
    if (df.source.iloc[0] == "forward"):
        # exit_time is a real tick/poll time: same bar if it falls before the entry bar's end
        return et < ebs + pd.to_timedelta(tf, unit="m"), "bar (real exit time)"
    if "exit_bar_start" in df and df.exit_bar_start.notna().all():
        xbs = pd.to_datetime(df.exit_bar_start, utc=True)
        basis = "bar (exit_bar_start)"
    else:
        basis = "bar (exit_time read as the exit bar's END stamp unless exit_time_basis / exit_fill says bar start)"
        start_style = pd.Series(False, index=df.index)
        if "exit_time_basis" in df:
            start_style = df.exit_time_basis.astype(str).str.contains("bar_start")
        if "exit_fill" in df:
            start_style = start_style | (df.exit_fill.astype(str) == "bar_open_gap")
        xbs = et.where(start_style, et - pd.to_timedelta(tf, unit="m"))
    return xbs == ebs, basis


# --------------------------------------------------------------------------------------
# 1-min store: one pass per symbol gives open (gap), close (scale) at the entry minute
# --------------------------------------------------------------------------------------


def load_minute_fields(df: pd.DataFrame, store: Path = HDS_1MIN, time_col: str = "entry_minute") -> pd.DataFrame:
    """Add open_1m / high_1m / low_1m / close_1m of the 1-min candle starting at `time_col` (NaN when the
    store has no such candle)."""
    df = df.copy()
    ts = ((pd.to_datetime(df[time_col], utc=True) - pd.Timestamp("1970-01-01", tz="UTC"))
          // pd.Timedelta(seconds=1)).astype("int64")
    for c in ("open_1m", "high_1m", "low_1m", "close_1m"):
        df[c] = np.nan
    for sym, idx in df.groupby("symbol").groups.items():
        p = Path(store) / f"{sym}.parquet"
        if not p.exists():
            continue
        m = pd.read_parquet(p, columns=["timestamp", "open", "high", "low", "close"])
        m["ts"] = m.timestamp.round().astype("int64")
        m = m.drop_duplicates("ts").set_index("ts")
        key = ts.loc[idx].to_numpy()
        for c in ("open", "high", "low", "close"):
            df.loc[idx, f"{c}_1m"] = m[c].reindex(key).to_numpy()
    return df


def add_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Resting-level fills in a backtest are filled AT the level. If the entry-minute candle opened
    beyond the level (above for a long buy-stop, below for a short sell-stop), a real order fills at the
    open. Needs open_1m. Adds gap_through (open beyond level by > 0.05%) and pnl_repriced (fill moved to
    max(level, open) for longs, min(level, open) for shorts) plus the signed fill slippage in %."""
    sg = side_sign(df).to_numpy()
    lvl = df.entry_price.to_numpy(float)
    op = df.open_1m.to_numpy(float)
    gap = np.where(sg > 0, op > lvl * (1 + GAP_TOL), op < lvl * (1 - GAP_TOL))
    df["gap_through"] = pd.Series(gap, index=df.index) & df.open_1m.notna()
    fill = np.where(df.gap_through, op, lvl)
    if "exit_price" in df:
        ex = df.exit_price.to_numpy(float)
        df["pnl_repriced"] = np.where(sg > 0, (ex / fill - 1) * 100, (1 - ex / fill) * 100)
    else:
        df["pnl_repriced"] = np.nan
    df["gap_slip_pct"] = np.where(df.gap_through, sg * (fill / lvl - 1) * 100, 0.0)
    return df


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------


def pf(x: pd.Series) -> float:
    pos, neg = x[x > 0].sum(), -x[x < 0].sum()
    return float(pos / neg) if neg > 0 else float("nan")


def f2(x, d=3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def boot_ci(df: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    return day_mean_ci(df["day"], df["pnl_pct"], rng)


def bucket_table(df: pd.DataFrame, rng: np.random.Generator, ci: bool = True) -> tuple[str, dict]:
    thr = df.pnl_pct.quantile(0.95)
    big = df.pnl_pct > thr
    nbig, tot_pnl, n = int(big.sum()), df.pnl_pct.sum(), len(df)
    rows = ["| bucket | n | share | mean pnl % | median | win % | PF | share of total pnl | big winners (share) | big/trade-share | mean 95% CI |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    stats = {}
    for b in BUCKETS + ["15:15+", "pre-09:15"]:
        s = df[df.bucket == b]
        if s.empty:
            if b in BUCKETS:
                rows.append(f"| {b} | 0 | 0% | - | - | - | - | - | - | - | - |")
            continue
        lo, hi = boot_ci(s, rng) if ci else (np.nan, np.nan)
        bs = float(big[s.index].sum() / nbig) if nbig else float("nan")
        stats[b] = dict(n=len(s), mean=s.pnl_pct.mean(), pf=pf(s.pnl_pct), bigshare=bs, lo=lo, hi=hi)
        rows.append(f"| {b} | {len(s)} | {len(s)/n:.1%} | {s.pnl_pct.mean():.3f} | {s.pnl_pct.median():.3f} | "
                    f"{(s.pnl_pct > 0).mean():.1%} | {f2(pf(s.pnl_pct), 2)} | "
                    f"{s.pnl_pct.sum()/tot_pnl:.1%} | {bs:.1%} | {f2(bs / (len(s)/n), 2)} | [{f2(lo)}, {f2(hi)}] |")
    rows.append(f"| ALL | {n} | 100% | {df.pnl_pct.mean():.3f} | {df.pnl_pct.median():.3f} | {(df.pnl_pct>0).mean():.1%} | "
                f"{f2(pf(df.pnl_pct), 2)} | 100% | 100% (n={nbig}, pnl > {thr:.2f}%) | 1.00 | |")
    return "\n".join(rows), stats


def period_table(df: pd.DataFrame, col: str) -> tuple[str, dict]:
    """Mean pnl per bucket per year/month (n in brackets) plus early-vs-later difference."""
    keys = sorted(df[col].unique())
    hdr = "| " + col + " | " + " | ".join(BUCKETS) + " | <09:30 vs rest (diff, n early) | <10:00 vs rest (diff) |"
    rows = [hdr, "|" + "---|" * (len(BUCKETS) + 3)]
    pos1 = pos2 = used = 0
    for k in keys:
        s = df[df[col] == k]
        cells = []
        for b in BUCKETS:
            t = s[s.bucket == b]
            cells.append(f"{t.pnl_pct.mean():.3f} ({len(t)})" if len(t) >= 1 else "-")
        e1, r1 = s[s.mom < 570], s[s.mom >= 570]
        e2, r2 = s[s.mom < 600], s[s.mom >= 600]
        d1 = d2 = None
        if len(e1) >= 30 and len(r1) >= 30:
            d1 = e1.pnl_pct.mean() - r1.pnl_pct.mean()
        if len(e2) >= 30 and len(r2) >= 30:
            d2 = e2.pnl_pct.mean() - r2.pnl_pct.mean()
        if d1 is not None:
            used += 1
            pos1 += d1 > 0
        if d2 is not None:
            pos2 += d2 > 0
        rows.append(f"| {k} | " + " | ".join(cells) + f" | {f2(d1) if d1 is not None else '-'} ({len(e1)}) | {f2(d2) if d2 is not None else '-'} |")
    return "\n".join(rows), dict(used=used, pos1=int(pos1), pos2=int(pos2))


def hindsight_table(df: pd.DataFrame) -> str:
    rows = ["| bucket | n | entry bar = exit bar | target on entry bar | stop-type exit on entry bar | mean pnl % same-bar | mean pnl % other (= excl. same-bar) |",
            "|---|---|---|---|---|---|---|"]
    for b in BUCKETS + ["ALL"]:
        s = df if b == "ALL" else df[df.bucket == b]
        if s.empty:
            continue
        sb = s[s.same_bar]
        ot = s[~s.same_bar]
        rows.append(f"| {b} | {len(s)} | {s.same_bar.mean():.1%} | {(s.same_bar & s.is_target).mean():.1%} | "
                    f"{(s.same_bar & s.is_stop).mean():.1%} | {f2(sb.pnl_pct.mean()) if len(sb) else '-'} | "
                    f"{f2(ot.pnl_pct.mean()) if len(ot) else '-'} |")
    return "\n".join(rows)


def gap_table(df: pd.DataFrame, word: str = "above") -> str:
    rows = [f"| bucket | n | entry candle opened {word} level (gap-through) | mean pnl % as logged | mean pnl % re-priced to max(level, open) | change |",
            "|---|---|---|---|---|---|"]
    for b in BUCKETS + ["ALL"]:
        s = df if b == "ALL" else df[df.bucket == b]
        s = s[s.open_1m.notna()]
        if s.empty:
            continue
        rows.append(f"| {b} | {len(s)} | {s.gap_through.mean():.1%} | {s.pnl_pct.mean():.3f} | "
                    f"{s.pnl_repriced.mean():.3f} | {s.pnl_repriced.mean() - s.pnl_pct.mean():+.3f} |")
    e, r = df[(df.mom < 570) & df.open_1m.notna()], df[(df.mom >= 570) & df.open_1m.notna()]
    if len(e) and len(r):
        rows.append(f"| gap <09:30 minus rest | | | {e.pnl_pct.mean() - r.pnl_pct.mean():+.3f} | "
                    f"{e.pnl_repriced.mean() - r.pnl_repriced.mean():+.3f} | |")
    return "\n".join(rows)


def set_sections(book: str, source: str, df: pd.DataFrame, rng: np.random.Generator,
                 with_gap: bool, note_basis: bool = False) -> dict:
    """The (a)/(b)/(c) tables of one (book, source) set, in the form the entry-time report uses.
    Returns {parts: [markdown...], summ: overview row, comp: compact row, df: the prepared frame}."""
    parts: list[str] = []
    parts.append(f"### {book} - {source} (n={len(df)}, days={df.day.nunique()}, {df.day.min()}..{df.day.max()})\n")
    t, st = bucket_table(df, rng)
    parts.append(t + "\n")
    comp = (f"| {book} | {source} | " + " | ".join(
        (f"{st[k]['n']} / {st[k]['mean']:.3f} / {f2(st[k]['pf'], 2)} / {st[k]['bigshare']:.0%}" if k in st else "-")
        for k in BUCKETS) + " |")
    t2, d2 = "", df
    if "tier" in df:
        d2 = df[~df.tier.isin(["NonMember", "NA"])]
        t2, _ = bucket_table(d2, rng, ci=False)
        parts.append(f"Secondary view, tier NonMember/NA excluded (n={len(d2)}):\n\n" + t2 + "\n")
    col = "year" if source == "backtest" else "month"
    pt, pc = period_table(df, col)
    parts.append(f"By {col} (mean pnl % per bucket, n in brackets; difference needs >= 30 trades each side; "
                 f"early>rest in {pc['pos1']} of {pc['used']} {col}s for <09:30, {pc['pos2']} for <10:00):\n\n" + pt + "\n")
    basis = f"; basis: {df.same_bar_basis.iloc[0]}" if note_basis else ""
    parts.append(f"Entry bar vs exit bar (hindsight-fill check{basis}):\n\n" + hindsight_table(df) + "\n")
    if with_gap:
        if "open_1m" not in df:
            df = load_minute_fields(df)
        df = add_gap(df)
        word = "above" if (side_sign(df) > 0).all() else "beyond"
        parts.append(f"Gap-through repricing (backtest fills at the level even when the candle opened {word} it):\n\n"
                     + gap_table(df, word) + "\n")
    e, r = df[df.mom < 570], df[df.mom >= 570]
    diff = e.pnl_pct.mean() - r.pnl_pct.mean() if len(e) else float("nan")
    b = lambda k: f2(st[k]["mean"]) + f" ({st[k]['n']})" if k in st else "-"  # noqa: E731
    summ = (f"| {book} | {source} | {len(df)} | {len(e)/len(df):.1%} | "
            f"{f2(e.pnl_pct.mean()) if len(e) else '-'} ({len(e)}) | {b('09:30-09:59')} | {b('10:00-10:59')} | "
            f"{b('11:00-12:59')} | {b('13:00-15:14')} | {f2(diff) if len(e) else '-'} | {pc['pos1']}/{pc['used']} |")
    return {"parts": parts, "summ": summ, "comp": comp, "df": df}


SUMM_HEADER = ["| book | source | n | <09:30 share | mean <09:30 | mean 09:30-09:59 | mean 10:00-10:59 | mean 11:00-12:59 | mean 13:00-15:14 | early(<09:30) minus rest | years/months early>rest |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]


def comp_header() -> list[str]:
    return ["| book | source | " + " | ".join(BUCKETS) + " |", "|" + "---|" * (len(BUCKETS) + 2)]
