"""PREREGISTRATION_2: the vendor's best signal vs a size- and trend-matched control.

Signal: officers/directors buy >= $100K (open market, summed over 30 days), stock in the top-N by traded dollar
volume, close above its 200-day average, no officer/director sale >= $100K in the prior 90 days.
Control: every stock with the same size rank and trend on the same entry day and no recent $100K+ buy.

Timing: size rank and trend are measured at the last close ON OR BEFORE the signal date (the close before entry)
for events and controls alike, so nothing uses information from after the signal.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import backtest
from .signals import _cooldown, _prep

NAME = "vendor_exec_signal"
CHAIR_RE = re.compile(r"\b(?:CEO|CFO|PRESIDENT|CHAIR(?:MAN|WOMAN)?)\b|CHIEF EXECUTIVE|CHIEF FINANCIAL", re.I)


# ----------------------------------------------------------------------------- events
def _own(f):
    return f.is_officer.astype(bool) | f.is_director.astype(bool)


def buy_table(f4, title_re=None) -> pd.DataFrame:
    """Open-market officer/director purchases, one row per (ticker, filing_date, owner...) after _prep merging."""
    f = _prep(f4)
    b = f[(f.code == "P") & _own(f)]
    if title_re is not None:
        b = b[b.title.fillna("").str.contains(title_re)]
    return b[["ticker", "filing_date", "value"]]


def candidate_events(f4, cfg, title_re=None, window_days=30, min_buy=100_000, sell_lookback=90, min_sell=100_000):
    """Filing dates on which the trailing-30-day officer/director buying FIRST reaches min_buy, minus any
    with a >= min_sell officer/director sale (all sales, incl. 10b5-1 plans) filed in the prior 90 days."""
    f = _prep(f4)
    buys = buy_table(f4, title_re)
    daily = buys.groupby(["ticker", "filing_date"], as_index=False).value.sum()
    out = []
    for t, g in daily.groupby("ticker"):
        s = g.set_index("filing_date").value.sort_index()
        incl = s.rolling(f"{window_days}D").sum()
        before = incl - s                                    # same window, excluding today's filings
        hit = s.index[(incl >= min_buy).to_numpy() & (before < min_buy).to_numpy()]
        out += [(t, d) for d in hit]
    ev = pd.DataFrame(out, columns=["ticker", "signal_date"])
    sells = f[(f.code == "S") & _own(f) & (f.value >= min_sell)]
    by = {t: np.sort(g.filing_date.to_numpy("datetime64[ns]")) for t, g in sells.groupby("ticker")}
    keep = []
    for r in ev.itertuples():
        a = by.get(r.ticker)
        if a is None:
            keep.append(True)
            continue
        lo = np.datetime64(r.signal_date - pd.Timedelta(days=sell_lookback), "ns")
        hi = np.datetime64(r.signal_date, "ns")
        keep.append(np.searchsorted(a, hi, "right") <= np.searchsorted(a, lo, "left"))
    ev = ev[keep].reset_index(drop=True)
    ev.insert(0, "signal", NAME)
    return ev


# ----------------------------------------------------------------------------- price-side context
def _prev(a: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, a.shape[1]), dtype=bool), a[:-1]])


def prepare(panel: pd.DataFrame, dollar_vol: pd.DataFrame, cfg) -> SimpleNamespace:
    panel = panel.sort_index()
    bad = (panel <= 0) | np.isinf(panel)
    if int(bad.to_numpy().sum()):
        panel = panel.mask(bad)
    # Gaps and junk calendar rows (holidays, half days, a row only a few tickers have) must not disable the gates:
    # the last known close / dollar volume carries forward a few days, the 200-day average runs over carried closes.
    dv = (dollar_vol.drop(columns=[cfg.benchmark], errors="ignore")
          .reindex(index=panel.index, columns=panel.columns).ffill(limit=5))
    rank = dv.rank(axis=1, ascending=False, method="first").to_numpy(dtype=np.float32)
    pf = panel.ffill()
    ma = pf.rolling(200, min_periods=200).mean()
    return SimpleNamespace(
        idx=panel.index, cols=panel.columns, col={t: i for i, t in enumerate(panel.columns)},
        raw_ok=panel.notna().to_numpy(), pf=pf, rank=rank,
        trend=(pf > ma).to_numpy(), R={}, bench=cfg.benchmark)


def horizon_returns(ctx, h: int) -> np.ndarray:
    if h not in ctx.R:
        ctx.R[h] = backtest._horizon_returns(ctx.pf, h)
        ctx.R[h][~ctx.raw_ok] = np.nan
    return ctx.R[h]


def recent_buy_flag(ctx, buys: pd.DataFrame, min_buy=100_000, window_days=30) -> np.ndarray:
    """flag[i, j]: trailing-30-calendar-day officer/director buying in ticker j as of trading day i is >= min_buy."""
    flag = np.zeros((len(ctx.idx), len(ctx.cols)), dtype=bool)
    b = buys[buys.ticker.isin(ctx.col)]
    if b.empty:
        return flag
    pos = ctx.idx.searchsorted(b.filing_date.to_numpy("datetime64[ns]"), side="left")   # known from this trading day on
    ok = pos < len(ctx.idx)
    b, pos = b[ok], pos[ok]
    tick = sorted(b.ticker.unique())
    cj = {t: k for k, t in enumerate(tick)}
    mat = np.zeros((len(ctx.idx), len(tick)))
    np.add.at(mat, (pos, b.ticker.map(cj).to_numpy()), b.value.to_numpy(dtype=float))
    roll = pd.DataFrame(mat, index=ctx.idx).rolling(f"{window_days}D").sum().to_numpy()
    flag[:, [ctx.col[t] for t in tick]] = roll >= min_buy
    return flag


# ----------------------------------------------------------------------------- selection and scoring
def select(ctx, cand: pd.DataFrame, rank_n: int, cfg) -> pd.DataFrame:
    """Gate candidates on size and trend (at the close before entry), require a trade on the entry day,
    then keep the first event per ticker per cooldown window."""
    st_prev = _prev((ctx.rank <= rank_n) & ctx.trend)
    ev = cand[cand.ticker.isin(ctx.col)].copy()
    ev["idx"] = ctx.idx.searchsorted(ev.signal_date.to_numpy("datetime64[ns]"), side="right")   # strictly after
    ev = ev[ev.idx < len(ctx.idx)]
    j = ev.ticker.map(ctx.col).to_numpy()
    ev = ev[st_prev[ev.idx.to_numpy(), j] & ctx.raw_ok[ev.idx.to_numpy(), j]]
    if ev.empty:
        return ev.assign(entry_date=pd.NaT)
    ev = _cooldown(ev, cfg.cooldown_days)
    ev["entry_date"] = ctx.idx[ev.idx.to_numpy()]
    assert (ev.entry_date > ev.signal_date).all(), "look-ahead: entry on/before signal date"
    return ev


def score(ctx, sel: pd.DataFrame, rank_n: int, buy_flag: np.ndarray, cfg, horizons=("12m", "6m")) -> pd.DataFrame:
    ctrl = _prev((ctx.rank <= rank_n) & ctx.trend) & ~buy_flag & ctx.raw_ok
    cost = cfg.cost_bps / 1e4
    bj = ctx.col.get(ctx.bench)
    rows = []
    for name in horizons:
        R = horizon_returns(ctx, cfg.horizons[name])
        cache = {}
        for r in sel.itertuples():
            j = ctx.col[r.ticker]
            ret = R[r.idx, j]
            if np.isnan(ret):
                continue                                    # horizon not matured
            if r.idx not in cache:
                row = R[r.idx][ctrl[r.idx]]
                row = row[~np.isnan(row)]
                cache[r.idx] = (row.mean(), np.median(row), (row > 0).mean(),
                                np.log1p(np.clip(row, -0.9999, None)).mean()) if len(row) >= 20 else None
            cs = cache[r.idx]
            if cs is None:
                continue
            net = ret - cost
            bench = R[r.idx, bj] if bj is not None else np.nan
            rows.append((r.signal, r.ticker, r.signal_date, r.entry_date, name, net, cs[0], cs[1], cs[2],
                         net - cs[0], net > cs[1], net - bench, net - cs[1],
                         np.log1p(max(net, -0.9999)) - cs[3]))
    cols = ["signal", "ticker", "signal_date", "entry_date", "horizon", "ret", "cs_mean", "cs_median", "base_hit",
            "excess", "beat_median", "excess_bench", "excess_med", "lex"]
    return pd.DataFrame(rows, columns=cols)


def funnel(ctx, cand: pd.DataFrame, rank_n: int, cfg) -> pd.DataFrame:
    """Events surviving each gate, by signal year. Diagnostic only: shows where events are lost."""
    st_size, st_trend = _prev(ctx.rank <= rank_n), _prev(ctx.trend)
    ev = cand[cand.ticker.isin(ctx.col)].copy()
    ev["idx"] = ctx.idx.searchsorted(ev.signal_date.to_numpy("datetime64[ns]"), side="right")
    ev = ev[ev.idx < len(ctx.idx)]
    i, j = ev.idx.to_numpy(), ev.ticker.map(ctx.col).to_numpy()
    ev["size_ok"], ev["trend_ok"], ev["traded"] = st_size[i, j], st_trend[i, j], ctx.raw_ok[i, j]
    ev["all_gates"] = ev.size_ok & ev.trend_ok & ev.traded
    ev["year"] = ev.signal_date.dt.year
    g = ev.groupby("year")
    t = pd.DataFrame({"candidates (after no-sale)": g.size(), "top-N size": g.size_ok.sum(), "above 200d avg": g.trend_ok.sum(),
                      "traded entry day": g.traded.sum(), "all gates": g.all_gates.sum()})
    return t.astype(int)


def calendar_check(ctx) -> pd.DataFrame:
    """Per year: number of calendar rows and the share of tickers priced on the thinnest rows. ~252 rows and
    a high minimum share is a healthy calendar; extra thin rows are junk dates."""
    share = pd.Series(ctx.raw_ok.mean(axis=1), index=ctx.idx)
    g = share.groupby(share.index.year)
    return pd.DataFrame({"calendar rows": g.size(), "rows <20% of tickers priced": g.apply(lambda x: int((x < 0.2).sum())),
                         "median share priced": g.median().round(2)})


# ----------------------------------------------------------------------------- verdict and report
def verdict(res12: pd.DataFrame, cfg) -> dict:
    """Primary test exactly as written in PREREGISTRATION_2.md."""
    n = len(res12)
    out = {"n": n}
    if n < 80:
        out["result"] = "INCONCLUSIVE (fewer than 80 events: underpowered, claim nothing)"
        return out
    s = backtest.summarize(res12, cfg, by=("signal",)).iloc[0]
    y = res12.assign(year=res12.signal_date.dt.year)
    ys = backtest.summarize(y, cfg, by=("signal", "year"))
    ys = ys[ys.n >= 5]
    share = float((ys.geo_excess > 0).mean()) if len(ys) else float("nan")
    c1 = bool(s.geo_excess > 0 and s.ci_lo > 0)
    c2 = bool(s.hit_rate - s.base_hit >= 0.05)
    c3 = bool(share >= 0.65)
    out.update(geo_excess=s.geo_excess, ci_lo=s.ci_lo, ci_hi=s.ci_hi, hit_rate=s.hit_rate, base_hit=s.base_hit,
               pos_year_share=share, years=len(ys), c1_ci_above_zero=c1, c2_hit_gap_5pts=c2, c3_years_65pct=c3)
    out["result"] = "PASS" if (c1 and c2 and c3) else "FAIL"
    return out


def _fmt(df: pd.DataFrame) -> str:
    from .report import _md
    return _md(df)


def build_report(results: dict, cfg, rank_n: int = 500) -> str:
    """results: {variant_name: res DataFrame}. The 'primary' variant at 12m is the pre-registered test."""
    from .report import SHOW
    prim = results["primary"]
    p12 = prim[prim.horizon == "12m"]
    v = verdict(p12, cfg)
    parts = ["# Vendor-signal replication (PREREGISTRATION_2)\n",
             f"Signal: officer/director buys >= $100K in 30 days, top-{rank_n} by traded dollar volume, above 200-day average, "
             "no officer/director sale >= $100K in 90 days. Control: same size rank and trend on the same entry day, no recent $100K+ buy. "
             f"Costs {cfg.cost_bps:.0f} bps. Vendor's claim for this signal: 75% higher after 12 months, 103 results, +27.5% average gain on the winners.\n",
             "## Primary test (12 months)\n", f"**Result: {v['result']}**\n"]
    if "geo_excess" in v:
        parts.append(
            f"- geo_excess {v['geo_excess']:+.1%}, CI [{v['ci_lo']:+.1%}, {v['ci_hi']:+.1%}] -> criterion 1 {'met' if v['c1_ci_above_zero'] else 'NOT met'}\n"
            f"- hit rate {v['hit_rate']:.0%} vs control {v['base_hit']:.0%} (gap {v['hit_rate'] - v['base_hit']:+.1%}) -> criterion 2 {'met' if v['c2_hit_gap_5pts'] else 'NOT met'}\n"
            f"- years with positive geo_excess (n>=5): {v['pos_year_share']:.0%} of {v['years']} -> criterion 3 {'met' if v['c3_years_65pct'] else 'NOT met'}\n")
    if len(p12):
        r = p12.ret
        parts.append("\n## Raw numbers, comparable to the vendor's\n")
        parts.append(_fmt(pd.DataFrame([{
            "events": len(p12), "first signal": p12.signal_date.min().date(), "last signal": p12.signal_date.max().date(),
            "raw hit rate": (r > 0).mean(), "avg gain, winners only": r[r > 0].mean(),
            "avg return, ALL events": r.mean(), "median return": r.median(), "avg loss, losers": r[r <= 0].mean(),
            "control hit rate": p12.base_hit.mean(), "control median ret": p12.cs_median.mean()}]).assign(
            **{"raw hit rate": lambda d: d["raw hit rate"].map("{:.0%}".format),
               "control hit rate": lambda d: d["control hit rate"].map("{:.0%}".format),
               "avg gain, winners only": lambda d: d["avg gain, winners only"].map("{:+.1%}".format),
               "avg return, ALL events": lambda d: d["avg return, ALL events"].map("{:+.1%}".format),
               "median return": lambda d: d["median return"].map("{:+.1%}".format),
               "avg loss, losers": lambda d: d["avg loss, losers"].map("{:+.1%}".format),
               "control median ret": lambda d: d["control median ret"].map("{:+.1%}".format)})))
        parts.append("\n## By signal year (12m)\n")
        y = p12.assign(year=p12.signal_date.dt.year)
        ys = backtest.summarize(y, cfg, by=("signal", "year"))[["signal", "year", "n", "hit_rate", "base_hit", "beat_median", "med_excess", "geo_excess"]]
        parts.append(_fmt(ys))
    parts.append("\n## Sensitivities and variants (reported, no claims)\n")
    for name, res in results.items():
        if res.empty:
            parts.append(f"\n**{name}**: no events\n")
            continue
        s = backtest.summarize(res, cfg)
        parts.append(f"\n**{name}**\n\n" + _fmt(s[SHOW]))
    return "\n".join(parts)


# ----------------------------------------------------------------------------- vendor-style raw measurement (EXPLORATORY)
def _pf(ctx):
    if not hasattr(ctx, "P"):
        ctx.P = ctx.pf.to_numpy(dtype=float)
    return ctx.P


def raw_returns(ctx, sel: pd.DataFrame, h: int, entry: str = "next") -> pd.DataFrame:
    """Vendor-style: raw price change over h trading rows, NO costs, NO control.
    entry='next': close of the first trading day after the filing date (tradeable).
    entry='same': last close on or before the filing date ('from the day the signal appears')."""
    P = _pf(ctx)
    i = sel.idx.to_numpy() - (1 if entry == "same" else 0)
    j = sel.ticker.map(ctx.col).to_numpy()
    ok = (i + h < len(ctx.idx)) & (i >= 0)
    ret = P[i[ok] + h, j[ok]] / P[i[ok], j[ok]] - 1
    out = pd.DataFrame({"year": sel.signal_date.dt.year.to_numpy()[ok], "ret": ret, "i": i[ok]})
    return out[np.isfinite(out.ret)]


def baseline_hit(ctx, h: int, mask=None) -> pd.Series:
    """Share of (stock, day) pairs higher h rows later, by year, plus 'all'. mask restricts the pairs."""
    R = horizon_returns(ctx, h)
    valid = ~np.isnan(R) if mask is None else (~np.isnan(R) & mask)
    up = (R > 0) & valid
    yrs = ctx.idx.year.to_numpy()
    s = pd.Series({y: up[yrs == y].sum() / max(valid[yrs == y].sum(), 1) for y in np.unique(yrs) if valid[yrs == y].sum()})
    s["all"] = up.sum() / max(valid.sum(), 1)
    return s


def raw_row(ctx, sel, cfg, label):
    r12, r12s, r6 = raw_returns(ctx, sel, 252), raw_returns(ctx, sel, 252, "same"), raw_returns(ctx, sel, 126)
    if r12.empty:
        return {"signal": label, "results": 0}
    yh = r12.groupby("year").ret.agg(n="size", hit=lambda x: (x > 0).mean())
    yh = yh[yh.n >= 5]
    worst = f"{int(yh.hit.idxmin())}: {yh.hit.min():.0%}" if len(yh) else ""
    return {"signal": label, "results": len(r12), "right 12m": f"{(r12.ret > 0).mean():.0%}",
            "right 12m (same-day entry)": f"{(r12s.ret > 0).mean():.0%}",
            "avg gain, winners": f"{r12.ret[r12.ret > 0].mean():+.1%}", "avg, all results": f"{r12.ret.mean():+.1%}",
            "down 20%+": f"{(r12.ret <= -0.2).mean():.0%}", "worst year": worst, "right 6m": f"{(r6.ret > 0).mean():.0%}"}


def raw_report(ctx, f4, cfg) -> str:
    inf = float("inf")
    cands = {"no insider sale in 90 days": candidate_events(f4, cfg),
             "(no sale filter off)": candidate_events(f4, cfg, min_sell=inf),
             "CEO/CFO/President/Chair": candidate_events(f4, cfg, title_re=CHAIR_RE, min_sell=inf)}
    flag = recent_buy_flag(ctx, buy_table(f4))
    rows, sels = [], {}
    for n in (300, 500, 1000):
        ctrl = _prev((ctx.rank <= n) & ctx.trend) & ~flag & ctx.raw_ok
        same = baseline_hit(ctx, 252, ctrl)
        for lab, c in cands.items():
            sel = select(ctx, c, n, cfg)
            sels[(n, lab)] = (sel, same)
            row = raw_row(ctx, sel, cfg, f"Exec buy, top-{n} size, stock rising, {lab}")
            row["same filters, NO buy: right 12m"] = f"{same['all']:.0%}"
            rows.append(row)
    anyco = baseline_hit(ctx, 252)
    sel, same = sels[(500, "no insider sale in 90 days")]
    r = raw_returns(ctx, sel, 252)
    by = r.groupby("year").ret.agg(results="size", right=lambda x: (x > 0).mean())
    by["same filters, no buy"] = same.reindex(by.index)
    by["any listed company"] = anyco.reindex(by.index)
    for c in ("right", "same filters, no buy", "any listed company"):
        by[c] = by[c].map(lambda v: f"{v:.0%}" if pd.notna(v) else "")
    late = r[r.year >= 2022]
    parts = ["# Vendor's measurement, reproduced (EXPLORATORY - not pre-registered, no claims)\n",
             "Measured his way: share price higher 12 months later, no trading costs, no control group, one result per company per year. "
             "'Stock rising' = above the 200-day average. Size = rank by traded dollar volume (his is '$10B+ held by institutions', "
             "which we cannot compute; top-300 to top-500 should bracket it).\n",
             f"**Any listed company, any day, higher 12 months later: {anyco['all']:.0%}** (vendor: 49%)\n",
             pd.DataFrame(rows).to_markdown(index=False),
             "\nVendor's table: 103 results 75% (with no-sale filter); 215 results 68% (without); 65 results 69% (CEO/CFO/Chair).\n",
             "\n## Top-500, no insider sale: by signal year\n", by.reset_index().to_markdown(index=False),
             f"\n\nSignals from 2022 on only: {len(late)} results, {(late.ret > 0).mean():.0%} right." if len(late) else ""]
    return "\n".join(parts)
