"""Event-study backtest.

For each signal event:
  entry  = close of the first trading day STRICTLY AFTER signal_date
  exit   = close `h` trading days after entry
  control= same entry day, same horizon, every other stock in the universe
           (optionally restricted to the event's size bucket)

Headline numbers are measured against the control, not against zero:
  hit_rate       how often the stock was up (what marketing pages quote)
  base_hit       how often a random stock was up over the identical windows
  beat_median    how often the event beat the median stock (null = 50%)
  med_excess     median(ret - cross-sectional MEDIAN), after costs
  geo_excess     exp(mean(log(1+ret) - universe mean log(1+ret))) - 1: how much faster than the
                 AVERAGE stock's compounding. Log returns tame the skew; plain mean-based excess is
                 dominated by a few multi-baggers and is misleading in both directions.
A signal is interesting only if beat_median and geo_excess are clearly > null,
and the clustered t-stat / bootstrap CI agree.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _horizon_returns(pf: pd.DataFrame, h: int) -> np.ndarray:
    # copy=True: pandas 3 returns read-only arrays from .values / to_numpy()
    R = (pf.shift(-h) / pf - 1.0).to_numpy(dtype=float, copy=True)
    R[~np.isfinite(R)] = np.nan             # 0 -> x or x -> 0/0 prints are data errors, not returns
    return R


def run(panel: pd.DataFrame, events: pd.DataFrame, cfg, buckets: pd.Series | None = None) -> pd.DataFrame:
    """Return one row per (event, horizon)."""
    panel = panel.sort_index()
    bad = (panel <= 0) | np.isinf(panel)
    n_bad = int(bad.to_numpy().sum())
    if n_bad:
        print(f"WARNING: {n_bad} non-positive/infinite prices set to missing "
              f"(tickers: {', '.join(list(panel.columns[bad.any().to_numpy()])[:10])})")
        panel = panel.mask(bad)
    raw_ok = panel.notna().values
    pf = panel.ffill()                      # a delisted name is held flat at its last price
    idx_dates = panel.index
    col = {t: i for i, t in enumerate(panel.columns)}
    bcol = None
    if buckets is not None:
        b = buckets.reindex(panel.columns)
        bcol = {k: np.where(b.values == k)[0] for k in b.dropna().unique()}
    bench_i = col.get(cfg.benchmark)

    ev = events[events.ticker.isin(col)].copy()
    ev["idx"] = idx_dates.searchsorted(ev.signal_date.values, side="right")  # strictly after
    ev = ev[ev.idx < len(idx_dates)]
    ev = ev[[raw_ok[i, col[t]] for i, t in zip(ev.idx, ev.ticker)]]          # must trade on entry day
    ev["entry_date"] = idx_dates[ev.idx.values]
    assert (ev.entry_date > ev.signal_date).all(), "look-ahead: entry on/before signal date"
    cost = cfg.cost_bps / 1e4

    out = []
    for name, h in cfg.horizons.items():
        R = _horizon_returns(pf, h)
        R[~raw_ok] = np.nan                 # no entry on a day the stock didn't trade
        cache = {}
        for r in ev.itertuples():
            ret = R[r.idx, col[r.ticker]]
            if np.isnan(ret):
                continue                    # horizon not yet matured
            key = (r.idx, buckets.get(r.ticker) if buckets is not None else None)
            if key not in cache:
                row = R[r.idx]
                if bcol is not None and key[1] in bcol:
                    row = row[bcol[key[1]]]
                row = row[~np.isnan(row)]
                cache[key] = (row.mean(), np.median(row), (row > 0).mean(), len(row),
                              np.log1p(np.clip(row, -0.9999, None)).mean()) if len(row) >= 20 else None
            cs = cache[key]
            if cs is None:
                continue
            bench = R[r.idx, bench_i] if bench_i is not None else np.nan
            out.append((r.signal, r.ticker, r.signal_date, r.entry_date, name, ret - cost,
                        cs[0], cs[1], cs[2], ret - cost - cs[0], ret - cost > cs[1], ret - cost - bench, ret - cost - cs[1],
                        np.log1p(max(ret - cost, -0.9999)) - cs[4]))
    cols = ["signal", "ticker", "signal_date", "entry_date", "horizon", "ret", "cs_mean", "cs_median",
            "base_hit", "excess", "beat_median", "excess_bench", "excess_med", "lex"]
    return pd.DataFrame(out, columns=cols)


def _boot_ci(vals: pd.Series, groups: pd.Series, n_boot: int, seed: int):
    """Cluster bootstrap over entry months: events in the same month share market conditions."""
    g = [v.values for _, v in vals.groupby(groups)]
    if len(g) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(g), len(g))
        means.append(np.concatenate([g[i] for i in pick]).mean())
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarize(res: pd.DataFrame, cfg, by=("signal", "horizon")) -> pd.DataFrame:
    rows = []
    for k, d in res.groupby(list(by)):
        n = len(d)
        month = d.entry_date.dt.to_period("M")
        mm = d.groupby(month).lex.mean()
        t = mm.mean() / (mm.std(ddof=1) / math.sqrt(len(mm))) if len(mm) > 2 and mm.std(ddof=1) > 0 else np.nan
        br = d.beat_median.mean()
        z = (br - 0.5) / math.sqrt(0.25 / n)
        lo, hi = _boot_ci(d.lex, month, cfg.n_boot, cfg.seed)
        lo, hi = np.exp(lo) - 1, np.exp(hi) - 1
        rows.append({**dict(zip(by, k if isinstance(k, tuple) else (k,))),
                     "n": n, "months": len(mm), "hit_rate": (d.ret > 0).mean(), "base_hit": d.base_hit.mean(),
                     "beat_median": br, "z_vs_50": z, "mean_ret": d.ret.mean(),
                     "mean_excess": d.excess.mean(),          # vs universe MEAN: dominated by a few huge winners, do not rely on it
                     "med_excess": d.excess_med.median(),     # typical event minus the median stock, same days
                     "geo_excess": np.exp(d.lex.mean()) - 1,  # avg log return minus universe avg log return, exponentiated
                     "t_month_clustered": t,
                     "ci_lo": lo, "ci_hi": hi, "excess_vs_bench": d.excess_bench.mean()})
    return pd.DataFrame(rows)


def split_oos(res: pd.DataFrame, oos_start: str):
    cut = pd.Timestamp(oos_start)
    return res[res.signal_date < cut], res[res.signal_date >= cut]


def coverage(panel: pd.DataFrame, events: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How many events have a price series that ENDS before the holding period does?
    Those are delistings/acquisitions/bankruptcies (held flat at the last price) or RENAMES
    (wrongly held flat). Returns (share per signal x horizon, most affected tickers)."""
    panel = panel.sort_index()
    last = panel.apply(lambda c: c.last_valid_index())
    pos = {t: panel.index.get_loc(d) for t, d in last.items() if d is not None}
    ev = events[events.ticker.isin(pos)].copy()
    ev["idx"] = panel.index.searchsorted(ev.signal_date.values, side="right")
    ev = ev[ev.idx < len(panel)]
    rows, bad = [], []
    for name, h in cfg.horizons.items():
        mature = ev[ev.idx + h < len(panel)]
        early = mature[[pos[t] < i + h for t, i in zip(mature.ticker, mature.idx)]]
        for sig, g in mature.groupby("signal"):
            rows.append((sig, name, len(g), (early.signal == sig).sum()))
        if name == list(cfg.horizons)[len(cfg.horizons) // 2]:
            e = early.assign(last_date=[last[t].date() for t in early.ticker])
            bad = e.groupby(["ticker", "last_date"]).size().sort_values(ascending=False).head(25)
    tab = pd.DataFrame(rows, columns=["signal", "horizon", "events", "ends_early"])
    tab["share"] = tab.ends_early / tab.events
    return tab, bad.reset_index(name="events") if len(bad) else pd.DataFrame()
