"""Markdown report: in-sample vs out-of-sample, per signal and horizon, plus by-year."""
from __future__ import annotations

import pandas as pd

from .backtest import split_oos, summarize

FMT = {"hit_rate": "{:.0%}", "base_hit": "{:.0%}", "beat_median": "{:.0%}", "mean_ret": "{:+.1%}",
       "mean_excess": "{:+.1%}", "geo_excess": "{:+.1%}", "med_excess": "{:+.1%}", "ci_lo": "{:+.1%}", "ci_hi": "{:+.1%}",
       "excess_vs_bench": "{:+.1%}", "z_vs_50": "{:+.1f}", "t_month_clustered": "{:+.1f}"}

SHOW = ["signal", "horizon", "n", "hit_rate", "base_hit", "beat_median", "z_vs_50",
        "med_excess", "geo_excess", "ci_lo", "ci_hi", "t_month_clustered"]


def _md(df: pd.DataFrame) -> str:
    d = df.copy()
    for c, f in FMT.items():
        if c in d:
            d[c] = d[c].map(lambda v: f.format(v) if pd.notna(v) else "")
    return d.to_markdown(index=False)


def build(res: pd.DataFrame, cfg) -> str:
    ins, oos = split_oos(res, cfg.oos_start)
    order = {k: i for i, k in enumerate(cfg.horizons)}
    parts = ["# Signal backtest\n",
             f"Costs {cfg.cost_bps:.0f} bps round trip. Entry = next trading day after public date. "
             f"Out-of-sample starts {cfg.oos_start}.\n",
             "Read `hit_rate` against `base_hit`, not against 50%. `beat_median` null is 50%. "
             "`med_excess` = typical return minus the median stock over the same days; `geo_excess` = compounding rate vs the average stock (log-based, robust to a few huge winners); both after costs. `ci_lo/ci_hi` is a month-clustered bootstrap CI of `geo_excess`; if it spans 0 there is no proven edge.\n"]
    for title, d in (("In-sample", ins), ("Out-of-sample", oos)):
        parts.append(f"\n## {title}\n")
        if d.empty:
            parts.append("_no events_\n")
            continue
        s = summarize(d, cfg)
        s["o"] = s.horizon.map(order)
        parts.append(_md(s.sort_values(["signal", "o"])[SHOW]))
    for hz in [h for h in ("6m", "12m") if h in cfg.horizons]:
        ry = res[res.horizon == hz].copy()
        if ry.empty:
            continue
        ry["year"] = ry.signal_date.dt.year
        y = summarize(ry, cfg, by=("signal", "year"))
        y = y[y.n >= 5][["signal", "year", "n", "hit_rate", "base_hit", "beat_median", "med_excess", "geo_excess"]]
        pos = y.assign(pos=y.geo_excess > 0).groupby("signal").pos.agg(["sum", "count"])
        parts.append(f"\n## By year ({hz} horizon, n>=5)\nA signal that works in one year only is not a signal.\n")
        parts.append(_md(y.sort_values(["signal", "year"])))
        parts.append("\nYears with positive geo_excess: " + ", ".join(f"{k} {int(r['sum'])}/{int(r['count'])}" for k, r in pos.iterrows()) + "\n")
    return "\n".join(parts)
