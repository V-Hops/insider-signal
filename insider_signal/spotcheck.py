"""Spot-check individual signal events against the actual price path, so you can
eyeball a few by hand (and compare with Yahoo/TradingView) before trusting the backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd


def spot(panel: pd.DataFrame, events: pd.DataFrame, horizons: dict, bench: str = "SPY") -> pd.DataFrame:
    pf = panel.sort_index().ffill()
    rows = []
    for r in events.itertuples():
        if r.ticker not in pf or bench not in pf:
            continue
        i = pf.index.searchsorted(pd.Timestamp(r.signal_date), side="right")   # strictly after
        if i >= len(pf) or pd.isna(panel.sort_index()[r.ticker].iloc[i]):
            continue
        e, b0 = pf[r.ticker].iloc[i], pf[bench].iloc[i]
        row = dict(signal=r.signal, ticker=r.ticker, signal_date=pd.Timestamp(r.signal_date).date(),
                   entry_date=pf.index[i].date(), entry_px=round(float(e), 2))
        for name, h in horizons.items():
            ok = i + h < len(pf)
            row[name] = pf[r.ticker].iloc[i + h] / e - 1 if ok else np.nan
            row[name + "_spy"] = pf[bench].iloc[i + h] / b0 - 1 if ok else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(df: pd.DataFrame, horizons: dict) -> str:
    d = df.copy()
    for h in horizons:
        d[h] = [("" if pd.isna(a) else f"{a:+.1%} (SPY {b:+.1%})") for a, b in zip(df[h], df[h + "_spy"])]
    d = d[["signal", "ticker", "signal_date", "entry_date", "entry_px", *horizons]]
    return d.to_markdown(index=False)
