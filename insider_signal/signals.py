"""Signal definitions. Each returns a DataFrame [signal, ticker, signal_date].

signal_date is ALWAYS the date the information became public (SEC filing date or
Congress disclosure date), never the trade date. That is the first day a
subscriber could know about it, and it is what keeps the backtest free of
look-ahead. Entry happens on the next trading day after signal_date.
"""
from __future__ import annotations

import pandas as pd

from .ingest import CSUITE


def _prep(f4):
    """Normalise before any threshold is applied (idempotent):
    1. drop exact duplicate prints (same owner/day/code/size/price filed twice);
    2. merge partial fills: one purchase executed in several lots at slightly different prices
       is ONE purchase, so min-value thresholds apply to the owner's total for that day;
    3. add the 10b5-1 flag if missing. Plan SALES are routine and must not block the
       'no insider selling' filter."""
    f4 = f4.copy()
    if "plan_10b5" not in f4:
        f4["plan_10b5"] = False
    f4["plan_10b5"] = f4.plan_10b5.fillna(False).astype(bool)
    f4 = f4.drop_duplicates(["ticker", "owner", "trade_date", "code", "shares", "price"])
    key = ["ticker", "filing_date", "owner", "trade_date", "code"]
    agg = f4.groupby(key, as_index=False, sort=False).agg(
        is_officer=("is_officer", "max"), is_director=("is_director", "max"),
        is_ten_pct=("is_ten_pct", "max"), title=("title", "first"), shares=("shares", "sum"),
        value=("value", "sum"), plan_10b5=("plan_10b5", "max"), accession=("accession", "first"))
    agg["price"] = agg.value / agg.shares
    return agg


def _out(name, df):
    o = df[["ticker", "signal_date"]].copy()
    o.insert(0, "signal", name)
    return o


def _cooldown(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Keep the first event per (signal, ticker) per `days` window -> no overlapping holds."""
    keep, last = [], {}
    for i, r in df.sort_values("signal_date").iterrows():
        k = (r.signal, r.ticker)
        if k not in last or (r.signal_date - last[k]).days >= days:
            keep.append(i)
            last[k] = r.signal_date
    return df.loc[keep]


# ---------- insider ----------
def baseline_any_buy(f4, cfg):
    b = f4[(f4.code == "P") & (f4.value >= cfg.baseline_min_value)]
    return _out("baseline_any_buy", b.rename(columns={"filing_date": "signal_date"}))


def exec_buy_no_sell(f4, cfg):
    """Officer buys >= min value AND no insider at that company sold in prior N days."""
    buys = _prep(f4)
    buys = buys[(buys.code == "P") & buys.is_officer & (buys.value >= cfg.min_buy_value) & ~buys.plan_10b5].copy()
    f4 = _prep(f4)
    sells = f4[(f4.code == "S") & ~f4.plan_10b5][["ticker", "filing_date"]]
    sells_by = {t: g.filing_date.values for t, g in sells.groupby("ticker")}
    ok = []
    for _, r in buys.iterrows():
        s = pd.to_datetime(sells_by.get(r.ticker, []))
        lo = r.filing_date - pd.Timedelta(days=cfg.no_sell_lookback_days)
        ok.append(not ((s >= lo) & (s <= r.filing_date)).any())
    buys = buys[ok]
    return _out("exec_buy_no_sell", buys.rename(columns={"filing_date": "signal_date"}))


def ceo_cfo_buy(f4, cfg):
    b = f4[(f4.code == "P") & (f4.value >= cfg.min_buy_value) & f4.title.str.contains(CSUITE)]
    return _out("ceo_cfo_buy", b.rename(columns={"filing_date": "signal_date"}))


def cluster_buy(f4, cfg):
    """>= N distinct insiders buy within a window; date = filing of the Nth."""
    b = f4[(f4.code == "P") & (f4.value >= cfg.baseline_min_value)].sort_values("filing_date")
    rows = []
    for t, g in b.groupby("ticker"):
        dates, owners = g.filing_date.values, g.owner.values
        for i in range(len(g)):
            win = (dates >= dates[i] - pd.Timedelta(days=cfg.cluster_window_days).to_timedelta64()) & (dates <= dates[i])
            if len(set(owners[win])) >= cfg.cluster_n:
                rows.append((t, pd.Timestamp(dates[i])))
    return _out("cluster_buy", pd.DataFrame(rows, columns=["ticker", "signal_date"])) if rows else _empty("cluster_buy")


# ---------- congress ----------
def _cong_buys(cg, cfg):
    return cg[(cg.side == "buy") & (cg.amount_low >= cfg.congress_min_amount)]


def congress_buy(cg, cfg):
    return _out("congress_buy", _cong_buys(cg, cfg).rename(columns={"disclosure_date": "signal_date"}))


def congress_leader_buy(cg, cfg):
    b = _cong_buys(cg, cfg)
    b = b[b.politician.isin(cfg.congress_leaders)]
    return _out("congress_leader_buy", b.rename(columns={"disclosure_date": "signal_date"}))


def exec_plus_congress(f4, cg, cfg):
    """Executive buy and Congress buy in same ticker within a window; date = the later one."""
    ex = exec_buy_no_sell(f4, cfg)
    co = congress_buy(cg, cfg)
    w = pd.Timedelta(days=cfg.exec_congress_window_days)
    m = ex.merge(co, on="ticker", suffixes=("_e", "_c"))
    m = m[(m.signal_date_e - m.signal_date_c).abs() <= w]
    if m.empty:
        return _empty("exec_plus_congress")
    m["signal_date"] = m[["signal_date_e", "signal_date_c"]].max(axis=1)
    return _out("exec_plus_congress", m)


def _empty(name):
    return pd.DataFrame({"signal": [], "ticker": [], "signal_date": pd.to_datetime([])})


def build_all(f4, cg, cfg) -> pd.DataFrame:
    parts = []
    if f4 is not None:
        f4 = _prep(f4)
        parts += [baseline_any_buy(f4, cfg), exec_buy_no_sell(f4, cfg), ceo_cfo_buy(f4, cfg), cluster_buy(f4, cfg)]
    if cg is not None:
        parts += [congress_buy(cg, cfg)]
        if cfg.congress_leaders:
            parts += [congress_leader_buy(cg, cfg)]
        if f4 is not None:
            parts += [exec_plus_congress(f4, cg, cfg)]
    ev = pd.concat(parts, ignore_index=True)
    ev["signal_date"] = pd.to_datetime(ev.signal_date)
    return _cooldown(ev, cfg.cooldown_days).reset_index(drop=True)
