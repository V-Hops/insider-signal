"""Prices. One CSV per ticker (Date,Close) in data/prices/. Provider is pluggable.

Two things decide whether a backtest is honest:
  1. Use ADJUSTED closes (splits + dividends).
  2. Include DELISTED tickers. A universe of today's survivors inflates every
     hit rate. Paid sources (Tiingo, Polygon, Sharadar) carry delisted names;
     yfinance and Stooq mostly do not.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def fetch_yfinance(ticker: str, start="2005-01-01") -> pd.Series:
    import yfinance as yf
    s = yf.Ticker(ticker.replace(".", "-")).history(start=start, auto_adjust=True)["Close"]
    if s.empty:
        raise ValueError("no data (delisted or bad symbol)")
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    s.name = ticker
    return s.dropna()


def fetch_stooq(ticker: str) -> pd.Series:
    df = pd.read_csv(f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d",
                     parse_dates=["Date"], index_col="Date")
    return df["Close"].rename(ticker).dropna()


def fetch_eodhd(ticker: str, start: str = "2015-01-01") -> pd.DataFrame:
    """EODHD end-of-day (needs env var EODHD_API_KEY; never put the key in a file or in chat).
    Returns Close (split+dividend adjusted), RawClose (unadjusted) and Volume, so that
    RawClose*Volume is a true traded-dollar-volume size proxy. Delisted tickers keep history.
    Errors report only the HTTP status: the request URL contains the key and must never be printed."""
    import os

    import requests
    key = os.environ.get("EODHD_API_KEY")
    if not key:
        raise RuntimeError("EODHD_API_KEY is not set")
    sym = ticker.replace(".", "-") + ".US"
    r = requests.get(f"https://eodhd.com/api/eod/{sym}",
                     params={"api_token": key, "fmt": "json", "from": start, "period": "d"}, timeout=60)
    if r.status_code != 200:
        raise ValueError(f"HTTP {r.status_code}")
    rows = r.json()
    if not rows:
        raise ValueError("no data")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    out = df.set_index("date")[["adjusted_close", "close", "volume"]]
    out.columns = ["Close", "RawClose", "Volume"]
    return out.dropna(subset=["Close"]).sort_index()


def download_prices(tickers, dest: Path, fetch=fetch_yfinance, pause: float = 0.3) -> None:
    import time
    dest.mkdir(parents=True, exist_ok=True)
    todo = [t for t in sorted(set(tickers)) if not (dest / f"{t}.csv").exists()]
    ok = 0
    for n, t in enumerate(todo, 1):
        try:
            got = fetch(t)
            if isinstance(got, pd.Series):
                got = got.to_frame("Close")
            got.index.name = "Date"
            got.to_csv(dest / f"{t}.csv")
            ok += 1
        except Exception as e:
            print(f"  no prices for {t}: {e}")
        if n % 25 == 0:
            print(f"  {n}/{len(todo)} tried, {ok} ok", flush=True)
        time.sleep(pause)
    print(f"prices: {ok}/{len(todo)} downloaded (missing ones are mostly delisted names: survivorship bias)")


def load_dollar_volume(dest: Path, tickers=None, window: int = 60) -> pd.DataFrame:
    """Trailing median traded dollar volume (RawClose*Volume): a size proxy for 'large company' tests.
    Only files saved by the EODHD fetcher have the needed columns."""
    cols = {}
    for f in dest.glob("*.csv"):
        t = f.stem
        if tickers is not None and t not in tickers:
            continue
        d = pd.read_csv(f, parse_dates=[0], index_col=0)
        if {"RawClose", "Volume"} <= set(d.columns):
            cols[t] = (d.RawClose * d.Volume).rolling(window, min_periods=min(20, window)).median()
    return pd.DataFrame(cols).sort_index()


def load_panel(dest: Path, tickers=None) -> pd.DataFrame:
    """Wide DataFrame: index=trading date, columns=ticker, values=adjusted close."""
    cols = {}
    for f in dest.glob("*.csv"):
        t = f.stem
        if tickers is not None and t not in tickers:
            continue
        cols[t] = pd.read_csv(f, parse_dates=[0], index_col=0).iloc[:, 0]
    return pd.DataFrame(cols).sort_index()
