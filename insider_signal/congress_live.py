"""Live Congress feed adapter. Default: Quiver Quantitative (Bearer token).

UNVERIFIED: endpoint and field names are from Quiver's public docs as I recall them
(https://api.quiverquant.com/beta/live/congresstrading; fields Representative,
TransactionDate, ReportDate, Transaction, Ticker, Range, House). Check one response
against `normalise()` before trusting it. To use another provider, write a function
that returns the normalised columns and pass it to daily.run().
"""
from __future__ import annotations

import re

import pandas as pd

QUIVER_URL = "https://api.quiverquant.com/beta/live/congresstrading"


def _low(rng) -> float:
    m = re.search(r"\$?([\d,]+)", str(rng))
    return float(m.group(1).replace(",", "")) if m else float("nan")


def normalise(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "politician": df["Representative"],
        "ticker": df["Ticker"].astype(str).str.upper().str.strip(),
        "trade_date": pd.to_datetime(df["TransactionDate"]),
        "disclosure_date": pd.to_datetime(df["ReportDate"]),
        "side": df["Transaction"].str.lower().map(lambda s: "buy" if s.startswith("purchase") else ("sell" if s.startswith("sale") else s)),
        "amount_low": df["Range"].map(_low),
    })
    return out.dropna(subset=["ticker", "disclosure_date"])


def fetch_quiver(token: str) -> pd.DataFrame:
    import requests
    r = requests.get(QUIVER_URL, headers={"Authorization": f"Bearer {token}", "accept": "application/json"}, timeout=60)
    r.raise_for_status()
    return normalise(r.json())


def update(cfg, token: str, fetch=fetch_quiver) -> pd.DataFrame:
    path = cfg.data_dir / "congress_recent.csv"
    new = fetch(token)
    old = pd.read_csv(path, parse_dates=["trade_date", "disclosure_date"]) if path.exists() else new.iloc[0:0]
    df = pd.concat([old, new]).drop_duplicates(["politician", "ticker", "trade_date", "disclosure_date", "side", "amount_low"])
    df.to_csv(path, index=False)
    return df
