"""Ingestion: SEC Form 4 (insiders) and a normalised Congress trades file.

Form 4 comes from the SEC's free quarterly "Insider Transactions Data Sets":
https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
Run this on a machine that can reach sec.gov (your laptop or GitHub Actions).

NOTE: column names below follow the SEC's published layout (SUBMISSION /
REPORTINGOWNER / NONDERIV_TRANS). Not verified against a live download from the
build environment, so parse_quarter() fails loudly if a column is missing.
"""
from __future__ import annotations

import re
import time
import zipfile
from pathlib import Path

import pandas as pd

SEC_URL = ("https://www.sec.gov/files/structureddata/data/"
           "insider-transactions-data-sets/{y}q{q}_form345.zip")

EVENT_COLS = ["ticker", "filing_date", "trade_date", "owner", "is_officer", "is_director",
              "is_ten_pct", "title", "code", "shares", "price", "value", "accession"]

CSUITE = re.compile(r"\b(?:CEO|CFO|COO|CIO|CTO|PRESIDENT|CHIEF|CHAIR(?:MAN|WOMAN)?)\b", re.I)


def download_quarter(year: int, q: int, dest: Path, user_agent: str) -> Path:
    import requests
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{year}q{q}_form345.zip"
    if out.exists():
        return out
    r = requests.get(SEC_URL.format(y=year, q=q), headers={"User-Agent": user_agent}, timeout=120)
    r.raise_for_status()
    out.write_bytes(r.content)
    time.sleep(0.5)  # SEC fair-access policy: stay well under 10 requests/second
    return out


def _read(z: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    with z.open(name) as f:
        df = pd.read_csv(f, sep="\t", dtype=str, low_memory=False)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{name}: missing columns {missing}; SEC layout may have changed. Have: {list(df.columns)}")
    return df[cols]


def parse_quarter(zip_path: Path) -> pd.DataFrame:
    """One quarter -> one row per open-market purchase (P) or sale (S)."""
    with zipfile.ZipFile(zip_path) as z:
        sub = _read(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE",
                                          "ISSUERTRADINGSYMBOL"])
        own = _read(z, "REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERNAME",
                                              "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"])
        tr = _read(z, "NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_DATE",
                                             "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    sub = sub[sub.DOCUMENT_TYPE == "4"]               # drop amendments to avoid double counting
    tr = tr[tr.TRANS_CODE.isin(["P", "S"])]           # P = open-market buy, S = open-market sale.
    # Awards (A), option exercises (M), tax withholding (F), gifts (G) are NOT signals.
    own = own.drop_duplicates("ACCESSION_NUMBER")      # joint filings: keep first owner
    df = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER")
    rel = df.RPTOWNER_RELATIONSHIP.fillna("")
    out = pd.DataFrame({
        "ticker": df.ISSUERTRADINGSYMBOL.str.upper().str.strip(),
        "filing_date": pd.to_datetime(df.FILING_DATE, format="%d-%b-%Y", errors="coerce"),
        "trade_date": pd.to_datetime(df.TRANS_DATE, format="%d-%b-%Y", errors="coerce"),
        "owner": df.RPTOWNERNAME,
        "is_officer": rel.str.contains("Officer", case=False),
        "is_director": rel.str.contains("Director", case=False),
        "is_ten_pct": rel.str.contains("TenPercent", case=False),
        "title": df.RPTOWNER_TITLE.fillna(""),
        "code": df.TRANS_CODE,
        "shares": pd.to_numeric(df.TRANS_SHARES, errors="coerce"),
        "price": pd.to_numeric(df.TRANS_PRICEPERSHARE, errors="coerce"),
        "accession": df.ACCESSION_NUMBER,
    })
    out["value"] = out.shares * out.price
    out = out.dropna(subset=["ticker", "filing_date", "shares", "price"])
    out = out[(out.shares > 0) & (out.price > 0) & (out.ticker != "")]
    return out[EVENT_COLS].reset_index(drop=True)


def build_form4(cfg, start_year: int, end_year: int) -> pd.DataFrame:
    frames = []
    for y in range(start_year, end_year + 1):
        for q in (1, 2, 3, 4):
            try:
                frames.append(parse_quarter(download_quarter(y, q, cfg.raw, cfg.sec_user_agent)))
            except Exception as e:  # future quarters 404; report and continue
                print(f"skip {y}q{q}: {e}")
    df = pd.concat(frames, ignore_index=True)
    df.to_pickle(cfg.data_dir / "form4_events.pkl")
    return df


# ---------------- Congress ----------------
CONGRESS_COLS = ["politician", "ticker", "trade_date", "disclosure_date", "side", "amount_low"]


def load_congress(path: Path, rename: dict | None = None) -> pd.DataFrame:
    """Load a CSV from any provider (Quiver, FMP, Capitol Trades export...).
    Pass `rename` to map their headers onto: politician, ticker, trade_date,
    disclosure_date, side ('buy'/'sell'), amount_low (USD lower bound of range)."""
    df = pd.read_csv(path)
    if rename:
        df = df.rename(columns=rename)
    missing = [c for c in CONGRESS_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Congress file missing {missing}; use rename= to map headers")
    df["ticker"] = df.ticker.astype(str).str.upper().str.strip()
    df["trade_date"] = pd.to_datetime(df.trade_date)
    df["disclosure_date"] = pd.to_datetime(df.disclosure_date)
    df["side"] = df.side.str.lower().str.strip().map(
        lambda s: "buy" if s.startswith(("buy", "purchase")) else ("sell" if s.startswith("sale") or s.startswith("sell") else s))
    return df[CONGRESS_COLS]
