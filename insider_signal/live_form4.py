"""Daily Form 4 ingestion straight from EDGAR (the bulk quarterly files lag by months).

Flow: daily form index -> every Form 4 filing path -> full submission .txt ->
<ownershipDocument> XML -> open-market P/S rows. Idempotent: accessions already
processed are skipped, so each run just re-scans the last few business days.

Respects SEC fair access: declared User-Agent, <=6 requests/second, backoff on 429/503.
Not verified against live EDGAR from the build environment (sec.gov is blocked there);
parse logic is tested on a hand-built sample of the published Form 4 XML layout.
"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

import requests
import pandas as pd

from .ingest import EVENT_COLS

LIVE_COLS = EVENT_COLS + ["plan_10b5", "accepted_at"]
BASE = "https://www.sec.gov/Archives/"
IDX_RE = re.compile(r"^(4)\s+.+?\s+\d{1,10}\s+(?:\d{8}|\d{4}-\d{2}-\d{2})\s+(edgar/data/\S+\.txt)\s*$")


class Sec:
    def __init__(self, user_agent: str, rps: float = 6.0):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.gap, self.t = 1.0 / rps, 0.0

    def get(self, url: str, missing=(404,)) -> str | None:
        for attempt in range(5):
            wait = self.gap - (time.time() - self.t)
            if wait > 0:
                time.sleep(wait)
            self.t = time.time()
            try:
                r = self.s.get(url, timeout=60)
            except (requests.ConnectionError, requests.Timeout) as e:    # dropped connection: wait and retry
                print(f"  network error ({type(e).__name__}), retry {attempt + 1}/5", flush=True)
                time.sleep(2 ** attempt * 5)
                continue
            if r.status_code in missing:
                return None
            if r.status_code in (429, 500, 502, 503, 504):                  # busy or flaky server: wait and retry
                print(f"  SEC answered {r.status_code}, retry {attempt + 1}/5", flush=True)
                time.sleep(2 ** attempt * 5)
                continue
            r.raise_for_status()
            return r.text
        raise RuntimeError(f"giving up on {url}")


def index_url(d: date) -> str:
    return f"{BASE}edgar/daily-index/{d.year}/QTR{(d.month - 1) // 3 + 1}/form.{d:%Y%m%d}.idx"


def parse_index(text: str) -> list[str]:
    """Paths of Form 4 filings (not 4/A). Each filing is listed once per filer; dedupe."""
    return sorted({m.group(2) for line in text.splitlines() if (m := IDX_RE.match(line))})


def _truthy(s) -> bool:
    return (s or "").strip().lower() in ("1", "true")


def _val(el, path):
    n = el.find(path)
    if n is None:
        return None
    v = n.find("value")
    return ((v.text if v is not None else n.text) or "").strip() or None


def parse_submission(txt: str, filing_date: pd.Timestamp) -> list[dict]:
    m = re.search(r"<ownershipDocument[^>]*>.*?</ownershipDocument>", txt, re.S)
    if not m:
        return []
    root = ET.fromstring(m.group(0))
    if (root.findtext("documentType") or "").strip() != "4":
        return []
    acc = re.search(r"ACCESSION NUMBER:\s*(\S+)", txt)
    acc_dt = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", txt)
    ticker = (root.findtext("issuer/issuerTradingSymbol") or "").upper().strip()
    own = root.find("reportingOwner")
    if own is None or not ticker:
        return []
    rel = own.find("reportingOwnerRelationship")
    rows = []
    for tr in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = (tr.findtext("transactionCoding/transactionCode") or "").strip()
        if code not in ("P", "S"):
            continue
        try:
            shares = float(_val(tr, "transactionAmounts/transactionShares"))
            price = float(_val(tr, "transactionAmounts/transactionPricePerShare"))
            tdate = pd.Timestamp((_val(tr, "transactionDate") or "")[:10])
        except (TypeError, ValueError):
            continue                       # footnoted/blank price etc.: skip, never guess
        if shares <= 0 or price <= 0:
            continue
        rows.append(dict(
            ticker=ticker, filing_date=filing_date, trade_date=tdate,
            owner=(own.findtext("reportingOwnerId/rptOwnerName") or "").strip(),
            is_officer=_truthy(rel.findtext("isOfficer")) if rel is not None else False,
            is_director=_truthy(rel.findtext("isDirector")) if rel is not None else False,
            is_ten_pct=_truthy(rel.findtext("isTenPercentOwner")) if rel is not None else False,
            title=(rel.findtext("officerTitle") or "").strip() if rel is not None else "",
            code=code, shares=shares, price=price, value=shares * price,
            accession=acc.group(1) if acc else "",
            plan_10b5=_truthy(root.findtext("aff10b5One")),
            accepted_at=acc_dt.group(1) if acc_dt else "",
        ))
    return rows


def _read(path: Path, cols) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    return pd.read_csv(path)


def update_recent(cfg, days_back: int = 7, keep_days: int = 150, today: date | None = None) -> pd.DataFrame:
    """Scan the last `days_back` days, append new P/S rows, trim to `keep_days`."""
    rec_path = cfg.data_dir / "form4_recent.csv.gz"
    seen_path = cfg.data_dir / "form4_seen.csv.gz"
    rec = _read(rec_path, LIVE_COLS)
    seen = _read(seen_path, ["accession", "date"])
    seen_set = set(seen.accession)
    sec = Sec(cfg.sec_user_agent)
    today = today or date.today()
    cut = pd.Timestamp(today) - pd.Timedelta(days=keep_days)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    state = {"rec": rec, "seen": seen}

    def save(new_rows, new_seen):
        """Persist after every day so a long first run can be stopped and resumed."""
        r = state["rec"]
        if new_rows:
            r = pd.concat([r, pd.DataFrame(new_rows)], ignore_index=True)
        r["filing_date"] = pd.to_datetime(r.filing_date)
        r["trade_date"] = pd.to_datetime(r.trade_date)
        r = r.drop_duplicates(["accession", "owner", "trade_date", "code", "shares", "price"])
        r = r[r.filing_date >= cut]
        sn = state["seen"]
        if new_seen:
            sn = pd.concat([sn, pd.DataFrame(new_seen, columns=["accession", "date"])], ignore_index=True)
        sn = sn[pd.to_datetime(sn.date) >= cut]
        r.to_csv(rec_path, index=False)
        sn.to_csv(seen_path, index=False)
        state["rec"], state["seen"] = r, sn

    misses = 0
    for k in range(days_back, -1, -1):
        d = today - timedelta(days=k)
        if d.weekday() >= 5:
            continue
        idx = sec.get(index_url(d), missing=(404, 403))   # the SEC answers 403 for a market holiday's index
        if idx is None:                         # not published yet / holiday
            misses += 1
            print(f"{d}: no index (holiday or not published yet)", flush=True)
            if misses >= 4:
                raise RuntimeError("4 weekdays in a row with no SEC index: probably blocked or rate-limited, not holidays. "
                                   "Wait 10+ minutes, check the SEC user agent, and rerun (progress is saved).")
            continue
        misses = 0
        day_rows, day_seen = [], []
        for p in parse_index(idx):
            acc = Path(p).stem
            if acc in seen_set:
                continue
            body = sec.get(BASE + p)
            if body:
                day_rows += parse_submission(body, pd.Timestamp(d))
            seen_set.add(acc)
            day_seen.append((acc, str(d)))
        save(day_rows, day_seen)
        print(f"{d}: {len(day_seen)} new filings, {len(day_rows)} P/S rows", flush=True)
    save([], [])
    return state["rec"]
