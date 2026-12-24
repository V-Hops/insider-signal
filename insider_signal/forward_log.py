"""Append-only forward record. This is the product's real moat.

Each run appends signals not yet logged, with a UTC timestamp and a hash chained
to the previous row (editing history breaks every later hash). Commit the CSV to
a public git repo from GitHub Actions and the commit time is an independent
timestamp. After 12-24 months you can show a forward, un-tunable track record.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

COLS = ["logged_at_utc", "signal", "ticker", "signal_date", "prev_hash", "row_hash"]


def _read_log(path: Path) -> pd.DataFrame:
    """Read the log with every column kept as the exact text that was hashed. Without this pandas turns a
    ticker like "NA" or "NAN" into a float NaN, which breaks verify() and makes append() re-log the same row."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def append(events: pd.DataFrame, path: Path, since: str | None = None, cooldown_days: int = 365) -> pd.DataFrame:
    """Append new signals; return the newly logged rows. Cooldown is enforced against the LOG,
    because the live data window is too short to see last year's events."""
    log = _read_log(path) if path.exists() else pd.DataFrame(columns=COLS)
    seen = set(zip(log.signal, log.ticker, log.signal_date.astype(str)))
    last = {}
    for r in log.itertuples():
        last[(r.signal, r.ticker)] = max(last.get((r.signal, r.ticker), pd.Timestamp.min), pd.Timestamp(r.signal_date))
    prev = log.row_hash.iloc[-1] if len(log) else "GENESIS"
    ev = events.sort_values("signal_date")
    if since:
        ev = ev[ev.signal_date >= pd.Timestamp(since)]
    rows = []
    for r in ev.itertuples():
        key = (r.signal, r.ticker, str(r.signal_date.date()))
        if key in seen:
            continue
        lk = (r.signal, r.ticker)
        if lk in last and (r.signal_date - last[lk]).days < cooldown_days:
            continue
        last[lk] = r.signal_date
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        h = hashlib.sha256("|".join([ts, *key, prev]).encode()).hexdigest()
        rows.append((ts, *key, prev, h))
        prev = h
    new = pd.DataFrame(rows, columns=COLS)
    if rows:
        out = pd.concat([log, pd.DataFrame(rows, columns=COLS)], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
    return new


def verify(path: Path) -> bool:
    log = _read_log(path)
    prev = "GENESIS"
    for r in log.itertuples():
        h = hashlib.sha256("|".join([r.logged_at_utc, r.signal, r.ticker, str(r.signal_date), prev]).encode()).hexdigest()
        if h != r.row_hash or r.prev_hash != prev:
            return False
        prev = h
    return True
