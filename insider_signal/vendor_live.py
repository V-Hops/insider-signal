"""Forward-log version of the vendor's best signal (see PREREGISTRATION_2.md for the definition).

The daily job cannot hold 9,000 price files, so the two price gates are checked per candidate with a
small Yahoo download: close above its 200-day average, and 60-day median traded dollar volume at or
above a cutoff. The cutoff is the top-500 threshold measured on the full local data (`size-cutoff`
command) and stored in data/size_cutoff.json. Every checked candidate is written to
data/vendor_candidates.csv with the measured numbers, so the gates can be re-applied later.
The matched control (same filters, no buy) is computed at scoring time from full price data.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from . import vendor_test

CAND_COLS = ["checked_at_utc", "ticker", "signal_date", "close", "ma200", "dollar_vol", "cutoff", "trend_ok", "size_ok", "passed"]


def fetch_recent(ticker: str) -> pd.DataFrame:
    import yfinance as yf
    d = yf.Ticker(ticker.replace(".", "-")).history(period="2y", auto_adjust=False)
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    return d[["Close", "Adj Close", "Volume"]]


def gate(px: pd.DataFrame, signal_date: pd.Timestamp, cutoff: float) -> dict | None:
    """Both gates at the last close on or before the signal date. None = cannot check yet (no/stale prices)."""
    d = px[px.index <= signal_date].dropna(subset=["Close", "Adj Close"])
    if d.empty or (signal_date - d.index[-1]).days > 5:
        return None
    adj = d["Adj Close"]
    ma = adj.tail(200).mean() if len(adj) >= 200 else float("nan")
    dv = float((d.Close * d.Volume).tail(60).median()) if len(d) >= 20 else float("nan")
    trend_ok, size_ok = bool(adj.iloc[-1] > ma), bool(dv >= cutoff)      # NaN compares False: short history fails
    return {"close": float(adj.iloc[-1]), "ma200": float(ma), "dollar_vol": dv, "cutoff": cutoff,
            "trend_ok": trend_ok, "size_ok": size_ok, "passed": trend_ok and size_ok}


def size_cutoff(dollar_vol: pd.DataFrame, benchmark: str, rank_n: int = 500) -> dict:
    """Dollar volume of the rank_n-th stock on the latest date in the full local data."""
    dv = dollar_vol.drop(columns=[benchmark], errors="ignore")
    share = dv.notna().mean(axis=1)
    day = share[share >= 0.5 * share.max()].index[-1]                    # last normal trading row, not a thin one
    row = dv.ffill(limit=5).loc[day].dropna().sort_values(ascending=False)
    return {"as_of": str(day.date()), "rank": rank_n, "dollar_vol": float(row.iloc[rank_n - 1]), "stocks_ranked": int(len(row))}


def run(cfg, f4: pd.DataFrame, since: str, fetch=fetch_recent) -> pd.DataFrame:
    """Return [signal, ticker, signal_date] for candidates in the window that pass both gates."""
    empty = pd.DataFrame({"signal": [], "ticker": [], "signal_date": pd.to_datetime([])})
    cut_path, cand_path = cfg.data_dir / "size_cutoff.json", cfg.data_dir / "vendor_candidates.csv"
    if not cut_path.exists():
        print("vendor signal skipped: data/size_cutoff.json missing (run `python -m insider_signal.cli size-cutoff` locally and commit it)")
        empty.attrs["stats"] = {"error": "size_cutoff.json missing"}
        return empty
    cutoff = float(json.loads(cut_path.read_text())["dollar_vol"])
    cand = vendor_test.candidate_events(f4, cfg)
    cand = cand[cand.signal_date >= pd.Timestamp(since)]
    done = pd.read_csv(cand_path, parse_dates=["signal_date"]) if cand_path.exists() else pd.DataFrame(columns=CAND_COLS)
    seen = set(zip(done.ticker, pd.to_datetime(done.signal_date)))
    rows, failed = [], []
    for r in cand.itertuples():
        if (r.ticker, r.signal_date) in seen:
            continue
        try:
            g = gate(fetch(r.ticker), r.signal_date, cutoff)
        except Exception as e:
            print(f"  vendor gate: no prices for {r.ticker} ({type(e).__name__}); will retry next run")
            failed.append(r.ticker)
            continue
        if g is None:
            continue
        rows.append({"checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "ticker": r.ticker, "signal_date": r.signal_date, **g})
    if rows:
        done = pd.concat([done, pd.DataFrame(rows, columns=CAND_COLS)], ignore_index=True)
        done.to_csv(cand_path, index=False)
    ok = done[done.passed.astype(str).str.lower() == "true"] if len(done) else done
    ok = ok[pd.to_datetime(ok.signal_date) >= pd.Timestamp(since)]
    print(f"vendor signal: {len(cand)} candidates in window, {len(rows)} newly checked, {len(ok)} pass size and trend gates")
    stats = {"candidates": len(cand), "checked": len(rows), "passed": len(ok), "failed": sorted(set(failed))}
    out = empty if ok.empty else pd.DataFrame(
        {"signal": vendor_test.NAME, "ticker": ok.ticker.values, "signal_date": pd.to_datetime(ok.signal_date).values})
    out.attrs["stats"] = stats
    return out
