"""python -m insider_signal.cli <command>

  ingest-form4 --from 2016 --to 2026     download + parse SEC bulk Form 4 files
  signals                                build signals from local data -> data/signals.csv + counts (no prices needed)
  inspect --tickers AAPL,XYZ             download just those prices, show each signal's forward returns vs SPY
  prices [--provider eodhd] [--all|--sample N|--tickers A,B]   download prices (key in env var EODHD_API_KEY)
  backtest [--holdout]                   event study on the price folder -> data/report.md (--holdout: only unexamined tickers)
  coverage [--holdout]                   how many events hit a price series that ends early (delisting vs rename check)
  vendor-test                            PREREGISTRATION_2: vendor's best signal vs size/trend-matched control -> data/vendor_report.md
  vendor-raw                             exploratory: the vendor's own measurement (raw 12m win rate, no control)
  size-cutoff                            write data/size_cutoff.json (top-500 dollar-volume threshold) for the daily job
  fill-recent --days-back 130            first-time fill of recent SEC filings WITHOUT logging signals (resumable)
  daily [--days-back 7]                  live EDGAR (+Quiver if QUIVER_TOKEN) -> forward log -> digest (GitHub Actions)
  score                                  score matured forward-log signals (needs data/prices)
  forward                                (offline) append NEW signals from local data to the forward log
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, forward_log, ingest, prices, report, signals, spotcheck, vendor_test
from .config import Config

VALID = re.compile(r"^[A-Z]{1,5}([.-][A-Z])?$")


def _load(cfg, congress):
    f4 = pd.read_pickle(cfg.data_dir / "form4_events.pkl") if (cfg.data_dir / "form4_events.pkl").exists() else None
    cg = ingest.load_congress(Path(congress)) if congress else None
    return f4, cg


def _signals(cfg, congress):
    f4, cg = _load(cfg, congress)
    return f4, signals.build_all(f4, cg, cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["ingest-form4", "signals", "inspect", "prices", "backtest", "coverage", "vendor-test", "vendor-raw", "size-cutoff", "fill-recent", "forward", "daily", "score"])
    p.add_argument("--from", dest="y0", type=int, default=2016)
    p.add_argument("--to", dest="y1", type=int, default=2026)
    p.add_argument("--congress")
    p.add_argument("--data", default="data")
    p.add_argument("--days-back", type=int, default=7)
    p.add_argument("--tickers", help="comma-separated, for inspect")
    p.add_argument("--signal", help="only this signal, for inspect")
    p.add_argument("--sample", type=int, help="prices: random sample of N tickers from all Form 4 filers")
    p.add_argument("--provider", choices=["yfinance", "eodhd"], default="yfinance", help="prices: data source")
    p.add_argument("--all", action="store_true", help="prices: every valid ticker in the Form 4 data (+ benchmark)")
    p.add_argument("--holdout", action="store_true", help="backtest/coverage: drop events on tickers in data/prices (the exploratory Yahoo sample)")
    p.add_argument("--prices-dir", help="sub-folder of data/ holding price CSVs (default: prices, or prices_eodhd if it exists)")
    a = p.parse_args()
    cfg = Config(data_dir=Path(a.data))
    cfg.data_dir.mkdir(exist_ok=True)
    if a.prices_dir:
        cfg.prices_dir = a.prices_dir
    elif a.cmd == "prices":                      # downloads: folder follows the provider, never mixes sources
        cfg.prices_dir = "prices_eodhd" if a.provider == "eodhd" else "prices"
    else:                                        # readers: use EODHD data once it exists
        cfg.prices_dir = "prices_eodhd" if (cfg.data_dir / "prices_eodhd").exists() else "prices"
    if a.cmd in ("prices", "backtest", "coverage", "inspect", "score", "vendor-test", "vendor-raw"):
        print(f"[price folder: {cfg.prices}]")

    if a.cmd == "ingest-form4":
        df = ingest.build_form4(cfg, a.y0, a.y1)
        print(f"{len(df):,} open-market P/S transactions")

    elif a.cmd == "signals":
        f4, ev = _signals(cfg, a.congress)
        ev.to_csv(cfg.data_dir / "signals.csv", index=False)
        ev["year"] = ev.signal_date.dt.year
        print("Signal events per year (after one-per-ticker-per-year cooldown):\n")
        print(ev.pivot_table(index="signal", columns="year", values="ticker", aggfunc="count", fill_value=0).to_string())
        print("\nMost recent 8 per signal:")
        for s, g in ev.sort_values("signal_date").groupby("signal"):
            print(f"\n{s}")
            print(g.tail(8)[["ticker", "signal_date"]].to_string(index=False))
        print(f"\nsaved {len(ev):,} events to {cfg.data_dir / 'signals.csv'}")

    elif a.cmd == "inspect":
        ev = pd.read_csv(cfg.data_dir / "signals.csv", parse_dates=["signal_date"])
        tix = [t.strip().upper() for t in (a.tickers or "").split(",") if t.strip()]
        ev = ev[ev.ticker.isin(tix)]
        if a.signal:
            ev = ev[ev.signal == a.signal]
        if ev.empty:
            print("no signal events for those tickers (check data/signals.csv)")
            return
        prices.download_prices(set(tix) | {cfg.benchmark}, cfg.prices,
                               fetch=prices.fetch_eodhd if cfg.prices_dir == "prices_eodhd" else prices.fetch_yfinance)
        panel = prices.load_panel(cfg.prices, set(tix) | {cfg.benchmark})
        out = spotcheck.spot(panel, ev, cfg.horizons, cfg.benchmark)
        print(spotcheck.fmt(out, cfg.horizons) if len(out) else "events found but no price history (delisted?)")
        f4, _ = _load(cfg, None)
        if f4 is not None:
            print("\nUnderlying insider filings (open-market buys on the signal dates):")
            m = ev.merge(f4[f4.code == "P"], left_on=["ticker", "signal_date"], right_on=["ticker", "filing_date"])
            print(m[["signal", "ticker", "signal_date", "owner", "title", "trade_date", "shares", "price", "value"]]
                  .sort_values(["ticker", "signal_date"]).to_string(index=False))

    elif a.cmd == "prices":
        explicit = [t.strip().upper() for t in (a.tickers or "").split(",") if t.strip()]
        f4, ev = (None, None) if explicit else _signals(cfg, a.congress)
        fetch = prices.fetch_eodhd if a.provider == "eodhd" else prices.fetch_yfinance
        pause = 0.08 if a.provider == "eodhd" else 0.3
        if explicit:
            tix = set(explicit)
        elif a.all:
            tix = {t for t in f4.ticker.unique() if VALID.match(t)}
            print(f"all valid tickers: {len(tix)}")
        elif a.sample:
            allt = sorted(t for t in f4.ticker.unique() if VALID.match(t))
            rng = np.random.default_rng(cfg.seed)
            tix = set(rng.choice(allt, size=min(a.sample, len(allt)), replace=False))
            print(f"sampling {len(tix)} of {len(allt)} tickers")
        else:
            tix = {t for t in ev.ticker.unique() if VALID.match(t)}
        prices.download_prices(tix | {cfg.benchmark}, cfg.prices, fetch=fetch, pause=pause)
        if explicit:
            for t in explicit:
                f = cfg.prices / f"{t}.csv"
                if f.exists():
                    d = pd.read_csv(f, parse_dates=[0], index_col=0)
                    print(f"  {t}: {len(d)} rows, {d.index.min().date()} -> {d.index.max().date()}")
                else:
                    print(f"  {t}: MISSING")

    elif a.cmd in ("backtest", "coverage"):
        f4, ev = _signals(cfg, a.congress)
        if a.holdout:
            seen = {f.stem for f in (cfg.data_dir / "prices").glob("*.csv")}
            before = len(ev)
            ev = ev[~ev.ticker.isin(seen)]
            print(f"HOLDOUT: dropped {before - len(ev):,} events on {len(seen)} previously examined tickers; {len(ev):,} remain")
        panel = prices.load_panel(cfg.prices)
        if a.cmd == "coverage":
            tab, bad = backtest.coverage(panel, ev, cfg)
            print("\nShare of events whose price series ENDS before the holding period does:\n")
            print(tab.pivot(index="signal", columns="horizon", values="share").map(lambda v: f"{v:.1%}").to_string())
            print("\nMost affected tickers (6m horizon): ticker, last price date, events\n")
            print(bad.to_string(index=False) if len(bad) else "none")
            return
        print(f"{panel.shape[1]} tickers with prices; {ev.ticker.isin(panel.columns).sum():,} of {len(ev):,} events usable")
        res = backtest.run(panel, ev, cfg)
        res.to_pickle(cfg.data_dir / "results.pkl")
        md = report.build(res, cfg)
        (cfg.data_dir / "report.md").write_text(md)
        print(md)

    elif a.cmd == "vendor-test":
        f4, _ = _load(cfg, None)
        panel = prices.load_panel(cfg.prices)
        dv = prices.load_dollar_volume(cfg.prices)
        print(f"{panel.shape[1]} tickers with prices; dollar volume for {dv.shape[1]}")
        ctx = vendor_test.prepare(panel, dv, cfg)
        del panel, dv
        flag = vendor_test.recent_buy_flag(ctx, vendor_test.buy_table(f4))
        cand = {"all": vendor_test.candidate_events(f4, cfg),
                "chair": vendor_test.candidate_events(f4, cfg, title_re=vendor_test.CHAIR_RE)}
        print(f"candidate events before size/trend gates: all {len(cand['all']):,}, CEO/CFO/President/Chair {len(cand['chair']):,}")
        print("\nCalendar check (per year):\n" + vendor_test.calendar_check(ctx).to_string())
        print("\nFunnel, primary signal (events surviving each gate, by signal year):\n"
              + vendor_test.funnel(ctx, cand["all"], 500, cfg).to_string() + "\n")
        plan = [("primary", "all", 500), ("top 300 size rank", "all", 300), ("top 1000 size rank", "all", 1000),
                ("CEO/CFO/President/Chair buyers only, top 500", "chair", 500)]
        results = {}
        for name, key, n in plan:
            sel = vendor_test.select(ctx, cand[key], n, cfg)
            results[name] = vendor_test.score(ctx, sel, n, flag, cfg)
            print(f"  {name}: {len(sel):,} events after gates and one-per-year rule")
        pd.to_pickle(results, cfg.data_dir / "vendor_results.pkl")
        md = vendor_test.build_report(results, cfg)
        (cfg.data_dir / "vendor_report.md").write_text(md)
        print(md)

    elif a.cmd == "vendor-raw":
        f4, _ = _load(cfg, None)
        panel = prices.load_panel(cfg.prices)
        ctx = vendor_test.prepare(panel, prices.load_dollar_volume(cfg.prices), cfg)
        del panel
        md = vendor_test.raw_report(ctx, f4, cfg)
        (cfg.data_dir / "vendor_raw_report.md").write_text(md)
        print(md)

    elif a.cmd == "size-cutoff":
        import json
        from . import vendor_live
        c = vendor_live.size_cutoff(prices.load_dollar_volume(cfg.prices), cfg.benchmark)
        (cfg.data_dir / "size_cutoff.json").write_text(json.dumps(c, indent=1))
        print(f"top-{c['rank']} dollar-volume cutoff as of {c['as_of']}: ${c['dollar_vol']:,.0f} per day "
              f"({c['stocks_ranked']:,} stocks ranked) -> {cfg.data_dir / 'size_cutoff.json'}")

    elif a.cmd == "fill-recent":
        import os
        from . import live_form4
        cfg.sec_user_agent = os.environ.get("SEC_USER_AGENT", cfg.sec_user_agent)
        rec = live_form4.update_recent(cfg, days_back=a.days_back)
        print(f"{len(rec):,} recent P/S rows on file, {rec.filing_date.min():%Y-%m-%d} -> {rec.filing_date.max():%Y-%m-%d} (nothing logged)")

    elif a.cmd == "daily":
        import os
        from . import daily
        cfg.sec_user_agent = os.environ.get("SEC_USER_AGENT", cfg.sec_user_agent)
        daily.run(cfg, days_back=a.days_back, congress_token=os.environ.get("QUIVER_TOKEN"))

    elif a.cmd == "score":
        log = pd.read_csv(cfg.data_dir / "forward_log.csv", parse_dates=["signal_date"])
        res = backtest.run(prices.load_panel(cfg.prices), log[["signal", "ticker", "signal_date"]], cfg)
        print(report._md(backtest.summarize(res, cfg)[report.SHOW]) if len(res) else "no matured signals yet")

    elif a.cmd == "forward":
        f4, ev = _signals(cfg, a.congress)
        new = forward_log.append(ev, cfg.data_dir / "forward_log.csv",
                                 since=str((pd.Timestamp.today() - pd.Timedelta(days=14)).date()))
        print(f"appended {len(new)} new signals; chain valid: {forward_log.verify(cfg.data_dir / 'forward_log.csv')}")


if __name__ == "__main__":
    main()
