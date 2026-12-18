"""Synthetic-data tests. The key one: a signal with NO real edge must look like
nothing even though its raw hit rate is well above 50% (bull-market drift)."""
import numpy as np
import pandas as pd

from insider_signal import backtest, forward_log, signals
from insider_signal.config import Config


def make_world(edge_annual=0.0, n_tix=300, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", "2025-12-31")
    T = len(dates)
    mkt = rng.normal(0.0004, 0.01, T)                       # strong common drift
    rets = mkt[:, None] + rng.normal(0.0002, 0.018, (T, n_tix))
    tix = [f"T{i:03d}" for i in range(n_tix)]
    # events: 600 random (ticker, date) pairs, 2015-2023
    ev_rows = []
    for _ in range(600):
        t = rng.integers(0, n_tix)
        d = rng.integers(250, T - 600)
        ev_rows.append((tix[t], dates[d], t, d))
        if edge_annual:
            rets[d + 1:d + 253, t] += edge_annual / 252      # drift starts AFTER the signal date
    px = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=tix)
    px["SPY"] = 100 * np.exp(np.cumsum(mkt))
    ev = pd.DataFrame([(r[0], r[1]) for r in ev_rows], columns=["ticker", "signal_date"])
    ev.insert(0, "signal", "test_signal")
    return px, ev


def test_no_edge_is_not_detected():
    cfg = Config(n_boot=300)
    px, ev = make_world(0.0)
    res = backtest.run(px, ev, cfg)
    s = backtest.summarize(res[res.horizon == "12m"], cfg, by=("signal",)).iloc[0]
    assert s.hit_rate > 0.60                       # looks impressive in isolation...
    assert abs(s.hit_rate - s.base_hit) < 0.06     # ...but so does a random stock
    assert abs(s.z_vs_50) < 3
    assert s.ci_lo < 0 < s.ci_hi                   # CI spans zero


def test_planted_edge_is_detected():
    cfg = Config(n_boot=300)
    px, ev = make_world(0.30)
    res = backtest.run(px, ev, cfg)
    s = backtest.summarize(res[res.horizon == "12m"], cfg, by=("signal",)).iloc[0]
    assert s.geo_excess > 0.15 and s.ci_lo > 0 and s.z_vs_50 > 4


def test_entry_is_strictly_after_signal_date():
    cfg = Config()
    px, ev = make_world(0.0)
    res = backtest.run(px, ev, cfg)
    assert (res.entry_date > res.signal_date).all()


def test_signals_logic():
    cfg = Config(min_buy_value=100_000, cluster_n=3)
    d = pd.Timestamp
    base = dict(is_officer=True, is_director=False, is_ten_pct=False, title="CEO", shares=1, price=1, accession="x", trade_date=d("2020-01-01"))
    rows = [
        dict(ticker="AAA", filing_date=d("2020-03-01"), owner="a", code="P", value=500_000, **base),
        dict(ticker="AAA", filing_date=d("2020-02-01"), owner="z", code="S", value=900_000, **base),   # sale 29d before -> blocks
        dict(ticker="BBB", filing_date=d("2020-03-01"), owner="a", code="P", value=500_000, **base),   # clean
        dict(ticker="CCC", filing_date=d("2020-03-01"), owner="a", code="P", value=20_000, **base),
        dict(ticker="CCC", filing_date=d("2020-03-10"), owner="b", code="P", value=20_000, **base),
        dict(ticker="CCC", filing_date=d("2020-03-20"), owner="c", code="P", value=20_000, **base),    # 3 insiders
    ]
    f4 = pd.DataFrame(rows)
    ev = signals.build_all(f4, None, cfg)
    got = set(zip(ev.signal, ev.ticker))
    assert ("exec_buy_no_sell", "BBB") in got and ("exec_buy_no_sell", "AAA") not in got
    assert ("cluster_buy", "CCC") in got and ("cluster_buy", "BBB") not in got
    assert ev[(ev.signal == "cluster_buy")].signal_date.iloc[0] == d("2020-03-20")


def test_forward_log_tamper_detected(tmp_path):
    p = tmp_path / "log.csv"
    ev = pd.DataFrame({"signal": ["s", "s"], "ticker": ["A", "B"],
                       "signal_date": pd.to_datetime(["2026-01-02", "2026-01-03"])})
    assert len(forward_log.append(ev, p)) == 2
    assert len(forward_log.append(ev, p)) == 0          # idempotent
    assert forward_log.verify(p)
    df = pd.read_csv(p)
    df.loc[0, "ticker"] = "ZZZ"
    df.to_csv(p, index=False)
    assert not forward_log.verify(p)


SAMPLE_TXT = """<SEC-DOCUMENT>ACCESSION NUMBER:\t\t0001234567-26-000123
<ACCEPTANCE-DATETIME>20261124173012
<XML>
<?xml version="1.0"?>
<ownershipDocument>
  <schemaVersion>X0508</schemaVersion><documentType>4</documentType>
  <aff10b5One>0</aff10b5One>
  <issuer><issuerCik>1</issuerCik><issuerName>Acme</issuerName><issuerTradingSymbol>acme</issuerTradingSymbol></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>2</rptOwnerCik><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>true</isOfficer><isTenPercentOwner>0</isTenPercentOwner><officerTitle>Chief Executive Officer</officerTitle></reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-11-24</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>2000</value></transactionShares>
        <transactionPricePerShare><value>50.5</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-11-24</value></transactionDate>
      <transactionCoding><transactionCode>A</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>9000</value></transactionShares>
        <transactionPricePerShare><value>0</value></transactionPricePerShare></transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
</XML></SEC-DOCUMENT>"""


def test_live_form4_parse():
    from insider_signal import live_form4 as lf
    rows = lf.parse_submission(SAMPLE_TXT, pd.Timestamp("2026-11-24"))
    assert len(rows) == 1                                   # the award (code A) is ignored
    r = rows[0]
    assert r["ticker"] == "ACME" and r["code"] == "P" and r["is_officer"] and r["value"] == 2000 * 50.5
    assert r["accession"] == "0001234567-26-000123" and r["accepted_at"].startswith("20261124")
    idx = ("4   ACME CORP   1   20261124   edgar/data/1/0001234567-26-000123.txt\n"
           "4   DOE JANE   2   20261124   edgar/data/1/0001234567-26-000123.txt\n"
           "424B2   OTHER   3   20261124   edgar/data/3/0000000000-26-000001.txt\n"
           "4/A   AMEND   4   20261124   edgar/data/4/0000000000-26-000002.txt\n")
    assert lf.parse_index(idx) == ["edgar/data/1/0001234567-26-000123.txt"]


def test_forward_cooldown_uses_log(tmp_path):
    p = tmp_path / "log.csv"
    mk = lambda d: pd.DataFrame({"signal": ["s"], "ticker": ["A"], "signal_date": pd.to_datetime([d])})
    assert len(forward_log.append(mk("2026-01-02"), p)) == 1
    assert len(forward_log.append(mk("2026-06-01"), p, cooldown_days=365)) == 0
    assert len(forward_log.append(mk("2027-02-01"), p, cooldown_days=365)) == 1


def test_plan_sales_do_not_block():
    cfg = Config()
    d = pd.Timestamp
    base = dict(is_director=False, is_ten_pct=False, title="CEO", shares=1, price=1, accession="x", trade_date=d("2020-01-01"))
    f4 = pd.DataFrame([
        dict(ticker="AAA", filing_date=d("2020-03-01"), owner="a", code="P", value=500_000, is_officer=True, plan_10b5=False, **base),
        dict(ticker="AAA", filing_date=d("2020-02-15"), owner="z", code="S", value=900_000, is_officer=True, plan_10b5=True, **base),
    ])
    assert ("exec_buy_no_sell", "AAA") in set(zip(*[signals.build_all(f4, None, cfg)[c] for c in ("signal", "ticker")]))


def test_spotcheck_matches_hand_calc():
    from insider_signal import spotcheck
    dates = pd.bdate_range("2020-01-01", periods=400)
    px = pd.DataFrame({"AAA": np.linspace(100, 200, 400), "SPY": np.linspace(100, 120, 400)}, index=dates)
    ev = pd.DataFrame({"signal": ["s"], "ticker": ["AAA"], "signal_date": [dates[10]]})
    out = spotcheck.spot(px, ev, {"1m": 21, "12m": 252})
    assert out.entry_date.iloc[0] == dates[11].date()                       # next trading day
    assert abs(out["1m"].iloc[0] - (px.AAA.iloc[32] / px.AAA.iloc[11] - 1)) < 1e-12
    assert abs(out["12m_spy"].iloc[0] - (px.SPY.iloc[263] / px.SPY.iloc[11] - 1)) < 1e-12
    assert "SPY" in spotcheck.fmt(out, {"1m": 21, "12m": 252})


def test_partial_fills_are_merged_and_duplicates_dropped():
    cfg = Config(min_buy_value=100_000)
    d = pd.Timestamp
    base = dict(ticker="AAA", filing_date=d("2020-03-01"), trade_date=d("2020-02-27"), owner="a", code="P",
                is_officer=True, is_director=False, is_ten_pct=False, title="CEO", accession="x")
    f4 = pd.DataFrame([dict(shares=300, price=100.0, value=30_000, **base),
                       dict(shares=400, price=100.1, value=40_040, **base),
                       dict(shares=300, price=100.2, value=30_060, **base),
                       dict(shares=300, price=100.0, value=30_000, **base)])   # exact duplicate of row 1
    p = signals._prep(f4)
    assert len(p) == 1 and abs(p.value.iloc[0] - 100_100) < 1e-6                # not 130k: duplicate removed
    ev = signals.build_all(f4, None, cfg)
    assert ("ceo_cfo_buy", "AAA") in set(zip(ev.signal, ev.ticker))            # 3 small lots = 1 qualifying buy


def test_backtest_runs_on_panel_built_like_load_panel(tmp_path):
    """Regression: the user's real panel (dict of per-ticker Series, ragged history) made pandas 3
    return read-only arrays and crash backtest.run."""
    px, ev = make_world(0.0, n_tix=60)
    for t in px.columns:                                  # write/read per-ticker CSVs exactly like prices.py
        s = px[t].iloc[int(hash(t) % 200):]
        s.to_csv(tmp_path / f"{t}.csv", header=["Close"])
    from insider_signal import prices
    panel = prices.load_panel(tmp_path)
    res = backtest.run(panel, ev[ev.ticker.isin(panel.columns)], Config(n_boot=50))
    assert len(res) > 0


def test_eodhd_fetch_never_leaks_key_and_saves_columns(tmp_path, monkeypatch):
    import requests

    from insider_signal import prices
    monkeypatch.setenv("EODHD_API_KEY", "SECRET123")
    calls = []

    class R:
        def __init__(self, code, js): self.status_code, self._js = code, js
        def json(self): return self._js

    def fake_get(url, params=None, timeout=None):
        calls.append((url, dict(params)))
        if "/BAD.US" in url:
            return R(404, "Ticker Not Found")
        rows = [{"date": f"2020-01-{d:02d}", "adjusted_close": 10 + d, "close": 20 + d, "volume": 1000} for d in (2, 3, 6, 7)]
        return R(200, rows)
    monkeypatch.setattr(requests, "get", fake_get)

    prices.download_prices(["ACRG.A", "BAD"], tmp_path, fetch=prices.fetch_eodhd, pause=0)
    assert calls[0][0].endswith("/ACRG-A.US") and calls[0][1]["api_token"] == "SECRET123"   # dot -> dash, .US suffix
    assert (tmp_path / "ACRG.A.csv").exists() and not (tmp_path / "BAD.csv").exists()
    panel = prices.load_panel(tmp_path)
    assert list(panel.columns) == ["ACRG.A"] and panel["ACRG.A"].iloc[0] == 12              # adjusted close is first column
    dv = prices.load_dollar_volume(tmp_path, window=2)
    assert dv["ACRG.A"].iloc[-1] == 26_500                                                 # median of last 2 days of RawClose*Volume
    try:
        prices.fetch_eodhd("BAD")
    except ValueError as e:
        assert "SECRET123" not in str(e) and "404" in str(e)


def test_config_price_folder():
    c = Config()
    c.prices_dir = "prices_eodhd"
    assert c.prices.name == "prices_eodhd"


def test_coverage_flags_series_that_end_early():
    px, ev = make_world(0.0, n_tix=40)
    t = ev.ticker.iloc[0]
    d = ev.signal_date.iloc[0]
    px.loc[px.index > d + pd.Timedelta(days=30), t] = np.nan            # series dies 30 days after the signal
    tab, bad = backtest.coverage(px, ev[ev.ticker == t], Config())
    row = tab[(tab.horizon == "6m")].iloc[0]
    assert row.ends_early == len(ev[ev.ticker == t][lambda x: x.signal_date.isin([d])]) or row.share > 0
    assert t in set(bad.ticker)


def test_zero_prices_do_not_poison_geo_excess():
    import numpy as np, pandas as pd
    from insider_signal.config import Config
    from insider_signal import backtest
    cfg = Config(); cfg.n_boot = 50
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=400)
    panel = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .01, (400, 60)), axis=0)),
                         index=idx, columns=[f"T{i}" for i in range(60)])
    panel.iloc[50:60, 3] = 0.0               # bad prints: price hits zero then recovers
    panel.iloc[100, 4] = np.inf
    ev = pd.DataFrame({"signal": "s", "ticker": [f"T{i}" for i in range(20)],
                       "signal_date": idx[40]})
    res = backtest.run(panel, ev, cfg)
    assert np.isfinite(res.lex).all()
    s = backtest.summarize(res, cfg)
    assert (s.geo_excess > -0.5).all()
