"""Tests for the PREREGISTRATION_2 machinery (insider_signal.vendor_test)."""
import numpy as np
import pandas as pd

from insider_signal import vendor_test as vt
from insider_signal.config import Config


def f4_rows(rows):
    """rows: (ticker, filing_date, code, value[, owner, plan, title])"""
    out = []
    for i, r in enumerate(rows):
        t, d, code, val = r[:4]
        owner = r[4] if len(r) > 4 else f"owner{i}"
        plan = r[5] if len(r) > 5 else False
        title = r[6] if len(r) > 6 else "CEO"
        d = pd.Timestamp(d)
        out.append(dict(ticker=t, filing_date=d, trade_date=d - pd.Timedelta(days=2), owner=owner, is_officer=True,
                        is_director=False, is_ten_pct=False, title=title, code=code, shares=1000.0,
                        price=val / 1000.0, value=float(val), accession=f"a{i}", plan_10b5=plan))
    return pd.DataFrame(out)


def test_threshold_crossing_and_windows():
    f4 = f4_rows([("AAA", "2020-03-02", "P", 60_000), ("AAA", "2020-03-12", "P", 60_000),   # crosses on the 12th
                  ("AAA", "2020-03-16", "P", 90_000),                                       # already above: no new signal
                  ("BBB", "2020-03-02", "P", 60_000), ("BBB", "2020-04-20", "P", 60_000),   # 49 days apart: never crosses
                  ("CCC", "2020-03-02", "P", 150_000)])
    ev = vt.candidate_events(f4, Config())
    got = {(r.ticker, r.signal_date.strftime("%Y-%m-%d")) for r in ev.itertuples()}
    assert got == {("AAA", "2020-03-12"), ("CCC", "2020-03-02")}


def test_no_sale_filter_counts_all_big_sales_including_plan_sales():
    base = [("AAA", "2020-06-01", "P", 200_000), ("BBB", "2020-06-01", "P", 200_000), ("CCC", "2020-06-01", "P", 200_000),
            ("DDD", "2020-06-01", "P", 200_000), ("EEE", "2020-06-01", "P", 200_000)]
    sells = [("AAA", "2020-05-01", "S", 300_000),                 # 31 days before: blocks
             ("BBB", "2020-05-01", "S", 300_000, "x", True),      # 10b5-1 plan sale: still blocks (preregistered)
             ("CCC", "2020-05-01", "S", 50_000),                  # below $100K: ignored
             ("DDD", "2020-01-15", "S", 300_000)]                 # more than 90 days before: ignored
    ev = vt.candidate_events(f4_rows(base + sells), Config())
    assert set(ev.ticker) == {"CCC", "DDD", "EEE"}


def test_directors_count_and_ten_percent_owners_do_not():
    f = f4_rows([("AAA", "2020-06-01", "P", 200_000), ("BBB", "2020-06-01", "P", 200_000)])
    f.loc[0, ["is_officer", "is_director"]] = [False, True]          # director only: counts
    f.loc[1, ["is_officer", "is_director", "is_ten_pct"]] = [False, False, True]   # 10% holder only: does not
    assert set(vt.candidate_events(f, Config()).ticker) == {"AAA"}


def make_world(edge_annual=0.0, n_tix=300, n_ev=900, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-06-02", "2022-12-30")
    T = len(dates)
    mkt = rng.normal(0.0004, 0.01, T)
    rets = mkt[:, None] + rng.normal(0.0002, 0.018, (T, n_tix))
    tix = [f"T{i:03d}" for i in range(n_tix)]
    rows = []
    for k in range(n_ev):
        t, d = int(rng.integers(0, n_tix)), int(rng.integers(300, T - 400))
        rows.append((tix[t], dates[d], "P", 200_000, f"o{k}"))
        if edge_annual:
            rets[d + 2:d + 254, t] += edge_annual / 252
    px = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=tix)
    px["SPY"] = 100 * np.exp(np.cumsum(mkt))
    dvals = np.exp(rng.normal(17, 1.5, n_tix))
    dv = pd.DataFrame(np.tile(dvals, (T, 1)), index=dates, columns=tix)
    return px, dv, f4_rows(rows)


def run_world(edge, rank_n=150):
    cfg = Config(n_boot=300)
    px, dv, f4 = make_world(edge)
    ctx = vt.prepare(px, dv, cfg)
    cand = vt.candidate_events(f4, cfg)
    sel = vt.select(ctx, cand, rank_n, cfg)
    flag = vt.recent_buy_flag(ctx, vt.buy_table(f4))
    return cfg, ctx, cand, sel, vt.score(ctx, sel, rank_n, flag, cfg, horizons=("12m",))


def test_no_edge_does_not_pass():
    cfg, ctx, cand, sel, res = run_world(0.0)
    v = vt.verdict(res, cfg)
    assert v["n"] >= 80
    assert v["result"] == "FAIL"
    assert v["ci_lo"] < 0 < v["ci_hi"]
    assert v["hit_rate"] > 0.55 and abs(v["hit_rate"] - v["base_hit"]) < 0.08   # looks good in isolation, not vs control


def test_planted_edge_passes():
    cfg, ctx, cand, sel, res = run_world(0.35)
    v = vt.verdict(res, cfg)
    assert v["result"] == "PASS", v


def test_too_few_events_is_inconclusive():
    cfg = Config(n_boot=100)
    px, dv, f4 = make_world(0.35, n_ev=60)
    ctx = vt.prepare(px, dv, cfg)
    sel = vt.select(ctx, vt.candidate_events(f4, cfg), 150, cfg)
    res = vt.score(ctx, sel, 150, vt.recent_buy_flag(ctx, vt.buy_table(f4)), cfg, horizons=("12m",))
    assert vt.verdict(res, cfg)["result"].startswith("INCONCLUSIVE")


def test_gates_entry_and_control_exclusion():
    cfg, ctx, cand, sel, res = run_world(0.0)
    assert (sel.entry_date > sel.signal_date).all()
    assert len(vt.select(ctx, cand, 0, cfg)) == 0                              # nothing is in the top 0
    assert len(vt.select(ctx, cand, 150, cfg)) <= len(vt.select(ctx, cand, 10_000, cfg))   # trend gate only
    assert len(vt.select(ctx, cand, 10_000, cfg)) < len(cand)                  # trend gate removes some
    # size gate: every selected event is in the top 150 on the day before entry
    rk = ctx.rank[sel.idx.to_numpy() - 1, sel.ticker.map(ctx.col).to_numpy()]
    assert (rk <= 150).all()
    # control exclusion: a stock with a fresh $100K+ buy is flagged on its entry day
    flag = vt.recent_buy_flag(ctx, vt.buy_table(make_world(0.0)[2]))
    assert flag[sel.idx.to_numpy(), sel.ticker.map(ctx.col).to_numpy()].all()


def test_events_with_zero_prices_still_score():
    cfg = Config(n_boot=100)
    px, dv, f4 = make_world(0.0)
    px.iloc[600:640, 5] = 0.0
    px.iloc[900, 6] = np.inf
    ctx = vt.prepare(px, dv, cfg)
    sel = vt.select(ctx, vt.candidate_events(f4, cfg), 150, cfg)
    res = vt.score(ctx, sel, 150, vt.recent_buy_flag(ctx, vt.buy_table(f4)), cfg, horizons=("12m",))
    assert np.isfinite(res.lex).all() and len(res) > 50


def test_junk_calendar_rows_do_not_disable_the_gates():
    cfg = Config(n_boot=100)
    px, dv, f4 = make_world(0.0)
    cand = vt.candidate_events(f4, cfg)
    n_clean = len(vt.select(vt.prepare(px, dv, cfg), cand, 150, cfg))
    junk = pd.bdate_range("2019-01-01", "2022-12-30")[::15] + pd.Timedelta(hours=12)     # thin rows every ~3 weeks
    extra = pd.DataFrame(np.nan, index=junk, columns=px.columns)
    extra.iloc[:, 0] = 100.0
    px2 = pd.concat([px, extra]).sort_index()
    dv2 = pd.concat([dv, pd.DataFrame(np.nan, index=junk, columns=dv.columns)]).sort_index()
    ctx = vt.prepare(px2, dv2, cfg)
    assert len(vt.select(ctx, cand, 150, cfg)) >= 0.95 * n_clean
    chk = vt.calendar_check(ctx)
    assert chk["rows <20% of tickers priced"].sum() == len(junk)
    f = vt.funnel(ctx, cand, 150, cfg)
    assert (f["all gates"] <= f["candidates (after no-sale)"]).all()


def test_live_gate_and_daily_run(tmp_path):
    import json
    from insider_signal import vendor_live as vl
    cfg = Config(data_dir=tmp_path)
    d0 = pd.Timestamp("2026-11-16")
    idx = pd.bdate_range(end=d0 + pd.Timedelta(days=10), periods=320)

    def px(trend, vol):
        c = np.linspace(50, 100, len(idx)) if trend == "up" else np.linspace(100, 50, len(idx))
        return pd.DataFrame({"Close": c, "Adj Close": c, "Volume": vol}, index=idx)
    book = {"BIGUP": px("up", 5e6), "BIGDN": px("down", 5e6), "SMLUP": px("up", 1e3), "NEW": px("up", 5e6).tail(60)}

    def fetch(t):
        if t == "ERR":
            raise RuntimeError("no data")
        return book[t]
    g = vl.gate(book["BIGUP"], d0, 1e8)
    assert g["passed"] and g["close"] < book["BIGUP"]["Close"].iloc[-1]            # uses the close at the signal date, not later
    assert vl.gate(book["BIGUP"], d0 + pd.Timedelta(days=60), 1e8) is None        # stale prices: cannot check yet
    f4 = f4_rows([(t, d0, "P", 300_000) for t in ("BIGUP", "BIGDN", "SMLUP", "NEW", "ERR")])
    assert vl.run(cfg, f4, "2026-11-01", fetch=fetch).empty                        # no cutoff file: skipped
    (tmp_path / "size_cutoff.json").write_text(json.dumps({"dollar_vol": 1e8}))
    ev = vl.run(cfg, f4, "2026-11-01", fetch=fetch)
    assert list(ev.ticker) == ["BIGUP"] and (ev.signal == vt.NAME).all()
    cand = pd.read_csv(tmp_path / "vendor_candidates.csv")
    assert set(cand.ticker) == {"BIGUP", "BIGDN", "SMLUP", "NEW"}                  # ERR is retried, not recorded
    assert list(vl.run(cfg, f4, "2026-11-01", fetch=fetch).ticker) == ["BIGUP"]    # second run: same answer, no re-check
    assert len(pd.read_csv(tmp_path / "vendor_candidates.csv")) == 4


def test_size_cutoff_ignores_thin_last_row():
    from insider_signal import vendor_live as vl
    idx = pd.bdate_range("2026-01-01", periods=30)
    dv = pd.DataFrame({f"T{i}": float(i + 1) for i in range(600)}, index=idx)
    dv.loc[idx[-1] + pd.Timedelta(days=1)] = np.nan
    dv.iloc[-1, 0] = 1e12
    dv.iloc[-8:-1, 5] = np.nan
    c = vl.size_cutoff(dv, "SPY", 500)
    assert c["dollar_vol"] == 101.0 and c["as_of"] == str(idx[-1].date())


def test_short_digest(tmp_path):
    from insider_signal import daily
    f4 = f4_rows([("GEV", "2026-12-15", "P", 700_000, "ANGEL STEPHEN F"), ("GEV", "2026-12-15", "P", 300_000, "ANGEL STEPHEN F"),
                  ("ABC", "2026-12-15", "P", 50_000)])
    f4.loc[:1, ["is_officer", "is_director", "title"]] = [False, True, None]
    new = pd.DataFrame({"signal": [vt.NAME, "baseline_any_buy", "baseline_any_buy", "ceo_cfo_buy"],
                        "ticker": ["GEV", "GEV", "ABC", "ABC"], "signal_date": pd.to_datetime(["2026-12-15"] * 4)})
    pd.DataFrame([{"ticker": "GEV", "signal_date": "2026-12-15", "close": 690.0, "ma200": 600.0, "dollar_vol": 2.1e9}]).to_csv(
        tmp_path / "c.csv", index=False)
    body = daily.digest(new, f4, None, {"candidates": 12, "checked": 12, "passed": 1, "failed": []}, tmp_path / "c.csv")
    assert "HEADLINE SIGNAL: 1 new" in body and "GEV" in body and "$1,000,000" in body
    assert "ANGEL STEPHEN F (director)" in body and "+15%" in body
    assert "baseline_any_buy 2" in body and "ABC  public" not in body
    assert body.count("\n") < 20
    quiet = daily.digest(new[new.signal != vt.NAME], f4, None, {"candidates": 3, "checked": 3, "passed": 0, "failed": ["XYZ"]})
    assert "No headline signals" in quiet and "WARNING" in quiet and "XYZ" in quiet
