"""Regression: tickers that pandas would read as missing data ("NA", "NAN", ...) must survive a round trip."""
import pandas as pd

from insider_signal import forward_log


def _events(tickers):
    return pd.DataFrame({"signal": "baseline_any_buy", "ticker": tickers,
                         "signal_date": pd.Timestamp("2026-12-21")})


def test_na_like_tickers_keep_chain_valid_and_do_not_relog(tmp_path):
    path = tmp_path / "forward_log.csv"
    ev = _events(["NA", "NAN", "AAPL"])
    new = forward_log.append(ev, path)
    assert len(new) == 3
    assert forward_log.verify(path) is True
    again = forward_log.append(ev, path)          # same events next day: nothing new
    assert len(again) == 0
    assert forward_log.verify(path) is True
    assert set(pd.read_csv(path, dtype=str, keep_default_na=False).ticker) == {"NA", "NAN", "AAPL"}
