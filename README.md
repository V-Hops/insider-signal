# Insider Signal framework

Event-study backtest for insider (SEC Form 4) and Congress buying signals, built to
answer one question honestly: **does the signal beat a random stock over the same days, after costs, out of sample?**

## Run order (on a machine that can reach sec.gov)
```
pip install -r requirements.txt
python -m insider_signal.cli ingest-form4 --from 2016 --to 2026
python -m insider_signal.cli prices --congress congress.csv      # tickers with signals + SPY
python -m insider_signal.cli backtest --congress congress.csv    # writes data/report.md
python -m insider_signal.cli forward  --congress congress.csv    # daily, via GitHub Actions
pytest tests
```
Edit your name/email in `config.py` first (SEC requires a User-Agent). Set `oos_start`
BEFORE you look at results.

## Congress file columns
`politician, ticker, trade_date, disclosure_date, side (buy/sell), amount_low`. Map a provider's
headers with `load_congress(path, rename={...})`.

## Known gaps to close before trusting any number
1. **Survivorship**: yfinance/Stooq omit delisted tickers. Use a source that has them (Tiingo, Polygon, Sharadar) or every hit rate is inflated.
2. **Size matching**: pass `buckets` (ticker -> market-cap bucket) to `backtest.run` so the control is same-size stocks.
3. **Form 4 layout** and Form 4 `filing_date` (no acceptance time, so entry is next-day close) are unverified against a live download.
4. **10b5-1 plans / derivative buys** are not filtered yet.
5. Multiple-testing: every extra signal variant you try raises false-positive risk. Log what you try.

`forward_log.csv` (hash-chained, commit it publicly) is the artifact that no tracker on X has.

## Deploying the daily job (GitHub Actions)
1. Private repo with this folder. Add `.github/workflows/daily.yml` (included).
2. Secrets: `SEC_USER_AGENT` ("Name email"), `SMTP_HOST/USER/PASS`, `MAIL_TO`; optional `QUIVER_TOKEN`,
   `PUBLIC_LOG_REPO` + `PUBLIC_LOG_TOKEN` (fine-grained PAT, contents:write on the public log repo only).
3. Seed history locally (once): `ingest-form4`, then `daily --days-back 70` to fill the current quarter
   (the bulk files stop at the last completed quarter; ~1.5h at the SEC rate limit). Commit `data/form4_recent.csv.gz`.
4. Run the workflow manually (workflow_dispatch) once, check the digest, then let the schedule take over.
5. Every few months: `score` on your own machine to grade matured forward signals.

Verify before trusting: live EDGAR daily-index parsing and (if used) the Quiver field names were not testable
from the build environment (sec.gov/Quiver blocked); both are covered by tests on hand-built samples only.
