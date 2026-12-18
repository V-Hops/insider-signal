# Pre-registration: insider-buying signals

Written 2026-12-09, BEFORE running any backtest on the EODHD full-universe data.
Do not edit after the first holdout run. Add corrections as a dated note at the bottom instead.

## Why this exists
An exploratory run on 837 survivor tickers (Yahoo data, 3,902 events) showed some out-of-sample (2023+)
rows with positive excess, but year-by-year results swung +/-20% with the market cycle. That sample is now
"used up": any rule picked from it would be contaminated. The confirmatory test below uses only tickers
that were NOT in that sample.

## Data
- Signals: SEC Form 4 open-market purchases (code P) through 2026-03-31, built by `insider_signal` as of this date.
- Prices: EODHD adjusted close, including delisted tickers (9,139 of 9,425 tickers found).
- Holdout: `python -m insider_signal.cli backtest --holdout` (drops every ticker with a file in data/prices).
- Costs: 20 bps round trip. Entry: close of the first trading day after the public (SEC filing) date.

## Primary hypothesis (one test, alpha 5%)
`ceo_cfo_buy` at the 6-month horizon earns a higher geometric return than the average stock bought the same day.

PASS only if ALL of:
1. geo_excess > 0 and the 95% CI lower bound (ci_lo) > 0, pooled over all years, holdout tickers only.
2. beat_median >= 53%.
3. geo_excess > 0 in at least 7 of the signal years with n >= 5 (6m by-year table).

## Secondary (reported, NO claims made from them)
`cluster_buy`, `exec_buy_no_sell`, `baseline_any_buy` at 6m and 12m; the 12m horizon for ceo_cfo_buy.
They exist to see whether the pattern is signal-specific, and are not allowed to rescue a failed primary test.

## If the primary test fails
No product, no live subscribers, no claims of an edge. The forward log may keep running for information only.

## If it passes
It is still only the first confirmation. Before treating it as real:
- repeat it separately for large vs small companies (dollar-volume terciles) and check it is not just a small-cap/beta effect;
- check ticker renames (`coverage` command) have not distorted results;
- let the forward log accumulate at least 12 months of real out-of-sample signals.

## Known limits
Renamed tickers are held flat after their series ends; EODHD may miss ~3% of tickers; Form 4 data stops 2026-03-31;
no market-cap data yet (dollar volume only); the Congress signals are not tested here.
