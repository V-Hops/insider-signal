# Pre-registration 2: does the vendor's headline signal beat a matched control?

Written 2026-12-17, before any code for this test exists and before any result. Do not edit after the first run.
PREREGISTRATION.md (test 1, `ceo_cfo_buy` 6m, FAILED on 2026-12-09) stands. This is a separate hypothesis.

## Hypothesis
The vendor's best signal ("Executive buy, $10B+ company, stock rising, no insider sale in 90 days"; vendor claim: 75% of 12-month
results higher, 103 results) beats stocks that meet the SAME size and trend filters but have NO insider buy.
The vendor compares against 49% for "any listed company". That baseline mixes in small and falling stocks, so it is not a fair control.

## Event definition (mirrors the vendor's published definition)
- Open-market purchases (code P) by officers or directors, summed per ticker over a trailing 30 days (by public filing date),
  total at least $100,000. Signal date = the filing date on which the running total first reaches $100,000.
- Size: the stock ranks in the top 500 by trailing 60-day median traded dollar volume (RawClose x Volume) among all stocks with prices
  on that day. This is a proxy for "$10B+ held by institutions"; no fundamentals data is available on our plan.
- Trend: adjusted close at the last close on or before the signal date is above its 200-day average.
- No sale: no open-market sale (code S) of $100,000 or more by any officer or director in the 90 days before the signal date.
  All sales count, including 10b5-1 plan sales (the vendor does not say it excludes them).
- One event per ticker per 365 days. Entry: close of the first trading day strictly after the signal date. Cost 20 bps round trip.
- Horizon: 12 months (252 trading days). All tickers with EODHD price data, all years where the 12m horizon has matured.

## Control
On each entry day, every stock that meets the same size rank and trend filter and has had no officer/director buy of $100,000+
in the prior 30 days. Metrics are computed against that day's control cross-section: base_hit, control median, control mean log return.

## Primary test (one only), 12-month horizon
PASS only if ALL hold:
1. geo_excess > 0 with month-clustered bootstrap ci_lo > 0 (against the matched control).
2. hit_rate minus base_hit is at least +5 percentage points.
3. geo_excess > 0 in at least 65% of signal years that have n >= 5.
INCONCLUSIVE (not pass, not fail): fewer than 80 events after all filters. Then we say the test is underpowered and claim nothing.
FAIL: anything else. A fail means the vendor's headline figure comes from the filters (large, rising stocks in a rising market),
not from insider buying, and we make no claim of an edge.

## Reported, no claims
- Raw 12m hit rate and average gain on ALL events (not winners only), next to the vendor's 75% / +27.5%.
- Same test with top 300 and top 1000 size ranks; the CEO/CFO/Chair variant; 6 month horizon.
- Event count per year and the first and last signal dates.

## Known weaknesses stated in advance
- Dollar volume is a rough proxy for market size. ADRs, ETFs and recently listed names may be misranked.
- The vendor's exact history, tie-handling and "stock rising" calculation are not published beyond the definitions above.
- A small event count will make the confidence interval wide, even if the point estimate looks good.
