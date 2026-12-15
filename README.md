# How efficiently do prediction markets price 15-minute Bitcoin binaries?

Kalshi lists a new contract every 15 minutes that pays $1 if Bitcoin finishes the
window at or above its starting level. "Finishes" means the **average of 60 one-second
prints of the CF Benchmarks BRTI index before the close**, not the last price. So
each contract is a short-dated **digital option on a 60-second TWAP**.

I trade these contracts myself, and a common view among traders is that prices go
wrong in the final seconds before settlement. This project tests that view on a
year of data:

1. **H1:** does the market's pricing get worse as settlement approaches?
2. **H2:** do traders price the settlement average or the spot price? Are there
   manipulation-like price moves in the final minute?
3. **H3:** can a gradient-boosted model (XGBoost, LightGBM cross-check) forecast
   outcomes better than the market price?
4. **Economics:** is any pricing error worth money after Kalshi's fees?

## Answer

> Results below are on a random sample of **17,726 contracts** (Jan–Dec 2026, 333 days,
> 494,531 price snapshots), about half of the year. They will be updated when the full
> 34,353-contract download finishes; `python scripts/run_all.py` rebuilds every number
> and chart.

**The market prices these contracts well, right to the close, and better than a
textbook model can explain.**

- **No breakdown near settlement (H1).** The market's log loss is lower than the
  closed-form fair value's at all 28 horizons from 14 minutes to 5 seconds (95%
  day-block bootstrap CI excludes zero at every one). Calibration error stays
  ≤ 0.7% in the final minute and is 0.4% at 5 s.
- **Traders price the settlement average (H2a).** In the final minute, the
  TWAP-aware fair value has **33% lower log loss** than a spot-based digital
  (0.062 vs 0.093). The spot model gets *worse* inside the averaging window while the
  market and the TWAP model keep improving.
- **No manipulation signature (H2b).** 558 final-minute jumps of ≥ 20¢ in 5 s that
  BTC doesn't explain happen 7× more often near the strike. The outcome followed them
  72% of the time (CI 69–76%), exactly the 72% implied by the post-jump price, and
  they made prices more accurate, not less.
- **ML does not beat the market (H3).** Out of sample (10,432 contracts, Jun–Dec), the
  market's log loss is **6.5% lower** than the closed form's. XGBoost on BTC data +
  order flow closes only a small part of that gap. Given the market price, XGBoost
  is worse than the price alone. Boosted from the market price as a base margin, it
  ties the market overall; its one win (1.4% in the final minute) is borderline and
  not worth money after fees.
- **No taker edge after fees.** Every strategy tested at real bid/ask prices with
  Kalshi's fee formula has a net P&L whose CI includes zero, or is negative. An
  apparent favourite–longshot bias at 99¢ (0.05% of favourites lose vs 0.30%
  implied) exists only at the mid price.

This is consistent with why trading firms find prediction markets hard to monetise:
the prices are efficient with respect to public information, and the remaining
edges are smaller than the spread plus fees. Any edge would have to come from
market making, which needs order-book data that isn't available historically.

![Forecast accuracy by time to close](figures/h1_pricing_by_horizon.png)

## Method

### Data
| Source | What | Notes |
|---|---|---|
| Kalshi API | 34,353 settled `KXBTC15M` contracts (Dec 2025 – Dec 2026): strike, outcome, official settlement value | historical + live endpoints |
| Kalshi API | trades at 29 snapshot times per contract (14 min → 0 s, every 5 s in the final minute) | random contract order, so any prefix is a representative sample |
| Binance | BTCUSDT 1-second klines, Dec 2025 – Dec 2026 | proxy for BRTI |

**Rebuilding quotes.** Kalshi has no historical order book. Every trade records the
taker's side: a taker buying Yes lifts the ask, a taker buying No hits the bid. So
the latest trade of each kind gives a bid and an ask. Checked against Kalshi's
1-minute candles on recent contracts: median mid error 0.00¢, 97% within 1¢.

**Rebuilding the settlement index.** Binance BTCUSDT trades at a premium of about
$30–45 to the USD-based BRTI. I correct it with an exponentially weighted basis
estimated only from official settlement values published *before* the snapshot
(no look-ahead). Result: mean error $0.00, MAE $4.42 vs official settlements, and
the same Yes/No outcome on 98.4% of 31,389 contracts.

### Fair value
Over 15 minutes BTC is close to a driftless random walk in dollars, with dollar
volatility σ$ = σ·S per √second. σ is an EWMA of 5-second log returns (half-life
300 s, chosen on the training period). With s seconds to close and W = 60 prints:

- **Naive (spot digital):** P = Φ((S − K) / (σ$ √s))
- **TWAP-aware, before the window** (τ₀ = s − W): the average has mean S and
  variance σ$² (τ₀ + (W+1)(2W+1)/(6W)) ≈ σ$² (τ₀ + W/3). Averaging over the
  window cuts its variance contribution to about a third.
- **TWAP-aware, inside the window**, with e prints observed at average A:
  mean = (eA + sS)/W, variance = σ$² · s(s+1)(2s+1)/(6W²). Uncertainty collapses
  like s^1.5, not s^0.5.

Both add σ_p² = ($6.92)² for proxy noise, estimated on the training period. The
discrete-sum variances are exact for one print per second and verified by Monte
Carlo in `tests/test_fairvalue.py`. The continuous approximation understates
variance by ~8% with 20 s left.

### Evaluation
- Forecasts are scored with **log loss** (also Brier and expected calibration
  error) against the realised outcome.
- **Train/test split by time:** contracts closing before 2026-06-01 train the
  models, and the last 20% of that period is used for early stopping. Everything
  after is test.
- **CIs:** block bootstrap over days (2,000 resamples), because snapshots on the
  same day are correlated.
- **Holdout for economics:** strategies inspired by Step 5's findings are also
  reported on 16,182 contracts that were downloaded after those findings and never
  analysed before.

### ML model (H3)
- **Features**, all known at the snapshot time:
  - fair values and the probit of the TWAP fair value
  - distance to strike in dollars and in standard deviations
  - running TWAP minus strike, time to close, realized vol
  - order flow: taker buy/sell volume and imbalance, trade count, rebuilt spread,
    quote ages
- **Variants:**
  - without the market price
  - with the market price
  - boosted from the market price as a base margin, so the trees learn only a
    correction
- **Baselines:** the market, the closed form, and a 3-parameter logistic
  recalibration.
- **Feature importance:** mean |SHAP| via XGBoost's TreeSHAP.

| Test log loss (10,432 contracts) | all | 3–14 min | 60–180 s | final minute |
|---|---|---|---|---|
| Kalshi market | **0.256** | **0.511** | **0.185** | 0.040 |
| TWAP fair value | 0.274 | 0.519 | 0.206 | 0.065 |
| Logistic(market, fair value) | 0.257 | 0.512 | 0.188 | 0.040 |
| XGBoost, no market price | 0.272 | 0.518 | 0.203 | 0.063 |
| XGBoost, with market price | 0.259 | 0.513 | 0.190 | 0.041 |
| XGBoost boosted from market | **0.256** | **0.511** | 0.186 | **0.039** |

The boosted model ties the market overall (difference 0.0000, CI ±0.0004). In the
final minute it is 1.4% better, with a CI that only just excludes zero
(−0.0011 to −0.0000). That is one of 28 window × model comparisons, so I treat it
as a lead, not a finding; Step 7 finds no after-fee strategy that profits from it.

![Out-of-sample log loss](figures/h3_logloss_by_horizon.png)

### Economics (Step 7)
- **Execution:** buy at the rebuilt ask (or 1 − bid for No), with both quote sides
  traded within 5 s, and at most one trade per contract.
- **Fees:** Kalshi taker fee ⌈0.07 · C · P(1−P)⌉ to the cent per order, at 1-, 10-
  and 100-contract order sizes.

| Strategy (100-lot orders) | trades | net ¢/contract | 95% CI |
|---|---|---|---|
| Buy favourite at ask ≥ 99¢ (holdout) | 9,411 | +0.07 | −0.06 to +0.19 |
| Fade unexplained final-minute jumps | 410 | −3.44 | −7.4 to +0.7 |
| Fair value vs market, edge ≥ 10¢, BTC > $25 from strike | 2,396 | +1.66 | −0.02 to +3.4 |
| Fair value vs market, edge ≥ 5¢, BTC within $25 of strike | 5,058 | −1.94 | −3.3 to −0.6 |

The last row loses money reliably: near the strike, traders see the true BRTI and
our proxy does not. The third row is the closest thing to an edge, but its CI still
includes zero and it is the best of 9 fair-value configurations (multiple testing).

## Limitations
- **BRTI proxy.** Binance carries about $7 of noise vs the official index, which
  matters only within roughly $25 of the strike. The market's final-minute edge
  over the model is partly this information gap.
- **Rebuilt quotes.** Quotes come from trades, not the order book. Depth is
  unknown, so the economics assume small size.
- **Sample.** The sample is about half of the year's contracts so far. The full
  download will tighten every CI.
- **Kalshi only.** Polymarket's equivalent contracts settle on a Chainlink TWAP,
  but its historical trade endpoints are unavailable.

## Reproduce
```bash
pip install -e .
python scripts/download_markets.py      # contract metadata (Kalshi API)
python scripts/download_binance.py      # BTC 1 s data (data.binance.vision)
python scripts/download_trades.py       # trade snapshots, resumable (~5 req/s limit)
python scripts/run_all.py --with-btc    # every table and chart
pytest                                  # 16 tests: quote rebuild, reference, fair value
```

## Layout
```
src/kbtc/     kalshi.py (API client, rate limit) · quotes.py (bid/ask rebuild)
              reference.py (BTC series, BRTI basis) · fairvalue.py (pricing)
scripts/      downloads · validate_* · build_panel · calibrate_fairvalue
              test_h1 · tails · train_model · economics · run_all
notes/        data_findings.md (research log: step-by-step results)
figures/      charts used above
```
