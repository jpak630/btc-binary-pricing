# Research log

Running notes, written as each step was done. Each section states the sample it
used (the trade download was still in progress, so sample sizes grow from step to
step). The current numbers, all from one consistent run, are in the README.

# Step 0 findings (2026-12-12)

## Contract rules (Kalshi KXBTC15M, "BTC price up in next 15 mins?")
- **Settlement:** simple average of the 60 one-second CF Benchmarks **BRTI** prints in the final minute before close.
- **Strike:** the same 60-second BRTI average taken in the minute before the market **opens**. So the strike is itself a TWAP, known at open (`floor_strike`).
- **Resolves Yes** if the closing average ≥ the opening average. Contracts pay $1.
- **Fees:** `fee_type: quadratic` (scales with p(1−p)); `fee_multiplier: 1`.
- **Ticks:** 0.1¢ below 10¢ and above 90¢, 1¢ in between.
- **Polymarket's equivalent** settles on a 60 s TWAP from a Chainlink BTC/USD stream, with the same up/down structure.

## Data availability
| Source | What | Coverage |
|---|---|---|
| Kalshi `/historical/markets` + `/markets` | Metadata, strike, official settlement value, result | **34,353 markets**, 2025-12-10 → present (17,051 yes / 17,302 no) |
| Kalshi `/historical/trades` + `/markets/trades` | Every trade: µs timestamp, price, size, taker side; time filters work | Full history; ~7k trades per market in mid-2026, ~65k per market by Dec 2026 |
| Kalshi candlesticks (1-min bid/ask) | Recent markets only | Empty for historical markets |
| Kalshi order book | Live only | No history; needs a live recorder |
| Polymarket gamma API | Market metadata | About 1 year back; ~$15–30k volume per market (far smaller than Kalshi) |
| Polymarket trades / price-history APIs | — | **Return HTTP 410 (discontinued).** On-chain data would be the only route. |
| Binance BTCUSDT 1 s klines (data.binance.vision) | Proxy for BRTI | Complete, 2025-12 → present, no gaps |

**Decision:** use Kalshi as the primary venue. Polymarket is optional later, via on-chain data.

## Rate limit
Kalshi's public API sustains ~5 requests/s (8/s → a third of requests throttled). The full trade tape is infeasible (~65k trades per recent market), so `scripts/download_trades.py` takes 29 snapshots per market (last 100 trades before each snapshot time), in random market order.

## Reference-price proxy check (88 markets, 2026-12-10)
Binance BTCUSDT 60 s average minus Kalshi's official settlement value:
- mean **+$29.4** (the USDT premium), stdev $9.8
- after removing the median bias: mean absolute error **$7.70**, max $24.5
- For scale: one 15-min σ of BTC ≈ $130 at current prices, so the proxy is fine except right at the strike.

**Improvement:** every market publishes two official 60 s BRTI averages (strike at open, settlement at close), giving an exact anchor every 15 minutes. Estimate the Binance–BRTI basis from the *previous* anchors only (point-in-time, so no look-ahead).

# Step 2 results (2026-12-12)

## Reference price (scripts/validate_reference.py, all 31,389 markets with BTC coverage)
- Binance minus official, uncorrected: mean +$44.73, MAE $49.52
- **Corrected** (EWMA basis from anchors known at market open): mean $0.00, **MAE $4.42**, median $3.34, 99th pct $19.67
- **Same Yes/No result as Kalshi: 98.38%** (507 disagreements). Among markets settling within $10 of the strike, 82.8%. Errors only matter at the strike.
- Kalshi metadata had 2 corrupt markets (2026-04-13: official value stored as 7.24 instead of ~$72,400). Excluded via a >1% sanity filter.
- Real basis shock 2026-10-30 (~$200–300 for several hours, USDT stress); the rolling basis tracks it.
- **Implication for Step 3:** fair value near the strike in the final seconds must include proxy noise (~$4–5) in its variance.

## Bid/ask rebuild (scripts/validate_quotes.py, first 22 recent markets, 330 minute marks)
- Live quotes (5–95¢): rebuilt mid error median 0.00¢, mean 0.09¢, **97% within 1¢**; true spread averages 0.9¢
- Last-trade price error: 0.45¢, 5× worse than the rebuilt mid, so use the mid
- Rerun with ~300 markets once more recent markets are downloaded.

## Panel (scripts/build_panel.py -> data/panel.parquet)
- First build: 119 markets, 3,435 rows. 81.5% of rows priced at the rebuilt mid, the rest at the last trade (one side missing or the quote crossed).
- Final TWAP (proxy) vs outcome: 97.5% agreement (consistent with the above).
- Trading slows in the last 10 s (median last-trade age ~1 s vs ~0.1 s earlier), as outcomes become decided.

# Step 3 results (2026-12-12): fair value (scripts/calibrate_fairvalue.py)
Split: train = markets closing before 2026-06-01 (13k), test = after (18,365 markets). BTC data only.
- Proxy noise σ_p = **$6.92** (std of predicted vs official settlement TWAP, train)
- Volatility: EWMA of 5 s log returns; best half-life **300 s** (tried 60–7200; interior optimum)
- Monte Carlo test caught that the continuous-time TWAP variance (s³/3W²) understates the discrete 1-print-per-second variance by ~8% at 20 s left, so the code uses the exact discrete sums.

Test-period log loss (lower is better; 0.693 = coin flip):
| s to close | naive (spot) | TWAP-aware | TWAP improvement |
|---|---|---|---|
| 840 | 0.663 | 0.664 | ≈ 0 |
| 300 | 0.399 | 0.401 | ≈ 0 (slightly worse) |
| 120 | 0.238 | 0.242 | ≈ 0 |
| 60 | 0.134 | 0.123 | 8% |
| 30 | 0.085 | 0.060 | 29% |
| 10 | 0.082 | 0.047 | 43% |
| 2 | 0.120 | 0.047 | 61% |

Takeaways
- **Inside the settlement minute, ignoring the TWAP is very costly:** the naive spot model's loss *rises* in the last 10 s (it reacts to spot moves that can no longer change the locked-in average), while the TWAP model keeps improving. This is the mechanism behind H2a.
- Before the window both models are about equal; the TWAP model is slightly overconfident there (ECE 0.015–0.022 vs 0.010–0.017), a sign BTC's short-term variance exceeds the normal-model estimate (fat tails). That's a target for the ML correction.
- The TWAP model's loss plateaus at ~0.047 for s ≤ 10: the floor set by our ~$7 proxy noise on markets settling near the strike. Real traders watching the true BRTI can do better than us there, so the very last seconds need care in Step 4.

## Step 4 — H1: does pricing break down near settlement? (first pass, 1,521 markets)

Sample: 1,521 contracts (a random subset of the year, still downloading), 330 days,
42,413 snapshots. Script: `scripts/test_h1.py`; table `data/h1_horizons.csv`;
chart `figures/h1_pricing_by_horizon.png`. CIs: block bootstrap over days (2,000 reps).

**Result: H1 is not supported on average.** The market's log loss is lower than our
TWAP fair value at every horizon (gap −0.003 at 14 min, −0.02 to −0.03 from 5 min to
5 s; the 95% CI excludes zero at 27 of 28 horizons). Calibration error stays ≤ ~1.5%
in the final minute and falls to 0.4% at 5 s.

| window | LL market | LL TWAP FV | LL naive FV | median abs. deviation (near / far strike) |
|---|---|---|---|---|
| 3–14 min | 0.534 | 0.547 | 0.545 | 2.7¢ / 2.7¢ |
| 60–180 s | 0.189 | 0.210 | 0.211 | 6.3¢ / 0.7¢ |
| final 60 s | 0.056 | 0.074 | 0.106 | 5.4¢ / 0.1¢ |

Reading:
- The TWAP correction matters: inside the final minute the naive spot model's loss
  rises again (0.09 → 0.13), while the TWAP model and the market keep improving.
  The market prices the settlement average, not the spot price (evidence on H2a).
- Inside the final minute, the gap is mostly an information advantage: traders see
  the real BRTI, while we carry about $7 of Binance-proxy noise. That noise shows up
  only when BTC is near the strike (5–8¢ median deviation vs 0.1¢ far from it).
- Before the window (3–14 min), proxy noise is negligible, yet the market still wins
  by 0.01–0.02. The market has information beyond spot + realized vol (fat tails /
  vol regime, leads from other venues). That is what the ML model in H3 has to beat.
- Caveat: this is the average. "Last-second anomalies" may be rare tail events that
  an average hides; next, look at the tails (confidently wrong prices, late jumps).

## Step 5 — tail events in the final minute (first pass, same 1,521 markets)

Script `scripts/tails.py`; jumps saved to `data/tail_jumps.parquet`; chart
`figures/tail_calibration.png`. CIs are day-block bootstrap.

**A. Confidently wrong prices: none beyond what prices imply.** Favourites priced
90–99¢ lose about as often as implied (e.g. 95–98¢: 2.9% actual vs 3.3% implied).
At 99¢+ they lose *less* than implied (0.14% vs 0.31%, CI 0.03–0.30%): a small
favourite–longshot bias. Whether it survives fees and the 0.1¢ tick belongs to the
economics step. The 81 confidently wrong snapshots (29 markets) settled a median
$6.75 from the strike: genuine coin flips, not anomalies.

**B. Late jumps (≥ 20¢ in 5 s, fresh quotes):** 200 jumps in 124 of 868 markets.
- 157 are BTC-justified (fair value moved 25¢ on average). They are informative:
  the outcome followed the jump 78% of the time, and log loss fell 1.05 → 0.46.
- 42 are unexplained (fair value moved < 5¢). The outcome followed them only 57%
  of the time (CI 41–73%), vs 71% implied by the post-jump price, and log loss got
  *worse* (0.64 → 0.70). That points to uninformed moves, but n = 42 is too small
  to be conclusive. They are not quickly reversed (18%, same as justified jumps).
- Caveat: unexplained jumps occur almost only near the strike (15 vs 0.45 per
  1,000 steps), where our Binance proxy is noisiest. Some may be real BRTI moves
  we can't see.

**C. Clustering:** the lowest-volume quartile has the highest unexplained-jump rate
(12.9 per 1,000 steps vs 4.9–9.0 for the others). There is no time-of-day pattern.

Bottom line so far: the market is efficient on average and in the tails. The one
manipulation-like signal (uninformed near-strike jumps, concentrated in thin
markets) is weak at this sample size. Rerun on the full download (~20× more data).

## Step 6 — H3: can gradient boosting beat the market? (first pass, 1,972 markets)

Script `scripts/train_model.py`; scores `data/h3_scores.csv`, `data/h3_diffs.csv`;
charts `figures/h3_logloss_by_horizon.png`, `figures/h3_feature_importance.png`.
Train: 830 markets closing before 2026-06-01 (665 fit, the last 165 for early
stopping). Test: 1,142 markets, Jun–Dec 2026 (194 days, 31,976 snapshots).

Test log loss (lower is better):

| window | market | TWAP FV | logistic(mkt, FV) | XGB no mkt | XGB with mkt | XGB boosted from mkt |
|---|---|---|---|---|---|---|
| all | **0.268** | 0.292 | 0.272 | 0.293 | 0.276 | **0.268** |
| 3–14 min | **0.529** | 0.546 | 0.535 | 0.551 | 0.539 | **0.529** |
| 60–180 s | **0.198** | 0.226 | 0.202 | 0.222 | 0.204 | **0.198** |
| final minute | **0.047** | 0.074 | **0.047** | 0.073 | 0.051 | **0.047** |

**Result: H3 is not supported at this sample size. No model beats the market.**
- Without the market price, XGBoost only matches the TWAP fair value (0.293 vs
  0.292). Public BTC data + order flow carry nothing beyond the closed form; SHAP
  puts nearly all weight on the fair value, then vol, TWAP-so-far, distance.
- With the market price as a feature, XGBoost is *worse* than the price alone
  (+2.8%, CI excludes 0). Trees re-approximate a smooth input in steps.
- Boosted from the market (base margin = logit price, trees learn a correction),
  early stopping keeps 1 tree: no learnable correction on validation. LightGBM
  agrees with XGBoost throughout (slightly worse).
- Logistic recalibration of (market, FV) ties the market in the final minute.

Interpretation: relative to public BTC data and order flow, Kalshi's 15-min BTC
prices are efficient. The market's edge over the closed form (−8.8% log loss) is
real and is not recoverable from our features. Limitation: 665 training markets.
Rerun when the full download (~15k training markets) is done.

## Step 7 — economics after fees (3,191 markets; 1,647 never analysed before)

Script `scripts/economics.py`; table `data/economics.csv`. Rules: buy at the rebuilt
ask (or 1 − bid for No), both sides fresh (≤ 5 s), Kalshi taker fee
ceil_to_cent(0.07·C·P·(1−P)) per order, one trade per market, day-block CIs.
"Holdout" = markets downloaded after Steps 4–5 were run.

**No strategy has a positive net P&L with a CI that excludes zero.**

- **A. Buying 95–99¢ favourites:** the Step 5 effect was measured at the *mid*. At
  the ask it is gone: gross −0.04 to −0.63¢/contract. Best case (≥ 99¢, holdout,
  100-lot) is +0.03¢ net, CI −0.40 to +0.35. Fee rounding makes 1-lots lose ~1¢.
- **B. Fading unexplained jumps** (79 trades): −2.1¢/contract, CI −11 to +7.
  With twice the data, the Step 5 "uninformed jump" signal weakened: the outcome
  followed unexplained jumps 66% of the time (CI 57–75%) vs 70% implied, and log
  loss improved after the jump (0.63 → 0.51). The jumps look mostly informed: no
  manipulation signature at this sample size.
- **C. Trading TWAP FV vs market:** near the strike it loses (−5.1¢ at a 5¢ edge,
  CI excludes 0): there the market knows the true BRTI better than our proxy. Far
  from the strike, a ≥ 10¢ edge gives +2.7¢/contract (435 trades, CI −1.0 to +6.5).
  Not significant, and it is the best of 9 configurations (multiple testing).
- Liquidity is not the constraint: thousands of contracts trade on the relevant
  side in the 60 s before a signal. The constraint is the spread + fees vs a
  sub-cent edge.

Conclusion: a taker cannot profit from public-data pricing errors in these
contracts. That is consistent with why firms find prediction markets hard; any
edge would have to come from market making (earning the spread, maker fees),
which needs order-book depth data we don't have historically.

## Rerun on 17,726 markets (2026-12-15)

Download about half done (17,726 usable of 34,353; 494,531 snapshots, 333 days).
`python scripts/run_all.py`, no code changes. Everything from Steps 4–7 holds; CIs
are roughly half as wide.

- **H1:** market beats TWAP FV at all 28 horizons (every CI excludes 0). Final
  minute: market 0.044, TWAP 0.062, naive 0.093 (TWAP 33% below naive). Market ECE
  ≤ 0.7% in the final minute, 0.4% at 5 s.
- **Tails:** ≥ 99¢ favourites (mid) lose 0.05% vs 0.30% implied. 558 unexplained
  jumps in 413 markets; outcome followed them 72.0% (CI 68.6–75.6) vs 72.1%
  implied, log loss 0.69 → 0.48 after. The earlier gap (67% vs 71%) was noise.
  Rate near strike 17.0 vs 2.3 per 1,000 steps far.
- **H3** (train 7,294 / test 10,432 markets): market 0.2558, FV 0.2736 (market
  6.5% lower), XGB no-market 0.2720, XGB with-market 0.2585, resid-market 0.2559.
  New: resid-market keeps 73 trees (was 1–50) and is 1.4% better than the market
  in the final minute, CI −0.0011 to −0.0000. Borderline, one of 28 comparisons;
  worse than the market at 60–180 s (+0.7%, CI excludes 0). Top SHAP feature in
  the correction is z_fv: the trees nudge the price toward the closed form late.
  Worth a dedicated test on the full data, not a claim yet.
- **Economics** (holdout 16,182 markets, 100-lot): favourite ≥ 99¢ +0.07¢ (CI
  −0.06 to +0.19); fade jumps −3.4¢ (CI −7.4 to +0.7, 410 trades); FV ≥ 10¢ far
  from strike +1.66¢ (CI −0.02 to +3.4, 2,396 trades); FV ≥ 5¢ near strike −1.9¢
  (CI −3.3 to −0.6). Still no after-fee taker edge. The far-from-strike FV signal
  is the one to watch on the full sample.
