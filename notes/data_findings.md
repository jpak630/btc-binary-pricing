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
