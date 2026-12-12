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
