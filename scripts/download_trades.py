"""Download Kalshi trades for KXBTC15M markets -> data/raw/trades/<ticker>.parquet.

Full tapes are too big (a busy market has ~65k trades, ~16k in the final 2 minutes),
so per market we take snapshots: at each snapshot time t, the last SNAP_LIMIT trades
in (t-60s, t]. That gives the market price at t plus the recent order flow.
  * every 60 s from 14 min to 3 min before close
  * every 15 s from 2 min to 1 min before close
  * every 5 s over the final minute (the TWAP settlement window)
Snapshots overlap, so deduplicate on trade_id when loading.

Kalshi's public API allows ~5 requests/s, so the full year (~34k markets) takes ~2 days.
Markets are processed in a fixed random order: whenever the job stops, the markets
done so far are an unbiased random sample of the year. Resumable: finished markets
are skipped.
Usage: python scripts/download_trades.py [max_markets]
"""
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from kbtc.kalshi import Kalshi

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT = ROOT / "trades"
SNAP_SECONDS = (list(range(840, 179, -60))      # 14 min .. 3 min
                + list(range(120, 60, -15))     # 2 min .. 75 s
                + list(range(60, -1, -5)))      # final minute
SNAP_LIMIT = 100

client = Kalshi(rate=5)


def market_trades(row) -> pd.DataFrame:
    close = int(row.close_time.timestamp())
    rows = []

    path = "/historical/trades" if row.historical else "/markets/trades"
    for s in SNAP_SECONDS:
        t = close - s
        page = client.get(path, ticker=row.ticker, min_ts=t - 60, max_ts=t, limit=SNAP_LIMIT)
        for tr in page["trades"]:
            rows.append({"trade_id": tr["trade_id"], "ts": tr["created_time"],
                         "yes_price": float(tr["yes_price_dollars"]),
                         "size": float(tr["count_fp"]), "taker_side": tr["taker_side"],
                         "snap_s": s})

    df = pd.DataFrame(rows, columns=["trade_id", "ts", "yes_price", "size", "taker_side", "snap_s"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    df.insert(0, "ticker", row.ticker)
    return df


def save(row):
    df = market_trades(row)
    tmp = OUT / f"{row.ticker}.parquet.tmp"
    df.to_parquet(tmp, index=False)
    tmp.replace(OUT / f"{row.ticker}.parquet")   # atomic: no half-written files
    return len(df)


def main(max_markets: int | None = None):
    OUT.mkdir(parents=True, exist_ok=True)
    markets = pd.read_parquet(ROOT / "markets.parquet").sample(frac=1, random_state=0)
    done = {p.stem for p in OUT.glob("*.parquet")}
    todo = [r for r in markets.itertuples() if r.ticker not in done]
    if max_markets:
        todo = todo[:max_markets]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(save, r): r.ticker for r in todo}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                f.result()
            except Exception as e:  # keep going; the market is retried on the next run
                print(f"FAILED {futures[f]}: {e}", flush=True)
            if i % 100 == 0:
                print(f"{i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
