"""Check the trade-based bid/ask rebuild against Kalshi's own 1-minute quote candles.

Kalshi only serves candles for recent (non-historical) markets. For each downloaded
recent market, compare the candle's closing Yes bid/ask at each minute mark with
our rebuild from the trade snapshot taken at that same moment.
Usage: python scripts/validate_quotes.py [max_markets]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from kbtc.kalshi import SERIES, Kalshi
from kbtc.quotes import add_mid, quote_at
from kbtc.reference import unix_s

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
client = Kalshi(rate=1)   # stay gentle: the trade download shares the rate limit


def main(max_markets: int = 300):
    m = pd.read_parquet(RAW / "markets.parquet").set_index("ticker")
    files = [p for p in (RAW / "trades").glob("*.parquet") if not m.loc[p.stem, "historical"]]
    files = files[:max_markets]
    rows = []
    for p in files:
        tr = pd.read_parquet(p)
        close = m.loc[p.stem, "close_time"]
        c = client.get(f"/series/{SERIES}/markets/{p.stem}/candlesticks",
                       start_ts=int(unix_s(pd.Series([m.loc[p.stem, 'open_time']]))[0]),
                       end_ts=int(unix_s(pd.Series([close]))[0]), period_interval=1)["candlesticks"]
        for cd in c:
            t = pd.Timestamp(cd["end_period_ts"], unit="s", tz="UTC")
            s = int((close - t).total_seconds())
            snap = tr[tr["snap_s"] == s]
            if snap.empty or cd["yes_bid"].get("close_dollars") is None:
                continue
            q = quote_at(snap, t)
            rows.append({"ticker": p.stem, "s": s, **q,
                         "true_bid": float(cd["yes_bid"]["close_dollars"]),
                         "true_ask": float(cd["yes_ask"]["close_dollars"])})
    df = add_mid(pd.DataFrame(rows))
    df["true_mid"] = (df["true_bid"] + df["true_ask"]) / 2
    # Quotes pinned at 0/1 (outcome decided) are trivially right; judge the live ones.
    live = df[(df["true_mid"] > 0.05) & (df["true_mid"] < 0.95)]
    print(f"{df.ticker.nunique()} markets, {len(df)} minute marks, {len(live)} with a live quote (5-95c)")
    for name, d in (("all", df), ("live", live)):
        err = (d["mid"] - d["true_mid"]).abs() * 100
        last_err = (d["last"] - d["true_mid"]).abs() * 100
        print(f"[{name}] rebuilt mid error: median {err.median():.2f}c, mean {err.mean():.2f}c, "
              f"90th pct {err.quantile(.9):.2f}c | last-trade error: mean {last_err.mean():.2f}c")
        print(f"[{name}] within 1c: {(err <= 1).mean():.1%}; true spread mean "
              f"{((d.true_ask - d.true_bid) * 100).mean():.2f}c; rebuilt mid missing {d.mid.isna().mean():.1%}")
    df.to_parquet(RAW.parent / "quote_validation.parquet", index=False)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
