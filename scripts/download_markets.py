"""Download metadata for every settled KXBTC15M market -> data/raw/markets.parquet."""
from pathlib import Path

import pandas as pd

from kbtc.kalshi import Kalshi

OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
KEEP = ["ticker", "event_ticker", "open_time", "close_time", "floor_strike",
        "expiration_value", "result", "volume_fp", "open_interest_fp", "status"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    k = Kalshi()
    cutoff = pd.Timestamp(k.cutoff_ts())
    rows = [{c: m.get(c) for c in KEEP} for m in k.settled_markets()]
    df = pd.DataFrame(rows).drop_duplicates("ticker")
    for c in ("open_time", "close_time"):
        df[c] = pd.to_datetime(df[c], utc=True)
    for c in ("floor_strike", "expiration_value", "volume_fp", "open_interest_fp"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.rename(columns={"floor_strike": "strike", "expiration_value": "settle_value",
                            "volume_fp": "volume", "open_interest_fp": "open_interest"})
    df["historical"] = df["close_time"] < cutoff   # which API serves its trades
    df = df.sort_values("close_time").reset_index(drop=True)
    df.to_parquet(OUT / "markets.parquet", index=False)
    print(f"{len(df)} markets, {df.close_time.min()} -> {df.close_time.max()}")
    print(df.result.value_counts().to_string())


if __name__ == "__main__":
    main()
