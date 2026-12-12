"""Build the analysis dataset: one row per (market, snapshot time).

Each row has what was knowable at that moment:
  market side : rebuilt Yes bid/ask/mid, last trade, quote ages, recent order flow
  BTC side    : corrected spot price, the running settlement TWAP (inside the final minute)
  contract    : strike, seconds to close, outcome (the label, used only for scoring)
Output: data/panel.parquet. Re-run as more trade files arrive.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from kbtc.fairvalue import VOL_HALFLIFE_S, fv_naive, fv_twap, realized_vol
from kbtc.quotes import add_mid, quote_at
from kbtc.reference import SpotSeries, anchors, bad_metadata, basis_known_at, unix_s

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"


def market_rows(path: Path, mk) -> list[dict]:
    tr = pd.read_parquet(path)
    rows = []
    for s, snap in tr.groupby("snap_s"):
        t = mk.close_time - pd.Timedelta(seconds=int(s))
        rows.append({"ticker": mk.ticker, "close_time": mk.close_time, "s": int(s),
                     **quote_at(snap, t)})
    return rows


def main():
    markets = pd.read_parquet(RAW / "markets.parquet").dropna(subset=["strike", "settle_value"])
    spot = SpotSeries.load(RAW / "binance")
    covered = spot.covers(unix_s(markets["open_time"])) & spot.covers(unix_s(markets["close_time"]))
    markets = markets[covered]                     # Binance files lag by a day
    markets = markets[~bad_metadata(markets, spot)].set_index("ticker", drop=False)
    anc = anchors(markets, spot)

    rows = []
    files = [p for p in sorted((RAW / "trades").glob("*.parquet")) if p.stem in markets.index]
    for i, p in enumerate(files, 1):
        rows += market_rows(p, markets.loc[p.stem])
        if i % 500 == 0:
            print(f"{i}/{len(files)} markets", flush=True)
    df = add_mid(pd.DataFrame(rows))

    # Market price: rebuilt mid when both sides exist and aren't crossed, else last trade.
    use_mid = df["mid"].notna() & ~df["crossed"]
    df["price"] = np.where(use_mid, df["mid"], df["last"])
    df["price_src"] = np.where(use_mid, "mid", "last")

    # Contract info and label
    mk = markets.loc[df["ticker"]]
    df["strike"] = mk["strike"].to_numpy()
    df["settle_value"] = mk["settle_value"].to_numpy()
    df["y"] = (mk["result"].to_numpy() == "yes").astype(int)

    # BTC side, using only the basis known at time t
    close_s = unix_s(df["close_time"]).to_numpy()
    t_s = close_s - df["s"].to_numpy()
    df["basis"] = basis_known_at(anc, t_s)
    df["spot"] = spot.at(t_s) - df["basis"]
    inside = df["s"].to_numpy() < 60                       # settlement minute has started
    twap = np.full(len(df), np.nan)
    twap[inside] = spot.mean(close_s[inside] - 60, t_s[inside]) - df["basis"].to_numpy()[inside]
    twap[inside & (df["s"].to_numpy() == 60)] = np.nan       # no seconds elapsed yet
    df["twap_so_far"] = twap
    df["elapsed_in_window"] = np.clip(60 - df["s"], 0, 60)

    # Fair values (Step 3): volatility known at t, naive spot digital vs TWAP-aware digital
    vol = realized_vol(spot.price, VOL_HALFLIFE_S)
    df["sigma"] = vol[t_s - spot.t0 - 1]
    df["fv_naive"] = fv_naive(df["spot"], df["strike"], df["s"], df["sigma"])
    df["fv_twap"] = fv_twap(df["spot"], df["strike"], df["s"], df["sigma"], A=df["twap_so_far"])

    df = df.sort_values(["close_time", "s"], ascending=[True, False]).reset_index(drop=True)
    df.to_parquet(DATA / "panel.parquet", index=False)
    print(f"{df.ticker.nunique():,} markets, {len(df):,} rows -> data/panel.parquet")
    print(df["price_src"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
