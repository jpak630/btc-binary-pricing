"""How well does corrected Binance reproduce Kalshi's official settlement values?

For each market, predict the official closing 60 s BRTI average from Binance,
using only the basis known at the market's open, and check:
  * dollar error vs the official settlement value
  * whether the proxy gives the same Yes/No result as Kalshi
"""
from pathlib import Path

import numpy as np
import pandas as pd

from kbtc.reference import SpotSeries, anchors, bad_metadata, basis_known_at, unix_s

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    m = pd.read_parquet(RAW / "markets.parquet").dropna(subset=["strike", "settle_value"])
    spot = SpotSeries.load(RAW / "binance")
    a = anchors(m, spot)

    m["open_s"] = unix_s(m["open_time"])
    m["close_s"] = unix_s(m["close_time"])
    m = m[spot.covers(m["close_s"]) & spot.covers(m["open_s"])].copy()
    bad = bad_metadata(m, spot)
    print(f"excluded {bad.sum()} markets with corrupt official values")
    m = m[~bad]

    m["raw"] = spot.mean(m["close_s"] - 60, m["close_s"])
    basis = basis_known_at(a, m["open_s"])          # known when the market opens
    m["pred"] = m["raw"] - basis
    m = m.dropna(subset=["pred"])
    err = m["pred"] - m["settle_value"]

    m["pred_yes"] = m["pred"] >= m["strike"]
    agree = (m["pred_yes"] == (m["result"] == "yes"))
    gap = (m["settle_value"] - m["strike"]).abs()

    raw_err = m["raw"] - m["settle_value"]
    print(f"markets: {len(m):,}")
    print(f"uncorrected error: mean ${raw_err.mean():+.2f}, MAE ${raw_err.abs().mean():.2f}")
    print(f"corrected error: mean ${err.mean():+.2f}, MAE ${err.abs().mean():.2f}, "
          f"median abs ${err.abs().median():.2f}, 99th pct ${err.abs().quantile(.99):.2f}")
    print(f"same Yes/No as Kalshi: {agree.mean():.2%}  ({(~agree).sum()} disagreements)")
    for g in (10, 25, 50):
        close_calls = gap < g
        print(f"  markets settling within ${g} of strike: {close_calls.mean():.1%} of all; "
              f"agreement among them {agree[close_calls].mean():.1%}")
    by_month = m.assign(err=err.abs(), agree=agree).groupby(m["close_time"].dt.strftime("%Y-%m"))
    print(by_month[["err", "agree"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
