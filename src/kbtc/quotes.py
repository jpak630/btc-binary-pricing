"""Rebuild the Yes bid/ask from trades.

Every Kalshi trade records the taker side (who crossed the spread):
  * taker bought Yes  -> paid the Yes ask  -> trade price = ask at that moment
  * taker bought No   -> sold Yes          -> trade price = Yes bid at that moment
So the most recent taker-buy price is our ask, and the most recent taker-sell price
is our bid. In busy markets (tens of trades per second near close) this tracks the
real quote closely; in quiet ones the last print can be stale, so staleness is kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def quote_at(trades: pd.DataFrame, t: pd.Timestamp) -> dict:
    """Quote and order-flow summary from trades at or before time t.

    `trades` should be the snapshot taken for time t (the last N trades before t).
    """
    tr = trades[trades["ts"] <= t]
    out = {"bid": np.nan, "ask": np.nan, "last": np.nan,
           "bid_age": np.nan, "ask_age": np.nan, "last_age": np.nan,
           "n_trades": len(tr), "window_s": np.nan,
           "buy_vol": 0.0, "sell_vol": 0.0}
    if tr.empty:
        return out
    tr = tr.sort_values("ts")
    last = tr.iloc[-1]
    out["last"] = last["yes_price"]
    out["last_age"] = (t - last["ts"]).total_seconds()
    out["window_s"] = (t - tr["ts"].iloc[0]).total_seconds()   # time the trades span

    buys = tr[tr["taker_side"] == "yes"]
    sells = tr[tr["taker_side"] == "no"]
    if not buys.empty:
        out["ask"] = buys["yes_price"].iloc[-1]
        out["ask_age"] = (t - buys["ts"].iloc[-1]).total_seconds()
    if not sells.empty:
        out["bid"] = sells["yes_price"].iloc[-1]
        out["bid_age"] = (t - sells["ts"].iloc[-1]).total_seconds()
    out["buy_vol"] = buys["size"].sum()
    out["sell_vol"] = sells["size"].sum()
    return out


def add_mid(df: pd.DataFrame) -> pd.DataFrame:
    """Mid and spread. If the rebuilt bid > ask (prices moved between the two prints),
    the quote is 'crossed' and the mid is still usable but the spread is not."""
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["spread"] = df["ask"] - df["bid"]
    df["crossed"] = df["spread"] < 0
    return df
