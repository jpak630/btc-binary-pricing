"""Step 7: are any of the pricing effects worth money after Kalshi fees?

Execution rules (no flattering assumptions):
  - trade only at the rebuilt ask (buy) or bid (sell), never the mid
  - both quote sides traded within FRESH_S seconds (no stale prices)
  - Kalshi taker fee: ceil_to_cent(0.07 * contracts * P * (1 - P)) per order, shown for
    order sizes of 1, 10 and 100 contracts (rounding makes small orders expensive)
  - one trade per market (the first snapshot that triggers), so trades don't overlap
P&L is in cents per contract; CIs are a block bootstrap over days.

Strategies:
  A. Buy the favourite at >= 95/98/99c in the final minute (Step 5's favourite effect).
     Holdout: markets downloaded after Step 5 was run, never looked at before.
  B. Fade unexplained final-minute jumps (Step 5): trade against the jump.
  C. Trade the TWAP fair value against the market when they disagree by > X cents.
Output: data/economics.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import tails  # noqa: E402  (reuse Step 5's jump detection)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FRESH_S = 5
FEE_RATE = 0.07
ORDER_SIZES = [1, 10, 100]
STEP5_CUTOFF = pd.Timestamp("2026-12-12T23:39:43Z")   # commit time of Step 4/5 sample
N_BOOT = 2000


def fee_per_contract(p, q):
    """Kalshi taker fee per contract for an order of q contracts at price p (dollars)."""
    return np.ceil(FEE_RATE * q * p * (1 - p) * 100 - 1e-9) / 100 / q


def boot_ci(v, days):
    g = pd.DataFrame({"v": v, "d": days}).groupby("d")["v"].agg(["sum", "count"])
    if len(g) < 2:
        return np.nan, np.nan
    w = np.random.default_rng(0).multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT)
    est = (w @ g["sum"].to_numpy()) / (w @ g["count"].to_numpy())
    return tuple(np.percentile(est, [2.5, 97.5]))


def summarize(trades, label):
    """trades: one row per trade with columns pay (0/1), cost (price paid), day, size_avail."""
    rows = []
    for q in ORDER_SIZES:
        pnl = 100 * (trades["pay"] - trades["cost"] - fee_per_contract(trades["cost"], q))
        lo, hi = boot_ci(pnl.to_numpy(), trades["day"].to_numpy())
        rows.append({"strategy": label, "order size": q, "trades": len(trades), "days": trades["day"].nunique(),
                     "win %": 100 * trades["pay"].mean(), "avg cost c": 100 * trades["cost"].mean(),
                     "gross c/contract": 100 * (trades["pay"] - trades["cost"]).mean(),
                     "net c/contract": pnl.mean(), "CI lo": lo, "CI hi": hi,
                     "median contracts traded at that side (60s)": trades["size_avail"].median()})
    return rows


def buy_side(df, side_yes):
    """Cost and payoff of buying Yes (at ask) or No (at 1 - Yes bid)."""
    cost = np.where(side_yes, df["ask"], 1 - df["bid"])
    pay = np.where(side_yes, df["y"], 1 - df["y"])
    # taker buys of Yes lift the Yes ask (buy_vol); taker buys of No hit the Yes bid (sell_vol)
    avail = np.where(side_yes, df["buy_vol"], df["sell_vol"])
    return cost, pay, avail


def strategy_a(df):
    rows = []
    fm = df[df["s"].between(5, 55) & df["fresh"]].sort_values(["ticker", "s"], ascending=[True, False])
    yes_fav = fm["price"] >= 0.5
    cost, pay, avail = buy_side(fm, yes_fav)
    fm = fm.assign(cost=cost, pay=pay, size_avail=avail)
    for thr in [0.95, 0.98, 0.99]:
        t = fm[(fm["cost"] >= thr) & (fm["cost"] < 1)].groupby("ticker").head(1)
        for sample, m in [("discovery (Step 5 markets)", ~t["holdout"]), ("holdout (new markets)", t["holdout"])]:
            rows += summarize(t[m], f"A: buy favourite at ask >= {thr:.2f} | {sample}")
    return rows


def strategy_b(df, markets):
    d, j = tails.jumps(df, markets)
    j = j[j["unexplained"]].sort_values(["ticker", "s"], ascending=[True, False]).groupby("ticker").head(1)
    # jump up -> buy No at (1 - Yes bid); jump down -> buy Yes at the ask
    up = j["d_mkt"] > 0
    cost, pay, avail = buy_side(j, ~up)
    t = j.assign(cost=cost, pay=pay, size_avail=avail)
    t = t[t["cost"].between(0.01, 0.99)]
    return summarize(t, "B: fade unexplained final-minute jump")


def strategy_c(df):
    rows = []
    x = df[df["fresh"] & (df["s"] >= 5)].sort_values(["ticker", "s"], ascending=[True, False])
    for edge in [0.05, 0.10, 0.20]:
        buy_yes = x["fv_twap"] - x["ask"] >= edge
        buy_no = x["bid"] - x["fv_twap"] >= edge
        sig = x[buy_yes | buy_no].copy()
        cost, pay, avail = buy_side(sig, (sig["fv_twap"] - sig["ask"]) >= edge)
        sig = sig.assign(cost=cost, pay=pay, size_avail=avail).groupby("ticker").head(1)
        for name, m in [("BTC > $25 from strike", ~sig["near"]), ("BTC within $25", sig["near"])]:
            rows += summarize(sig[m], f"C: trade FV vs market, edge >= {edge*100:.0f}c | {name}")
    return rows


def main():
    df = pd.read_parquet(DATA / "panel.parquet")
    markets = pd.read_parquet(DATA / "raw" / "markets.parquet")
    df = df[df["price"].notna() & df["bid"].notna() & df["ask"].notna() & ~df["crossed"]].copy()
    df["day"] = df["close_time"].dt.floor("D")
    df["fresh"] = (df["bid_age"] <= FRESH_S) & (df["ask_age"] <= FRESH_S)
    df["near"] = (df["spot"] - df["strike"]).abs() < 25
    mtime = {p.stem: pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC")
             for p in (DATA / "raw" / "trades").glob("*.parquet")}
    df["holdout"] = df["ticker"].map(mtime) > STEP5_CUTOFF
    print(f"{df.ticker.nunique():,} markets ({df.loc[df.holdout, 'ticker'].nunique():,} holdout, never "
          f"analysed before)\n")

    rows = strategy_a(df) + strategy_b(df, markets) + strategy_c(df)
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "economics.csv", index=False)
    pd.set_option("display.width", 250)
    for strat, g in out.groupby("strategy", sort=False):
        print(strat)
        print(g.drop(columns="strategy").round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
