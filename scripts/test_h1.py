"""Step 4 / H1: does the market's pricing get worse as settlement approaches?

For every snapshot horizon s (seconds to close) score three forecasts of the outcome:
  market   : rebuilt Yes mid (or last trade)
  fv_twap  : TWAP-aware digital fair value (Step 3)
  fv_naive : spot digital fair value
Report log loss / Brier / calibration error, the market-minus-model log loss gap with
a 95% CI from a block bootstrap over days (snapshots within a day are correlated),
and the size of the market's deviation from fair value in cents, split by whether
BTC is near the strike (where our Binance proxy is least reliable) or far from it.
Outputs: data/h1_horizons.csv, figures/h1_pricing_by_horizon.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
EPS = 1e-4
NEAR_USD = 25          # |spot - strike| below this = "near strike" (~3.6x proxy noise)
N_BOOT = 2000
COLORS = {"market": "#257de0", "fv_twap": "#f47230", "fv_naive": "#00b894"}
LABELS = {"market": "Kalshi market", "fv_twap": "TWAP-aware fair value", "fv_naive": "Naive spot fair value"}


def log_loss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    g = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return (g.n * (g.p - g.y).abs()).sum() / g.n.sum()


def day_bootstrap(df, col, rng):
    """95% CI for the mean of `col` per horizon, resampling whole days."""
    sums = df.pivot_table(index="day", columns="s", values=col, aggfunc="sum", fill_value=0)
    cnts = df.pivot_table(index="day", columns="s", values=col, aggfunc="count", fill_value=0)
    w = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=N_BOOT)   # (B, days)
    est = (w @ sums.to_numpy()) / (w @ cnts.to_numpy())
    lo, hi = np.percentile(est, [2.5, 97.5], axis=0)
    return pd.DataFrame({"s": sums.columns, f"{col}_lo": lo, f"{col}_hi": hi})


def main():
    df = pd.read_parquet(DATA / "panel.parquet")
    df = df[(df["s"] > 0) & df["price"].notna() & df["fv_twap"].notna()].copy()
    df["day"] = df["close_time"].dt.floor("D")
    for k in COLORS:
        df[f"ll_{k}"] = log_loss(df[k if k != "market" else "price"], df["y"])
    df["market"] = df["price"]
    df["ll_gap"] = df["ll_market"] - df["ll_fv_twap"]          # > 0: market worse than model
    df["dev_c"] = (df["price"] - df["fv_twap"]).abs() * 100      # cents
    df["near"] = (df["spot"] - df["strike"]).abs() < NEAR_USD

    rows = []
    for s, g in df.groupby("s"):
        y = g["y"].to_numpy()
        r = {"s": s, "n": len(g), "days": g["day"].nunique()}
        for k in COLORS:
            p = g[k].to_numpy()
            r[f"LL {k}"] = g[f"ll_{k}"].mean()
            r[f"Brier {k}"] = ((p - y) ** 2).mean()
            r[f"ECE {k}"] = ece(p, y)
        r["ll_gap"] = g["ll_gap"].mean()
        r["dev_c mean"] = g["dev_c"].mean()
        r["dev_c median"] = g["dev_c"].median()
        r["dev_c median near"] = g.loc[g.near, "dev_c"].median()
        r["dev_c median far"] = g.loc[~g.near, "dev_c"].median()
        r["share near"] = g["near"].mean()
        r["spread_c median"] = g["spread"].median() * 100
        rows.append(r)
    out = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    for col in ["ll_market", "ll_fv_twap", "ll_gap"]:
        out = out.merge(day_bootstrap(df, col, rng), on="s")
    out = out.sort_values("s", ascending=False).reset_index(drop=True)
    out.to_csv(DATA / "h1_horizons.csv", index=False)

    show = out[["s", "n", "LL market", "LL fv_twap", "LL fv_naive", "ll_gap", "ll_gap_lo", "ll_gap_hi",
                "ECE market", "ECE fv_twap", "dev_c median", "dev_c median near", "dev_c median far",
                "spread_c median"]]
    print(f"{df.ticker.nunique():,} markets, {df.day.nunique()} days, {len(df):,} snapshots "
          f"({df.close_time.min():%Y-%m-%d} to {df.close_time.max():%Y-%m-%d})\n")
    print(show.round(4).to_string(index=False))

    # Pooled windows for the write-up
    for name, m in [("final 60s (s<=55)", df.s <= 55), ("60-180s", df.s.between(60, 180)),
                    ("3-14 min", df.s > 180)]:
        g = df[m]
        print(f"\n{name}: LL market {g.ll_market.mean():.4f}  twap {g.ll_fv_twap.mean():.4f}  "
              f"naive {g.ll_fv_naive.mean():.4f}  | median dev {g.dev_c.median():.2f}c "
              f"(near {g[g.near].dev_c.median():.2f}c, far {g[~g.near].dev_c.median():.2f}c)")
    plot(out)


def plot(out):
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    x = out["s"]

    a1.fill_between(x, out["ll_market_lo"], out["ll_market_hi"], color=COLORS["market"], alpha=0.15, lw=0)
    for k in COLORS:
        a1.plot(x, out[f"LL {k}"], color=COLORS[k], lw=2, label=LABELS[k])
    a1.set_ylabel("Log loss vs. outcome (lower = better)")
    a1.set_title("Forecast accuracy as settlement approaches", loc="left", color="#191919")

    a2.plot(x, out["dev_c median far"], color="#666666", lw=2, label=f"BTC > ${NEAR_USD} from strike")
    a2.plot(x, out["dev_c median near"], color=COLORS["market"], lw=2, label=f"BTC within ${NEAR_USD} of strike")
    a2.set_ylabel("Median |market − TWAP fair value| (cents)")
    a2.set_title("Market deviation from fair value", loc="left", color="#191919")

    for a in (a1, a2):
        a.set_xscale("log")
        a.invert_xaxis()
        a.set_xticks([840, 300, 120, 60, 30, 10, 5])
        a.set_xticklabels(["14m", "5m", "2m", "60s", "30s", "10s", "5s"])
        a.axvline(60, color="#bbbbbb", lw=1, ls="--")
        a.set_xlabel("Time to close")
        a.grid(axis="y", color="#eeeeee")
        a.legend(frameon=False)
    a1.text(58, a1.get_ylim()[1] * 0.97, "settlement averaging window →", color="#666666", fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(FIG / "h1_pricing_by_horizon.png", dpi=150)
    print(f"\nchart -> {FIG / 'h1_pricing_by_horizon.png'}")


if __name__ == "__main__":
    main()
