"""Step 5: tail events near settlement that an average log loss would hide.

A. Confidently wrong: when the market prices a side at >= 90c in the final minute, does
   that side lose more often than the price implies?
B. Late jumps: 5-second price moves of >= 20c in the final minute. Split into jumps
   that BTC justifies (fair value moved too) and jumps it doesn't. For each group ask
   whether the jump was informative: did the post-jump price predict the outcome better
   than the pre-jump price, and did the move reverse?
C. Where do unexplained jumps cluster: market volume, hour of day.
Uses data/panel.parquet (Step 4 sample) + market volume from markets.parquet.
Outputs: data/tail_jumps.parquet, figures/tail_calibration.png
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
JUMP = 0.20          # market move over one 5-second step
FV_QUIET = 0.05      # fair value moved less than this -> BTC doesn't explain the jump
FRESH_S = 5          # both quote sides traded within this many seconds
N_BOOT = 2000
rng = np.random.default_rng(0)


def log_loss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_ci(values, days):
    """95% CI for a mean, resampling whole days."""
    g = pd.DataFrame({"v": values, "d": days}).groupby("d")["v"].agg(["sum", "count"])
    if len(g) < 2:
        return np.nan, np.nan
    w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT)
    est = (w @ g["sum"].to_numpy()) / np.maximum(w @ g["count"].to_numpy(), 1)
    return tuple(np.percentile(est, [2.5, 97.5]))


def confident_wrong(df):
    print("\nA. CONFIDENTLY WRONG — final minute (s = 5..55), favourite = side priced >= 90c")
    rows = []
    for src in ["price", "fv_twap"]:
        c = np.maximum(df[src], 1 - df[src])               # favourite's price
        fav_won = np.where(df[src] >= 0.5, df["y"], 1 - df["y"])
        for lo, hi in [(0.90, 0.95), (0.95, 0.98), (0.98, 0.99), (0.99, 1.001)]:
            m = (c >= lo) & (c < hi)
            miss = 1 - fav_won[m]
            lo_ci, hi_ci = boot_ci(miss, df.loc[m, "day"])
            rows.append({"forecast": "market" if src == "price" else "TWAP FV", "fav price": f"{lo:.2f}-{min(hi, 1):.2f}",
                         "n": int(m.sum()), "implied miss %": 100 * (1 - c[m]).mean(),
                         "actual miss %": 100 * miss.mean(), "CI lo": 100 * lo_ci, "CI hi": 100 * hi_ci})
    t = pd.DataFrame(rows)
    print(t.round(2).to_string(index=False))

    # How close to the strike did the confidently-wrong ones settle?
    c = np.maximum(df["price"], 1 - df["price"])
    fav_won = np.where(df["price"] >= 0.5, df["y"], 1 - df["y"])
    wrong = df[(c >= 0.9) & (fav_won == 0)]
    gap = (wrong["settle_value"] - wrong["strike"]).abs()
    print(f"\nmarket favourites >= 90c that lost: {len(wrong)} snapshots in {wrong.ticker.nunique()} markets; "
          f"|settle - strike| median ${gap.median():.2f}, 90th pct ${gap.quantile(.9):.2f}")
    return t


def jumps(df, markets):
    d = df.sort_values(["ticker", "s"], ascending=[True, False]).copy()
    g = d.groupby("ticker")
    for col in ["price", "fv_twap", "s", "fresh"]:
        d[f"prev_{col}"] = g[col].shift(1)
    d["next_price"] = g["price"].shift(-1)                       # 5 s later
    d["next2_price"] = g["price"].shift(-2)                      # 10 s later
    ok = (d["prev_s"] == d["s"] + 5) & d["fresh"] & d["prev_fresh"].astype(bool)
    d = d[ok & d["s"].between(5, 55)].copy()
    d["d_mkt"] = d["price"] - d["prev_price"]
    d["d_fv"] = d["fv_twap"] - d["prev_fv_twap"]
    j = d[d["d_mkt"].abs() >= JUMP].copy()
    j["explained"] = (np.sign(j["d_fv"]) == np.sign(j["d_mkt"])) & (j["d_fv"].abs() >= FV_QUIET)
    j["unexplained"] = j["d_fv"].abs() < FV_QUIET
    j["kind"] = np.select([j.explained, j.unexplained], ["BTC-justified", "unexplained"], "partial/other")
    up = np.sign(j["d_mkt"])
    j["went_jump_way"] = np.where(up > 0, j["y"], 1 - j["y"])     # outcome agreed with jump direction
    j["ll_pre"] = log_loss(j["prev_price"], j["y"])
    j["ll_post"] = log_loss(j["price"], j["y"])
    # reversal: 10 s later price gave back more than half the jump
    j["reversed"] = ((j["next2_price"] - j["price"]) * -up >= 0.5 * j["d_mkt"].abs()).where(j["next2_price"].notna())
    j = j.merge(markets[["ticker", "volume"]], on="ticker", how="left")

    print(f"\nB. LATE JUMPS — >= {JUMP*100:.0f}c in 5 s, final minute, fresh quotes both ends")
    print(f"pairs examined: {len(d):,} in {d.ticker.nunique():,} markets; jumps: {len(j):,} in {j.ticker.nunique():,} markets")
    rows = []
    for kind, k in j.groupby("kind"):
        lo, hi = boot_ci(k["went_jump_way"], k["day"])
        rows.append({"kind": kind, "n": len(k), "markets": k.ticker.nunique(),
                     "mean |jump| c": 100 * k.d_mkt.abs().mean(), "mean |dFV| c": 100 * k.d_fv.abs().mean(),
                     "post-jump implied % (jump side)": 100 * np.where(k.d_mkt > 0, k.price, 1 - k.price).mean(),
                     "outcome went jump way %": 100 * k.went_jump_way.mean(), "CI lo": 100 * lo, "CI hi": 100 * hi,
                     "LL pre": k.ll_pre.mean(), "LL post": k.ll_post.mean(),
                     "reversed in 10s %": 100 * k.reversed.mean()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return d, j


def clustering(d, j, markets):
    print("\nC. WHERE UNEXPLAINED JUMPS CLUSTER (rate per 1,000 final-minute 5 s steps)")
    d = d.merge(markets[["ticker", "volume"]], on="ticker", how="left")
    d["unexpl"] = d.set_index(["ticker", "s"]).index.isin(j[j.unexplained].set_index(["ticker", "s"]).index)
    d["vol_q"] = pd.qcut(d["volume"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    d["near"] = (d["spot"] - d["strike"]).abs() < 25
    print(d.groupby("vol_q", observed=True).agg(steps=("unexpl", "size"), rate=("unexpl", "mean"),
                                                median_volume=("volume", "median"))
          .assign(rate=lambda x: 1000 * x.rate).round(2).to_string())
    print(d.groupby("near").agg(steps=("unexpl", "size"), rate=("unexpl", "mean"))
          .assign(rate=lambda x: 1000 * x.rate).round(2).to_string())
    d["hour_et"] = d["close_time"].dt.tz_convert("America/New_York").dt.hour
    d["session"] = pd.cut(d["hour_et"], [-1, 8, 16, 23], labels=["00-08 ET", "09-16 ET", "17-23 ET"])
    print(d.groupby("session", observed=True).agg(steps=("unexpl", "size"), rate=("unexpl", "mean"))
          .assign(rate=lambda x: 1000 * x.rate).round(2).to_string())


def plot(df):
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(6, 5))
    bins = np.r_[0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0001]
    for src, color, label in [("price", "#257de0", "Kalshi market"), ("fv_twap", "#f47230", "TWAP-aware fair value")]:
        b = pd.cut(df[src], bins, right=False)
        t = df.groupby(b, observed=True).agg(p=(src, "mean"), y=("y", "mean"), n=("y", "size"))
        ax.plot(t.p, t.y, "o-", color=color, lw=2, ms=6, label=label)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
    ax.set_xlabel("Forecast probability of Yes")
    ax.set_ylabel("Observed frequency of Yes")
    ax.set_title("Calibration in the final minute (s = 5–55)", loc="left")
    ax.legend(frameon=False)
    ax.grid(color="#eeeeee")
    fig.tight_layout()
    fig.savefig(FIG / "tail_calibration.png", dpi=150)


def main():
    df = pd.read_parquet(DATA / "panel.parquet")
    markets = pd.read_parquet(DATA / "raw" / "markets.parquet")
    df = df[df["price"].notna() & df["fv_twap"].notna()].copy()
    df["day"] = df["close_time"].dt.floor("D")
    df["fresh"] = (df["price_src"] == "mid") & (df["bid_age"] <= FRESH_S) & (df["ask_age"] <= FRESH_S)
    fm = df[df["s"].between(5, 55)]
    print(f"{df.ticker.nunique():,} markets; final-minute snapshots: {len(fm):,}")
    confident_wrong(fm)
    d, j = jumps(df, markets)
    clustering(d, j, markets)
    j.to_parquet(DATA / "tail_jumps.parquet", index=False)
    plot(fm)
    print(f"\nchart -> {FIG / 'tail_calibration.png'}")


if __name__ == "__main__":
    main()
