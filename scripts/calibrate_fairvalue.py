"""Calibrate and score the fair-value models on every market (needs BTC data only).

Training period (close < 2026-06-01): estimate the proxy noise sigma_p and pick the
volatility half-life. Test period (after): report log loss, Brier and calibration
for the naive (spot) and TWAP-aware models at each horizon.
Output: data/fv_horizons.parquet (one row per market x horizon) + printed tables.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from kbtc.fairvalue import fv_naive, fv_twap, realized_vol
from kbtc.reference import SpotSeries, anchors, bad_metadata, basis_known_at, unix_s

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
SPLIT = pd.Timestamp("2026-06-01", tz="UTC")
HORIZONS = [840, 600, 300, 180, 120, 90, 60, 45, 30, 20, 15, 10, 5, 2]
HALFLIVES = [60, 120, 180, 300, 600, 1800, 7200]
EPS = 1e-4


def log_loss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(p, y, bins=10):
    """Expected calibration error: average |predicted - observed| across probability bins."""
    b = np.minimum((p * bins).astype(int), bins - 1)
    df = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return (df.n * (df.p - df.y).abs()).sum() / df.n.sum()


def main():
    m = pd.read_parquet(RAW / "markets.parquet").dropna(subset=["strike", "settle_value"])
    spot = SpotSeries.load(RAW / "binance")
    m = m[spot.covers(unix_s(m["open_time"])) & spot.covers(unix_s(m["close_time"]))]
    m = m[~bad_metadata(m, spot)].reset_index(drop=True)
    anc = anchors(m, spot)
    close_s = unix_s(m["close_time"]).to_numpy()
    open_s = unix_s(m["open_time"]).to_numpy()
    y = (m["result"] == "yes").astype(int).to_numpy()
    train = (m["close_time"] < SPLIT).to_numpy()

    # Proxy noise: error of our predicted settlement TWAP vs the official one (training period)
    pred_settle = spot.mean(close_s - 60, close_s) - basis_known_at(anc, open_s)
    err = pred_settle - m["settle_value"].to_numpy()
    sigma_p = float(np.nanstd(err[train]))
    print(f"proxy noise sigma_p (train): ${sigma_p:.2f}")

    # One row per market x horizon, using only information available at t = close - s
    rows = []
    for s in HORIZONS:
        t = close_s - s
        basis = basis_known_at(anc, t)
        S = spot.at(t) - basis
        A = np.where(s < 60, spot.mean(close_s - 60, np.maximum(t, close_s - 59)) - basis, np.nan)
        rows.append(pd.DataFrame({"ticker": m["ticker"], "close_time": m["close_time"], "s": s,
                                  "S": S, "K": m["strike"].to_numpy(), "A": A, "y": y,
                                  "train": train, "i": t - spot.t0 - 1}))
    h = pd.concat(rows, ignore_index=True).dropna(subset=["S"])

    # Pick the volatility half-life by training-period log loss of the TWAP model
    vols, scores = {}, {}
    for hl in HALFLIVES:
        vols[hl] = realized_vol(spot.price, hl)
        sig = vols[hl][h["i"].to_numpy()]
        p = fv_twap(h["S"], h["K"], h["s"], sig, A=h["A"], sigma_p=sigma_p)
        scores[hl] = log_loss(p[h["train"]], h["y"][h["train"]]).mean()
    best = min(scores, key=scores.get)
    print("train log loss by vol half-life:", {k: round(v, 4) for k, v in scores.items()}, "-> best", best)

    sig = vols[best][h["i"].to_numpy()]
    h["sigma"] = sig
    h["fv_naive"] = fv_naive(h["S"], h["K"], h["s"], sig, sigma_p=sigma_p)
    h["fv_twap"] = fv_twap(h["S"], h["K"], h["s"], sig, A=h["A"], sigma_p=sigma_p)
    h.drop(columns="i").to_parquet(DATA / "fv_horizons.parquet", index=False)

    test = h[~h["train"]]
    out = []
    for s, g in test.groupby("s", sort=False):
        out.append({"s": s, "n": len(g),
                    "LL naive": log_loss(g.fv_naive, g.y).mean(), "LL twap": log_loss(g.fv_twap, g.y).mean(),
                    "Brier naive": ((g.fv_naive - g.y) ** 2).mean(), "Brier twap": ((g.fv_twap - g.y) ** 2).mean(),
                    "ECE naive": ece(g.fv_naive.to_numpy(), g.y.to_numpy()),
                    "ECE twap": ece(g.fv_twap.to_numpy(), g.y.to_numpy())})
    print(f"\nTEST period ({test.ticker.nunique():,} markets), sigma_p=${sigma_p:.2f}, vol half-life {best}s")
    print(pd.DataFrame(out).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
