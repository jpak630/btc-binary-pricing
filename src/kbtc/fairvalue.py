"""Fair value of a Kalshi 15-minute BTC contract.

Payoff: $1 if the settlement TWAP (average of 60 one-second BRTI prints before close)
is >= the strike K. Over a few minutes, BTC is close to a driftless random walk in
dollar terms, with dollar volatility sig = sigma * S per sqrt(second).

Naive (ignores the averaging):   P = Phi( (S - K) / (sig * sqrt(s)) )

TWAP-aware, with s = seconds to close and W = 60 one-second prints:
  * before the window (s >= W), tau0 = s - W:
        final average has mean S and variance sig^2 * (tau0 + (W+1)(2W+1)/(6W))
        (continuous-time limit: tau0 + W/3 -- the average of a random walk over a
        window varies only ~1/3 as much as its endpoint)
  * inside the window, e = W - s prints already observed with average A:
        final = (e*A + sum of the s remaining prints) / W
        mean = (e*A + s*S) / W,  variance = sig^2 * s(s+1)(2s+1) / (6 W^2)
        (continuous limit s^3 / (3 W^2): uncertainty collapses like s^1.5)
The discrete sums are exact for one print per second; the continuous versions
understate variance by ~8% with 20 s left (caught by the Monte Carlo test).
Both add the reference-price noise sigma_p^2 (our Binance->BRTI proxy isn't exact).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr  # standard normal CDF, vectorized

W = 60

# Chosen in scripts/calibrate_fairvalue.py on markets before 2026-06-01 (training period).
VOL_HALFLIFE_S = 300     # best of 60..7200 s by training log loss
SIGMA_PROXY = 6.92       # std of proxy-vs-official settlement error, training period


def realized_vol(price: np.ndarray, halflife_s: int, step: int = 5) -> np.ndarray:
    """Per-second log volatility known at each second, from `step`-second returns.

    price[i] is the price at second i. Output[i] uses only returns ending at or before i.
    Sampling every 5 s rather than 1 s avoids most bid-ask bounce in the 1 s data.
    """
    p = price[::step]
    r2 = np.diff(np.log(p), prepend=np.log(p[0])) ** 2
    var_step = pd.Series(r2).ewm(halflife=halflife_s / step, adjust=False).mean().to_numpy()
    sig = np.sqrt(var_step / step)
    return np.repeat(sig, step)[: len(price)]   # second i -> latest completed 5 s return


def _phi(mean_minus_k, var):
    return ndtr(mean_minus_k / np.sqrt(var))


def fv_naive(S, K, s, sigma, sigma_p=SIGMA_PROXY):
    sig = np.asarray(sigma) * np.asarray(S)
    var = sig**2 * np.maximum(s, 1e-9) + sigma_p**2
    return _phi(np.asarray(S) - K, var)


def fv_twap(S, K, s, sigma, A=None, sigma_p=SIGMA_PROXY):
    """TWAP-aware probability that the settlement average >= K.

    A: running average over the elapsed part of the window (ignored when s >= W).
    """
    S, K, s, sigma = (np.asarray(x, dtype=float) for x in (S, K, s, sigma))
    sig = sigma * S
    before = s >= W
    A = S if A is None else np.where(before, S, np.asarray(A, dtype=float))
    A = np.where(np.isnan(A), S, A)
    e = np.where(before, 0.0, W - s)
    mean = np.where(before, S, (e * A + s * S) / W)
    var_before = sig**2 * (s - W + (W + 1) * (2 * W + 1) / (6 * W))
    var_inside = sig**2 * s * (s + 1) * (2 * s + 1) / (6 * W**2)
    var = np.where(before, var_before, var_inside) + sigma_p**2 + 1e-12
    return _phi(mean - K, var)
