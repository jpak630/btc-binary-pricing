"""Check the TWAP fair-value formula against brute-force simulation of random walks."""
import numpy as np
import pytest

from kbtc.fairvalue import W, fv_naive, fv_twap, realized_vol

RNG = np.random.default_rng(0)
SIGMA = 1e-4            # per-second log vol (~56% annualized)
S0 = 100_000.0


def simulate_twap_prob(S, K, s, A=None, n=100_000):
    """P(final 60 s average >= K) by Monte Carlo, starting at price S with s seconds left."""
    steps = RNG.normal(0, SIGMA * S0, size=(n, s)).cumsum(axis=1) + S
    inside = s < W
    window = steps[:, -min(s, W):] if s else np.full((n, 1), S)
    if not inside:
        return (window.mean(axis=1) >= K).mean()
    e = W - s
    final = (e * A + window.sum(axis=1)) / W
    return (final >= K).mean()


@pytest.mark.parametrize("s, offset", [(600, 50), (300, -100), (120, 20), (60, 30)])
def test_before_window_matches_simulation(s, offset):
    K = S0 - offset
    mc = simulate_twap_prob(S0, K, s)
    assert fv_twap(S0, K, s, SIGMA, sigma_p=0) == pytest.approx(mc, abs=0.01)


@pytest.mark.parametrize("s, A, offset", [(45, S0 + 5, 10), (20, S0 - 8, 0), (5, S0 + 2, 3)])
def test_inside_window_matches_simulation(s, A, offset):
    K = S0 - offset
    mc = simulate_twap_prob(S0, K, s, A=A)
    assert fv_twap(S0, K, s, SIGMA, A=A, sigma_p=0) == pytest.approx(mc, abs=0.01)


def test_twap_is_more_decisive_than_naive_near_close():
    # With 10 s left and price $20 above the strike, the locked-in average makes
    # the TWAP contract much surer than a spot-settled one.
    assert fv_twap(S0, S0 - 20, 10, SIGMA, A=S0, sigma_p=0) > fv_naive(S0, S0 - 20, 10, SIGMA, sigma_p=0)


def test_realized_vol_recovers_true_vol():
    p = S0 * np.exp(np.cumsum(RNG.normal(0, SIGMA, 200_000)))
    est = realized_vol(p, halflife_s=3600)
    assert est[-1] == pytest.approx(SIGMA, rel=0.1)
