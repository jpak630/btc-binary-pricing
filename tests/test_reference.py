import numpy as np
import pandas as pd

from kbtc.reference import SpotSeries, basis_known_at, unix_s


def series(prices, start="2026-12-01 00:00:00"):
    ts = pd.date_range(start, periods=len(prices), freq="s", tz="UTC")
    return SpotSeries(pd.DataFrame({"ts": ts, "close": prices})), int(unix_s(pd.Series(ts[:1]))[0])


def test_unix_seconds_independent_of_unit():
    t = pd.Series(pd.to_datetime(["2026-12-12 20:30:00"], utc=True))
    assert unix_s(t)[0] == unix_s(t.astype("datetime64[ns, UTC]"))[0] == 1797107400


def test_at_uses_only_completed_bars():
    s, t0 = series([100.0, 101.0, 102.0])
    assert s.at(t0 + 1) == 100.0   # bar [t0, t0+1) has closed
    assert s.at(t0 + 2) == 101.0


def test_mean_is_twap_of_window():
    s, t0 = series(np.arange(120, dtype=float))
    assert s.mean(t0 + 60, t0 + 120) == np.mean(np.arange(60, 120))


def test_basis_has_no_lookahead():
    anc = pd.DataFrame({"t_s": [100, 200, 300], "basis": [10.0, 10.0, 50.0]})
    b = basis_known_at(anc, [99, 150, 299, 300])
    assert np.isnan(b[0])               # nothing known yet
    assert b[1] == b[2] == 10.0         # the jump at 300 isn't visible before 300
    assert b[3] > 10.0
