"""Reference BTC price: Binance BTCUSDT 1 s data, corrected to CF Benchmarks BRTI.

Kalshi settles on BRTI, which isn't freely available second by second. Binance BTCUSDT
tracks it closely but trades at a premium (USDT vs USD), about +$30 in Dec 2026.

Every market publishes two official 60 s BRTI averages: the strike (minute before
open) and the settlement value (minute before close). So there is an exact anchor
every 15 minutes. The basis (Binance avg - official avg) is estimated from anchors
that are already known at the time, never from future ones.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def unix_s(ts: pd.Series) -> pd.Series:
    """Datetime -> integer Unix seconds, whatever the stored unit (pandas 3 uses µs)."""
    return (ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)


class SpotSeries:
    """1-second Binance closes in a flat array indexed by Unix second for fast lookups."""

    @classmethod
    def load(cls, binance_dir: Path) -> "SpotSeries":
        parts = [pd.read_parquet(p, columns=["ts", "close"]) for p in sorted(binance_dir.glob("*.parquet"))]
        return cls(pd.concat(parts))

    def __init__(self, df: pd.DataFrame):
        """`df` has columns ts (bar open time) and close."""
        secs = unix_s(df["ts"]).to_numpy()
        self.t0 = int(secs.min())
        self.price = np.full(int(secs.max()) - self.t0 + 1, np.nan)
        self.price[secs - self.t0] = df["close"].to_numpy()
        # forward-fill the (rare) missing seconds
        idx = np.where(np.isnan(self.price), 0, np.arange(len(self.price)))
        np.maximum.accumulate(idx, out=idx)
        self.price = self.price[idx]
        self.csum = np.concatenate([[0.0], np.cumsum(self.price)])

    def _i(self, t):
        return np.asarray(t, dtype=np.int64) - self.t0

    def at(self, t):
        """Price known at Unix second t: the close of the 1 s bar [t-1, t)."""
        return self.price[self._i(t) - 1]

    def mean(self, start, end):
        """Average of the 1 s bars covering [start, end)."""
        i, j = self._i(start), self._i(end)
        return (self.csum[j] - self.csum[i]) / (j - i)

    def covers(self, t) -> np.ndarray:
        i = self._i(t)
        return (i > 60) & (i < len(self.price))


def anchors(markets: pd.DataFrame, spot: SpotSeries) -> pd.DataFrame:
    """Official 60 s BRTI averages vs the Binance average over the same minute.

    Each row is one anchor: `t` is the end of the averaging minute (when it becomes known).
    """
    opens = markets[["open_time", "strike"]].rename(columns={"open_time": "t", "strike": "official"})
    closes = markets[["close_time", "settle_value"]].rename(columns={"close_time": "t", "settle_value": "official"})
    a = pd.concat([opens, closes]).dropna().drop_duplicates("t").sort_values("t")
    a["t_s"] = unix_s(a["t"])
    a = a[spot.covers(a["t_s"])]
    a["proxy"] = spot.mean(a["t_s"] - 60, a["t_s"])
    a["basis"] = a["proxy"] - a["official"]
    # Kalshi's metadata has a few corrupted values (e.g. 7.24 for $72,437 on 2026-04-13).
    # Real basis moves stay well under 1% (largest seen: ~$300 during USDT stress on 2026-10-30).
    a = a[(a["basis"] / a["official"]).abs() < 0.01]
    return a.reset_index(drop=True)


def bad_metadata(markets: pd.DataFrame, spot: SpotSeries) -> pd.Series:
    """Markets whose official strike or settlement value is >1% away from spot (corrupt data)."""
    o, c = unix_s(markets["open_time"]), unix_s(markets["close_time"])
    ok = spot.covers(o) & spot.covers(c)
    bad = pd.Series(False, index=markets.index)
    po = spot.mean(o[ok] - 60, o[ok])
    pc = spot.mean(c[ok] - 60, c[ok])
    bad[ok] = ((markets.loc[ok, "strike"] / po - 1).abs() > 0.01) | \
              ((markets.loc[ok, "settle_value"] / pc - 1).abs() > 0.01)
    return bad


def basis_known_at(anchor_df: pd.DataFrame, t_s, halflife: int = 4) -> np.ndarray:
    """Basis estimate using only anchors that ended at or before t_s.

    Exponentially weighted mean of past anchor bases (half-life in anchors, so 4 ~ 1 hour).
    """
    ew = anchor_df["basis"].ewm(halflife=halflife).mean().to_numpy()
    k = np.searchsorted(anchor_df["t_s"].to_numpy(), np.asarray(t_s), side="right") - 1
    out = np.where(k >= 0, ew[np.clip(k, 0, None)], np.nan)
    return out
