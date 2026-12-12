"""Thin client for Kalshi's public market-data API (no auth needed).

Kalshi splits data at a cutoff date: older settled markets and trades live
under /historical/..., newer ones under the regular endpoints.
"""
from __future__ import annotations

import threading
import time

import requests

BASE = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = "KXBTC15M"


class RateLimiter:
    """Allow at most `rate` requests per second across threads."""

    def __init__(self, rate: float):
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            wait = self.next_time - now
            self.next_time = max(now, self.next_time) + self.interval
        if wait > 0:
            time.sleep(wait)


class Kalshi:
    def __init__(self, rate: float = 10.0):
        self.session = requests.Session()
        self.limiter = RateLimiter(rate)

    def get(self, path: str, **params) -> dict:
        for attempt in range(12):
            self.limiter.wait()
            try:
                r = self.session.get(BASE + path, params=params, timeout=60)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(2 ** attempt, 30))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"giving up on {path} {params}")

    def paginate(self, path: str, key: str, **params):
        cursor = None
        while True:
            d = self.get(path, **params, **({"cursor": cursor} if cursor else {}))
            yield from d[key]
            cursor = d.get("cursor")
            if not cursor or not d[key]:
                return

    def cutoff_ts(self) -> str:
        """Settled markets / trades before this time are only in /historical."""
        return self.get("/historical/cutoff")["trades_created_ts"]

    def settled_markets(self):
        yield from self.paginate("/historical/markets", "markets", series_ticker=SERIES, limit=1000)
        yield from self.paginate("/markets", "markets", series_ticker=SERIES, status="settled", limit=1000)

    def trades(self, ticker: str, historical: bool, min_ts: int | None = None,
               max_ts: int | None = None, limit: int = 1000):
        """All trades in [min_ts, max_ts], newest first."""
        path = "/historical/trades" if historical else "/markets/trades"
        params = {"ticker": ticker, "limit": limit}
        if min_ts is not None:
            params["min_ts"] = min_ts
        if max_ts is not None:
            params["max_ts"] = max_ts
        yield from self.paginate(path, "trades", **params)
