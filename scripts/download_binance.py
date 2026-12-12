"""Download Binance BTCUSDT 1-second klines -> data/raw/binance/BTCUSDT-1s-YYYY-MM.parquet.

Free bulk archive: https://data.binance.vision. Monthly files for full months,
daily files for the current month. Binance BTCUSDT is a *proxy* for the CF
Benchmarks BRTI that settles Kalshi; we calibrate the gap later.
"""
import io
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

import kbtc  # noqa: F401  (sets up HTTPS certificates)

URL = "https://data.binance.vision/data/spot/{freq}/klines/BTCUSDT/1s/BTCUSDT-1s-{tag}.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "binance"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def fetch(freq: str, tag: str) -> pd.DataFrame | None:
    r = requests.get(URL.format(freq=freq, tag=tag), timeout=300)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLS)
    t = df["open_time"]
    unit = "us" if t.iloc[0] > 10**14 else "ms"     # Binance switched to microseconds in 2025
    df["ts"] = pd.to_datetime(t, unit=unit, utc=True)
    df = df[["ts", "open", "high", "low", "close", "volume", "trades", "taker_buy_base"]]
    return df


def main(start: str = "2025-12-01"):
    OUT.mkdir(parents=True, exist_ok=True)
    today = date.today()
    m = date.fromisoformat(start).replace(day=1)
    while m <= today:
        nxt = (m + timedelta(days=32)).replace(day=1)
        path = OUT / f"BTCUSDT-1s-{m:%Y-%m}.parquet"
        if path.exists() and nxt <= today:
            m = nxt
            continue
        df = fetch("monthly", f"{m:%Y-%m}")
        if df is None:   # current month: stitch daily files
            days = [m + timedelta(d) for d in range((min(nxt, today) - m).days)]
            parts = [p for d in days if (p := fetch("daily", f"{d:%Y-%m-%d}")) is not None]
            df = pd.concat(parts) if parts else None
        if df is not None:
            df.to_parquet(path, index=False)
            print(f"{path.name}: {len(df):,} rows", flush=True)
        m = nxt


if __name__ == "__main__":
    main(*sys.argv[1:])
