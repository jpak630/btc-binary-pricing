import numpy as np
import pandas as pd

from kbtc.quotes import add_mid, quote_at

T0 = pd.Timestamp("2026-12-01 12:00:00", tz="UTC")


def trades(rows):
    return pd.DataFrame(
        [{"ts": T0 + pd.Timedelta(seconds=s), "yes_price": p, "size": q, "taker_side": side}
         for s, p, q, side in rows])


def test_bid_ask_from_taker_side():
    tr = trades([(1, 0.60, 5, "yes"),   # taker bought Yes at the ask
                 (2, 0.58, 3, "no"),    # taker sold Yes at the bid
                 (3, 0.61, 2, "yes")])  # ask moved up
    q = quote_at(tr, T0 + pd.Timedelta(seconds=5))
    assert q["ask"] == 0.61 and q["bid"] == 0.58 and q["last"] == 0.61
    assert q["ask_age"] == 2 and q["bid_age"] == 3
    assert q["buy_vol"] == 7 and q["sell_vol"] == 3


def test_ignores_trades_after_t():
    tr = trades([(1, 0.40, 1, "no"), (10, 0.90, 1, "yes")])
    q = quote_at(tr, T0 + pd.Timedelta(seconds=5))
    assert q["last"] == 0.40 and np.isnan(q["ask"])


def test_mid_and_crossed():
    df = add_mid(pd.DataFrame({"bid": [0.58, 0.62], "ask": [0.61, 0.60]}))
    assert df["mid"].tolist() == [0.595, 0.61]
    assert df["crossed"].tolist() == [False, True]
