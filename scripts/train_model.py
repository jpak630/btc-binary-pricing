"""Step 6 / H3: can a gradient-boosted model forecast the outcome better than the market?

Two feature sets, both using only what is known at the snapshot time:
  no_market   : BTC-side features (fair values, distance to strike, vol, TWAP so far)
                + order flow (buy/sell volume, trade count, spread, quote ages)
  with_market : the above + the market price itself
Baselines: market price, TWAP fair value, and a logistic recalibration of
(logit market, probit fair value): ML must beat a 3-parameter model to matter.
Main model XGBoost; LightGBM with the same features as a cross-check.
Train on contracts closing before 2026-06-01 (last 20% of that, by time, for early
stopping); test on everything after. CIs: block bootstrap over test days.
Outputs: data/h3_scores.csv, data/h3_test_predictions.parquet, figures/h3_*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings

import xgboost as xgb
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
SPLIT = pd.Timestamp("2026-06-01", tz="UTC")
EPS = 1e-3
N_BOOT = 2000
BUCKETS = [(181, 840, "3-14 min"), (60, 180, "60-180 s"), (5, 55, "final minute")]

BTC_FEATURES = ["s", "z_fv", "fv_twap", "fv_naive", "dist_usd", "dist_sd", "twap_minus_k",
                "elapsed_in_window", "sigma_ann"]
FLOW_FEATURES = ["n_trades", "buy_vol", "sell_vol", "imbalance", "spread", "bid_age", "ask_age", "last_age"]
MARKET_FEATURES = ["logit_mkt", "mkt_minus_fv"]
SETS = {"no_market": BTC_FEATURES + FLOW_FEATURES,
        "with_market": BTC_FEATURES + FLOW_FEATURES + MARKET_FEATURES}

XGB_PARAMS = dict(n_estimators=3000, learning_rate=0.02, max_depth=4, min_child_weight=20, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=5.0, objective="binary:logistic", eval_metric="logloss",
                  early_stopping_rounds=150, tree_method="hist", random_state=0)
LGB_PARAMS = dict(n_estimators=3000, learning_rate=0.02, num_leaves=15, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=0, verbose=-1)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def log_loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def features(df):
    f = pd.DataFrame(index=df.index)
    f["s"] = df["s"]
    f["fv_twap"] = df["fv_twap"]
    f["fv_naive"] = df["fv_naive"]
    f["z_fv"] = norm.ppf(np.clip(df["fv_twap"], EPS, 1 - EPS))
    f["dist_usd"] = df["spot"] - df["strike"]
    move_sd = df["sigma"] * df["spot"] * np.sqrt(np.maximum(df["s"], 1))     # $ s.d. of spot to close
    f["dist_sd"] = f["dist_usd"] / move_sd
    f["twap_minus_k"] = df["twap_so_far"] - df["strike"]                       # NaN before the window
    f["elapsed_in_window"] = df["elapsed_in_window"]
    f["sigma_ann"] = df["sigma"] * np.sqrt(365 * 24 * 3600)
    for c in ["n_trades", "buy_vol", "sell_vol", "spread", "bid_age", "ask_age", "last_age"]:
        f[c] = df[c]
    tot = df["buy_vol"] + df["sell_vol"]
    f["imbalance"] = np.where(tot > 0, (df["buy_vol"] - df["sell_vol"]) / tot.where(tot > 0, 1), 0.0)
    f["logit_mkt"] = logit(df["price"])
    f["mkt_minus_fv"] = df["price"] - df["fv_twap"]
    return f


def boot_diff(a, b, days):
    """Mean of a - b with a 95% CI from resampling whole days."""
    g = pd.DataFrame({"v": a - b, "d": days}).groupby("d")["v"].agg(["sum", "count"])
    w = np.random.default_rng(0).multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT)
    est = (w @ g["sum"].to_numpy()) / (w @ g["count"].to_numpy())
    return (a - b).mean(), *np.percentile(est, [2.5, 97.5])


def main():
    warnings.filterwarnings("ignore")
    df = pd.read_parquet(DATA / "panel.parquet")
    df = df[(df["s"] > 0) & df["price"].notna() & df["fv_twap"].notna()].reset_index(drop=True)
    df["day"] = df["close_time"].dt.floor("D")
    X = features(df)
    y = df["y"].to_numpy()
    train = (df["close_time"] < SPLIT).to_numpy()
    test = ~train
    # early-stopping slice: last 20% of training markets by close time (no shuffling across time)
    cut = df.loc[train, "close_time"].quantile(0.8)
    fit = train & (df["close_time"] < cut).to_numpy()
    val = train & ~fit
    print(f"markets: train {df[train].ticker.nunique():,} (fit {df[fit].ticker.nunique():,} / "
          f"early-stop {df[val].ticker.nunique():,}), test {df[test].ticker.nunique():,}; "
          f"rows train {train.sum():,}, test {test.sum():,}")

    preds = pd.DataFrame({"ticker": df["ticker"], "s": df["s"], "day": df["day"], "y": y,
                          "market": df["price"], "fv_twap": df["fv_twap"]})

    # Baseline: logistic recalibration on two inputs, fit on the whole training period
    Z = np.c_[X["logit_mkt"], X["z_fv"]]
    lr = LogisticRegression(C=1.0).fit(Z[train], y[train])
    preds["logistic"] = lr.predict_proba(Z)[:, 1]
    print(f"logistic coefs (logit mkt, probit fv): {lr.coef_.round(3)}, intercept {lr.intercept_.round(3)}")

    models = {}
    for name, cols in SETS.items():
        m = xgb.XGBClassifier(**XGB_PARAMS)
        m.fit(X.loc[fit, cols], y[fit], eval_set=[(X.loc[val, cols], y[val])], verbose=False)
        preds[f"xgb_{name}"] = m.predict_proba(X[cols])[:, 1]
        models[name] = (m, cols)
        g = lgb.LGBMClassifier(**LGB_PARAMS)
        g.fit(X.loc[fit, cols], y[fit], eval_set=[(X.loc[val, cols], y[val])],
              callbacks=[lgb.early_stopping(150, verbose=False)])
        preds[f"lgb_{name}"] = g.predict_proba(X[cols])[:, 1]
        print(f"{name}: xgb trees {m.best_iteration + 1}, lgb trees {g.best_iteration_}")

    # Residual models: start each tree ensemble from an existing forecast (base margin) so the
    # trees only learn a correction to it, instead of re-approximating a smooth input in steps.
    for name, cols, base in [("resid_fv", SETS["no_market"], logit(df["fv_twap"].to_numpy())),
                             ("resid_market", SETS["with_market"], X["logit_mkt"].to_numpy())]:
        m = xgb.XGBClassifier(**XGB_PARAMS)
        m.fit(X.loc[fit, cols], y[fit], base_margin=base[fit], eval_set=[(X.loc[val, cols], y[val])],
              base_margin_eval_set=[base[val]], verbose=False)
        preds[f"xgb_{name}"] = m.predict_proba(X[cols], base_margin=base)[:, 1]
        models[name] = (m, cols)
        print(f"{name}: xgb trees {m.best_iteration + 1}")

    forecasts = ["market", "fv_twap", "logistic", "xgb_no_market", "lgb_no_market", "xgb_with_market",
                 "lgb_with_market", "xgb_resid_fv", "xgb_resid_market"]
    pt = preds[test].copy()
    for k in forecasts:
        pt[f"ll_{k}"] = log_loss(pt[k].to_numpy(), pt["y"].to_numpy())
    pt.to_parquet(DATA / "h3_test_predictions.parquet", index=False)

    rows = []
    for lo, hi, label in [(5, 840, "all horizons")] + BUCKETS:
        g = pt[pt["s"].between(lo, hi)]
        r = {"window": label, "rows": len(g), "markets": g.ticker.nunique()}
        for k in forecasts:
            r[k] = g[f"ll_{k}"].mean()
        rows.append(r)
    scores = pd.DataFrame(rows)
    print(f"\nTEST log loss ({pt.ticker.nunique():,} markets, {pt.day.nunique()} days)")
    print(scores.round(4).to_string(index=False))

    print("\nDifference vs market (negative = better than market), 95% day-block CI")
    diff_rows = []
    for lo, hi, label in [(5, 840, "all horizons")] + BUCKETS:
        g = pt[pt["s"].between(lo, hi)]
        for k in ["fv_twap", "logistic", "xgb_no_market", "xgb_with_market", "lgb_with_market",
                  "xgb_resid_fv", "xgb_resid_market"]:
            d, l, h = boot_diff(g[f"ll_{k}"].to_numpy(), g["ll_market"].to_numpy(), g["day"].to_numpy())
            diff_rows.append({"window": label, "model": k, "diff": d, "lo": l, "hi": h,
                              "pct": 100 * d / g["ll_market"].mean()})
    diffs = pd.DataFrame(diff_rows)
    print(diffs.round(4).to_string(index=False))
    scores.to_csv(DATA / "h3_scores.csv", index=False)
    diffs.to_csv(DATA / "h3_diffs.csv", index=False)

    importance(models, X, test)
    plot(pt, forecasts)


def importance(models, X, test):
    """Mean |SHAP| on the test set (XGBoost's built-in TreeSHAP)."""
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (name, (m, cols)) in zip(axes.ravel(), models.items()):
        dm = xgb.DMatrix(X.loc[test, cols])
        shap = m.get_booster().predict(dm, pred_contribs=True)[:, :-1]
        imp = pd.Series(np.abs(shap).mean(0), index=cols).sort_values()
        print(f"\nmean |SHAP| ({name}):\n" + imp[::-1].round(4).to_string())
        ax.barh(imp.index, imp.values, color="#257de0", height=0.6)
        ax.set_title(f"Feature importance — {name.replace('_', ' ')}", loc="left")
        ax.set_xlabel("Mean |SHAP value| (log-odds)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(FIG / "h3_feature_importance.png", dpi=150)


def plot(pt, forecasts):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7, 4.6))
    by = pt.groupby("s")[[f"ll_{k}" for k in forecasts]].mean().sort_index(ascending=False)
    styles = {"market": ("#257de0", "Kalshi market"), "fv_twap": ("#f47230", "TWAP fair value"),
              "xgb_no_market": ("#00b894", "XGBoost, no market price"),
              "xgb_with_market": ("#6a4ce2", "XGBoost, with market price")}
    for k, (c, label) in styles.items():
        ax.plot(by.index, by[f"ll_{k}"], color=c, lw=2, label=label)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xticks([840, 300, 120, 60, 30, 10, 5])
    ax.set_xticklabels(["14m", "5m", "2m", "60s", "30s", "10s", "5s"])
    ax.set_xlabel("Time to close")
    ax.set_ylabel("Test log loss (lower = better)")
    ax.set_title("Out-of-sample forecast accuracy (test: Jun–Dec 2026)", loc="left")
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "h3_logloss_by_horizon.png", dpi=150)
    print(f"\ncharts -> {FIG}")


if __name__ == "__main__":
    main()
