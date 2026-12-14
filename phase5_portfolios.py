"""Phase 5 - Machine-learning portfolios and the final results report.

Follows Section 3.4: each period the test-sample assets are sorted into buckets
on the model's predicted excess return, and we track equal-weighted and
size-weighted bucket returns, the long-short spread between the extreme buckets,
and a bottom-up market-timing strategy that scales exposure by the
cross-sectional average forecast.

Stocks use decile sorts; FX uses terciles, because an 11-asset cross-section
cannot support deciles. Each class is reported on its own, and the final report
sets the two side by side without ever pooling them.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eapml import config as C
from eapml import io_utils as io
from eapml.metrics import portfolio_stats, turnover

MODELS_ORDER = ["OLS+H", "OLS3+H", "PLS", "PCR", "ENet+H", "GLM+H", "RF", "GBRT+H",
                "NN1", "NN2", "NN3", "NN4", "NN5"]


def sorted_portfolios(tp: pd.DataFrame, model: str, cfg: C.RunConfig) -> dict:
    n = cfg.ac.n_portfolios
    d = tp[["date", "asset", "y", "dolvol", model]].dropna(subset=[model, "y"]).copy()
    d["bucket"] = d.groupby("date")[model].transform(
        lambda s: pd.qcut(s.rank(method="first"), n, labels=False) + 1
        if s.notna().sum() >= n else np.nan)
    d = d.dropna(subset=["bucket"])
    d["bucket"] = d["bucket"].astype(int)
    d["sw"] = np.exp(d["dolvol"])  # back out dollar volume from the log transform

    ew = d.groupby(["date", "bucket"])["y"].mean().unstack()
    sw = (d.assign(wy=lambda f: f["sw"] * f["y"])
            .groupby(["date", "bucket"])
            .apply(lambda g: g["wy"].sum() / g["sw"].sum(), include_groups=False)
            .unstack())

    pred = d.groupby(["date", "bucket"])[model].mean().unstack()
    ls_ew = ew[n] - ew[1]
    ls_sw = sw[n] - sw[1]

    # one-sided turnover of the long leg
    wide = (d[d["bucket"] == n]
            .assign(w=1.0)
            .pivot_table(index="date", columns="asset", values="w", fill_value=0.0))
    wide = wide.div(wide.sum(axis=1), axis=0)

    ppy = cfg.ac.periods_per_year
    return {
        "pred_by_bucket": pred,
        "ew": ew, "sw": sw, "ls_ew": ls_ew, "ls_sw": ls_sw,
        "stats": {
            **{f"bucket{b}_ew": portfolio_stats(ew[b], ppy) for b in ew.columns},
            "long_short_ew": portfolio_stats(ls_ew, ppy),
            "long_short_sw": portfolio_stats(ls_sw, ppy),
            "long_only_ew": portfolio_stats(ew[n], ppy),
        },
        "turnover_long_leg": turnover(wide),
    }


def timing_strategy(tp: pd.DataFrame, model: str, cfg: C.RunConfig) -> dict:
    """Bottom-up aggregate forecast: average the asset-level predictions each
    period and hold the equal-weighted universe only when that forecast is
    positive (the paper's market-timing exercise, Section 3.5)."""
    g = tp.dropna(subset=[model]).groupby("date")
    f = g[model].mean()
    r = g["y"].mean()
    df = pd.concat([f.rename("f"), r.rename("r")], axis=1).dropna()
    timed = np.where(df["f"] > 0, df["r"], 0.0)
    ppy = cfg.ac.periods_per_year
    return {
        "buy_and_hold": portfolio_stats(df["r"], ppy),
        "timed": portfolio_stats(pd.Series(timed, index=df.index), ppy),
        "fraction_invested": float((df["f"] > 0).mean()),
        "forecast_return_corr": float(df["f"].corr(df["r"])),
    }


def run(asset_class: str, cfg: C.RunConfig) -> dict:
    out = cfg.out("phase5")
    preds = pd.read_csv(os.path.join(cfg.out("phase3"), "predictions.csv"),
                        parse_dates=["date"])
    tp = preds[preds["is_test"]].copy()
    models = [m for m in MODELS_ORDER if m in tp.columns and tp[m].notna().any()]

    rows, curves, detail = [], {}, {}
    for m in models:
        pf = sorted_portfolios(tp, m, cfg)
        tm = timing_strategy(tp, m, cfg)
        s_ew, s_sw = pf["stats"]["long_short_ew"], pf["stats"]["long_short_sw"]
        rows.append({
            "model": m,
            "ls_ew_sharpe": s_ew["sharpe"], "ls_ew_mean_ann": s_ew["mean_ann"],
            "ls_ew_vol_ann": s_ew["vol_ann"], "ls_ew_max_dd": s_ew["max_dd"],
            "ls_ew_max_1p_loss": s_ew["max_1p_loss"],
            "ls_sw_sharpe": s_sw["sharpe"], "ls_sw_mean_ann": s_sw["mean_ann"],
            "long_only_sharpe": pf["stats"]["long_only_ew"]["sharpe"],
            "turnover_long_leg": pf["turnover_long_leg"],
            "timed_sharpe": tm["timed"]["sharpe"],
            "buyhold_sharpe": tm["buy_and_hold"]["sharpe"],
        })
        curves[m] = pf["ls_ew"]
        detail[m] = {"portfolio_stats": pf["stats"],
                     "turnover_long_leg": pf["turnover_long_leg"],
                     "mean_predicted_by_bucket": pf["pred_by_bucket"].mean().to_dict(),
                     "mean_realised_by_bucket": pf["ew"].mean().to_dict(),
                     "timing": tm}

    tab = pd.DataFrame(rows).set_index("model")
    tab.to_csv(os.path.join(out, "portfolio_performance.csv"))

    cur = pd.DataFrame(curves).sort_index()
    cur.to_csv(os.path.join(out, "long_short_returns.csv"))

    fig, ax = plt.subplots(figsize=(10, 5))
    for m in cur.columns:
        ax.plot(cur.index, (1 + cur[m].fillna(0)).cumprod(), label=m, lw=1.2)
    bh = tp.groupby("date")["y"].mean().sort_index()
    ax.plot(bh.index, (1 + bh.fillna(0)).cumprod(), "k--", lw=1.6, label="EW universe")
    ax.set_yscale("log")
    ax.set_ylabel("cumulative value (log)")
    ax.set_title(f"{asset_class}: long-short spread portfolios, out-of-sample")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_cumulative_long_short.png"), dpi=130)
    plt.close(fig)

    best = tab["ls_ew_sharpe"].idxmax()
    bb = detail[best]["mean_realised_by_bucket"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(k) for k in bb], list(bb.values()))
    ax.set_xlabel("prediction bucket (1 = lowest forecast)")
    ax.set_ylabel("mean realised excess return per period")
    ax.set_title(f"{asset_class}: monotonicity check, {best}")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_bucket_monotonicity.png"), dpi=130)
    plt.close(fig)

    rep = {
        "asset_class": asset_class,
        "n_buckets": cfg.ac.n_portfolios,
        "periods_per_year": cfg.ac.periods_per_year,
        "test_periods": int(tp["date"].nunique()),
        "best_by_sharpe": best,
        "best_long_short_sharpe": float(tab.loc[best, "ls_ew_sharpe"]),
        "summary_table": tab.round(4).to_dict(orient="index"),
        "detail": detail,
    }
    io.save_json(rep, os.path.join(out, "phase5_report.json"))
    print(f"[phase5:{asset_class}] best long-short = {best}, "
          f"Sharpe {tab.loc[best, 'ls_ew_sharpe']:.2f}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-class", choices=["stocks", "forex", "both"], default="both")
    a = ap.parse_args()
    for c in (["stocks", "forex"] if a.asset_class == "both" else [a.asset_class]):
        run(c, C.RunConfig(asset_class=c))


if __name__ == "__main__":
    main()
