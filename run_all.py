"""Run all five phases for one or both asset classes and write RESULTS.md.

    python run_all.py                      # stocks and forex, full grids
    python run_all.py --fast               # shrunken hyperparameter grids
    python run_all.py --asset-class forex  # one class only
"""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd

from eapml import config as C
import phase1_build_panels as p1
import phase2_features as p2
import phase3_models as p3
import phase4_evaluate as p4
import phase5_portfolios as p5


def _fmt(v, nd=2, pct=False):
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    return f"{100*v:.{nd}f}%" if pct else f"{v:.{nd}f}"


def results_markdown(classes: list[str]) -> str:
    L = ["# Results - Empirical Asset Pricing via Machine Learning",
         "",
         "Replication of Gu, Kelly and Xiu (2020) on two local panels. The two asset",
         "classes are estimated and evaluated **entirely separately** - separate",
         "cross-sections, characteristics, state variables, hyperparameters, models and",
         "portfolios. No number below mixes them.",
         ""]
    for ac in classes:
        cfg = C.RunConfig(asset_class=ac)
        p1r = json.load(open(os.path.join(cfg.out("phase1"), "phase1_report.json")))
        p2r = json.load(open(os.path.join(cfg.out("phase2"), "phase2_report.json")))
        p3r = json.load(open(os.path.join(cfg.out("phase3"), "phase3_report.json")))
        p4r = json.load(open(os.path.join(cfg.out("phase4"), "phase4_report.json")))
        p5r = json.load(open(os.path.join(cfg.out("phase5"), "phase5_report.json")))

        L += [f"## {ac.upper()} - {cfg.ac.label}", "",
              f"- Universe: **{p1r['assets_final']} assets**, "
              f"{p1r['date_min']} to {p1r['date_max']} "
              f"({p1r['periods']} {'months' if cfg.ac.freq == 'ME' else 'weeks'})",
              f"- Panel: {p1r['panel_rows']:,} asset-period observations; "
              f"{p2r['n_characteristics']} characteristics x {p2r['n_state_vars']} state "
              f"variables = **{p2r['n_features']} features**",
              f"- Out-of-sample test block: {p3r['test_obs']:,} observations over "
              f"{p3r['test_periods']} periods, "
              f"{len(p3r['splits'])} annual refits",
              ""]

        acc = pd.DataFrame(p4r["r2_oos_percent"]).T
        ls = pd.DataFrame(p5r["summary_table"]).T
        tab = pd.DataFrame({
            "R2_oos % (eq.19)": acc["all"],
            "R2_oos % (cross-sec.)": acc["cross_sectional"],
            "R2_oos % (large)": acc.get("large"),
            "R2_oos % (small)": acc.get("small"),
            "L/S Sharpe (EW)": ls["ls_ew_sharpe"],
            "L/S ann. return": ls["ls_ew_mean_ann"],
            "L/S max DD": ls["ls_ew_max_dd"],
            "Timing Sharpe": ls["timed_sharpe"],
        })
        share = p4r.get("market_level_share_of_sq_returns")
        L += ["### Predictive accuracy and portfolio performance", "",
              tab.round(3).to_markdown(), "",
              f"`R2_oos % (eq.19)` is the paper's statistic, benchmarked against a zero",
              f"forecast with no demeaning. In this panel **{_fmt(share, 1, pct=True)}** of the",
              "non-demeaned sum of squared returns is the common period-level mean, so that",
              "column rewards getting the market direction right as well as ranking assets.",
              "`R2_oos % (cross-sec.)` removes the period mean from target and forecast alike",
              "and isolates cross-sectional skill. Read them together.", ""]

        frac = {m: p5r["detail"][m]["timing"]["fraction_invested"]
                for m in p5r["detail"]}
        always_in = [m for m, v in frac.items() if v is not None and v > 0.98]
        bh = ls["buyhold_sharpe"].dropna()
        L += [f"- Best model by $R^2_{{oos}}$ (eq. 19): **{p4r['best_model']}** at "
              f"{p4r['best_r2_oos_percent']:.3f}% per period",
              f"- Best model by cross-sectional $R^2_{{oos}}$: "
              f"**{p4r['best_model_cross_sectional']}** at "
              f"{p4r['best_cross_sectional_r2_percent']:.3f}% per period",
              f"- Best model by long-short Sharpe: **{p5r['best_by_sharpe']}** at "
              f"{p5r['best_long_short_sharpe']:.2f} "
              f"({cfg.ac.n_portfolios}-bucket sort)",
              f"- Equal-weighted buy-and-hold Sharpe for reference: "
              f"{_fmt(bh.iloc[0] if len(bh) else None)}",
              f"- Most influential characteristics: "
              f"{', '.join(list(p4r['top_characteristics'])[:6])}",
              f"- Market timing is a null result for {len(always_in)} of {len(frac)} models: "
              f"their average forecast was positive in every test period, so the timed "
              f"strategy never went to cash and its Sharpe is just the buy-and-hold "
              f"Sharpe. Treat a `Timing Sharpe` equal to the buy-and-hold figure as "
              f"\"no timing taken\", not as skill.",
              ""]

        dm = p4r.get("dm_vs_best", {})
        beaten = [m for m, v in dm.items()
                  if v.get("pval") is not None and v["pval"] < 0.05]
        L += [f"- Modified Diebold-Mariano: the best model's forecasts are significantly "
              f"more accurate (5%) than **{len(beaten)} of {len(dm)}** competitors",
              "",
              f"Figures and tables: `output/{ac}/phase4/`, `output/{ac}/phase5/`.", ""]

    if len(classes) == 2:
        L += ["## Stocks vs FX, side by side", ""]
        rows = []
        for ac in classes:
            cfg = C.RunConfig(asset_class=ac)
            p4r = json.load(open(os.path.join(cfg.out("phase4"), "phase4_report.json")))
            p5r = json.load(open(os.path.join(cfg.out("phase5"), "phase5_report.json")))
            rows.append({
                "asset class": ac,
                "frequency": "monthly" if cfg.ac.freq == "ME" else "weekly",
                "buckets": cfg.ac.n_portfolios,
                "best R2 model": p4r["best_model"],
                "best R2_oos %": round(p4r["best_r2_oos_percent"], 3),
                "best cross-sec. R2 %": round(p4r["best_cross_sectional_r2_percent"], 3),
                "best Sharpe model": p5r["best_by_sharpe"],
                "best L/S Sharpe": round(p5r["best_long_short_sharpe"], 2),
                "top signal": list(p4r["top_characteristics"])[0],
            })
        L += [pd.DataFrame(rows).set_index("asset class").to_markdown(), "",
              "The two panels are not directly comparable on $R^2$: the equity panel",
              "forecasts monthly returns and the FX panel weekly returns, and a weekly",
              "horizon has a much larger unforecastable component relative to its",
              "conditional mean. Compare models within a class, not across classes.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-class", choices=["stocks", "forex", "both"], default="both")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--from-phase", type=int, default=1, choices=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    classes = ["stocks", "forex"] if a.asset_class == "both" else [a.asset_class]

    for ac in classes:
        cfg = C.RunConfig(asset_class=ac, fast=a.fast)
        print(f"\n{'='*70}\n{ac.upper()}\n{'='*70}")
        for n, fn in ((1, p1.build), (2, p2.build), (3, p3.run), (4, p4.run), (5, p5.run)):
            if n < a.from_phase:
                continue
            t0 = time.time()
            fn(ac, cfg)
            print(f"  phase{n} done in {time.time()-t0:.1f}s")

    md = results_markdown(classes)
    path = os.path.join(C.ROOT, "RESULTS.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
