"""Phase 1 - Data ingestion, QC and panel construction.

Reads one asset class's daily bars from its own input folder, runs quality
checks, and collapses them into the prediction-period panel (monthly for
equities, weekly for FX) with excess returns r_{i,t+1} and the within-period
daily statistics that Phase 2 turns into characteristics.

The two asset classes never touch: run this twice, once per class.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from eapml import config as C
from eapml import io_utils as io


def _within_period_stats(g: pd.DataFrame) -> pd.Series:
    r = g["dret"].dropna()
    dv = g["dolvol_d"]
    return pd.Series({
        "close": g["close"].iloc[-1],
        "open": g["open"].iloc[0],
        "high": g["high"].max(),
        "low": g["low"].min(),
        "n_days": len(g),
        "d_vol": r.std(ddof=1) if len(r) > 2 else np.nan,
        "d_max": r.max() if len(r) else np.nan,
        "d_min": r.min() if len(r) else np.nan,
        "d_skew": r.skew() if len(r) > 3 else np.nan,
        "d_kurt": r.kurt() if len(r) > 3 else np.nan,
        "d_rng": g["hl_pct"].mean(),
        "d_gap": g["gap_abs"].mean(),
        "d_zero": float((g["volume"].fillna(0) <= 0).mean()),
        "dolvol": dv.sum(),
        "volume": g["volume"].sum(),
        "ill": (r.abs() / dv.replace(0, np.nan).reindex(r.index)).mean(),
    })


def build(asset_class: str, cfg: C.RunConfig) -> pd.DataFrame:
    ac = cfg.ac
    bars = io.load_bars(asset_class)

    qc = {"raw_rows": int(len(bars)), "assets_raw": int(bars["asset"].nunique())}

    # --- QC: drop impossible bars, forward-fill nothing, require volume column
    bad = (bars["high"] < bars["low"]) | (bars[["open", "high", "low", "close"]] <= 0).any(axis=1)
    qc["dropped_bad_ohlc"] = int(bad.sum())
    bars = bars[~bad].copy()
    bars["volume"] = bars["volume"].fillna(0.0)

    bars = bars.sort_values(["asset", "date"])
    g = bars.groupby("asset", sort=False)
    bars["dret"] = g["close"].pct_change()
    bars["hl_pct"] = (bars["high"] - bars["low"]) / bars["close"]
    bars["gap_abs"] = (bars["open"] / g["close"].shift(1) - 1.0).abs()
    bars["dolvol_d"] = bars["close"] * bars["volume"]

    # extreme single-day moves are winsorised, not deleted (keeps the panel balanced)
    lim = bars["dret"].abs().quantile(0.9999)
    qc["winsorised_daily_returns"] = int((bars["dret"].abs() > lim).sum())
    bars["dret"] = bars["dret"].clip(-lim, lim)

    # --- collapse to the prediction period
    bars["period"] = bars["date"].dt.to_period(
        "M" if ac.freq == "ME" else "W").dt.end_time.dt.normalize()
    panel = (bars.groupby(["asset", "period"], sort=True)
                  .apply(_within_period_stats, include_groups=False)
                  .reset_index()
                  .rename(columns={"period": "date"}))

    panel = panel.sort_values(["asset", "date"])
    pg = panel.groupby("asset", sort=False)
    panel["ret"] = pg["close"].pct_change()
    panel["turn"] = panel["volume"] / pg["volume"].transform(
        lambda s: s.rolling(12, min_periods=3).mean())

    # keep only periods with enough trading days to be a real observation
    min_days = 10 if ac.freq == "ME" else 3
    panel = panel[panel["n_days"] >= min_days]

    # excess return: constant risk-free proxy (no T-bill series is available
    # offline). For FX the long-spot excess return is the spot return itself.
    rf_period = (1.0 + ac.rf_annual) ** (1.0 / ac.periods_per_year) - 1.0
    panel["rf"] = rf_period
    panel["exret"] = panel["ret"] - rf_period

    # balanced-enough cross-sections only
    width = panel.groupby("date")["asset"].nunique()
    keep = width[width >= ac.min_assets].index
    qc["periods_dropped_thin"] = int((~width.index.isin(keep)).sum())
    panel = panel[panel["date"].isin(keep)].reset_index(drop=True)

    qc.update({
        "asset_class": asset_class,
        "frequency": ac.freq,
        "assets_final": int(panel["asset"].nunique()),
        "periods": int(panel["date"].nunique()),
        "panel_rows": int(len(panel)),
        "date_min": str(panel["date"].min().date()),
        "date_max": str(panel["date"].max().date()),
        "rf_period": rf_period,
        "mean_exret": float(panel["exret"].mean()),
        "sd_exret": float(panel["exret"].std()),
        "missing_exret": int(panel["exret"].isna().sum()),
    })

    out = cfg.out("phase1")
    panel.to_csv(os.path.join(out, "panel_raw.csv"), index=False)
    io.save_json(qc, os.path.join(out, "phase1_report.json"))

    print(f"[phase1:{asset_class}] {qc['assets_final']} assets x {qc['periods']} periods "
          f"= {qc['panel_rows']} obs, {qc['date_min']} -> {qc['date_max']}")
    return panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-class", choices=["stocks", "forex", "both"], default="both")
    a = ap.parse_args()
    classes = ["stocks", "forex"] if a.asset_class == "both" else [a.asset_class]
    for c in classes:
        build(c, C.RunConfig(asset_class=c))


if __name__ == "__main__":
    main()
