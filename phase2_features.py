"""Phase 2 - Characteristics, state variables and the feature set z = x (x) c.

Builds the 24 price/volume characteristics c_{i,t}, cross-sectionally ranks each
one into [-1, 1] period by period (footnote 29 of the paper, following Kelly
et al. 2017 and Freyberger et al. 2017), imputes missing values with the
cross-sectional median, builds the state vector x_t, and forms the interacted
feature set z_{i,t} = x_t (x) c_{i,t} of equation (21).

Horizons are expressed in calendar months and converted to the asset class's
own period frequency, so "12-month momentum" means the same thing for the
monthly equity panel and the weekly FX panel.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from eapml import config as C
from eapml import io_utils as io


def _m(cfg: C.RunConfig, months: float) -> int:
    """Calendar months -> number of panel periods."""
    return max(1, int(round(months * cfg.ac.periods_per_year / 12.0)))


def _cum(s: pd.Series, w: int) -> pd.Series:
    return (1.0 + s).rolling(w, min_periods=max(2, w // 2)).apply(np.prod, raw=True) - 1.0


def characteristics(panel: pd.DataFrame, cfg: C.RunConfig) -> pd.DataFrame:
    p = panel.sort_values(["asset", "date"]).copy()
    g = p.groupby("asset", sort=False)
    r = p["ret"]

    w1, w6, w12, w36 = _m(cfg, 1), _m(cfg, 6), _m(cfg, 12), _m(cfg, 36)

    p["mom1m"] = r
    p["mom2_6"] = g["ret"].transform(lambda s: _cum(s, w6 - w1).shift(w1))
    p["mom6_12"] = g["ret"].transform(lambda s: _cum(s, w12 - w6).shift(w6))
    p["mom12_1"] = g["ret"].transform(lambda s: _cum(s, w12 - w1).shift(w1))
    p["mom36"] = g["ret"].transform(lambda s: _cum(s, w36))
    mom6 = g["ret"].transform(lambda s: _cum(s, w6))
    p["chmom"] = mom6 - mom6.groupby(p["asset"]).shift(w6)

    # realised-moment and range block, from the within-period daily stats
    p["maxret"] = p["d_max"]
    p["minret"] = p["d_min"]
    p["retvol"] = p["d_vol"]
    p["retskew"] = p["d_skew"]
    p["retkurt"] = p["d_kurt"]
    p["rng"] = p["d_rng"]
    p["gap"] = p["d_gap"]
    p["baspread"] = p["d_rng"]            # high-low range as a spread proxy
    p["zerovol"] = p["d_zero"]

    # liquidity block
    p["dolvol"] = np.log1p(p["dolvol"].clip(lower=0))
    p["ill"] = np.log1p(p["ill"].clip(lower=0) * 1e6)
    p["std_turn"] = g["turn"].transform(lambda s: s.rolling(w12, min_periods=w6).std())

    # market exposure block, against the equal-weighted universe return
    mkt = p.groupby("date")["ret"].mean().rename("mkt")
    p = p.merge(mkt, on="date", how="left")
    p = p.sort_values(["asset", "date"])

    def _beta_idio(sub: pd.DataFrame) -> pd.DataFrame:
        cov = sub["ret"].rolling(w12, min_periods=w6).cov(sub["mkt"])
        var = sub["mkt"].rolling(w12, min_periods=w6).var()
        beta = cov / var
        resid = sub["ret"] - beta * sub["mkt"]
        return pd.DataFrame({"beta": beta,
                             "idiovol": resid.rolling(w12, min_periods=w6).std()},
                            index=sub.index)

    bi = p.groupby("asset", group_keys=False)[["ret", "mkt"]].apply(_beta_idio)
    p[["beta", "idiovol"]] = bi[["beta", "idiovol"]]
    p["betasq"] = p["beta"] ** 2

    # price-level block
    p["ms_52w"] = p["close"] / g["close"].transform(
        lambda s: s.rolling(w12, min_periods=w6).max()) - 1.0
    p["dist_ma"] = p["close"] / g["close"].transform(
        lambda s: s.rolling(_m(cfg, 10), min_periods=w6).mean()) - 1.0

    return p


def rank_transform(p: pd.DataFrame, chars: list[str]) -> pd.DataFrame:
    """Period-by-period cross-sectional rank mapped into [-1, 1], with the
    cross-sectional median standing in for anything still missing."""
    out = p.copy()
    for c in chars:
        rk = out.groupby("date")[c].rank(pct=True, method="average")
        out[c] = (rk - 0.5) * 2.0
        out[c] = out[c].fillna(0.0)   # median rank == 0 after the mapping
    return out


def state_variables(p: pd.DataFrame, cfg: C.RunConfig) -> pd.DataFrame:
    """x_t: six observable state variables built from the asset class's own
    cross-section, standing in for the Welch-Goyal macro series."""
    w12, w6 = _m(cfg, 12), _m(cfg, 6)
    mkt = p.groupby("date")["ret"].mean().sort_index()

    x = pd.DataFrame(index=mkt.index)
    x["const"] = 1.0
    x["mkt_mom12"] = _cum(mkt, w12)
    x["mkt_var"] = mkt.rolling(w12, min_periods=w6).var()            # svar analogue
    curve = (1.0 + mkt.fillna(0)).cumprod()
    x["mkt_dd"] = curve / curve.cummax() - 1.0
    x["xs_disp"] = p.groupby("date")["ret"].std()
    above = p.copy()
    above["ab"] = (above["dist_ma_raw"] > 0).astype(float)
    x["breadth"] = above.groupby("date")["ab"].mean()

    wide = p.pivot_table(index="date", columns="asset", values="ret").reindex(x.index)
    ac = []
    for i in range(len(wide)):
        lo = max(0, i - w12 + 1)
        blk = wide.iloc[lo:i + 1].dropna(axis=1, how="any")
        if len(blk) >= w6 and blk.shape[1] >= 3:
            cm = blk.corr().to_numpy()
            iu = np.triu_indices_from(cm, k=1)
            ac.append(np.nanmean(cm[iu]))
        else:
            ac.append(np.nan)
    x["avg_corr"] = ac

    # standardise the non-constant states on an expanding basis (no look-ahead)
    for c in x.columns:
        if c == "const":
            continue
        s = x[c]
        mu = s.expanding(min_periods=w6).mean()
        sd = s.expanding(min_periods=w6).std()
        x[c] = ((s - mu) / sd).clip(-3, 3)
    return x.ffill().fillna(0.0)


def build(asset_class: str, cfg: C.RunConfig) -> pd.DataFrame:
    out = cfg.out("phase2")
    panel = pd.read_csv(os.path.join(cfg.out("phase1"), "panel_raw.csv"),
                        parse_dates=["date"])

    p = characteristics(panel, cfg)
    p["dist_ma_raw"] = p["dist_ma"]
    chars = C.CHARACTERISTICS
    coverage = {c: float(p[c].notna().mean()) for c in chars}
    p = rank_transform(p, chars)

    x = state_variables(p, cfg)

    # target: next-period excess return
    p = p.sort_values(["asset", "date"])
    p["y"] = p.groupby("asset", sort=False)["exret"].shift(-1)

    # z = x (x) c, built as named columns so Phase 4 can attribute importance
    p = p.merge(x, left_on="date", right_index=True, how="left", suffixes=("", "_x"))
    feat_names = []
    blocks = {}
    for s in C.STATE_VARS:
        xs = p[s].to_numpy()[:, None]
        cv = p[chars].to_numpy()
        blocks[s] = pd.DataFrame(cv * xs, index=p.index,
                                 columns=[f"{c}__{s}" for c in chars])
        feat_names += list(blocks[s].columns)
    Z = pd.concat(blocks.values(), axis=1)

    ds = pd.concat([p[["date", "asset", "y", "exret", "ret", "close", "dolvol"]], Z], axis=1)
    ds = ds[ds["y"].notna()].reset_index(drop=True)

    ds.to_csv(os.path.join(out, "dataset.csv"), index=False)
    io.save_json({
        "asset_class": asset_class,
        "n_characteristics": len(chars),
        "n_state_vars": len(C.STATE_VARS),
        "n_features": len(feat_names),
        "rows": int(len(ds)),
        "assets": int(ds["asset"].nunique()),
        "periods": int(ds["date"].nunique()),
        "date_min": str(ds["date"].min().date()),
        "date_max": str(ds["date"].max().date()),
        "raw_characteristic_coverage": coverage,
        "characteristics": chars,
        "state_vars": C.STATE_VARS,
        "feature_names": feat_names,
    }, os.path.join(out, "phase2_report.json"))

    print(f"[phase2:{asset_class}] {len(chars)} chars x {len(C.STATE_VARS)} states "
          f"= {len(feat_names)} features, {len(ds)} usable obs")
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-class", choices=["stocks", "forex", "both"], default="both")
    a = ap.parse_args()
    for c in (["stocks", "forex"] if a.asset_class == "both" else [a.asset_class]):
        build(c, C.RunConfig(asset_class=c))


if __name__ == "__main__":
    main()
