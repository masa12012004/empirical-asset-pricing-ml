"""Phase 4 - Predictive accuracy, model comparison and interpretation.

Reports, for one asset class:
  * pooled out-of-sample R^2 (equation 19, benchmarked against a zero forecast)
  * R^2 within large/small subsamples and by test year
  * the modified Diebold-Mariano test of equation (20)
  * variable importance as the reduction in panel R^2 from setting a
    characteristic to zero, plus the sum-of-squared-derivatives measure for the
    neural networks and mean decrease in impurity for the tree models
  * marginal relationship curves for the most influential characteristics
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eapml import config as C
from eapml import io_utils as io
from eapml.metrics import (diebold_mariano, market_level_share, r2_oos,
                           r2_oos_cross_sectional)

MODELS_ORDER = ["OLS+H", "OLS3+H", "PLS", "PCR", "ENet+H", "GLM+H", "RF", "GBRT+H",
                "NN1", "NN2", "NN3", "NN4", "NN5"]


def _load_refits(cfg: C.RunConfig) -> dict:
    """{model name: {refit tag: {'model':..., 'cols':[...]}}}"""
    store: dict = {}
    for path in glob.glob(os.path.join(cfg.out("phase3"), "models", "*.joblib")):
        base = os.path.basename(path)[:-len(".joblib")]
        m = re.match(r"^(.*)_(refit\d+)$", base)
        if not m:
            continue
        name = m.group(1).replace("PLUS", "+")
        store.setdefault(name, {})[m.group(2)] = path
    return store


def accuracy_table(tp: pd.DataFrame, models: list[str], cfg: C.RunConfig) -> pd.DataFrame:
    # size proxy: within-period tercile of log dollar volume
    tp = tp.copy()
    tp["size_grp"] = tp.groupby("date")["dolvol"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["small", "mid", "large"]))
    rows = []
    for m in models:
        row = {"model": m,
               "all": 100 * r2_oos(tp["y"], tp[m]),
               "cross_sectional": 100 * r2_oos_cross_sectional(tp, m)}
        for g in ("large", "small"):
            sub = tp[tp["size_grp"] == g]
            row[g] = 100 * r2_oos(sub["y"], sub[m])
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def by_year(tp: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    tp = tp.copy()
    tp["year"] = tp["date"].dt.year
    return (tp.groupby("year")
              .apply(lambda g: pd.Series({m: 100 * r2_oos(g["y"], g[m]) for m in models}),
                     include_groups=False))


def dm_matrix(tp: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    mat = pd.DataFrame(index=models, columns=models, dtype=float)
    for a in models:
        for b in models:
            if a == b:
                continue
            mat.loc[a, b] = diebold_mariano(tp[["date", "y", a, b]], a, b)["dm"]
    return mat


def variable_importance(cfg: C.RunConfig, ds: pd.DataFrame, store: dict,
                        splits: list[dict], models: list[str]) -> pd.DataFrame:
    """Reduction in out-of-sample R^2 from setting one characteristic (all of its
    state interactions) to zero, holding the fitted model fixed."""
    chars = C.CHARACTERISTICS
    res = {}
    for name in models:
        refits = store.get(name, {})
        if not refits:
            continue
        base_pred, zero_pred, ys = [], {c: [] for c in chars}, []
        ok = True
        for sp in splits:
            tag = f"refit{sp['refit']}"
            if tag not in refits:
                continue
            obj = joblib.load(refits[tag])
            mdl, cols = obj["model"], obj["cols"]
            te = ds[ds["date"].isin(sp["test"])]
            if len(te) == 0:
                continue
            X = te[cols].to_numpy(float)
            try:
                base_pred.append(mdl.predict(X))
            except Exception:
                ok = False
                break
            ys.append(te["y"].to_numpy(float))
            for c in chars:
                idx = [i for i, col in enumerate(cols) if col.split("__")[0] == c]
                if not idx:
                    zero_pred[c].append(np.full(len(te), np.nan))
                    continue
                Xz = X.copy()
                Xz[:, idx] = 0.0
                zero_pred[c].append(mdl.predict(Xz))
        if not ok or not base_pred:
            continue
        y = np.concatenate(ys)
        r2b = r2_oos(y, np.concatenate(base_pred))
        row = {}
        for c in chars:
            zp = np.concatenate(zero_pred[c])
            row[c] = np.nan if np.all(np.isnan(zp)) else max(r2b - r2_oos(y, zp), 0.0)
        tot = np.nansum(list(row.values()))
        res[name] = {c: (v / tot if tot > 0 else np.nan) for c, v in row.items()}
    return pd.DataFrame(res).reindex(chars)


def ssd_and_mdi(cfg: C.RunConfig, ds: pd.DataFrame, store: dict,
                splits: list[dict]) -> pd.DataFrame:
    """SSD (Dimopoulos et al. 1995) for the neural networks, numerically
    differentiated; mean decrease in impurity for RF and GBRT."""
    chars = C.CHARACTERISTICS
    res = {}
    for name, refits in store.items():
        tag = f"refit{splits[-1]['refit']}"
        if tag not in refits:
            continue
        obj = joblib.load(refits[tag])
        mdl, cols = obj["model"], obj["cols"]
        if name.startswith("NN"):
            tr = ds[ds["date"].isin(splits[-1]["train"])]
            X = tr[cols].to_numpy(float)
            if len(X) > 4000:
                X = X[np.random.default_rng(0).choice(len(X), 4000, replace=False)]
            h = 1e-3
            g2 = np.zeros(X.shape[1])
            for j in range(X.shape[1]):
                Xp, Xm = X.copy(), X.copy()
                Xp[:, j] += h
                Xm[:, j] -= h
                d = (mdl.predict(Xp) - mdl.predict(Xm)) / (2 * h)
                g2[j] = float(np.sum(d ** 2))
            imp = pd.Series(g2, index=cols)
        elif name in ("RF", "GBRT+H"):
            fi = getattr(mdl, "feature_importances_", None)
            if fi is None:
                continue
            imp = pd.Series(np.asarray(fi, float), index=cols)
        else:
            continue
        agg = imp.groupby([c.split("__")[0] for c in imp.index]).sum()
        tot = agg.sum()
        res[name] = (agg / tot if tot > 0 else agg).reindex(chars)
    return pd.DataFrame(res).reindex(chars)


def marginal_curves(cfg: C.RunConfig, ds: pd.DataFrame, store: dict,
                    splits: list[dict], top_chars: list[str], models: list[str]) -> pd.DataFrame:
    grid = np.linspace(-1, 1, 21)
    rows = []
    tag = f"refit{splits[-1]['refit']}"
    for name in models:
        if tag not in store.get(name, {}):
            continue
        obj = joblib.load(store[name][tag])
        mdl, cols = obj["model"], obj["cols"]
        te = ds[ds["date"].isin(splits[-1]["test"])]
        if len(te) == 0:
            continue
        X0 = te[cols].to_numpy(float).mean(axis=0, keepdims=True)
        for c in top_chars:
            idx = [i for i, col in enumerate(cols)
                   if col.split("__")[0] == c and col.endswith("__const")]
            if not idx:
                continue
            Xg = np.repeat(X0, len(grid), axis=0)
            Xg[:, idx[0]] = grid
            try:
                yh = mdl.predict(Xg)
            except Exception:
                continue
            for v, p in zip(grid, yh):
                rows.append({"model": name, "characteristic": c, "x": v, "pred": p})
    return pd.DataFrame(rows)


def run(asset_class: str, cfg: C.RunConfig) -> dict:
    out = cfg.out("phase4")
    from phase3_models import make_splits

    ds = pd.read_csv(os.path.join(cfg.out("phase2"), "dataset.csv"), parse_dates=["date"])
    preds = pd.read_csv(os.path.join(cfg.out("phase3"), "predictions.csv"),
                        parse_dates=["date"])
    tp = preds[preds["is_test"]].copy()
    models = [m for m in MODELS_ORDER if m in tp.columns and tp[m].notna().any()]

    acc = accuracy_table(tp, models, cfg)
    yr = by_year(tp, models)
    dm = dm_matrix(tp, models)

    splits = make_splits(np.sort(ds["date"].unique()), cfg)
    store = _load_refits(cfg)
    vi = variable_importance(cfg, ds, store, splits, models)
    alt = ssd_and_mdi(cfg, ds, store, splits)

    rank = vi.mean(axis=1).sort_values(ascending=False)
    top_chars = list(rank.head(6).index)
    mc = marginal_curves(cfg, ds, store, splits, top_chars, models)

    acc.to_csv(os.path.join(out, "r2_oos.csv"))
    yr.to_csv(os.path.join(out, "r2_by_year.csv"))
    dm.to_csv(os.path.join(out, "diebold_mariano.csv"))
    vi.to_csv(os.path.join(out, "variable_importance_r2.csv"))
    alt.to_csv(os.path.join(out, "variable_importance_ssd_mdi.csv"))
    mc.to_csv(os.path.join(out, "marginal_relationships.csv"), index=False)

    # ---- figures
    fig, ax = plt.subplots(figsize=(9, 4))
    acc[["all", "cross_sectional", "large", "small"]].plot.bar(ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("$R^2_{oos}$ (%)")
    ax.set_title(f"{asset_class}: out-of-sample predictive $R^2$")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_r2_oos.png"), dpi=130)
    plt.close(fig)

    if not vi.dropna(how="all").empty:
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(vi.fillna(0).to_numpy(), aspect="auto", cmap="Blues")
        ax.set_xticks(range(vi.shape[1]), vi.columns, rotation=90)
        ax.set_yticks(range(vi.shape[0]), vi.index)
        ax.set_title(f"{asset_class}: variable importance (share of $R^2$ loss)")
        fig.colorbar(im, ax=ax, shrink=0.7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_variable_importance.png"), dpi=130)
        plt.close(fig)

    if not mc.empty:
        sel = [m for m in ("GBRT+H", "RF", "NN3", "ENet+H") if m in set(mc["model"])][:4]
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
        for ax, c in zip(axes.ravel(), top_chars):
            for m in sel:
                d = mc[(mc["model"] == m) & (mc["characteristic"] == c)]
                if len(d):
                    ax.plot(d["x"], d["pred"], label=m)
            ax.set_title(c, fontsize=9)
            ax.axhline(0, color="k", lw=0.6)
        axes.ravel()[0].legend(fontsize=7)
        fig.suptitle(f"{asset_class}: marginal relationship with expected excess return")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_marginal_relationships.png"), dpi=130)
        plt.close(fig)

    best = acc["all"].idxmax()
    best_xs = acc["cross_sectional"].idxmax()
    rep = {
        "asset_class": asset_class,
        "models_evaluated": models,
        "r2_oos_percent": acc.round(4).to_dict(orient="index"),
        "market_level_share_of_sq_returns": market_level_share(tp),
        "best_model": best,
        "best_r2_oos_percent": float(acc.loc[best, "all"]),
        "best_model_cross_sectional": best_xs,
        "best_cross_sectional_r2_percent": float(acc.loc[best_xs, "cross_sectional"]),
        "dm_vs_best": {m: diebold_mariano(tp[["date", "y", m, best]], m, best)
                       for m in models if m != best},
        "top_characteristics": {k: float(v) for k, v in rank.head(10).items()},
        "r2_by_year_percent": yr.round(4).to_dict(orient="index"),
    }
    io.save_json(rep, os.path.join(out, "phase4_report.json"))
    print(f"[phase4:{asset_class}] best={best} R2_oos={rep['best_r2_oos_percent']:.3f}% "
          f"| best cross-sectional={best_xs} {rep['best_cross_sectional_r2_percent']:.3f}% | "
          f"top signals: {', '.join(list(rank.head(5).index))}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-class", choices=["stocks", "forex", "both"], default="both")
    a = ap.parse_args()
    for c in (["stocks", "forex"] if a.asset_class == "both" else [a.asset_class]):
        run(c, C.RunConfig(asset_class=c))


if __name__ == "__main__":
    main()
