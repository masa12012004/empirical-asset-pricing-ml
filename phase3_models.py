"""Phase 3 - Model estimation with an expanding-window, annually refitted design.

Implements the sample-splitting scheme of Sections 2.1 and 3.1: a training
sample that grows by one year at each refit, a validation sample of fixed length
that rolls forward to stay adjacent to the test block, and a test block that is
never used for either estimation or tuning. Hyperparameters are chosen by the
validation objective at every refit, so model complexity is allowed to change
through time.

Each asset class is fitted on its own panel, with its own cross-section, its own
state variables and its own hyperparameters. Nothing is shared between them.
"""
from __future__ import annotations

import argparse
import os
import time

import joblib
import numpy as np
import pandas as pd

from eapml import config as C
from eapml import io_utils as io
from eapml import models as M
from eapml.metrics import r2_oos


def make_splits(dates: np.ndarray, cfg: C.RunConfig) -> list[dict]:
    n = len(dates)
    sp = cfg.split
    ppy = cfg.ac.periods_per_year * sp.refit_every_years
    n_train0 = int(n * sp.train_frac)
    n_val = int(n * sp.val_frac)
    start = n_train0 + n_val
    splits, k = [], 0
    while start < n:
        tr_end = n_train0 + k * ppy
        va_end = tr_end + n_val
        te_end = min(va_end + ppy, n)
        if va_end >= n:
            break
        splits.append({
            "refit": k,
            "train": dates[:tr_end],
            "val": dates[tr_end:va_end],
            "test": dates[va_end:te_end],
        })
        k += 1
        start = te_end
    return splits


def _val_objective(y, yhat) -> float:
    e = np.asarray(y, float) - np.asarray(yhat, float)
    return float(np.mean(e ** 2))


def run(asset_class: str, cfg: C.RunConfig) -> pd.DataFrame:
    out = cfg.out("phase3")
    mdir = os.path.join(out, "models")
    os.makedirs(mdir, exist_ok=True)

    ds = pd.read_csv(os.path.join(cfg.out("phase2"), "dataset.csv"), parse_dates=["date"])
    meta = ["date", "asset", "y", "exret", "ret", "close", "dolvol"]
    feats = [c for c in ds.columns if c not in meta]
    ols3 = [f"{c}__{s}" for c in C.OLS3_CHARS for s in C.STATE_VARS]

    dates = np.sort(ds["date"].unique())
    splits = make_splits(dates, cfg)
    if not splits:
        raise RuntimeError("panel too short for the requested split")

    specs = M.model_specs(fast=cfg.fast, seeds=cfg.seeds)
    preds = ds[meta].copy()
    for name in specs:
        preds[name] = np.nan

    chosen, timing = {}, {}
    for sp in splits:
        tr = ds[ds["date"].isin(sp["train"])]
        va = ds[ds["date"].isin(sp["val"])]
        te = ds[ds["date"].isin(sp["test"])]
        if len(te) == 0:
            continue
        tag = f"refit{sp['refit']}"
        print(f"  [{asset_class}] {tag}: train={len(tr)} val={len(va)} test={len(te)} "
              f"({pd.Timestamp(sp['test'][0]).date()} -> {pd.Timestamp(sp['test'][-1]).date()})")

        for name, (factory, grid, use_ols3) in specs.items():
            cols = ols3 if use_ols3 else feats
            Xtr, ytr = tr[cols].to_numpy(float), tr["y"].to_numpy(float)
            Xva, yva = va[cols].to_numpy(float), va["y"].to_numpy(float)
            Xte = te[cols].to_numpy(float)

            t0 = time.time()
            best, best_obj, best_p = None, np.inf, None
            for params in grid:
                try:
                    m = factory(params).fit(Xtr, ytr)
                    obj = _val_objective(yva, m.predict(Xva))
                except Exception as exc:                     # keep the sweep alive
                    print(f"      {name} {params} failed: {exc}")
                    continue
                if np.isfinite(obj) and obj < best_obj:
                    best, best_obj, best_p = m, obj, params
            if best is None:
                continue

            # refit on train+validation once the hyperparameters are fixed
            Xfull = np.vstack([Xtr, Xva])
            yfull = np.concatenate([ytr, yva])
            try:
                final = factory(best_p).fit(Xfull, yfull)
            except Exception:
                final = best

            preds.loc[te.index, name] = final.predict(Xte)
            chosen.setdefault(name, {})[tag] = {
                "params": best_p, "val_mse": best_obj,
                "fit_seconds": round(time.time() - t0, 1)}
            timing[name] = timing.get(name, 0.0) + (time.time() - t0)
            joblib.dump({"model": final, "cols": cols},
                        os.path.join(mdir, f"{name.replace('+', 'PLUS')}_{tag}.joblib"),
                        compress=3)

    test_dates = np.concatenate([sp["test"] for sp in splits])
    preds["is_test"] = preds["date"].isin(test_dates)
    tp = preds[preds["is_test"]]

    summary = {name: r2_oos(tp["y"], tp[name]) for name in specs if name in tp}
    preds.to_csv(os.path.join(out, "predictions.csv"), index=False)
    io.save_json({
        "asset_class": asset_class,
        "n_features": len(feats),
        "n_features_ols3": len(ols3),
        "splits": [{"refit": s["refit"],
                    "train_end": str(pd.Timestamp(s["train"][-1]).date()),
                    "val_range": [str(pd.Timestamp(s["val"][0]).date()),
                                  str(pd.Timestamp(s["val"][-1]).date())],
                    "test_range": [str(pd.Timestamp(s["test"][0]).date()),
                                   str(pd.Timestamp(s["test"][-1]).date())]}
                   for s in splits],
        "test_obs": int(len(tp)),
        "test_periods": int(tp["date"].nunique()),
        "chosen_hyperparameters": chosen,
        "seconds_per_model": {k: round(v, 1) for k, v in timing.items()},
        "r2_oos_percent": {k: (None if not np.isfinite(v) else round(100 * v, 4))
                           for k, v in summary.items()},
    }, os.path.join(out, "phase3_report.json"))

    print(f"[phase3:{asset_class}] test obs={len(tp)}; "
          f"best = " + max(((k, v) for k, v in summary.items() if np.isfinite(v)),
                           key=lambda kv: kv[1], default=("-", float("nan")))[0])
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-class", choices=["stocks", "forex", "both"], default="both")
    ap.add_argument("--fast", action="store_true", help="shrink the hyperparameter grids")
    a = ap.parse_args()
    for c in (["stocks", "forex"] if a.asset_class == "both" else [a.asset_class]):
        run(c, C.RunConfig(asset_class=c, fast=a.fast))


if __name__ == "__main__":
    main()
