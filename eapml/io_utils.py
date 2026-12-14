"""Loading the two input folders into a common long-format bar frame."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from . import config as C


def _norm(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df = df.rename(columns={time_col: "date"})
    df["date"] = pd.to_datetime(df["date"], utc=True, format="mixed").dt.tz_localize(None)
    keep = ["date", "open", "high", "low", "close", "volume"]
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[keep].dropna(subset=["date", "close"]).sort_values("date")
    df = df[df["close"] > 0]
    return df.drop_duplicates("date").reset_index(drop=True)


def load_stock_bars() -> pd.DataFrame:
    """Daily bars for the NSE equity universe (index file excluded)."""
    rows = []
    for path in sorted(glob.glob(os.path.join(C.STOCK_DIR, "*.csv"))):
        sym = os.path.splitext(os.path.basename(path))[0]
        if sym in C.STOCK_EXCLUDE:
            continue
        df = pd.read_csv(path)
        if "datetime" not in df.columns:
            continue
        df = _norm(df, "datetime")
        df["asset"] = sym
        rows.append(df)
    if not rows:
        raise FileNotFoundError(f"no equity CSVs under {C.STOCK_DIR}")
    return pd.concat(rows, ignore_index=True)


def load_stock_benchmark() -> pd.DataFrame | None:
    path = os.path.join(C.STOCK_DIR, "NIFTY50.csv")
    if not os.path.exists(path):
        return None
    return _norm(pd.read_csv(path), "datetime")


def load_forex_bars() -> pd.DataFrame:
    """Daily bars for every FX pair folder under input/ (phase1/ is skipped)."""
    rows = []
    for d in sorted(os.listdir(C.FOREX_DIR)):
        sub = os.path.join(C.FOREX_DIR, d)
        if not os.path.isdir(sub) or d.startswith((".", "_")) or d == "phase1":
            continue
        path = os.path.join(sub, f"{d}_1D.csv")
        if not os.path.exists(path):
            cand = glob.glob(os.path.join(sub, "*_1D.csv"))
            if not cand:
                continue
            path = cand[0]
        df = pd.read_csv(path)
        if "time" not in df.columns:
            continue
        df = df.rename(columns={"tick_volume": "volume"})
        df = _norm(df, "time")
        df["asset"] = d
        rows.append(df)
    if not rows:
        raise FileNotFoundError(f"no FX CSVs under {C.FOREX_DIR}")
    return pd.concat(rows, ignore_index=True)


def load_bars(asset_class: str) -> pd.DataFrame:
    return load_stock_bars() if asset_class == "stocks" else load_forex_bars()


def save_json(obj, path: str) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return o.isoformat()
        return str(o)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=default)
