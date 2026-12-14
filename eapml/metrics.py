"""Evaluation statistics from Sections 2.8-2.9 of Gu, Kelly and Xiu (2020)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def r2_oos(y: np.ndarray, yhat: np.ndarray) -> float:
    """Equation (19). The denominator is the sum of squared excess returns
    *without demeaning* -- the benchmark forecast is zero, not the historical
    mean."""
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    m = np.isfinite(y) & np.isfinite(yhat)
    if m.sum() == 0:
        return np.nan
    denom = np.sum(y[m] ** 2)
    if denom <= 0:
        return np.nan
    return float(1.0 - np.sum((y[m] - yhat[m]) ** 2) / denom)


def r2_oos_cross_sectional(df: pd.DataFrame, pred_col: str, y_col: str = "y") -> float:
    """R^2 computed after removing the period mean from both the target and the
    forecast, i.e. skill at ranking assets *within* a period.

    Equation (19) benchmarks against a zero forecast, so in a panel with a strong
    common factor its numerator and denominator are both dominated by the
    market-level component and the statistic rewards getting the market direction
    right. That is deliberate in the paper -- the macro interactions in z are
    there to be used -- but on a short test block it swamps the cross-sectional
    signal, so we report both.
    """
    d = df[["date", y_col, pred_col]].dropna()
    if len(d) == 0:
        return np.nan
    ybar = d.groupby("date")[y_col].transform("mean")
    pbar = d.groupby("date")[pred_col].transform("mean")
    yd = d[y_col] - ybar
    pd_ = d[pred_col] - pbar
    denom = float((yd ** 2).sum())
    if denom <= 0:
        return np.nan
    return float(1.0 - float(((yd - pd_) ** 2).sum()) / denom)


def market_level_share(df: pd.DataFrame, y_col: str = "y") -> float:
    """Fraction of the non-demeaned sum of squared targets attributable to the
    common period-level mean."""
    d = df[["date", y_col]].dropna()
    tot = float((d[y_col] ** 2).sum())
    if tot <= 0:
        return np.nan
    ybar = d.groupby("date")[y_col].transform("mean")
    return float(1.0 - float(((d[y_col] - ybar) ** 2).sum()) / tot)


def newey_west_se(x: np.ndarray, lags: int | None = None) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    e = x - x.mean()
    gamma0 = float(e @ e / n)
    var = gamma0
    for L in range(1, min(lags, n - 1) + 1):
        g = float(e[L:] @ e[:-L] / n)
        var += 2.0 * (1.0 - L / (lags + 1.0)) * g
    var = max(var, 0.0)
    return float(np.sqrt(var / n))


def diebold_mariano(df: pd.DataFrame, col_a: str, col_b: str, y_col: str = "y") -> dict:
    """Equation (20): cross-sectionally averaged squared-error differences,
    then a Newey-West t-statistic on that single time series. Positive DM means
    model B forecasts better than model A."""
    d = df.copy()
    d["ea2"] = (d[y_col] - d[col_a]) ** 2
    d["eb2"] = (d[y_col] - d[col_b]) ** 2
    ts = d.groupby("date").apply(lambda g: (g["ea2"] - g["eb2"]).mean(), include_groups=False)
    ts = ts.dropna().to_numpy()
    if len(ts) < 3:
        return {"dm": np.nan, "pval": np.nan, "n_periods": len(ts)}
    se = newey_west_se(ts)
    dm = float(ts.mean() / se) if se and np.isfinite(se) and se > 0 else np.nan
    from scipy import stats
    p = float(2 * (1 - stats.norm.cdf(abs(dm)))) if np.isfinite(dm) else np.nan
    return {"dm": dm, "pval": p, "n_periods": int(len(ts))}


def portfolio_stats(ret: pd.Series, periods_per_year: int) -> dict:
    r = pd.Series(ret).dropna().astype(float)
    if len(r) < 2:
        return {k: np.nan for k in
                ("mean_ann", "vol_ann", "sharpe", "max_dd", "max_1p_loss", "skew", "n")}
    mean_ann = float(r.mean() * periods_per_year)
    vol_ann = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    curve = (1.0 + r).cumprod()
    dd = float((curve / curve.cummax() - 1.0).min())
    return {
        "mean_ann": mean_ann,
        "vol_ann": vol_ann,
        "sharpe": float(mean_ann / vol_ann) if vol_ann > 0 else np.nan,
        "max_dd": dd,
        "max_1p_loss": float(r.min()),
        "skew": float(r.skew()),
        "n": int(len(r)),
    }


def turnover(weights: pd.DataFrame) -> float:
    """Average one-sided turnover across rebalances; weights indexed by date,
    columns = assets."""
    w = weights.fillna(0.0)
    if len(w) < 2:
        return np.nan
    return float(w.diff().abs().sum(axis=1).iloc[1:].mean())
