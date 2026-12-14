"""Configuration for the Gu-Kelly-Xiu (2020) replication on local data.

Two asset classes are kept completely separate end to end: separate panels,
separate characteristic cross-sections, separate state variables, separate
model fits, separate results. Nothing is ever pooled across classes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(ROOT)

# Data locations resolve in this order:
#   1. the EAPML_STOCK_DIR / EAPML_FOREX_DIR environment variables
#   2. ./data/stocks and ./data/forex inside the repository (the layout a
#      fresh clone should use -- see data/README.md)
#   3. ../data/1D and ../input, the original in-place layout
# so the pipeline runs unchanged whether it is cloned standalone or sits in
# its original parent project.
def _resolve(env_var: str, in_repo: str, legacy: str) -> str:
    override = os.environ.get(env_var)
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if os.path.isdir(in_repo):
        return in_repo
    return legacy


STOCK_DIR = _resolve(
    "EAPML_STOCK_DIR",
    os.path.join(ROOT, "data", "stocks"),
    os.path.join(PROJECT_ROOT, "data", "1D"),
)
FOREX_DIR = _resolve(
    "EAPML_FOREX_DIR",
    os.path.join(ROOT, "data", "forex"),
    os.path.join(PROJECT_ROOT, "input"),
)
OUTPUT_DIR = os.environ.get("EAPML_OUTPUT_DIR") or os.path.join(ROOT, "output")

# Index / benchmark file inside STOCK_DIR that is not a tradable constituent.
STOCK_EXCLUDE = {"NIFTY50"}

# 24 price/volume characteristics, c_{i,t}. Accounting characteristics from the
# paper (book-to-market, operating profitability, ...) are not derivable from
# OHLCV and are documented as absent in the README.
CHARACTERISTICS = [
    "mom1m",      # short-term reversal
    "mom2_6",
    "mom6_12",
    "mom12_1",    # 12-month momentum, skipping most recent period
    "mom36",      # long-term reversal
    "chmom",      # change in 6-period momentum
    "maxret",
    "minret",
    "retvol",
    "idiovol",
    "beta",
    "betasq",
    "ill",        # Amihud illiquidity
    "dolvol",
    "turn",
    "std_turn",
    "zerovol",
    "baspread",
    "ms_52w",     # price relative to 52-period high
    "dist_ma",
    "retskew",
    "retkurt",
    "rng",
    "gap",
]

# State variables x_t, built from each asset class's own cross-section (the
# Welch-Goyal macro series are unavailable offline). "const" gives the
# un-interacted characteristic block in z = x (x) c.
STATE_VARS = ["const", "mkt_mom12", "mkt_var", "mkt_dd", "xs_disp", "breadth", "avg_corr"]

# OLS-3 analogue. The paper preselects size, value and momentum; value is not
# available here, so we use the three signal families the paper identifies as
# dominant: momentum, volatility and liquidity.
OLS3_CHARS = ["mom12_1", "retvol", "dolvol"]


@dataclass
class AssetClassConfig:
    name: str
    freq: str                 # pandas resample rule for the prediction period
    periods_per_year: int
    rf_annual: float          # constant risk-free proxy; no T-bill series offline
    n_portfolios: int         # sort buckets in phase 5
    min_assets: int           # minimum cross-section width to keep a period
    label: str


STOCKS = AssetClassConfig(
    name="stocks",
    freq="ME",                # month end, as in the paper
    periods_per_year=12,
    rf_annual=0.065,          # ~India 10y / T-bill level over the sample
    n_portfolios=10,          # deciles
    min_assets=30,
    label="NSE equities (daily bars -> monthly panel)",
)

FOREX = AssetClassConfig(
    name="forex",
    freq="W-FRI",             # weekly; only 11 pairs, so a monthly panel is too short
    periods_per_year=52,
    rf_annual=0.0,            # long-spot excess return; carry is unobserved
    n_portfolios=3,           # terciles - a decile sort on 11 assets is meaningless
    min_assets=8,
    label="FX majors/crosses (daily bars -> weekly panel)",
)

ASSET_CLASSES = {"stocks": STOCKS, "forex": FOREX}


@dataclass
class SplitConfig:
    """Expanding-window scheme of Section 3.1: train / validation / test, refit
    annually, training window grows, validation window rolls forward."""
    train_frac: float = 0.50
    val_frac: float = 0.20
    refit_every_years: int = 1


@dataclass
class RunConfig:
    asset_class: str = "stocks"
    split: SplitConfig = field(default_factory=SplitConfig)
    seeds: tuple = (1, 2, 3, 4, 5)   # neural network ensembling across seeds
    huber_quantile: float = 0.999    # xi chosen per Appendix A as a data quantile
    fast: bool = False               # shrink hyperparameter grids

    def out(self, phase: str) -> str:
        p = os.path.join(OUTPUT_DIR, self.asset_class, phase)
        os.makedirs(p, exist_ok=True)
        return p

    @property
    def ac(self) -> AssetClassConfig:
        return ASSET_CLASSES[self.asset_class]
