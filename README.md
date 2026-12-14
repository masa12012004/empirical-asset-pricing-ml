# Empirical Asset Pricing via Machine Learning — NSE Equities & FX

A full, from-scratch replication of **Gu, Kelly and Xiu (2020), _"Empirical Asset
Pricing via Machine Learning"_** (Chicago Booth WP 18-04 / _Review of Financial
Studies_ 33:5) on two panels the original paper never touched: **100 NSE Indian
equities** and **11 FX majors and crosses**.

Thirteen models, 168 interacted features, expanding-window annual refits, and the
paper's own evaluation battery — out-of-sample R², modified Diebold–Mariano tests,
zero-out variable importance, and decile long–short portfolios.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Paper](https://img.shields.io/badge/replicates-Gu%2C%20Kelly%20%26%20Xiu%20(2020)-b31b1b.svg)](https://doi.org/10.1093/rfs/hhaa009)
[![Models](https://img.shields.io/badge/models-13-success.svg)](#the-model-zoo)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The headline finding

> **Cross-sectional ranking works on NSE equities and does not work on FX — and
> on both panels, every neural network is beaten by a linear model or a tree.**

| | NSE equities (monthly) | FX (weekly) |
|---|---|---|
| Best R²<sub>oos</sub>, eq. (19) | **GBRT+H, 5.589%** | GLM+H, 0.125% |
| Best **cross-sectional** R²<sub>oos</sub> | RF, 0.523% | GLM+H, **−0.016%** |
| Best long–short Sharpe | **OLS3+H, 1.47** | OLS3+H, **−0.23** |
| Equal-weighted buy-and-hold Sharpe | 0.74 | 0.60 |
| Best neural net | NN5, 2.944% | NN5, −0.461% |
| Worst model on the panel | **NN1, −20.6%** | NN1, −12.3% |

On the equity panel the best model roughly **doubles the buy-and-hold Sharpe**
(1.47 vs 0.74). On FX, *every single long–short Sharpe is negative* across all
thirteen models — the honest answer is that there is no cross-sectional FX edge at
this horizon in this data, and the pipeline says so rather than searching until
something passes.

### ⚠️ Read the headline R² correctly — this is the most important caveat here

The 5.589% figure is **not** comparable to the paper's 0.33–0.40%, and this repo
is explicit about why. Equation (19) benchmarks against a *zero* forecast with no
demeaning, so it rewards getting the market's common direction right as well as
ranking assets. In this equity panel **31.0%** of the non-demeaned sum of squared
returns *is* the common period-level mean.

Remove it and the best model's 5.589% collapses to **≈0.5%** — *that* is the
number comparable to the paper. Both columns are reported side by side everywhere,
and `phase4_evaluate.py` computes both by construction.

The large value was audited for leakage rather than assumed benign:
`max |y − exret_{t+1}| = 0` on the realigned panel, and no feature correlates with
the target above 0.10. It is a property of the statistic on a short, trending,
strongly factor-driven panel — not a bug, and not an edge.

---

## Results

### Predictive accuracy — all 13 models, 4 subsamples

<p align="center"><img src="output/stocks/phase4/fig_r2_oos.png" width="880" alt="Out-of-sample predictive R-squared by model, NSE equity panel: all, cross-sectional, large and small subsamples"></p>

Four bars per model: the full panel, the cross-sectional (demeaned) variant, and
large/small subsamples split on dollar-volume terciles. **GBRT+H** and **NN5** are
the only two models positive on all four slices, and GBRT+H is far the stronger.
**NN1** is catastrophic at −20.6%, and the nets then improve monotonically with
depth — −20.6, −6.6, −3.3, −0.8, +2.9 for NN1→NN5 — consistent with the paper's
finding that shallow nets underfit this problem, but here even NN5 never takes
the lead.

The FX equivalent (`output/forex/phase4/fig_r2_oos.png`) is a wall of near-zero
and negative bars. That is the result, not a failed run.

### Long–short portfolios, out-of-sample

<p align="center"><img src="output/stocks/phase5/fig_cumulative_long_short.png" width="880" alt="Cumulative out-of-sample long-short decile spread portfolios versus equal-weighted universe, NSE equities"></p>

Decile sorts on predicted excess return, rebalanced monthly, 2023-08 → 2026-09.
The dashed line is the equal-weighted universe. **OLS3+H** (orange) and **RF**
(pink) finish above it with materially lower drawdown: OLS3+H returns 22.0% p.a.
at 15.0% vol, max drawdown −7.4%, against a −9.7% to −22.2% drawdown for the
weaker models. Note that **ENet+H is the only model that ends below where it
started** — the ranking of models by Sharpe is not the ranking by R².

### Does the signal actually rank? The monotonicity check

<p align="center"><img src="output/stocks/phase5/fig_bucket_monotonicity.png" width="700" alt="Mean realised excess return by prediction decile, OLS3+H, NSE equities - a near-monotone staircase"></p>

Mean realised excess return by predicted decile. A long–short spread can be
produced by two extreme buckets while everything between them is noise — this
chart is the check. It rises from **0.20%/month in bucket 1 to 2.04% in bucket
10**, a 10× spread, and the trend across buckets is clearly upward.

It is **not** cleanly monotone, and the chart is shown rather than a single
rank-correlation number so that is visible: bucket 4 dips below bucket 3, and
buckets 6–8 drift down before 9 and 10 jump. So the forecast genuinely orders the
cross-section at the extremes and in aggregate, while the **middle deciles are
close to indistinguishable from each other** — which is what 37 test periods of
monthly data should be expected to resolve, and no more.

### Which characteristics carry the signal

<p align="center"><img src="output/stocks/phase4/fig_variable_importance.png" width="880" alt="Variable importance by reduction in panel out-of-sample R-squared, NSE equities"></p>

Importance is the **reduction in panel R²<sub>oos</sub> from zeroing one
characteristic** — all seven of its state interactions — with the fitted model
held fixed. For the neural nets this is supplemented by SSD (Dimopoulos et al.,
1995, numerically differentiated) and by mean decrease in impurity for the trees,
since SSD is undefined for non-differentiable models.

| panel | top signals |
|---|---|
| NSE equities | `zerovol`, `mom1m`, `retvol`, `mom12_1`, `ill`, `dolvol` |
| FX | `dolvol`, `mom6_12`, `mom36`, `dist_ma`, `retvol`, `ill` |

Both panels load on the **momentum / volatility / liquidity** families the paper
identifies as dominant — reached independently here, on different markets, with a
disjoint characteristic set. Marginal-relationship curves for the leading
characteristics are in `fig_marginal_relationships.png`.

---

## Method

### Panels

| | Stocks | FX |
|---|---|---|
| Universe | 100 NSE equities (`NIFTY50` excluded as benchmark) | 11 majors and crosses |
| Raw bars | 227,427 daily | 28,514 daily |
| Prediction period | **monthly** (as in the paper) | **weekly** |
| Panel | 120 periods, 11,008 obs | 521 periods, 5,731 obs |
| Span | 2016-10-31 → 2026-09-30 | 2016-08-14 → 2026-08-02 |
| Sort buckets | deciles (10) | terciles (3) |
| Test block | 3,574 obs / 37 periods / 4 refits | 1,716 obs / 156 periods / 3 refits |

FX runs **weekly** because 11 pairs over 10 years gives ~120 monthly periods and a
cross-section of 11 — too thin to estimate 168 parameters or to sort into deciles.
Calendar horizons are held constant across panels: "12-month momentum" means 52
weeks on FX and 12 months on equities.

**The two asset classes are kept entirely separate at every step** — separate
panels, cross-sections, characteristic rankings, state variables, hyperparameter
choices, fitted models, portfolios and results. Nothing is ever pooled.

### Features — equation (21)

24 price/volume characteristics `c_{i,t}` in five families (momentum/reversal,
realised moments, range, liquidity, market exposure, price level), each
**cross-sectionally ranked into [−1, 1] period by period** per the paper's
footnote 29, with missing values imputed at the cross-sectional median.

6 state variables `x_t` plus a constant, built from each panel's **own**
cross-section — universe momentum, realised variance, drawdown, cross-sectional
dispersion, breadth, average pairwise correlation — each standardised on an
**expanding window so nothing looks ahead**.

```
z_{i,t} = x_t ⊗ c_{i,t}        24 × 7 = 168 features
y       = exret_{i,t+1}
```

### The model zoo

Thirteen models, with `+H` denoting the **Huber objective** of Section 2.1 (ξ set
to a high quantile of `|y|`):

| family | models | detail |
|---|---|---|
| Linear | `OLS+H`, `OLS3+H`, `ENet+H` | proximal-gradient Huber regression, elastic-net penalty |
| Dimension reduction | `PLS`, `PCR` | reduction before a linear fit |
| Generalised linear | `GLM+H` | order-2 spline expansion (2 knots) per covariate, **group lasso** so a covariate enters with all basis terms or none (§2.3) |
| Trees | `RF`, `GBRT+H` | §2.4 |
| Neural | `NN1`–`NN5` | ReLU, geometric-pyramid widths 32-16-8-4-2, Adam, early stopping, L2, forecasts averaged over 5 seeds (§2.5) |

`OLS3+H` is the paper's three-covariate benchmark. The paper preselects size,
value and momentum; size and value are not derivable from OHLCV, so this uses the
three signal *families* the paper finds dominant — **momentum, volatility,
liquidity** (`mom12_1`, `retvol`, `dolvol`). It then goes on to post the best
long–short Sharpe on the equity panel, which is itself the finding: a
three-variable linear model beat every neural network.

### Validation — the part worth auditing

Sample splitting follows §2.1 and §3.1 and is the reason the numbers above are
worth reading:

- **50% train / 20% validation / 30% test**, refit **annually**
- the training window **expands** by one year per refit; the validation window is
  fixed-length and **rolls forward to stay adjacent to the test block**
- hyperparameters are chosen on the **validation objective, never by
  cross-validation** — temporal ordering is preserved end to end
- the model is then refit on train+validation with those hyperparameters before it
  predicts the untouched test block

Equity refit schedule, as written to `phase3_report.json`:

| refit | train ends | validation | test |
|---|---|---|---|
| 0 | 2021-08 | 2021-09 → 2023-07 | 2023-08 → 2024-07 |
| 1 | 2022-08 | 2022-09 → 2024-07 | 2024-08 → 2025-07 |
| 2 | 2023-08 | 2023-09 → 2025-07 | 2025-08 → 2026-07 |
| 3 | 2024-08 | 2024-09 → 2026-07 | 2026-08 → 2026-08 |

### Evaluation

- **R²<sub>oos</sub>**, eq. (19) — and the cross-sectional variant, always
  reported together (see the caveat above)
- **modified Diebold–Mariano**, eq. (20) — cross-sectionally averaged squared
  error differences, Newey–West t-statistic on that single series. On equities the
  best model is significantly more accurate at 5% than **5 of 12** competitors; on
  FX, **8 of 12**
- R²<sub>oos</sub> within large/small subsamples and **by test year**
- **zero-out variable importance**, SSD, MDI, marginal relationship curves
- decile/tercile sorts: equal- and size-weighted bucket returns, long–short spread,
  annualised return, volatility, Sharpe, max drawdown, worst single period,
  one-sided turnover of the long leg
- a bottom-up **market-timing** strategy holding the equal-weighted universe only
  when the average forecast is positive

> **A null result reported as a null result:** timing is vacuous for 9 of 13 equity
> models — their average forecast was positive in *every* test period, so the timed
> strategy never went to cash and its "Sharpe" is just the buy-and-hold figure.
> `RESULTS.md` labels these explicitly rather than presenting 0.745 thirteen times
> as thirteen findings.

---

## Reproduce

```bash
git clone https://github.com/masa12012004/empirical-asset-pricing-ml.git
cd empirical-asset-pricing-ml
pip install -r requirements.txt

# point at your own panels (see data/README.md for the required schema)
export EAPML_STOCK_DIR=/path/to/nse/daily
export EAPML_FOREX_DIR=/path/to/fx/daily

python run_all.py
```

| command | effect |
|---|---|
| `python run_all.py` | both panels, full hyperparameter grids |
| `python run_all.py --fast` | shrunken grids, ~5 min per asset class |
| `python run_all.py --asset-class stocks` | one panel only |
| `python run_all.py --from-phase 4` | reuse earlier phases' artefacts |
| `python phase3_models.py --asset-class forex` | a single phase |

LightGBM supplies the Huber-objective boosted trees; without it the code falls
back to scikit-learn's `GradientBoostingRegressor(loss="huber")`. Everything lands
in `output/<asset_class>/phase<N>/`, and `run_all.py` regenerates `RESULTS.md`.

**Price data is not redistributed here** — see [`data/README.md`](data/README.md)
for the exact schema, the universe, and every Phase-1 hygiene rule, so the study
can be replicated on an equivalent panel.

---

## What differs from the paper, and why

These are **data constraints, not modelling choices**, and each one changes how the
numbers should be read. They are stated up front rather than buried, because a
replication that hides its deviations is not a replication.

1. **No accounting characteristics.** The paper uses 94, of which 61 are annual
   accounting items (book-to-market, operating profitability, asset growth…). Only
   OHLCV is available, so the set is 24 price/volume signals. The paper's own
   finding is that price-based signals dominate, so the most informative block
   survives — but the feature set is a strict subset and absolute R² values are
   **not comparable to its Table 1**.
2. **No Welch–Goyal macro series.** The eight macro predictors are replaced by six
   state variables built from each panel's own cross-section. They play the same
   role in `z = x ⊗ c`, but they are not the paper's series.
3. **No risk-free series.** A constant 6.5% p.a. proxy for equities; zero for FX,
   where long-spot excess return omits the interest differential. **FX results are
   spot-return results, not carry-inclusive excess returns** — and carry is the
   single largest omitted FX premium, which is a live alternative explanation for
   the negative FX finding.
4. **168 features, not 920.** With ~11k equity and ~5.7k FX observations, 920
   would be hopeless. The observations-to-parameters ratio is roughly comparable to
   the paper's.
5. **Ten years, not sixty.** Three to four annual refits instead of thirty.
   Test-sample statistics carry correspondingly wide standard errors; a Sharpe
   estimated on three years of a weekly panel is a noisy number, and **the
   Diebold–Mariano p-values are the more reliable comparison**.
6. **No transaction costs.** Phase 5 reports gross returns **plus turnover**, so
   costs can be imposed afterwards. The long leg turns over ~0.99–1.25× per month,
   so at Indian equity costs this is material and the Sharpe figures above are an
   upper bound.
7. **The headline R² is not what it looks like.** See the deflation note above.
8. **100 large-cap NSE names** — a survivorship-prone, pre-filtered universe, the
   opposite of the paper's deliberate choice to keep the largest possible pool. The
   large/small split here is *within* the Nifty 100, not market-wide. **Every
   equity figure should be read as an upper bound** until membership is rebuilt
   point-in-time from NSE constituent archives.

### What I would check first, as a reviewer

Stated plainly, because these are the weakest joints and a reader will find them
anyway: **(a)** the survivorship bias in caveat 8, which likely inflates the equity
long–short spread; **(b)** whether OLS3+H's 1.47 Sharpe survives realistic Indian
transaction costs at ~1× monthly turnover; **(c)** whether the 4-refit test block
is long enough to distinguish 1.47 from 0.74 — on 37 monthly periods the standard
error on a Sharpe estimate is roughly 0.3, so it is suggestive, not settled.

---

## Repository layout

```
.
├── run_all.py                    driver for all five phases, regenerates RESULTS.md
├── phase1_build_panels.py        ingest, QC, panel construction, excess returns
├── phase2_features.py            24 characteristics, 6 state variables, z = x ⊗ c
├── phase3_models.py              the 13-model zoo, expanding-window refits
├── phase4_evaluate.py            R²_oos, Diebold–Mariano, variable importance
├── phase5_portfolios.py          bucket sorts, long–short spreads, timing
├── eapml/
│   ├── config.py                 paths, characteristic list, per-class settings
│   ├── io_utils.py               panel loaders
│   ├── metrics.py                R²_oos, Diebold–Mariano, portfolio statistics
│   └── models.py                 the thirteen estimators
├── data/README.md                required input schema (data not redistributed)
├── output/<stocks|forex>/phase<1..5>/
│   ├── phase<N>_report.json      every count, split and hyperparameter chosen
│   ├── r2_oos.csv, r2_by_year.csv, diebold_mariano.csv
│   ├── variable_importance_*.csv, marginal_relationships.csv
│   ├── portfolio_performance.csv, long_short_returns.csv
│   └── fig_*.png                 the figures above
└── RESULTS.md                    generated write-up of both panels
```

Committed `output/` holds the **reports, tables and figures** so every number
above is checkable without running anything. The large intermediates — panels,
feature matrices, predictions and ~90 MB of pickled per-refit models — are
gitignored and regenerated by `run_all.py`.

---

## Reference

Gu, S., Kelly, B., and Xiu, D. (2020). *Empirical Asset Pricing via Machine
Learning.* The Review of Financial Studies, 33(5), 2223–2273.
[doi:10.1093/rfs/hhaa009](https://doi.org/10.1093/rfs/hhaa009)

Supporting methods: Dimopoulos et al. (1995) for SSD sensitivity; Diebold and
Mariano (1995) with the Newey–West correction for forecast comparison.

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice.** This is a research replication on historical data.
Every figure is gross of transaction costs and carries the caveats above.
