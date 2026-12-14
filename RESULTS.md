# Results - Empirical Asset Pricing via Machine Learning

Replication of Gu, Kelly and Xiu (2020) on two local panels. The two asset
classes are estimated and evaluated **entirely separately** - separate
cross-sections, characteristics, state variables, hyperparameters, models and
portfolios. No number below mixes them.

## STOCKS - NSE equities (daily bars -> monthly panel)

- Universe: **100 assets**, 2016-10-31 to 2026-09-30 (120 months)
- Panel: 11,008 asset-period observations; 24 characteristics x 7 state variables = **168 features**
- Out-of-sample test block: 3,574 observations over 37 periods, 4 annual refits

### Predictive accuracy and portfolio performance

|        |   R2_oos % (eq.19) |   R2_oos % (cross-sec.) |   R2_oos % (large) |   R2_oos % (small) |   L/S Sharpe (EW) |   L/S ann. return |   L/S max DD |   Timing Sharpe |
|:-------|-------------------:|------------------------:|-------------------:|-------------------:|------------------:|------------------:|-------------:|----------------:|
| OLS+H  |             -2.152 |                  -3.067 |             -3.512 |             -1.088 |             0.944 |             0.161 |       -0.097 |           0.001 |
| OLS3+H |              0.092 |                   0.153 |             -1.428 |              1.692 |             1.467 |             0.22  |       -0.074 |          -0.113 |
| PLS    |             -2.532 |                  -1.35  |             -3.129 |             -0.816 |             0.894 |             0.173 |       -0.222 |           0.745 |
| PCR    |             -0.459 |                   0.272 |             -3.019 |              2.555 |             0.906 |             0.142 |       -0.217 |           0.745 |
| ENet+H |             -0.272 |                  -0.417 |             -1.64  |              1.105 |            -0.09  |            -0.016 |       -0.356 |           0.75  |
| GLM+H  |              2.409 |                  -0.016 |              1.413 |              4.11  |             0.744 |             0.102 |       -0.112 |           0.745 |
| RF     |             -1.786 |                   0.523 |             -2.757 |              0.56  |             1.324 |             0.243 |       -0.123 |           0.745 |
| GBRT+H |              5.589 |                   0.504 |              5.48  |              6.954 |             1.122 |             0.175 |       -0.124 |           0.745 |
| NN1    |            -20.612 |                 -15.034 |            -18.022 |            -21.684 |             0.717 |             0.089 |       -0.114 |           0.745 |
| NN2    |             -6.603 |                 -10.172 |             -7.299 |             -4.992 |             0.411 |             0.056 |       -0.132 |           0.745 |
| NN3    |             -3.308 |                  -3.445 |             -5.178 |              1.071 |             0.404 |             0.055 |       -0.217 |           1.081 |
| NN4    |             -0.754 |                  -3.102 |             -0.601 |              0.693 |             1.018 |             0.163 |       -0.167 |           0.745 |
| NN5    |              2.944 |                   0.223 |              2.019 |              5.424 |             0.763 |             0.12  |       -0.125 |           0.745 |

`R2_oos % (eq.19)` is the paper's statistic, benchmarked against a zero
forecast with no demeaning. In this panel **31.0%** of the
non-demeaned sum of squared returns is the common period-level mean, so that
column rewards getting the market direction right as well as ranking assets.
`R2_oos % (cross-sec.)` removes the period mean from target and forecast alike
and isolates cross-sectional skill. Read them together.

- Best model by $R^2_{oos}$ (eq. 19): **GBRT+H** at 5.589% per period
- Best model by cross-sectional $R^2_{oos}$: **RF** at 0.523% per period
- Best model by long-short Sharpe: **OLS3+H** at 1.47 (10-bucket sort)
- Equal-weighted buy-and-hold Sharpe for reference: 0.74
- Most influential characteristics: zerovol, mom1m, retvol, mom12_1, ill, dolvol
- Market timing is a null result for 9 of 13 models: their average forecast was positive in every test period, so the timed strategy never went to cash and its Sharpe is just the buy-and-hold Sharpe. Treat a `Timing Sharpe` equal to the buy-and-hold figure as "no timing taken", not as skill.

- Modified Diebold-Mariano: the best model's forecasts are significantly more accurate (5%) than **5 of 12** competitors

Figures and tables: `output/stocks/phase4/`, `output/stocks/phase5/`.

## FOREX - FX majors/crosses (daily bars -> weekly panel)

- Universe: **11 assets**, 2016-08-14 to 2026-08-02 (521 weeks)
- Panel: 5,731 asset-period observations; 24 characteristics x 7 state variables = **168 features**
- Out-of-sample test block: 1,716 observations over 156 periods, 3 annual refits

### Predictive accuracy and portfolio performance

|        |   R2_oos % (eq.19) |   R2_oos % (cross-sec.) |   R2_oos % (large) |   R2_oos % (small) |   L/S Sharpe (EW) |   L/S ann. return |   L/S max DD |   Timing Sharpe |
|:-------|-------------------:|------------------------:|-------------------:|-------------------:|------------------:|------------------:|-------------:|----------------:|
| OLS+H  |             -8.442 |                 -11.232 |             -7.697 |             -8.874 |            -1.536 |            -0.119 |       -0.293 |           0.494 |
| OLS3+H |             -1.739 |                  -2.32  |             -2.663 |             -1.174 |            -0.226 |            -0.017 |       -0.144 |           0.46  |
| PLS    |             -0.666 |                  -1.058 |             -0.511 |             -1.447 |            -0.304 |            -0.027 |       -0.168 |           0.532 |
| PCR    |             -0.104 |                  -0.302 |              0.112 |             -0.494 |            -0.766 |            -0.062 |       -0.209 |           0.596 |
| ENet+H |             -0.077 |                  -0.117 |              0.008 |             -0.208 |            -0.824 |            -0.071 |       -0.256 |           0.535 |
| GLM+H  |              0.126 |                  -0.016 |              0.259 |             -0.112 |            -0.758 |            -0.053 |       -0.192 |           0.596 |
| RF     |             -0.427 |                  -0.472 |             -0.073 |             -0.98  |            -0.38  |            -0.03  |       -0.196 |           0.47  |
| GBRT+H |             -0.643 |                  -0.64  |             -0.176 |             -1.241 |            -0.26  |            -0.022 |       -0.169 |           0.409 |
| NN1    |            -12.332 |                 -14.265 |            -13.262 |            -10.111 |            -1.236 |            -0.088 |       -0.235 |           0.599 |
| NN2    |             -4.292 |                  -5.065 |             -4.801 |             -4.038 |            -1.849 |            -0.112 |       -0.305 |          -0.219 |
| NN3    |             -1.923 |                  -2.48  |             -2.954 |             -1.535 |            -1.031 |            -0.076 |       -0.239 |           0.417 |
| NN4    |             -2.876 |                  -3.014 |             -2.961 |             -3.267 |            -0.809 |            -0.062 |       -0.163 |          -0.119 |
| NN5    |             -0.461 |                  -0.566 |             -1.066 |             -0.133 |            -0.358 |            -0.028 |       -0.138 |           0.747 |

`R2_oos % (eq.19)` is the paper's statistic, benchmarked against a zero
forecast with no demeaning. In this panel **25.8%** of the
non-demeaned sum of squared returns is the common period-level mean, so that
column rewards getting the market direction right as well as ranking assets.
`R2_oos % (cross-sec.)` removes the period mean from target and forecast alike
and isolates cross-sectional skill. Read them together.

- Best model by $R^2_{oos}$ (eq. 19): **GLM+H** at 0.125% per period
- Best model by cross-sectional $R^2_{oos}$: **GLM+H** at -0.016% per period
- Best model by long-short Sharpe: **OLS3+H** at -0.23 (3-bucket sort)
- Equal-weighted buy-and-hold Sharpe for reference: 0.60
- Most influential characteristics: dolvol, mom6_12, mom36, dist_ma, retvol, ill
- Market timing is a null result for 3 of 13 models: their average forecast was positive in every test period, so the timed strategy never went to cash and its Sharpe is just the buy-and-hold Sharpe. Treat a `Timing Sharpe` equal to the buy-and-hold figure as "no timing taken", not as skill.

- Modified Diebold-Mariano: the best model's forecasts are significantly more accurate (5%) than **8 of 12** competitors

Figures and tables: `output/forex/phase4/`, `output/forex/phase5/`.

## Stocks vs FX, side by side

| asset class   | frequency   |   buckets | best R2 model   |   best R2_oos % |   best cross-sec. R2 % | best Sharpe model   |   best L/S Sharpe | top signal   |
|:--------------|:------------|----------:|:----------------|----------------:|-----------------------:|:--------------------|------------------:|:-------------|
| stocks        | monthly     |        10 | GBRT+H          |           5.589 |                  0.523 | OLS3+H              |              1.47 | zerovol      |
| forex         | weekly      |         3 | GLM+H           |           0.125 |                 -0.016 | OLS3+H              |             -0.23 | dolvol       |

The two panels are not directly comparable on $R^2$: the equity panel
forecasts monthly returns and the FX panel weekly returns, and a weekly
horizon has a much larger unforecastable component relative to its
conditional mean. Compare models within a class, not across classes.
