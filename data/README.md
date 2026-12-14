# Input data

Price data is **not redistributed in this repository**. The vendor terms for both
panels prohibit it, and the files are large. This note specifies exactly what the
pipeline expects so the study can be reproduced on an equivalent panel.

Point the pipeline at your own copies either by placing them in the folders below
or by setting the environment variables:

```bash
export EAPML_STOCK_DIR=/path/to/nse/daily
export EAPML_FOREX_DIR=/path/to/fx/daily
```

---

## Equity panel — `data/stocks/`

One CSV per instrument, named by ticker. `NIFTY50.csv` is read as the benchmark
and excluded from the tradable cross-section (`config.STOCK_EXCLUDE`).

```
data/stocks/
├── NIFTY50.csv        benchmark, excluded from the universe
├── RELIANCE.csv
├── HDFCBANK.csv
└── ...                100 NSE constituents
```

Required columns — the loader keys on `datetime`:

| column | type | note |
|---|---|---|
| `datetime` | ISO 8601 | daily bar timestamp, parsed with `format="mixed"` |
| `open` `high` `low` `close` | float | split/bonus adjusted |
| `volume` | float | traded quantity |

Study panel: 100 NSE names, 227,427 daily bars, 2016-10-31 → 2026-09-30,
collapsed to 120 month-end periods (11,008 asset-period observations).

## FX panel — `data/forex/`

One folder per pair, each holding `<PAIR>_1D.csv`:

```
data/forex/
├── EURUSD/EURUSD_1D.csv
├── GBPUSD/GBPUSD_1D.csv
└── ...                11 majors and crosses
```

Required columns — the loader keys on `time`, and renames `tick_volume` → `volume`:

| column | type | note |
|---|---|---|
| `time` | ISO 8601 | daily bar timestamp |
| `open` `high` `low` `close` | float | |
| `tick_volume` | float | MetaTrader 5 tick volume |

Study panel: 11 pairs, 28,514 daily bars, 2016-08-14 → 2026-08-02, collapsed to
521 weekly (W-FRI) periods (5,731 asset-period observations).

---

## Data hygiene applied in Phase 1

Applied identically to both panels, before anything else:

- bars with `high < low` or non-positive prices are **dropped**
- the top 0.01% of daily moves are **winsorised, not deleted** (23 equity
  observations, 3 FX observations in the study panel)
- duplicate timestamps collapsed, series sorted ascending
- a period is kept only if it has a minimum number of trading days *and* a
  minimum cross-section width (`min_assets` = 30 equities / 8 pairs)
- excess returns formed against a constant risk-free proxy (6.5% p.a. for
  equities; 0 for FX, where carry is unobserved — see README caveat 3)

Counts for every step are written to `output/<class>/phase1/phase1_report.json`,
so a replication on different data can be compared against the study panel
line by line.
