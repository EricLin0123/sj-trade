# Recursive convexity follow-up

Implemented a controlled renewal experiment, a harvesting control in the existing Taiwan engine, a free-US-data acquisition/audit pipeline and an estimate-only US pilot specification. No orders, account creation, paid downloads or broker sessions occurred. Existing raw data were untouched. No dependency or lock changes were needed.

## Historical Taiwan control

Development request: 2020-01-01–2024-12-31. The same 19 completed books out of 58 candidates reproduce the prior A/B/C results. Actual book entries span 2020-01-20–2024-08-16. H harvests the same original wings as C but retains cash and buys no children.

| Variant | Modeled net cash PnL, NT$ |
|---|---:|
| A, static | −95,881.81 |
| B, hedged | +167,947.19 |
| H, harvest/keep cash | +43,703.38 |
| C, harvest/recycle | +32,582.68 |

H−B = −124,243.82; C−H = −11,120.69. Most C−B drag is harvesting, while renewal purchases and their hedging consequences still subtract PnL. This E0 comparison uses strictly subsequent observed trade ticks, zero configured commission/tax and no inferred historical spread. It is trade-tick-based modeled execution under stated assumptions. Additional US data cannot retroactively validate these prices. The original A/B/C execution-stress and holdout results remain separate and unchanged.

Historical output: `outputs/txo_recursive_convexity/20261113T181614Z_6b79f267/`.

## Controlled mechanism

Pilot: nine deterministic plus eight stochastic paths (156 steps), no historical dates. Final: nine deterministic plus 128 stochastic paths (1,560 steps), seed 1129, A/B/H/C on identical initial books and paths. Three funded renewal generations occurred; 46 children were purchased across the final model sample. Maximum cash/position accounting residual was about $1.4e-9. Child budgets never exceed the configured share of positive realized parent profit. Prices are explicitly synthetic next-step adverse-side Black-76 transactions, never historical fills.

The net gamma peak in the persistent-down example shifted from 0% to −7.5% forward shock after the first renewal, measured on a fixed grid while accounting for harvested gamma. Thus relocation is possible under the model. It does not establish economic superiority.

Counterexamples matter: crash/reversal C−H was approximately +$20,102 with 156 steps but −$7,852 with 1,560 steps at the same 2.5% assumed option halfspread. At 1,560 steps the volatility-spike reversal changed from +$620 C−H at 2.5% to −$2,119 at 5%. The high-realized-volatility Monte Carlo model had positive mean C−H but C−B's interval crossed zero. Matched diffusion supplied no robust renewal advantage. Jump risk is omitted from quote prices by construction; its apparent alpha cannot prove underpricing.

Assumptions include exogenous volatility, European options, zero configured commissions, assumed spreads, continuous model-time spacing and unlimited synthetic liquidity. Actual US carry, futures/index basis, assignment/delivery, calendar, margin and settlement mechanics are not modeled. Dollar PnL in this experiment must not be mixed with Taiwan NT$ PnL. Model sampling intervals are not historical confidence intervals.

Final outputs:

- Mechanism: `outputs/spx_recursive_convexity/20261113T184805Z_dddc719f/`.
- Model friction/time-grid sensitivity: `outputs/spx_recursive_convexity/20261113T184805Z_86409812/`.

## Actual US acquisition and bottleneck

Acquired public DoltHub SPY bid/ask/Greek records pinned to database commit `458pkf03v08481e0caqvv1nl7o5g9uqb`, retaining response URLs, SQL, retrieval times and checksums. Offline rebuild retains 1,484 distinct rows across 22 date labels: calm 462, crash 944, rebound 78. Calm/crash match the archive counts; rebound is partial (78 of 2,110 archive rows) because repeated broad public SQL queries failed. Missing rows remain missing. Seven date labels are Saturdays. They are preserved without inventing Friday timestamps.

The archive lacks intraday timestamps, quote sizes and underlying prices, and its original collection/Greek calculation was not independently verified. The vendor `vol` field is not assumed to be trade volume. All 22 indicative common-strike body/wing screens are marked non-executable. American SPY options are not European cash-settled SPXW options.

Downloaded and inspected the official Cboe sample: its one-minute file is a single 2022-02-02 09:39 snapshot (21,010 rows), while the other examples are hourly snapshots on 2023-09-21. It provides real bid/ask and sizes but no original event-age field or matched MES feed. It cannot replay complete books. The advertised Theta sample was approximately 3.77 GB and was not downloaded beyond the predeclared size cap.

Acquisition caches live under `data/cache/spx_recursive_convexity/`; rebuildable normalized inputs under `data/derived/spx_recursive_convexity/`. The audit runs fully offline. Quote feasibility rejects same-time observations, unknown/stale original event times, crossed books and insufficient sizes; it never claims guaranteed execution.

Final audit: `outputs/spx_recursive_convexity/20261113T184802Z_3e20b7b6/`.

## US historical pilot still pending

A complete US historical ABHC backtest was not run. The request packet selects quiet (2019-11-01–2019-12-20), crash (2020-02-18–2020-03-20) and rebound (2020-03-23–2020-04-24) strata, PM-settled SPXW and dated MES quotes, one-minute observations and five-minute decisions. These known events are not pristine out-of-sample. Instrument definitions, actual settlement and basis/carry validation must precede any historical engine adapter. Parent-symbol cost requests are upper bounds, not authorization to download full chains.

No provider credentials were configured. Exact cost is unquoted; no price or credit coverage is invented. Pending: authenticated metadata estimate, sufficient continuous quotes, US settlement/carry-aware adapter and completed historical cycles. This stage cannot be replaced by the synthetic notebook.

Request: `outputs/spx_recursive_convexity/20261113T184805Z_8029482a/us_pilot_request.json`.

## Files and verification

New reusable code: `src/sj_trading/strategies/spx_recursive_convexity/{mechanism,acquire,us_data,pilot}.py`; new strategy config/README and four notebooks; three focused US test modules. Modified Taiwan engine/run/research to add optional H, with default ABC preserved. Added `05_harvest_control.ipynb`, documentation and a historical-control accounting test.

Before changes: all 30 existing tests passed with local kernel sockets enabled. Final `uv run pytest`: **46 passed**. `uv build --offline`: source distribution and wheel built. All four new notebooks and the Taiwan H notebook executed through the normal runner. Their tables, PNGs, audits, ledgers and configuration/notebook snapshots are in the output directories above. No full US historical performance or exact paid-data price is reported.

## Offline reproduction

Run from the repository root after installing the locked environment. This environment used `UV_CACHE_DIR=/tmp/sj-uv-cache MPLCONFIGDIR=/tmp/sj-mpl` where default cache paths were unwritable. Jupyter needs local kernel sockets.

```sh
UV_OFFLINE=1 uv run python -m sj_trading.strategies.spx_recursive_convexity.acquire --from-cache
UV_OFFLINE=1 uv run sj-trading run spx_recursive_convexity
UV_OFFLINE=1 uv run sj-trading run spx_recursive_convexity --notebook 02_data_audit.ipynb
UV_OFFLINE=1 uv run sj-trading run spx_recursive_convexity --notebook 03_pilot_request.ipynb
UV_OFFLINE=1 uv run sj-trading run spx_recursive_convexity --notebook 04_model_robustness.ipynb
UV_OFFLINE=1 uv run sj-trading run txo_recursive_convexity --notebook 05_harvest_control.ipynb
UV_OFFLINE=1 uv run pytest
UV_OFFLINE=1 uv build --offline
```

Explicit public acquisition, separately and only when network access is desired: `uv run python -m sj_trading.strategies.spx_recursive_convexity.acquire --free-pilot`. Public-service failures are not replaced with invented data; `--from-cache` rebuilds the transparently partial successful observations.
