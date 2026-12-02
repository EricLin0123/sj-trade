# Recursive convexity: US research preparation

Implemented: controlled model experiment, actual free-US-data acquisition/audit, conservative quote feasibility helper, and an estimate-only SPXW/MES pilot request. **A complete US historical trading backtest is not implemented or claimed.** Available free samples do not provide synchronized continuous intraday option/futures quotes for complete books.

The point is to falsify the renewal mechanism, not reproduce 許哲's trades or force positive returns. A = fixed short ATM straddle plus unequal long wings; B adds integer delta hedging; H harvests activated original wings and keeps cash; C harvests and finances descendants only from a bounded share of positive realized parent profit. H is essential: C−B mixes harvesting with renewal, while C−H isolates replacement purchases and their resulting hedges.

## Controlled experiment

`01_backtest.ipynb` is explicitly **synthetic**, despite the conventional filename. It reuses the repository's tested Black-76, book construction and futures-account calculations. It generates nine deterministic paths and four regimes ×32 paths, seed 1129. All variants share each path and initial book. Model time runs equally across 25 calendar days; 1,560 steps are not an exchange calendar. Orders execute at the next model step, using generated adverse-side prices; these prices are never represented as historical observations. Multipliers ($100 option, $5 hedge), quotes, spreads, zero commissions, exogenous IV, liquidity and European exercise are supplied assumptions. No margin, SPX/ES basis or dividend model is inferred.

Causal child sizing is decided before the next observation; subsequent price can reject a purchase, never resize it retrospectively. Entry/exit costs and lost parent gamma are included. Genealogy, matched pre/post gamma curves, net gamma changes, ledgers and accounting residuals are exported. Cash and positions reconcile and close. Configured 2.5% option halfspread stress is an assumption, not measured historical spread. Jump-model risk is deliberately absent from Black prices: apparent jump alpha is built into that experiment, not evidence of market underpricing.

Gamma can be relocated and three generations can occur under these assumptions. That does not create guaranteed positive expected value or literal exponential growth. Compare counterexamples and friction/decision-frequency sensitivity before interpreting any model PnL. Monte Carlo confidence intervals describe model sampling, not historical statistical evidence.

## Actual acquired public data

`acquire.py` is an explicit, bounded network operation, separated from all offline notebooks. DoltHub SQL responses have URL, SQL, retrieval time and SHA256 provenance. Reads use a pinned database version (`AS OF`), retain original date labels and keep `vol` as `provider_vol`, never trade volume. The archive has sparse/irregular dated SPY bid/ask/Greek snapshots, including weekend dates, with no intraday timestamps, sizes or underlying prices. Original collection and Greek methodology are unverified. No date is shifted to a trading day and no close timestamp is invented.

`02_data_audit.ipynb` audits actual coverage and computes indicative vendor-delta-based body-bid/wing-ask cost ratios only where a distinct four-leg 20–30 DTE chain exists. This is not a fill or PnL backtest. SPY options are American ETF options, not SPXW. The official Cboe sample has hourly examples and one 09:39 one-minute snapshot, with no matched MES feed or original quote-event timestamp. Missing freshness fails closed in `next_quote`. Its adverse-side result is quote feasibility, never guaranteed execution. The Theta public sample advertised approximately 3.77 GB and was not downloaded past the size cap.

Cached public responses: `data/cache/spx_recursive_convexity/`. Rebuildable normalized inputs: `data/derived/spx_recursive_convexity/`. Existing `data/raw/` is untouched. No credentials or paid downloads are used. No new dependencies were added.

## Narrow paid-data pilot specification

`03_pilot_request.ipynb` exports `us_pilot_request.json`, with quiet/crash/rebound windows, SPXW PM-settlement requirements, MES hedge, one-minute quotes, five-minute decisions, metadata-only cost request parameters and acceptance checks. These event strata are not pristine out-of-sample. Parent-symbol requests are upper-bound estimates; actual downloads must first narrow to verified instrument definitions and sufficient renewable strikes. No account, purchase or paid data request is made. Exact cost remains unquoted without authenticated metadata access. The US settlement/carry-aware engine adapter and complete-cycle historical run remain pending, not hidden behind synthetic results.

## Reproduce

Explicit public acquisition (network required; no paid API):

```sh
uv run python -m sj_trading.strategies.spx_recursive_convexity.acquire --free-pilot
```

The public SQL service rejected repeated broad rebound-window queries. The acquired sample is transparently partial; missing data remain missing. Checksummed successful responses can be rebuilt offline with `UV_OFFLINE=1 uv run python -m sj_trading.strategies.spx_recursive_convexity.acquire --from-cache`.

After acquisition, all notebooks run offline:

```sh
UV_OFFLINE=1 uv run sj-trading run spx_recursive_convexity
UV_OFFLINE=1 uv run sj-trading run spx_recursive_convexity --notebook 02_data_audit.ipynb
UV_OFFLINE=1 uv run sj-trading run spx_recursive_convexity --notebook 03_pilot_request.ipynb
UV_OFFLINE=1 uv run sj-trading run spx_recursive_convexity --notebook 04_model_robustness.ipynb
UV_OFFLINE=1 uv run sj-trading run txo_recursive_convexity --notebook 05_harvest_control.ipynb
```

The normal runner supplies the output directory and snapshots source/config/lock metadata. Tables and PNGs go only into `outputs/<strategy_id>/<run_id>/`. Read each run's audit before comparing results. Tests are offline synthetic/cache fixtures.

## Executed findings

The baseline mechanism run used 137 generated paths and produced 46 funded child purchases, reaching three generations. Maximum cash/position reconciliation error was approximately $1.4e-9. In the persistent-down example the net gamma peak moved from 0% shock to −7.5% after the first renewal, using the fixed shock grid. This is measured model geometry, not an empirical US result. The high-realized-volatility model showed positive mean C−H, but C−B's model confidence interval crossed zero. Matched diffusion supplied no robust renewal advantage.

A smooth crash/reversal was particularly revealing: C−H was approximately +$20,102 at 156 steps but −$7,852 at 1,560 steps with the same configured friction. In the volatility-spike reversal, the finer-grid C−H was +$620 at 2.5% halfspread but −$2,119 at 5%. Decisions, sizing and turnover change with observations. Retaining all these results avoids mistaking a convenient path discretization for evidence of profitable recursive convexity. Full tables retain every predeclared case.
