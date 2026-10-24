# sj-trading

## Normalized iron condor backtest

Open [`iron_condor_normalized_backtest.ipynb`](iron_condor_normalized_backtest.ipynb) for the redone comparison to the recorded 2026 position. It includes executed 2025 results, a full expiry audit, eight charts, and a comparison against both the old fixed-point strategy and normalized 30-day entries.

The main rule scales all four original strikes by each entry futures reference, preserving percentage distances and asymmetry. It targets the original recorded 40-day holding period; closed dates move to the preceding session with actual days reported. It shows one-condor cash P&L, return on maximum possible loss, analytical equal-risk exposure, and executable whole-lot sizing under the original NT$51,050 per-trade maximum-loss budget. Volatility and option delta are not held constant.

Default 2025 results: 12 trades, 5 wins, and **−NT$49,945 per one-condor sequence before costs**. Eleven entries have 40 days to expiry; November has 41 due to the closed target session. The normalized 30-day comparison totals −NT$20,395. Entry premiums are historical settlement marks, not guaranteed fills. See the notebook for rounding, costs, and execution limitations.

The notebook also plots official daily TAIEX candles with green/red short-strike rectangles from each actual entry to expiry, plus a labeled P&L timeline. Raw index history is cached in `data/taiex_daily/`.

Outputs: `outputs/iron_condor_normalized_backtest/`. Reusable calculations: `src/sj_trading/normalized_condor.py`. Run `uv run pytest` to verify both backtests.

## Earlier fixed-point backtest

Open [`iron_condor_30d_backtest.ipynb`](iron_condor_30d_backtest.ipynb) using the project's Python kernel after `uv sync`. It includes executed results and six charts for all 12 monthly TXO expiries in 2025, with one P&L per expiry.

Defaults: enter exactly 30 calendar days before expiry, 3,500 points between short strikes, 2,000-point protective wings, one lot, hold to official cash settlement. Strike selection centers on the matching-expiry futures settlement. Entry option settlement marks are a valuation proxy, not demonstrated executable fills. Baseline costs are zero; the notebook exposes cost assumptions and sensitivity.

Original public TAIFEX reports are compressed in `data/iron_condor_backtest/`, with source URLs alongside. The notebook reruns offline by default and exports tables, summary JSON, and PNG charts to `outputs/iron_condor_backtest/`. Edit its parameter cell to change assumptions; set `OFFLINE=False` to download missing reports for another completed year.

Reusable calculations live in `src/sj_trading/condor_backtest.py`. Verify with `uv run pytest`.

## Existing portfolio analysis

`uv run python iron_condor_pnl.py --output-dir /tmp/iron-condor-report` reconstructs the original portfolio's daily mark-to-market P&L using the tracked CSV. Its companion `iron_condor_pnl.ipynb` remains separate from the monthly backtest.

## TXO / TMF gamma scalping research

Open [`notebooks/txo_gamma_scalping_research.ipynb`](notebooks/txo_gamma_scalping_research.ipynb)
for the executed historical pilot: one September–October 2026 straddle, seven
hedging policies, cost/capital sensitivity, attribution, and twelve charts.
The [research summary](docs/gamma_scalping_research.md) documents acquisition,
results, assumptions and reproduction.

Read-only broker queries acquired expired-contract TXO/TMF history; official
TAIFEX reports supplement the bars with settlement marks. The pilot explicitly
uses **next-session settlement approximation**, with scenario costs and margins.
Daily hedging loses about NTD 18,615 versus NTD 43,960 unhedged. One trade does
not establish general profitability, an optimal hedge policy, or trading viability.
No orders were placed, and no missing observations were invented.

Reusable acquisition, data, calculation and chart code lives under
`src/sj_trading/gamma_*.py`. The notebook runs offline against acquired data and
writes reports to `outputs/gamma_scalping/`. Run `uv run pytest` for validation.
`AGENTS.md` records the standing preference to acquire prices through the existing
read-only API when applicable local caches are insufficient.
