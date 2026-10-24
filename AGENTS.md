# Repository Guidelines

## Project Structure & Module Organization

`iron_condor_pnl.py` reconstructs a TXO iron condor's daily mark-to-market P&L and generates CSV, JSON, and PNG reports. `iron_condor_pnl.ipynb` is the companion notebook. Input data lives in `data/iron_condor_market_data.csv`; generated reports and charts currently live at the repository root. `src/sj_trading/` contains the minimal installable package and console entry point. `docs/` holds Shioaji reference text. Keep reusable Python code in `src/sj_trading/` and keep input data separate from generated outputs.

## Build, Test, and Development Commands

- `uv sync` installs the Python 3.13 project and development dependencies from `uv.lock`.
- `uv run python iron_condor_pnl.py --output-dir /tmp/iron-condor-report` runs the analysis against the tracked CSV and writes reports to a separate directory.
- `uv run python iron_condor_pnl.py --help` lists input, cache, output, and optional Shioaji fetch arguments.
- `uv build` builds the package defined in `pyproject.toml`.

The `sj-trading` console entry point currently prints a placeholder message; use the analysis script for P&L reports.

## Coding Style & Naming Conventions

Use four-space indentation, type hints for function interfaces, `snake_case` for functions and variables, and `UPPER_CASE` for constants. Follow the existing script's standard-library, third-party, then local import order. Prefer `pathlib.Path` for filesystem paths. No formatter or linter is configured; keep changes consistent with nearby code and avoid unrelated notebook output churn.

## Testing Guidelines

There is no automated test suite or coverage target yet. For calculation changes, add focused `pytest` tests under `tests/` using `test_*.py` names, then run `uv run pytest` after adding pytest as a development dependency. Until then, run the script with the tracked CSV and inspect `iron_condor_summary.json`, daily P&L CSV, and the five charts. Check missing observations remain missing rather than being silently filled.

## Commit & Pull Request Guidelines

The short Git history uses brief subjects (`CP`, `working API`); it does not establish a formal convention. Write a concise imperative subject that names the change. In pull requests, explain the data or calculation affected, give the command used to verify it, and include before-and-after chart images when visuals change.

## Security & Configuration

Keep Shioaji credentials in the ignored `.env` file, never in code or notebooks. `--fetch-shioaji` uses that file to access historical bars; ordinary local analysis uses the tracked CSV or a local cache. Do not commit API keys, account details, or raw logs.

## Historical Market Data Acquisition Preference

When applicable local cached price data is missing or insufficient, proactively
use the existing Shioaji integration and locally configured brokerage credentials
to acquire historical market prices through the API. Do not stop at reporting
that the local cache is incomplete. This is standing authorization for read-only
market-data authentication and retrieval; it does not authorize placing orders,
changing positions, or other trading/account mutations.

Keep credentials local in the ignored `.env`; never print or persist credentials,
account details, or raw authentication output. Reuse cached data and an existing
authenticated session when applicable, query only the necessary contracts/date
ranges, and cache acquired public market observations with provenance. Verify
expired-contract availability by querying the API; an absent current-catalog
entry alone does not establish that historical prices are unavailable. If actual
API limitations or data quality prevent a valid backtest, document the evidence
and investigate the appropriate public TAIFEX source without inventing prices.
