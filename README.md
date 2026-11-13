# sj-trading

A notebook-based research workspace for Taiwan index futures and options strategies. Each strategy has a dedicated folder; shared calculations are Python packages, and generated results stay outside the project root.

## Set up

Python 3.13 and [uv](https://docs.astral.sh/uv/) are required.

```sh
uv sync --locked
uv run jupyter lab
```

In JupyterLab, select the Python kernel from this project's `.venv`. Launching through `uv run` makes the installed `sj_trading` package available from nested notebooks. No `sys.path` edits are needed. Dependencies are locked in `uv.lock`; use `uv add <package>` or `uv add --dev <package>` to change them deliberately.

## Start a strategy

Run from the repository root:

```sh
uv run sj-trading new txo_iron_condor
uv run sj-trading list
```

Open `strategies/txo_iron_condor/01_backtest.ipynb`. Fill in `config.json`, write the hypothesis and rules in the strategy README, and implement the calculations under `src/sj_trading/strategies/txo_iron_condor/`. The generated notebook is a research scaffold, with no simulated trades or performance claims.

Execute a fresh run with:

```sh
uv run sj-trading run txo_iron_condor
# Another research notebook in the same strategy:
uv run sj-trading run txo_iron_condor --notebook 02_sensitivity.ipynb
```

Each execution writes to a unique `outputs/<strategy_id>/<UTC timestamp>_<suffix>/` folder containing the executed notebook, source notebook, configuration, dependency lock snapshot and run metadata. Notebooks must write their tables/charts to the supplied `output_dir` and export their actual input coverage. Execution leaves the source notebook unchanged; saved source outputs can be reviewed in JupyterLab separately.

## Workspace layout

```text
strategies/                     One folder per strategy: notebooks, config, notes
src/sj_trading/                  Shared utilities and workspace commands
  strategies/<strategy_id>/     Reusable strategy calculations
  templates/                    Notebook scaffold used by the new command
tests/                          Calculation and workflow tests
data/raw/                       Downloaded source Parquet, unchanged (local)
data/derived/<strategy_id>/     Rebuildable cleaned/derived data (local)
data/cache/                     Reusable acquisition caches (local)
outputs/<strategy_id>/<run_id>/ Executed notebooks, tables, charts (local)
reports/                        Selected shareable reports, intentionally tracked
docs/                           Data guide, development workflow, API references
  prompts/                      Research briefs and saved prompts
```

Use lowercase `snake_case` strategy IDs, such as `txo_iv_crush`, `txo_iron_condor` or `tx_momentum`. Number notebooks in reading order: `01_backtest.ipynb`, `02_sensitivity.ipynb`, `03_out_of_sample.ipynb`. Do not put notebooks, charts or CSV exports at the root. See [the development workflow](docs/strategy-development.md) for full conventions.

## Data and validation

Read [the raw data guide](docs/raw-data.txt) before any backtest. It documents actual local coverage, schemas, empty files, session handling and price limitations. The local Parquet collection uses FinMind-style datasets; do not assume it has Shioaji bid/ask fields. Data, credentials and generated runs are ignored by Git and must be supplied separately when reproducing on another machine.

```sh
uv run pytest
uv build
```

Read-only Shioaji acquisition guidance remains in [AGENTS.md](AGENTS.md). Keep credentials in the ignored `.env`. This workspace does not place orders.

## Existing material

- [Archived TXO IV crush report](reports/archive/TXO_IV_Crush_Backtest_Report.pdf)
- [Gamma research brief](docs/prompts/gamma.md)
- [FinMind dataset reference](docs/FinMind.txt)

The archived PDF and research brief have been preserved. Earlier notebooks and scripts mentioned in the old README were absent from this checkout; no replacement results have been invented.
