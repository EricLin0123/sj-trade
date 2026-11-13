# Strategy development conventions

## Strategy identity and ownership

Choose one stable, descriptive lowercase snake_case ID: `<product>_<idea>`, optionally followed by a meaningful variant. Examples: `txo_iron_condor`, `txo_iv_crush`, `tx_momentum`. IDs must start with a letter and contain only letters, digits and single underscores between words. They are used consistently in folders, configuration, package names, tests and outputs. Do not add dates, `final`, `new`, or `v2` to notebook filenames to manage history; use Git and run IDs. Give a materially different hypothesis its own strategy ID; parameter sweeps belong to the same strategy.

Create scaffolding with `uv run sj-trading new <strategy_id>`. It refuses to overwrite an existing folder. There is deliberately no example strategy presented as a completed backtest.

```text
strategies/txo_iron_condor/
  README.md                   Hypothesis, exact rules, notebook index, findings
  config.json                 Default reproducible parameters (no credentials)
  01_backtest.ipynb            Primary readable report
  02_sensitivity.ipynb         Optional robustness study
  03_out_of_sample.ipynb       Optional held-out evaluation
src/sj_trading/strategies/txo_iron_condor/
  __init__.py
  backtest.py                 Reusable strategy calculations
  charts.py                   Optional strategy-specific plotting
tests/strategies/txo_iron_condor/
  test_backtest.py             Focused mathematical and alignment tests
```

Create the implementation package/tests when there is actual logic to add. Reusable data access, calendars, portfolio accounting or pricing shared by several strategies belong in shared modules under `src/sj_trading/`, rather than copied into notebooks. Avoid building an abstraction before a concrete strategy needs it. Keep research-specific helpers out of unrelated strategies.

## Notebook report contract

Every primary notebook should read top to bottom as a report and run from a fresh kernel:

1. Hypothesis and exact trading rules, benchmark and evaluation split.
2. Configuration and reproducibility, including seed for randomized processes.
3. Data coverage and quality: actual input files, sessions, maturity/strike/right mappings, gaps, zero-value treatment and exclusions.
4. Execution model and calculations: timing, costs, slippage, multiplier, sizing, margin/capital and missing-data policy.
5. Results: inline tables/charts, net P&L, equity/drawdown, trade count, exposures and appropriate return denominators.
6. Robustness, validation and out-of-sample comparisons.
7. Conclusions, limitations and next decisions.

Use Markdown to explain assumptions and interpret results. Do not hide critical rules in a large code cell. Keep reusable functions in the package and import them. Never write secrets, authentication output or account details into notebook cells or saved outputs.

`config.json` is the default strategy specification, including products, requested window, strategy parameters and execution assumptions. The generated empty/null values are deliberate: fill them before implementing a backtest. Treat parameters chosen after seeing results as exploratory; do not silently change an out-of-sample evaluation. If using another configuration file for a study, explicitly export its effective contents as well.

## Paths and raw-data discipline

Use `project_root()` and `StrategyPaths` from `sj_trading.paths`. They find the workspace by walking upward from the notebook working directory. They do not depend on `../../..` depth or mutate `sys.path`.

- `paths.raw`: shared raw archive, read-only by convention. Never overwrite it with cleaned data.
- `paths.derived`: per-strategy rebuilt datasets under `data/derived/<strategy_id>/`.
- `data/cache/`: reusable acquisition caches; retain public-data provenance.
- `paths.outputs`: parent for result runs, never an input data source by accident.

Read `docs/raw-data.txt`; a folder or filename alone does not establish usable coverage. Apply exact series and session filters. Keep source filename and source row ordinal where useful. Tick timestamps and daily trading dates need deliberate session mapping. No arbitrary forward fills, zero fills or invented executable prices.

## Result runs and naming

`uv run sj-trading run <strategy_id>` starts a fresh Python kernel in the strategy directory and sets `SJ_TRADING_OUTPUT_DIR` to a unique folder. `--notebook` selects a sibling notebook filename only. `--timeout` sets the per-cell time limit in seconds (default 600). The notebook's kernel is the Python environment launching the command; no machine-specific named kernel registration is needed.

Each run folder contains:

```text
outputs/<strategy_id>/20261113T120000Z_a1b2c3d4/
  run.json                    Status, UTC times, Git revision/dirty flag, versions
  config.json                 Snapshot of strategy configuration
  uv.lock                     Dependency lock snapshot
  source.ipynb                Source notebook at start of execution
  01_backtest.ipynb            Executed report (partial report if execution failed)
  data_audit.json              Written by notebook: actual files/coverage/exclusions
  summary.json                Written by completed strategy: headline metrics
  trades.parquet              Written by completed strategy: trade ledger
  equity.parquet              Written by completed strategy: equity/valuation series
  01_equity_curve.png          Written by completed strategy: numbered charts
  02_drawdown.png
```

The first five files and executed report are managed by the runner. It records failure status and saves the partial notebook when a cell fails. The runner does not invent performance metrics or infer which data files a notebook read; each implementation must export its audit and results. A `completed` execution status means cells ran successfully, not that the hypothesis is profitable or the scaffold is a completed backtest.

Interactive template runs also allocate a unique output folder and save configuration/data audit, but do not automatically snapshot Git, the lockfile or executed notebook. Use the command line runner for recorded research runs. Avoid untracked in-memory parameter changes; change configuration or export all overrides explicitly.

The run captures a Git commit and dirty flag, not a copy of all dirty Python modules or the entire raw archive. Commit reviewed implementation/config changes before a research run you intend to cite. For stronger data reproducibility, include file size/hash and acquisition provenance in `data_audit.json`. A run's lock snapshot describes the intended environment; recorded package versions describe the executing environment. Recreate with the corresponding Git revision and `uv sync --locked` plus the same local raw inputs.

Keep all auto-generated runs local/ignored. Save a curated final report under `reports/<strategy_id>/<YYYY-MM-DD>_<study>.pdf` or `.html` when it is useful to share; include a short companion note naming the source run, assumptions and revision. The existing PDF is in `reports/archive/` because its original run provenance is not established. Review any saved notebook output before committing it; avoid large exploratory output churn. Strategy notebooks may retain selected public result tables/charts for readability, while full repeated executions stay in ignored output folders.

## Environment, testing and changes

Use Python 3.13 and `uv sync --locked`; launch JupyterLab with `uv run jupyter lab`. The package is installed editable, so strategy imports work from nested directories. Add runtime dependencies with `uv add` and development tools with `uv add --dev`; commit both `pyproject.toml` and `uv.lock`. The notebook runner depends on development tools, so use the standard development sync rather than `--no-dev` for research.

Add focused pytest tests when implementing calculations, including payoff sign/units, costs, expiry mapping, missing observations, backward alignment and sizing where applicable. Run `uv run pytest`, rerun the strategy notebook on its intended window and inspect its data audit, tables and charts. `uv build` verifies package distribution. Prefer offline tests and cached inputs; isolate any authorized read-only market acquisition from backtest calculations.

For each reviewed change, describe the rules/data affected and the reproduction command. Preserve independent work, and keep the project root limited to project metadata, README and contributor instructions.
