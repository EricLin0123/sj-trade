# Strategy notebook workspaces

Create a workspace with `uv run sj-trading new <strategy_id>` from the repository root. Each strategy owns its numbered notebooks, `config.json` and README here. Shared implementation belongs in `src/sj_trading/strategies/<strategy_id>/`; generated results belong in `outputs/<strategy_id>/<run_id>/`.

See [development conventions](../docs/strategy-development.md) and the [raw data guide](../docs/raw-data.txt). No strategy backtests have been created by the repository setup.
