"""Create strategy workspaces and execute notebooks into isolated result runs."""

from datetime import datetime, timezone
from importlib import metadata, resources
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

from sj_trading.paths import StrategyPaths, validate_strategy_id


def create_strategy(root: Path, strategy_id: str) -> Path:
    """Create a strategy scaffold without overwriting an existing strategy."""
    validate_strategy_id(strategy_id)
    paths = StrategyPaths(root, strategy_id)
    paths.strategy.mkdir(parents=True, exist_ok=False)
    title = strategy_id.replace("_", " ").title()
    template = resources.files("sj_trading").joinpath("templates/01_backtest.ipynb").read_text()
    notebook = json.loads(template.replace("__STRATEGY_ID__", strategy_id).replace("__STRATEGY_TITLE__", title))
    (paths.strategy / "01_backtest.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
    paths.config.write_text(json.dumps({
        "strategy_id": strategy_id,
        "description": "Define the hypothesis and trading rules before running a backtest.",
        "products": [],
        "start_date": None,
        "end_date": None,
        "parameters": {},
        "execution": {"price_source": None, "slippage_points": None, "costs": None},
    }, indent=2) + "\n")
    (paths.strategy / "README.md").write_text(
        f"# {title}\n\nStatus: scaffold; no backtest has been implemented.\n\n"
        "## Hypothesis and rules\n\nDescribe entries, exits, sizing, expiry selection and risk limits.\n\n"
        "## Data and assumptions\n\nList datasets, coverage, sessions, price fields and missing-data rules. "
        "See [raw data guide](../../docs/raw-data.txt).\n\n"
        "## Research notebooks\n\n- `01_backtest.ipynb`: primary backtest and results.\n\n"
        "## Reproduce\n\nFrom the repository root:\n\n"
        f"```sh\nuv run sj-trading run {strategy_id}\n```\n\n"
        f"Configuration: `config.json`. Results: `outputs/{strategy_id}/<run_id>/`.\n\n"
        "## Findings\n\nRecord key results, limitations and decisions after implementation.\n"
    )
    return paths.strategy


def _git_state(root: Path) -> dict:
    """Record revision and dirty state without recording patches or secrets."""
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                  capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": revision, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def run_strategy(root: Path, strategy_id: str, notebook_name: str = "01_backtest.ipynb",
                 timeout: int = 600) -> Path:
    """Execute a fresh kernel; keep source/config snapshots and results per run."""
    import nbformat
    from nbclient import NotebookClient

    paths = StrategyPaths(root, validate_strategy_id(strategy_id))
    source = paths.strategy / notebook_name
    if Path(notebook_name).name != notebook_name or source.suffix != ".ipynb":
        raise ValueError("Notebook must be a .ipynb filename within the strategy folder")
    notebook = nbformat.read(source, as_version=4)
    config = json.loads(paths.config.read_text())
    if config.get("strategy_id") != strategy_id:
        raise ValueError("config.json strategy_id does not match its folder")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output = paths.outputs / run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "source.ipynb").write_bytes(source.read_bytes())
    packages = {}
    for package in ("sj-trading", "pandas", "pyarrow", "matplotlib", "nbclient", "ipykernel"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    manifest = {
        "strategy_id": strategy_id, "run_id": run_id,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "notebook": str(source.relative_to(root)), "status": "running",
        "git": _git_state(root), "packages": packages,
        "data_provenance": "Notebook must export exact input files and coverage in data_audit.json",
    }
    (output / "uv.lock").write_bytes((root / "uv.lock").read_bytes())
    manifest_path = output / "run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    env = dict(os.environ, SJ_TRADING_OUTPUT_DIR=str(output.resolve()))
    client = NotebookClient(notebook, timeout=timeout, kernel_name="python3")
    try:
        client.execute(cwd=str(paths.strategy), env=env)
        manifest["status"] = "completed"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error_type"] = type(error).__name__
        raise
    finally:
        nbformat.write(notebook, output / notebook_name)
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return output
