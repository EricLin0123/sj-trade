"""Verify isolation and reproducibility of generated notebook workflows."""

import json
from pathlib import Path

import nbformat
import pytest
from nbclient.exceptions import CellExecutionError

from sj_trading.paths import project_root
from sj_trading.workspace import create_strategy, run_strategy


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "strategies").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "research-test"\n')
    (tmp_path / "uv.lock").write_text('# test lock snapshot\n')
    return tmp_path


def test_create_rejects_traversal_and_preserves_existing_work(workspace: Path) -> None:
    for invalid in ("../escape", "foo/bar", "UpperCase", "a__b", "", "_hidden"):
        with pytest.raises(ValueError):
            create_strategy(workspace, invalid)
    strategy = create_strategy(workspace, "txo_condor")
    notebook = nbformat.read(strategy / "01_backtest.ipynb", as_version=4)
    nbformat.validate(notebook)
    assert project_root(strategy) == workspace
    marker = strategy / "README.md"
    marker.write_text('Existing research')
    with pytest.raises(FileExistsError):
        create_strategy(workspace, "txo_condor")
    assert marker.read_text() == 'Existing research'


def test_template_executes_from_nested_folder_and_snapshots_inputs(workspace: Path) -> None:
    strategy = create_strategy(workspace, "txo_condor")
    source = (strategy / "01_backtest.ipynb").read_bytes()
    first = run_strategy(workspace, "txo_condor")
    second = run_strategy(workspace, "txo_condor")
    assert first != second
    assert (strategy / "01_backtest.ipynb").read_bytes() == source
    assert (first / "source.ipynb").read_bytes() == source
    assert (first / "uv.lock").read_bytes() == (workspace / "uv.lock").read_bytes()
    assert json.loads((first / "config.json").read_text())["strategy_id"] == "txo_condor"
    assert json.loads((first / "run.json").read_text())["status"] == "completed"
    assert json.loads((first / "data_audit.json").read_text())["status"] == "not_implemented"
    executed = nbformat.read(first / "01_backtest.ipynb", as_version=4)
    assert any(cell.get("execution_count") for cell in executed.cells)
    with pytest.raises(ValueError):
        run_strategy(workspace, "txo_condor", "../outside.ipynb")


def test_failure_retains_partial_report_and_records_status(workspace: Path) -> None:
    strategy = create_strategy(workspace, "txo_condor")
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_code_cell('print("partial output")'),
        nbformat.v4.new_code_cell('raise ValueError("test failure")'),
    ])
    nbformat.write(notebook, strategy / "02_failure.ipynb")
    with pytest.raises(CellExecutionError):
        run_strategy(workspace, "txo_condor", "02_failure.ipynb")
    output, = (workspace / "outputs" / "txo_condor").iterdir()
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error_type"] == "CellExecutionError"
    executed = nbformat.read(output / "02_failure.ipynb", as_version=4)
    assert executed.cells[0].outputs[0].text == "partial output\n"
