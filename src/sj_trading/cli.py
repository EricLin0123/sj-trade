"""Small command line interface for the research workspace."""

import argparse

from sj_trading.paths import project_root
from sj_trading.workspace import create_strategy, run_strategy


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage strategy notebooks and reproducible research runs")
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new", help="Create a strategy notebook, config and notes")
    new.add_argument("strategy_id", help="Lowercase snake_case, e.g. txo_iron_condor")
    run = commands.add_parser("run", help="Execute a notebook into a unique output directory")
    run.add_argument("strategy_id")
    run.add_argument("--notebook", default="01_backtest.ipynb")
    run.add_argument("--timeout", type=int, default=600, help="Per-cell timeout in seconds")
    commands.add_parser("list", help="List strategy folders")
    args = parser.parse_args()
    root = project_root()
    if args.command == "new":
        print(create_strategy(root, args.strategy_id))
    elif args.command == "run":
        print(run_strategy(root, args.strategy_id, args.notebook, args.timeout))
    else:
        for path in sorted((root / "strategies").iterdir()):
            if path.is_dir() and (path / "config.json").is_file():
                print(path.name)


if __name__ == "__main__":
    main()
