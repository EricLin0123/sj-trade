"""Repository paths independent of notebook working-directory depth."""

from dataclasses import dataclass
from pathlib import Path
import re


STRATEGY_ID_PATTERN = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")


def validate_strategy_id(strategy_id: str) -> str:
    """Require a portable, descriptive snake_case identifier."""
    if not STRATEGY_ID_PATTERN.fullmatch(strategy_id):
        raise ValueError("Strategy IDs must be lowercase snake_case, e.g. txo_iron_condor")
    return strategy_id


def project_root(start: Path | None = None) -> Path:
    """Find this workspace from the root or any nested notebook directory."""
    location = (start or Path.cwd()).resolve()
    if location.is_file():
        location = location.parent
    for candidate in (location, *location.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "strategies").is_dir():
            return candidate
    raise FileNotFoundError("Run inside the sj-trade workspace (pyproject.toml and strategies/)")


@dataclass(frozen=True)
class StrategyPaths:
    """Paths for one strategy; accessing paths does not create directories."""

    root: Path
    strategy_id: str

    def __post_init__(self) -> None:
        validate_strategy_id(self.strategy_id)

    @property
    def strategy(self) -> Path:
        return self.root / "strategies" / self.strategy_id

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def derived(self) -> Path:
        return self.root / "data" / "derived" / self.strategy_id

    @property
    def config(self) -> Path:
        return self.strategy / "config.json"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs" / self.strategy_id
