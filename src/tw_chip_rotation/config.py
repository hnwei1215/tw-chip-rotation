from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def find_project_root(start: Path | None = None) -> Path:
    """Resolve the project root directory containing pyproject.toml or config/settings.yaml."""
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "config" / "settings.yaml").exists():
            return candidate
    # Fallback relative to this file: src/tw_chip_rotation/config.py -> repo root
    return Path(__file__).resolve().parents[2]


@dataclass
class AppConfig:
    root: Path
    settings: dict[str, Any]
    themes_curated: list[dict[str, Any]] = field(default_factory=list)
    etf_universe: dict[str, Any] = field(default_factory=dict)
    etf_rebalance_events: list[dict[str, Any]] = field(default_factory=list)
    stock_names: dict[str, str] = field(default_factory=dict)

    def stock_name(self, stock_id: str) -> str:
        return self.stock_names.get(str(stock_id).strip(), "")

    @property
    def db_path(self) -> Path:
        p = Path(self.settings["project"]["db_path"])
        return p if p.is_absolute() else (self.root / p)

    @property
    def parquet_dir(self) -> Path:
        p = Path(self.settings["project"]["parquet_dir"])
        return p if p.is_absolute() else (self.root / p)

    @property
    def reports_dir(self) -> Path:
        p = Path(self.settings["project"]["reports_dir"])
        return p if p.is_absolute() else (self.root / p)

    def all_tracked_stocks(self) -> list[str]:
        stocks: set[str] = set()
        for t in self.themes_curated:
            stocks.update(str(s) for s in t.get("stocks", []))
        for e in self.etf_universe.get("major_passive_etfs", []):
            stocks.update(str(s) for s in e.get("approx_weights", {}).keys())
        for ev in self.etf_rebalance_events:
            stocks.update(str(s) for s in ev.get("additions", []))
            stocks.update(str(s) for s in ev.get("deletions", []))
        return sorted(stocks)

    def all_tracked_etfs(self) -> list[str]:
        etfs: list[str] = []
        for e in self.etf_universe.get("major_passive_etfs", []):
            etfs.append(str(e["etf_id"]))
        for e in self.etf_universe.get("thematic_etfs", []):
            if str(e["etf_id"]) not in etfs:
                etfs.append(str(e["etf_id"]))
        return etfs


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(root: Path | str | None = None) -> AppConfig:
    root_path = Path(root).resolve() if root is not None else find_project_root()
    settings = _load_yaml(root_path / "config" / "settings.yaml")

    themes_cfg = _load_yaml(root_path / settings["themes"]["curated_path"])
    etf_cfg = _load_yaml(root_path / settings["themes"]["etf_universe_path"])
    rebal_cfg = _load_yaml(root_path / settings["themes"]["etf_rebalance_path"])
    names_cfg = _load_yaml(root_path / "config" / "stock_names.yaml")

    return AppConfig(
        root=root_path,
        settings=settings,
        themes_curated=themes_cfg.get("themes", []),
        etf_universe=etf_cfg,
        etf_rebalance_events=rebal_cfg.get("events", []),
        stock_names={str(k): str(v) for k, v in names_cfg.get("stock_names", {}).items()},
    )
