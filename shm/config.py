from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from shm import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "shm" / "configs" / "default.yaml"


def load_config(path: Path | None = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with cfg_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data["_root"] = str(REPO_ROOT)
    return data


def resolve_path(cfg: Dict[str, Any], relative: str) -> Path:
    return Path(cfg["_root"]) / relative
