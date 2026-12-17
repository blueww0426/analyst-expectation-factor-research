"""Locate the project and read its JSON-compatible research YAML."""

import json
from pathlib import Path


def load_research_config(start: Path | None = None) -> tuple[Path, dict]:
    """Resolve local configuration and its project-relative input paths."""
    location = (start or Path.cwd()).resolve()
    for folder in (location, *location.parents):
        config = folder / "configs/research.yaml"
        if config.is_file() and (folder / "pyproject.toml").is_file():
            return folder, json.loads(config.read_text(encoding="utf-8"))
    raise FileNotFoundError("请从项目根目录或其 notebooks/ 目录启动 Jupyter。")
