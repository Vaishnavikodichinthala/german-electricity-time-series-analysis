from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import random

import numpy as np
import tensorflow as tf
import yaml


@dataclass
class ProjectPaths:
    root: Path
    source_load_csv: Path
    source_weather_csv: Path
    curated_dir: Path
    charts_dir: Path
    results_dir: Path
    logs_dir: Path
    model_dir: Path
    final_lstm_model: Path


class Settings:
    def __init__(self, root: Path, data: dict[str, Any]):
        self.root = root
        self.data = data
        paths_cfg = data["paths"]
        self.paths = ProjectPaths(
            root=root,
            source_load_csv=(root / paths_cfg["source_load_csv"]).resolve(),
            source_weather_csv=(root / paths_cfg["source_weather_csv"]).resolve(),
            curated_dir=(root / paths_cfg["curated_dir"]).resolve(),
            charts_dir=(root / paths_cfg["charts_dir"]).resolve(),
            results_dir=(root / paths_cfg["results_dir"]).resolve(),
            logs_dir=(root / paths_cfg["logs_dir"]).resolve(),
            model_dir=(root / paths_cfg["model_dir"]).resolve(),
            final_lstm_model=(root / paths_cfg["final_lstm_model"]).resolve(),
        )

    @property
    def seed(self) -> int:
        return int(self.data["random_seed"])


def load_settings(root: Path | None = None) -> Settings:
    if root is None:
        root = Path(__file__).resolve().parents[1]
    with (root / "parameters.yml").open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    settings = Settings(root, data)
    for p in [
        settings.paths.curated_dir,
        settings.paths.charts_dir,
        settings.paths.results_dir,
        settings.paths.logs_dir,
        settings.paths.model_dir,
    ]:
        p.mkdir(parents=True, exist_ok=True)
    return settings


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
