from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration kept sport-aware so NBA can be added later."""

    sport: str = "nfl"
    data_source: str = "fixture"
    seasons: tuple[int, ...] = (2021, 2022, 2023)
    fixture_path: Path = Path("data/fixtures/nfl_pbp_fixture.csv")
    raw_cache_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    train_seasons: tuple[int, ...] | None = None
    calibration_seasons: tuple[int, ...] | None = None
    test_seasons: tuple[int, ...] | None = None
    test_season: int | None = None
    calibration_method: str = "isotonic"
    random_state: int = 7
    quote_edge_bps: float = 150.0
    model: dict[str, Any] = field(default_factory=dict)

    @property
    def resolved_test_season(self) -> int:
        return self.test_season if self.test_season is not None else max(self.seasons)

    @property
    def resolved_test_seasons(self) -> tuple[int, ...]:
        if self.test_seasons is not None:
            return self.test_seasons
        return (self.resolved_test_season,)


def load_config(path: str | Path = "configs/nfl_fixture.yaml") -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    for season_key in ("seasons", "train_seasons", "calibration_seasons", "test_seasons"):
        if season_key in raw and raw[season_key] is not None:
            raw[season_key] = tuple(int(season) for season in raw[season_key])
    for key in ("fixture_path", "raw_cache_dir", "processed_dir", "artifacts_dir"):
        if key in raw:
            raw[key] = Path(raw[key])
    return AppConfig(**raw)
