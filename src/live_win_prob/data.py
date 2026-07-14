from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from live_win_prob.config import AppConfig


EVENT_SCHEMA: dict[str, str] = {
    "sport": "Sport identifier, e.g. nfl.",
    "season": "League season.",
    "week": "NFL week if available.",
    "game_id": "Stable game identifier.",
    "play_id": "Provider play identifier ordered within game.",
    "event_index": "Zero-based row order within game after cleaning.",
    "game_date": "Game date if available.",
    "home_team": "Home team abbreviation.",
    "away_team": "Away team abbreviation.",
    "possession_team": "Team with possession at the snapshot.",
    "defense_team": "Defending team at the snapshot.",
    "period": "NFL quarter/overtime period.",
    "game_seconds_remaining": "Seconds left in regulation clock context.",
    "quarter_seconds_remaining": "Seconds left in current quarter.",
    "down": "Current down, 1-4.",
    "ydstogo": "Yards to gain for a first down or score.",
    "yardline_100": "Yards from opponent end zone from possession perspective.",
    "home_score": "Home score at the snapshot.",
    "away_score": "Away score at the snapshot.",
    "score_diff_home": "Home score minus away score at the snapshot.",
    "possession_home": "1 when the home team has possession, else 0.",
    "home_timeouts_remaining": "Home timeouts remaining at the snapshot.",
    "away_timeouts_remaining": "Away timeouts remaining at the snapshot.",
    "expected_points": "Point-in-time expected-points context from possession perspective.",
    "final_home_score": "Final home score, used only for labels/evaluation.",
    "final_away_score": "Final away score, used only for labels/evaluation.",
    "winner": "Eventual game winner abbreviation.",
    "home_win": "Binary label: 1 if home team wins, else 0.",
}

EVENT_COLUMNS = list(EVENT_SCHEMA)

RAW_NFL_MIN_COLUMNS = {
    "season",
    "game_id",
    "play_id",
    "home_team",
    "away_team",
    "posteam",
    "defteam",
    "qtr",
    "game_seconds_remaining",
    "home_score",
    "away_score",
}

NFL_PBP_COLUMNS = [
    "game_id",
    "play_id",
    "home_team",
    "away_team",
    "posteam",
    "defteam",
    "qtr",
    "game_seconds_remaining",
    "total_home_score",
    "total_away_score",
    "down",
    "ydstogo",
    "yardline_100",
    "quarter_seconds_remaining",
    "home_timeouts_remaining",
    "away_timeouts_remaining",
    "ep",
    "week",
    "game_date",
]

NFLFASTR_PBP_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
    "play_by_play_{season}.parquet"
)


def load_raw_pbp(config: AppConfig) -> pd.DataFrame:
    """Load raw play-by-play and cache online pulls before cleaning.

    Fixture mode keeps tests independent of network access. Online mode reads the
    same nflfastR parquet releases used by nfl_data_py and caches the combined pull.
    """

    if config.sport != "nfl":
        raise NotImplementedError(f"Only NFL is implemented; got sport={config.sport!r}.")

    config.raw_cache_dir.mkdir(parents=True, exist_ok=True)

    if config.data_source == "fixture":
        raw = pd.read_csv(config.fixture_path)
        cache_path = config.raw_cache_dir / "nfl_fixture_raw.parquet"
        raw.to_parquet(cache_path, index=False)
        return raw

    if config.data_source in {"nflfastR", "nfl_data_py"}:
        return _load_nflfastR(config.seasons, config.raw_cache_dir)

    raise ValueError(f"Unknown data_source={config.data_source!r}.")


def _load_nflfastR(seasons: tuple[int, ...], raw_cache_dir: Path) -> pd.DataFrame:
    season_slug = f"{min(seasons)}_{max(seasons)}"
    cache_path = raw_cache_dir / f"nflfastR_pbp_{season_slug}.parquet"
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if not cached.empty and "season" in cached.columns:
            cached_seasons = set(pd.to_numeric(cached["season"], errors="coerce").dropna().astype(int))
            if set(seasons).issubset(cached_seasons):
                return cached

    import certifi

    # nfl_data_py reads these same nflverse release files. Reading them directly
    # avoids its obsolete pandas pin while retaining the canonical data source.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

    season_frames = []
    for season in seasons:
        url = NFLFASTR_PBP_URL.format(season=season)
        try:
            frame = pd.read_parquet(url, columns=NFL_PBP_COLUMNS)
        except Exception as exc:
            raise RuntimeError(f"Could not load nflfastR play-by-play for {season} from {url}.") from exc
        frame["season"] = season
        season_frames.append(frame)

    raw = pd.concat(season_frames, ignore_index=True)
    if raw.empty:
        raise RuntimeError("nflfastR returned no rows; check network access and requested seasons.")
    raw.to_parquet(cache_path, index=False)
    return raw


def build_event_table(raw: pd.DataFrame, sport: str = "nfl") -> pd.DataFrame:
    if sport != "nfl":
        raise NotImplementedError(f"Only NFL is implemented; got sport={sport!r}.")

    normalized = _normalize_nfl_columns(raw)
    missing = RAW_NFL_MIN_COLUMNS - set(normalized.columns)
    if missing:
        raise ValueError(f"Raw NFL data missing required columns: {sorted(missing)}")

    final_scores = _final_scores_from_scoreboard(normalized)
    working = normalized.copy()
    working = working.dropna(subset=["game_id", "play_id", "qtr", "game_seconds_remaining"])
    working = working.dropna(subset=["home_team", "away_team", "posteam", "home_score", "away_score"])
    working = working.loc[pd.to_numeric(working["qtr"], errors="coerce") <= 4].copy()
    working = _drop_clock_reversal_rows(working)
    working = _drop_score_reversal_rows(working)

    for col in ("down", "ydstogo", "yardline_100", "quarter_seconds_remaining"):
        if col not in working.columns:
            working[col] = np.nan

    if "home_timeouts_remaining" not in working.columns:
        working["home_timeouts_remaining"] = 3
    if "away_timeouts_remaining" not in working.columns:
        working["away_timeouts_remaining"] = 3

    if "expected_points" not in working.columns:
        if "ep" in working.columns:
            working["expected_points"] = working["ep"]
        else:
            working["expected_points"] = _fallback_expected_points(working)

    working = working.drop(columns=[c for c in ("final_home_score", "final_away_score") if c in working])
    working = working.merge(final_scores, on="game_id", how="left")

    working["final_margin_home"] = working["final_home_score"] - working["final_away_score"]
    working = working.loc[working["final_margin_home"] != 0].copy()

    working["winner"] = np.where(
        working["final_margin_home"] > 0,
        working["home_team"],
        working["away_team"],
    )
    working["home_win"] = (working["final_margin_home"] > 0).astype(int)

    working["score_diff_home"] = working["home_score"] - working["away_score"]
    working["possession_home"] = (working["posteam"] == working["home_team"]).astype(int)

    if "week" not in working.columns:
        working["week"] = pd.NA
    if "game_date" not in working.columns:
        working["game_date"] = pd.NaT

    events = pd.DataFrame(
        {
            "sport": "nfl",
            "season": working["season"].astype(int),
            "week": working["week"],
            "game_id": working["game_id"].astype(str),
            "play_id": working["play_id"].astype(float).astype(int),
            "game_date": working["game_date"],
            "home_team": working["home_team"].astype(str),
            "away_team": working["away_team"].astype(str),
            "possession_team": working["posteam"].astype(str),
            "defense_team": working["defteam"].astype(str),
            "period": working["qtr"].astype(float).astype(int),
            "game_seconds_remaining": pd.to_numeric(working["game_seconds_remaining"], errors="coerce"),
            "quarter_seconds_remaining": pd.to_numeric(working["quarter_seconds_remaining"], errors="coerce"),
            "down": pd.to_numeric(working["down"], errors="coerce"),
            "ydstogo": pd.to_numeric(working["ydstogo"], errors="coerce"),
            "yardline_100": pd.to_numeric(working["yardline_100"], errors="coerce"),
            "home_score": pd.to_numeric(working["home_score"], errors="coerce"),
            "away_score": pd.to_numeric(working["away_score"], errors="coerce"),
            "score_diff_home": pd.to_numeric(working["score_diff_home"], errors="coerce"),
            "possession_home": working["possession_home"].astype(int),
            "home_timeouts_remaining": pd.to_numeric(working["home_timeouts_remaining"], errors="coerce"),
            "away_timeouts_remaining": pd.to_numeric(working["away_timeouts_remaining"], errors="coerce"),
            "expected_points": pd.to_numeric(working["expected_points"], errors="coerce"),
            "final_home_score": pd.to_numeric(working["final_home_score"], errors="coerce"),
            "final_away_score": pd.to_numeric(working["final_away_score"], errors="coerce"),
            "winner": working["winner"].astype(str),
            "home_win": working["home_win"].astype(int),
        }
    )

    events = events.dropna(
        subset=[
            "game_seconds_remaining",
            "home_score",
            "away_score",
            "score_diff_home",
            "home_win",
        ]
    )
    events = events.sort_values(["season", "game_id", "play_id"]).reset_index(drop=True)
    events["event_index"] = events.groupby("game_id").cumcount()
    events = events[EVENT_COLUMNS]
    validate_event_table(events)
    return events


def save_event_table(events: pd.DataFrame, config: AppConfig) -> Path:
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    path = config.processed_dir / f"{config.sport}_events.parquet"
    events.to_parquet(path, index=False)
    return path


def validate_event_table(events: pd.DataFrame) -> None:
    missing = set(EVENT_COLUMNS) - set(events.columns)
    if missing:
        raise AssertionError(f"Event table missing schema columns: {sorted(missing)}")

    null_cols = [
        "season",
        "game_id",
        "play_id",
        "period",
        "game_seconds_remaining",
        "home_score",
        "away_score",
        "score_diff_home",
        "possession_home",
        "home_win",
    ]
    null_counts = events[null_cols].isna().sum()
    if null_counts.any():
        raise AssertionError(f"Unexpected nulls in event table: {null_counts[null_counts > 0].to_dict()}")

    if not np.allclose(events["score_diff_home"], events["home_score"] - events["away_score"]):
        raise AssertionError("score_diff_home must equal home_score - away_score at the snapshot.")

    label_counts = events.groupby("game_id")["home_win"].nunique()
    if (label_counts != 1).any():
        bad = label_counts[label_counts != 1].index.tolist()
        raise AssertionError(f"home_win label changed within game(s): {bad}")

    sorted_events = events.sort_values(["game_id", "play_id"])
    clock_diffs = sorted_events.groupby("game_id")["game_seconds_remaining"].diff()
    if (clock_diffs > 1e-9).any():
        bad_game = sorted_events.loc[clock_diffs > 1e-9, "game_id"].iloc[0]
        raise AssertionError(f"game_seconds_remaining increased within game {bad_game}.")

    home_score_diffs = sorted_events.groupby("game_id")["home_score"].diff()
    away_score_diffs = sorted_events.groupby("game_id")["away_score"].diff()
    if (home_score_diffs < -1e-9).any() or (away_score_diffs < -1e-9).any():
        bad_game = sorted_events.loc[(home_score_diffs < -1e-9) | (away_score_diffs < -1e-9), "game_id"].iloc[0]
        raise AssertionError(f"Scoreboard decreased within game {bad_game}.")


def _normalize_nfl_columns(raw: pd.DataFrame) -> pd.DataFrame:
    normalized = raw.copy()
    rename_map = {}
    # nflfastR total_*_score is the end-of-play scoreboard, while down, distance,
    # possession, field position, and EP describe the start of that play. Shift
    # scores once within game so every feature in a snapshot has one timestamp.
    if {"total_home_score", "total_away_score"}.issubset(normalized.columns):
        normalized = normalized.sort_values(["game_id", "play_id"])
        normalized["home_score"] = normalized.groupby("game_id")["total_home_score"].shift(fill_value=0)
        normalized["away_score"] = normalized.groupby("game_id")["total_away_score"].shift(fill_value=0)
    if "qtr" not in normalized.columns and "quarter" in normalized.columns:
        rename_map["quarter"] = "qtr"
    if "posteam" not in normalized.columns and "possession_team" in normalized.columns:
        rename_map["possession_team"] = "posteam"
    if "defteam" not in normalized.columns and "defense_team" in normalized.columns:
        rename_map["defense_team"] = "defteam"
    if "ep" in normalized.columns and "expected_points" not in normalized.columns:
        rename_map["ep"] = "expected_points"
    return normalized.rename(columns=rename_map)


def _final_scores_from_scoreboard(normalized: pd.DataFrame) -> pd.DataFrame:
    home_score_col = "total_home_score" if "total_home_score" in normalized.columns else "home_score"
    away_score_col = "total_away_score" if "total_away_score" in normalized.columns else "away_score"
    required = {"game_id", "play_id", home_score_col, away_score_col}
    missing = required - set(normalized.columns)
    if missing:
        raise ValueError(f"Cannot derive final scores; missing columns: {sorted(missing)}")
    finals = (
        normalized.dropna(subset=["game_id", "play_id", home_score_col, away_score_col])
        .sort_values(["game_id", "play_id"])
        .groupby("game_id", as_index=False)
        .tail(1)[["game_id", home_score_col, away_score_col]]
        .rename(columns={home_score_col: "final_home_score", away_score_col: "final_away_score"})
    )
    return finals


def _drop_clock_reversal_rows(working: pd.DataFrame) -> pd.DataFrame:
    ordered = working.sort_values(["game_id", "play_id"]).copy()
    clock = pd.to_numeric(ordered["game_seconds_remaining"], errors="coerce")
    prior_min_clock = clock.groupby(ordered["game_id"]).cummin().groupby(ordered["game_id"]).shift()
    keep_mask = prior_min_clock.isna() | (clock <= prior_min_clock + 1e-9)
    return ordered.loc[keep_mask].copy()


def _drop_score_reversal_rows(working: pd.DataFrame) -> pd.DataFrame:
    ordered = working.sort_values(["game_id", "play_id"]).copy()
    home_score = pd.to_numeric(ordered["home_score"], errors="coerce")
    away_score = pd.to_numeric(ordered["away_score"], errors="coerce")
    prior_home_max = home_score.groupby(ordered["game_id"]).cummax().groupby(ordered["game_id"]).shift()
    prior_away_max = away_score.groupby(ordered["game_id"]).cummax().groupby(ordered["game_id"]).shift()
    keep_mask = (
        prior_home_max.isna()
        | (
            (home_score >= prior_home_max - 1e-9)
            & (away_score >= prior_away_max - 1e-9)
        )
    )
    return ordered.loc[keep_mask].copy()


def _fallback_expected_points(rows: pd.DataFrame) -> pd.Series:
    yardline = pd.to_numeric(rows.get("yardline_100", 50), errors="coerce").fillna(50)
    down = pd.to_numeric(rows.get("down", 1), errors="coerce").fillna(1)
    ydstogo = pd.to_numeric(rows.get("ydstogo", 10), errors="coerce").fillna(10)
    # This fallback is intentionally simple and uses only current state fields.
    return ((100 - yardline) / 12.0) + (5 - down) * 0.18 - ydstogo * 0.04 - 3.0
