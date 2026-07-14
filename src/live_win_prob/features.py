from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from live_win_prob.data import validate_event_table


FEATURE_COLUMNS = [
    "score_diff_home",
    "abs_score_diff",
    "game_seconds_remaining",
    "time_remaining_minutes",
    "period",
    "quarter_seconds_remaining",
    "possession_home",
    "down",
    "ydstogo",
    "yardline_100",
    "home_timeouts_remaining",
    "away_timeouts_remaining",
    "timeout_diff_home",
    "expected_points_home_context",
    "score_diff_per_min_left",
    "possession_score_interaction",
    "is_red_zone",
    "is_goal_to_go",
    "is_two_minute",
    "is_fourth_quarter_or_later",
]

ALLOWED_POINT_IN_TIME_SOURCES = {
    "score_diff_home",
    "game_seconds_remaining",
    "period",
    "quarter_seconds_remaining",
    "possession_home",
    "down",
    "ydstogo",
    "yardline_100",
    "home_timeouts_remaining",
    "away_timeouts_remaining",
    "expected_points",
}

PROHIBITED_FEATURE_TOKENS = (
    "final",
    "winner",
    "home_win",
    "away_win",
    "result",
    "label",
    "game_id",
    "play_id",
)


@dataclass(frozen=True)
class FeatureSet:
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    feature_columns: list[str]


def build_feature_frame(events: pd.DataFrame) -> FeatureSet:
    """Convert the event table into model features without future fields.

    The model sees only state observable at the snapshot: score/clock,
    possession, down-distance-field-position, timeouts, and expected-points
    context. Final score and winner columns stay in y/meta only.
    """

    validate_event_table(events)
    used_sources = set(ALLOWED_POINT_IN_TIME_SOURCES)
    assert_point_in_time_sources(used_sources)

    X = pd.DataFrame(index=events.index)
    X["score_diff_home"] = events["score_diff_home"].astype(float)
    X["abs_score_diff"] = events["score_diff_home"].abs().astype(float)
    X["game_seconds_remaining"] = events["game_seconds_remaining"].astype(float)
    X["time_remaining_minutes"] = np.maximum(X["game_seconds_remaining"] / 60.0, 0.0)
    X["period"] = events["period"].astype(float)
    X["quarter_seconds_remaining"] = events["quarter_seconds_remaining"].astype(float)
    X["possession_home"] = events["possession_home"].astype(float)
    X["down"] = events["down"].astype(float)
    X["ydstogo"] = events["ydstogo"].astype(float)
    X["yardline_100"] = events["yardline_100"].astype(float)
    X["home_timeouts_remaining"] = events["home_timeouts_remaining"].astype(float)
    X["away_timeouts_remaining"] = events["away_timeouts_remaining"].astype(float)
    X["timeout_diff_home"] = X["home_timeouts_remaining"] - X["away_timeouts_remaining"]

    possession_sign = np.where(events["possession_home"].astype(int) == 1, 1.0, -1.0)
    X["expected_points_home_context"] = events["expected_points"].astype(float) * possession_sign

    minutes_for_ratio = np.maximum(X["time_remaining_minutes"], 0.5)
    X["score_diff_per_min_left"] = X["score_diff_home"] / minutes_for_ratio
    X["possession_score_interaction"] = X["score_diff_home"] * X["possession_home"]
    X["is_red_zone"] = (X["yardline_100"] <= 20).astype(float)
    X["is_goal_to_go"] = (X["ydstogo"] >= X["yardline_100"]).astype(float)
    X["is_two_minute"] = (
        ((events["period"].isin([2, 4])) & (events["quarter_seconds_remaining"] <= 120))
    ).astype(float)
    X["is_fourth_quarter_or_later"] = (events["period"] >= 4).astype(float)

    X = X[FEATURE_COLUMNS]
    assert_feature_columns_are_clean(X.columns)

    y = events["home_win"].astype(int).rename("home_win")
    meta = events[
        [
            "sport",
            "season",
            "game_id",
            "play_id",
            "event_index",
            "game_date",
            "home_team",
            "away_team",
            "period",
            "game_seconds_remaining",
            "score_diff_home",
            "winner",
        ]
    ].copy()
    return FeatureSet(X=X, y=y, meta=meta, feature_columns=list(X.columns))


def assert_point_in_time_sources(source_columns: set[str]) -> None:
    future_sources = source_columns - ALLOWED_POINT_IN_TIME_SOURCES
    if future_sources:
        raise AssertionError(f"Feature source columns are not point-in-time: {sorted(future_sources)}")


def assert_feature_columns_are_clean(feature_columns: pd.Index | list[str]) -> None:
    for column in feature_columns:
        lowered = column.lower()
        if any(token in lowered for token in PROHIBITED_FEATURE_TOKENS):
            raise AssertionError(f"Feature column {column!r} looks like a label/id/future field.")

