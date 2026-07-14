import pandas as pd
import pytest

from live_win_prob.data import build_event_table
from live_win_prob.features import build_feature_frame
from live_win_prob.in_game_events.features import build_next_score_feature_set
from live_win_prob.in_game_events.targets import NEXT_SCORE_TARGET, build_next_score_labels
from live_win_prob.quoting import add_binary_quotes


def test_next_score_label_includes_current_play_and_no_score_resolution():
    raw = _event_raw()

    labels = build_next_score_labels(raw)

    assert labels["play_id"].tolist() == [1, 2, 3, 4, 5, 6]
    assert labels[NEXT_SCORE_TARGET].tolist() == [0, 0, 1, 1, 1, 0]
    assert labels.loc[labels["play_id"] == 2, "next_scoring_team"].item() == "A"
    assert labels.loc[labels["play_id"] == 6, "next_scoring_team"].item() == "NO_FURTHER_SCORE"


def test_event_model_reuses_base_point_in_time_features_unchanged():
    raw = _event_raw()
    base = build_feature_frame(build_event_table(raw))

    event_features = build_next_score_feature_set(base, build_next_score_labels(raw))

    assert event_features.feature_columns == base.feature_columns
    assert list(event_features.X.columns) == list(base.X.columns)
    assert event_features.y.name == NEXT_SCORE_TARGET
    assert len(event_features.X) == 6
    assert "next_scoring_team" not in event_features.X.columns


def test_next_score_probability_converts_to_complementary_quotes():
    quoted = add_binary_quotes(pd.DataFrame({"probability": [0.64]}), "probability", edge_bps=125)

    assert quoted.loc[0, "yes_bid"] == pytest.approx(0.6275)
    assert quoted.loc[0, "yes_ask"] == pytest.approx(0.6525)
    assert quoted.loc[0, "no_bid"] == pytest.approx(0.3475)
    assert quoted.loc[0, "no_ask"] == pytest.approx(0.3725)


def test_score_restoration_is_not_labeled_as_a_new_score():
    raw = pd.DataFrame(
        {
            "game_id": ["g"] * 5,
            "play_id": [1, 2, 3, 4, 5],
            "home_team": ["H"] * 5,
            "away_team": ["A"] * 5,
            "posteam": ["H"] * 5,
            "total_home_score": [0, 0, 0, 0, 3],
            "total_away_score": [0, 7, 6, 7, 7],
        }
    )

    labels = build_next_score_labels(raw)

    assert labels.loc[labels["play_id"] == 3, "next_scoring_team"].item() == "H"
    assert labels.loc[labels["play_id"] == 4, "next_scoring_team"].item() == "H"


def _event_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2023] * 6,
            "game_id": ["2023_01_A_H"] * 6,
            "play_id": [1, 2, 3, 4, 5, 6],
            "home_team": ["H"] * 6,
            "away_team": ["A"] * 6,
            "posteam": ["H", "H", "A", "H", "H", "A"],
            "defteam": ["A", "A", "H", "A", "A", "H"],
            "qtr": [1] * 6,
            "game_seconds_remaining": [3600, 3500, 3490, 3300, 3200, 3100],
            "quarter_seconds_remaining": [900, 800, 790, 600, 500, 400],
            "down": [1, 2, 1, 1, 4, 1],
            "ydstogo": [10, 8, 2, 10, 5, 10],
            "yardline_100": [75, 60, 2, 70, 25, 75],
            "total_home_score": [0, 0, 0, 0, 3, 3],
            "total_away_score": [0, 6, 7, 7, 7, 7],
            "home_timeouts_remaining": [3] * 6,
            "away_timeouts_remaining": [3] * 6,
            "ep": [0.2, 1.0, 0.9, 0.3, 2.1, 0.1],
        }
    )
