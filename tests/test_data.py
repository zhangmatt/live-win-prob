import pandas as pd

from live_win_prob.config import load_config
from live_win_prob.data import EVENT_COLUMNS, build_event_table, load_raw_pbp


def test_event_table_schema_and_labels():
    config = load_config()
    raw = load_raw_pbp(config)
    events = build_event_table(raw, sport=config.sport)

    assert list(events.columns) == EVENT_COLUMNS
    assert events["game_id"].nunique() == 30
    assert events.groupby("game_id")["home_win"].nunique().max() == 1
    assert (events["score_diff_home"] == events["home_score"] - events["away_score"]).all()


def test_nflfastR_end_of_play_score_is_shifted_to_pre_play_state():
    raw = pd.DataFrame(
        {
            "season": [2023, 2023, 2023],
            "game_id": ["2023_01_A_B"] * 3,
            "play_id": [1, 2, 3],
            "home_team": ["B"] * 3,
            "away_team": ["A"] * 3,
            "posteam": ["B"] * 3,
            "defteam": ["A"] * 3,
            "qtr": [1, 1, 1],
            "game_seconds_remaining": [3600, 3500, 3490],
            "quarter_seconds_remaining": [900, 800, 790],
            "down": [1, 1, 1],
            "ydstogo": [10, 10, 2],
            "yardline_100": [75, 20, 2],
            "total_home_score": [0, 6, 7],
            "total_away_score": [0, 0, 0],
            "home_timeouts_remaining": [3, 3, 3],
            "away_timeouts_remaining": [3, 3, 3],
            "ep": [0.2, 4.1, 0.9],
        }
    )

    events = build_event_table(raw)

    assert events.loc[events["play_id"] == 2, "home_score"].item() == 0
    assert events.loc[events["play_id"] == 3, "home_score"].item() == 6
    assert events["final_home_score"].eq(7).all()
