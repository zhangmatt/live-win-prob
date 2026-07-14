from live_win_prob.config import load_config
from live_win_prob.data import build_event_table, load_raw_pbp
from live_win_prob.features import FEATURE_COLUMNS, build_feature_frame


def test_feature_engineering_is_point_in_time():
    config = load_config()
    events = build_event_table(load_raw_pbp(config), sport=config.sport)
    features = build_feature_frame(events)

    assert features.feature_columns == FEATURE_COLUMNS
    assert len(features.X) == len(events)
    assert "home_win" not in features.X.columns
    assert not any("final" in column for column in features.X.columns)
    assert features.y.name == "home_win"

