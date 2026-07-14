from live_win_prob.calibration import ProbabilityCalibrator, classification_metrics
from live_win_prob.config import load_config
from live_win_prob.data import build_event_table, load_raw_pbp
from live_win_prob.features import build_feature_frame
from live_win_prob.model import make_logistic_model, time_ordered_game_split
from live_win_prob.quoting import quote_binary_contract, quote_from_home_probability


def test_split_is_by_game_and_time_ordered():
    config = load_config()
    events = build_event_table(load_raw_pbp(config), sport=config.sport)
    split = time_ordered_game_split(build_feature_frame(events), test_season=config.resolved_test_season)

    assert max(split.train_seasons) < min(split.calibration_seasons)
    assert max(split.calibration_seasons) < min(split.test_seasons)
    assert set(split.meta_train["game_id"]).isdisjoint(split.meta_calib["game_id"])
    assert set(split.meta_train["game_id"]).isdisjoint(split.meta_test["game_id"])
    assert set(split.meta_calib["game_id"]).isdisjoint(split.meta_test["game_id"])


def test_logistic_calibration_and_quote_smoke():
    config = load_config()
    events = build_event_table(load_raw_pbp(config), sport=config.sport)
    split = time_ordered_game_split(build_feature_frame(events), test_season=config.resolved_test_season)

    model = make_logistic_model(config.random_state)
    model.fit(split.X_train, split.y_train)
    calib_prob = model.predict_proba(split.X_calib)[:, 1]
    test_prob = model.predict_proba(split.X_test)[:, 1]
    calibrated = ProbabilityCalibrator(config.calibration_method).fit(calib_prob, split.y_calib).predict(test_prob)
    metrics = classification_metrics(split.y_test, calibrated)
    quote = quote_from_home_probability(float(calibrated[0]), edge_bps=config.quote_edge_bps)
    event_quote = quote_binary_contract(0.62, edge_bps=100)

    assert 0 <= metrics["brier"] <= 1
    assert metrics["log_loss"] > 0
    assert 0 <= metrics["ece"] <= 1
    assert 0 <= quote.home_bid <= quote.home_ask <= 1
    assert 0 <= quote.away_bid <= quote.away_ask <= 1
    assert event_quote.yes_bid == 0.61
    assert event_quote.yes_ask == 0.63
    assert event_quote.no_bid == 0.37
    assert event_quote.no_ask == 0.39
