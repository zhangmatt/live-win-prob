from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from live_win_prob.calibration import classification_metrics
from live_win_prob.config import AppConfig
from live_win_prob.features import FeatureSet
from live_win_prob.in_game_events.features import build_next_score_feature_set
from live_win_prob.in_game_events.targets import build_next_score_labels
from live_win_prob.model import SplitFrames, explicit_time_ordered_game_split, make_gbm_model, make_logistic_model


@dataclass(frozen=True)
class EventModelFit:
    split: SplitFrames
    estimators: dict[str, Any]
    calibration_probabilities: dict[str, np.ndarray]
    test_probabilities: dict[str, np.ndarray]
    raw_test_metrics: dict[str, dict[str, float]]


def fit_next_score_models(raw: pd.DataFrame, base_features: FeatureSet, config: AppConfig) -> EventModelFit:
    event_features = build_next_score_feature_set(base_features, build_next_score_labels(raw))
    split = explicit_time_ordered_game_split(
        event_features,
        train_seasons=config.train_seasons,
        calibration_seasons=config.calibration_seasons,
        test_seasons=config.resolved_test_seasons,
    )
    model_specs = {
        "logistic": make_logistic_model(config.random_state),
        "lightgbm": make_gbm_model(config.random_state, config.model.get("lightgbm", {})),
    }

    calibration_probabilities = {}
    test_probabilities = {}
    raw_test_metrics = {}
    for name, estimator in model_specs.items():
        estimator.fit(split.X_train, split.y_train)
        calibration_probabilities[name] = estimator.predict_proba(split.X_calib)[:, 1]
        test_probabilities[name] = estimator.predict_proba(split.X_test)[:, 1]
        raw_test_metrics[name] = classification_metrics(split.y_test, test_probabilities[name])

    return EventModelFit(
        split=split,
        estimators=model_specs,
        calibration_probabilities=calibration_probabilities,
        test_probabilities=test_probabilities,
        raw_test_metrics=raw_test_metrics,
    )
