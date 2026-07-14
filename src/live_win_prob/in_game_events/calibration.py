from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from live_win_prob.calibration import ProbabilityCalibrator, classification_metrics
from live_win_prob.in_game_events.model import EventModelFit
from live_win_prob.report import ModelResult


@dataclass(frozen=True)
class EventCalibration:
    calibrators: dict[str, ProbabilityCalibrator]
    calibrated_test_probabilities: dict[str, np.ndarray]
    model_results: list[ModelResult]


def calibrate_event_models(fit: EventModelFit, method: str) -> EventCalibration:
    calibrators = {}
    calibrated_test_probabilities = {}
    model_results = []
    for name in fit.estimators:
        calibrator = ProbabilityCalibrator(method=method).fit(
            fit.calibration_probabilities[name],
            fit.split.y_calib,
        )
        calibrated_test = calibrator.predict(fit.test_probabilities[name])
        calibrators[name] = calibrator
        calibrated_test_probabilities[name] = calibrated_test
        model_results.append(
            ModelResult(
                name=name,
                raw_test_metrics=fit.raw_test_metrics[name],
                calibrated_test_metrics=classification_metrics(fit.split.y_test, calibrated_test),
            )
        )
    return EventCalibration(
        calibrators=calibrators,
        calibrated_test_probabilities=calibrated_test_probabilities,
        model_results=model_results,
    )
