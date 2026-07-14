from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from live_win_prob.calibration import plot_reliability
from live_win_prob.config import AppConfig
from live_win_prob.features import FeatureSet
from live_win_prob.in_game_events.calibration import EventCalibration, calibrate_event_models
from live_win_prob.in_game_events.model import EventModelFit, fit_next_score_models
from live_win_prob.in_game_events.report import build_event_metrics_block
from live_win_prob.quoting import add_binary_quotes


@dataclass(frozen=True)
class EventPipelineResult:
    metrics_block: str
    reliability_plot: Path
    quote_csv: Path


def run_next_score_pipeline(raw: pd.DataFrame, base_features: FeatureSet, config: AppConfig) -> EventPipelineResult:
    fit = fit_next_score_models(raw, base_features, config)
    calibrated = calibrate_event_models(fit, config.calibration_method)

    reliability_plot = config.artifacts_dir / "next_score_reliability.png"
    plot_reliability(
        {
            "LightGBM raw": (fit.split.y_test, fit.test_probabilities["lightgbm"]),
            "LightGBM calibrated": (
                fit.split.y_test,
                calibrated.calibrated_test_probabilities["lightgbm"],
            ),
            "Logistic raw": (fit.split.y_test, fit.test_probabilities["logistic"]),
            "Logistic calibrated": (
                fit.split.y_test,
                calibrated.calibrated_test_probabilities["logistic"],
            ),
        },
        reliability_plot,
        title="Next-score contract reliability",
        x_label="Predicted P(YES)",
        y_label="Observed YES rate",
    )

    quotes, quote_csv = _build_event_quotes(fit, calibrated, config)
    quotes.to_csv(quote_csv, index=False)
    return EventPipelineResult(
        metrics_block=build_event_metrics_block(fit.split, calibrated.model_results),
        reliability_plot=reliability_plot,
        quote_csv=quote_csv,
    )


def _build_event_quotes(
    fit: EventModelFit,
    calibrated: EventCalibration,
    config: AppConfig,
) -> tuple[pd.DataFrame, Path]:
    game_id = str(fit.split.meta_test["game_id"].iloc[0])
    mask = (fit.split.meta_test["game_id"] == game_id).to_numpy()
    quotes = fit.split.meta_test.loc[mask].reset_index(drop=True).copy()
    quotes["event_outcome"] = fit.split.y_test.loc[mask].to_numpy()
    quotes["yes_probability"] = fit.test_probabilities["lightgbm"][mask]
    quotes["isotonic_yes_probability"] = calibrated.calibrated_test_probabilities["lightgbm"][mask]
    quotes = add_binary_quotes(quotes, "yes_probability", edge_bps=config.quote_edge_bps)
    quotes = quotes.sort_values("play_id").reset_index(drop=True)

    safe_game_id = game_id.replace("/", "_")
    quote_csv = config.artifacts_dir / f"next_score_quotes_{safe_game_id}.csv"
    return quotes, quote_csv
