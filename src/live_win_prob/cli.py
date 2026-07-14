from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from live_win_prob.calibration import ProbabilityCalibrator, classification_metrics, plot_reliability
from live_win_prob.config import AppConfig, load_config
from live_win_prob.data import build_event_table, load_raw_pbp, save_event_table
from live_win_prob.features import build_feature_frame
from live_win_prob.in_game_events.pipeline import run_next_score_pipeline
from live_win_prob.model import explicit_time_ordered_game_split, make_gbm_model, make_logistic_model
from live_win_prob.quoting import add_quotes
from live_win_prob.report import ModelResult, build_resume_metrics_block, plot_live_replay, write_metrics_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Live win-probability research pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    metrics_parser = subparsers.add_parser("metrics", help="Train, calibrate, plot, and write metrics.md")
    metrics_parser.add_argument("--config", default="configs/nfl_fixture.yaml")
    args = parser.parse_args()

    if args.command == "metrics":
        config = load_config(args.config)
        block = run_metrics(config)
        print(block)


def run_metrics(config: AppConfig) -> str:
    raw = load_raw_pbp(config)
    events = build_event_table(raw, sport=config.sport)
    save_event_table(events, config)
    features = build_feature_frame(events)
    split = explicit_time_ordered_game_split(
        features,
        train_seasons=config.train_seasons,
        calibration_seasons=config.calibration_seasons,
        test_seasons=config.resolved_test_seasons,
    )

    model_specs = {
        "logistic": make_logistic_model(config.random_state),
        "lightgbm": make_gbm_model(config.random_state, config.model.get("lightgbm", {})),
    }

    model_results: list[ModelResult] = []
    probability_outputs: dict[str, dict[str, np.ndarray]] = {}
    fitted_models = {}
    fitted_calibrators = {}

    for name, estimator in model_specs.items():
        estimator.fit(split.X_train, split.y_train)
        raw_calib = estimator.predict_proba(split.X_calib)[:, 1]
        raw_test = estimator.predict_proba(split.X_test)[:, 1]

        calibrator = ProbabilityCalibrator(method=config.calibration_method).fit(raw_calib, split.y_calib)
        calibrated_test = calibrator.predict(raw_test)

        probability_outputs[name] = {
            "raw_test": raw_test,
            "calibrated_test": calibrated_test,
        }
        fitted_models[name] = estimator
        fitted_calibrators[name] = calibrator
        model_results.append(
            ModelResult(
                name=name,
                raw_test_metrics=classification_metrics(split.y_test, raw_test),
                calibrated_test_metrics=classification_metrics(split.y_test, calibrated_test),
            )
        )

    reliability_plot = config.artifacts_dir / "reliability.png"
    plot_reliability(
        {
            "LightGBM raw": (split.y_test, probability_outputs["lightgbm"]["raw_test"]),
            "LightGBM calibrated": (split.y_test, probability_outputs["lightgbm"]["calibrated_test"]),
            "Logistic raw": (split.y_test, probability_outputs["logistic"]["raw_test"]),
            "Logistic calibrated": (split.y_test, probability_outputs["logistic"]["calibrated_test"]),
        },
        reliability_plot,
    )

    replay, replay_plot, quote_csv = _build_live_replay(config, split, fitted_models["lightgbm"], fitted_calibrators["lightgbm"])
    plot_live_replay(replay, replay_plot)
    replay.to_csv(quote_csv, index=False)

    block = build_resume_metrics_block(
        split=split,
        model_results=model_results,
        sport=config.sport,
        data_source=config.data_source,
    )
    event_result = run_next_score_pipeline(raw, features, config)
    write_metrics_markdown(
        Path("metrics.md"),
        block=block,
        reliability_plot=reliability_plot,
        replay_plot=replay_plot,
        quote_csv=quote_csv,
        event_block=event_result.metrics_block,
        event_reliability_plot=event_result.reliability_plot,
        event_quote_csv=event_result.quote_csv,
    )
    return f"{block}\n\n{event_result.metrics_block}"


def _build_live_replay(config: AppConfig, split, estimator, calibrator) -> tuple[pd.DataFrame, Path, Path]:
    replay_game_id = str(split.meta_test["game_id"].iloc[0])
    mask = split.meta_test["game_id"] == replay_game_id
    replay_meta = split.meta_test.loc[mask].reset_index(drop=True)
    replay_features = split.X_test.loc[mask].reset_index(drop=True)

    raw_prob = estimator.predict_proba(replay_features)[:, 1]
    calibrated_prob = calibrator.predict(raw_prob)
    replay = replay_meta.copy()
    replay["home_win_probability"] = calibrated_prob
    replay["raw_home_win_probability"] = raw_prob
    replay["game_minutes_elapsed"] = (3600.0 - replay["game_seconds_remaining"].astype(float)) / 60.0
    replay = add_quotes(replay, edge_bps=config.quote_edge_bps)
    replay = replay.sort_values("play_id").reset_index(drop=True)

    safe_game_id = replay_game_id.replace("/", "_")
    replay_plot = config.artifacts_dir / f"live_replay_{safe_game_id}.png"
    quote_csv = config.artifacts_dir / f"replay_quotes_{safe_game_id}.csv"
    return replay, replay_plot, quote_csv


if __name__ == "__main__":
    main()
