from __future__ import annotations

from live_win_prob.model import SplitFrames
from live_win_prob.report import ModelResult


def build_event_metrics_block(split: SplitFrames, model_results: list[ModelResult]) -> str:
    lines = [
        "IN_GAME_EVENT_METRICS",
        "target: next_score_by_possession",
        "target_definition: current pre-play possession team scores the next points in the game",
        f"train_seasons: {','.join(map(str, split.train_seasons))}",
        f"calibration_seasons: {','.join(map(str, split.calibration_seasons))}",
        f"test_seasons: {','.join(map(str, split.test_seasons))}",
        f"train_games: {split.meta_train['game_id'].nunique()}",
        f"calibration_games: {split.meta_calib['game_id'].nunique()}",
        f"test_games: {split.meta_test['game_id'].nunique()}",
        f"train_examples: {len(split.X_train)}",
        f"calibration_examples: {len(split.X_calib)}",
        f"test_examples: {len(split.X_test)}",
        f"train_positive_rate: {split.y_train.mean():.6f}",
        f"calibration_positive_rate: {split.y_calib.mean():.6f}",
        f"test_positive_rate: {split.y_test.mean():.6f}",
    ]
    for result in model_results:
        prefix = result.name
        lines.extend(
            [
                f"{prefix}_test_brier_before_calibration: {result.raw_test_metrics['brier']:.6f}",
                f"{prefix}_test_log_loss_before_calibration: {result.raw_test_metrics['log_loss']:.6f}",
                f"{prefix}_test_ece_before_calibration: {result.raw_test_metrics['ece']:.6f}",
                f"{prefix}_test_brier_after_calibration: {result.calibrated_test_metrics['brier']:.6f}",
                f"{prefix}_test_log_loss_after_calibration: {result.calibrated_test_metrics['log_loss']:.6f}",
                f"{prefix}_test_ece_after_calibration: {result.calibrated_test_metrics['ece']:.6f}",
                f"{prefix}_test_ece_delta_after_minus_before: "
                f"{result.calibrated_test_metrics['ece'] - result.raw_test_metrics['ece']:.6f}",
            ]
        )
    lines.append("END_IN_GAME_EVENT_METRICS")
    return "\n".join(lines)
