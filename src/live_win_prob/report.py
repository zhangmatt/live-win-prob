from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from live_win_prob.model import SplitFrames


@dataclass(frozen=True)
class ModelResult:
    name: str
    raw_test_metrics: dict[str, float]
    calibrated_test_metrics: dict[str, float]


def build_resume_metrics_block(
    split: SplitFrames,
    model_results: list[ModelResult],
    sport: str,
    data_source: str,
) -> str:
    lines = [
        "RESUME_METRICS",
        f"sport: {sport}",
        f"data_source: {data_source}",
        f"train_seasons: {','.join(map(str, split.train_seasons))}",
        f"calibration_seasons: {','.join(map(str, split.calibration_seasons))}",
        f"test_seasons: {','.join(map(str, split.test_seasons))}",
        f"train_games: {split.meta_train['game_id'].nunique()}",
        f"calibration_games: {split.meta_calib['game_id'].nunique()}",
        f"model_development_games: {split.meta_train['game_id'].nunique() + split.meta_calib['game_id'].nunique()}",
        f"test_games: {split.meta_test['game_id'].nunique()}",
        f"train_play_by_play_rows: {len(split.X_train)}",
        f"calibration_play_by_play_rows: {len(split.X_calib)}",
        f"model_development_play_by_play_rows: {len(split.X_train) + len(split.X_calib)}",
        f"test_play_by_play_rows: {len(split.X_test)}",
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
                f"{prefix}_test_ece_delta_after_minus_before: {result.calibrated_test_metrics['ece'] - result.raw_test_metrics['ece']:.6f}",
            ]
        )
    lines.append("END_RESUME_METRICS")
    return "\n".join(lines)


def write_metrics_markdown(
    path: Path,
    block: str,
    reliability_plot: Path,
    replay_plot: Path,
    quote_csv: Path,
    event_block: str,
    event_reliability_plot: Path,
    event_quote_csv: Path,
) -> None:
    path.write_text(
        "\n".join(
            [
                "# Metrics",
                "",
                "```text",
                block,
                "```",
                "",
                "```text",
                event_block,
                "```",
                "",
                f"- Reliability plot: [{reliability_plot.as_posix()}]({reliability_plot.as_posix()})",
                f"- Live replay plot: [{replay_plot.as_posix()}]({replay_plot.as_posix()})",
                f"- Replay quotes: [{quote_csv.as_posix()}]({quote_csv.as_posix()})",
                f"- Next-score reliability: [{event_reliability_plot.as_posix()}]({event_reliability_plot.as_posix()})",
                f"- Next-score quotes: [{event_quote_csv.as_posix()}]({event_quote_csv.as_posix()})",
                "",
            ]
        ),
        encoding="utf-8",
    )


def plot_live_replay(replay: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(
        replay["game_minutes_elapsed"],
        replay["home_win_probability"],
        color="#006d77",
        linewidth=2.0,
    )
    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, max(60.0, float(replay["game_minutes_elapsed"].max())))
    ax.set_xlabel("Game minutes elapsed")
    ax.set_ylabel("Calibrated P(home win)")
    game_id = replay["game_id"].iloc[0]
    home_team = replay["home_team"].iloc[0]
    away_team = replay["away_team"].iloc[0]
    ax.set_title(f"Live replay: {away_team} at {home_team} ({game_id})")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
