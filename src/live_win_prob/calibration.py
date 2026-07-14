from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


EPS = 1e-6


@dataclass
class ProbabilityCalibrator:
    method: str = "isotonic"

    def fit(self, probabilities: np.ndarray, y: pd.Series | np.ndarray) -> "ProbabilityCalibrator":
        probabilities = clip_probs(probabilities)
        target = np.asarray(y).astype(int)
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self.model_.fit(probabilities, target)
        elif self.method == "platt":
            self.model_ = LogisticRegression(max_iter=1000)
            self.model_.fit(_logit(probabilities).reshape(-1, 1), target)
        else:
            raise ValueError(f"Unknown calibration method={self.method!r}.")
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = clip_probs(probabilities)
        if not hasattr(self, "model_"):
            raise RuntimeError("ProbabilityCalibrator must be fit before predict.")
        if self.method == "isotonic":
            calibrated = self.model_.predict(probabilities)
        else:
            calibrated = self.model_.predict_proba(_logit(probabilities).reshape(-1, 1))[:, 1]
        return clip_probs(calibrated)


def clip_probs(probabilities: np.ndarray | pd.Series) -> np.ndarray:
    return np.clip(np.asarray(probabilities, dtype=float), EPS, 1.0 - EPS)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    probabilities = clip_probs(probabilities)
    return np.log(probabilities / (1.0 - probabilities))


def classification_metrics(y_true: pd.Series | np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    probabilities = clip_probs(probabilities)
    y_arr = np.asarray(y_true).astype(int)
    return {
        "brier": float(brier_score_loss(y_arr, probabilities)),
        "log_loss": float(log_loss(y_arr, probabilities, labels=[0, 1])),
        "ece": float(expected_calibration_error(y_arr, probabilities, n_bins=n_bins)),
    }


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> float:
    table = reliability_table(y_true, probabilities, n_bins=n_bins)
    if table.empty:
        return 0.0
    weights = table["count"] / table["count"].sum()
    return float((weights * (table["empirical_win_rate"] - table["mean_predicted"]).abs()).sum())


def reliability_table(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    y_arr = np.asarray(y_true).astype(int)
    probabilities = clip_probs(probabilities)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probabilities, bins[1:-1], right=True)
    rows: list[dict[str, float]] = []
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        rows.append(
            {
                "bin": float(bin_id),
                "bin_left": float(bins[bin_id]),
                "bin_right": float(bins[bin_id + 1]),
                "count": int(mask.sum()),
                "mean_predicted": float(probabilities[mask].mean()),
                "empirical_win_rate": float(y_arr[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_reliability(
    curves: dict[str, tuple[pd.Series | np.ndarray, np.ndarray]],
    path: Path,
    n_bins: int = 10,
    title: str = "Held-out reliability curve",
    x_label: str = "Predicted P(home win)",
    y_label: str = "Observed home win rate",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1, label="perfect calibration")
    palette = ["#006d77", "#d62828", "#2a9d8f", "#6d597a", "#f77f00"]
    for idx, (label, (y_true, probabilities)) in enumerate(curves.items()):
        table = reliability_table(y_true, probabilities, n_bins=n_bins)
        if table.empty:
            continue
        ax.plot(
            table["mean_predicted"],
            table["empirical_win_rate"],
            marker="o",
            linewidth=1.8,
            color=palette[idx % len(palette)],
            label=label,
        )
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
