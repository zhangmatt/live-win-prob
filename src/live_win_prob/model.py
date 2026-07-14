from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from live_win_prob.features import FeatureSet


@dataclass(frozen=True)
class SplitFrames:
    X_train: pd.DataFrame
    y_train: pd.Series
    meta_train: pd.DataFrame
    X_calib: pd.DataFrame
    y_calib: pd.Series
    meta_calib: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series
    meta_test: pd.DataFrame
    train_seasons: tuple[int, ...]
    calibration_seasons: tuple[int, ...]
    test_seasons: tuple[int, ...]


def make_logistic_model(random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    solver="liblinear",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def make_gbm_model(random_state: int, params: dict[str, Any] | None = None):
    params = dict(params or {})
    try:
        from lightgbm import LGBMClassifier

        default_params: dict[str, Any] = {
            "objective": "binary",
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": 1,
        }
        default_params.update(params)
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", LGBMClassifier(**default_params)),
            ]
        )
    except ImportError:
        # The project dependency is LightGBM, but this fallback keeps tests usable
        # in constrained environments while preserving a boosted-tree baseline.
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=float(params.get("learning_rate", 0.05)),
                        max_iter=int(params.get("n_estimators", 80)),
                        random_state=random_state,
                    ),
                ),
            ]
        )


def time_ordered_game_split(features: FeatureSet, test_season: int | None = None) -> SplitFrames:
    return explicit_time_ordered_game_split(features=features, test_seasons=(test_season,) if test_season else None)


def explicit_time_ordered_game_split(
    features: FeatureSet,
    train_seasons: tuple[int, ...] | None = None,
    calibration_seasons: tuple[int, ...] | None = None,
    test_seasons: tuple[int, ...] | None = None,
) -> SplitFrames:
    seasons = tuple(sorted(int(season) for season in features.meta["season"].unique()))
    if len(seasons) < 3:
        raise ValueError("Need at least 3 seasons for train/calibration/test time split.")

    if train_seasons is None or calibration_seasons is None or test_seasons is None:
        resolved_test_seasons = tuple(sorted(int(season) for season in (test_seasons or (seasons[-1],))))
        first_test = min(resolved_test_seasons)
        later = [season for season in seasons if season > max(resolved_test_seasons)]
        if later:
            raise ValueError(
                f"test_seasons={resolved_test_seasons} do not include the latest loaded seasons; later seasons={later}"
            )

        pre_test = [season for season in seasons if season < first_test]
        if len(pre_test) < 2:
            raise ValueError("Need at least two pre-test seasons: one for model fit, one for calibration.")

        resolved_calibration_seasons = tuple(sorted(int(season) for season in (calibration_seasons or (pre_test[-1],))))
        calibration_floor = min(resolved_calibration_seasons)
        resolved_train_seasons = tuple(
            sorted(int(season) for season in (train_seasons or tuple(season for season in pre_test if season < calibration_floor)))
        )
    else:
        resolved_train_seasons = tuple(sorted(int(season) for season in train_seasons))
        resolved_calibration_seasons = tuple(sorted(int(season) for season in calibration_seasons))
        resolved_test_seasons = tuple(sorted(int(season) for season in test_seasons))

    loaded = set(seasons)
    requested = set(resolved_train_seasons) | set(resolved_calibration_seasons) | set(resolved_test_seasons)
    missing = requested - loaded
    if missing:
        raise ValueError(f"Requested split seasons are not loaded: {sorted(missing)}")

    train_mask = features.meta["season"].isin(resolved_train_seasons)
    calib_mask = features.meta["season"].isin(resolved_calibration_seasons)
    test_mask = features.meta["season"].isin(resolved_test_seasons)

    split = SplitFrames(
        X_train=features.X.loc[train_mask].reset_index(drop=True),
        y_train=features.y.loc[train_mask].reset_index(drop=True),
        meta_train=features.meta.loc[train_mask].reset_index(drop=True),
        X_calib=features.X.loc[calib_mask].reset_index(drop=True),
        y_calib=features.y.loc[calib_mask].reset_index(drop=True),
        meta_calib=features.meta.loc[calib_mask].reset_index(drop=True),
        X_test=features.X.loc[test_mask].reset_index(drop=True),
        y_test=features.y.loc[test_mask].reset_index(drop=True),
        meta_test=features.meta.loc[test_mask].reset_index(drop=True),
        train_seasons=resolved_train_seasons,
        calibration_seasons=resolved_calibration_seasons,
        test_seasons=resolved_test_seasons,
    )
    assert_split_is_clean(split)
    return split


def assert_split_is_clean(split: SplitFrames) -> None:
    train_games = set(split.meta_train["game_id"])
    calib_games = set(split.meta_calib["game_id"])
    test_games = set(split.meta_test["game_id"])
    if train_games & calib_games or train_games & test_games or calib_games & test_games:
        raise AssertionError("A game_id appears in more than one split.")

    if not split.train_seasons or not split.calibration_seasons or not split.test_seasons:
        raise AssertionError("Train, calibration, and test splits must all be non-empty.")

    if max(split.train_seasons) >= min(split.calibration_seasons):
        raise AssertionError("Training seasons must precede calibration seasons.")
    if max(split.calibration_seasons) >= min(split.test_seasons):
        raise AssertionError("Calibration seasons must precede test seasons.")

    for name, y in (("train", split.y_train), ("calibration", split.y_calib), ("test", split.y_test)):
        if y.nunique() < 2:
            raise AssertionError(f"{name} split must contain both home wins and away wins.")
