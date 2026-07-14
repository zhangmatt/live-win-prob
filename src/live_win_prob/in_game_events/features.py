from __future__ import annotations

import numpy as np
import pandas as pd

from live_win_prob.features import FeatureSet
from live_win_prob.in_game_events.targets import NEXT_SCORE_TARGET


def build_next_score_feature_set(base: FeatureSet, labels: pd.DataFrame) -> FeatureSet:
    """Attach an event label to an unchanged subset of the win-model features."""

    required = {"game_id", "play_id", "possession_team", "next_scoring_team", NEXT_SCORE_TARGET}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Next-score label table is missing columns: {sorted(missing)}")

    keys = base.meta[["game_id", "play_id"]].copy()
    keys["base_row"] = np.arange(len(keys))
    joined = keys.merge(labels, on=["game_id", "play_id"], how="inner", validate="one_to_one")
    base_rows = joined["base_row"].to_numpy(dtype=int)

    X = base.X.iloc[base_rows].reset_index(drop=True)
    y = joined[NEXT_SCORE_TARGET].astype(int).reset_index(drop=True).rename(NEXT_SCORE_TARGET)
    meta = base.meta.iloc[base_rows].reset_index(drop=True)
    meta["possession_team"] = joined["possession_team"].to_numpy()
    meta["next_scoring_team"] = joined["next_scoring_team"].to_numpy()

    if list(X.columns) != base.feature_columns:
        raise AssertionError("The event model must reuse the base feature columns unchanged.")
    pd.testing.assert_frame_equal(X, base.X.iloc[base_rows].reset_index(drop=True))
    return FeatureSet(X=X, y=y, meta=meta, feature_columns=list(base.feature_columns))
