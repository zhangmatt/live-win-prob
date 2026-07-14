from __future__ import annotations

import numpy as np
import pandas as pd


NEXT_SCORE_TARGET = "next_score_by_possession"
LABEL_COLUMNS = [
    "game_id",
    "play_id",
    "possession_team",
    "next_scoring_team",
    NEXT_SCORE_TARGET,
]


def build_next_score_labels(raw: pd.DataFrame) -> pd.DataFrame:
    """Label whether the pre-play possession team scores the game's next points.

    nflfastR's total score fields are end-of-play values. A score change on row t
    therefore resolves the contract quoted from row t's pre-play state. Future
    score information is returned only as y/metadata and is never a feature.
    Rows after the game's final scoring event have no observable resolution and
    are excluded as right-censored rather than labeled as losses.
    """

    required = [
        "game_id",
        "play_id",
        "home_team",
        "away_team",
        "posteam",
        "total_home_score",
        "total_away_score",
    ]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Next-score labeling requires nflfastR columns: {sorted(missing)}")

    rows = raw[required].copy()
    rows = rows.dropna(subset=["game_id", "play_id", "home_team", "away_team"])
    rows = rows.sort_values(["game_id", "play_id"]).reset_index(drop=True)

    home_total = pd.to_numeric(rows["total_home_score"], errors="coerce")
    away_total = pd.to_numeric(rows["total_away_score"], errors="coerce")
    prior_home = home_total.groupby(rows["game_id"]).shift(fill_value=0)
    prior_away = away_total.groupby(rows["game_id"]).shift(fill_value=0)
    home_delta = home_total - prior_home
    away_delta = away_total - prior_away

    rows["scoring_team"] = pd.NA
    rows.loc[(home_delta > 0) & (away_delta == 0), "scoring_team"] = rows["home_team"]
    rows.loc[(away_delta > 0) & (home_delta == 0), "scoring_team"] = rows["away_team"]

    # bfill includes the current row, which is correct: its state is pre-play and
    # its total-score fields describe the event that occurs after that state.
    rows["next_scoring_team"] = rows.groupby("game_id", sort=False)["scoring_team"].bfill()
    eligible = rows["posteam"].notna() & rows["next_scoring_team"].notna()
    labels = rows.loc[eligible, ["game_id", "play_id", "posteam", "next_scoring_team"]].copy()
    labels = labels.rename(columns={"posteam": "possession_team"})
    labels[NEXT_SCORE_TARGET] = (
        labels["possession_team"].astype(str) == labels["next_scoring_team"].astype(str)
    ).astype(int)
    labels["play_id"] = pd.to_numeric(labels["play_id"], errors="raise").astype(int)
    labels = labels[LABEL_COLUMNS]

    if labels.empty or labels[NEXT_SCORE_TARGET].nunique() != 2:
        raise AssertionError("Next-score labels must be non-empty and contain both outcomes.")
    if labels.duplicated(["game_id", "play_id"]).any():
        raise AssertionError("Next-score labels must be unique by game_id and play_id.")
    return labels.reset_index(drop=True)
