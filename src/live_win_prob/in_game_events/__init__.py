"""Models for binary events that resolve while an NFL game is in progress."""

from live_win_prob.in_game_events.features import build_next_score_feature_set
from live_win_prob.in_game_events.targets import NEXT_SCORE_TARGET, build_next_score_labels

__all__ = ["NEXT_SCORE_TARGET", "build_next_score_feature_set", "build_next_score_labels"]
