from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("data/fixtures/nfl_pbp_fixture.csv")
RNG = np.random.default_rng(20240710)
TEAMS = [
    "ARI",
    "ATL",
    "BAL",
    "BUF",
    "CAR",
    "CHI",
    "CIN",
    "CLE",
    "DAL",
    "DEN",
    "DET",
    "GB",
    "HOU",
    "IND",
    "JAX",
    "KC",
    "LV",
    "LAC",
    "LAR",
    "MIA",
]
SCORE_SEQUENCES = {
    10: [7, 3],
    13: [7, 3, 3],
    14: [7, 7],
    16: [7, 3, 3, 3],
    17: [7, 7, 3],
    20: [7, 7, 3, 3],
    21: [7, 7, 7],
    23: [7, 7, 3, 3, 3],
    24: [7, 7, 7, 3],
    27: [7, 7, 7, 3, 3],
    28: [7, 7, 7, 7],
    30: [7, 7, 7, 3, 3, 3],
    31: [7, 7, 7, 7, 3],
    34: [7, 7, 7, 7, 3, 3],
}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    play_id = 100
    for season in (2021, 2022, 2023):
        for game_no in range(10):
            home_team = TEAMS[(game_no * 2 + season) % len(TEAMS)]
            away_team = TEAMS[(game_no * 2 + season + 7) % len(TEAMS)]
            game_id = f"{season}_{game_no + 1:02d}_{away_team}_{home_team}"
            week = game_no + 1

            home_final, away_final = _final_scores(season, game_no)
            home_events = _score_events(home_final, home_bias=0.08 * ((game_no % 3) - 1))
            away_events = _score_events(away_final, home_bias=-0.08 * (((game_no + 1) % 3) - 1))
            elapsed_times = _elapsed_snapshots(game_no)

            for snap_idx, elapsed in enumerate(elapsed_times):
                remaining = max(0, 3600 - int(elapsed))
                qtr = min(4, int(elapsed // 900) + 1)
                quarter_elapsed = int(elapsed - (qtr - 1) * 900)
                quarter_remaining = max(0, 900 - quarter_elapsed)

                home_score = _score_at(home_events, elapsed)
                away_score = _score_at(away_events, elapsed)
                possession_home = (snap_idx + game_no + season) % 2 == 0
                posteam = home_team if possession_home else away_team
                defteam = away_team if possession_home else home_team
                drive_phase = ((snap_idx * 17 + game_no * 11) % 100) / 100.0
                yardline_100 = int(np.clip(92 - 74 * drive_phase + RNG.normal(0, 4), 1, 99))
                down = int((snap_idx % 4) + 1)
                ydstogo = int(np.clip(10 - ((snap_idx * 3 + game_no) % 9), 1, 20))

                home_timeouts = _timeouts_remaining(qtr, quarter_remaining, home=True, game_no=game_no)
                away_timeouts = _timeouts_remaining(qtr, quarter_remaining, home=False, game_no=game_no)
                ep_possession = ((100 - yardline_100) / 12.0) + (5 - down) * 0.18 - ydstogo * 0.04 - 3.0

                rows.append(
                    {
                        "season": season,
                        "week": week,
                        "game_id": game_id,
                        "game_date": f"{season}-09-{week + 1:02d}",
                        "play_id": play_id,
                        "home_team": home_team,
                        "away_team": away_team,
                        "posteam": posteam,
                        "defteam": defteam,
                        "qtr": qtr,
                        "game_seconds_remaining": remaining,
                        "quarter_seconds_remaining": quarter_remaining,
                        "down": down,
                        "ydstogo": ydstogo,
                        "yardline_100": yardline_100,
                        "home_score": home_score,
                        "away_score": away_score,
                        "total_home_score": home_score,
                        "total_away_score": away_score,
                        "home_timeouts_remaining": home_timeouts,
                        "away_timeouts_remaining": away_timeouts,
                        "expected_points": round(float(ep_possession), 4),
                        "final_home_score": home_final,
                        "final_away_score": away_final,
                    }
                )
                play_id += int(RNG.integers(3, 12))
    pd.DataFrame(rows).to_csv(OUT, index=False)


def _final_scores(season: int, game_no: int) -> tuple[int, int]:
    finals = [13, 17, 20, 21, 23, 24, 27, 28, 30, 31, 34]
    home = finals[(season + game_no * 3) % len(finals)]
    away = finals[(season * 2 + game_no * 5 + 4) % len(finals)]
    if home == away:
        away = finals[(finals.index(away) + 2) % len(finals)]
    # Force both classes in each season and keep a modest season-to-season drift.
    if game_no % 2 == 0 and home < away:
        home, away = away, home
    if game_no % 2 == 1 and home > away:
        home, away = away, home
    return home, away


def _score_events(final_score: int, home_bias: float) -> list[tuple[int, int]]:
    increments = SCORE_SEQUENCES[final_score]
    base_times = np.linspace(420, 3420, num=len(increments))
    jitter = RNG.normal(loc=home_bias * 250, scale=125, size=len(increments))
    times = np.clip(base_times + jitter, 120, 3570).astype(int)
    return sorted(zip(times.tolist(), increments), key=lambda item: item[0])


def _elapsed_snapshots(game_no: int) -> list[int]:
    base = np.linspace(0, 3600, 64)
    jitter = RNG.normal(0, 10 + game_no, size=len(base))
    elapsed = np.clip(base + jitter, 0, 3600).astype(int)
    elapsed[0] = 0
    elapsed[-1] = 3600
    return sorted(set(elapsed.tolist()))


def _score_at(events: list[tuple[int, int]], elapsed: int) -> int:
    return int(sum(points for event_time, points in events if event_time <= elapsed))


def _timeouts_remaining(qtr: int, quarter_remaining: int, home: bool, game_no: int) -> int:
    if qtr in (1, 3):
        return 3
    used = 0
    if quarter_remaining < 300:
        used += 1
    if quarter_remaining < 120 and ((game_no + int(home)) % 2 == 0):
        used += 1
    if quarter_remaining < 45 and ((game_no + int(home)) % 3 == 0):
        used += 1
    return max(0, 3 - used)


if __name__ == "__main__":
    main()
