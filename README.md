# NFL Live Win Probability

Research pipeline for NFL match-outcome and next-score probabilities, trained on
real nflfastR play-by-play with an offline fixture. The focus is calibration,
chronological evaluation, and explicit point-in-time guarantees.

## Run

```bash
python3 -m pip install -r requirements.txt
make test                 # offline fixture
make metrics              # real data; network needed on first run
make fixture-metrics      # offline end-to-end smoke run
```

Ignored raw/clean caches live under `data/`; `make metrics` regenerates reports.

## Data and point-in-time state

Models fit on 2015-2021, isotonic calibration fits on 2022, and 2023-2024 is the
untouched 568-game test set. Splits contain whole games with overlap assertions.

| Inputs | Fields |
|---|---|
| Score and time | home score differential, game/quarter clock, period |
| Possession and situation | possession, down, distance, field position |
| Context | timeouts, nflfastR expected points, state interactions |

nflfastR total scores describe the end of a play while situation fields describe
its start. Scores are shifted within game before feature construction. Features
are allow-listed; final scores, winners, IDs, and event labels cannot enter `X`.

## Match-outcome model

LightGBM and a standardized logistic baseline predict `P(home win)`. Held-out
snapshot-weighted results are:

| Model | Brier | Log-loss | ECE raw | ECE isotonic |
|---|---:|---:|---:|---:|
| Logistic | 0.158759 | 0.472275 | 0.016083 | 0.044513 |
| LightGBM | 0.158477 | 0.470038 | 0.015002 | 0.042103 |

Isotonic worsens both models across the season shift. The held-out reliability
plot and one game replay are in `artifacts/reliability.png` and
`artifacts/live_replay_2023_01_ARI_WAS.png`.

## In-game event model

Target: **Will the team possessing the ball at this pre-play snapshot score the
next points before the game ends?** YES resolves when that team scores next. NO
resolves when the opponent scores next or the game ends without another score.

Labels come only from future end-of-play score changes. A scoring play is labeled
from its own pre-play state; defensive scores resolve NO. The event module imports
and subsets the existing `FeatureSet` without rebuilding or changing features.
Tests assert current-play timing, end-game resolution, and exact feature equality.

| Model | Brier | Log-loss | ECE raw | ECE isotonic |
|---|---:|---:|---:|---:|
| Logistic | 0.191122 | 0.560282 | 0.009172 | 0.005603 |
| LightGBM | 0.180809 | 0.532783 | 0.007186 | 0.009947 |

The event test has 92,971 examples and a 64.98% YES rate. Isotonic helps logistic
slightly but hurts LightGBM. Raw LightGBM is used for the quote demo; both raw and
isotonic probabilities remain in the audit CSV.

![Next-score reliability](artifacts/next_score_reliability.png)

`quote_binary_contract` converts event probability into complementary YES/NO
bid-ask quotes using the configured absolute half-spread. Example rows are in
`artifacts/next_score_quotes_2023_01_ARI_WAS.csv`.

## Limitations

Metrics weight snapshots, so long games and drives contribute more observations.
There is no team-strength or market prior, injury/personnel input, weather, play
clock, garbage-time regime, latency model, inventory control, or exposure limit.
Other event markets need separate labels and evaluation. Choosing raw LightGBM
after this test is research selection, not a second untouched validation.
