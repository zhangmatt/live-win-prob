# NFL Live Win Probability

Research pipeline mapping an NFL game snapshot to `P(home win)`. It evaluates on
real nflfastR data and ships an offline fixture. The focus is calibration without leakage.

## Run

```bash
python3 -m pip install -r requirements.txt
make test                 # offline, deterministic fixture
make metrics              # real data; network needed on first run
make fixture-metrics      # small offline end-to-end smoke run
```

`make metrics` downloads selected nflfastR parquet columns, caches them in
`data/raw/`, and regenerates `metrics.md` and `artifacts/`.

## Data and features

Models fit on 2015-2021, isotonic calibration fits on 2022, and 2023-2024 is the
untouched 568-game, 92,971-snapshot test set.

| Event fields | Meaning |
|---|---|
| `game_id`, `play_id`, `season`, `period` | identity and ordering |
| `home_score`, `away_score`, clocks | score and time at play start |
| `posteam`, `down`, `ydstogo`, `yardline_100` | possession and situation |
| timeouts, nflfastR `ep` | remaining resources and expected-points context |
| `winner`, `home_win`, final scores | labels only; excluded from features |

nflfastR's total scores are shifted from end-of-play to match pre-play situation
fields. Inputs are allow-listed; labels and IDs are prohibited. Chronological
splits contain whole games, with assertions against overlap.

## Models and calibration

The baseline is standardized logistic regression. The primary model is LightGBM
with median imputation. Both predict every held-out snapshot. Metrics are
snapshot-weighted and computed only on 2023-2024.

| Model | Brier | Log-loss | ECE raw | ECE isotonic |
|---|---:|---:|---:|---:|
| Logistic | 0.158759 | 0.472275 | 0.016083 | 0.044513 |
| LightGBM | 0.158477 | 0.470038 | 0.015002 | 0.042103 |

Isotonic calibration fit on 2022 makes all three held-out metrics worse. The raw
models are better calibrated across this season shift; the negative result is
retained rather than selecting a calibrator on the test set. Full counts and
before/after metrics are in [metrics.md](metrics.md).

![Held-out reliability curves](artifacts/reliability.png)

## Replay and quotes

The pipeline replays a held-out game and converts the model probability into
complementary home/away bid-ask quotes with a configurable half-spread.

![Held-out live replay](artifacts/live_replay_2023_01_ARI_WAS.png)

`quote_binary_contract` applies the same conversion to any supplied binary event
probability. This repository models match outcome only; pricing a next-score or
drive event still requires a separately trained event-probability model.

## Limitations

No team-strength prior, market prior, injuries, personnel, weather, play clock,
or explicit garbage-time regime is modeled. Overtime snapshots are excluded,
though overtime outcomes label regulation states. Rows within a game are highly
correlated, isotonic uses one season, and the quote demo omits latency, inventory,
exposure limits, and market microstructure.
