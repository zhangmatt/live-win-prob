# Metrics

```text
RESUME_METRICS
sport: nfl
data_source: nflfastR
train_seasons: 2015,2016,2017,2018,2019,2020,2021
calibration_seasons: 2022
test_seasons: 2023,2024
train_games: 1877
calibration_games: 280
model_development_games: 2157
test_games: 568
train_play_by_play_rows: 312388
calibration_play_by_play_rows: 45615
model_development_play_by_play_rows: 358003
test_play_by_play_rows: 92971
logistic_test_brier_before_calibration: 0.158759
logistic_test_log_loss_before_calibration: 0.472275
logistic_test_ece_before_calibration: 0.016083
logistic_test_brier_after_calibration: 0.162153
logistic_test_log_loss_after_calibration: 0.482992
logistic_test_ece_after_calibration: 0.044513
logistic_test_ece_delta_after_minus_before: 0.028431
lightgbm_test_brier_before_calibration: 0.158477
lightgbm_test_log_loss_before_calibration: 0.470038
lightgbm_test_ece_before_calibration: 0.015002
lightgbm_test_brier_after_calibration: 0.161578
lightgbm_test_log_loss_after_calibration: 0.480018
lightgbm_test_ece_after_calibration: 0.042103
lightgbm_test_ece_delta_after_minus_before: 0.027101
END_RESUME_METRICS
```

```text
IN_GAME_EVENT_METRICS
target: next_score_by_possession
target_definition: current pre-play possession team scores next before game end
train_seasons: 2015,2016,2017,2018,2019,2020,2021
calibration_seasons: 2022
test_seasons: 2023,2024
train_games: 1877
calibration_games: 280
test_games: 568
train_examples: 312388
calibration_examples: 45615
test_examples: 92971
train_positive_rate: 0.640850
calibration_positive_rate: 0.648975
test_positive_rate: 0.649751
logistic_test_brier_before_calibration: 0.191122
logistic_test_log_loss_before_calibration: 0.560282
logistic_test_ece_before_calibration: 0.009172
logistic_test_brier_after_calibration: 0.190975
logistic_test_log_loss_after_calibration: 0.560096
logistic_test_ece_after_calibration: 0.005603
logistic_test_ece_delta_after_minus_before: -0.003569
lightgbm_test_brier_before_calibration: 0.180809
lightgbm_test_log_loss_before_calibration: 0.532783
lightgbm_test_ece_before_calibration: 0.007186
lightgbm_test_brier_after_calibration: 0.181011
lightgbm_test_log_loss_after_calibration: 0.533474
lightgbm_test_ece_after_calibration: 0.009947
lightgbm_test_ece_delta_after_minus_before: 0.002761
END_IN_GAME_EVENT_METRICS
```

- Reliability plot: [artifacts/reliability.png](artifacts/reliability.png)
- Live replay plot: [artifacts/live_replay_2023_01_ARI_WAS.png](artifacts/live_replay_2023_01_ARI_WAS.png)
- Replay quotes: [artifacts/replay_quotes_2023_01_ARI_WAS.csv](artifacts/replay_quotes_2023_01_ARI_WAS.csv)
- Next-score reliability: [artifacts/next_score_reliability.png](artifacts/next_score_reliability.png)
- Next-score quotes: [artifacts/next_score_quotes_2023_01_ARI_WAS.csv](artifacts/next_score_quotes_2023_01_ARI_WAS.csv)
