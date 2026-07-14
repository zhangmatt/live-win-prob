.PHONY: metrics test fixture fixture-metrics clean

CONFIG ?= configs/nfl_real.yaml
export MPLCONFIGDIR := artifacts/.matplotlib
export MPLBACKEND := Agg

fixture:
	PYTHONPATH=src python3 scripts/build_fixture.py

metrics: fixture
	PYTHONPATH=src python3 -m live_win_prob.cli metrics --config $(CONFIG)

fixture-metrics: fixture
	PYTHONPATH=src python3 -m live_win_prob.cli metrics --config configs/nfl_fixture.yaml

test: fixture
	PYTHONPATH=src python3 -m pytest

clean:
	rm -rf .pytest_cache artifacts/*.png artifacts/*.csv metrics.md data/raw/*.parquet data/processed/*.parquet
