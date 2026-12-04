.PHONY: setup test leakage-test sample pipeline sim reproduce clean

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -e ".[dev,forecast,k8s,demo]"

test:
	$(PYTHON) -m pytest -v

leakage-test:
	$(PYTHON) -m pytest tests/test_leakage.py -v

sample:
	$(PYTHON) -m kpredict.cli generate-sample

pipeline:
	$(PYTHON) -m kpredict.cli prepare-data
	$(PYTHON) -m kpredict.cli train-baselines

sim:
	$(PYTHON) -m kpredict.cli simulate

reproduce:
	$(PYTHON) -m kpredict.cli reproduce

clean:
	rm -rf data/processed/* reports/tables/* reports/figures/* .pytest_cache
