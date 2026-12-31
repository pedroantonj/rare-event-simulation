PY = .venv/bin/python

.PHONY: setup test figures

setup:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[test]"

test:
	$(PY) -m pytest -q

figures:
	$(PY) experiments/phase1_plain_mc.py
	$(PY) experiments/phase2_constant_drift.py
	$(PY) experiments/phase3_time_dependent_drift.py
	$(PY) experiments/phase4_asian_barrier.py
	$(PY) experiments/phase5_comparison.py
	$(PY) experiments/phase6_heston.py
