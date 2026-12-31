# Times are for an Apple M1 (8 cores). QUICK=1 runs a reduced configuration
# that writes to results/quick/. WORKERS sets the number of processes.
PY = .venv/bin/python
V = experiments/validation

.PHONY: setup test references sample-size coverage timing efficiency robustness \
        heston-bias diagnostic studies figures report baseline all

setup:            ## create .venv with pinned versions
	python3 -m venv .venv
	$(PY) -m pip install -e ".[test]"

test:             ## unit tests (seconds)
	$(PY) -m pytest -q

references:       ## out: results/references.csv (~2 min)
	$(PY) $(V)/references.py

sample-size:      ## in: references; out: results/sample_size/replications.csv.gz (~5 min)
	$(PY) $(V)/sample_size.py

coverage:         ## in: references; out: results/coverage/ (~6 min)
	$(PY) $(V)/coverage.py

timing:           ## out: results/timing/ ; keep the machine idle (~3 min)
	$(PY) $(V)/timing.py

efficiency:       ## in: references, timing; out: results/sample_size/efficiency.csv (~2 min)
	$(PY) $(V)/efficiency.py

robustness:       ## in: references, timing; out: results/robustness/ (~30 min)
	$(PY) $(V)/robustness.py
	$(PY) $(V)/boundary.py

heston-bias:      ## out: results/robustness/heston_*.csv (~5 min)
	$(PY) $(V)/heston_bias.py

diagnostic:       ## in: references; out: results/robustness/diagnostic*.csv (~10 min)
	$(PY) $(V)/diagnostic.py
	$(PY) $(V)/diagnostic_revised.py

studies: references timing sample-size coverage efficiency robustness heston-bias diagnostic

figures:          ## in: saved CSVs only; out: figures/, report/tables/, summaries (seconds)
	$(PY) $(V)/analyse.py

report:           ## in: figures, tables; needs latexmk or tectonic
	@cd report && if command -v latexmk >/dev/null; then latexmk -pdf -interaction=nonstopmode report.tex; \
	elif command -v tectonic >/dev/null; then tectonic report.tex; \
	else echo "No LaTeX found: compile report/report.tex elsewhere (e.g. Overleaf)."; exit 1; fi

baseline:         ## original phase 1-6 experiments (~25 min)
	$(PY) experiments/phase1_plain_mc.py
	$(PY) experiments/phase2_constant_drift.py
	$(PY) experiments/phase3_time_dependent_drift.py
	$(PY) experiments/phase4_asian_barrier.py
	$(PY) experiments/phase5_comparison.py
	$(PY) experiments/phase6_heston.py

all: test studies figures
