PYTHON ?= .venv/bin/python
export MPLCONFIGDIR := $(CURDIR)/.cache
export LOKY_MAX_CPU_COUNT := 4
export PYTHONUNBUFFERED := 1

.PHONY: setup reproduce strict focus demo serve test report check

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

reproduce:
	$(PYTHON) assets.py
	$(PYTHON) dense.py
	$(PYTHON) prepare.py
	$(PYTHON) learn.py
	$(PYTHON) focus.py
	$(PYTHON) transfer.py
	$(PYTHON) evaluate.py
	$(PYTHON) audit.py
	$(PYTHON) strict.py
	$(PYTHON) charts.py
	$(PYTHON) overview.py
	$(PYTHON) -m unittest -v

strict:
	$(PYTHON) strict.py

focus:
	$(PYTHON) focus.py
	$(PYTHON) transfer.py
	$(PYTHON) evaluate.py
	$(PYTHON) charts.py

demo:
	$(PYTHON) demo.py -k 3

serve:
	$(PYTHON) demo.py --serve

test:
	$(PYTHON) -m unittest -v

report:
	$(PYTHON) report.py

check:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
