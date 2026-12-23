PY ?= python

.PHONY: lint tables figures

lint:
	ruff check .

tables:
	$(PY) scripts/make_tables.py

figures:
	$(PY) scripts/make_figures.py
