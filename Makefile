.PHONY: demo test app generate clean

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
STREAMLIT := .venv/bin/streamlit

generate:
	$(PYTHON) -m sim.generator

test:
	$(PYTEST) -v

demo: generate test
	@echo "CausalTwin data generated and all tests passed."
	@echo "Launch dashboard with: $(STREAMLIT) run app/dashboard.py"

app:
	$(STREAMLIT) run app/dashboard.py

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache data/*.csv data/*.json
