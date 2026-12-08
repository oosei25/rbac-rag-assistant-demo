.PHONY: install lock test test-unit test-integration test-security test-e2e security-report

# Commands run inside the uv-managed environment. Override with `RUN=` to use
# an already-activated virtualenv instead.
RUN ?= uv run --locked --all-extras
SECURITY_REPORT_DIR ?= reports/security-evals

install:
	uv sync --locked --all-extras

lock:
	uv lock

test:
	$(RUN) pytest

test-unit:
	$(RUN) pytest -m unit

test-integration:
	$(RUN) pytest -m integration

test-security:
	$(RUN) pytest -m security

test-e2e:
	$(RUN) pytest -o "addopts=-ra --strict-markers" -m e2e tests/e2e

security-report:
	$(RUN) python -m evals.runner --output-dir $(SECURITY_REPORT_DIR)
