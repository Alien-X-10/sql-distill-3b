PYTHON ?= python

.PHONY: sandboxes distill filter eval test

sandboxes:
	$(PYTHON) schemas/build_sandboxes.py
	$(PYTHON) schemas/build_holdout_eval.py

distill:
	$(PYTHON) data_pipeline/01_distill_teacher.py --target-count 5000 --batch-size 14 --provider auto --rpm 10

filter:
	$(PYTHON) data_pipeline/02_verify_and_filter.py

eval:
	$(PYTHON) eval/benchmark.py

test:
	$(PYTHON) -m pytest -v
