.PHONY: quickstart test
PYTHON ?= python
quickstart: test
test:
	$(PYTHON) -m unittest discover -s tests -v
