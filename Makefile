IMAGE := yubi-mm:1.0.0

.PHONY: run test build local-run local-test clean

## One command: build the image and run the end-to-end benchmark (< 3 min).
run: build
	docker run --rm -t -v "$(CURDIR)/results:/app/results" $(IMAGE)

## Full invariant / edge-case / unit test suite inside the same image.
test: build
	docker run --rm $(IMAGE) python -m pytest -p no:cacheprovider

build:
	docker build -t $(IMAGE) .

## Without Docker (Python 3.12): pip install --no-deps -r requirements.lock
local-run:
	PYTHONPATH=src python -m mm.run

local-test:
	python -m pytest

clean:
	rm -rf .pytest_cache .hypothesis src/mm/__pycache__ src/mm/agents/__pycache__ tests/__pycache__
