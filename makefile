PYTHON ?= python3

MAX_DEPTH ?= 5
MIN_SAMPLES_SPLIT ?= 4
MIN_SAMPLES_LEAF ?= 2
CRITERION ?= gini
TEST_RATIO ?= 0.25
SEED ?= 42

.PHONY: install data run clean

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) src/main.py data --seed $(SEED)

run:
	$(PYTHON) src/main.py run \
		--max-depth $(MAX_DEPTH) \
		--min-samples-split $(MIN_SAMPLES_SPLIT) \
		--min-samples-leaf $(MIN_SAMPLES_LEAF) \
		--criterion $(CRITERION) \
		--test-ratio $(TEST_RATIO) \
		--seed $(SEED)

# Remove generated artifacts (keeps source).
clean:
	rm -rf output
	rm -f dataset/classification.csv dataset/meta.csv
	find . -type d -name '__pycache__' -exec rm -rf {} +
	find . -type d -name '.ipynb_checkpoints' -exec rm -rf {} +
