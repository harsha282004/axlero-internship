#!/usr/bin/env bash
set -euo pipefail

python -m py_compile src/data_prep.py src/train_baseline.py src/evaluate.py tests/test_pipeline.py
python -m unittest discover -s tests -v
python src/train_baseline.py --data-dir "${1:-data}"
