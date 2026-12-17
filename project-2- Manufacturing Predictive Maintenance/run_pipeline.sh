#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python -m py_compile src/*.py tests/*.py
python -m unittest discover -s tests -v

if [[ "${1:-}" == "--smoke" ]]; then
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  python src/generate_sample_data.py --out-dir "$TMP_DIR"
  python src/train_baseline.py --data-dir "$TMP_DIR" --val-start "2015-01-03 00:00:00"
  python src/compare_models.py --data-dir "$TMP_DIR" --val-start "2015-01-03 00:00:00" --output-dir "$TMP_DIR/day2"
  python src/plot_results.py --data-dir "$TMP_DIR" --val-start "2015-01-03 00:00:00" --output-dir "$TMP_DIR/day2/plots"
  python src/error_analysis.py --data-dir "$TMP_DIR" --val-start "2015-01-03 00:00:00" --output-dir "$TMP_DIR/day2"
else
  DATA_DIR="${1:-data}"
  if [[ -f "$DATA_DIR/PdM_telemetry.csv" ]]; then
    python src/train_baseline.py --data-dir "$DATA_DIR"
    python src/compare_models.py --data-dir "$DATA_DIR"
    python src/plot_results.py --data-dir "$DATA_DIR"
    python src/error_analysis.py --data-dir "$DATA_DIR"
  else
    echo "Skipping baseline/comparison run: PdM_telemetry.csv not found in '$DATA_DIR' (pass --smoke or a valid data directory)."
  fi
fi
