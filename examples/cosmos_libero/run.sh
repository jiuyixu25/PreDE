#!/usr/bin/env bash
# Calibrate on the development set, decide the new candidates, then score the decisions.
set -euo pipefail
cd "$(dirname "$0")"
prede calibrate development.csv -o thresholds.json
prede decide thresholds.json candidates.csv
prede score thresholds.json heldout_results.csv --reference 97/100
