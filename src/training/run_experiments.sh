#!/usr/bin/env bash
# Train every (crop, architecture, mode) combination with identical settings.
# Usage (from the repository root):
#   bash src/training/run_experiments.sh                       # ResNet18 + MobileNetV3 Small
#   ARCHITECTURES="efficientnet_b0" bash src/training/run_experiments.sh
# Logs go to results/logs/<crop>_<architecture>_<mode>.log
set -euo pipefail
cd "$(dirname "$0")/../.."

PYTHON="${PYTHON:-.venv/bin/python}"
CROPS="${CROPS:-wheat chickpea soybean}"
ARCHITECTURES="${ARCHITECTURES:-resnet18 mobilenet_v3_small}"
MODES="${MODES:-frozen finetune}"
mkdir -p results/logs

for crop in $CROPS; do
  for architecture in $ARCHITECTURES; do
    for mode in $MODES; do
      log="results/logs/${crop}_${architecture}_${mode}.log"
      echo "=== $(date '+%H:%M:%S') ${crop} ${architecture} ${mode}"
      "$PYTHON" src/training/train_transfer.py --crop "$crop" --architecture "$architecture" --mode "$mode" \
        > "$log" 2>&1 || { echo "FAILED — see $log"; continue; }
      tail -2 "$log" | head -1
    done
  done
done
echo "=== $(date '+%H:%M:%S') all runs finished"
