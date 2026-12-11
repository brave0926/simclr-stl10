#!/usr/bin/env bash
# Stage 3: SimCLR (self-supervised) vs supervised ResNet-18 on STL-10.
#   1. SimCLR pre-training on the 100k unlabeled images (EPOCHS)
#   2. linear evaluation of the SimCLR encoder (frozen) on the 5k labeled images
#   3. linear evaluation of a RANDOM encoder (reference: what features does pre-training add?)
#   4. supervised ResNet-18 trained end-to-end on the 5k labeled images (same EPOCHS)
#   5. plot curves + results table
#
# Usage:
#   ./run_all.sh                                                     # full run
#   EPOCHS=1 LIN_EPOCHS=2 MAX_BATCHES=20 OUT=runs_test ./run_all.sh  # quick check
set -e

EPOCHS="${EPOCHS:-50}"
LIN_EPOCHS="${LIN_EPOCHS:-100}"
MAX_BATCHES="${MAX_BATCHES:-0}"
OUT="${OUT:-runs}"
WORKERS="${WORKERS:-8}"
echo "EPOCHS=$EPOCHS LIN_EPOCHS=$LIN_EPOCHS MAX_BATCHES=$MAX_BATCHES OUT=$OUT WORKERS=$WORKERS"

python pretrain.py --epochs "$EPOCHS" --max-batches "$MAX_BATCHES" --workers "$WORKERS" --out "$OUT"
python linear_eval.py --encoder "$OUT/simclr/encoder.pt" --name linear_simclr --epochs "$LIN_EPOCHS" --workers "$WORKERS" --out "$OUT"
python linear_eval.py --encoder random --name linear_random --epochs "$LIN_EPOCHS" --workers "$WORKERS" --out "$OUT"
python supervised.py --epochs "$EPOCHS" --workers "$WORKERS" --out "$OUT"
python plot.py --runs "$OUT"
