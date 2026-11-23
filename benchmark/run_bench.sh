#!/usr/bin/env bash
# Runs the milestone benchmark sweep and appends results to benchmark/results/<host>.csv.
#   benchmark/run_bench.sh            # sizes 1024..4096 + LLM shapes, with codec
#   CODEC=0 benchmark/run_bench.sh    # skip the H.265 round trip
set -euo pipefail
cd "$(dirname "$0")/.."
make >/dev/null
BIN=./tcomp_bench
HOST=$(hostname -s)
mkdir -p benchmark/results
CSV=benchmark/results/${HOST}.csv
LOG=benchmark/results/${HOST}.log
rm -f "$CSV" "$LOG"
CODEC=${CODEC:-1}
ITERS=${ITERS:-20}

shapes=(
  "1024 1024" "2048 2048" "4096 4096"
  "768 3072"     # GPT-2 small MLP
  "4096 11008"   # Llama-7B MLP up/gate
  "11008 4096"   # Llama-7B MLP down
  "1000 1004"    # odd shape: padding rows/cols, 4-wide decode fallback
)
for s in "${shapes[@]}"; do
  set -- $s
  echo ">>> $1 x $2" | tee -a "$LOG"
  $BIN --rows "$1" --cols "$2" --iters "$ITERS" --codec "$CODEC" --qp 4 --csv "$CSV" | tee -a "$LOG"
done
echo "wrote $CSV and $LOG"
