#!/usr/bin/env bash
# Compression ratio vs reconstruction error for the H.265 path (2048x2048, llm-like weights).
set -euo pipefail
cd "$(dirname "$0")/.."
make >/dev/null
BIN=./tcomp_bench
mkdir -p benchmark/results
OUT=benchmark/results/qp_sweep_$(hostname -s).txt
: > "$OUT"
for qp in -1 0 2 4 8 12 16 22 28; do
  printf "qp=%-3s " "$qp" | tee -a "$OUT"
  $BIN --rows 2048 --cols 2048 --iters 1 --codec 1 --qp "$qp" --preset "${PRESET:-fast}" \
    | grep -E "^H.265" | tee -a "$OUT"
done
