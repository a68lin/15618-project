#!/usr/bin/env bash
# One-shot GHC run: build, GPU-vs-CPU correctness tests, benchmark sweep, summary.
#   bash benchmark/ghc_run.sh            (results in benchmark/results/<host>.csv/.log/_summary.txt)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/ghc_env.sh
HOST=$(hostname -s)
mkdir -p benchmark/results

echo; echo "===== build"
make clean >/dev/null
make ARCH="$ARCH" NVCC_HOSTFLAGS="${NVCC_HOSTFLAGS:-}" || { echo "BUILD FAILED"; exit 1; }
BIN=./tcomp_bench

echo; echo "===== correctness (GPU vs serial CPU reference, bit-exact)"
fail=0
for s in "1000 1004 256 256" "777 1000 64 128" "1024 1024 512 512" "513 4100 512 512" "3 8 8 8" "100 64 16 16" "64 48 8 8" "2048 20000 512 512" "4096 4096 512 512"; do
  set -- $s
  if $BIN --rows $1 --cols $2 --fh $3 --fw $4 --iters 2 --dist gauss > benchmark/results/check_tmp.txt; then
    echo "  PASS ${1}x${2} (frame ${3}x${4})"
  else
    echo "  FAIL ${1}x${2} (frame ${3}x${4})"; grep FAIL benchmark/results/check_tmp.txt; fail=1
  fi
done
rm -f benchmark/results/check_tmp.txt
[ $fail = 0 ] || echo "!! some correctness checks failed (benchmarks still run)"

echo; echo "===== benchmark sweep (CODEC=$CODEC)"
CODEC=$CODEC ITERS=${ITERS:-20} bash benchmark/run_bench.sh > /dev/null
python3 benchmark/summarize.py "benchmark/results/${HOST}.csv" | tee "benchmark/results/${HOST}_summary.txt"

echo; echo "===== target check: 4096x4096 fp32 (floor 0.187 ms on a 448 GB/s RTX 2080)"
./tcomp_bench --rows 4096 --cols 4096 --iters 50 | grep -E "^(compress|decompress|speedup)|OK|FAIL" | tee "benchmark/results/${HOST}_target.txt"

echo; echo "===== Nsight Compute (optional)"
NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu 2>/dev/null | head -1)
if [ -n "$NCU" ]; then
  METRICS=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__occupancy_limit_registers
  if "$NCU" --csv --metrics "$METRICS" -k regex:'(rowblock|unpack)' \
        ./tcomp_bench --rows 4096 --cols 4096 --iters 1 > "benchmark/results/${HOST}_ncu.csv" 2> benchmark/results/ncu_err.txt \
     && grep -q dram__bytes "benchmark/results/${HOST}_ncu.csv"; then
    python3 benchmark/ncu_summary.py "benchmark/results/${HOST}_ncu.csv" | tee "benchmark/results/${HOST}_ncu_summary.txt"
  else
    echo "ncu ran but produced no metrics (often: no GPU counter permission, ERR_NVGPUCTRPERM). Skipping."
    tail -3 benchmark/results/ncu_err.txt
  fi
else
  echo "ncu not found; skipping"
fi
if [ "$CODEC" = 1 ]; then
  echo; echo "===== QP sweep"; bash benchmark/qp_sweep.sh
fi
echo; echo "done: benchmark/results/${HOST}.csv  benchmark/results/${HOST}.log  benchmark/results/${HOST}_summary.txt"
