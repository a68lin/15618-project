#!/usr/bin/env bash
# Run on your Mac after the GHC run:  bash benchmark/fetch_results.sh [ghc-host]
HOST=${1:-ghc40.ghc.andrew.cmu.edu}
cd "$(dirname "$0")/.."
mkdir -p benchmark/results && rsync -av "$HOST:~/15618-project/benchmark/results/" ./benchmark/results/
