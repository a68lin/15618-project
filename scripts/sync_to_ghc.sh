#!/usr/bin/env bash
# Run on your Mac:  bash scripts/sync_to_ghc.sh [ghc-host]
# Mirrors the project (src/, benchmark/, scripts/, approaches/, Makefile, README) to ~/15618-project
# on GHC. --delete removes files that no longer exist locally (e.g. old src/ files);
# excluded paths (results/, binaries, run logs) are left untouched on GHC.
HOST=${1:-ghc40.ghc.andrew.cmu.edu}
cd "$(dirname "$0")/.."
rsync -av --delete --exclude .git --exclude 'results_run*.txt' --exclude 'tcomp' --exclude 'tcomp_bench' --exclude build --exclude results \
  --exclude '*.pdf' --exclude '*.o' ./ "$HOST:~/15618-project/"
