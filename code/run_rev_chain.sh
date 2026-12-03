#!/bin/bash
# usage (from the repository root): code/run_rev_chain.sh MODE SEED [SEED ...]   MODE = orig or indep
cd "$(dirname "$0")/.."
MODE=$1; shift
for s in "$@"; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -I code/revision_exps.py $s data runs/seed$s $MODE > runs/rev_${MODE}_$s.log 2>&1
  echo "seed $s exit $?"
done
