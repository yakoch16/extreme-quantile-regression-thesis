#!/bin/bash
# Runs the replication check and the run-time measurements one after the other.
# Start from the project folder (see README.md). Each step writes its own report
# to sandbox/replicate_pasche2024_S3/results/; a failing step does not stop the others.

cd "$(dirname "$0")/../.." || exit 1          # project folder
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate evt-thesis
export TORCH_VERIFY_LOAD=FALSE                 # workaround for a torch loading error on macOS
S=sandbox/replicate_pasche2024_S3/run_replication.py

step() {
  echo
  echo "=============================================================="
  echo "$(date '+%H:%M')  $1"
  echo "=============================================================="
  shift
  python "$S" "$@" || echo "!!! step failed, continuing with the next one"
}

step "1/4 Quick test, Python methods only (seconds)" --methods uncond semicond gpdreg
step "2/4 Replication of the paper, all methods, 1 replication" --variant paper
step "3/4 Run time of OUR settings (tuning), paper size n = 5000, tau0 = 0.8" \
     --variant thesis --n-train 5000 --n-valid 2000 --tau0 0.8
step "4/4 Run time of OUR settings (tuning), n = 2000, tau0 = 0.9" \
     --variant thesis --n-train 2000 --n-valid 2000 --tau0 0.9

echo
echo "$(date '+%H:%M')  All steps finished. Reports: sandbox/replicate_pasche2024_S3/results/report_*.md"
