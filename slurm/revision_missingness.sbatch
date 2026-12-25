#!/bin/bash
#SBATCH --job-name=mort_miss
#SBATCH --partition=scu-cpu
#SBATCH --array=0-3%2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
set -euo pipefail
: "${REPO:?}" "${RUN:?}" "${OUT:?}" "${PYTHON:?}"
modes=(full_replay drop_spo2_variability drop_all_preop_spo2 drop_explicit_missingness)
mode="${modes[${SLURM_ARRAY_TASK_ID}]}"
cd "$REPO"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "Job=${SLURM_JOB_ID} mode=$mode commit=$(git rev-parse HEAD)"
"$PYTHON" -u "$REPO/analysis/revision/09_missingness_sensitivity.py" \
  --reference-run "$RUN" --output-dir "$OUT/$mode" \
  --mode "$mode" --cpu-threads "$SLURM_CPUS_PER_TASK"
