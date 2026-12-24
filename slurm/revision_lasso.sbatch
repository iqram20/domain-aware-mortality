#!/bin/bash
#SBATCH --job-name=mort_lasso
#SBATCH --array=0-7%2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00

# Select site-specific partition/GPU flags at submission, not in this script.
set -euo pipefail
: "${RUN:?Export reference RUN directory}"
: "${OUT:?Export new output root}"
: "${SLURM_ARRAY_TASK_ID:?Submit as an array}"
: "${SLURM_SUBMIT_DIR:?Submit from repository root}"

REPO="${REPO:-$SLURM_SUBMIT_DIR}"
PYTHON="${PYTHON:-python}"
THREADS="${SLURM_CPUS_PER_TASK:-8}"
TASK="$SLURM_ARRAY_TASK_ID"
if (( TASK < 0 || TASK > 7 )); then
    echo "Invalid array index: $TASK" >&2
    exit 2
fi
K=$((30 + 10 * (TASK % 4)))
MODE=full
EXTRA=()
if (( TASK >= 4 )); then
    MODE=no_intraop
    EXTRA+=(--drop-intraop)
fi

cd "$REPO"
test -f "$RUN/config.json"
test -f "$RUN/outer_split_rows.csv"
test -f "$RUN/test_predictions_all_models.csv"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

printf 'Job=%s task=%s mode=%s K=%s CPUs=%s\n' "${SLURM_JOB_ID:-unknown}" "$TASK" "$MODE" "$K" "$THREADS"
printf 'Git commit: '
git rev-parse HEAD
"$PYTHON" -c 'import torch; print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())'

exec "$PYTHON" -u analysis/revision/04_reduced_feature_sensitivity.py \
    --reference-run "$RUN" \
    --output-dir "$OUT/${MODE}_K${K}" \
    --features "$K" \
    --cpu-threads "$THREADS" \
    "${EXTRA[@]}"
