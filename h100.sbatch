#!/usr/bin/env bash
#SBATCH --job-name=gallery-3seed
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%A_%a.log
set -euo pipefail
cd "${SNN_ROOT:-$SLURM_SUBMIT_DIR}"
export SNN_SHARDS="${SLURM_ARRAY_TASK_COUNT:?use submit.sh}"
export SNN_RANK="${SLURM_ARRAY_TASK_ID:?use submit.sh}"
if (( SLURM_ARRAY_TASK_MIN != 0 || SLURM_ARRAY_TASK_MAX + 1 != SNN_SHARDS )); then
  echo 'Use a contiguous zero-based array or resubmit the full plan. Completed jobs skip automatically.' >&2
  exit 2
fi
exec srun --ntasks=1 --kill-on-bad-exit=1 bash h100.sh "${SNN_TIER:?use submit.sh}" 1
