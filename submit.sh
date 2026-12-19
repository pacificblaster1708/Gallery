#!/usr/bin/env bash
# Submit only when invoked by the cluster operator. Plan mode is the default.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
tier="${1:-campaign}"
limit="${2:-1}"
action="${3:-plan}"
[[ "$tier" =~ ^(campaign|smoke|pilot|scout|core|primary|main|full|confirm|theory)$ ]] || { echo 'Unknown tier' >&2; exit 2; }
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo 'The concurrent GPU limit must be positive' >&2; exit 2; }
py="${SNN_PYTHON:-python}"
if [[ "$tier" == smoke ]]; then
  jobs=1
elif [[ "$tier" == theory || "$tier" == campaign ]]; then
  jobs=$limit
else
jobs=$("$py" - "$tier" <<'PY'
import os,sys
from suite import jobs,family,parse
tier=sys.argv[1]
args=['plan','--tier',tier]
if os.environ.get('SNN_STUDY'):args+=['--study',os.environ['SNN_STUDY']]
a=parse(args)
print(len({family(j) for j in jobs(a.study,a.tier)}))
PY
)
fi
if [[ -n "${SNN_ARRAY_TASKS:-}" && "$tier" != smoke ]]; then
  [[ "$SNN_ARRAY_TASKS" =~ ^[1-9][0-9]*$ ]] || { echo 'Use a positive SNN_ARRAY_TASKS' >&2; exit 2; }
  if (( SNN_ARRAY_TASKS < jobs )) || [[ "$tier" == theory || "$tier" == campaign ]]; then jobs=$SNN_ARRAY_TASKS; fi
fi
if (( limit > jobs )); then limit=$jobs; fi
array="0-$((jobs-1))%$limit"
export SNN_TIER="$tier"
export SNN_ROOT="$PWD"
export SNN_DATA="${SNN_DATA:-$PWD/data}"
export SNN_OUT="${SNN_OUT:-$PWD/runs}"
slurm_args=("--array=$array" "--chdir=$PWD" "--export=ALL")
if [[ -n "${SNN_PARTITION:-}" ]]; then slurm_args+=("--partition=$SNN_PARTITION"); fi
if [[ -n "${SNN_ACCOUNT:-}" ]]; then slurm_args+=("--account=$SNN_ACCOUNT"); fi
if [[ -n "${SNN_GRES:-}" ]]; then slurm_args+=("--gres=$SNN_GRES"); fi
if [[ -n "${SNN_WALLTIME:-}" ]]; then slurm_args+=("--time=$SNN_WALLTIME"); fi
echo "$tier has $jobs array elements with up to $limit H100 GPUs at once."
printf '%q ' sbatch "${slurm_args[@]}" h100.sbatch
printf '\n'
case "$action" in
  plan) echo 'Dry run. Add submit as the third argument to submit the array.' ;;
  submit) sbatch "${slurm_args[@]}" h100.sbatch ;;
  *) echo 'Expected plan or submit' >&2; exit 2 ;;
esac
