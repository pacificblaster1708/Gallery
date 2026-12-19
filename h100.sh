#!/usr/bin/env bash
# One launcher per host or one statically assigned Slurm shard.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="${SNN_PYTHON:-python}"
action="${1:-help}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${SNN_BLAS_THREADS:-1}"
common=()
if [[ -n "${SNN_STUDY:-}" ]]; then common+=(--study "$SNN_STUDY"); fi
if [[ "${SNN_ENERGY:-0}" == 1 ]]; then common+=(--energy); fi
part=()
if [[ -n "${SNN_SHARDS:-}" || -n "${SNN_RANK:-}" ]]; then
  part=(--shards "${SNN_SHARDS:?set total shards}" --rank "${SNN_RANK:?set zero based rank}")
fi
suite() { "$py" suite.py "${common[@]}" "$@"; }
count() { [[ $1 =~ ^[1-9][0-9]*$ ]] || { echo 'Use a positive GPU count' >&2; exit 2; }; }
case "$action" in
  setup)
    "$py" -c 'import sys,torch; assert sys.version_info >= (3,11); assert torch.version.cuda, "Install a CUDA-enabled PyTorch build before setup"'
    "$py" -m pip install -r requirements.txt
    if [[ "${SNN_ENERGY:-0}" == 1 ]]; then "$py" -m pip install nvidia-ml-py; fi
    "$py" -c 'import torch,h5py,numpy,scipy; print("PyTorch",torch.__version__,"CUDA",torch.version.cuda,"h5py",h5py.__version__,"NumPy",numpy.__version__,"SciPy",scipy.__version__)'
    ;;
  plan)
    suite plan --tier "${2:-confirm}" "${part[@]}"
    ;;
  prepare)
    suite prepare --tier "${2:-confirm}"
    ;;
  links)
    "$py" check_links.py
    ;;
  cache-check)
    "$py" cache_tools.py check "${2:-confirm}"
    ;;
  cache-pack)
    "$py" cache_tools.py pack "${2:-confirm}" --zip "${3:-prepared.zip}"
    ;;
  campaign)
    count "${2:-1}"
    n="${2:-1}"
    bash h100.sh cache-check confirm
    suite run --tier confirm --gpus "$n" "${part[@]}"
    "$py" theory.py run --gpus "$n"
    if [[ ${#part[@]} -eq 0 ]]; then
      bash h100.sh finish
    else
      echo 'Shard finished. Use bash h100.sh finish once after the entire array completes.'
    fi
    ;;
  finish)
    if [[ ${#part[@]} -gt 0 ]]; then echo 'Collect from the parent shell without shard variables.' >&2; exit 2; fi
    suite collect --tier confirm
    "$py" theory.py collect
    ;;
  theory)
    count "${2:-1}"
    "$py" theory.py run --gpus "${2:-1}"
    ;;
  theory-plan|theory-status|theory-collect)
    "$py" theory.py "${action#theory-}"
    ;;
  verify)
    count "${2:-1}"
    suite verify --gpus "${2:-1}"
    ;;
  smoke)
    count "${2:-1}"
    suite verify --gpus "${2:-1}"
    suite run --gpus "${2:-1}" --tier pilot "${part[@]}"
    ;;
  pilot|scout|core|primary|main|full|confirm)
    count "${2:-1}"
    suite run --gpus "${2:-1}" --tier "$action" "${part[@]}"
    ;;
  resume)
    count "${2:-1}"
    suite resume --gpus "${2:-1}" --tier "${3:-confirm}" "${part[@]}"
    ;;
  status)
    suite status --tier "${2:-confirm}" "${part[@]}"
    ;;
  audit)
    suite status --tier "${2:-confirm}" --deep "${part[@]}"
    ;;
  forecast)
    count "${2:-1}"
    price=()
    if [[ -n "${3:-}" ]]; then price=(--price "$3"); fi
    suite forecast --tier "${SNN_FORECAST_TIER:-confirm}" --gpus "${2:-1}" "${part[@]}" "${price[@]}"
    ;;
  collect)
    if [[ ${#part[@]} -gt 0 ]]; then echo 'Collect once from the parent shell without shard variables' >&2; exit 2; fi
    suite collect --tier "${2:-confirm}"
    ;;
  test)
    "$py" -m unittest discover -s tests -v
    ;;
  help|-h|--help)
    cat <<'END'
Three training seeds (0, 1 and 2) for every configuration. Run from the repository root.
  bash h100.sh setup                   # Python 3.11+ and CUDA PyTorch already installed
  bash h100.sh prepare confirm         # once, before submitting any shards
  bash h100.sh campaign N              # N visible H100s on one host, including reports

For Slurm use these commands in place of the single-host campaign.
  bash submit.sh campaign N plan       # preview only
  bash submit.sh campaign N submit     # submit one array
  bash h100.sh finish                  # once, after all array tasks finish

Inspect without training
  bash h100.sh links              # network check without downloading full archives
  bash h100.sh plan confirm
  bash h100.sh theory-plan
  bash h100.sh status confirm
  bash h100.sh theory-status
  bash h100.sh audit confirm

Restart the same campaign with the same data and output paths. Completed jobs skip.
Optional subsets share the same saved results. No pilot training runs in campaign.
END
    ;;
  *) echo 'Unknown command. See bash h100.sh help' >&2; exit 2 ;;
esac
