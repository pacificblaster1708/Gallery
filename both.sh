#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
root="$PWD"
action="${1:-inventory}"
gpus="${2:-1}"
if (( $# > 3 )) || [[ ! "$gpus" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash both.sh check|inventory|prepare|plan|pilot|core|full|status|collect [N] [--train-missing]" >&2
    exit 2
fi
case "$action" in
    check) args=(check) ;;
    inventory|prepare|status|collect|plan) args=("$action" --tier full --gpus "$gpus") ;;
    pilot|core|full) args=(run --tier "$action" --gpus "$gpus") ;;
    *) echo "Unknown command" >&2; exit 2 ;;
esac
if [[ -n "${3:-}" ]]; then
    if [[ "$3" != "--train-missing" || "${args[0]}" != "run" ]]; then
        echo "Only --train-missing on a run is supported" >&2
        exit 2
    fi
    args+=("$3")
fi
for name in Meter Gallery; do
    if [[ ! -f "$root/$name/next.py" || ! -f "$root/$name/STUDY" ]] || [[ "$(cat "$root/$name/STUDY")" != "${name,,}" ]]; then
        echo "Clone the Meter and Gallery repositories into the same parent folder. See START-HERE.md." >&2
        exit 2
    fi
done
base="${NEXT_ROOT:-$root/next_work}"
for name in Meter Gallery; do
    (
        cd "$root/$name"
        if [[ "$name" == "Meter" ]]; then
            previous="${METER_RUNS:-$root/no-original-meter}"
            inputs="${METER_DATA:-${SNN_DATA:-$root/data}}"
        else
            previous="${GALLERY_RUNS:-$root/no-original-gallery}"
            inputs="${GALLERY_DATA:-${SNN_DATA:-$root/data}}"
        fi
        echo "---- $name $action ----"
        if [[ "$action" == check ]]; then sha256sum -c SHA256SUMS; fi
        python -u next.py "${args[@]}" --runs "$previous" --data "$inputs" \
            --cache "$base/$name/cache" --out "$base/$name/results"
    )
done
