#!/usr/bin/env bash
# Run the normal school planner and final-test pipeline after one explicit C trial.
set -euo pipefail
if (( $# < 1 )); then
    printf 'Usage: bash run-preview.sh <task-directory> [main.py options]\n' >&2
    exit 2
fi
extra=()
if [[ "$1" == leaf || "$1" == edits ]]; then
    extra=(--experimental-c "$1")
    shift
fi
task="${1:?Missing task directory}"
shift
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
shared="$(cd -- "$root/../superagent-team-v2" && pwd)"
export SUPERAGENT_SETUP_CACHE="${SUPERAGENT_SETUP_CACHE:-$shared/.cache/setup}"
export SUPERAGENT_ENCODER_CACHE="${SUPERAGENT_ENCODER_CACHE:-$shared/.cache/encoders}"
exec bash "$root/run-task.sh" "$task" "${extra[@]}" \
    --resource-root "$shared" --pretrained cache-only "$@"
