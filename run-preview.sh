#!/usr/bin/env bash
# Run the normal school planner and final-test pipeline after one explicit C trial.
set -euo pipefail
if (( $# < 2 )) || [[ "$1" != leaf && "$1" != edits ]]; then
    printf 'Usage: bash run-preview.sh {leaf|edits} <task-directory> [main.py options]\n' >&2
    exit 2
fi
variant="$1"
task="$2"
shift 2
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
shared="$(cd -- "$root/../superagent-team-v2" && pwd)"
export SUPERAGENT_SETUP_CACHE="${SUPERAGENT_SETUP_CACHE:-$shared/.cache/setup}"
export SUPERAGENT_ENCODER_CACHE="${SUPERAGENT_ENCODER_CACHE:-$shared/.cache/encoders}"
exec bash "$root/run-task.sh" "$task" --experimental-c "$variant" \
    --resource-root "$shared" --pretrained cache-only "$@"
