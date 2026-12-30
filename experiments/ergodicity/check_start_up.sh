#!/bin/bash
# Checks that the start-up of lyapunov_random_starts.json (numerics.start_up_time_step_size and numerics.start_up_total_time) carries a random start past its first time units, where
# the file's time step alone makes the flow NaN, and that the flow stays finite at the file's time step after it. For each seed that is given, 1, 2 and 3 if none is, it makes a plain
# run of the flow alone in single precision with every field on GPU 0: the start-up of the file, then the file's time step for 20 more time units. The flow is checked every 500 steps,
# and each check prints the kinetic energy, the Nusselt number, the largest divergence, the largest convective terms and the residuals. Under the checks of a run are the smallest and
# the largest cell widths and one line that says up to which time the flow was finite, and the last lines give that line for every seed. The status is 0 when every run was finite to its end.
#
#   bash check_start_up.sh <build folder> [<seed> ...]
#
# Build the solver in the build folder first. Every run is in a folder of its own under /tmp. The script does not start while a test or the solver is running, or while the GPU has
# less than 1500 MiB free (GPU_MEMORY_NEEDED_MIB=<MiB> changes that). A line that begins with == follows every run.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"
SECONDS_LIMIT=2400
AFTER_TIME=20
CHECK_EVERY_STEPS=500
GPU_MEMORY_NEEDED_MIB=${GPU_MEMORY_NEEDED_MIB:-1500}

# Makes the plain run of the flow alone from the random start of the seed $1, with the start-up of the file, and goes on for AFTER_TIME at the file's time step. Adds the summary
# of the run to SUMMARIES. Succeeds when the solver did and the flow stayed finite to the end.
check_seed() {
    local seed=$1
    local settings; settings=$(mktemp /tmp/flow_settings_XXXXXX)
    plain_run "$AFTER_TIME" single "$CHECK_EVERY_STEPS" random_seed "$seed" \
        start_up_time_step_size "$(value_of start_up_time_step_size)" start_up_total_time "$(value_of start_up_total_time)" > "$settings"
    flow "seed $seed: the start-up, then the time step $(value_of time_step_size) for $AFTER_TIME more" "$settings"; local status=$?
    rm -f "$settings"
    add_summary "seed $seed"
    [ "$status" -eq 0 ] && flow_stayed_finite
}

[ $# -ge 1 ] || { echo "usage: bash check_start_up.sh <build folder> [<seed> ...]"; exit 1; }
BUILD=$(realpath -m "$1"); shift
SEEDS=("$@")
[ ${#SEEDS[@]} -gt 0 ] || SEEDS=(1 2 3)
refuse_while_the_gpu_is_busy && experiment_file_has_the_settings && experiment_file_places_no_field && use_the_solver_in "$BUILD" || exit 1
experiment_file_takes_a_start_up || { echo "$EXPERIMENT_FILE takes no start-up, so there is nothing to check"; exit 1; }
git -C "$HERE" log -1 --oneline
echo "== PLAN: ${#SEEDS[@]} runs of the flow alone in single precision, each the start-up of the file ($(value_of start_up_total_time) time units at the time step $(value_of start_up_time_step_size)) and then $AFTER_TIME time units at $(value_of time_step_size)"
NOT_FINITE=0
for seed in "${SEEDS[@]}"; do
    check_seed "$seed" || NOT_FINITE=$((NOT_FINITE + 1))
done
echo "== DONE: $NOT_FINITE of ${#SEEDS[@]} runs were not finite to their end"
printf '   %s\n' "${SUMMARIES[@]}"
[ "$NOT_FINITE" -eq 0 ]
