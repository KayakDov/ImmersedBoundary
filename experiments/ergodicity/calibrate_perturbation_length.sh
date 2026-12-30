#!/bin/bash
# Measures a few intervals of the Lyapunov exponents of lyapunov_random_starts.json at several perturbation lengths, to find the lengths between
# which the exponents stop changing. Each length is the perturbation_length of the file times one of the factors that are given: 1 is the length of
# the file, 0.1 is a tenth of it.
#
#   bash calibrate_perturbation_length.sh <build folder> <factor> [<factor> ...]
#
# Each measurement takes 4 intervals of the file's number of steps after a warm-up of 5000 steps, on GPU 0, in the precision that the file names, in
# a folder of its own under /tmp. If the file takes a start-up, each takes its first START_UP_TIME time units (6 unless the variable is set), which the
# random start needs to get through at the time step of the warm-up; check_start_up.sh checks the whole of it. A line is printed for each length: the
# length, its status, the seconds it took, and its exponents. It does not start while a test or the solver is running, or while the GPU has less than
# 3000 MiB free.
set -u
source "$(dirname "$0")/common.sh"

[ $# -ge 2 ] || { echo "usage: bash calibrate_perturbation_length.sh <build folder> <factor> [<factor> ...]"; exit 1; }
refuse_while_the_gpu_is_busy && experiment_file_has_the_settings && use_the_solver_in "$1" || exit 1
shift
PRECISION=$(value_of floating_point_precision | tr -d '"')
STEPS=$(value_of time_steps_per_interval)
BASE=$(value_of perturbation_length)
START_UP=()
experiment_file_takes_a_start_up && START_UP=(start_up_time_step_size "$(value_of start_up_time_step_size)" start_up_total_time "${START_UP_TIME:-6}")
echo "perturbation_length in the file: $BASE; start-up: ${START_UP[*]:-none}"
for FACTOR in "$@"; do
    LENGTH=$(awk -v factor="$FACTOR" -v base="$BASE" 'BEGIN { printf "%.6g", factor * base }')
    short_measurement 4 "$STEPS" 5000 "$PRECISION" "$LENGTH" ${START_UP[@]+"${START_UP[@]}"} | measure "length $LENGTH"
done
