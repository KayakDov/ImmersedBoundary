#!/bin/bash
# Measures a few intervals of the Lyapunov exponents of lyapunov_random_starts.json at several perturbation lengths, to find the lengths between
# which the exponents stop changing. Each length is the perturbation_length of the file times one of the factors that are given: 1 is the length of
# the file, 0.1 is a tenth of it.
#
#   bash calibrate_perturbation_length.sh <build folder> <factor> [<factor> ...]
#
# Each measurement takes 4 intervals of the file's number of steps after a warm-up of 5000 steps, on GPU 0, in the precision that the file names, in
# a folder of its own under /tmp. A line is printed for each length: the length, its status, the seconds it took, and its exponents. It does not
# start while a test or the solver is running, or while the GPU has less than 3000 MiB free.
set -u
source "$(dirname "$0")/common.sh"

[ $# -ge 2 ] || { echo "usage: bash calibrate_perturbation_length.sh <build folder> <factor> [<factor> ...]"; exit 1; }
refuse_while_the_gpu_is_busy && experiment_file_has_the_settings && use_the_solver_in "$1" || exit 1
shift
PRECISION=$(value_of floating_point_precision | tr -d '"')
STEPS=$(value_of time_steps_per_interval)
BASE=$(value_of perturbation_length)
echo "perturbation_length in the file: $BASE"
for FACTOR in "$@"; do
    LENGTH=$(awk -v factor="$FACTOR" -v base="$BASE" 'BEGIN { printf "%.6g", factor * base }')
    short_measurement 4 "$STEPS" 5000 "$PRECISION" "$LENGTH" | measure "length $LENGTH"
done
