#!/bin/bash
# Measures a few intervals of the Lyapunov exponents of lyapunov_random_starts.json at several perturbation
# lengths, to find the lengths between which the exponents stop changing.
#
#   bash calibrate_perturbation_length.sh <build folder> <length> [<length> ...]
#
# Each measurement takes 4 intervals of 500 steps after a warm-up of 5000 steps, on GPU 0, in a folder of its
# own under /tmp. A line is printed for each length: its status, the seconds it took, and its exponents.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
FILE=$HERE/lyapunov_random_starts.json

shortened_file() {
    sed -e 's/"what_to_do_with_this_file": "run(8)"/"what_to_do_with_this_file": "run"/' \
        -e 's/"use_gpus": \[0, 1\]/"use_gpus": [0]/' \
        -e 's/"number_of_intervals": 1000/"number_of_intervals": 4/' \
        -e 's/"warm_up_time_steps_before_measuring": 6500000/"warm_up_time_steps_before_measuring": 5000/' \
        -e "s/\"perturbation_length\": 1.0/\"perturbation_length\": $1/" "$FILE"
}

exponents_in() {
    grep -E '^  (lambda|Sum of the exponents|Kaplan-Yorke)' "$1" | sed 's/^ *//' | paste -sd';' -
}

measure_at() {
    local folder; folder=$(mktemp -d /tmp/calibrate_XXXXXX)
    shortened_file "$1" > "$folder/c.json"
    local start=$SECONDS
    (cd "$folder" && "$SOLVER" c.json > out.txt 2>&1); local status=$?
    echo "length $1: status $status, $((SECONDS - start)) s: $(exponents_in "$folder/out.txt")"
    [ "$status" -eq 0 ] || tail -3 "$folder/out.txt"
}

[ $# -ge 2 ] || { echo "usage: bash calibrate_perturbation_length.sh <build folder> <length> [<length> ...]"; exit 1; }
SOLVER=$(realpath -m "$1/cfdSolver"); shift
[ -x "$SOLVER" ] || { echo "there is no cfdSolver there: $SOLVER"; exit 1; }
[ "$(shortened_file 7.0 | diff - "$FILE" | grep -c '^<')" -eq 5 ] || { echo "$FILE is not the file this was made for"; exit 1; }
for LENGTH in "$@"; do measure_at "$LENGTH"; done
