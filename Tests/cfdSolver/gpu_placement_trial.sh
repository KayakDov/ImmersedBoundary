#!/usr/bin/env bash
# Times one step of the run for every placement of the six fields over two GPUs that gives each GPU two of the four fields solved with
# the Thomas algorithm (temperature and the three velocities) and one of the two fields solved by full eigendecomposition (pressure and
# electric potential). That is twelve placements; the program's default is one of them.
#
# Usage, from the project folder, after building cfdSolver in build-term:
#   bash Tests/cfdSolver/gpu_placement_trial.sh [grid intervals per axis, default 448] [base configuration, default docs/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json]
#
# Writes its table to ForClaud.txt in the project folder and prints it. Each placement takes about a minute on a 448^3 grid.
# It changes nothing else: every configuration it writes says "check_settings", so the program reports its settings, takes a few steps of it and writes no files of the run.

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="$ROOT/build-term"
GRID="${1:-448}"
BASE_CONFIG="${2:-$ROOT/docs/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json}"
LOG="$ROOT/ForClaud.txt"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
CFD=$(find "$BUILD" -maxdepth 2 -type f -name cfdSolver -perm -u+x 2> /dev/null | head -n 1)
[ -n "$CFD" ] || { echo "there is no cfdSolver program in $BUILD; build it first" >&2; exit 1; }

# Writes to $1 the base configuration with a $GRID^3 grid in double precision and the fields named in $2 (separated by commas) on GPU 0
# and every other field on GPU 1.
make_config() {
    local has_what
    has_what=$(grep -c '"what_to_do_with_this_file"' "$BASE_CONFIG")
    awk -v n="$GRID" -v on_gpu_0=",$2," -v has_what="$has_what" '
        /^[ \t]*"grid_length"[ \t]*:/ { in_grid = 1 }
        in_grid && /^[ \t]*"[xyz]"[ \t]*:/ { sub(/: *[0-9]+/, ": " n) }
        in_grid && /^[ \t]*\}/ { in_grid = 0 }
        /^[ \t]*"floating_point_precision"[ \t]*:/ { sub(/: *"[a-z]+"/, ": \"double\"") }
        /^[ \t]*"what_to_do_with_this_file"[ \t]*:/ { sub(/: *"[a-z_()0-9]+"/, ": \"check_settings\"") }
        /^\{[ \t]*$/ && !has_what && !opened { print; print "  \"program\": { \"what_to_do_with_this_file\": \"check_settings\" },"; opened = 1; next }
        /^[ \t]*"gpu"[ \t]*:/ { in_gpu = 1 }
        in_gpu && /^[ \t]*"(temperature|velocity|pressure|electric_potential)"[ \t]*:[ \t]*\{/ {
            match($0, /"[a-z_]+"/); group = substr($0, RSTART + 1, RLENGTH - 2); field = group
        }
        in_gpu && group == "velocity" && /^[ \t]*"[xyz]"[ \t]*:[ \t]*\{/ {
            match($0, /"[xyz]"/); field = "velocity." substr($0, RSTART + 1, 1)
        }
        in_gpu && /^[ \t]*"gpu_index_that_holds_and_solves_this_field"[ \t]*:/ {
            sub(/: *[0-9]+/, ": " (index(on_gpu_0, "," field ",") ? 0 : 1))
        }
        { print }' "$BASE_CONFIG" > "$1"
}

# Prints the seconds one step takes in the run configured in $1, or FAILED and the reason.
seconds_per_step() {
    local output status stepping
    output=$(timeout 1800 "$CFD" "$1" 2>&1); status=$?
    stepping=$(tr '\n' ' ' <<< "$output" | tr -s ' ' | sed -nE 's/.*Stepping: ([0-9.]+) (ms|s|min|h|days) a step.*/\1 \2/p')
    if [ "$status" -ne 0 ] || [ -z "$stepping" ]; then echo "FAILED"; return 0; fi
    awk -v value="${stepping% *}" -v unit="${stepping#* }" '
        BEGIN { scale["ms"] = 0.001; scale["s"] = 1; scale["min"] = 60; scale["h"] = 3600; scale["days"] = 86400; printf "%.4g\n", value * scale[unit] }'
}

THOMAS=(temperature velocity.x velocity.y velocity.z)
RESULTS="$WORK/results.txt"
: > "$RESULTS"
echo "Timing the twelve placements on a $GRID^3 grid, double precision (about a minute each)..." >&2
for pressure_side in 0 1; do
    for first in 0 1 2; do
        for second in $(seq $((first + 1)) 3); do
            on_gpu_0="${THOMAS[$first]},${THOMAS[$second]},$([ "$pressure_side" = 0 ] && echo pressure || echo electric_potential)"
            make_config "$WORK/trial.json" "$on_gpu_0"
            seconds=$(seconds_per_step "$WORK/trial.json")
            printf '%s\t%s\n' "$seconds" "GPU 0: $on_gpu_0" >> "$RESULTS"
            echo "  $seconds s a step, GPU 0 holds $on_gpu_0" >&2
        done
    done
done
{
    echo "== gpu placements on a $GRID^3 grid, double precision, seconds per step, fastest first ($(hostname), $(date '+%Y-%m-%d %H:%M'))"
    echo "   the fields not named hold GPU 1; the default placement is GPU 0: velocity.x,velocity.z,electric_potential"
    nvidia-smi --query-gpu=index,name --format=csv,noheader | sed 's/^/   GPU /'
    sort -g "$RESULTS"
} | tee "$LOG"
