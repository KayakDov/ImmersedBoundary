#!/bin/bash
# Checks that a measurement of the Lyapunov exponents of lyapunov_random_starts.json runs to its end on this computer in both precisions, and shows how much
# each of its first intervals grows. A case that does not run to its end is repeated one kernel at a time and, if WITH_SANITIZER=1 is set, under
# compute-sanitizer, which names the kernel that reads or writes where it must not.
#
#   bash find_the_crash.sh <build folder>
#
# Every case is the experiment's grid, on GPU 0, with a warm-up of 3 steps and 8 intervals of 25 steps, in a folder of its own under /tmp, in one precision and
# with the perturbation length of the file or a hundredth of it. Under the line of a case is a line for each interval, with the exponents that the interval gives
# alone, per unit of time. The status is 0 when every case finished. It does not start while a test or the solver is running, or while the GPU has less than 3000 MiB
# free. compute-sanitizer takes a quarter of an hour for a case.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"

# Measures 8 intervals of 25 steps after 3 warm-up steps in the precision $2 with the perturbation length $3, and prints the line $1; the rest of the
# arguments are a command to run the solver behind.
check() {
    local label=$1 precision=$2 length=$3; shift 3
    short_measurement 8 25 3 "$precision" "$length" | measure "$label" "$@"
}

# Repeats the case that the label $1, the precision $2 and the length $3 name, which crashed, one kernel at a time and, when WITH_SANITIZER is 1, under compute-sanitizer.
look_into() {
    check "$1, one kernel at a time" "$2" "$3" env CUDA_LAUNCH_BLOCKING=1
    [ "${WITH_SANITIZER:-0}" = 1 ] || return 0
    [ -n "$SANITIZER" ] || { echo "there is no compute-sanitizer on this computer"; return 0; }
    check "$1, under compute-sanitizer" "$2" "$3" "$SANITIZER" --tool memcheck --print-limit 3
}

[ $# -eq 1 ] || { echo "usage: bash find_the_crash.sh <build folder>"; exit 1; }
refuse_while_the_gpu_is_busy && experiment_file_has_the_settings || exit 1
BUILD=$(realpath -m "$1")
echo "== BUILD"
cmake --build "$BUILD" --target cfdSolver -j8 2>&1 | tail -2
use_the_solver_in "$BUILD" || exit 1
SANITIZER=$(command -v compute-sanitizer || ls /usr/local/cuda*/bin/compute-sanitizer 2>/dev/null | tail -1)
git -C "$HERE" log -1 --oneline
grep CMAKE_BUILD_TYPE "$BUILD/CMakeCache.txt"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

LENGTH=$(value_of perturbation_length)
SMALL=$(awk -v base="$LENGTH" 'BEGIN { printf "%.6g", base / 100 }')
FAILED=0
for PRECISION in single double; do
    for CASE_LENGTH in "$LENGTH" "$SMALL"; do
        LABEL="$PRECISION precision, length $CASE_LENGTH"
        check "$LABEL" "$PRECISION" "$CASE_LENGTH" || { FAILED=1; look_into "$LABEL" "$PRECISION" "$CASE_LENGTH"; }
    done
done
echo "== DONE, status $FAILED"
exit "$FAILED"
