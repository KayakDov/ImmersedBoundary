#!/bin/bash
# Checks that this computer can run lyapunov_random_starts.json: builds the solver and the tests in the newest build folder of the repository, runs
# the tests, has the solver check the settings of the file and time its steps, checks that the flow gets through the start-up of the file from three random
# starts, and measures a few intervals of the exponents at several perturbation lengths. It does not start while a test or the solver is running, or while
# the GPU has less than 3000 MiB free.
#
#   bash check_this_machine.sh
#
# It prints a line that begins with == after each part: the status of the tests, the status of the check of the settings, the start-up of each seed, each measurement,
# and DONE.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"
refuse_while_the_gpu_is_busy && experiment_file_has_the_settings || exit 1
cd "$HERE/../.." || exit 1
BUILD=$(dirname "$(ls -t ./*/CMakeCache.txt | head -1)")
git log -1 --oneline
grep CMAKE_BUILD_TYPE "$BUILD/CMakeCache.txt"
cmake --build "$BUILD" --target cfdSolver run_unit_tests -j4 || exit 1
"$BUILD/run_unit_tests"; echo "== TESTS status $?"
with_settings what_to_do_with_this_file '"check_settings(8)"' > /tmp/check_settings.json
"$BUILD/cfdSolver" /tmp/check_settings.json; echo "== SETTINGS status $?"
bash "$HERE/check_start_up.sh" "$BUILD"; echo "== START-UP status $?"
bash "$HERE/calibrate_perturbation_length.sh" "$BUILD" 0.01 0.1 1 10
echo "== DONE"
