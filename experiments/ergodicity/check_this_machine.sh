#!/bin/bash
# Checks that this computer can run lyapunov_random_starts.json: builds the solver and the tests in the newest
# build folder of the repository, runs the tests, has the solver check the settings of the file and time its
# steps, and measures a few intervals of the exponents at several perturbation lengths.
#
#   bash check_this_machine.sh
#
# It prints a line that begins with == after each part: the status of the tests, the status of the check of the
# settings, and DONE.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.." || exit 1
BUILD=$(dirname "$(ls -t ./*/CMakeCache.txt | head -1)")
git log -1 --oneline
grep CMAKE_BUILD_TYPE "$BUILD/CMakeCache.txt"
sed 's/run(8)/check_settings(8)/' "$HERE/lyapunov_random_starts.json" > /tmp/check_settings.json
cmake --build "$BUILD" --target cfdSolver run_unit_tests -j4 || exit 1
"$BUILD/run_unit_tests"; echo "== TESTS status $?"
"$BUILD/cfdSolver" /tmp/check_settings.json; echo "== SETTINGS status $?"
bash "$HERE/calibrate_perturbation_length.sh" "$BUILD" 0.01 0.1 1.0 10.0
echo "== DONE"
