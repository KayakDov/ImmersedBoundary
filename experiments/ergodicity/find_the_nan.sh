#!/bin/bash
# Finds out whether the start of the flow of lyapunov_random_starts.json can be taken at a smaller time step, and the rest at the file's. Started at random as the file says, the flow
# alone became NaN at t = 3.6 with the time step 0.002, in single and in double precision alike. It stayed finite to t = 6 with the time step 0.001 or 0.0005, with no random starting
# values, with a grid of 100 intervals each way and with a tenth of the Grashof number; with random values a tenth as large it survived, but the largest convective term along y still
# rose to 0.77, where it rose to 1.9 in the run that failed. Thomas along y is not the cause: the 3D eigendecomposition failed at the same step. So the failure is the time step at
# the start, where the flow is fastest, and this script tests the remedy and where its limit lies. It makes plain runs of the flow alone in single precision, each with every field on GPU 0:
#   1. For the seeds 1, 2 and 3: the time step 0.001 up to t = 6 from the random start, then the file's time step for 20 more time units from the checkpoint that the first run writes,
#      which keeps the clock and the old time level.
#   2. For seed 1: the time steps 0.0012, 0.0014, 0.0016 and 0.0018 up to t = 4.6, to find the largest time step that gets through the start.
#   3. For the seeds 2 and 3: the file's time step with the random values as they are, up to t = 4.6, which shows whether the failure is the same for every seed; and with random values a
#      tenth as large, up to t = 6.
# Each run checks the flow every 0.2 time units (every 0.5 in the runs that go on from a checkpoint) and prints the kinetic energy, the Nusselt number, the largest divergence, the
# largest convective terms and the residuals of the check, the smallest and the largest cell widths, and one line that says up to which time the flow was finite.
#
#   bash find_the_nan.sh <build folder>
#
# The solver now takes the start of such a flow at a smaller time step by itself: numerics.start_up_time_step_size and numerics.start_up_total_time. The runs of this script switch
# the start-up of the file off, so that they show the flow without it; check_start_up.sh checks the start-up of the file.
#
# Every run is in a folder of its own under /tmp. The script does not start while a test or the solver is running, or while the GPU has less than 1500 MiB free
# (GPU_MEMORY_NEEDED_MIB=<MiB> changes that). A line that begins with == follows every run, and the last lines give the result of every run.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"
SECONDS_LIMIT=2400
START_UP_TIME=6
AFTER_TIME=20
CHECK_EVERY_TIME=0.2
CHECK_EVERY_TIME_AFTER=0.5
GPU_MEMORY_NEEDED_MIB=${GPU_MEMORY_NEEDED_MIB:-1500}

# Runs the flow alone in single precision from the random start of the experiment file, with the changes that the arguments after the label $1 give: dt=<time step>, end=<time to run
# to, START_UP_TIME unless given>, seed=<random seed>, noise=<factor for the amplitude of the random starting values> and keep, which keeps the checkpoint that the run writes at its
# end. Adds the summary of the run to SUMMARIES. Succeeds when the solver does.
run_case() {
    local label=$1; shift
    local dt; dt=$(value_of time_step_size)
    local end=$START_UP_TIME noise=1 seed="" keep="" pair
    for pair in "$@"; do
        case ${pair%%=*} in
            dt) dt=${pair#*=} ;;
            end) end=${pair#*=} ;;
            noise) noise=${pair#*=} ;;
            seed) seed=${pair#*=} ;;
            keep) keep=keep ;;
        esac
    done
    local changes=(time_step_size "$dt")
    [ -z "$seed" ] || changes+=(random_seed "$seed")
    local settings; settings=$(mktemp /tmp/flow_settings_XXXXXX)
    plain_run "$end" single "$(steps_in "$dt" "$CHECK_EVERY_TIME")" "${changes[@]}" | noise_scaled_by "$noise" > "$settings"
    flow "$label" "$settings" $keep; local status=$?
    rm -f "$settings"
    add_summary "$label"
    return "$status"
}

# Goes on, from the checkpoint that the last run of flow kept, with the time step $2 for the time $3 more, labelled $1, and removes the checkpoint. A run that resumes takes every
# field from its checkpoint, so the starting values that the file draws at random are given as numbers, as noise_scaled_by 0 does. Succeeds when the solver does.
continue_case() {
    local label=$1 dt=$2 more=$3
    local checkpoint="$FLOW_FOLDER/output_1/checkpoint.cfdc"
    local settings; settings=$(mktemp /tmp/flow_settings_XXXXXX)
    plain_run "$more" single "$(steps_in "$dt" "$CHECK_EVERY_TIME_AFTER")" time_step_size "$dt" resume_from_this_restart_file "\"$checkpoint\"" | noise_scaled_by 0 > "$settings"
    flow "$label" "$settings"; local status=$?
    rm -f "$settings" "$checkpoint"
    add_summary "$label"
    return "$status"
}

# Starts a flow at random with the seed $1 and the time step $2 up to START_UP_TIME, and, if it stayed finite, goes on from its checkpoint with the file's time step for AFTER_TIME more.
start_up_case() {
    local seed=$1 small=$2
    local big; big=$(value_of time_step_size)
    run_case "seed $seed: time step $small up to t=$START_UP_TIME" seed="$seed" dt="$small" keep
    local checkpoint="$FLOW_FOLDER/output_1/checkpoint.cfdc"
    if flow_stayed_finite; then
        continue_case "seed $seed: then time step $big for $AFTER_TIME more" "$big" "$AFTER_TIME"
    else
        echo "== seed $seed: the start was not finite at the time step $small, so it is not continued"
        rm -f "$checkpoint"
    fi
}

# Makes the runs of the plan, the ones that decide most first.
scan() {
    start_up_case 1 0.001
    local small
    for small in 0.0012 0.0014 0.0016 0.0018; do
        run_case "seed 1: time step $small up to t=4.6" seed=1 dt="$small" end=4.6
    done
    start_up_case 2 0.001
    start_up_case 3 0.001
    run_case "seed 2: the file's time step up to t=4.6" seed=2 end=4.6
    run_case "seed 3: the file's time step up to t=4.6" seed=3 end=4.6
    run_case "seed 2: the file's time step, random values 10 times smaller" seed=2 noise=0.1
    run_case "seed 3: the file's time step, random values 10 times smaller" seed=3 noise=0.1
}

[ $# -eq 1 ] || { echo "usage: bash find_the_nan.sh <build folder>"; exit 1; }
refuse_while_the_gpu_is_busy && experiment_file_has_the_settings && experiment_file_places_no_field || exit 1
BUILD=$(realpath -m "$1")
echo "== BUILD"
cmake --build "$BUILD" --target cfdSolver -j8 > /tmp/find_the_nan_build.txt 2>&1 || { tail -40 /tmp/find_the_nan_build.txt; echo "== DONE, the build failed"; exit 1; }
tail -2 /tmp/find_the_nan_build.txt
use_the_solver_in "$BUILD" || exit 1
git -C "$HERE" log -1 --oneline
grep CMAKE_BUILD_TYPE "$BUILD/CMakeCache.txt"
echo "== PLAN: 14 runs of the flow alone in single precision, about 25 minutes; the screen shows nothing until the end, and ForClaud.txt fills as the runs finish"
scan
echo "== DONE: a run that is finite through its end time ran to its end; the others stopped at the first report that was not finite, and say from when they are NaN"
printf '   %s\n' "${SUMMARIES[@]}"
