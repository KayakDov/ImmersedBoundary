#!/bin/bash
# Checks cfdSolver on a computer with two or more GPUs, which a computer with one cannot do:
#   build   configures the project in <project root>/build-term and builds cfdSolver and run_unit_tests.
#   tests   runs every cfdSolver unit test except the golden comparison (which needs Alex's Fortran program), so that the tests that need
#           two GPUs run here instead of skipping.
#   memory  gives `cfdSolver` files that say "check_settings" how large a cube of intervals fits with every field on GPU 0 and with the default placement over
#           GPUs 0 and 1 (x velocity, z velocity and electric potential on 0; temperature, y velocity and pressure on 1), in double and in
#           single precision. Nothing runs; the numbers are the estimate that every run prints beforehand, and the program is stopped once it has said it.
#   timing  gives `cfdSolver` files that say "check_settings" for the time of one step in both placements on a grid of 100 intervals each way, on the largest
#           cube that fits on one GPU, and, for the split alone, on the largest cube that fits only when the fields are split.
# Usage: bash Tests/cfdSolver/multi_gpu_check.sh [stage ...] [--even-if-gpus-are-busy] [--foreground]
# With no stage named all four run, in the order above. A stage named alone needs the stages before it to have run once in this folder.
# The script starts itself in the background, so that it goes on when the connection to the computer drops, and shows its progress until it
# ends; Ctrl-C ends only the showing. To see the progress again: tail -n 40 build-term/multi_gpu_check_progress.txt. --foreground keeps
# the work in the terminal instead.
# The tests, the memory table and the timings need the GPUs to themselves, so they do not start while another program is using them, unless
# --even-if-gpus-are-busy is given; the times are not trustworthy then.
# It writes only to <project root>/build-term and <project root>/ForClaud.txt (overwritten), which gets everything the tools print.
# The last line of the progress is RESULT; the exit status is 0 only when every requested stage ran and everything in it passed.
set -uo pipefail

HERE=$(dirname "$(realpath "$0")")
ROOT=$(realpath "$HERE/../..")
BUILD="$ROOT/build-term"; LOG="$ROOT/ForClaud.txt"
PROGRESS="$BUILD/multi_gpu_check_progress.txt"; PIDFILE="$BUILD/multi_gpu_check.pid"
WORK="$BUILD/multi_gpu_check_runs"; SCRATCH="$BUILD/test_scratch"
BASE_CONFIG="$ROOT/docs/cfdSolver/exampleConfigs/default_config_two_gpu_machine.json"
ALL_STAGES="build tests memory timing"
REFERENCE_SIZE=100
GRID_SIZES=(100 128 160 192 224 256 288 320 352 384 416 448 480 512 544 576 608 640 672 704 736 768 800 832 864 896 928 960 992 1024)
BUSY_MEMORY_MIB=2048
STAGES=""; FORCE=""; FOREGROUND=""

for argument in "$@"; do
    case "$argument" in
        build|tests|memory|timing) STAGES="$STAGES $argument" ;;
        --even-if-gpus-are-busy) FORCE=1 ;;
        --foreground) FOREGROUND=1 ;;
        *) echo "unknown argument '$argument'"; sed -n 2,21p "$0"; exit 1 ;;
    esac
done
[ -n "$STAGES" ] || STAGES="$ALL_STAGES"

if [ -z "$FOREGROUND" ] && [ -z "${MULTI_GPU_CHECK_CHILD:-}" ]; then
    mkdir -p "$BUILD"
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2> /dev/null; then
        echo "A check is already running (process $(cat "$PIDFILE")). To follow it: tail -f $PROGRESS"; exit 1
    fi
    : > "$PROGRESS"
    MULTI_GPU_CHECK_CHILD=1 setsid --wait nohup bash "$0" "$@" > /dev/null 2>&1 < /dev/null &
    child=$!
    echo "Started in the background (process $child); it goes on if this connection drops, and Ctrl-C ends only this display."
    echo "To see it again later: tail -n 40 $PROGRESS     What the tools print: $LOG"
    trap 'echo; echo "Display ended; the check goes on. To see it again: tail -f $PROGRESS"; exit 130' INT
    tail -n +1 --pid="$child" -f "$PROGRESS" &
    viewer=$!
    wait "$child"; status=$?
    wait "$viewer"
    exit "$status"
fi

mkdir -p "$BUILD" "$WORK"
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT
[ -n "${MULTI_GPU_CHECK_CHILD:-}" ] || : > "$PROGRESS"
: > "$LOG"

CORES=$(nproc); RAM_GIB=$(free -g | awk '/^Mem:/ {print $2}')
JOBS=$(( CORES / 2 )); MEMORY_JOBS=$(( RAM_GIB / 3 ))
[ "$MEMORY_JOBS" -lt "$JOBS" ] && JOBS=$MEMORY_JOBS
[ "$JOBS" -ge 1 ] || JOBS=1
GPU_COUNT=0; CFD=""; EXIT_CODE=0
SUMMARY=(); PROBLEMS=()

# Writes its arguments as one line to the terminal (in the foreground), to the progress file and to the log.
say() { printf '%s\n' "$*" | tee -a "$PROGRESS" "$LOG"; }

# Writes a line that starts with the time, to say that a step has started.
stage() { say "[$(date +%H:%M:%S)] $*"; }

# Adds a line to the summary that ends the progress.
record() { SUMMARY+=("$*"); }

# Says that something is wrong, and keeps it for the RESULT line.
problem() { PROBLEMS+=("$*"); say "PROBLEM: $*"; }

# Says the first lines of the log that look like errors.
show_errors() {
    local lines
    lines=$(grep -a -n -m8 -E 'CMake Error|error:|error |Error [0-9]|fatal|Failed' "$LOG" | cut -c1-200 | sed 's/^/      /')
    say "   the first error lines (all of them are in $LOG):"
    printf '%s\n' "$lines" | tee -a "$PROGRESS"
}

# Says the last lines of the log.
log_end() { tail -n 6 "$LOG" | cut -c1-200 | sed 's/^/      /' | tee -a "$PROGRESS"; }

# Describes this computer's GPUs; false if there is no driver to ask.
describe_machine() {
    say "== $(hostname), $(date '+%Y-%m-%d %H:%M'), $CORES cores, $RAM_GIB GiB RAM, $(df -h "$ROOT" | awk 'NR == 2 {print $4}') free where the project is"
    if ! command -v nvidia-smi > /dev/null; then
        problem "nvidia-smi was not found, so this computer has no NVIDIA driver"; return 1
    fi
    GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | grep -c .)
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader | sed 's/^/   GPU /' | tee -a "$PROGRESS" "$LOG"
    local link
    link=$(nvidia-smi topo -m 2> /dev/null | awk -F'\t' 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "GPU1") column = i }
                                                           $1 == "GPU0" && column { gsub(/ /, "", $column); print $column; exit }')
    [ -z "$link" ] || say "   the link between GPU 0 and GPU 1 is $link (NV# is NVLink; PIX, PXB, PHB, NODE and SYS are PCIe routes, longer in that order)"
    [ -z "${CUDA_VISIBLE_DEVICES:-}" ] || say "   note: CUDA_VISIBLE_DEVICES is '$CUDA_VISIBLE_DEVICES', so cfdSolver sees only those GPUs"
    {
        echo "---- nvidia-smi"; nvidia-smi; echo "---- topology"; nvidia-smi topo -m
        echo "---- toolchain"; nvcc --version; cmake --version | head -n 1; icpx --version | head -n 1; g++ --version | head -n 1
    } >> "$LOG" 2>&1
    record "GPUs: $GPU_COUNT, $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd';' | sed 's/;/; /g')${link:+; GPU 0 to GPU 1 link $link}"
    [ "$GPU_COUNT" -ge 2 ] || problem "this computer has $GPU_COUNT GPU, so nothing that needs two can be checked here"
    return 0
}

# True when no program is using the GPUs; otherwise says which and is false.
gpus_are_idle() {
    local programs hogs
    programs=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2> /dev/null | grep . || true)
    hogs=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' -v limit="$BUSY_MEMORY_MIB" '$2 > limit {print "GPU " $1 " has " $2 " MiB in use"}')
    [ -n "$programs$hogs" ] || return 0
    say "   something is using the GPUs:"
    [ -z "$programs" ] || sed 's/^/      program (pid, name, MiB): /' <<< "$programs" | tee -a "$PROGRESS" "$LOG"
    [ -z "$hogs" ] || sed 's/^/      /' <<< "$hogs" | tee -a "$PROGRESS" "$LOG"
    return 1
}

# Stops the stage named by $1 unless the GPUs are idle or --even-if-gpus-are-busy was given; false when it must stop.
require_idle_gpus() {
    gpus_are_idle && return 0
    if [ -n "$FORCE" ]; then
        say "   going on because of --even-if-gpus-are-busy; the times will not be trustworthy"
        record "Note: the GPUs were in use when $1 ran (--even-if-gpus-are-busy), so its times and memory figures are not trustworthy"
        return 0
    fi
    problem "stopped before $1: another program is using the GPUs. Run again when it is done, or give --even-if-gpus-are-busy if you are sure"
    EXIT_CODE=3
    return 1
}

# Finds the cfdSolver program of the build; false if there is none.
locate_cfd() {
    CFD=$(find "$BUILD" -maxdepth 2 -type f -name cfdSolver -perm -u+x 2> /dev/null | head -n 1)
    [ -n "$CFD" ] || { problem "there is no cfdSolver program in $BUILD; run the build stage first"; return 1; }
}

# Writes to $1 the default configuration for two GPUs with an n x n x n grid ($4), the precision $3, and the fields as $2 says:
# "one" has every field on GPU 0, "split" is the default placement, with temperature, y velocity and pressure on GPU 1.
# The file says to do $5 with it: "check_settings", which reports the settings and what the run needs, times a few steps if this computer can take them, and writes nothing.
make_config() {
    local has_what
    has_what=$(grep -c '"what_to_do_with_this_file"' "$BASE_CONFIG")
    awk -v n="$4" -v placement="$2" -v precision="$3" -v what="$5" -v has_what="$has_what" '
        /^[ \t]*"grid_length"[ \t]*:/ { in_grid = 1 }
        in_grid && /^[ \t]*"[xyz]"[ \t]*:/ { sub(/: *[0-9]+/, ": " n) }
        in_grid && /^[ \t]*\}/ { in_grid = 0 }
        /^[ \t]*"floating_point_precision"[ \t]*:/ { sub(/: *"[a-z]+"/, ": \"" precision "\"") }
        /^[ \t]*"what_to_do_with_this_file"[ \t]*:/ { sub(/: *"[a-z_]+"/, ": \"" what "\"") }
        /^\{[ \t]*$/ && !has_what && !opened { print; print "  \"program\": { \"what_to_do_with_this_file\": \"" what "\" },"; opened = 1; next }
        /^[ \t]*"gpu"[ \t]*:/ { in_gpu = 1 }
        in_gpu && /^[ \t]*"(temperature|velocity|pressure|electric_potential)"[ \t]*:[ \t]*\{/ {
            match($0, /"[a-z_]+"/); group = substr($0, RSTART + 1, RLENGTH - 2); field = group
        }
        in_gpu && group == "velocity" && /^[ \t]*"[xyz]"[ \t]*:[ \t]*\{/ {
            match($0, /"[xyz]"/); field = "velocity." substr($0, RSTART + 1, 1)
        }
        in_gpu && /^[ \t]*"gpu_index_that_holds_and_solves_this_field"[ \t]*:/ {
            on_gpu_1 = placement == "split" && (field == "temperature" || field == "velocity.y" || field == "pressure")
            sub(/: *[0-9]+/, ": " (on_gpu_1 ? 1 : 0))
        }
        { print }' "$BASE_CONFIG" > "$1"
}

# Prints the report that a file that says "check_settings" starts with, which is what the file's settings and the run need. The program goes on to take a few steps
# after the report, so this stops reading where the part about the computer's memory ends, and the program is stopped by the next line that it prints, before it takes a step.
report_of() { timeout 120 "$CFD" "$1" 2>&1 | sed '/Computer memory:/q'; }

# Reads the report of a file that says "check_settings" and prints the part about GPU memory as one line.
memory_section() { tr '\n' ' ' | tr -s ' ' | sed -E 's/.*GPU memory, in //; s/ Computer memory:.*//'; }

# Reads the report of a file that says "check_settings" and prints fits, tight (it fits with less than a tenth to spare), no, or unknown.
verdict() {
    local text holders
    text=$(memory_section)
    holders=$(grep -oE 'GPU [0-9]+: [0-9.]+ [KMGT]iB \(fields' <<< "$text" | wc -l)
    if grep -q 'the run does NOT fit' <<< "$text"; then echo no
    elif [ "$holders" -eq 0 ] || grep -qE 'cannot be checked here|did not say how much memory' <<< "$text"; then echo unknown
    elif grep -q 'it fits, but with less than a tenth' <<< "$text"; then echo tight
    elif [ "$(grep -o 'it fits\.' <<< "$text" | wc -l)" -eq "$holders" ]; then echo fits
    else echo unknown
    fi
}

# Reads the report of a file that says "check_settings" and prints what each GPU needs, for example "GPU0 4.21 GiB, GPU1 3.9 GiB".
memory_use() {
    memory_section | grep -oE 'GPU [0-9]+: [0-9.]+ [KMGT]iB' | sed -E 's/GPU ([0-9]+): /GPU\1 /' | paste -sd, - | sed 's/,/, /g'
}

# Finds the largest cube in GRID_SIZES that fits with the fields placed as $1 says (one or split) in the precision $2, by halving
# the range, because a larger cube never needs less. Sets FIT_N, which is 0 when even the smallest does not fit, and FIT_USE.
fit_ladder() {
    local low=-1 high=${#GRID_SIZES[@]} middle output best=""
    while [ $(( high - low )) -gt 1 ]; do
        middle=$(( (low + high) / 2 ))
        make_config "$WORK/ladder.json" "$1" "$2" "${GRID_SIZES[$middle]}" check_settings
        output=$(report_of "$WORK/ladder.json")
        printf '== check_settings %s %s %s^3: %s\n' "$1" "$2" "${GRID_SIZES[$middle]}" "$(memory_section <<< "$output")" >> "$LOG"
        if [ "$(verdict <<< "$output")" = fits ]; then low=$middle; best=$output; else high=$middle; fi
    done
    FIT_N=0; FIT_USE=""
    if [ "$low" -ge 0 ]; then FIT_N=${GRID_SIZES[$low]}; FIT_USE=$(memory_use <<< "$best"); fi
}

# Prints, for the report of a split run that says "check_settings", a line for each GPU whose name differs from the one nvidia-smi gives
# the GPU of the same number.
numbering_differences() {
    local k cuda_name smi_name
    for k in 0 1; do
        cuda_name=$(tr '\n' ' ' <<< "$1" | tr -s ' ' | grep -oE "This computer's GPU $k \([^)]*\)" | sed -E 's/^[^(]*\(//; s/\)$//')
        smi_name=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | sed -nE "s/^$k, //p")
        if [ -n "$cuda_name" ] && [ "${cuda_name,,}" != "${smi_name,,}" ]; then
            echo "cfdSolver's GPU $k is the $cuda_name, nvidia-smi's GPU $k is the $smi_name"
        fi
    done
}

# Prints the seconds that one step of the run with the fields placed as $1 says (one or split), on a cube of $2 intervals in double
# precision, takes according to a file that says "check_settings"; or one line that starts with FAILED and says why not.
seconds_per_step() {
    local file="$WORK/timing_$1_$2.json" output status stepping
    make_config "$file" "$1" double "$2" check_settings
    output=$(timeout 1800 "$CFD" "$file" 2>&1); status=$?
    printf '== check_settings %s %s^3 (exit status %s)\n%s\n' "$1" "$2" "$status" "$output" >> "$LOG"
    stepping=$(tr '\n' ' ' <<< "$output" | tr -s ' ' | sed -nE 's/.*Stepping: ([0-9.]+) (ms|s|min|h|days) a step.*/\1 \2/p')
    if [ "$status" -ne 0 ] || [ -z "$stepping" ]; then
        echo "FAILED: $( (grep -m1 'Not timed' <<< "$output" || grep -m1 -iE 'error' <<< "$output" || head -n 1 <<< "$output") | cut -c1-160)"; return 0
    fi
    awk -v value="${stepping% *}" -v unit="${stepping#* }" '
        BEGIN { scale["ms"] = 0.001; scale["s"] = 1; scale["min"] = 60; scale["h"] = 3600; scale["days"] = 86400; printf "%.3g\n", value * scale[unit] }'
}

# Configures and builds cfdSolver and run_unit_tests; false when that fails.
stage_build() {
    local started=$SECONDS release compiler
    stage "configuring $BUILD"
    cmake -S "$ROOT" -B "$BUILD" >> "$LOG" 2>&1 || { problem "cmake could not configure the project"; show_errors; return 1; }
    stage "building cfdSolver and run_unit_tests with $JOBS jobs; this takes a while (follow with: tail -f $LOG)"
    nice -n 10 cmake --build "$BUILD" --target cfdSolver run_unit_tests -j "$JOBS" >> "$LOG" 2>&1 || { problem "the build failed"; show_errors; return 1; }
    locate_cfd || return 1
    release=$("$(grep -h -m1 '^CMAKE_CUDA_COMPILER:' "$BUILD/CMakeCache.txt" 2> /dev/null | cut -d= -f2)" --version 2> /dev/null | sed -nE 's/.*release ([0-9.]+).*/\1/p')
    compiler=$(grep -h -m1 '^CMAKE_CXX_COMPILER:' "$BUILD/CMakeCache.txt" 2> /dev/null | cut -d= -f2)
    stage "built in $(( (SECONDS - started) / 60 )) min"
    record "Build: ok in $(( (SECONDS - started) / 60 )) min; CUDA ${release:-unknown}, C++ compiler ${compiler:-unknown}"
}

# Prints the path of every cfdSolver test source, in Tests/cfdSolver and in its subfolders, each ended by a NUL for xargs -0.
cfd_test_sources() {
    find "$ROOT/Tests/cfdSolver" -type f \( -name '*.cpp' -o -name '*.cu' \) -print0
}

# Runs the unit tests and says how many passed, failed and skipped; false only when the GPUs are in use.
stage_tests() {
    require_idle_gpus "the tests" || return 1
    local suites line total failed skipped failures first needing_two
    suites=$(cfd_test_sources | xargs -0 grep -hoE '^[[:space:]]*TEST(_F)?\([[:space:]]*[A-Za-z0-9_]+' | sed -E 's/.*\([[:space:]]*//' | sort -u | paste -sd'|')
    needing_two=$(cfd_test_sources | xargs -0 cat | grep -c 'deviceCount() *< *2')
    rm -rf "$SCRATCH"; mkdir -p "$SCRATCH"
    stage "running the cfdSolver unit tests, $needing_two of which need two GPUs (follow with: tail -f $LOG)"
    TMPDIR="$SCRATCH" TEST_TMPDIR="$SCRATCH/" ctest --test-dir "$BUILD" -R "^($suites)\." --no-tests=error --output-on-failure >> "$LOG" 2>&1
    local status=$?
    rm -rf "$SCRATCH"
    line=$(grep -a -E '^[0-9]+% tests passed' "$LOG" | tail -n 1)
    total=$(sed -nE 's/.* out of ([0-9]+).*/\1/p' <<< "$line"); failed=$(sed -nE 's/.*, ([0-9]+) tests failed.*/\1/p' <<< "$line")
    skipped=$( { sed -nE 's/.*Test +#[0-9]+: ([^ ]+) .*\*\*\*Skipped.*/\1/p' "$LOG"
                 sed -n '/^The following tests did not run:/,/^$/p' "$LOG" | sed -nE 's/^[[:space:]]*[0-9]+ - ([^ ]+) \(Skipped\).*/\1/p'
                 sed -nE 's/^\[  SKIPPED \] ([A-Za-z0-9_./]+)$/\1/p' "$LOG"; } | sort -u)
    if [ -z "$line" ]; then
        problem "ctest ended with status $status and no summary line"; log_end; record "Tests: did not finish"; return 0
    fi
    total=${total:-0}; failed=${failed:-0}
    record "Tests: $total run, $(( total - failed )) passed, $failed failed, $(grep -c . <<< "$skipped") skipped ($needing_two tests need two GPUs, and none should skip on a computer that has them, except the two that compare a copying run with direct reading, which cannot run where the GPUs cannot read each other)"
    if [ "$failed" -ne 0 ] || [ "$status" -ne 0 ]; then
        failures=$(sed -n '/^The following tests FAILED:/,/^$/p' "$LOG" | sed -nE 's/^[[:space:]]*[0-9]+ - ([^ ]+) .*/\1/p' | head -n 12)
        first=$(grep -a -m1 -A40 -E ': Failure$' "$LOG" | sed -n '1,/\[  FAILED  \]/p' | head -n 12 | sed -E 's/^[0-9]+: //')
        problem "ctest reported failures: $failed tests failed (status $status)"
        [ -z "$failures" ] || sed 's/^/      failed: /' <<< "$failures" | tee -a "$PROGRESS" "$LOG"
        [ -z "$first" ] || sed 's/^/      /' <<< "$first" | tee -a "$PROGRESS" "$LOG"
    fi
    skipped=$(grep -vE '^FieldSharingRunTest\.(ACopyingRunWritesTheFilesOfADirectRun|StepsThatCopyLeaveTheSameFlowAsStepsThatDoNot)$' <<< "$skipped" || true)
    if [ -n "$skipped" ]; then
        problem "$(grep -c . <<< "$skipped") tests skipped instead of running"
        sed 's/^/      skipped: /' <<< "$skipped" | tee -a "$PROGRESS" "$LOG"
    fi
    return 0
}

# Prints a cube of $1 intervals as text, saying so when $1 is the largest size tried, since a larger one might fit too.
cube_text() {
    if [ "$1" -eq "${GRID_SIZES[-1]}" ]; then echo "$1^3 or larger (the list of sizes stops there)"; else echo "$1^3"; fi
}

# Works out the largest cube that fits in each placement and precision; false when the GPUs are in use or there is no program.
stage_memory() {
    [ "$GPU_COUNT" -ge 2 ] || { say "   the memory table is skipped: it compares one GPU with two"; return 0; }
    require_idle_gpus "the memory table" || return 1
    locate_cfd || return 1
    local precision placement output differences
    stage "checking how large a cube fits (the files say \"check_settings\", and the program is stopped once it has said what the run needs, so nothing runs)"
    : > "$WORK/fit_sizes.txt"
    make_config "$WORK/first.json" split double "$REFERENCE_SIZE" check_settings
    output=$(report_of "$WORK/first.json")
    if [ "$(verdict <<< "$output")" != fits ]; then
        problem "the cube of $REFERENCE_SIZE intervals does not fit, or could not be checked, with the fields split over two GPUs; the output is in $LOG"
        printf '%s\n' "$output" >> "$LOG"; return 0
    fi
    differences=$(numbering_differences "$output")
    [ -z "$differences" ] || record "Note: CUDA numbers the GPUs differently from nvidia-smi (the configuration follows CUDA's order): $(paste -sd'|' <<< "$differences" | sed 's/|/; /g')"
    record "Largest cube that fits, from the estimate that every run prints (CUDA's own memory, a few hundred MiB per GPU, is not in it):"
    for precision in double single; do
        for placement in one split; do
            fit_ladder "$placement" "$precision"
            FIT[$precision,$placement]=$FIT_N
            USE[$precision,$placement]=$FIT_USE
        done
        printf '%s %s %s\n%s %s %s\n' "$precision" one "${FIT[$precision,one]}" "$precision" split "${FIT[$precision,split]}" >> "$WORK/fit_sizes.txt"
        record "   $precision: one GPU $(cube_text "${FIT[$precision,one]}") (${USE[$precision,one]:-none}); split $(cube_text "${FIT[$precision,split]}") (${USE[$precision,split]:-none})"
    done
    return 0
}

# Times a step in the two placements on three grids; false when the GPUs are in use or there is no program.
stage_timing() {
    [ "$GPU_COUNT" -ge 2 ] || { say "   the timing is skipped: it compares one GPU with two"; return 0; }
    require_idle_gpus "the timing" || return 1
    locate_cfd || return 1
    local sizes n one split ratio precision placement size largest_one largest_split
    if [ "${#FIT[@]}" -eq 0 ] && [ -f "$WORK/fit_sizes.txt" ]; then
        while read -r precision placement size; do FIT[$precision,$placement]=$size; done < "$WORK/fit_sizes.txt"
    fi
    largest_one=${FIT[double,one]:-0}; largest_split=${FIT[double,split]:-0}
    sizes="$REFERENCE_SIZE"
    [ "$largest_one" -gt "$REFERENCE_SIZE" ] && sizes="$sizes $largest_one"
    stage "timing a step (the files say \"check_settings\"; a few steps each; double precision)"
    for n in $sizes; do
        one=$(seconds_per_step one "$n"); split=$(seconds_per_step split "$n")
        case "$one$split" in
            *FAILED*) problem "timing the ${n}^3 grid failed: one GPU: $one; split: $split" ;;
            *) ratio=$(awk -v a="$one" -v b="$split" 'BEGIN { printf "%.2f", b / a }')
               record "Seconds per step, ${n}^3: one GPU $one, split $split; the split takes $ratio times as long as one GPU" ;;
        esac
        say "   ${n}^3 done"
    done
    if [ "$largest_split" -gt "$largest_one" ]; then
        split=$(seconds_per_step split "$largest_split")
        case "$split" in
            FAILED*) problem "timing the ${largest_split}^3 grid, which fits only when split, failed: $split" ;;
            *) record "Seconds per step, ${largest_split}^3, which does not fit on one GPU: split $split" ;;
        esac
    fi
    return 0
}

declare -A FIT=() USE=()
describe_machine || true
STOPPED=""; NOT_RUN=""
for name in $ALL_STAGES; do
    case " $STAGES " in *" $name "*) ;; *) continue ;; esac
    if [ -n "$STOPPED" ] || [ "$GPU_COUNT" -lt 1 ]; then NOT_RUN="$NOT_RUN $name"; continue; fi
    "stage_$name"; status=$?
    if [ "$status" -ne 0 ]; then
        [ "${#PROBLEMS[@]}" -gt 0 ] || problem "the $name stage ended with status $status without saying why"
        STOPPED=1
    fi
done
[ -z "$NOT_RUN" ] || problem "not run, because an earlier stage stopped:$NOT_RUN"

say ""
say "==== summary ===="
for line in "${SUMMARY[@]}"; do say "$line"; done
if [ "${#PROBLEMS[@]}" -eq 0 ]; then
    say "RESULT: every stage that was asked for ran, and everything passed"
else
    say "RESULT: NOT DONE"
    for line in "${PROBLEMS[@]}"; do say "   - $line"; done
    [ "$EXIT_CODE" -ne 0 ] || EXIT_CODE=1
fi
exit "$EXIT_CODE"
