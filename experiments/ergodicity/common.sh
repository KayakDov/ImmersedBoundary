#!/bin/bash
# What the scripts of this folder share: the settings of lyapunov_random_starts.json made short for a check, one measurement on GPU 0 in a
# folder of its own, the exponents it printed and what each of its intervals gave alone, and the refusal to start when a test or the solver is
# running or the GPU has too little free memory. It is sourced, never run.

EXPERIMENT_FILE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lyapunov_random_starts.json
SECONDS_LIMIT=1500
SETTINGS_CHANGED="what_to_do_with_this_file use_gpus number_of_intervals time_steps_per_interval warm_up_time_steps_before_measuring floating_point_precision perturbation_length write_lyapunov_progress_every_this_many_intervals"

# Succeeds when the experiment file has exactly one line for each setting that these scripts change.
experiment_file_has_the_settings() {
    local key
    for key in $SETTINGS_CHANGED; do
        [ "$(grep -cE "^[[:space:]]*\"$key\"[[:space:]]*:" "$EXPERIMENT_FILE")" -eq 1 ] && continue
        echo "$EXPERIMENT_FILE has no single line for $key, so it is not the file these scripts were made for"
        return 1
    done
}

# Prints the experiment file with new values for settings, given as pairs of a setting and its value as JSON text.
with_settings() {
    local expressions=()
    while [ $# -ge 2 ]; do
        expressions+=(-e "s|^([[:space:]]*\"$1\"[[:space:]]*:[[:space:]]*)(.*[^,[:space:]])(,?)[[:space:]]*\$|\1$2\3|")
        shift 2
    done
    sed -E "${expressions[@]}" "$EXPERIMENT_FILE"
}

# Prints the value that the experiment file gives to the setting $1, as JSON text.
value_of() {
    grep -E "^[[:space:]]*\"$1\"[[:space:]]*:" "$EXPERIMENT_FILE" | sed -E 's/^[^:]*:[[:space:]]*(.*[^,[:space:]]),?[[:space:]]*$/\1/'
}

# Prints the experiment file as a measurement on GPU 0 of $1 intervals of $2 steps after a warm-up of $3 steps, in the precision $4 (single or double) with
# the perturbation length $5, with a line of progress after every interval.
short_measurement() {
    with_settings what_to_do_with_this_file '"run"' use_gpus '[0]' number_of_intervals "$1" time_steps_per_interval "$2" \
        warm_up_time_steps_before_measuring "$3" floating_point_precision "\"$4\"" perturbation_length "$5" write_lyapunov_progress_every_this_many_intervals 1
}

# Prints the exponents, their sum and the dimension that the solver wrote to the file $1, on one line.
exponents_in() {
    grep -E '^  (lambda|Sum of the exponents|Kaplan-Yorke)' "$1" | sed 's/^ *//' | paste -sd';' -
}

# Prints, for each interval that the progress file $1 tells of, the exponents that the interval gives alone, per unit of time. The file has a line after every
# interval, with the exponents of the first k intervals, so the interval k gives k times that line less k - 1 times the line before it. The growth of the first steps
# after the random start of the perturbations shows in the first interval.
each_interval_in() {
    [ -f "$1" ] || return 0
    awk '$1 == "measuring" && $4 == done + 1 {
             done = $4; line = sprintf("   interval %d alone:", done)
             for (i = 6; i < NF; i++) { line = line sprintf(" %11.5g", done * $i - (done - 1) * before[i]); before[i] = $i }
             print line }' "$1"
}

# Prints what a measurement that did not finish left in the file $1: what compute-sanitizer reported, then the end of what the solver wrote.
failure_in() {
    grep '^=========' "$1" | head -40
    grep -v '^=========' "$1" | tail -3
}

# Sets SOLVER to the cfdSolver in the build folder $1, and fails when there is none.
use_the_solver_in() {
    SOLVER=$(realpath -m "$1/cfdSolver")
    [ -x "$SOLVER" ] || { echo "there is no cfdSolver there: $SOLVER"; return 1; }
}

# Runs the solver on the settings that arrive on the standard input, in a new folder under /tmp, behind the command that is given after the label,
# if any (env CUDA_LAUNCH_BLOCKING=1, compute-sanitizer). Prints the label, the status, the seconds it took and the exponents, then what each interval
# gave alone, and what is left of a measurement that did not finish. Succeeds when the solver does.
measure() {
    local label=$1; shift
    local folder; folder=$(mktemp -d /tmp/measure_XXXXXX)
    cat > "$folder/settings.json"
    local start=$SECONDS
    (cd "$folder" && timeout "$SECONDS_LIMIT" "$@" "$SOLVER" settings.json > out.txt 2>&1); local status=$?
    echo "== $label: status $status, $((SECONDS - start)) s: $(exponents_in "$folder/out.txt")"
    each_interval_in "$folder/output_1/Lyapunov.dat"
    [ "$status" -eq 0 ] || failure_in "$folder/out.txt"
    return "$status"
}

# Fails while a test or the solver is running, which would share the GPU's memory and its time and write over the output of this one, and while the
# GPU with the least free memory has less than GPU_MEMORY_NEEDED_MIB MiB free (3000 unless it is set: the solver in double precision holds about
# 2.7 GiB). Other programs that use the GPU, a browser or Fiji, may stay; they are listed with the memory that is free, so that a refusal says why.
refuse_while_the_gpu_is_busy() {
    local needed=${GPU_MEMORY_NEEDED_MIB:-3000}
    local ours; ours=$(pgrep -ax 'run_unit_tests|cfdSolver' | grep -v '<defunct>')
    local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1)
    local others; others=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | paste -sd';' -)
    echo "GPU memory free: ${free:-unknown} MiB, needed: $needed MiB. Programs on the GPU: ${others:-none}"
    [ -z "$ours" ] || { echo "A test or the solver is already running. Stop it, then run this again:"; echo "$ours"; return 1; }
    [ -z "$free" ] || [ "$free" -ge "$needed" ] || { echo "Too little of the GPU's memory is free. Close what holds it, or run this again with GPU_MEMORY_NEEDED_MIB=<less>"; return 1; }
}
