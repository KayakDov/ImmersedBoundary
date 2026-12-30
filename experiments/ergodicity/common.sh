#!/bin/bash
# What the scripts of this folder share: the settings of lyapunov_random_starts.json made short for a check, one measurement on GPU 0 in a
# folder of its own, the exponents it printed and what each of its intervals gave alone, a plain run of the flow alone on GPU 0 with a table of
# its health at every check, the lines that sum up several such runs, and the refusal to start when a test or the solver is running or the GPU
# has too little free memory. The start-up of the file (numerics.start_up_time_step_size and numerics.start_up_total_time) is switched off in
# the settings that these make, unless the caller gives it. It is sourced, never run.

EXPERIMENT_FILE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lyapunov_random_starts.json
SECONDS_LIMIT=1500
SETTINGS_CHANGED="what_to_do_with_this_file use_gpus time_steps_per_interval warm_up_time_steps_before_measuring floating_point_precision perturbation_length write_lyapunov_progress_every_this_many_intervals"
SETTINGS_CHANGED="$SETTINGS_CHANGED time_step_size grashof total_time print_every_n_steps print_conservation_checks_to_terminal_every_this_many_time_steps write_serie_dat_and_history_dat_every_this_many_time_steps number_of_exponents_to_find print_mesh_tables_to_conv_out"
SETTINGS_CHANGED="$SETTINGS_CHANGED random_seed resume_from_this_restart_file start_up_time_step_size start_up_total_time"
SETTLING_SETTINGS="stop_early_when_largest_residual_is_below compare_estimates_every_this_many_intervals number_of_estimates_compared"
SETTINGS_CHANGED="$SETTINGS_CHANGED $SETTLING_SETTINGS"
SETTLING_OFF=$(printf '%s false ' $SETTLING_SETTINGS)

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

# Prints the value that a pair of the setting $1 and its value, among the pairs of a setting and its value that follow, gives; the experiment file's value if none does.
value_given_or_of_the_file() {
    local key=$1; shift
    while [ $# -ge 2 ]; do
        [ "$1" = "$key" ] && { echo "$2"; return; }
        shift 2
    done
    value_of "$key"
}

# Prints the experiment file as a measurement on GPU 0 of $1 intervals of $2 steps after a warm-up of $3 steps, in the precision $4 (single or double) with
# the perturbation length $5, with a line of progress after every interval and without the file's start-up. The total time is the time of those intervals, at the time step
# that the file gives or that a pair after the fifth argument gives. Pairs of a setting and its value as JSON text after the fifth argument change the file's settings, the start-up among them.
short_measurement() {
    local intervals=$1 steps=$2 warm_up=$3 precision=$4 length=$5
    shift 5
    local total_time; total_time=$(awk -v n="$intervals" -v steps="$steps" -v dt="$(value_given_or_of_the_file time_step_size "$@")" 'BEGIN { printf "%.12g", n * steps * dt }')
    with_settings what_to_do_with_this_file '"run"' use_gpus '[0]' total_time "$total_time" time_steps_per_interval "$steps" \
        warm_up_time_steps_before_measuring "$warm_up" floating_point_precision "\"$precision\"" perturbation_length "$length" write_lyapunov_progress_every_this_many_intervals 1 \
        start_up_time_step_size false start_up_total_time false $SETTLING_OFF "$@"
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

# Succeeds when the experiment file takes a start-up: numerics.start_up_time_step_size and numerics.start_up_total_time are both numbers above 0.
experiment_file_takes_a_start_up() {
    local setting
    for setting in start_up_time_step_size start_up_total_time; do
        awk -v number="$(value_of "$setting")" 'BEGIN { exit !(number + 0 > 0) }' || return 1
    done
}

# Succeeds when the experiment file places no field and gives the algorithm of six, which is where every_field_on_gpu_0 puts the placements.
experiment_file_places_no_field() {
    local algorithms; algorithms=$(grep -cE '^[[:space:]]*"use_thomas_algorithm_instead_of_eigendecomposition_along_y"[[:space:]]*:' "$EXPERIMENT_FILE")
    local placements; placements=$(grep -c 'gpu_index_that_holds_and_solves_this_field' "$EXPERIMENT_FILE")
    [ "$algorithms" -eq 6 ] && [ "$placements" -eq 0 ] && return 0
    echo "$EXPERIMENT_FILE places a field or does not give the algorithm of six, so it is not the file this script was made for"
    return 1
}

# Prints the settings that arrive on the standard input with every field of the gpu section on GPU 0. A file that lists no GPUs puts each field where its gpu section says,
# and a section that does not say puts the temperature, the y velocity and the pressure on GPU 1, which a computer with one GPU lacks.
every_field_on_gpu_0() {
    sed -E 's|^([[:space:]]*)("use_thomas_algorithm_instead_of_eigendecomposition_along_y"[[:space:]]*:)|\1"gpu_index_that_holds_and_solves_this_field": 0,\n\1\2|'
}

# Prints the experiment file as a plain run up to the time $1, with every field on GPU 0, in the precision $2, with a report, a check of the flow and a line of Serie.dat, which
# holds the kinetic energy and the Nusselt number, every $3 steps, and with the mesh tables in Conv.out. The settings that make it a measurement, its progress file and the
# file's start-up are switched off, and so is the stop on a residual, which the experiment file gives as the tolerance of its estimates: a plain run takes every step up to its end time. Pairs of a setting and its value as
# JSON text after the third argument change the file's settings, the start-up among them.
plain_run() {
    local end_time=$1 precision=$2 every=$3
    shift 3
    with_settings what_to_do_with_this_file '"run"' use_gpus null floating_point_precision "\"$precision\"" total_time "$end_time" \
        print_every_n_steps "$every" print_conservation_checks_to_terminal_every_this_many_time_steps "$every" write_serie_dat_and_history_dat_every_this_many_time_steps "$every" \
        number_of_exponents_to_find null time_steps_per_interval null perturbation_length null \
        warm_up_time_steps_before_measuring null write_lyapunov_progress_every_this_many_intervals false print_mesh_tables_to_conv_out true \
        start_up_time_step_size false start_up_total_time false $SETTLING_OFF "$@" | every_field_on_gpu_0
}

# Prints the settings that arrive on the standard input with the amplitude of every starting value that is drawn at random multiplied by $1: both ends of "uniform(low, high)" and
# the standard deviation of "gaussian(mean, standard_deviation)". With 0 every such value is the middle of what it was drawn from, a number that every cell takes.
noise_scaled_by() {
    awk -v factor="$1" '
        function replacement(spec,    kind, open, number) {
            open = index(spec, "(")
            kind = substr(spec, 1, open - 1)
            split(substr(spec, open + 1, length(spec) - open - 1), number, /, */)
            if (kind == "uniform") return factor == 0 ? sprintf("%.10g", (number[1] + number[2]) / 2) : sprintf("\"uniform(%.10g, %.10g)\"", number[1] * factor, number[2] * factor)
            return factor == 0 ? sprintf("%.10g", number[1]) : sprintf("\"gaussian(%.10g, %.10g)\"", number[1], number[2] * factor)
        }
        factor == 1 || $0 ~ /^[ \t]*\/\// { print; next }
        {
            line = ""; rest = $0
            while (match(rest, /"(uniform|gaussian)\([^)]*\)"/)) {
                line = line substr(rest, 1, RSTART - 1) replacement(substr(rest, RSTART + 1, RLENGTH - 2))
                rest = substr(rest, RSTART + RLENGTH)
            }
            print line rest
        }'
}

# Prints the settings that arrive on the standard input with $1 grid intervals along each axis; with nothing given, as they are.
cells_per_axis() {
    [ -n "${1:-}" ] || { cat; return; }
    sed -E '/^[[:space:]]*"grid_length"[[:space:]]*:/,/\}/ s|^([[:space:]]*"[xyz]"[[:space:]]*:[[:space:]]*)[0-9]+|\1'"$1"'|'
}

# Prints the number of grid intervals along x that the experiment file gives.
cells_of_the_file() {
    sed -nE '/^[[:space:]]*"grid_length"[[:space:]]*:/,/\}/ s|^[[:space:]]*"x"[[:space:]]*:[[:space:]]*([0-9]+).*|\1|p' "$EXPERIMENT_FILE"
}

# Prints a line for each report that the output $1 of a plain run holds: the time and the step, the kinetic energy and the Nusselt number that the files after it, the Serie.dat of
# the start-up if there is one and then the Serie.dat of the run, give for the report, the largest divergence, the largest convective terms of the check made at that step, and
# the residuals, each as name=value. It stops after the second line that shows a number that is NaN or infinite; a run that is stopped at the first report that is not finite has one.
flow_health_in() {
    awk -v series="${*:2}" '
        function take(text,    count, tokens, i, pair) {
            gsub(/ *= */, "=", text); gsub(/ +/, " ", text)
            count = split(text, tokens, " ")
            for (i = 1; i <= count; ++i) if (split(tokens[i], pair, "=") == 2) found[pair[1]] = pair[2]
        }
        function short(text) { return text ~ /^[-+]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][-+]?[0-9]+)?$/ ? sprintf("%.4g", text + 0) : text }
        BEGIN                                { listed = split(series, names, " ")
                                               for (k = 1; k <= listed; ++k) while ((getline record < names[k]) > 0) { count = split(record, field); if (record !~ /^ *#/ && count >= 3) { ++lines; energy[lines] = field[2]; nusselt[lines] = field[3] } } }
        /^ Div= /                            { take($0) }
        /Maximal values of convective terms/ { sub(/^.*terms: */, ""); take($0) }
        /^  Istp=/                           { match($0, /Istp= *[0-9]+/); found["Istp"] = substr($0, RSTART + 5, RLENGTH - 5) + 0
                                               match($0, /Time= *[-+0-9.eE]+/); found["Time"] = substr($0, RSTART + 5, RLENGTH - 5) + 0 }
        /^  RNSx=/                           { take($0); ++reports
                                               line = sprintf("   t=%s step=%s KE=%s Nu=%s Div=%s Px=%s Py=%s Pz=%s RNSx=%s RNSy=%s RNSz=%s RTmpr=%s RDP=%s", short(found["Time"]), found["Istp"], short(energy[reports]), short(nusselt[reports]),
                                                              short(found["Div"]), short(found["Px"]), short(found["Py"]), short(found["Pz"]), short(found["RNSx"]), short(found["RNSy"]), short(found["RNSz"]), short(found["RTmpr"]), short(found["RDP"]))
                                               print line
                                               if (tolower(line) ~ /nan|inf/ && ++bad == 2) exit }' "$1"
}

# Prints the smallest and the largest cell width along each axis, from the mesh tables that the file $1, Conv.out, holds.
smallest_cells_in() {
    [ -f "$1" ] || { echo "there is no Conv.out"; return; }
    awk '
        /^ *[XYZ] mesh *$/                 { axis = tolower($1); next }
        match($0, /H[xy]12= *[-+0-9.eE]+/) { width = substr($0, RSTART + 5, RLENGTH - 5) + 0
                                             if (!(axis in small) || width < small[axis]) small[axis] = width
                                             if (!(axis in large) || width > large[axis]) large[axis] = width }
        END { if (!("x" in small)) { print "no mesh tables"; exit }
              printf "cell widths, smallest to largest: x %.3g to %.3g, y %.3g to %.3g, z %.3g to %.3g\n", small["x"], large["x"], small["y"], large["y"], small["z"], large["z"] }' "$1"
}

# Prints, in one line, what the rows of flow_health_in that arrive on the standard input show: the time up to which the flow is finite and the time from which it is not, the time at
# which a convective maximum first exceeds 1 and the largest convective maximum of the finite rows, the peak of the kinetic energy (KE), and the Nusselt number (Nu), the convective
# maxima and the largest residual of the last finite check.
summary_of_rows() {
    awk '
        function field(name,    i, pair) { for (i = 1; i <= NF; ++i) if (split($i, pair, "=") == 2 && pair[1] == name) return pair[2]; return "" }
        function largest(a, b, c) { return a > b ? (a > c ? a : c) : (b > c ? b : c) }
        NF == 0 { next }
        { ++rows }
        tolower($0) ~ /nan|inf/ { if (bad == "") bad = field("t"); next }
        { good = field("t"); energy = field("KE") + 0; nusselt = field("Nu")
          if (energy > peak) { peak = energy; peakTime = good }
          top = largest(field("Px") + 0, field("Py") + 0, field("Pz") + 0)
          if (top > most) { most = top; mostTime = good }
          if (onset == "" && top > 1) onset = good
          convective = field("Px") "/" field("Py") "/" field("Pz"); residual = largest(field("RNSx") + 0, field("RNSy") + 0, field("RNSz") + 0) }
        END { if (rows == 0) { print "no report"; exit }
              if (good == "") { print "not finite at the first check, t=" bad; exit }
              text = bad == "" ? "finite through t=" good ", no NaN" : "finite through t=" good ", NaN from t=" bad
              text = text (onset == "" ? " | convective maxima stay below 1" : " | a convective maximum is first above 1 at t=" onset)
              text = text sprintf(" (largest %.3g at t=%s)", most, mostTime)
              printf "%s | peak KE %.4g at t=%s | last finite check: Nu %s, convective %s, residual %.3g\n", text, peak, peakTime, nusselt, convective, residual }'
}

# Runs the solver on the settings of the file $2 in a new folder under /tmp and prints the label $1, the status, the seconds it took, a line for each check of the flow, the cell
# widths and the summary of the lines, and what is left of a run that did not finish. Sets FLOW_SUMMARY to the summary and FLOW_FOLDER to the folder. The checkpoint that the run
# writes when it ends, output_1/checkpoint.cfdc in the folder, and the one that its start-up leaves, are removed unless the third argument is "keep". Succeeds when the solver does.
flow() {
    local label=$1 settings=$2 keep=${3:-}
    local folder; folder=$(mktemp -d /tmp/flow_XXXXXX)
    FLOW_FOLDER=$folder
    cp "$settings" "$folder/settings.json"
    local start=$SECONDS
    (cd "$folder" && timeout "$SECONDS_LIMIT" "$SOLVER" settings.json > out.txt 2>&1); local status=$?
    echo "== $label: status $status, $((SECONDS - start)) s, in $folder"
    local rows; rows=$(flow_health_in "$folder/out.txt" "$folder/output_1/start_up/Serie.dat" "$folder/output_1/Serie.dat")
    if [ -n "$rows" ]; then echo "$rows"; else echo "   the output has no report; its start follows"; head -8 "$folder/out.txt"; fi
    echo "   $(smallest_cells_in "$folder/output_1/Conv.out")"
    FLOW_SUMMARY=$(summary_of_rows <<< "$rows")
    [ "$status" -eq 0 ] || FLOW_SUMMARY="the solver stopped with status $status | $FLOW_SUMMARY"
    echo "   => $FLOW_SUMMARY"
    [ "$status" -eq 0 ] || failure_in "$folder/out.txt"
    [ "$keep" = keep ] || rm -f "$folder"/output_*/checkpoint.cfdc "$folder"/output_*/start_up/checkpoint.cfdc
    return "$status"
}

# Prints the number of steps of the size $1 that make the time $2.
steps_in() {
    awk -v size="$1" -v time="$2" 'BEGIN { printf "%d", time / size + 0.5 }'
}

SUMMARIES=()

# Adds a line with the label $1 and the summary of the last run of flow to SUMMARIES.
add_summary() {
    SUMMARIES+=("$(printf '%-64s %s' "$1" "$FLOW_SUMMARY")")
}

# Succeeds when the last run of flow stayed finite to its end.
flow_stayed_finite() {
    case $FLOW_SUMMARY in
        "finite through"*", no NaN"*) return 0 ;;
    esac
    return 1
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
