#!/usr/bin/env bash
# Finds and runs the unit tests of a source file or folder. Tests/ mirrors src/, so the tests of
# src/deviceArrays/defFiles/Vec.cu are Tests/deviceArrays/VecTest.cpp. See Tests/README.md.
#
# Usage, from anywhere:  bash Tests/run_tests_for.sh [options] PATH...
#
# PATH is a source file or folder under src/ (src/deviceArrays/defFiles/Vec.cu, deviceArrays/Vec, src/ODE) or a
# test file or folder under Tests/ (Tests/deviceArrays/VecTest.cpp, Tests/ODE).
#
# Options:
#   --list            print the test files and how many tests each has; build and run nothing
#   --untested        print the source files that have no test file named for them; build and run nothing
#   --users           for a source file that has no test file named for it, run the tests that include its header
#   --no-build        run what is already built
#   --build-dir DIR   the CMake build folder (default: $BUILD_DIR, else cmake-build-debug)
#   --                what follows goes to run_unit_tests (--gtest_repeat=3, --gtest_shuffle, ...)
#
# The long output of a build or a run is easier to hand around in a file:
#   bash Tests/run_tests_for.sh src/ODE > ForClaud.txt 2>&1

set -u -o pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD=${BUILD_DIR:-cmake-build-debug}
LIST_ONLY=0
UNTESTED=0
USERS=0
BUILD_FIRST=1
PATHS=()
PASSTHROUGH=()

# One gtest macro with its suite and its name, at the start of a line.
TEST_MACRO='^[[:space:]]*(TYPED_)?TEST(_F|_P)?[[:space:]]*\([[:space:]]*[A-Za-z0-9_]+[[:space:]]*,[[:space:]]*[A-Za-z0-9_]+'

# Prints a message to standard error and ends the script with status 2.
die() {
    echo "run_tests_for.sh: $*" >&2
    exit 2
}

# Prints the comment block at the top of this file, which is the manual.
usage() {
    sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed -E 's/^# ?//'
}

# Reads the command line into LIST_ONLY, UNTESTED, USERS, BUILD_FIRST, BUILD, PATHS and PASSTHROUGH.
parse_arguments() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --list) LIST_ONLY=1 ;;
            --untested) UNTESTED=1 ;;
            --users) USERS=1 ;;
            --no-build) BUILD_FIRST=0 ;;
            --build-dir) [ $# -ge 2 ] || die "--build-dir needs a folder"; BUILD=$2; shift ;;
            -h|--help) usage; exit 0 ;;
            --) shift; PASSTHROUGH=("$@"); return ;;
            -*) die "unknown option $1 (see --help)" ;;
            *) PATHS+=("$1") ;;
        esac
        shift
    done
}

# Prints a path relative to the project, without a leading ./ or a trailing /.
relative() {
    local path=${1#"$ROOT"/}
    path=${path#./}
    printf '%s\n' "${path%/}"
}

# Prints the stem of a source path: src/deviceArrays/defFiles/sparse/SparseCSR.cpp becomes deviceArrays/sparse/SparseCSR.
source_stem() {
    local path=${1#src/}
    printf '%s\n' "${path%.*}" | sed -E 's#(^|/)(headers|defFiles)/#\1#g'
}

# Prints the test files in folder $1 (relative to Tests/) that are named for stem $2: the stem with a capital first letter, an
# optional aspect that starts with a capital letter, then Test. For the stem Mat that is MatTest.cpp and MatGramSchmidtTest.cu,
# not MatrixTest.cpp; for main.cu it is MainGoldenPathsTest.cpp.
named_tests() {
    local file name pattern="^${2^}([A-Z][A-Za-z0-9]*)?Test\\.(cpp|cu)$"
    for file in "$ROOT/Tests/$1"/*; do
        name=$(basename "$file")
        [ -f "$file" ] && [[ $name =~ $pattern ]] && printf '%s\n' "$file"
    done
}

# Prints the .cpp and .cu files under a path of Tests/, leaving out the benchmarks, which are built as run_benchmarks.
test_files_under() {
    find "$ROOT/$1" -type f \( -name '*.cpp' -o -name '*.cu' \) | grep -v '/Tests/benchmarks/' | sort
}

# Prints the test files that include the header of the stem $1 (Vec.h, Vec.hpp or Vec.cuh).
test_files_including() {
    grep -rlE "#[[:space:]]*include[[:space:]]*[\"<]([^\">]*/)?$(basename "$1")\\.(h|hpp|cuh)[\">]" \
        --include='*.cpp' --include='*.cu' "$ROOT/Tests" | grep -v '/Tests/benchmarks/' | sort
}

# Prints the test files of one PATH argument, one per line, and nothing when there are none.
tests_of() {
    local path stem
    path=$(relative "$1")
    case "$path" in
        Tests|Tests/*) [ -e "$ROOT/$path" ] && test_files_under "$path" ;;
        *)
            stem=$(source_stem "$path")
            if [ -d "$ROOT/Tests/$stem" ]; then test_files_under "Tests/$stem"
            else named_tests "$(dirname "$stem")" "$(basename "$stem")"
            fi ;;
    esac
}

# Tells that no test file is named for a source, and which test files include its header.
explain_missing() {
    local stem users
    case "$(relative "$1")" in
        Tests/benchmarks*) echo "$1 holds benchmarks, which are built as run_benchmarks and are not run by this script." >&2; return ;;
        Tests|Tests/*) echo "There are no test files under $1." >&2; return ;;
    esac
    stem=$(source_stem "$(relative "$1")")
    echo "No test file is named for $1 (it would be Tests/$(dirname "$stem")/$(basename "$stem")Test.cpp)." >&2
    users=$(test_files_including "$stem")
    [ -z "$users" ] && return
    echo "These test files include its header; run them with --users, or name one of them:" >&2
    relative_lines <<< "$users" | sed 's/^/    /' >&2
}

# Turns the paths on standard input into paths relative to the project.
relative_lines() {
    sed "s#^$ROOT/##"
}

# Prints every test file of the PATH arguments once; returns 3 when an argument has none.
collect_test_files() {
    local path found all="" status=0
    for path in "${PATHS[@]}"; do
        found=$(tests_of "$path")
        if [ -z "$found" ] && [ "$USERS" -eq 1 ]; then found=$(test_files_including "$(source_stem "$(relative "$path")")"); fi
        if [ -z "$found" ]; then explain_missing "$path"; status=3; else all+="$found"$'\n'; fi
    done
    printf '%s' "$all" | sort -u
    return $status
}

# Prints the gtest names that a test file defines, one filter pattern each: Suite.Name, Suite/*.Name for typed tests and
# */Suite.Name/* for value-parameterized ones.
patterns_of() {
    grep -hoE "$TEST_MACRO" "$@" |
        sed -E 's/^[[:space:]]*([A-Z_]+)[[:space:]]*\([[:space:]]*([A-Za-z0-9_]+)[[:space:]]*,[[:space:]]*([A-Za-z0-9_]+)/\1 \2 \3/' |
        awk '$1 == "TEST" || $1 == "TEST_F" { print $2 "." $3 }
             $1 == "TEST_P"                 { print "*/" $2 "." $3 "/*" }
             $1 == "TYPED_TEST"             { print $2 "/*." $3 }
             $1 == "TYPED_TEST_P"           { print "*/" $2 "/*." $3 }'
}

# Prints each test file with the number of tests it defines.
list_files() {
    local file
    for file in "$@"; do
        printf '%5d  %s\n' "$(patterns_of "$file" | grep -c .)" "$(relative "$file")"
    done
}

# Prints the stems of every source file, one per line.
source_stems() {
    find "$ROOT/src" -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cuh' -o -name '*.cu' -o -name '*.cpp' \) -printf '%P\n' |
        sed -E 's/\.[^./]+$//; s#(^|/)(headers|defFiles)/#\1#g' | sort -u
}

# Prints the source stems that have no test file named for them. Only the names are compared, so a source that is
# tested inside the test file of a related source shows up here too.
list_untested() {
    local stem
    echo "Source files with no test file named for them (by name only):"
    while IFS= read -r stem; do
        [ -z "$(named_tests "$(dirname "$stem")" "$(basename "$stem")")" ] && echo "    $stem"
    done < <(source_stems)
}

# Builds run_unit_tests unless --no-build was given.
build_tests() {
    [ "$BUILD_FIRST" -eq 1 ] || return 0
    echo "Building run_unit_tests in $BUILD"
    cmake --build "$BUILD" --target run_unit_tests -j "$(nproc)" || die "the build failed"
}

# Prints the path of the run_unit_tests executable in the build folder.
test_binary() {
    local exe="$BUILD/run_unit_tests"
    [ -x "$exe" ] || exe=$(find "$BUILD" -maxdepth 2 -type f -name run_unit_tests -perm -u+x 2> /dev/null | head -n 1)
    [ -n "$exe" ] || die "run_unit_tests is not in $BUILD; build it first or pass --build-dir"
    printf '%s\n' "$exe"
}

# Runs run_unit_tests on the gtest filter $1, from the build folder, which is where ctest runs the tests.
run_filter() {
    local exe
    exe=$(test_binary) || exit 2
    echo "Running $(tr ':' '\n' <<< "$1" | grep -c .) tests with $exe"
    (cd "$BUILD" && "$exe" --gtest_filter="$1" ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"})
}

# Makes BUILD an absolute path, relative to the project when it is not one already.
absolute_build() {
    case "$BUILD" in
        /*) ;;
        *) BUILD="$ROOT/$BUILD" ;;
    esac
}

main() {
    parse_arguments "$@"
    absolute_build
    if [ "$UNTESTED" -eq 1 ]; then list_untested; return 0; fi
    [ ${#PATHS[@]} -gt 0 ] || { usage; return 2; }
    local files filter status=0
    files=$(collect_test_files) || status=$?
    [ -n "$files" ] || return "$status"
    mapfile -t file_array <<< "$files"
    list_files "${file_array[@]}"
    filter=$(patterns_of "${file_array[@]}" | paste -sd:)
    [ -n "$filter" ] || die "the test files have no TEST macros"
    [ "$LIST_ONLY" -eq 1 ] && return "$status"
    build_tests
    run_filter "$filter" || status=$?
    return "$status"
}

main "$@"
