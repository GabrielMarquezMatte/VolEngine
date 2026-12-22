#!/usr/bin/env bash
# Runs every fuzz target of a clang-fuzz build in parallel: run_fuzzers.sh <build folder> <output folder> <seconds>.
# Each one starts from its saved inputs in tests/fuzz/corpus. A target that fails prints its log and leaves its input
# in the output folder, whole and minimized (.min). Exits 1 when a target fails or runs nothing.
set -uo pipefail

shopt -s nullglob
targets=("${1:-}"/volengine_fuzz_*)
if [ "$#" -ne 3 ] || [ "${#targets[@]}" -eq 0 ] || ! [[ "$3" =~ ^[1-9][0-9]*$ ]]; then
    echo "usage: $0 <build folder> <output folder> <seconds>" >&2
    exit 2
fi
output=$2
seconds=$3
saved=$(dirname "$0")/../tests/fuzz/corpus

pids=()
for target in "${targets[@]}"; do
    name=${target##*volengine_fuzz_}
    mkdir -p "$output/corpus/$name"
    "$target" -max_total_time="$seconds" -max_len=1024 -len_control=0 -timeout=60 -print_final_stats=1 \
        -artifact_prefix="$output/$name-" "$output/corpus/$name" "$saved/$name" >"$output/$name.log" 2>&1 &
    pids+=("$!")
done

failed=0
for index in "${!targets[@]}"; do
    target=${targets[$index]}
    name=${target##*volengine_fuzz_}
    status=0
    wait "${pids[$index]}" || status=$?
    summary=$(grep -E '^Done [1-9][0-9]* runs' "$output/$name.log")
    if [ "$status" -eq 0 ] && [ -n "$summary" ]; then
        echo "$name: $summary"
        continue
    fi
    failed=1
    echo "$name: exit $status"
    tail -n 100 "$output/$name.log"
    for input in "$output/$name"-crash-*; do
        "$target" -minimize_crash=1 -max_total_time=60 -exact_artifact_path="$input.min" "$input" \
            >"$output/$name-minimize.log" 2>&1
    done
done
exit "$failed"
