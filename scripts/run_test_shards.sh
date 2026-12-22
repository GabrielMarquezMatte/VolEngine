#!/usr/bin/env bash
# Runs a GoogleTest binary as N parallel shards: run_test_shards.sh <binary> <shards>.
# Prints the whole log of a shard that fails and the summary of the others. Exits 1 when a shard fails or ends without
# its summary, or when no test ran at all.
set -uo pipefail

if [ "$#" -ne 2 ] || [ ! -x "$1" ] || ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then
    echo "usage: $0 <test binary> <shards>" >&2
    exit 2
fi
binary=$1
shards=$2
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT

pids=()
for ((shard = 0; shard < shards; ++shard)); do
    GTEST_TOTAL_SHARDS=$shards GTEST_SHARD_INDEX=$shard "$binary" --gtest_brief=1 >"$logs/$shard" 2>&1 &
    pids+=("$!")
done

failed=0
total=0
for ((shard = 0; shard < shards; ++shard)); do
    status=0
    wait "${pids[$shard]}" || status=$?
    passed=$(sed -nE 's/^\[  PASSED  \] ([0-9]+) tests?\..*/\1/p' "$logs/$shard")
    if [ "$status" -ne 0 ] || [ -z "$passed" ]; then
        failed=1
        echo "shard $shard: exit $status"
        cat "$logs/$shard"
        continue
    fi
    echo "shard $shard: $passed passed"
    total=$((total + passed))
done
if [ "$total" -eq 0 ]; then
    echo "no test passed"
    failed=1
fi
exit "$failed"
