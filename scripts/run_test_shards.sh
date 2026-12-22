#!/usr/bin/env bash
# Runs a GoogleTest binary as N parallel shards: run_test_shards.sh <binary> <shards>.
# Prints the whole log of a shard that fails and the summary of the others; exits 1 when any shard fails.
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
for ((shard = 0; shard < shards; ++shard)); do
    status=0
    wait "${pids[$shard]}" || status=$?
    if [ "$status" -ne 0 ]; then
        failed=1
        echo "shard $shard: exit $status"
        cat "$logs/$shard"
        continue
    fi
    echo "shard $shard: $(grep -E '^\[  PASSED  \]' "$logs/$shard")"
done
exit "$failed"
