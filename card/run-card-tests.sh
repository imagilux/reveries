#!/bin/sh
# Correctness of the delta net change on the card: run-card-tests.sh [ROCm0]
# One test at a time. Exit code 0: all passed.
cd "$(dirname "$0")/../build/bin" || exit 1
B=${1:-ROCm0}
LOGS=${LOGS:-$(mktemp -d)}
failed=0
check() { # name, environment, command
    name=$1; variant=$2; shift 2
    log="$LOGS/$(echo "$name-$variant" | tr ' =' '__').txt"
    if env "$variant" "$@" > "$log" 2>&1; then echo "ok      $variant  $name"; else echo "FAILED  $variant  $name  ($log)"; failed=1; fi
}
for v in GGML_GDN_N_STEP=0 GGML_GDN_JOINED=0 GGML_GDN_JOINED=1; do
    check "op against the CPU" $v ./test-backend-ops test -b "$B" -o GATED_DELTA_NET
    # an unsupported op counts as passed, but would run on the CPU in the model
    if ! sed 's/\x1b\[[0-9;]*m//g' "$LOGS/op_against_the_CPU-$(echo $v | tr = _).txt" | grep 'head_count=24,head_size=64' | grep 'key_size=128' > "$LOGS/native.txt" \
        || grep -q 'not supported' "$LOGS/native.txt"; then echo "FAILED  $v  128x64 is not supported on $B"; failed=1; fi
    check "bit comparisons" $v ./gdn-check "$B"
    grep -E 'DIFFERENT|comparisons|NOT SUPPORTED' "$LOGS/bit_comparisons-$(echo $v | tr = _).txt" | tail -n 12 | sed 's/^/        /'
    check "model reveries" $v ./test-llama-archs -a nemochonk --io-engine reveries -v 5
    check "model genesis"  $v ./test-llama-archs -a nemochonk --io-engine genesis -v 5
done
check "other delta net models" GGML_GDN_JOINED=1 ./test-llama-archs -a qwen35
[ $failed = 0 ] && echo "all passed" || echo "some FAILED, logs in $LOGS"
exit $failed
