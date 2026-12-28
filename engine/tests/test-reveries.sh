#!/bin/sh
# all tests of the engine: docker compose run --rm --build test
# JOBS parts at a time, the logs of failed parts are shown
cd "$(dirname "$0")/../build/bin" || exit 1
LOGS=$(mktemp -d)
export LOGS
ours="--dev-params reveries,gemv,gemm,fuse,replay"
{
    echo "llama-archs-genesis   test-llama-archs --io-engine genesis"
    echo "llama-archs-reveries  test-llama-archs --io-engine reveries"
    echo "mul-mat-id-q2-to-q4   test-backend-ops test -b ROCm0 $ours -o MUL_MAT_ID -p type_a=q[2-4]"
    echo "mul-mat-id-q5-to-q8   test-backend-ops test -b ROCm0 $ours -o MUL_MAT_ID -p type_a=q[5-8]"
    echo "mul-mat-id-others     test-backend-ops test -b ROCm0 $ours -o MUL_MAT_ID -p type_a=[^q]"
    echo "mul-mat               test-backend-ops test -b ROCm0 $ours -o MUL_MAT,MUL_MAT_FUSION,MUL_MAT_ID_FUSION,SOFTCAP_RELU_SQR"
    echo "attention             test-backend-ops test -b ROCm0 $ours -o FLASH_ATTN_EXT"
    echo "copy-ops              test-backend-ops test -b ROCm0 $ours -o CPY,DUP,CONT,CONCAT,SET,ACC,REPEAT,PAD,ROLL,SSM_CONV,TOP_K,LIGHTNING_INDEXER,GET_ROWS,SET_ROWS"
    for i in 1 2 3 4; do
        echo "gpu-options-$i  test-gpu-options $i/4"
        echo "kv-paging-$i    test-kv-paging $i/4"
    done
    for t in io-engine kv-tier draft-vocab draft-control moe-cache-ops backend-sched fitq; do
        echo "$t test-$t"
    done
} | xargs -P "${JOBS:-4}" -L 1 sh -c '
    if "./$1" $(shift; echo "$@") > "$LOGS/$0" 2>&1; then
        echo "ok      $0"
    else
        echo "FAILED  $0"
        echo "$0" >> "$LOGS/failed"
    fi'
[ ! -f "$LOGS/failed" ] && echo "all tests passed" && exit 0
while read -r name; do
    echo "== $name"
    grep -m 1 "using seed" "$LOGS/$name"
    grep "FAIL" "$LOGS/$name" | head -n 30
    tail -n 10 "$LOGS/$name"
done < "$LOGS/failed"
exit 1
