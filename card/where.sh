#!/bin/sh
# Where does the delta net of the real model run? card/where.sh MODEL_DIR MODEL.gguf [IMAGE]
# Every line must name the graphics card (ROCm0), none the CPU.
[ $# -ge 2 ] || { sed -n '2,3p' "$0"; exit 1; }
MODELS=$(cd "$1" && pwd)
TEXT=$(mktemp -d)
i=0; while [ $i -lt 400 ]; do echo "The quick brown fox number $i jumps over the lazy dog."; i=$((i + 1)); done > "$TEXT/text.txt"
chmod -R a+rX "$TEXT"
docker run --rm --device /dev/kfd --device /dev/dri --ulimit memlock=-1 -e "HIP_VISIBLE_DEVICES=${GPU:-0}" -e GGML_SCHED_DEBUG=2 \
    -v "$MODELS:/models:ro" -v "$TEXT:/out" --entrypoint /app/llama-perplexity "${3:-reveries:delta-net}" \
    -m "/models/$2" -f /out/text.txt --io-engine reveries --ctx-size 512 -b 512 -ub 512 --chunks 1 -lv 5 > "$TEXT/log.txt" 2>&1
# the log cuts the name of the operation to 10 characters
grep -a 'node #' "$TEXT/log.txt" | grep -a '(GATED_DELT)' | sed 's/^[^[]*\[ *\([^] ]*\) *\].*/\1/' | sort | uniq -c > "$TEXT/where.txt"
cat "$TEXT/where.txt"
[ -s "$TEXT/where.txt" ] || { echo "no delta net found, log: $TEXT/log.txt"; exit 1; }
if grep -qE 'CPU|BLAS' "$TEXT/where.txt"; then echo "FAILED: the delta net runs on the CPU"; exit 1; fi
echo "ok"
rm -rf "$TEXT"
