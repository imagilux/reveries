#!/bin/sh
# Time of the delta net op in microseconds: gdn-bench.sh [ROCm0] [rounds]
# "padded" is what Nano uses without the patch, "native" its real shape. Nano before: padded + today. After: native + skip or joined.
cd "$(dirname "$0")/../build/bin" || exit 1
B=${1:-ROCm0}
ROUNDS=${2:-3}
OUT=$(mktemp)
tail="n_seqs=1,v_repeat=1,permuted=0,kda=0,correlated=0,padded_v=0,padded_q=0,permuted_k=0,g_min=-0.125000"
names=""
for t in 3 6 1536 6144; do
    names="$names,GATED_DELTA_NET(type=f32,head_count=24,head_size=64,n_seq_tokens=$t,$tail,key_size=128,n_step=3)"
    names="$names,GATED_DELTA_NET(type=f32,head_count=24,head_size=128,n_seq_tokens=$t,$tail,n_step=3,live_v=64)"
done
names="$names,GATED_DELTA_NET(head_count=24,head_size=64,n_seq_tokens=6,n_seqs=1,v_repeat=1,kda=0,n_pend=6,keep=1,key_size=128,n_step=3,n_rep_0=6)"
names="$names,GATED_DELTA_NET(head_count=24,head_size=128,n_seq_tokens=6,n_seqs=1,v_repeat=1,kda=0,n_pend=6,keep=1,n_step=3,n_rep_0=6,live_v=64)"
r=0
while [ "$r" -lt "$ROUNDS" ]; do
    for v in today:GGML_GDN_N_STEP=0 skip:GGML_GDN_JOINED=0 joined:GGML_GDN_JOINED=1; do
        env "${v#*:}" ./test-backend-ops perf -b "$B" -o "${names#,}" 2>/dev/null | grep 'us/run' | sed "s/^/${v%%:*} /" >> "$OUT"
    done
    r=$((r + 1))
done
awk '
{
    variant = $1
    match($0, /head_size=[0-9]+/);    shape  = substr($0, RSTART + 10, RLENGTH - 10) == 64 ? "native 128x64" : "padded 128x128"
    match($0, /n_seq_tokens=[0-9]+/); tokens = substr($0, RSTART + 13, RLENGTH - 13)/3
    if ($0 ~ /n_pend=/) tokens = "2 replayed + 2"
    match($0, /[0-9.]+ us\/run/);     time   = substr($0, RSTART, RLENGTH - 7) + 0
    key = shape "|" tokens
    if (!(key in seen)) { seen[key] = 1; order[++n] = key }
    c = ++count[key, variant]
    for (i = c; i > 1 && value[key, variant, i - 1] > time; i--) value[key, variant, i] = value[key, variant, i - 1]
    value[key, variant, i] = time
}
function show(key, variant,   c) {
    c = count[key, variant]
    if (!c) return "-"
    return sprintf("%.2f (%.2f to %.2f)", value[key, variant, int((c + 1)/2)], value[key, variant, 1], value[key, variant, c])
}
END {
    print "| state | tokens | today | skip | joined |"
    print "|---|---|---|---|---|"
    for (i = 1; i <= n; i++) {
        split(order[i], p, "|")
        print "| " p[1] " | " p[2] " | " show(order[i], "today") " | " show(order[i], "skip") " | " show(order[i], "joined") " |"
    }
    if (n != 10) { print "expected 10 rows, got " n; exit 1 }
}' "$OUT"
