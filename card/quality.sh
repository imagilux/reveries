#!/bin/sh
# Does the delta net change make Nano's predictions worse?
#   card/quality.sh MODEL_DIR MODEL.gguf TEXT.txt WORK_DIR
#   card/quality.sh --report WORK_DIR    prints the table of finished runs again
# TEXT.txt: text that the model did not write, at least CHUNKS x 4096 tokens. WORK_DIR: about 1 GB per chunk, not in RAM.
# Rule, fixed before the first run: a version passes if the whole 95% interval of "loss" is below 0.005 nats per token.
# "loss" is against a repeated run of the old build, because the tool rounds the stored scores and shows about 0.0015 even
# for identical results.
set -e
report() {
echo
echo "| version | loss, nats per token | 95% interval | KL divergence | same best word | verdict |"
echo "|---|---|---|---|---|---|"
for name in noise native skip joined; do
    awk -v name=$name '
    # rows of the table: chunk, PPL, +-, error, ln(PPL/PPL(base)), all as means over the chunks so far
    $1 ~ /^[0-9]+$/ && $3 == "±" { if (FNR == NR) a[$1] = $5; else b[$1] = $5; if ($1 > n) n = $1 }
    FNR != NR && /^Mean +KLD/  { kl = $3 }
    FNR != NR && /^Same top p/ { same = $4 }
    END {
        if (n < 4) { print "| " name " | too few chunks |"; exit 1 }
        for (i = 1; i <= n; i++) {
            if (!(i in a) || !(i in b)) { print "| " name " | chunk " i " is missing |"; exit 1 }
            d = i*(b[i] - a[i]) - (i - 1)*(i > 1 ? b[i - 1] - a[i - 1] : 0)
            sum += d; sum2 += d*d
        }
        m = sum/n
        v = (sum2 - n*m*m)/(n - 1)
        # Student t, 97.5%, close enough from 3 degrees of freedom on
        f = n - 1
        t = 1.96 + 2.37/f + 2.82/(f*f) + 2.56/(f*f*f) + 3.0/(f*f*f*f)
        e = t*sqrt((v > 0 ? v : 0)/n)
        verdict = "UNCLEAR"
        if (m + e < 0.005) verdict = "passes"
        if (m - e > 0.005) verdict = "WORSE"
        printf "| %s | %.5f | %.5f to %.5f | %s | %s%% | %s |\n", name, m, m - e, m + e, kl, same, verdict
    }' control.log $name.log
done
echo
echo "noise: the old build with 512 instead of 2048 tokens at a time. It shows how much harmless rounding changes."
}
if [ "$1" = --report ] && [ $# = 2 ]; then cd "$2"; report; exit; fi
[ $# = 4 ] || { sed -n '2,9p' "$0"; exit 1; }
MODELS=$(cd "$1" && pwd); MODEL=$2; mkdir -p "$4"; WORK=$(cd "$4" && pwd); cp "$3" "$WORK/text.txt"
BEFORE=${BEFORE:-reveries:before}; AFTER=${AFTER:-reveries:delta-net}; CHUNKS=${CHUNKS:-16}

score() { # name, image, environment, ubatch, more options
    name=$1; image=$2; variant=$3; ub=$4; shift 4
    echo "running: $name"
    docker run --rm --device /dev/kfd --device /dev/dri --ulimit memlock=-1 -e "HIP_VISIBLE_DEVICES=${GPU:-0}" -e "$variant" \
        -v "$MODELS:/models:ro" -v "$WORK:/out" --entrypoint /app/llama-perplexity "$image" \
        -m "/models/$MODEL" -f /out/text.txt --io-engine reveries --ctx-size 4096 --chunks "$CHUNKS" -b 2048 -ub "$ub" "$@" \
        > "$WORK/$name.log" 2>&1 || { tail -n 20 "$WORK/$name.log"; exit 1; }
}
compare() { score "$@" --kl-divergence-base /out/base.kld --kl-divergence; }

score   base    "$BEFORE" GGML_GDN_N_STEP=0 2048 --save-all-logits /out/base.kld
compare control "$BEFORE" GGML_GDN_N_STEP=0 2048
compare noise   "$BEFORE" GGML_GDN_N_STEP=0 512
compare native  "$AFTER"  GGML_GDN_N_STEP=0 2048
compare skip    "$AFTER"  GGML_GDN_JOINED=0 2048
compare joined  "$AFTER"  GGML_GDN_JOINED=1 2048
rm -f "$WORK/base.kld"

cd "$WORK"
report
