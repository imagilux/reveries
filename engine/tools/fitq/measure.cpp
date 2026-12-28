#include "measure.h"

#include "common.h"
#include "moments.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <numeric>

fitq_measure::fitq_measure(llama_context * ctx, std::vector<std::vector<llama_token>> texts, int stride) :
    ctx(ctx), texts(std::move(texts)), stride(stride), n_vocab(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)))) {}

// log of the sum of exp(x)
static double log_sum(const float * x, int n) {
    const float top = *std::max_element(x, x + n);
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += std::exp(x[i] - top);
    }
    return top + std::log(sum);
}

bool fitq_measure::run(bool ref, std::vector<float> & kl, int64_t & n_same) {
    if (ref) {
        top.clear();
        log_p.clear();
    }
    const size_t n_batch = llama_n_batch(ctx);
    std::atomic<int64_t> same = 0;
    std::atomic<bool>    bad  = false;
    size_t n_done = 0;
    for (const auto & text : texts) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t i0 = 0; i0 < text.size(); i0 += n_batch) {
            const size_t end = std::min(text.size(), i0 + n_batch);
            common_batch batch(ctx);
            std::vector<int> at;
            for (size_t i = i0; i < end; i++) {
                const bool counts = i%stride == (size_t) stride - 1;
                batch.add(text[i], (llama_pos) i, 0, counts);
                if (counts) {
                    at.push_back((int) (i - i0));
                }
            }
            if (pause) {
                pause();
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                return false;
            }
            std::vector<const float *> logits;
            for (int i : at) {
                logits.push_back(llama_get_logits_ith(ctx, i));
            }
            const size_t n_end = n_done + at.size();
            if (ref) {
                top.resize(n_end*N_TOP);
                log_p.resize(n_end*N_TOP);
            } else if (top.size() < n_end*N_TOP) {
                return false;
            }
            kl.resize(n_end);
            fitq_parallel(at.size(), [&](int64_t a, int64_t b) {
                std::vector<int32_t> order;
                for (int64_t j = a; j < b; j++) {
                    const float * x   = logits[j];
                    const double  z   = log_sum(x, n_vocab);
                    int32_t *     ids = &top  [(n_done + j)*N_TOP];
                    float *       lp  = &log_p[(n_done + j)*N_TOP];
                    if (!std::isfinite(z)) {
                        bad = true;
                        continue;
                    }
                    if (ref) {
                        order.resize(n_vocab);
                        std::iota(order.begin(), order.end(), 0);
                        const auto better = [&](int32_t u, int32_t v) { return x[u] > x[v] || (x[u] == x[v] && u < v); };
                        std::partial_sort(order.begin(), order.begin() + N_TOP, order.end(), better);
                        for (int k = 0; k < N_TOP; k++) {
                            ids[k] = order[k];
                            lp[k]  = (float) (x[order[k]] - z);
                        }
                        continue;
                    }
                    double sum = 0.0;
                    double p   = 0.0;
                    double q   = 0.0;
                    for (int k = 0; k < N_TOP; k++) {
                        const double lq = x[ids[k]] - z;
                        const double pk = std::exp((double) lp[k]);
                        sum += pk*(lp[k] - lq);
                        p   += pk;
                        q   += std::exp(lq);
                    }
                    const double rp = std::max(1.0 - p, 1e-9);
                    const double rq = std::max(1.0 - q, 1e-9);
                    kl[n_done + j] = (float) std::max(0.0, sum + rp*std::log(rp/rq));
                    same += std::max_element(x, x + n_vocab) - x == ids[0];
                }
            });
            n_done = n_end;
            if (bad) {
                fprintf(stderr, "the model gives numbers that are not finite\n");
                return false;
            }
        }
    }
    n_same = same;
    return true;
}

bool fitq_measure::reference() {
    std::vector<float> kl;
    int64_t n_same = 0;
    return run(true, kl, n_same);
}

bool fitq_measure::compare(fitq_distance & res) {
    int64_t n_same = 0;
    if (!run(false, res.each, n_same) || res.each.size() < 2) {
        return false;
    }
    const double n = (double) res.each.size();
    double sum = 0.0;
    double sq  = 0.0;
    for (float x : res.each) {
        sum += x;
        sq  += (double) x*x;
    }
    res.kl    = sum/n;
    res.error = std::sqrt(std::max(0.0, sq/n - res.kl*res.kl)/(n - 1.0));
    res.same  = n_same/n;
    return true;
}
