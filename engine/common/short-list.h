#pragma once

// The first sampler that acts, top-k or min-p, removes nearly
// all words. The list of candidates can start without them: the
// choice stays the same, without passes over the vocabulary

#include "common.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <functional>
#include <vector>

struct common_short_list {
    int   top_k = 0;    // 0: not used
    float min_p = 0.0f; // the same
};

// nothing set: the first sampler that acts needs all words
static inline common_short_list common_short_list_init(const common_params_sampling & params, bool has_bias) {
    common_short_list res;
    if (!params.short_list || has_bias || params.mirostat != 0) {
        return res;
    }
    for (common_sampler_type type : params.samplers) {
        bool acts = true;
        switch (type) {
            case COMMON_SAMPLER_TYPE_PENALTIES:
                acts = params.penalty_last_n != 0 && (params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f);
                break;
            case COMMON_SAMPLER_TYPE_DRY:
                acts = params.dry_multiplier != 0.0f;
                break;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                acts = params.top_n_sigma > 0.0f;
                break;
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
                acts = params.typ_p < 1.0f;
                break;
            case COMMON_SAMPLER_TYPE_TOP_P:
                acts = params.top_p < 1.0f;
                break;
            case COMMON_SAMPLER_TYPE_TOP_K:
                acts = params.top_k > 0;
                res.top_k = std::max(params.top_k, 0);
                break;
            case COMMON_SAMPLER_TYPE_MIN_P:
                acts = params.min_p > 0.0f;
                res.min_p = acts && params.min_p < 1.0f && params.min_keep <= 1 ? params.min_p : 0.0f;
                break;
            default:
                break;
        }
        if (acts) {
            break;
        }
    }
    return res;
}

// false: the list has to start with all words
static inline bool common_short_list_fill(const common_short_list & cut, const float * logits, const int n, std::vector<llama_token_data> & res) {
    constexpr int N = 32; // the compiler makes vectors of it
    // each is the best of 32 words: the k best of them are k words
    std::vector<float> top((n/(N*N) + 1)*N, -FLT_MAX);
    for (int i = 0; i < n; i += N) {
        float * t = top.data() + i/(N*N)*N;
        const float * x = logits + i;
        if (i + N <= n) {
            for (int k = 0; k < N; ++k) {
                t[k] = t[k] < x[k] ? x[k] : t[k];
            }
        } else {
            for (int k = 0; k < n - i; ++k) {
                t[k] = std::max(t[k], x[k]);
            }
        }
    }
    float min = 0.0f;
    if (cut.top_k > 0) {
        if (cut.top_k >= (int) top.size()/2) {
            return false;
        }
        std::nth_element(top.begin(), top.begin() + cut.top_k, top.end(), std::greater<float>());
        min = top[cut.top_k];
        if (min == -FLT_MAX) {
            return false;
        }
    } else {
        min = *std::max_element(top.begin(), top.end()) + logf(cut.min_p);
    }

    res.clear();
    for (int i = 0; i < n; i += N) {
        const int m = std::min(N, n - i);
        int any = 0;
        for (int k = 0; k < m; ++k) {
            any |= logits[i + k] >= min;
        }
        for (int k = 0; any != 0 && k < m; ++k) {
            if (logits[i + k] >= min) {
                res.push_back({ i + k, logits[i + k], 0.0f });
            }
        }
    }
    if (cut.top_k > 0) {
        std::partial_sort(res.begin(), res.begin() + cut.top_k + 1, res.end(), [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        });
        for (int i = 0; i < cut.top_k; ++i) {
            if (res[i].logit == res[i + 1].logit) {
                return false; // their order depends on the whole list
            }
        }
        res.resize(cut.top_k);
    }
    return !res.empty();
}
