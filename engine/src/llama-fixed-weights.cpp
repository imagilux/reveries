#include "llama-fixed-weights.h"

#include "llama-quant.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>
#include <vector>

ggml_type llama_fixed_weights::choose(llm_arch arch, const ggml_tensor * t) const {
    const bool from = t->type == GGML_TYPE_F32 || ggml_get_type_traits(t->type)->to_float != nullptr;
    if (type == GGML_TYPE_COUNT || !from || ggml_needs_scale(t->type) || ggml_n_dims(t) != 2 || !llama_quant_allowed(arch, t)) {
        return t->type;
    }
    // 8 bits for rows that do not fill the blocks of the K types,
    // and for short ones: only with 8 bits, those give a token the
    // same numbers beside others
    const int64_t n = t->ne[0];
    const ggml_type res = n >= 2048 && n % ggml_blck_size(type) == 0 ? type : GGML_TYPE_Q8_0;
    return n % ggml_blck_size(res) == 0 && ggml_row_size(res, n) < ggml_row_size(t->type, n) ? res : t->type;
}

void llama_fixed_weights::convert(ggml_type from, const void * src, ggml_type to, void * dst, int64_t n_rows, int64_t n_per_row) {
    const size_t size_src = ggml_row_size(from, n_per_row);
    const size_t size_dst = ggml_row_size(to,   n_per_row);
    const auto   to_float = ggml_get_type_traits(from)->to_float;
    ggml_quantize_init(to);

    constexpr int64_t n = 16; // rows at a time
    const size_t n_threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<float> values(from == GGML_TYPE_F32 ? 0 : n_threads*n*n_per_row);
    std::atomic<int64_t> next(0);
    const auto work = [&](size_t i_thread) {
        for (int64_t i; (i = next.fetch_add(n)) < n_rows; ) {
            const int64_t n_now = std::min(n, n_rows - i);
            const void *  row   = (const char *) src + i*size_src;
            if (from != GGML_TYPE_F32) {
                float * f = values.data() + i_thread*n*n_per_row;
                to_float(row, f, n_now*n_per_row);
                row = f;
            }
            ggml_quantize_chunk(to, (const float *) row, (char *) dst + i*size_dst, 0, n_now, n_per_row, nullptr);
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(n_threads - 1);
    try {
        while (threads.size() + 1 < n_threads) {
            threads.emplace_back(work, threads.size() + 1);
        }
    } catch (const std::exception &) {
        // no more threads: those that run do the rest
    }
    work(0);
    for (auto & t : threads) {
        t.join();
    }
}
