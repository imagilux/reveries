#pragma once

// fixed-weights: the matrices that every token needs get fewer
// bits than in the file, while the model is loaded

#include "llama-arch.h"

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>

struct llama_fixed_weights {
    ggml_type type = GGML_TYPE_COUNT; // COUNT: as in the file

    // what got another type
    int32_t n_tensors  = 0;
    size_t  bytes      = 0;
    size_t  bytes_file = 0;
    double  seconds    = 0.0;
    std::unordered_map<const ggml_tensor *, ggml_type> from; // their types in the file

    // the type that a matrix of the file gets on a GPU
    ggml_type choose(llm_arch arch, const ggml_tensor * t) const;

    // rows of one type into rows of another one
    static void convert(ggml_type from, const void * src, ggml_type to, void * dst, int64_t n_rows, int64_t n_per_row);
};
