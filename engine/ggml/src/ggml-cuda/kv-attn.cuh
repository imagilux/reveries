#pragma once

#include "common-context.cuh"

// attention of a few tokens over a KV cache in 8, 5 or 4 bits,
// a decode kernel of reveries (gemv); false if not used
bool ggml_cuda_kv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
