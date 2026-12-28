#pragma once

#include "common-context.cuh"

// attention of a few tokens over a KV cache in 16 to 4 bits,
// a decode kernel of reveries (gemv); false if not used
bool ggml_cuda_kv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// all rows in 8 bits in RAM, and on the GPU K in 5 and V in 4.
// With few tokens these are used, and the rows that matter most
// are read again from RAM
bool ggml_cuda_kv_store8_supported(const ggml_tensor * op);
void ggml_cuda_kv_store8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_kv_recall_supported(const ggml_tensor * op);
void ggml_cuda_kv_recall(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
