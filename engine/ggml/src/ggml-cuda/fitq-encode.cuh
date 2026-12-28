#pragma once

#include "fitq.cuh"

// for the quantization manager (tools/fitq). A tile: 256 weights
// in units of the scale of their row

// F32 [256, tiles] -> the words of a code, I32 [words, tiles]
// params: code, states of the search
bool ggml_cuda_fitq_encode_supported(const ggml_tensor * op);
void ggml_cuda_fitq_encode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// and back. params: code
bool ggml_cuda_fitq_decode_supported(const ggml_tensor * op);
void ggml_cuda_fitq_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
