#pragma once

#include "common-context.cuh"

// llama.cpp's attention of prompts with sums in 32 bits, on
// RDNA4 a part of gemm; false if not used
bool ggml_cuda_fattn_exact(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int ncols2);
