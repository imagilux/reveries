#pragma once

#include "common-context.cuh"

// gemm: prompt kernels of reveries for RDNA4

// from 9 tokens: F32 weights, or at most 8 rows of F32 or
// BF16 weights; false if not used
bool ggml_cuda_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
