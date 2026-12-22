#pragma once

#include "common-context.cuh"

// gemm: prompt kernels of reveries for RDNA4

// F32 weights, many tokens; false if not used
bool ggml_cuda_gemm_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
