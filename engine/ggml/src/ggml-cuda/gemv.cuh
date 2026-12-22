#pragma once

#include "common-context.cuh"
#include "mm.cuh"

// gemv: decode kernels of reveries for RDNA4

// F32 weights, one or two tokens; false if not used
bool ggml_cuda_gemv_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);
