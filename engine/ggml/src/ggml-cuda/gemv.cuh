#pragma once

#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "mm.cuh"

// gemv: decode kernels of reveries for RDNA4

// a pass of up to so many tokens gives each the numbers it gets
// alone, so a draft changes no answer. Not for all types and
// sizes: see the table in tests/test-gpu-options.cpp
#define GGML_CUDA_GEMV_TOKENS 16

// the groups of a launch. If they just fill all wave slots, an
// RDNA4 GPU stalls for up to 10 us: then the launch is flat
// (only x), with some empty groups at its end. More than two
// tokens come in pairs (z), next to each other: the pairs share
// the rows in the cache
struct ggml_cuda_gemv_groups {
    uint3    inner;  // to divide by the size of the inner loop
    uint32_t outer;  // size of the outer one, 0 = not flat
    uint32_t tokens; // 0 = x is the inner loop, else z
};

ggml_cuda_gemv_groups ggml_cuda_gemv_pad(ggml_cuda_tuned & tuned, dim3 & groups, int waves, int tokens = 0);

// this block among the groups, false for an empty one
static __device__ __forceinline__ bool ggml_cuda_gemv_group(const ggml_cuda_gemv_groups & groups, uint3 & group) {
    group = { blockIdx.x, blockIdx.y, blockIdx.z };
    if (groups.outer == 0) {
        return true;
    }
    const uint32_t i = fastdiv(blockIdx.x, groups.inner);
    const uint32_t j = blockIdx.x - i*groups.inner.z;
    group.x = groups.tokens ? i : j;
    group.y = groups.tokens ? 0 : i;
    group.z = groups.tokens ? j : 0;
    return i < groups.outer;
}

// the last token of an odd number is its own partner
static __device__ __forceinline__ bool ggml_cuda_gemv_single(const ggml_cuda_gemv_groups & groups, const uint3 & group) {
    return 2*group.z + 1 == groups.tokens;
}

// F32 weights, up to GGML_CUDA_GEMV_TOKENS; false if not used
bool ggml_cuda_gemv_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);
