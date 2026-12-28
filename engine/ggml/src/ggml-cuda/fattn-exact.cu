#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "fattn-common.cuh"
#include "fattn-exact.cuh"
#include "gemv.cuh"

// On RDNA4 llama.cpp's attention of prompts adds up the values
// in 16 bits. A head that looks at tens of thousands of tokens
// loses the many small ones, its output gets too short. This
// is the same kernel with sums in 32 bits

#ifdef GGML_USE_HIP

#define GGML_CUDA_FATTN_EXACT

// the others get no code
#ifndef RDNA4
#undef AMD_WMMA_AVAILABLE
#undef AMD_WMMA_256B_AVAILABLE
#undef AMD_MFMA_AVAILABLE
#endif

namespace fattn_exact {

#include "fattn-mma-f16.cuh"

// only for NVIDIA and CDNA
bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int, const ggml_tensor *, const int, const int) {
    return false;
}

// always 64 columns, tokens x heads that run together: a pass
// of a few tokens is a bit slower than in llama.cpp
template <int DKQ, int DV, int ncols2>
static bool run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ctx.tuned.n_gemm++;
    // as in llama.cpp, an indexed bias has no head grouping
    if constexpr (ncols2 == 1 && (DKQ == 64 || DKQ == 128)) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            ggml_cuda_flash_attn_ext_mma_f16_case_impl<DKQ, DV, 64/ncols2, ncols2, GGML_TYPE_F16, GGML_TYPE_F16, true>(ctx, dst);
            return true;
        }
    }
    ggml_cuda_flash_attn_ext_mma_f16_case_impl<DKQ, DV, 64/ncols2, ncols2, GGML_TYPE_F16, GGML_TYPE_F16, false>(ctx, dst);
    return true;
}

template <int D>
static bool run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int ncols2) {
    switch (ncols2) {
        case 1:  return run<D, D, 1>(ctx, dst);
        case 2:  return run<D, D, 2>(ctx, dst);
        case 4:  return run<D, D, 4>(ctx, dst);
        case 8:  return run<D, D, 8>(ctx, dst);
        default: return false;
    }
}

} // namespace fattn_exact

bool ggml_cuda_fattn_exact(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int ncols2) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if (!ctx.gemm || q->ne[1] <= GGML_CUDA_GEMV_TOKENS || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    if (q->ne[0] == 192 && v->ne[0] == 128) {
        return q->ne[2]/k->ne[2] % 16 == 0 ? fattn_exact::run<192, 128, 16>(ctx, dst) : fattn_exact::run<192, 128, 8>(ctx, dst);
    }
    if (q->ne[0] != v->ne[0]) {
        return false;
    }
    switch (q->ne[0]) {
        case 64:  return fattn_exact::run<64> (ctx, dst, ncols2);
        case 96:  return fattn_exact::run<96> (ctx, dst, ncols2);
        case 128: return fattn_exact::run<128>(ctx, dst, ncols2);
        case 256: return fattn_exact::run<256>(ctx, dst, ncols2);
        default:  return false; // the others have 32 bits
    }
}

#else

bool ggml_cuda_fattn_exact(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int ncols2) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_UNUSED(ncols2);
    return false;
}

#endif // GGML_USE_HIP
