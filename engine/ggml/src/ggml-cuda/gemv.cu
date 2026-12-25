#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gemv.cuh"

ggml_cuda_gemv_groups ggml_cuda_gemv_pad(ggml_cuda_tuned & tuned, dim3 & groups, int waves, int tokens) {
    const int64_t slots = 64*ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t all   = (int64_t) groups.x*groups.y*groups.z;
    const int64_t open  = (slots - all*waves % slots) % slots;
    if (tokens == 0 && (open > 24 || groups.z != 1)) {
        return {};
    }
    const ggml_cuda_gemv_groups res = { init_fastdiv_values(tokens ? groups.z : groups.x), tokens ? groups.x : groups.y, (uint32_t) tokens };
    groups = dim3(all);
    if (open <= 24) {
        tuned.n_pad++;
        groups.x += (open + 32 + waves - 1)/waves; // 32 waves beyond, measured
    }
    return res;
}

// F32 on RDNA4: waves split each row, 16-byte loads
template <int ncols_dst, int rows_per_block, int waves_per_row>
static __global__ void mul_mat_vec_f_f32_rows(
        const float * x_ptr, const float * y_ptr, float * dst_ptr, const int ncols4, const int nrows, const int64_t stride_row,
        int64_t stride_col_y4, int64_t stride_col_dst, const ggml_cuda_gemv_groups groups) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int step      = waves_per_row*warp_size;

    const float * GGML_CUDA_RESTRICT x   = x_ptr;

    uint3 group;
    if (!ggml_cuda_gemv_group(groups, group)) {
        return; // an empty group
    }
    const float * GGML_CUDA_RESTRICT y   = y_ptr   + 4*2*group.z*stride_col_y4;
    float       * GGML_CUDA_RESTRICT dst = dst_ptr +   2*group.z*stride_col_dst;
    if (ggml_cuda_gemv_single(groups, group)) {
        stride_col_y4  = 0;
        stride_col_dst = 0;
    }
    const int wave = threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    const int row  = group.x*rows_per_block + wave/waves_per_row;
    const int part = wave % waves_per_row;

    const float4 * x4 = (const float4 *) (x + int64_t(min(row, nrows - 1))*stride_row);
    const float4 * y4 = (const float4 *) y;
    float sumf[ncols_dst] = {};
    int i = part*warp_size + lane;
    for (; i + 3*step < ncols4; i += 4*step) {
        float4 a[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            a[u] = x4[i + u*step];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 b = y4[j*stride_col_y4 + i + u*step];
                ggml_cuda_mad(sumf[j], a[u].x, b.x);
                ggml_cuda_mad(sumf[j], a[u].y, b.y);
                ggml_cuda_mad(sumf[j], a[u].z, b.z);
                ggml_cuda_mad(sumf[j], a[u].w, b.w);
            }
        }
    }
    for (; i < ncols4; i += step) {
        const float4 a = x4[i];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 b = y4[j*stride_col_y4 + i];
            ggml_cuda_mad(sumf[j], a.x, b.x);
            ggml_cuda_mad(sumf[j], a.y, b.y);
            ggml_cuda_mad(sumf[j], a.z, b.z);
            ggml_cuda_mad(sumf[j], a.w, b.w);
        }
    }

    __shared__ float parts[rows_per_block*waves_per_row][ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
        if (lane == 0) {
            parts[wave][j] = sumf[j];
        }
    }
    __syncthreads();
    if (part == 0 && lane < ncols_dst && row < nrows) {
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < waves_per_row; ++p) {
            sum += parts[wave + p][lane];
        }
        dst[lane*stride_col_dst + row] = sum;
    }
}

bool ggml_cuda_gemv_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    const int64_t ncols_dst = src1->ne[1];
    if (!ctx.gemv || ids != nullptr || fusion != nullptr || ggml_cuda_info().devices[ctx.device].warp_size != 32 ||
            src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ncols_dst < 1 || ncols_dst > GGML_CUDA_GEMV_TOKENS || src0->ne[2]*src0->ne[3] != 1 || src1->ne[2]*src1->ne[3] != 1 ||
            src0->ne[0] % 4 != 0 || src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            src0->nb[1] % 16 != 0 || src1->nb[1] % 16 != 0 || (uintptr_t) src0->data % 16 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    constexpr int rows_per_block = 2;
    constexpr int waves_per_row  = 4;
    const int nrows = (int) src0->ne[1];
    dim3 groups((nrows + rows_per_block - 1) / rows_per_block, 1, (ncols_dst + 1)/2);
    const ggml_cuda_gemv_groups flat = ggml_cuda_gemv_pad(ctx.tuned, groups, rows_per_block*waves_per_row, ncols_dst > 2 ? ncols_dst : 0);
    const ggml_cuda_kernel_launch_params launch_params = {groups, dim3(rows_per_block*waves_per_row*32, 1, 1), 0, ctx.stream()};
    const float * x = (const float *) src0->data;
    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    const int     ncols4         = (int) (src0->ne[0]/4);
    const int64_t stride_row     = src0->nb[1]/sizeof(float);
    const int64_t stride_col_y4  = src1->nb[1]/(4*sizeof(float));
    const int64_t stride_col_dst = dst->nb[1]/sizeof(float);
    if (ncols_dst == 1) {
        ggml_cuda_kernel_launch(mul_mat_vec_f_f32_rows<1, rows_per_block, waves_per_row>, launch_params, x, y, d, ncols4, nrows, stride_row, stride_col_y4, stride_col_dst, flat);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_f_f32_rows<2, rows_per_block, waves_per_row>, launch_params, x, y, d, ncols4, nrows, stride_row, stride_col_y4, stride_col_dst, flat);
    }
    ctx.tuned.n_gemv++;
    return true;
}
