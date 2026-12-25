#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "gemm.cuh"

#include <climits>

// C[n][m] = sum_k A[m][k]*B[n][k], 8 x 8 values per thread
template <int BM, int BN, int BK>
static __global__ void __launch_bounds__((BM/8)*(BN/8)) gemm_f32_tn(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int64_t lda, const int64_t ldb, const int64_t ldc) {
    constexpr int NT = (BM/8)*(BN/8);
    constexpr int TX = BN/8;
    constexpr int A4 = BM*BK/4/NT;
    constexpr int B4 = BN*BK/4/NT;
    static_assert(A4*NT*4 == BM*BK && B4*NT*4 == BN*BK, "bad tile");

    __shared__ float As[2][BK][BM + 4];
    __shared__ float Bs[2][BK][BN + 4];

    const int tid = threadIdx.x;
    const int tx  = tid % TX;
    const int ty  = tid / TX;
    const int m0  = blockIdx.y*BM;
    const int n0  = blockIdx.x*BN;

    float4 ra[A4];
    float4 rb[B4];

    auto load = [&](const int k0) {
#pragma unroll
        for (int u = 0; u < A4; ++u) {
            const int idx = tid + u*NT;
            const int m   = min(m0 + idx/(BK/4), M - 1);
            ra[u] = *(const float4 *) (A + m*lda + k0 + 4*(idx % (BK/4)));
        }
#pragma unroll
        for (int u = 0; u < B4; ++u) {
            const int idx = tid + u*NT;
            const int n   = min(n0 + idx/(BK/4), N - 1);
            rb[u] = *(const float4 *) (B + n*ldb + k0 + 4*(idx % (BK/4)));
        }
    };
    auto store = [&](const int buf) {
#pragma unroll
        for (int u = 0; u < A4; ++u) {
            const int idx = tid + u*NT;
            const int r   = idx / (BK/4);
            const int c   = 4*(idx % (BK/4));
            As[buf][c + 0][r] = ra[u].x;
            As[buf][c + 1][r] = ra[u].y;
            As[buf][c + 2][r] = ra[u].z;
            As[buf][c + 3][r] = ra[u].w;
        }
#pragma unroll
        for (int u = 0; u < B4; ++u) {
            const int idx = tid + u*NT;
            const int r   = idx / (BK/4);
            const int c   = 4*(idx % (BK/4));
            Bs[buf][c + 0][r] = rb[u].x;
            Bs[buf][c + 1][r] = rb[u].y;
            Bs[buf][c + 2][r] = rb[u].z;
            Bs[buf][c + 3][r] = rb[u].w;
        }
    };

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    load(0);
    store(0);
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            load(k0 + BK);
        }
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[8];
            float b[8];
            *(float4 *) &a[0] = *(const float4 *) &As[cur][k][ty*4];
            *(float4 *) &a[4] = *(const float4 *) &As[cur][k][BM/2 + ty*4];
            *(float4 *) &b[0] = *(const float4 *) &Bs[cur][k][tx*4];
            *(float4 *) &b[4] = *(const float4 *) &Bs[cur][k][BN/2 + tx*4];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }
        if (more) {
            store(cur ^ 1);
        }
        __syncthreads();
        cur ^= 1;
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = n0 + (j < 4 ? tx*4 + j : BN/2 + tx*4 + j - 4);
        if (n >= N) {
            continue;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + h*(BM/2) + ty*4;
            if (m + 3 < M) {
                *(float4 *) (C + n*ldc + m) = make_float4(acc[4*h + 0][j], acc[4*h + 1][j], acc[4*h + 2][j], acc[4*h + 3][j]);
            } else {
                for (int i = 0; i < 4 && m + i < M; ++i) {
                    C[n*ldc + m + i] = acc[4*h + i][j];
                }
            }
        }
    }
}

// fewer tokens: TM x TN values per thread, in a row
template <int BM, int BN, int TM, int TN>
static __global__ void __launch_bounds__((BM/TM)*(BN/TN)) gemm_f32_small(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int64_t lda, const int64_t ldb, const int64_t ldc) {
    constexpr int BK = 16;
    constexpr int NT = (BM/TM)*(BN/TN);
    constexpr int A4 = BM*BK/4/NT;
    constexpr int B4 = BN*BK/4/NT;
    static_assert(A4 >= 1 && B4 >= 1 && A4*NT*4 == BM*BK && B4*NT*4 == BN*BK, "bad tile");

    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];

    const int tid = threadIdx.x;
    const int tx  = tid % (BN/TN);
    const int ty  = tid / (BN/TN);
    const int m0  = blockIdx.y*BM;
    const int n0  = blockIdx.x*BN;

    float acc[TM][TN] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int u = 0; u < A4; ++u) {
            const int idx = tid + u*NT;
            const int r   = idx / (BK/4);
            const int c   = 4*(idx % (BK/4));
            const float4 v = *(const float4 *) (A + min(m0 + r, M - 1)*lda + k0 + c);
            As[c + 0][r] = v.x;
            As[c + 1][r] = v.y;
            As[c + 2][r] = v.z;
            As[c + 3][r] = v.w;
        }
#pragma unroll
        for (int u = 0; u < B4; ++u) {
            const int idx = tid + u*NT;
            const int r   = idx / (BK/4);
            const int c   = 4*(idx % (BK/4));
            const float4 v = *(const float4 *) (B + min(n0 + r, N - 1)*ldb + k0 + c);
            Bs[c + 0][r] = v.x;
            Bs[c + 1][r] = v.y;
            Bs[c + 2][r] = v.z;
            Bs[c + 3][r] = v.w;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fmaf(As[k][ty*TM + i], Bs[k][tx*TN + j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = n0 + tx*TN + j;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int m = m0 + ty*TM + i;
            if (n < N && m < M) {
                C[n*ldc + m] = acc[i][j];
            }
        }
    }
}

// at most 8 rows: a warp per token, the BF16 path rounds the
// token's values to BF16 first, as the BLAS path does
template <typename T, int M>
static __global__ void gemm_rows(
        const T * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int N, const int K, const int64_t lda, const int64_t ldb, const int64_t ldc) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int lane = threadIdx.x % warp_size;
    const int n    = blockIdx.x*(blockDim.x/warp_size) + threadIdx.x/warp_size;
    if (n >= N) {
        return;
    }
    const float * b = B + n*ldb;
    float sum[M] = {};
    for (int k = 4*lane; k < K; k += 4*warp_size) {
        float x[4];
        *(float4 *) x = *(const float4 *) (b + k);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = ggml_cuda_cast<float>(ggml_cuda_cast<T>(x[i]));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum[m] = fmaf(ggml_cuda_cast<float>(A[m*lda + k + i]), x[i], sum[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        sum[m] = warp_reduce_sum<warp_size>(sum[m]);
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            C[n*ldc + m] = sum[m];
        }
    }
}

template <typename T, int M>
static void gemm_rows_launch(const void * A, const float * B, float * C, const int N, const int K,
        const int64_t lda, const int64_t ldb, const int64_t ldc, const int warp_size, cudaStream_t stream) {
    constexpr int warps = 8;
    gemm_rows<T, M><<<(N + warps - 1)/warps, warps*warp_size, 0, stream>>>((const T *) A, B, C, N, K, lda, ldb, ldc);
}

template <typename T>
static void gemm_rows_switch(const int M, const void * A, const float * B, float * C, const int N, const int K,
        const int64_t lda, const int64_t ldb, const int64_t ldc, const int warp_size, cudaStream_t stream) {
    switch (M) {
        case 1: gemm_rows_launch<T, 1>(A, B, C, N, K, lda, ldb, ldc, warp_size, stream); break;
        case 2: gemm_rows_launch<T, 2>(A, B, C, N, K, lda, ldb, ldc, warp_size, stream); break;
        case 3: gemm_rows_launch<T, 3>(A, B, C, N, K, lda, ldb, ldc, warp_size, stream); break;
        case 4: gemm_rows_launch<T, 4>(A, B, C, N, K, lda, ldb, ldc, warp_size, stream); break;
        case 5: gemm_rows_launch<T, 5>(A, B, C, N, K, lda, ldb, ldc, warp_size, stream); break;
        case 6: gemm_rows_launch<T, 6>(A, B, C, N, K, lda, ldb, ldc, warp_size, stream); break;
        case 7: gemm_rows_launch<T, 7>(A, B, C, N, K, lda, ldb, ldc, warp_size, stream); break;
        case 8: gemm_rows_launch<T, 8>(A, B, C, N, K, lda, ldb, ldc, warp_size, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

template <int BM, int BN, int BK>
static void gemm_f32_launch(const float * A, const float * B, float * C, const int M, const int N, const int K,
        const int64_t lda, const int64_t ldb, const int64_t ldc, cudaStream_t stream) {
    const dim3 grid((N + BN - 1)/BN, (M + BM - 1)/BM);
    gemm_f32_tn<BM, BN, BK><<<grid, (BM/8)*(BN/8), 0, stream>>>(A, B, C, M, N, K, lda, ldb, ldc);
}

bool ggml_cuda_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    constexpr int BK = 16;
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    const int64_t K = src0->ne[0];
    // up to 8 tokens, mmvf is faster
    if (!ctx.gemm || (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16) || src1->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || N <= 8 || K % BK != 0 || M > INT_MAX || N > INT_MAX || K > INT_MAX) {
        return false;
    }
    if (ggml_nrows(src0) != M || ggml_nrows(src1) != N || ggml_nrows(dst) != N ||
            src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    // 16-byte loads and stores
    if ((uintptr_t) src0->data % 16 != 0 || (uintptr_t) src1->data % 16 != 0 || (uintptr_t) dst->data % 16 != 0 ||
            src0->nb[1] % 16 != 0 || src1->nb[1] % 16 != 0 || dst->nb[1] % 16 != 0) {
        return false;
    }
    const float * B = (const float *) src1->data;
    float       * C = (float *) dst->data;
    const int64_t lda = src0->nb[1]/ggml_type_size(src0->type);
    const int64_t ldb = src1->nb[1]/sizeof(float);
    const int64_t ldc = dst->nb[1]/sizeof(float);
    cudaStream_t stream = ctx.stream();
    if (M <= 8) {
        const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
        if (src0->type == GGML_TYPE_BF16) {
            gemm_rows_switch<nv_bfloat16>((int) M, src0->data, B, C, N, K, lda, ldb, ldc, warp_size, stream);
        } else {
            gemm_rows_switch<float>((int) M, src0->data, B, C, N, K, lda, ldb, ldc, warp_size, stream);
        }
    } else if (src0->type != GGML_TYPE_F32 || M < 32) {
        return false;
    } else if (N < 512) {
        const float * A = (const float *) src0->data;
        const dim3 grid((N + 31)/32, (M + 15)/16);
        gemm_f32_small<16, 32, 2, 4><<<grid, (16/2)*(32/4), 0, stream>>>(A, B, C, M, N, K, lda, ldb, ldc);
    } else {
        const float * A = (const float *) src0->data;
        if (M >= 128) {
            gemm_f32_launch<128, 64, BK>(A, B, C, M, N, K, lda, ldb, ldc, stream);
        } else {
            gemm_f32_launch<64, 64, BK>(A, B, C, M, N, K, lda, ldb, ldc, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    ctx.tuned.n_gemm++;
    return true;
}
