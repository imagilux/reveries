#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "gemm.cuh"
#include "mma.cuh"

#include <algorithm>
#include <climits>
#include <type_traits>

// only defined in the part for the GPU
#if defined(GGML_USE_HIP) && defined(AMD_WMMA_128B_AVAILABLE)
#define GEMM_WMMA // matrix units with 16 bits, of RDNA4
#endif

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

// two values, rounded to 16 bits
template <typename T>
static __device__ __forceinline__ uint32_t gemm_pair(const float a, const float b) {
    if constexpr (std::is_same_v<T, half>) {
        const half2 v = make_half2(a, b);
        return *(const uint32_t *) &v;
    } else {
        const auto one = [](const float x) {
            const uint32_t u = __float_as_uint(x);
            return (u & 0x7FFFFFFFu) > 0x7F800000u ? (u >> 16) | 0x40u : (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
        };
        return one(a) | one(b) << 16;
    }
}

// the inputs in tiles, two per block; 0 behind the last token
template <typename T>
static __global__ void gemm_tiles_inputs(const float * __restrict__ x, uint4 * __restrict__ tiles, const int64_t stride, const int n_tokens, const int n_tiles) {
    const int lane = threadIdx.x%32;
    const int k    = 2*blockIdx.x + threadIdx.x/32;
    const int tok  = 16*blockIdx.y + lane%16;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < n_tokens) {
        const float4 * p = (const float4 *) (x + tok*stride + 16*k + 8*(lane/16));
        const float4 a = p[0];
        const float4 b = p[1];
        v = make_uint4(gemm_pair<T>(a.x, a.y), gemm_pair<T>(a.z, a.w), gemm_pair<T>(b.x, b.y), gemm_pair<T>(b.z, b.w));
    }
    tiles[((size_t) blockIdx.y*n_tiles + k)*32 + lane] = v;
}

// weights of type S as T in tiles, a strip per block
template <typename S, typename T>
static __global__ void gemm_tiles_weights(const char * __restrict__ w, uint4 * __restrict__ tiles, const int64_t stride, const int n_rows, const int n_tiles) {
    const int lane = threadIdx.x%32;
    const int row  = 16*blockIdx.x + lane%16;
    const auto two = [](const uint32_t u) {
        if constexpr (std::is_same_v<S, T>) {
            return u;
        } else {
            const S * v = (const S *) &u;
            return gemm_pair<T>((float) v[0], (float) v[1]);
        }
    };
    for (int k = threadIdx.x/32; k < n_tiles; k += blockDim.x/32) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < n_rows) {
            v = ((const uint4 *) (w + row*stride))[2*k + lane/16];
            v = make_uint4(two(v.x), two(v.y), two(v.z), two(v.w));
        }
        tiles[((size_t) blockIdx.x*n_tiles + k)*32 + lane] = v;
    }
}

// a wave: 48 rows and 64 tokens, all in registers. As fast as
// AMD's library, whose kernels with shared memory give wrong
// numbers at times (ROCm/rocm-libraries, issue 18474). Two by
// two waves per block, they find their neighbours' tiles in the
// cache
#define GEMM_STRIPS 3
#define GEMM_GROUPS 4
#define GEMM_THREADS 128
template <typename T>
__launch_bounds__(GEMM_THREADS, 1) // or too few registers
static __global__ void gemm_tiles(const uint4 * __restrict__ w, const uint4 * __restrict__ x, const float * __restrict__ scale, float * __restrict__ y,
        const int n_rows, const int n_tokens, const int n_tiles, const int64_t stride_y, const int scale_step, const float unit) {
#if defined(GEMM_WMMA)
    using namespace ggml_cuda_mma;
    using T2 = std::conditional_t<std::is_same_v<T, half>, half2, nv_bfloat162>;
    using tile_in  = tile<16,  8, T2,    DATA_LAYOUT_I_MAJOR>;
    using tile_sum = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
    static_assert(sizeof(tile_in) == sizeof(uint4) && tile_sum::ne == 8, "bad tile");
    constexpr int NW = GEMM_STRIPS;
    constexpr int NX = GEMM_GROUPS;

    const int lane     = threadIdx.x%32;
    const int wave     = threadIdx.x/32;
    const int n_strips = (n_rows   + 15)/16;
    const int n_groups = (n_tokens + 15)/16;
    const int strip    = (2*blockIdx.x + wave%2)*NW;
    const int group    = (2*blockIdx.y + wave/2)*NX;
    if (strip >= n_strips || group >= n_groups) {
        return;
    }
    const uint4 * pw[NW];
    const uint4 * px[NX];
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        pw[i] = w + (size_t) min(strip + i, n_strips - 1)*n_tiles*32 + lane;
    }
#pragma unroll
    for (int j = 0; j < NX; ++j) {
        px[j] = x + (size_t) min(group + j, n_groups - 1)*n_tiles*32 + lane;
    }

    tile_sum sum[NX][NW];
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int i = 0; i < NW; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                sum[j][i].x[l] = 0.0f;
            }
        }
    }

    tile_in a[2][NW];
    tile_in b[2][NX];
    const auto load = [&](const int s, const int k) {
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            *(uint4 *) a[s][i].x = pw[i][k*32];
        }
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            *(uint4 *) b[s][j].x = px[j][k*32];
        }
    };
    const auto add = [&](const int s) {
#pragma unroll
        for (int j = 0; j < NX; ++j) {
#pragma unroll
            for (int i = 0; i < NW; ++i) {
                mma(sum[j][i], a[s][i], b[s][j]);
            }
        }
    };
    // one tile ahead
    load(0, 0);
    for (int k = 0; k < n_tiles; k += 2) {
        load(1, k + 1);
        add(0);
        if (k + 2 < n_tiles) {
            load(0, k + 2);
        }
        add(1);
    }

#pragma unroll
    for (int j = 0; j < NX; ++j) {
        const int tok = 16*(group + j) + lane%16;
        if (tok >= n_tokens) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int row = 16*(strip + i) + 8*(lane/16);
            float res[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                res[l] = sum[j][i].x[l]*unit;
                if (scale != nullptr && row + l < n_rows) {
                    res[l] *= scale[(row + l)*scale_step];
                }
            }
            float * to = y + tok*stride_y + row;
            if (row + 7 < n_rows) {
                *(float4 *) (to + 0) = make_float4(res[0], res[1], res[2], res[3]);
                *(float4 *) (to + 4) = make_float4(res[4], res[5], res[6], res[7]);
            } else {
                for (int l = 0; l < 8 && row + l < n_rows; ++l) {
                    to[l] = res[l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, x, scale, y, n_rows, n_tokens, n_tiles, stride_y, scale_step, unit);
    NO_DEVICE_CODE;
#endif // GEMM_WMMA
}

size_t ggml_cuda_tiles_size(const int64_t n_cols, const int64_t n_rows) {
    return (n_rows + 15)/16*16*n_cols*2;
}

template <typename T>
static void gemm_tiles_inputs_launch(const float * x, const int64_t stride_x, void * tiles, const int n_cols, const int n_tokens, cudaStream_t stream) {
    const dim3 grid(n_cols/32, (n_tokens + 15)/16);
    gemm_tiles_inputs<T><<<grid, 64, 0, stream>>>(x, (uint4 *) tiles, stride_x, n_tokens, n_cols/16);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
static void gemm_tiles_launch(const ggml_cuda_tiles & t, cudaStream_t stream) {
    const dim3 grid((t.n_rows + 32*GEMM_STRIPS - 1)/(32*GEMM_STRIPS), (t.n_tokens + 32*GEMM_GROUPS - 1)/(32*GEMM_GROUPS));
    gemm_tiles<T><<<grid, GEMM_THREADS, 0, stream>>>((const uint4 *) t.w, (const uint4 *) t.x, t.scale, t.y,
        t.n_rows, t.n_tokens, t.n_cols/16, t.stride_y, t.scale_step, t.unit);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_tiles_inputs(const float * x, const int64_t stride_x, void * tiles, const int n_cols, const int n_tokens, cudaStream_t stream) {
    gemm_tiles_inputs_launch<nv_bfloat16>(x, stride_x, tiles, n_cols, n_tokens, stream);
}

void ggml_cuda_tiles_mul(const ggml_cuda_tiles & t, cudaStream_t stream) {
    gemm_tiles_launch<nv_bfloat16>(t, stream);
}

// weights of type S (BF16 or F16), computed as T. Large
// matrices in parts
template <typename S, typename T>
static void gemm_16_bits(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, ggml_tensor * dst) {
    cudaStream_t  stream   = ctx.stream();
    const int     n_cols   = (int) w->ne[0];
    const int64_t n_rows   = w->ne[1];
    const int     n_tokens = (int) x->ne[1];
    const int64_t part     = std::min<int64_t>(n_rows, std::max<int64_t>(48, 64*1024*1024/(2*n_cols)/48*48));
    ggml_cuda_pool_alloc<char> inputs (ctx.pool(), ggml_cuda_tiles_size(n_cols, n_tokens));
    ggml_cuda_pool_alloc<char> weights(ctx.pool(), ggml_cuda_tiles_size(n_cols, part));
    gemm_tiles_inputs_launch<T>((const float *) x->data, x->nb[1]/sizeof(float), inputs.get(), n_cols, n_tokens, stream);
    for (int64_t row = 0; row < n_rows; row += part) {
        const int n = (int) std::min(part, n_rows - row);
        gemm_tiles_weights<S, T><<<(n + 15)/16, 256, 0, stream>>>((const char *) w->data + row*w->nb[1], (uint4 *) weights.get(), w->nb[1], n, n_cols/16);
        CUDA_CHECK(cudaGetLastError());
        const ggml_cuda_tiles t = {
            weights.get(), inputs.get(), nullptr, 0, 1.0f, (float *) dst->data + row, (int64_t) (dst->nb[1]/sizeof(float)), n_cols, n, n_tokens,
        };
        gemm_tiles_launch<T>(t, stream);
    }
}

bool ggml_cuda_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    constexpr int BK = 16;
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    const int64_t K = src0->ne[0];
    const bool bits_16 = src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16;
    // up to 8 tokens, mmvf is faster
    if (!ctx.gemm || (src0->type != GGML_TYPE_F32 && !bits_16) || src1->type != GGML_TYPE_F32 ||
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
    if (bits_16 && (M > 8 || src0->type == GGML_TYPE_F16)) {
        // up to 16 tokens, mmf is faster. The inputs are rounded
        // to 16 bits, some models ask for more: as in mm.cu
        const ggml_prec prec = ggml_prec_get_acc(dst);
        if (N <= 16 || M < 32 || K % 32 != 0 || prec == GGML_PREC_F32 || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
            return false;
        }
        if (src0->type == GGML_TYPE_BF16) {
            gemm_16_bits<nv_bfloat16, nv_bfloat16>(ctx, src0, src1, dst);
        } else if (prec == GGML_PREC_BF16) {
            gemm_16_bits<half, nv_bfloat16>(ctx, src0, src1, dst);
        } else {
            gemm_16_bits<half, half>(ctx, src0, src1, dst);
        }
    } else if (M <= 8) {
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
