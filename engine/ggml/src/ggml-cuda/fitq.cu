#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "fitq.cuh"
#include "gemm.cuh"
#include "gemv.cuh"
#include "mm.cuh"

#include <algorithm>
#include <type_traits>

// only defined in the part for the GPU
#if defined(GGML_USE_HIP) && defined(AMD_WMMA_128B_AVAILABLE)
#define FITQ_WMMA // matrix units with 8 bits, of RDNA4
#endif

// that share a strip of 16 rows, for up to 16 tokens. Two are
// as fast as one for 9,000 rows, and faster for 4,000 and less
#define FITQ_GEMV_WAVES 2

// four unsigned bytes times four signed ones
static __device__ __forceinline__ int fitq_dot4(const uint32_t w, const uint32_t a, const int sum) {
#if defined(FITQ_WMMA)
    return __builtin_amdgcn_sudot4(false, w, true, a, sum, false);
#else
    int res = sum;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        res += (int) ((w >> 8*i) & 0xFF)*(int) (int8_t) (a >> 8*i);
    }
    return res;
#endif
}

template <int P> static __device__ __forceinline__ constexpr uint32_t fitq_k0() {
    return P == 0 ? 0xA4B0A0D3u : P == 1 ? 0x56A38BFBu : P == 2 ? 0x67BC822Du : 0xED744423u;
}
template <int P> static __device__ __forceinline__ constexpr uint32_t fitq_k1() {
    return P == 0 ? 0xCA260199u : P == 1 ? 0xE0A3BAE7u : P == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// the coarse values of four weights. s: the state, q: which four
template <int C> static __device__ __forceinline__ uint32_t fitq_coarse(const uint32_t s, const uint32_t k0, const uint32_t k1, const int q) {
    constexpr auto c = ggml_fitq_codes[C];
    constexpr uint32_t m = 0x0F0F0F0Fu;
    if constexpr (c.mode == GGML_FITQ_Q2) {
        const uint32_t y = s*(q == 0 ? k0 : k1);
        return (y & m) + ((y >> 4) & m);
    } else if constexpr (c.mode == GGML_FITQ_Q3) {
        const uint32_t a = s*k0;
        return (a & m) + ((a >> 4) & m) + ((s*k1) & m);
    } else if constexpr (c.mode == GGML_FITQ_Q4) {
        const uint32_t a = s*k0;
        const uint32_t b = s*k1;
        return (a & m) + ((a >> 4) & m) + (b & m) + ((b >> 4) & m);
    } else if constexpr (c.mode == GGML_FITQ_U4) {
        return ((s*k0) >> 4*q) & m;
    } else if constexpr (c.mode == GGML_FITQ_TER) {
        const uint32_t a = s*k0;
        return ((a - ((a >> 1) & 0x55555555u)) >> 2*q) & 0x03030303u;
    } else {
        return ((s*k0) >> 2*q) & 0x03030303u;
    }
}

// weights 4*I to 4*I + 3 of a tile, one per byte
template <int C, int I> static __device__ __forceinline__ uint32_t fitq_four(const uint32_t * w) {
    constexpr auto c = ggml_fitq_codes[C];
    constexpr int t     = I/(c.v/4);
    constexpr int n     = 256/c.v*c.ks;
    constexpr int first = ((t + 1)*c.ks - c.l + n)%n;
    constexpr int shift = first%32;
    uint32_t s = w[first/32];
    if constexpr (shift > 0) {
        s = (s << shift) | (w[(first/32 + 1)%(n/32)] >> (32 - shift));
    }
    if constexpr (c.l < 32) {
        s >>= 32 - c.l;
    }
    uint32_t x = fitq_coarse<C>(s, fitq_k0<t & 3>(), fitq_k1<t & 3>(), I%(c.v/4));
    if constexpr (c.f_bits > 0) {
        x = x*c.sc + ggml_fitq_fine(w + n/32, t, c.f_bits)*c.delta; // no byte runs over
    }
    return x;
}

template <int C, int TOKENS, int I> static __device__ __forceinline__ void fitq_dots(const uint32_t * w, const uint4 * a, int * sum) {
    if constexpr (I < 64) {
        const uint32_t x = fitq_four<C, I>(w);
#pragma unroll
        for (int j = 0; j < TOKENS; j++) {
            const uint32_t y = I%4 == 0 ? a[j].x : I%4 == 1 ? a[j].y : I%4 == 2 ? a[j].z : a[j].w;
            sum[16*j + I/4] = fitq_dot4(x, y, sum[16*j + I/4]);
        }
        fitq_dots<C, TOKENS, I + 1>(w, a, sum);
    }
}

// 8 bits as in Q8_0, where each 32 values have a scale
static __device__ __forceinline__ uint32_t fitq_pack(const float4 v, const float id) {
    return ((uint32_t) (int) rintf(v.x*id) & 0xFF) | ((uint32_t) (int) rintf(v.y*id) & 0xFF) << 8 |
        ((uint32_t) (int) rintf(v.z*id) & 0xFF) << 16 | (uint32_t) (int) rintf(v.w*id) << 24;
}
static __device__ __forceinline__ float fitq_max(const float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// mask ? a : b. With ?:, the compiler would look up a register
// by its number, which takes long
static __device__ __forceinline__ float fitq_pick(const uint32_t mask, const float a, const float b) {
    uint32_t x;
    uint32_t y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    x = (mask & x) | (~mask & y);
    float res;
    memcpy(&res, &x, 4);
    return res;
}

// the value of the other lane of a pair, if only the first n
// lanes are still in the loop. CUDA has to know which ones
static __device__ __forceinline__ float fitq_neighbour(const float x, const int n) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED(n);
    return ggml_cuda_shfl_xor(x, 1, 32);
#else
    return ggml_cuda_shfl_xor(x, 1, 32, n < 32 ? ((ggml_cuda_thread_mask_t) 1 << n) - 1 : GGML_CUDA_FULL_THREAD_MASK);
#endif // GGML_USE_HIP
}

// up to 16 tokens, each gets the numbers that it gets alone. A
// thread reads a tile, a block adds up 16 rows. BYTES: inputs
// from fitq_inputs, for more tokens that is faster
template <int C, int TOKENS, bool BYTES>
__launch_bounds__(FITQ_GEMV_WAVES*32, 1)
static __global__ void fitq_gemv(const uint32_t * __restrict__ w, const float * __restrict__ x, const int8_t * __restrict__ x8, const float * __restrict__ steps,
        const float * __restrict__ scale, float * __restrict__ y,
        const int n_cols, const int n_rows, const int n_tokens, const int64_t stride_x, const int64_t stride_y, const int scale_step,
        const ggml_cuda_gemv_groups groups) {
    constexpr auto c = ggml_fitq_codes[C];
    constexpr int n_words = c.words;
    constexpr int WAVES   = FITQ_GEMV_WAVES;
    uint3 group;
    if (!ggml_cuda_gemv_group(groups, group)) {
        return;
    }
    const int n_tiles = n_cols/16;
    const uint32_t * strip = w + (size_t) group.x*n_tiles*n_words;

    int64_t in[TOKENS];
    float sum[16*TOKENS];
    float low[TOKENS];
#pragma unroll
    for (int j = 0; j < TOKENS; j++) {
        const int token = TOKENS*group.z + j;
        in[j]  = token < n_tokens ? token : n_tokens - 1;
        low[j] = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; r++) {
            sum[16*j + r] = 0.0f;
        }
    }

    for (int k = threadIdx.x; k < n_tiles; k += WAVES*32) {
        uint32_t v[n_words];
        if constexpr (n_words%4 == 0) {
            const uint4 * p = (const uint4 *) (strip + (size_t) k*n_words);
#pragma unroll
            for (int i = 0; i < n_words/4; i++) {
                *(uint4 *) &v[4*i] = p[i];
            }
        } else {
            const uint2 * p = (const uint2 *) (strip + (size_t) k*n_words);
#pragma unroll
            for (int i = 0; i < n_words/2; i++) {
                *(uint2 *) &v[2*i] = p[i];
            }
        }
        uint4 a[TOKENS];
        float d[TOKENS];
        int   part[16*TOKENS];
#pragma unroll
        for (int j = 0; j < TOKENS; j++) {
            if constexpr (BYTES) {
                a[j] = ((const uint4 *) (x8 + in[j]*n_cols))[k];
                d[j] = steps[in[j]*(n_cols/32) + k/2];
            } else {
                const float4 * p = (const float4 *) (x + in[j]*stride_x + 16*k);
                const float4 f0 = p[0];
                const float4 f1 = p[1];
                const float4 f2 = p[2];
                const float4 f3 = p[3];
                float amax = fmaxf(fmaxf(fitq_max(f0), fitq_max(f1)), fmaxf(fitq_max(f2), fitq_max(f3)));
                amax = fmaxf(amax, fitq_neighbour(amax, n_tiles - (k - k%32)));
                const float f  = amax/127.0f;
                const float id = f > 0.0f ? 1.0f/f : 0.0f;
                a[j] = make_uint4(fitq_pack(f0, id), fitq_pack(f1, id), fitq_pack(f2, id), fitq_pack(f3, id));
                d[j] = (float) (half) f;
            }
#pragma unroll
            for (int r = 0; r < 16; r++) {
                part[16*j + r] = 0;
            }
        }
        fitq_dots<C, TOKENS, 0>(v, a, part);
#pragma unroll
        for (int j = 0; j < TOKENS; j++) {
            constexpr uint32_t one = 0x01010101u;
            const int all = fitq_dot4(one, a[j].x, fitq_dot4(one, a[j].y, fitq_dot4(one, a[j].z, fitq_dot4(one, a[j].w, 0))));
            low[j] = fmaf(d[j], (float) all, low[j]);
#pragma unroll
            for (int r = 0; r < 16; r++) {
                sum[16*j + r] = fmaf(d[j], (float) part[16*j + r], sum[16*j + r]);
            }
        }
    }

    // each lane ends with one row: halves go to the other side
    const int lane = threadIdx.x%32;
    __shared__ float parts[WAVES][TOKENS][16];
#pragma unroll
    for (int j = 0; j < TOKENS; j++) {
        float * v = sum + 16*j;
#pragma unroll
        for (int half_n = 8; half_n >= 1; half_n /= 2) {
            const uint32_t up = lane & 2*half_n ? ~0u : 0u;
#pragma unroll
            for (int r = 0; r < half_n; r++) {
                const float mine  = fitq_pick(up, v[r + half_n], v[r]);
                const float other = fitq_pick(up, v[r], v[r + half_n]);
                v[r] = mine + ggml_cuda_shfl_xor(other, 2*half_n, 32);
            }
        }
        v[0] += ggml_cuda_shfl_xor(v[0], 1, 32);
        float s = low[j];
#pragma unroll
        for (int bit = 16; bit >= 1; bit /= 2) {
            s += ggml_cuda_shfl_xor(s, bit, 32);
        }
        if (lane%2 == 0) {
            parts[threadIdx.x/32][j][lane/2] = v[0] - c.centre*s;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = threadIdx.x/16; j < TOKENS; j += 2*WAVES) {
        const int r     = threadIdx.x%16;
        const int row   = group.x*16 + r;
        const int token = TOKENS*group.z + j;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < WAVES; i++) {
            s += parts[i][j][r];
        }
        if (row < n_rows && token < n_tokens) {
            y[token*stride_y + row] = s*c.unit*scale[row*scale_step];
        }
    }
}

// all inputs in 8 bits, their scales, and the sum of each token
static __global__ void fitq_inputs(const float * __restrict__ x, int8_t * __restrict__ a, float * __restrict__ d, float * __restrict__ low,
        const int n_cols, const int64_t stride_x) {
    const int    n_blocks = n_cols/32;
    const size_t token    = blockIdx.x;
    float sum = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const float4 * p = (const float4 *) (x + token*stride_x + 32*b);
        float4 v[8];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            v[i] = p[i];
            amax = fmaxf(amax, fitq_max(v[i]));
        }
        const float f  = amax/127.0f;
        const float id = f > 0.0f ? 1.0f/f : 0.0f;
        uint32_t q[8];
        int all = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            q[i] = fitq_pack(v[i], id);
            all  = fitq_dot4(0x01010101u, q[i], all);
        }
        uint4 * out = (uint4 *) (a + token*n_cols + 32*b);
        out[0] = make_uint4(q[0], q[1], q[2], q[3]);
        out[1] = make_uint4(q[4], q[5], q[6], q[7]);
        const float df = (float) (half) f;
        d[token*n_blocks + b] = df;
        sum = fmaf(df, (float) all, sum);
    }
    __shared__ float s_sum[4];
#pragma unroll
    for (int bit = 16; bit >= 1; bit /= 2) {
        sum += ggml_cuda_shfl_xor(sum, bit, 32);
    }
    if (threadIdx.x%32 == 0) {
        s_sum[threadIdx.x/32] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) blockDim.x/32; i++) {
            s_sum[0] += s_sum[i];
        }
        low[token] = s_sum[0];
    }
}

// the words that this lane needs of a tile, for two times four
// weights: two for the state, up to two for the fine bits
template <int C> static __device__ __forceinline__ void fitq_load(const uint32_t * w, uint32_t (&v)[2][4]) {
    constexpr auto c   = ggml_fitq_codes[C];
    constexpr int  per = c.v/4;
    constexpr int  n   = 256/c.v*c.ks;
    const int lane = threadIdx.x%32;
#pragma unroll
    for (int l = 0; l < (per == 1 ? 2 : 1); l++) {
        const int t     = (4*(lane%16) + 2*(lane/16) + l)/per;
        const int first = (t + 1)*c.ks - c.l + ((t + 1)*c.ks < c.l ? n : 0);
        const int i     = first/32;
        v[l][0] = w[i];
        v[l][1] = w[i + 1 == n/32 ? 0 : i + 1];
        if constexpr (c.f_bits > 0 && c.f_bits != 3) {
            v[l][2] = w[n/32 + t*c.f_bits/8];
        } else if constexpr (c.f_bits == 3) {
            const int s = t%8;
            const uint32_t * u = w + n/32 + 3*(t/8);
            v[l][2] = u[s < 6 ? s/2 : s - 6];
            v[l][3] = u[s < 6 ? s/2 : s - 5];
        }
    }
}

template <int C> static __device__ __forceinline__ void fitq_decode(const uint32_t (&v)[2][4], uint32_t (&x)[2]) {
    constexpr auto c   = ggml_fitq_codes[C];
    constexpr int  per = c.v/4;
    constexpr int  n   = 256/c.v*c.ks;
    const int lane = threadIdx.x%32;
#pragma unroll
    for (int l = 0; l < 2; l++) {
        const int i     = 4*(lane%16) + 2*(lane/16) + l;
        const int t     = i/per;
        const int first = (t + 1)*c.ks - c.l + ((t + 1)*c.ks < c.l ? n : 0);
        const uint32_t * u = v[per == 1 ? l : 0];
        const uint32_t s = (uint32_t) (((((uint64_t) u[0]) << 32 | u[1]) << (first%32)) >> 32) >> (32 - c.l);
        const int ph = t & 3;
        const uint32_t k0 = ph == 0 ? fitq_k0<0>() : ph == 1 ? fitq_k0<1>() : ph == 2 ? fitq_k0<2>() : fitq_k0<3>();
        const uint32_t k1 = ph == 0 ? fitq_k1<0>() : ph == 1 ? fitq_k1<1>() : ph == 2 ? fitq_k1<2>() : fitq_k1<3>();
        x[l] = fitq_coarse<C>(s, k0, k1, i%per);
        if constexpr (c.f_bits == 3) {
            // as in ggml_fitq_fine, without branches
            const int s = t%8;
            const uint32_t f = s < 6 ? (u[2] >> 3*(s%2)) & 0x07070707u :
                s == 6 ? ((u[2] >> 6) & 0x03030303u) | ((u[3] >> 4) & 0x04040404u) :
                         ((u[2] >> 7) & 0x01010101u) | ((u[3] >> 5) & 0x06060606u);
            x[l] = x[l]*c.sc + f*c.delta;
        } else if constexpr (c.f_bits > 0) {
            constexpr uint32_t m = ((1u << c.f_bits) - 1)*0x01010101u;
            x[l] = x[l]*c.sc + ((u[2] >> (t%(8/c.f_bits))*c.f_bits) & m)*c.delta;
        }
    }
}

// the weights as BF16 or F32, with the scales of their rows. A
// block takes a strip, a thread 8 weights of a tile
template <int C, typename T>
static __global__ void fitq_expand(const uint32_t * __restrict__ w, const float * __restrict__ scale, T * __restrict__ y, const int n_cols, const int scale_step) {
    constexpr auto c = ggml_fitq_codes[C];
    const int lane = threadIdx.x%32;
    const int row  = 16*blockIdx.x + lane%16;
    const float f  = c.unit*scale[row*scale_step];
    constexpr int N_MOVES = sizeof(T)/2; // of 16 bytes
    for (int k = threadIdx.x/32; k < n_cols/16; k += blockDim.x/32) {
        uint32_t v[2][4];
        uint32_t x[2];
        fitq_load<C>(w + ((size_t) blockIdx.x*(n_cols/16) + k)*c.words, v);
        fitq_decode<C>(v, x);
        T h[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float value = ((float) ((x[i/4] >> 8*(i%4)) & 0xFF) - c.centre)*f;
            if constexpr (std::is_same_v<T, float>) {
                h[i] = value;
            } else {
                h[i] = __float2bfloat16(value);
            }
        }
        uint4 all[N_MOVES];
        memcpy(all, h, sizeof(h));
        uint4 * to = (uint4 *) (y + (size_t) row*n_cols + 16*k + 8*(lane/16));
        for (int i = 0; i < N_MOVES; i++) {
            to[i] = all[i];
        }
    }
}

// the weights as BF16 in tiles, without the scales: all of
// these numbers fit exactly
template <int C>
static __global__ void fitq_tiles(const uint32_t * __restrict__ w, uint4 * __restrict__ tiles, const int n_tiles) {
    constexpr auto c = ggml_fitq_codes[C];
    static_assert(c.centre < 128.0f, "more than 8 bits");
    for (int k = threadIdx.x/32; k < n_tiles; k += blockDim.x/32) {
        const size_t tile = (size_t) blockIdx.x*n_tiles + k;
        uint32_t v[2][4];
        uint32_t x[2];
        fitq_load<C>(w + tile*c.words, v);
        fitq_decode<C>(v, x);
        uint32_t h[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t two = x[i/2] >> 16*(i%2);
            const uint32_t lo  = __float_as_uint((float) ( two       & 0xFF) - c.centre);
            const uint32_t hi  = __float_as_uint((float) ((two >> 8) & 0xFF) - c.centre);
            h[i] = lo >> 16 | (hi & 0xFFFF0000u);
        }
        tiles[tile*32 + threadIdx.x%32] = make_uint4(h[0], h[1], h[2], h[3]);
    }
}

// 17 to 32 tokens with matrix units, a wave: 16 rows
template <int C>
__launch_bounds__(256, 1)
static __global__ void fitq_gemm(const uint32_t * __restrict__ w, const int8_t * __restrict__ a, const float * __restrict__ d, const float * __restrict__ low,
        const float * __restrict__ scale, float * __restrict__ y,
        const int n_cols, const int n_rows, const int n_tokens, const int64_t stride_y, const int scale_step) {
#if defined(FITQ_WMMA)
    using int2_t = __attribute__((__vector_size__(2*sizeof(int)))) int;
    using int8_v = __attribute__((__vector_size__(8*sizeof(int)))) int;
    constexpr auto c = ggml_fitq_codes[C];
    constexpr int WAVES = 8;
    constexpr int TILES = 4;        // of columns at a time
    constexpr int N     = GGML_FITQ_UNPACK_TOKENS;
    constexpr int NB    = N/16;

    __shared__ uint2 s_a[2][TILES][NB][32];
    __shared__ float s_d[2][TILES/2][NB][16];

    const int tid     = threadIdx.x;
    const int lane    = tid%32;
    const int strip   = blockIdx.x*WAVES + tid/32;
    const int n_tiles = n_cols/16;
    const bool rows   = strip*16 < n_rows;
    const uint32_t * ws = w + (size_t) (rows ? strip : 0)*n_tiles*c.words;

    uint4 la;
    float ld;
    const auto load = [&](const int k0) {
        const int j = tid/TILES;
        const int k = k0 + tid%TILES;
        la = j < n_tokens && k < n_tiles ? ((const uint4 *) (a + (size_t) j*n_cols))[k] : make_uint4(0, 0, 0, 0);
        const int i = tid/(TILES/2);
        const int b = k0/2 + tid%(TILES/2);
        ld = i < n_tokens && b < n_tiles/2 ? d[(size_t) i*(n_tiles/2) + b] : 0.0f;
    };
    const auto store = [&](const int buf) {
        if (tid < N*TILES) {
            const int j = tid/TILES;
            s_a[buf][tid%TILES][j/16][j%16]      = make_uint2(la.x, la.y);
            s_a[buf][tid%TILES][j/16][j%16 + 16] = make_uint2(la.z, la.w);
        }
        if (tid < N*TILES/2) {
            const int j = tid/(TILES/2);
            s_d[buf][tid%(TILES/2)][j/16][j%16] = ld;
        }
    };

    float sum[NB][8];
#pragma unroll
    for (int b = 0; b < NB; b++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            sum[b][i] = 0.0f;
        }
    }

    load(0);
    store(0);
    int buf = 0;
    for (int k0 = 0; k0 < n_tiles; k0 += TILES) {
        const bool more = k0 + TILES < n_tiles;
        if (more) {
            load(k0 + TILES);
        }
        uint32_t v[TILES][2][4];
        const bool half_only = n_tiles - k0 < TILES; // an even number of tiles
#pragma unroll
        for (int k = 0; k < TILES; k++) {
            fitq_load<C>(ws + (size_t) (half_only && k >= 2 ? k0 : k0 + k)*c.words, v[k]);
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < TILES/2; h++) {
            uint32_t x[2][2];
            fitq_decode<C>(v[2*h + 0], x[0]);
            fitq_decode<C>(v[2*h + 1], x[1]);
            const int2_t x0 = { (int) x[0][0], (int) x[0][1] };
            const int2_t x1 = { (int) x[1][0], (int) x[1][1] };
#pragma unroll
            for (int b = 0; b < NB; b++) {
                const uint2 a0 = s_a[buf][2*h + 0][b][lane];
                const uint2 a1 = s_a[buf][2*h + 1][b][lane];
                const int2_t y0 = { (int) a0.x, (int) a0.y };
                const int2_t y1 = { (int) a1.x, (int) a1.y };
                int8_v acc = { 0, 0, 0, 0, 0, 0, 0, 0 };
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, x0, true, y0, acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, x1, true, y1, acc, false);
                const float s = s_d[buf][h][b][lane%16]; // 0 behind the end
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    sum[b][i] = fmaf(s, (float) acc[i], sum[b][i]);
                }
            }
        }
        if (more) {
            store(buf ^ 1);
        }
        __syncthreads();
        buf ^= 1;
    }

    if (!rows) {
        return;
    }
    const int row0 = strip*16 + 8*(lane/16);
#pragma unroll
    for (int b = 0; b < NB; b++) {
        const int j = 16*b + lane%16;
        if (j < n_tokens) {
            const float s = c.centre*low[j];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                y[j*stride_y + row0 + i] = (sum[b][i] - s)*c.unit*scale[(row0 + i)*scale_step];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, a, d, low, scale, y, n_cols, n_rows, n_tokens, stride_y, scale_step);
    NO_DEVICE_CODE;
#endif // FITQ_WMMA
}
// the products of single rows, 0 = none. The numbers of above
template <int C>
static __global__ void fitq_rows(const uint32_t * __restrict__ w, const float * __restrict__ x, const float * __restrict__ scale, const int32_t * __restrict__ rows,
        float * __restrict__ y, const int n_cols, const int64_t stride_x, const int64_t stride_rows, const int64_t stride_y, const int scale_step) {
    constexpr auto c = ggml_fitq_codes[C];
    constexpr int n_steps = 256/c.v;
    const uint32_t k0[4] = { fitq_k0<0>(), fitq_k0<1>(), fitq_k0<2>(), fitq_k0<3>() };
    const uint32_t k1[4] = { fitq_k1<0>(), fitq_k1<1>(), fitq_k1<2>(), fitq_k1<3>() };
    const int row = rows[blockIdx.y*stride_rows + blockIdx.x];
    if (row <= 0) {
        return;
    }
    const uint32_t * strip = w + (size_t) (row/16)*(n_cols/16)*c.words;
    const float *    in    = x + blockIdx.y*stride_x;
    const auto add = [&](const int k, float & sum, float & low) {
        const uint32_t * tile = strip + (size_t) k*c.words;
        const float4 *   p    = (const float4 *) (in + 16*k);
        const float4 f[4] = { p[0], p[1], p[2], p[3] };
        float amax = fmaxf(fmaxf(fitq_max(f[0]), fitq_max(f[1])), fmaxf(fitq_max(f[2]), fitq_max(f[3])));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, 32));
        const float d  = amax/127.0f;
        const float id = d > 0.0f ? 1.0f/d : 0.0f;
        int part = 0;
        int all  = 0;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int four = 4*(row%16) + q; // of the 64 in a tile
            const int t    = four/(c.v/4);
            const uint32_t s = ggml_fitq_state(tile, t, c.ks, c.l, n_steps*c.ks);
            uint32_t v = ggml_fitq_coarse(s, t & 3, c.mode, four%(c.v/4), k0, k1);
            if constexpr (c.f_bits > 0) {
                v = v*c.sc + ggml_fitq_fine(tile + n_steps*c.ks/32, t, c.f_bits)*c.delta;
            }
            const uint32_t a = fitq_pack(f[q], id);
            part = fitq_dot4(v, a, part);
            all  = fitq_dot4(0x01010101u, a, all);
        }
        const float step = (float) (half) d;
        sum = fmaf(step, (float) part, sum);
        low = fmaf(step, (float) all,  low);
    };
    // the order in which the waves of fitq_gemv add up
    constexpr int WAVES = FITQ_GEMV_WAVES;
    float sum[WAVES] = {};
    float low[WAVES] = {};
    for (int k = threadIdx.x; k < n_cols/16; k += 32*WAVES) {
#pragma unroll
        for (int i = 0; i < WAVES; i++) {
            if (k + 32*i < n_cols/16) {
                add(k + 32*i, sum[i], low[i]);
            }
        }
    }
    float res = 0.0f;
#pragma unroll
    for (int i = 0; i < WAVES; i++) {
#pragma unroll
        for (int bit = 16; bit >= 1; bit /= 2) {
            sum[i] += ggml_cuda_shfl_xor(sum[i], bit, 32);
            low[i] += ggml_cuda_shfl_xor(low[i], bit, 32);
        }
        res += sum[i] - c.centre*low[i];
    }
    if (threadIdx.x == 0) {
        y[blockIdx.y*stride_y + row] = res*c.unit*scale[row*scale_step];
    }
}

struct fitq_args {
    const uint32_t * w;
    const float *    x;
    const float *    scale;
    float *          y;
    int              n_cols;
    int              n_rows;
    int              n_tokens;
    int64_t          stride_x;
    int64_t          stride_y;
    int              scale_step;
};

template <int C, int TOKENS, bool BYTES>
static void fitq_gemv_launch(ggml_backend_cuda_context & ctx, const fitq_args & a) {
    dim3 dims(a.n_rows/16, 1, (a.n_tokens + TOKENS - 1)/TOKENS);
    const bool amd = ggml_cuda_info().devices[ctx.device].warp_size == 32 && GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[ctx.device].cc);
    const ggml_cuda_gemv_groups groups = amd ? ggml_cuda_gemv_pad(ctx.tuned, dims, FITQ_GEMV_WAVES, dims.z > 1 ? a.n_tokens : 0) : ggml_cuda_gemv_groups();
    if constexpr (BYTES) {
        const size_t n_blocks = a.n_cols/32;
        ggml_cuda_pool_alloc<int8_t> x8   (ctx.pool(), (size_t) a.n_tokens*a.n_cols);
        ggml_cuda_pool_alloc<float>  steps(ctx.pool(), a.n_tokens*n_blocks);
        ggml_cuda_pool_alloc<float>  low  (ctx.pool(), a.n_tokens);
        fitq_inputs<<<a.n_tokens, 64, 0, ctx.stream()>>>(a.x, x8.get(), steps.get(), low.get(), a.n_cols, a.stride_x);
        fitq_gemv<C, TOKENS, true><<<dims, FITQ_GEMV_WAVES*32, 0, ctx.stream()>>>(
            a.w, a.x, x8.get(), steps.get(), a.scale, a.y, a.n_cols, a.n_rows, a.n_tokens, a.stride_x, a.stride_y, a.scale_step, groups);
    } else {
        fitq_gemv<C, TOKENS, false><<<dims, FITQ_GEMV_WAVES*32, 0, ctx.stream()>>>(
            a.w, a.x, nullptr, nullptr, a.scale, a.y, a.n_cols, a.n_rows, a.n_tokens, a.stride_x, a.stride_y, a.scale_step, groups);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int C>
static void fitq_run(ggml_backend_cuda_context & ctx, const fitq_args & a) {
    if (a.n_tokens > GGML_CUDA_GEMV_TOKENS && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        const size_t n_blocks = a.n_cols/32;
        ggml_cuda_pool_alloc<int8_t> d_a  (ctx.pool(), (size_t) a.n_tokens*a.n_cols);
        ggml_cuda_pool_alloc<float>  d_d  (ctx.pool(), a.n_tokens*n_blocks);
        ggml_cuda_pool_alloc<float>  d_low(ctx.pool(), a.n_tokens);
        fitq_inputs<<<a.n_tokens, 64, 0, ctx.stream()>>>(a.x, d_a.get(), d_d.get(), d_low.get(), a.n_cols, a.stride_x);
        fitq_gemm<C><<<(a.n_rows/16 + 7)/8, 256, 0, ctx.stream()>>>(
            a.w, d_a.get(), d_d.get(), d_low.get(), a.scale, a.y, a.n_cols, a.n_rows, a.n_tokens, a.stride_y, a.scale_step);
        CUDA_CHECK(cudaGetLastError());
        ctx.tuned.n_gemm++;
        return;
    }
    if (a.n_tokens == 1) {
        fitq_gemv_launch<C, 1, false>(ctx, a);
    } else if (a.n_tokens == 2) {
        fitq_gemv_launch<C, 2, false>(ctx, a);
    } else {
        fitq_gemv_launch<C, 4, true>(ctx, a);
    }
    ctx.tuned.n_gemv++;
}

template <int C = 0, typename F>
static void fitq_switch(const int code, const F & f) {
    if constexpr (C < GGML_FITQ_N_CODES) {
        if (code == C) {
            f(std::integral_constant<int, C>());
        } else {
            fitq_switch<C + 1>(code, f);
        }
    } else {
        GGML_ABORT("not a FITQ type");
    }
}

// tokens one after the other, also those of several chats
static bool fitq_even_rows(const ggml_tensor * t) {
    return (t->ne[2] == 1 || t->nb[2] == t->nb[1]*t->ne[1]) && (t->ne[3] == 1 || t->nb[3] == t->nb[1]*t->ne[1]*t->ne[2]);
}

bool ggml_cuda_fitq_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const ggml_tensor * s = ggml_get_src_scale(op, 0);
    return op->op == GGML_OP_MUL_MAT && x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && s != nullptr && ggml_is_contiguous(s) &&
        ggml_get_src_scale(op, 1) == nullptr &&
        w->ne[1]%16 == 0 && w->ne[2]*w->ne[3] == 1 && ggml_is_contiguous(w) && fitq_even_rows(x) && fitq_even_rows(op) &&
        x->nb[0] == sizeof(float) && x->nb[1]%16 == 0 && op->nb[0] == sizeof(float);
}

// long prompts on RDNA4: the weights are unpacked once, into
// tiles for the matrix units. Large matrices in parts
static void fitq_long(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * s = ggml_get_src_scale(dst, 0);
    const int     scale_step = ggml_nelements(s) == 1 ? 0 : 1;
    const int     n_cols     = (int) w->ne[0];
    const int     n_tokens   = (int) ggml_nrows(x);
    const int64_t n_rows     = w->ne[1];
    const int64_t part       = ggml_fitq_part(n_cols, n_rows, n_tokens, 2);
    ggml_cuda_pool_alloc<char> weights(ctx.pool(), ggml_cuda_tiles_size(n_cols, part));
    ggml_cuda_pool_alloc<char> inputs (ctx.pool(), ggml_cuda_tiles_size(n_cols, n_tokens));
    ggml_cuda_tiles_inputs((const float *) x->data, x->nb[1]/sizeof(float), inputs.get(), n_cols, n_tokens, ctx.stream());
    fitq_switch((int) w->type - (int) GGML_TYPE_FQ0P5, [&](auto code) {
        constexpr int C = decltype(code)::value;
        for (int64_t row = 0; row < n_rows; row += part) {
            const int n = (int) std::min(part, n_rows - row);
            fitq_tiles<C><<<n/16, 256, 0, ctx.stream()>>>((const uint32_t *) ((const char *) w->data + row*w->nb[1]), (uint4 *) weights.get(), n_cols/16);
            CUDA_CHECK(cudaGetLastError());
            const ggml_cuda_tiles t = {
                weights.get(), inputs.get(), (const float *) s->data + row*scale_step, scale_step, ggml_fitq_codes[C].unit,
                (float *) dst->data + row, (int64_t) (dst->nb[1]/sizeof(float)), n_cols, n, n_tokens,
            };
            ggml_cuda_tiles_mul(t, ctx.stream());
        }
    });
    ctx.tuned.n_gemm++;
}

// long prompts on other GPUs: the BLAS library multiplies
static void fitq_blas(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * s = ggml_get_src_scale(dst, 0);
    const int scale_step  = ggml_nelements(s) == 1 ? 0 : 1;
    ggml_tensor w = *dst->src[0];
    ggml_tensor x = *dst->src[1];
    ggml_tensor y = *dst;
    // F16 is too small for some inputs
    const bool      bf16     = fast_bf16_hardware_available(ggml_cuda_info().devices[ctx.device].cc) && ggml_prec_get_acc(dst) != GGML_PREC_F32;
    const ggml_type type     = bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    if (bf16) {
        ggml_prec_set_acc(&y, GGML_PREC_BF16);
    }
    const int64_t   n_cols   = w.ne[0];
    const int64_t   n_rows   = w.ne[1];
    const int64_t   n_tokens = ggml_nrows(&x);
    const int64_t   part     = ggml_fitq_part(n_cols, n_rows, n_tokens, ggml_type_size(type));
    const bool      direct   = part == n_rows && ggml_is_contiguous(dst);
    ggml_cuda_pool_alloc<char>  weights(ctx.pool(), part*n_cols*ggml_type_size(type));
    ggml_cuda_pool_alloc<float> res(ctx.pool());
    const auto flat = [](ggml_tensor & t, void * data, const ggml_type type, const int64_t ne0, const int64_t ne1, const size_t nb1) {
        t.data  = data;
        t.type  = type;
        t.ne[0] = ne0;
        t.ne[1] = ne1;
        t.ne[2] = 1;
        t.ne[3] = 1;
        t.nb[0] = ggml_type_size(type);
        t.nb[1] = nb1;
        t.nb[2] = nb1*ne1;
        t.nb[3] = nb1*ne1;
    };
    flat(x, x.data, GGML_TYPE_F32, n_cols, n_tokens, x.nb[1]);
    // the scales are in the weights
    std::fill(y.src + 2, y.src + GGML_MAX_SRC, nullptr);
    if (!direct) {
        res.alloc(part*n_tokens);
        y.data = res.get();
    }
    for (int64_t row = 0; row < n_rows; row += part) {
        const int64_t    n     = std::min(part, n_rows - row);
        const uint32_t * bits  = (const uint32_t *) ((const char *) dst->src[0]->data + row*dst->src[0]->nb[1]);
        const float    * scale = (const float *) s->data + row*scale_step;
        fitq_switch((int) dst->src[0]->type - (int) GGML_TYPE_FQ0P5, [&](auto code) {
            const auto expand = [&](auto * to) {
                fitq_expand<decltype(code)::value><<<n/16, 256, 0, ctx.stream()>>>(bits, scale, to, (int) n_cols, scale_step);
            };
            if (bf16) {
                expand((nv_bfloat16 *) weights.get());
            } else {
                expand((float *) weights.get());
            }
        });
        CUDA_CHECK(cudaGetLastError());
        flat(w, weights.get(), type, n_cols, n, n_cols*ggml_type_size(type));
        flat(y, y.data, GGML_TYPE_F32, n, n_tokens, n*sizeof(float));
        ggml_cuda_mul_mat_cublas(ctx, &w, &x, &y);
        if (!direct) {
            CUDA_CHECK(cudaMemcpy2DAsync((float *) dst->data + row, dst->nb[1], res.get(), n*sizeof(float), n*sizeof(float), n_tokens,
                cudaMemcpyDeviceToDevice, ctx.stream()));
        }
    }
    ctx.tuned.n_gemm++;
}

void ggml_cuda_fitq_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_fitq_supported(dst));
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * s = ggml_get_src_scale(dst, 0);
    GGML_ASSERT((uintptr_t) w->data%16 == 0 && (uintptr_t) x->data%16 == 0);
    if (ggml_nrows(dst) > GGML_FITQ_UNPACK_TOKENS) {
        if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
            fitq_long(ctx, dst);
        } else {
            fitq_blas(ctx, dst);
        }
        return;
    }
    const fitq_args args = {
        (const uint32_t *) w->data, (const float *) x->data, (const float *) s->data, (float *) dst->data,
        (int) w->ne[0], (int) w->ne[1], (int) ggml_nrows(x),
        (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)), ggml_nelements(s) == 1 ? 0 : 1,
    };
    fitq_switch((int) w->type - (int) GGML_TYPE_FQ0P5, [&](auto code) { fitq_run<decltype(code)::value>(ctx, args); });
}

// src: the products (in place), weights, input, scales, rows of
// each token as I32, where 0 is none
bool ggml_cuda_fitq_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[1];
    const ggml_tensor * x = op->src[2];
    const ggml_tensor * s = op->src[3];
    const ggml_tensor * r = op->src[4];
    return w != nullptr && x != nullptr && s != nullptr && r != nullptr && ggml_fitq_code_of(w->type) != nullptr && ggml_is_contiguous(w) &&
        x->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 && r->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        w->ne[0] == x->ne[0] && w->ne[0]%512 == 0 && x->ne[1] == r->ne[1] && op->ne[1] == x->ne[1] && op->ne[0] == w->ne[1] && x->ne[2]*x->ne[3] == 1;
}

void ggml_cuda_fitq_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[1];
    const ggml_tensor * x = dst->src[2];
    const ggml_tensor * s = dst->src[3];
    const ggml_tensor * r = dst->src[4];
    fitq_switch((int) w->type - (int) GGML_TYPE_FQ0P5, [&](auto code) {
        fitq_rows<decltype(code)::value><<<dim3(r->ne[0], r->ne[1]), 32, 0, ctx.stream()>>>(
            (const uint32_t *) w->data, (const float *) x->data, (const float *) s->data, (const int32_t *) r->data, (float *) dst->data, (int) w->ne[0],
            (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (r->nb[1]/sizeof(int32_t)), (int64_t) (dst->nb[1]/sizeof(float)), ggml_nelements(s) == 1 ? 0 : 1);
        CUDA_CHECK(cudaGetLastError());
    });
}
