#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "gemv.cuh"
#include "kv-attn.cuh"

#include <cfloat>
#include <cmath>
#include <cstring>

// The queries that share keys and values run together, up to
// 4 heads or tokens: each row is read and unpacked once.
//
//  1. one wave per part of the rows, 32 rows at a time: first
//     a lane per row for the scores, then a lane per 8 columns
//     to add up the values
//  2. a wave per 32 columns puts the parts together
//
// The parts don't depend on the number of tokens, the compiler
// fuses nothing by itself: a token gets the same numbers alone
// and beside others. Only when a pass fills the cache past a
// multiple of 32 rows per part, the last digits can differ.

#ifdef GGML_USE_HIP
#pragma clang fp contract(off)

#define KV_ATTN_PARTS 256 // at most

struct kv_attn_args {
    const float   * q;
    const char    * k;
    const char    * v;
    const half    * mask;
    const float   * bias;
    const int32_t * bias_idxs;
    const float   * sinks;
    float         * dst;
    float         * parts;
    float2        * tops; // of each part: largest score, sum
    int64_t q_token, q_head, q_stream;          // in values
    int64_t k_row, k_head, k_stream;            // in bytes
    int64_t v_row, v_head, v_stream;
    int64_t mask_token, mask_head, mask_stream; // in values
    int64_t n_bins, bias_token;
    float   scale;
    int     n_rows, n_rows_part, n_parts;
    int     n_kv_head, n_rep, n_token; // n_rep: heads per KV head
};

template <ggml_type type> struct kv_attn_type;

template <> struct kv_attn_type<GGML_TYPE_Q8_0> {
    static constexpr int size   = 34;
    static constexpr int offset = 128; // of the values as unsigned bytes
};

template <> struct kv_attn_type<GGML_TYPE_Q5_0> {
    static constexpr int size   = 22;
    static constexpr int offset = 16;
};

template <> struct kv_attn_type<GGML_TYPE_Q4_0> {
    static constexpr int size   = 18;
    static constexpr int offset = 8;
};

#ifdef RDNA4

static constexpr float KV_ATTN_LOG2E = 1.44269504088896340736f;

// from any address
template <int n>
struct __attribute__((packed, aligned(1))) kv_attn_words {
    uint32_t w[n];
};

template <int n>
static __device__ __forceinline__ kv_attn_words<n> kv_attn_load(const char * p) {
    return *(const kv_attn_words<n> *) p;
}

static __device__ __forceinline__ float kv_attn_scale(uint32_t bits) {
    return __half2float(*(const half *) &bits);
}

// four bits to bit 4 of four bytes
static __device__ __forceinline__ uint32_t kv_attn_high(uint32_t bits) {
    uint32_t x = bits & 0xF;
    asm("v_mul_u32_u24 %0, 0x204081, %1" : "=v"(x) : "v"(x));
    return (x & 0x01010101u) << 4;
}

static __device__ __forceinline__ float kv_attn_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

static __device__ __forceinline__ int kv_attn_dot(uint32_t a, uint32_t b, int c) {
    return ggml_cuda_dp4a((int) a, (int) b, c);
}

// memory is read before this line or after it, as written
static __device__ __forceinline__ void kv_attn_keep_order() {
    asm volatile("" ::: "memory");
}

// what depends on x comes after this line, x is ready: steps
// that mix need too many registers
template <int n>
static __device__ __forceinline__ void kv_attn_ready(kv_attn_words<n> & x) {
#pragma unroll
    for (int i = 0; i < n; ++i) {
        uint32_t w = x.w[i];
        asm volatile("" : "+v"(w));
        x.w[i] = w;
    }
}

static __device__ __forceinline__ void kv_attn_ready(float & x) {
    asm volatile("" : "+v"(x));
}

// x of the lane with another number in one bit
static __device__ __forceinline__ float kv_attn_other(float x, int bit) {
    const uint32_t v = __float_as_uint(x);
    if (bit == 16) {
        return __uint_as_float(__builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, true, false));
    }
    const uint32_t flip = bit*0x11111111u;
    return __uint_as_float(__builtin_amdgcn_permlane16(v, v, 0x76543210u ^ flip, 0xFEDCBA98u ^ flip, true, false));
}

template <int n = 32> // lanes next to each other
static __device__ __forceinline__ float kv_attn_max(float x) {
#pragma unroll
    for (int i = n/2; i > 0; i >>= 1) {
        x = fmaxf(x, kv_attn_other(x, i));
    }
    return x;
}

template <int n = 32>
static __device__ __forceinline__ float kv_attn_sum_lanes(float x) {
#pragma unroll
    for (int i = n/2; i > 0; i >>= 1) {
        x += kv_attn_other(x, i);
    }
    return x;
}

// 32 keys of a row
template <ggml_type type>
struct kv_attn_keys {
    kv_attn_words<type == GGML_TYPE_Q8_0 ? 8 : 4> q;
    kv_attn_words<type == GGML_TYPE_Q5_0 ? 2 : 1> d; // scale, fifth bits

    __device__ __forceinline__ void load(const char * p) {
        d = kv_attn_load<sizeof(d)/4>(p);
        q = kv_attn_load<sizeof(q)/4>(p + (type == GGML_TYPE_Q5_0 ? 6 : 2));
    }

    // as signed bytes
    __device__ __forceinline__ float unpack(uint32_t (&x)[8]) const {
        if constexpr (type == GGML_TYPE_Q8_0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                x[i] = q.w[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i]     =  q.w[i]       & 0x0F0F0F0F;
                x[i + 4] = (q.w[i] >> 4) & 0x0F0F0F0F;
                if constexpr (type == GGML_TYPE_Q5_0) {
                    const uint32_t bits = __builtin_amdgcn_alignbit(d.w[1], d.w[0], 16);
                    x[i]     |= kv_attn_high(bits >> (4*i));
                    x[i + 4] |= kv_attn_high(bits >> (4*i + 16));
                }
            }
        }
        return kv_attn_scale(d.w[0]);
    }
};

// 8 of the 32 values in a block, i: which quarter
template <ggml_type type>
struct kv_attn_values {
    kv_attn_words<type == GGML_TYPE_Q8_0 ? 2 : 1> q;
    kv_attn_words<type == GGML_TYPE_Q5_0 ? 2 : 1> d;

    __device__ __forceinline__ void load(const char * p, int i) {
        d = kv_attn_load<sizeof(d)/4>(p);
        q = kv_attn_load<sizeof(q)/4>(p + (type == GGML_TYPE_Q5_0 ? 6 : 2) + i*sizeof(q));
    }

    // not less than 0
    __device__ __forceinline__ float unpack(float (&x)[8], int i) const {
        uint32_t a;
        uint32_t b;
        if constexpr (type == GGML_TYPE_Q8_0) {
            a = q.w[0] ^ 0x80808080u;
            b = q.w[1] ^ 0x80808080u;
        } else {
            a =  q.w[0]       & 0x0F0F0F0F;
            b = (q.w[0] >> 4) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_0) {
                const uint32_t bits = __builtin_amdgcn_alignbit(d.w[1], d.w[0], 16) >> (4*i);
                a |= kv_attn_high(bits);
                b |= kv_attn_high(bits >> 16);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j]     = (float) ((a >> (8*j)) & 0xFF);
            x[j + 4] = (float) ((b >> (8*j)) & 0xFF);
        }
        return kv_attn_scale(d.w[0]);
    }
};

// x of the lane with row `step`, in this part of the wave
template <int D>
static __device__ __forceinline__ float kv_attn_pick(float x, int step) {
    const uint32_t v = __float_as_uint(x);
    if constexpr (D == 256) {
        return __uint_as_float(__builtin_amdgcn_readlane(v, step));
    } else {
        const uint32_t low  = step*0x11111111u;
        const uint32_t high = D == 64 ? low + 0x88888888u : low;
        return __uint_as_float(__builtin_amdgcn_permlane16(v, v, low, high, true, false));
    }
}

#endif // RDNA4

template <ggml_type type, int D, int n_query, bool has_bias>
__launch_bounds__(32, 1)
static __global__ void kv_attn_parts(const kv_attn_args a) {
#ifdef RDNA4
    static_assert(D == 64 || D == 128 || D == 256, "bad head size");
    constexpr int   size    = kv_attn_type<type>::size;
    constexpr int   n_block = D/32;
    constexpr int   n_lanes = D/8; // that share a row of values
    constexpr float q_most  = 127.0f*256.0f;

    const int lane    = threadIdx.x;
    const int kv_head = blockIdx.x;
    const int part    = blockIdx.z % a.n_parts;
    const int stream  = blockIdx.z / a.n_parts;

    // the queries in 16 bits, with one scale for 32 values: 8 bits
    // would add a tenth of the error that keys in 5 bits have
    __shared__ uint32_t q[n_query][2][D/4]; // low bytes, high bytes
    __shared__ float    q_scale[n_query][n_block];
    __shared__ int      q_start[n_query][n_block]; // for the offset of the keys
    const half    * mask[n_query];
    const float   * bias[n_query];
    const int32_t * bins[n_query];
#pragma unroll
    for (int h = 0; h < n_query; ++h) {
        const int query = blockIdx.y*n_query + h;
        const int token = query / a.n_rep;
        const int head  = query % a.n_rep + kv_head*a.n_rep;
        mask[h] = a.mask + stream*a.mask_stream + head*a.mask_head + token*a.mask_token;
        if (has_bias) {
            const int64_t job = stream*a.n_token + token;
            bias[h] = a.bias + job*a.bias_token + head*a.n_bins;
            bins[h] = a.bias_idxs + job*a.n_rows;
        }
        const float * q_ptr = a.q + stream*a.q_stream + token*a.q_token + head*a.q_head;
#pragma unroll
        for (int i0 = 0; i0 < D/4; i0 += 32) {
            const int i = i0 + lane;
            if (i >= D/4) {
                break;
            }
            const float4 x4 = *(const float4 *) (q_ptr + 4*i);
            const float x[4] = { x4.x, x4.y, x4.z, x4.w };
            const float most = kv_attn_max<8>(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
            const float inv  = most > 0.0f ? q_most/most : 0.0f;
            uint32_t low  = 0;
            uint32_t high = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = (int) rintf(x[j]*inv);
                low  |= ((uint32_t) v & 0xFF) << (8*j);
                high |= ((uint32_t) ((v + 128) >> 8) & 0xFF) << (8*j); // the low byte has a sign too
            }
            q[h][0][i] = low;
            q[h][1][i] = high;
            const int   some = kv_attn_dot(low, 0x01010101u, 0) + 256*kv_attn_dot(high, 0x01010101u, 0);
            const float all  = kv_attn_sum_lanes<8>((float) some);
            if (lane % 8 == 0) {
                q_scale[h][i/8] = most*(1.0f/q_most)*a.scale*KV_ATTN_LOG2E;
                q_start[h][i/8] = type == GGML_TYPE_Q8_0 ? 0 : -kv_attn_type<type>::offset*(int) all;
            }
        }
    }
    __syncthreads();

    const char * k = a.k + stream*a.k_stream + kv_head*a.k_head;
    const char * v = a.v + stream*a.v_stream + kv_head*a.v_head;

    float acc[n_query][8] = {};
    float off[n_query]    = {}; // what the offset of the bytes adds
    float sum[n_query]    = {};
    float top[n_query];
#pragma unroll
    for (int h = 0; h < n_query; ++h) {
        top[h] = -FLT_MAX/2.0f;
    }

    // where the lane reads in 32 rows: its row of keys, its 8
    // columns of the values
    const uint32_t k_lane = lane*a.k_row;
    const uint32_t v_lane = (lane & ~(n_lanes - 1))*a.v_row + lane % n_lanes/4*size;

    const int first = part*a.n_rows_part;
    const int last  = min(first + a.n_rows_part, a.n_rows);
    for (int r0 = first; r0 < last; r0 += 32) {
        kv_attn_keep_order();
        half    m  [n_query];
        int32_t bin[n_query];
#pragma unroll
        for (int h = 0; h < n_query; ++h) {
            m[h] = mask[h][r0 + lane];
            if (has_bias) {
                bin[h] = bins[h][r0 + lane];
            }
        }
        kv_attn_keys<type> keys[n_block];
        const char * k_rows = k + size_t(r0)*a.k_row;
#pragma unroll
        for (int b = 0; b < n_block; ++b) {
            keys[b].load(k_rows + b*size + k_lane);
        }
        constexpr int n_steps = D == 256 ? n_lanes/2 : n_lanes; // read at once
        kv_attn_values<type> values[n_steps];
        const char * v_rows = v + size_t(r0)*a.v_row;
#pragma unroll
        for (int step = 0; step < n_steps; ++step) {
            values[step].load(v_rows + step*a.v_row + v_lane, lane % 4);
        }
        kv_attn_keep_order();

        // the scores: a lane per row
        float s[n_query];
#pragma unroll
        for (int h = 0; h < n_query; ++h) {
            s[h] = __half2float(m[h])*KV_ATTN_LOG2E;
            if (has_bias) {
                const bool  use = bin[h] >= 0 && bin[h] < a.n_bins;
                const float add = bias[h][use ? bin[h] : 0];
                s[h] = use ? fmaf(add, KV_ATTN_LOG2E, s[h]) : s[h];
            }
        }
#pragma unroll
        for (int b = 0; b < n_block; ++b) {
            kv_attn_keep_order();
            kv_attn_ready(keys[b].q);
            uint32_t x[8];
            const float d = keys[b].unpack(x);
#pragma unroll
            for (int h = 0; h < n_query; ++h) {
                int dot = q_start[h][b];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot = kv_attn_dot(q[h][0][8*b + i], x[i], dot);
                }
                int high = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    high = kv_attn_dot(q[h][1][8*b + i], x[i], high);
                }
                dot += 256*high;
                s[h] = fmaf((float) dot, d*q_scale[h][b], s[h]);
                kv_attn_ready(s[h]);
            }
        }
        float w[n_query];
#pragma unroll
        for (int h = 0; h < n_query; ++h) {
            const float now  = fmaxf(top[h], kv_attn_max(s[h]));
            const float less = kv_attn_exp2(top[h] - now);
            top[h]  = now;
            w[h]    = kv_attn_exp2(s[h] - now);
            sum[h]  = fmaf(sum[h], less, w[h]);
            off[h] *= less;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[h][j] *= less;
            }
        }

        // the values: a lane per 8 columns
        constexpr int n_near = D == 256 ? 1 : 8; // steps that may mix
#pragma unroll
        for (int step0 = 0; step0 < n_lanes; step0 += n_near) {
            if (step0 > 0 && step0 % n_steps == 0) {
#pragma unroll
                for (int i = 0; i < n_steps; ++i) {
                    values[i].load(v_rows + (step0 + i)*a.v_row + v_lane, lane % 4);
                }
                kv_attn_keep_order();
            }
#pragma unroll
            for (int i = 0; i < n_near; ++i) {
                kv_attn_ready(values[step0 % n_steps + i].q);
            }
#pragma unroll
            for (int i = 0; i < n_near; ++i) {
                float x[8];
                const float d = values[step0 % n_steps + i].unpack(x, lane % 4);
#pragma unroll
                for (int h = 0; h < n_query; ++h) {
                    const float f = kv_attn_pick<D>(w[h], step0 + i)*d;
                    off[h] += f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[h][j] = fmaf(f, x[j], acc[h][j]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < n_query; ++h) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    kv_attn_ready(acc[h][j]);
                }
            }
        }
    }

    const size_t job = (size_t(stream)*a.n_kv_head + kv_head)*a.n_rep*a.n_token + blockIdx.y*n_query;
#pragma unroll
    for (int h = 0; h < n_query; ++h) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[h][j] = fmaf(-(float) kv_attn_type<type>::offset, off[h], acc[h][j]);
#pragma unroll
            for (int l = n_lanes; l < 32; l *= 2) {
                acc[h][j] += kv_attn_other(acc[h][j], l);
            }
        }
        const size_t i = (job + h)*a.n_parts + part;
        if (lane < n_lanes) {
            // half bytes: 16 columns between the first and last four
            constexpr bool bytes = type == GGML_TYPE_Q8_0;
            float4 * res = (float4 *) (a.parts + i*D) + (bytes ? 2*lane : lane/4*8 + lane%4);
            res[0]             = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
            res[bytes ? 1 : 4] = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
        }
        sum[h] = kv_attn_sum_lanes(sum[h]);
        if (lane == h) {
            a.tops[i] = make_float2(top[h], sum[h]);
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // RDNA4
}

// block: 32 columns, head of its KV head, token and KV head
static __global__ void kv_attn_sum(const kv_attn_args a, const int D) {
#ifdef RDNA4
    const int lane    = threadIdx.x;
    const int kv_head = blockIdx.z % a.n_kv_head;
    const int job     = blockIdx.z / a.n_kv_head;
    const int head    = kv_head*a.n_rep + blockIdx.y;
    const int column  = 32*blockIdx.x + lane;

    const size_t   query = (size_t(job/a.n_token)*a.n_kv_head + kv_head)*a.n_rep*a.n_token + (job % a.n_token)*a.n_rep + blockIdx.y;
    const float  * parts = a.parts + query*a.n_parts*D + column;
    const float2 * tops  = a.tops + query*a.n_parts;

    float top[KV_ATTN_PARTS/32];
    float sum[KV_ATTN_PARTS/32];
    float most = a.sinks ? a.sinks[head]*KV_ATTN_LOG2E : -FLT_MAX/2.0f;
    const float sink = most;
#pragma unroll
    for (int i = 0; i < KV_ATTN_PARTS/32; ++i) {
        const int p = 32*i + lane;
        top[i] = -FLT_MAX/2.0f;
        sum[i] = 0.0f;
        if (p < a.n_parts) {
            top[i] = tops[p].x;
            sum[i] = tops[p].y;
        }
        most = fmaxf(most, top[i]);
    }
    most = kv_attn_max(most);
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < KV_ATTN_PARTS/32; ++i) {
        top[i] = kv_attn_exp2(top[i] - most); // now a factor
        total  = fmaf(top[i], sum[i], total);
    }
    total = kv_attn_sum_lanes(total) + (a.sinks ? kv_attn_exp2(sink - most) : 0.0f);

    float res = 0.0f;
    for (int i = 0; 32*i < a.n_parts; ++i) {
        float x[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            x[j] = parts[size_t(min(32*i + j, a.n_parts - 1))*D];
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            res = fmaf(__uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(top[i]), j)), x[j], res);
        }
    }
    a.dst[(size_t(job)*a.n_kv_head*a.n_rep + head)*D + column] = total > 0.0f ? res/total : 0.0f;
#else
    GGML_UNUSED(a);
    GGML_UNUSED(D);
    NO_DEVICE_CODE;
#endif // RDNA4
}

typedef void (* kv_attn_kernel)(const kv_attn_args a);

template <ggml_type type, int D>
static kv_attn_kernel kv_attn_get(int n_query, bool has_bias) {
    switch (n_query) {
        case 1:  return has_bias ? kv_attn_parts<type, D, 1, true> : kv_attn_parts<type, D, 1, false>;
        case 2:  return has_bias ? kv_attn_parts<type, D, 2, true> : kv_attn_parts<type, D, 2, false>;
        case 3:  return has_bias ? kv_attn_parts<type, D, 3, true> : kv_attn_parts<type, D, 3, false>;
        default: return has_bias ? kv_attn_parts<type, D, 4, true> : kv_attn_parts<type, D, 4, false>;
    }
}

template <ggml_type type>
static kv_attn_kernel kv_attn_get(int64_t D, int n_query, bool has_bias) {
    switch (D) {
        case 64:  return kv_attn_get<type, 64> (n_query, has_bias);
        case 128: return kv_attn_get<type, 128>(n_query, has_bias);
        case 256: return kv_attn_get<type, 256>(n_query, has_bias);
        default:  return nullptr;
    }
}

bool ggml_cuda_kv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const bool          has_bias = ggml_flash_attn_ext_bias_is_indexed(dst);

    float params[3]; // scale, ALiBi, softcap
    memcpy(params, dst->op_params, sizeof(params));
    const int64_t n_token = q->ne[1];
    if (!ctx.gemv || n_token > GGML_CUDA_GEMV_TOKENS || k->type != v->type ||
            k->ne[0] != v->ne[0] || k->ne[0] != q->ne[0] || k->ne[1] % 32 != 0 ||
            q->type != GGML_TYPE_F32 || !mask || mask->type != GGML_TYPE_F16 ||
            dst->src[5] || (dst->src[6] && !has_bias) || params[1] != 0.0f || params[2] != 0.0f) {
        return false;
    }
    // one or two heads per KV head: tokens are put together too
    const int64_t n_rep   = q->ne[2]/k->ne[2];
    int           n_query = 4;
    while ((n_rep > 2 ? n_rep : n_rep*n_token) % n_query != 0) {
        n_query--;
    }
    const kv_attn_kernel kernel =
        k->type == GGML_TYPE_Q8_0 ? kv_attn_get<GGML_TYPE_Q8_0>(k->ne[0], n_query, has_bias) :
        k->type == GGML_TYPE_Q5_0 ? kv_attn_get<GGML_TYPE_Q5_0>(k->ne[0], n_query, has_bias) :
        k->type == GGML_TYPE_Q4_0 ? kv_attn_get<GGML_TYPE_Q4_0>(k->ne[0], n_query, has_bias) : nullptr;
    if (!kernel) {
        return false;
    }

    kv_attn_args a = {};
    a.q           = (const float *) q->data;
    a.k           = (const char  *) k->data;
    a.v           = (const char  *) v->data;
    a.mask        = (const half *) mask->data;
    a.bias        = has_bias ? (const float   *) dst->src[6]->data : nullptr;
    a.bias_idxs   = has_bias ? (const int32_t *) dst->src[7]->data : nullptr;
    a.sinks       = sinks ? (const float *) sinks->data : nullptr;
    a.dst         = (float *) dst->data;
    a.q_token     = q->nb[1]/sizeof(float);
    a.q_head      = q->nb[2]/sizeof(float);
    a.q_stream    = q->nb[3]/sizeof(float);
    a.k_row       = k->nb[1];
    a.k_head      = k->nb[2];
    a.k_stream    = k->nb[3];
    a.v_row       = v->nb[1];
    a.v_head      = v->nb[2];
    a.v_stream    = v->nb[3];
    a.mask_token  = mask->nb[1]/sizeof(half);
    a.mask_head   = mask->ne[2] > 1 ? mask->nb[2]/sizeof(half) : 0;
    a.mask_stream = mask->ne[3] > 1 ? mask->nb[3]/sizeof(half) : 0;
    a.n_bins      = has_bias ? dst->src[6]->ne[0] : 0;
    a.bias_token  = has_bias ? dst->src[6]->ne[0]*dst->src[6]->ne[1] : 0;
    a.scale       = params[0];
    a.n_rows      = (int) k->ne[1];
    a.n_kv_head   = (int) k->ne[2];
    a.n_rep       = (int) n_rep;
    a.n_token     = (int) n_token;
    // enough waves for the GPU also with few KV heads
    int n_parts = 64;
    while (n_parts < KV_ATTN_PARTS && n_parts*a.n_kv_head < 256) {
        n_parts *= 2;
    }
    a.n_rows_part = 32*((a.n_rows/32 + n_parts - 1)/n_parts);
    a.n_parts     = (a.n_rows + a.n_rows_part - 1)/a.n_rows_part;

    const int64_t D         = k->ne[0];
    const int64_t n_stream  = q->ne[3];
    const size_t  n_results = (size_t) n_stream*q->ne[2]*n_token*a.n_parts;
    ggml_cuda_pool_alloc<float>  parts(ctx.pool(), n_results*D);
    ggml_cuda_pool_alloc<float2> tops (ctx.pool(), n_results);
    a.parts = parts.ptr;
    a.tops  = tops.ptr;
    ggml_cuda_kernel_launch_params launch = { dim3(a.n_kv_head, n_rep*n_token/n_query, a.n_parts*n_stream), dim3(32, 1, 1), 0, ctx.stream() };
    ggml_cuda_kernel_launch(kernel, launch, a);
    launch = { dim3(D/32, n_rep, a.n_kv_head*n_token*n_stream), dim3(32, 1, 1), 0, ctx.stream() };
    ggml_cuda_kernel_launch(kv_attn_sum, launch, a, (int) D);
    ctx.tuned.n_gemv++;
    return true;
}

#else

bool ggml_cuda_kv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
}

#endif // GGML_USE_HIP
