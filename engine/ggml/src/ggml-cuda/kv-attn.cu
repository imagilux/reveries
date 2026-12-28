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
    int     n_mask_head;

    // recall: the same rows in RAM, in 8 bits
    const char * full_k;
    const char * full_v;
    int64_t      full_row; // bytes, with all KV heads
    float        share;    // log2, of the attention of a query
    float      * steps;    // [query][rows/32]: largest scores
    float      * more;     // [query][D + 1]: values, sum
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

// llama.cpp adds these up in 16 bits, which loses the many
// small weights of a long text
template <> struct kv_attn_type<GGML_TYPE_F16> {
    static constexpr int size   = 64;
    static constexpr int offset = 0;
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

typedef _Float16 kv_attn_half2 __attribute__((ext_vector_type(2)));

// two products of 16 bits, their sum has 32
static __device__ __forceinline__ float kv_attn_dot(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(kv_attn_half2, a), __builtin_bit_cast(kv_attn_half2, b), c, false);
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

template <>
struct kv_attn_keys<GGML_TYPE_F16> {
    kv_attn_words<16> q;

    __device__ __forceinline__ void load(const char * p) {
        q = kv_attn_load<16>(p);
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

template <>
struct kv_attn_values<GGML_TYPE_F16> {
    kv_attn_words<4> q;

    __device__ __forceinline__ void load(const char * p, int i) {
        q = kv_attn_load<4>(p + i*sizeof(q));
    }

    __device__ __forceinline__ float unpack(float (&x)[8], int) const {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const kv_attn_half2 y = __builtin_bit_cast(kv_attn_half2, q.w[j]);
            x[2*j]     = y.x;
            x[2*j + 1] = y.y;
        }
        return 1.0f;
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

// the first query of a KV head among all results
static __device__ __forceinline__ size_t kv_attn_job(const kv_attn_args & a, int stream, int kv_head) {
    return (size_t(stream)*a.n_kv_head + kv_head)*a.n_rep*a.n_token;
}

// a query in 16 bits, with one scale for 32 values: 8 bits
// would add a tenth of the error that keys in 5 bits have
template <ggml_type type, int D>
static __device__ __forceinline__ void kv_attn_query(const float * src, float scale, int lane,
        uint32_t (&q)[2][D/4], float (&q_scale)[D/32], int (&q_start)[D/32]) {
    constexpr float q_most = 127.0f*256.0f;
#pragma unroll
    for (int i0 = 0; i0 < D/4; i0 += 32) {
        const int i = i0 + lane;
        if (i >= D/4) {
            break;
        }
        const float4 x4 = *(const float4 *) (src + 4*i);
        const float x[4] = { x4.x, x4.y, x4.z, x4.w };
        if constexpr (type == GGML_TYPE_F16) {
            // the first two, the last two
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const kv_attn_half2 y = { (_Float16) (x[2*j]*scale*KV_ATTN_LOG2E), (_Float16) (x[2*j + 1]*scale*KV_ATTN_LOG2E) };
                q[j][i] = __builtin_bit_cast(uint32_t, y);
            }
            continue;
        }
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
        q[0][i] = low;
        q[1][i] = high;
        const int   some = kv_attn_dot(low, 0x01010101u, 0) + 256*kv_attn_dot(high, 0x01010101u, 0);
        const float all  = kv_attn_sum_lanes<8>((float) some);
        if (lane % 8 == 0) {
            q_scale[i/8] = most*(1.0f/q_most)*scale*KV_ATTN_LOG2E;
            q_start[i/8] = type == GGML_TYPE_Q8_0 ? 0 : -kv_attn_type<type>::offset*(int) all;
        }
    }
}

// the largest score of a query and the sum of its weights.
// top: of 8 parts per lane, becomes their factor
static __device__ __forceinline__ float kv_attn_total(const kv_attn_args & a, const float2 * tops, float sink, int lane,
        float (&top)[KV_ATTN_PARTS/32], float & most) {
    float sum[KV_ATTN_PARTS/32];
    most = sink;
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
    return kv_attn_sum_lanes(total) + (a.sinks ? kv_attn_exp2(sink - most) : 0.0f);
}

#endif // RDNA4

// tk, tv: the formats of K and V
template <ggml_type tk, ggml_type tv, int D, int n_query, bool has_bias, bool recall>
__launch_bounds__(32, 1)
static __global__ void kv_attn_parts(const kv_attn_args a) {
#ifdef RDNA4
    static_assert(D == 64 || D == 128 || D == 256, "bad head size");
    constexpr int   k_size  = kv_attn_type<tk>::size;
    constexpr int   v_size  = kv_attn_type<tv>::size;
    constexpr int   n_block = D/32;
    constexpr int   n_lanes = D/8; // that share a row of values

    const int lane    = threadIdx.x;
    const int kv_head = blockIdx.x;
    const int part    = blockIdx.z % a.n_parts;
    const int stream  = blockIdx.z / a.n_parts;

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
        mask[h] = a.mask + stream*a.mask_stream + head % a.n_mask_head*a.mask_head + token*a.mask_token;
        if (has_bias) {
            const int64_t job = stream*a.n_token + token;
            bias[h] = a.bias + job*a.bias_token + head*a.n_bins;
            bins[h] = a.bias_idxs + job*a.n_rows;
        }
        kv_attn_query<tk, D>(a.q + stream*a.q_stream + token*a.q_token + head*a.q_head, a.scale, lane, q[h], q_scale[h], q_start[h]);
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
    const uint32_t v_lane = (lane & ~(n_lanes - 1))*a.v_row + lane % n_lanes/4*v_size;

    // recall: a lane per query stores the largest score of 32 rows
    float * step_tops = recall ? a.steps + (kv_attn_job(a, stream, kv_head) + blockIdx.y*n_query + lane % n_query)*size_t(a.n_rows/32) : nullptr;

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
        constexpr int n_keys = tk == GGML_TYPE_F16 && D == 256 ? n_block/2 : n_block; // read at once
        kv_attn_keys<tk> keys[n_keys];
        const char * k_rows = k + size_t(r0)*a.k_row;
#pragma unroll
        for (int b = 0; b < n_keys; ++b) {
            keys[b].load(k_rows + b*k_size + k_lane);
        }
        constexpr int n_steps = D == 256 ? n_lanes/2 : n_lanes; // read at once
        kv_attn_values<tv> values[n_steps];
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
            kv_attn_keys<tk> & key = keys[b % n_keys];
            if (b > 0 && b % n_keys == 0) {
#pragma unroll
                for (int i = 0; i < n_keys; ++i) {
                    keys[i].load(k_rows + (b + i)*k_size + k_lane);
                }
            }
            kv_attn_keep_order();
            kv_attn_ready(key.q);
            if constexpr (tk == GGML_TYPE_F16) {
#pragma unroll
                for (int h = 0; h < n_query; ++h) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s[h] = kv_attn_dot(q[h][0][8*b + i], key.q.w[2*i],     s[h]);
                        s[h] = kv_attn_dot(q[h][1][8*b + i], key.q.w[2*i + 1], s[h]);
                    }
                    kv_attn_ready(s[h]);
                }
            } else {
                uint32_t x[8];
                const float d = key.unpack(x);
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
        }
        float w[n_query];
        float mine = 0.0f;
#pragma unroll
        for (int h = 0; h < n_query; ++h) {
            const float here = kv_attn_max(s[h]);
            if (recall) {
                mine = lane == h ? here : mine;
            }
            const float now  = fmaxf(top[h], here);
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

        if (recall && lane < n_query) {
            step_tops[r0/32] = mine;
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

    const size_t job = kv_attn_job(a, stream, kv_head) + blockIdx.y*n_query;
#pragma unroll
    for (int h = 0; h < n_query; ++h) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[h][j] = fmaf(-(float) kv_attn_type<tv>::offset, off[h], acc[h][j]);
#pragma unroll
            for (int l = n_lanes; l < 32; l *= 2) {
                acc[h][j] += kv_attn_other(acc[h][j], l);
            }
        }
        const size_t i = (job + h)*a.n_parts + part;
        if (lane < n_lanes) {
            // half bytes: 16 columns between the first and last four
            constexpr bool bytes = tv == GGML_TYPE_Q8_0 || tv == GGML_TYPE_F16;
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

// Recall, after the idea of HorizonKV: all rows are on the GPU
// in few bits, and in RAM in 8. The rows with more than a
// certain share of a query's attention are read from RAM, and
// what they change is added to the sums. A block per query, so
// a token gets the same numbers alone and beside others.
//
// Keys need more bits than values: their error is in the
// exponent of a weight

#define KV_RECALL_K GGML_TYPE_Q5_0
#define KV_RECALL_V GGML_TYPE_Q4_0
#define KV_RECALL_SHARE 1024 // at least 1/1024: so many rows at most
#define KV_RECALL_WORDS 1024 // for 32 steps of 32 rows each
#define KV_RECALL_WAVES 16
#define KV_RECALL_TOKENS 32

#ifdef RDNA4

// sums over this lane and the ones before it
static __device__ __forceinline__ int kv_attn_scan(int x, int lane) {
    const auto from = [](int x, uint32_t low, uint32_t high) {
        return (int) __builtin_amdgcn_permlane16((uint32_t) x, (uint32_t) x, low, high, true, false);
    };
    int y = from(x, 0x66442200u, 0xEECCAA88u);
    x += lane & 1 ? y : 0;
    y = from(x, 0x55551111u, 0xDDDD9999u);
    x += lane & 2 ? y : 0;
    y = from(x, 0x33333333u, 0xBBBBBBBBu);
    x += lane & 4 ? y : 0;
    y = from(x, 0x77777777u, 0x77777777u);
    x += lane & 8 ? y : 0;
    y = (int) __builtin_amdgcn_readlane((uint32_t) x, 15);
    x += lane & 16 ? y : 0;
    return x;
}

// put(place, word, bit, place in the word) for each bit that is
// set, in their order; returns how many there are
template <typename F>
static __device__ __forceinline__ int kv_attn_number(const uint32_t * words, int n, int lane, F put) {
    int total = 0;
    for (int w0 = 0; w0 < n; w0 += 32) {
        const int w     = w0 + lane;
        uint32_t  bits  = w < n ? words[w] : 0;
        const int count = __builtin_popcount(bits);
        const int upto  = kv_attn_scan(count, lane);
        for (int i = 0; bits != 0; ++i) {
            const int bit = __ffs(bits) - 1;
            bits &= bits - 1;
            put(total + upto - count + i, w, bit, i);
        }
        total += (int) __builtin_amdgcn_readlane((uint32_t) upto, 31);
    }
    return total;
}

#endif // RDNA4

template <int D, bool has_bias>
__launch_bounds__(32*KV_RECALL_WAVES, 1)
static __global__ void kv_attn_recall(const kv_attn_args a) {
#ifdef RDNA4
    constexpr int n_block   = D/32;
    constexpr int k_size    = kv_attn_type<KV_RECALL_K>::size;
    constexpr int v_size    = kv_attn_type<KV_RECALL_V>::size;
    constexpr int size_full = kv_attn_type<GGML_TYPE_Q8_0>::size;

    __shared__ uint32_t q[2][D/4];
    __shared__ float    q_scale[n_block];
    __shared__ int      q_start[n_block];
    __shared__ uint32_t words[KV_RECALL_WORDS];
    __shared__ uint32_t steps[KV_RECALL_SHARE];
    __shared__ uint32_t rows [KV_RECALL_SHARE];
    __shared__ uint16_t from [KV_RECALL_SHARE]; // where a step has its rows in found
    __shared__ uint16_t place[KV_RECALL_SHARE]; // where a row is in found
    __shared__ float2   found[KV_RECALL_SHARE]; // score, its part from mask and bias
    __shared__ float    sums[KV_RECALL_WAVES][D];
    __shared__ float    sums_w[KV_RECALL_WAVES];
    __shared__ int      count;
    __shared__ int      n_found;

    const int lane = threadIdx.x % 32;
    const int wave = threadIdx.x / 32;

    const int query   = blockIdx.x; // as in kv_attn_job
    const int n_per   = a.n_rep*a.n_token;
    const int kv_head = query / n_per % a.n_kv_head;
    const int stream  = query / n_per / a.n_kv_head;
    const int token   = query % n_per / a.n_rep;
    const int head    = query % a.n_rep + kv_head*a.n_rep;

    const float * q_ptr = a.q + stream*a.q_stream + token*a.q_token + head*a.q_head;
    if (wave == 0) {
        kv_attn_query<KV_RECALL_K, D>(q_ptr, a.scale, lane, q, q_scale, q_start);
        if (lane == 0) {
            n_found = 0;
        }
    }
    // the lane's 8 columns
    const bool some_columns = lane < D/8;
    float qs[8] = {};
    if (some_columns) {
        const float4 x0 = ((const float4 *) q_ptr)[2*lane];
        const float4 x1 = ((const float4 *) q_ptr)[2*lane + 1];
        const float x[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qs[j] = x[j]*a.scale*KV_ATTN_LOG2E;
        }
    }

    // the score that a row needs
    float top[KV_ATTN_PARTS/32];
    float most;
    const float total = kv_attn_total(a, a.tops + size_t(query)*a.n_parts, a.sinks ? a.sinks[head]*KV_ATTN_LOG2E : -FLT_MAX/2.0f, lane, top, most);
    const float least = most + log2f(total) + a.share;

    // the steps with such a row
    const int n_steps = a.n_rows/32;
    const float * step_tops = a.steps + size_t(query)*n_steps;
    constexpr int n_ahead = 8; // read at once
    for (int w0 = wave; 32*w0 < n_steps; w0 += KV_RECALL_WAVES*n_ahead) {
        float x[n_ahead];
#pragma unroll
        for (int i = 0; i < n_ahead; ++i) {
            x[i] = step_tops[min(32*(w0 + KV_RECALL_WAVES*i) + lane, n_steps - 1)];
        }
        kv_attn_keep_order();
#pragma unroll
        for (int i = 0; i < n_ahead; ++i) {
            const int      w    = w0 + KV_RECALL_WAVES*i;
            const uint32_t bits = __builtin_amdgcn_ballot_w32(32*w + lane < n_steps && x[i] > least);
            if (lane == 0 && 32*w < n_steps) {
                words[w] = bits;
            }
        }
    }
    __syncthreads();
    if (wave == 0) {
        const int n = kv_attn_number(words, (n_steps + 31)/32, lane, [&](int at, int w, int bit, int) {
            if (at < KV_RECALL_SHARE) {
                steps[at] = 32*w + bit;
            }
        });
        if (lane == 0) {
            count = min(n, KV_RECALL_SHARE);
        }
    }
    __syncthreads();
    const int n_used = count;

    // score their rows again: a lane per row
    const half    * mask = a.mask + stream*a.mask_stream + head % a.n_mask_head*a.mask_head + token*a.mask_token;
    const int64_t   job  = stream*a.n_token + token;
    const float   * bias = has_bias ? a.bias + job*a.bias_token + head*a.n_bins : nullptr;
    const int32_t * bins = has_bias ? a.bias_idxs + job*a.n_rows : nullptr;
    const char    * k    = a.k + stream*a.k_stream + kv_head*a.k_head;
    const char    * v    = a.v + stream*a.v_stream + kv_head*a.v_head;

    constexpr int n_near = 4; // steps, read at once
    for (int e0 = wave; e0 < n_used; e0 += KV_RECALL_WAVES*n_near) {
        half    m  [n_near];
        int32_t bin[n_near];
        kv_attn_keys<KV_RECALL_K> keys[n_near][n_block];
#pragma unroll
        for (int i = 0; i < n_near; ++i) {
            const int row = 32*steps[min(e0 + KV_RECALL_WAVES*i, n_used - 1)] + lane;
            m[i] = mask[row];
            if (has_bias) {
                bin[i] = bins[row];
            }
#pragma unroll
            for (int b = 0; b < n_block; ++b) {
                keys[i][b].load(k + size_t(row)*a.k_row + b*k_size);
            }
        }
        kv_attn_keep_order();
#pragma unroll
        for (int i = 0; i < n_near; ++i) {
            const int e = e0 + KV_RECALL_WAVES*i;
            if (e >= n_used) {
                break;
            }
            float base = __half2float(m[i])*KV_ATTN_LOG2E;
            if (has_bias) {
                const bool  use = bin[i] >= 0 && bin[i] < a.n_bins;
                const float add = bias[use ? bin[i] : 0];
                base = use ? fmaf(add, KV_ATTN_LOG2E, base) : base;
            }
            float s = base;
#pragma unroll
            for (int b = 0; b < n_block; ++b) {
                uint32_t x[8];
                const float d = keys[i][b].unpack(x);
                int dot  = q_start[b];
                int high = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot  = kv_attn_dot(q[0][8*b + j], x[j], dot);
                    high = kv_attn_dot(q[1][8*b + j], x[j], high);
                }
                dot += 256*high;
                s = fmaf((float) dot, d*q_scale[b], s);
            }
            const bool     some = s > least;
            const uint32_t bits = __builtin_amdgcn_ballot_w32(some);
            int at = 0;
            if (lane == 0) {
                at = atomicAdd(&n_found, (int) __builtin_popcount(bits));
                words[e] = bits;
                from[e]  = (uint16_t) at;
            }
            at = (int) __builtin_amdgcn_readfirstlane((uint32_t) at) + (int) __builtin_amdgcn_mbcnt_lo(bits, 0);
            if (some && at < KV_RECALL_SHARE) {
                found[at] = make_float2(s, base);
            }
        }
    }
    __syncthreads();
    if (wave == 0) {
        const int n = kv_attn_number(words, n_used, lane, [&](int at, int w, int bit, int i) {
            if (at < KV_RECALL_SHARE) {
                rows[at]  = 32*steps[w] + bit;
                place[at] = (uint16_t) min(from[w] + i, KV_RECALL_SHARE - 1);
            }
        });
        if (lane == 0) {
            count = min(n, KV_RECALL_SHARE);
        }
    }
    __syncthreads();
    const int n_rows = count;

    // read them in 8 bits: a lane per 8 columns
    const char * full_k = a.full_k + size_t(kv_head)*n_block*size_full + lane/4*size_full;
    const char * full_v = a.full_v + size_t(kv_head)*n_block*size_full + lane/4*size_full;
    float acc[8] = {};
    float more_w = 0.0f;
    constexpr int n_batch = 8;
    for (int i0 = wave; i0 < n_rows; i0 += KV_RECALL_WAVES*n_batch) {
        float2 old[n_batch];
        kv_attn_values<GGML_TYPE_Q8_0> k8[n_batch];
        kv_attn_values<KV_RECALL_V>    v_low[n_batch];
        kv_attn_words<1> v8[n_batch][3]; // scale, 4 columns, 4 columns
#pragma unroll
        for (int i = 0; i < n_batch; ++i) {
            const int at  = min(i0 + KV_RECALL_WAVES*i, n_rows - 1);
            const int row = rows[at];
            old[i] = found[place[at]];
            if (some_columns) {
                k8[i].load(full_k + row*a.full_row, lane % 4);
                const char * p = full_v + row*a.full_row;
                v8[i][0] = kv_attn_load<1>(p);
                v8[i][1] = kv_attn_load<1>(p + 2  + 4*(lane % 4));
                v8[i][2] = kv_attn_load<1>(p + 18 + 4*(lane % 4));
                v_low[i].load(v + size_t(row)*a.v_row + lane/4*v_size, lane % 4);
            }
        }
        kv_attn_keep_order();
#pragma unroll
        for (int i = 0; i < n_batch; ++i) {
            if (i0 + KV_RECALL_WAVES*i >= n_rows) {
                break;
            }
            float x[8];
            float d   = k8[i].unpack(x, lane % 4);
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(qs[j], x[j] - 128.0f, dot);
            }
            dot = some_columns ? dot*d : 0.0f;
            const float s   = old[i].y + kv_attn_sum_lanes(dot);
            const float now = kv_attn_exp2(s - most);
            const float was = kv_attn_exp2(old[i].x - most);
            more_w += now - was;

            const float d0 = v_low[i].unpack(x, lane % 4)*was;
            const float d8 = kv_attn_scale(v8[i][0].w[0])*now;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float y = (float) (int8_t) (v8[i][1 + j/4].w[0] >> (8*(j % 4)));
                acc[j] = fmaf(d8, y, acc[j]);
                acc[j] = fmaf(-d0, x[j] - (float) kv_attn_type<KV_RECALL_V>::offset, acc[j]);
            }
        }
    }
    if (some_columns) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sums[wave][lane/4*32 + lane%4*4 + j%4 + (j < 4 ? 0 : 16)] = acc[j];
        }
    }
    if (lane == 0) {
        sums_w[wave] = more_w;
    }
    __syncthreads();
    if (threadIdx.x <= D) {
        const int c = threadIdx.x;
        float x = 0.0f;
#pragma unroll
        for (int w = 0; w < KV_RECALL_WAVES; ++w) {
            x += c < D ? sums[w][c % D] : sums_w[w];
        }
        a.more[size_t(query)*(D + 1) + c] = x;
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
    float most;
    float total = kv_attn_total(a, tops, a.sinks ? a.sinks[head]*KV_ATTN_LOG2E : -FLT_MAX/2.0f, lane, top, most);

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
    if (a.more) {
        const float * more = a.more + query*(D + 1);
        res   += more[column];
        total += more[D];
    }
    a.dst[(size_t(job)*a.n_kv_head*a.n_rep + head)*D + column] = total > 0.0f ? res/total : 0.0f;
#else
    GGML_UNUSED(a);
    GGML_UNUSED(D);
    NO_DEVICE_CODE;
#endif // RDNA4
}

typedef void (* kv_attn_kernel)(const kv_attn_args a);

template <ggml_type tk, ggml_type tv, int D, bool recall>
static kv_attn_kernel kv_attn_get(int n_query, bool has_bias) {
    switch (n_query) {
        case 1:  return has_bias ? kv_attn_parts<tk, tv, D, 1, true, recall> : kv_attn_parts<tk, tv, D, 1, false, recall>;
        case 2:  return has_bias ? kv_attn_parts<tk, tv, D, 2, true, recall> : kv_attn_parts<tk, tv, D, 2, false, recall>;
        case 3:  return has_bias ? kv_attn_parts<tk, tv, D, 3, true, recall> : kv_attn_parts<tk, tv, D, 3, false, recall>;
        default: return has_bias ? kv_attn_parts<tk, tv, D, 4, true, recall> : kv_attn_parts<tk, tv, D, 4, false, recall>;
    }
}

template <ggml_type tk, ggml_type tv = tk, bool recall = false>
static kv_attn_kernel kv_attn_get(int64_t D, int n_query, bool has_bias) {
    switch (D) {
        case 64:  return kv_attn_get<tk, tv, 64,  recall>(n_query, has_bias);
        case 128: return kv_attn_get<tk, tv, 128, recall>(n_query, has_bias);
        case 256: return kv_attn_get<tk, tv, 256, recall>(n_query, has_bias);
        default:  return nullptr;
    }
}

static kv_attn_kernel kv_attn_get_recall(int64_t D, bool has_bias) {
    switch (D) {
        case 64:  return has_bias ? kv_attn_recall<64,  true> : kv_attn_recall<64,  false>;
        case 128: return has_bias ? kv_attn_recall<128, true> : kv_attn_recall<128, false>;
        case 256: return has_bias ? kv_attn_recall<256, true> : kv_attn_recall<256, false>;
        default:  return nullptr;
    }
}

// src: as in FLASH_ATTN_EXT
static bool kv_attn_fits(const ggml_tensor * op, int n_token) {
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const ggml_tensor * mask = op->src[3];
    return q->ne[1] <= n_token &&
        k->ne[0] == v->ne[0] && k->ne[0] == q->ne[0] && k->ne[1] % 32 == 0 &&
        q->type == GGML_TYPE_F32 && mask && mask->type == GGML_TYPE_F16;
}

static void kv_attn_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, kv_attn_args & a, kv_attn_kernel kernel, kv_attn_kernel recall, int n_query) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * bias  = dst->src[6];

    a.q           = (const float *) q->data;
    a.k           = (const char  *) k->data;
    a.v           = (const char  *) v->data;
    a.mask        = (const half *) mask->data;
    a.bias        = bias ? (const float   *) bias->data : nullptr;
    a.bias_idxs   = bias ? (const int32_t *) dst->src[7]->data : nullptr;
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
    a.mask_head   = mask->nb[2]/sizeof(half);
    a.n_mask_head = (int) mask->ne[2];
    a.mask_stream = mask->ne[3] > 1 ? mask->nb[3]/sizeof(half) : 0;
    a.n_bins      = bias ? bias->ne[0] : 0;
    a.bias_token  = bias ? bias->ne[0]*bias->ne[1] : 0;
    a.n_rows      = (int) k->ne[1];
    a.n_kv_head   = (int) k->ne[2];
    a.n_rep       = (int) (q->ne[2]/k->ne[2]);
    a.n_token     = (int) q->ne[1];
    // enough waves for the GPU also with few KV heads
    const bool f16     = k->type == GGML_TYPE_F16;
    int        n_parts = f16 ? 32 : 64;
    while (n_parts < KV_ATTN_PARTS && n_parts*a.n_kv_head < (f16 ? 128 : 256)) {
        n_parts *= 2;
    }
    a.n_rows_part = 32*((a.n_rows/32 + n_parts - 1)/n_parts);
    a.n_parts     = (a.n_rows + a.n_rows_part - 1)/a.n_rows_part;

    const int64_t D         = k->ne[0];
    const int64_t n_stream  = q->ne[3];
    const size_t  n_queries = (size_t) n_stream*q->ne[2]*a.n_token;
    ggml_cuda_pool_alloc<float>  parts(ctx.pool(), n_queries*a.n_parts*D);
    ggml_cuda_pool_alloc<float2> tops (ctx.pool(), n_queries*a.n_parts);
    ggml_cuda_pool_alloc<float>  steps(ctx.pool());
    ggml_cuda_pool_alloc<float>  more (ctx.pool());
    a.parts = parts.ptr;
    a.tops  = tops.ptr;
    if (recall) {
        a.steps = steps.alloc(n_queries*(a.n_rows/32));
        a.more  = more.alloc(n_queries*(D + 1));
    }
    ggml_cuda_kernel_launch_params launch = { dim3(a.n_kv_head, a.n_rep*a.n_token/n_query, a.n_parts*n_stream), dim3(32, 1, 1), 0, ctx.stream() };
    ggml_cuda_kernel_launch(kernel, launch, a);
    if (recall) {
        launch = { dim3(n_queries, 1, 1), dim3(32*KV_RECALL_WAVES, 1, 1), 0, ctx.stream() };
        ggml_cuda_kernel_launch(recall, launch, a);
    }
    launch = { dim3(D/32, a.n_rep, a.n_kv_head*a.n_token*n_stream), dim3(32, 1, 1), 0, ctx.stream() };
    ggml_cuda_kernel_launch(kv_attn_sum, launch, a, (int) D);
    ctx.tuned.n_gemv++;
}

// one or two heads per KV head: tokens are put together too
static int kv_attn_n_query(const ggml_tensor * op) {
    const int64_t n_rep   = op->src[0]->ne[2]/op->src[1]->ne[2];
    int           n_query = 4;
    while ((n_rep > 2 ? n_rep : n_rep*op->src[0]->ne[1]) % n_query != 0) {
        n_query--;
    }
    return n_query;
}

bool ggml_cuda_kv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k        = dst->src[1];
    const bool          has_bias = ggml_flash_attn_ext_bias_is_indexed(dst);

    float params[3]; // scale, ALiBi, softcap
    memcpy(params, dst->op_params, sizeof(params));
    if (!ctx.gemv || k->type != dst->src[2]->type || !kv_attn_fits(dst, GGML_CUDA_GEMV_TOKENS) || dst->src[5] || (dst->src[6] && !has_bias) || params[1] != 0.0f || params[2] != 0.0f) {
        return false;
    }
    const int n_query = kv_attn_n_query(dst);
    const kv_attn_kernel kernel =
        k->type == GGML_TYPE_Q8_0 ? kv_attn_get<GGML_TYPE_Q8_0>(k->ne[0], n_query, has_bias) :
        k->type == GGML_TYPE_Q5_0 ? kv_attn_get<GGML_TYPE_Q5_0>(k->ne[0], n_query, has_bias) :
        k->type == GGML_TYPE_Q4_0 ? kv_attn_get<GGML_TYPE_Q4_0>(k->ne[0], n_query, has_bias) :
        k->type == GGML_TYPE_F16  ? kv_attn_get<GGML_TYPE_F16> (k->ne[0], n_query, has_bias) : nullptr;
    if (!kernel) {
        return false;
    }
    kv_attn_args a = {};
    a.scale = params[0];
    kv_attn_run(ctx, dst, a, kernel, nullptr, n_query);
    return true;
}

// a block of 32 values per thread: in 8 bits to RAM, and from
// these numbers in few bits to the GPU. So the CPU can make the
// same few bits from the rows in RAM (ggml_quantize_chunk)
static __global__ void kv_attn_store(const float * k, const float * v, const int64_t * cells, char * full_k, char * full_v, char * low_k, char * low_v,
        const int64_t n, const int n_block) {
#ifdef RDNA4
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= 2*n*n_block) {
        return;
    }
    const bool    is_v = i >= n*n_block;
    const int64_t j    = is_v ? i - n*n_block : i;
    const int64_t row  = j / n_block;
    const int     b    = j % n_block;
    const float4 * src = (const float4 *) ((is_v ? v : k) + j*32);

    float x[32];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float4 y = src[c];
        x[4*c]     = y.x;
        x[4*c + 1] = y.y;
        x[4*c + 2] = y.z;
        x[4*c + 3] = y.w;
    }
    // as in quantize_row_q8_0_ref
    float most = 0.0f;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        most = fmaxf(most, fabsf(x[c]));
    }
    const float d8   = most/127.0f;
    const float inv8 = d8 != 0.0f ? 1.0f/d8 : 0.0f;
    const half  h8   = __float2half(d8);
    const float f8   = __half2float(h8);
    kv_attn_words<8> w8 = {};
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const int y = (int) roundf(x[c]*inv8);
        w8.w[c/4] |= ((uint32_t) y & 0xFF) << (8*(c % 4));
        x[c] = (float) y*f8;
    }
    // as in quantize_row_q5_0_ref and quantize_row_q4_0_ref
    float peak = 0.0f; // with its sign
    most = 0.0f;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        peak = fabsf(x[c]) > most ? x[c] : peak;
        most = fmaxf(most, fabsf(x[c]));
    }
    const int   half0 = is_v ? 8 : 16;
    const float d0    = peak/-half0;
    const float inv0  = d0 != 0.0f ? 1.0f/d0 : 0.0f;
    const float add0  = half0 + 0.5f;
    kv_attn_words<4> w0 = {};
    kv_attn_words<1> w1 = {}; // the fifth bits
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const float    z = x[c]*inv0;
        const uint32_t y = min(2*half0 - 1, (int) (z + add0));
        w0.w[c % 16 / 4] |= (y & 0xF) << (8*(c % 4) + c/16*4);
        w1.w[0]          |= (y >> 4) << c;
    }

    const int64_t cell = cells[row];
    char * p8 = (is_v ? full_v : full_k) + (cell*n_block + b)*kv_attn_type<GGML_TYPE_Q8_0>::size;
    char * p0 = is_v ? low_v + (cell*n_block + b)*kv_attn_type<KV_RECALL_V>::size :
                       low_k + (cell*n_block + b)*kv_attn_type<KV_RECALL_K>::size;
    *(half *) p8 = h8;
    *(kv_attn_words<8> *) (p8 + 2) = w8;
    *(half *) p0 = __float2half(d0 != 0.0f ? d0 : -0.0f); // zeros have -0 there
    if (!is_v) {
        *(kv_attn_words<1> *) (p0 + 2) = w1;
    }
    *(kv_attn_words<4> *) (p0 + (is_v ? 2 : 6)) = w0;
#else
    GGML_UNUSED_VARS(k, v, cells, full_k, full_v, low_k, low_v, n, n_block);
    NO_DEVICE_CODE;
#endif // RDNA4
}

// src: K, V [values, tokens], cells, K and V in few bits
// params: address of K, address of V
bool ggml_cuda_kv_store8_supported(const ggml_tensor * op) {
    for (int i = 0; i < 5; ++i) {
        if (!op->src[i]) {
            return false;
        }
    }
    const ggml_tensor * k = op->src[0];
    const ggml_tensor * v = op->src[1];
    const ggml_tensor * c = op->src[2];
    for (int i : { 3, 4 }) {
        const ggml_tensor * low = op->src[i];
        if (low->type != (i == 3 ? KV_RECALL_K : KV_RECALL_V) || low->ne[0] != k->ne[0] || !ggml_is_contiguous(low)) {
            return false;
        }
    }
    return k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 && ggml_are_same_shape(k, v) && k->ne[0] % 32 == 0 &&
        ggml_is_contiguous(k) && ggml_is_contiguous(v) && c->type == GGML_TYPE_I64 && ggml_is_contiguous(c) && ggml_nelements(c) == ggml_nrows(k);
}

void ggml_cuda_kv_store8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[0];
    int64_t full[2];
    memcpy(full, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(full));
    GGML_ASSERT(full[0] && full[1]);
    const int64_t n       = ggml_nrows(k);
    const int     n_block = (int) (k->ne[0]/32);
    const ggml_cuda_kernel_launch_params launch = { dim3((2*n*n_block + 255)/256, 1, 1), dim3(256, 1, 1), 0, ctx.stream() };
    ggml_cuda_kernel_launch(kv_attn_store, launch, (const float *) k->data, (const float *) dst->src[1]->data, (const int64_t *) dst->src[2]->data,
        (char *) (intptr_t) full[0], (char *) (intptr_t) full[1], (char *) dst->src[3]->data, (char *) dst->src[4]->data, n, n_block);
}

// params: scale, share as 1/n, address of K, address of V
bool ggml_cuda_kv_recall_supported(const ggml_tensor * op) {
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    for (int i : { 0, 1, 2, 3 }) {
        if (!op->src[i]) {
            return false;
        }
    }
    const int64_t D     = k->ne[0];
    const int32_t share = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    return kv_attn_fits(op, KV_RECALL_TOKENS) && k->type == KV_RECALL_K && op->src[2]->type == KV_RECALL_V && (D == 64 || D == 128 || D == 256) &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && op->ne[0] == D && op->ne[1] == q->ne[2] && op->ne[2] == q->ne[1] &&
        q->ne[2] % k->ne[2] == 0 && k->ne[1] <= 1024*KV_RECALL_WORDS && k->ne[3] == 1 && q->ne[3] == 1 &&
        (op->src[6] == nullptr) == (op->src[7] == nullptr) && share >= 1 && share <= KV_RECALL_SHARE;
}

void ggml_cuda_kv_recall(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[1];
    const int32_t * params = &dst->op_params[GGML_INTERNAL_OP_PARAMS];
    int64_t full[2];
    memcpy(full, params + 2, sizeof(full));
    kv_attn_args a = {};
    memcpy(&a.scale, params, sizeof(float));
    a.share    = -log2f((float) params[1]);
    a.full_k   = (const char *) (intptr_t) full[0];
    a.full_v   = (const char *) (intptr_t) full[1];
    a.full_row = ggml_row_size(GGML_TYPE_Q8_0, k->ne[0]*k->ne[2]);
    GGML_ASSERT(a.full_k && a.full_v);

    const int  n_query  = kv_attn_n_query(dst);
    const bool has_bias = dst->src[6] != nullptr;
    kv_attn_run(ctx, dst, a, kv_attn_get<KV_RECALL_K, KV_RECALL_V, true>(k->ne[0], n_query, has_bias), kv_attn_get_recall(k->ne[0], has_bias), n_query);
}

#else

bool ggml_cuda_kv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
}

bool ggml_cuda_kv_store8_supported(const ggml_tensor * op) {
    GGML_UNUSED(op);
    return false;
}

void ggml_cuda_kv_store8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("not for this GPU");
}

bool ggml_cuda_kv_recall_supported(const ggml_tensor * op) {
    GGML_UNUSED(op);
    return false;
}

void ggml_cuda_kv_recall(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("not for this GPU");
}

#endif // GGML_USE_HIP
