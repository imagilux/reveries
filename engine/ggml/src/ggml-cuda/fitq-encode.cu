#include "ggml.h"
#include "ggml-impl.h"
#include "common-context.cuh"
#include "fitq-encode.cuh"

#include <algorithm>
#include <cmath>

// A beam search over the ring of bits of a tile, one work group
// per tile. Each step takes the best KEEP states on, from
// KEEP*2^ks. Finding them costs one look at an eighth of them
// to estimate the limit, and one at all

static __device__ __forceinline__ uint32_t fitq_as_uint(float x) {
    uint32_t res;
    memcpy(&res, &x, 4);
    return res;
}
static __device__ __forceinline__ float fitq_as_float(uint32_t x) {
    float res;
    memcpy(&res, &x, 4);
    return res;
}
static __host__ __device__ constexpr int fitq_log2(int n) {
    return n == 1 ? 0 : 1 + fitq_log2(n/2);
}

struct fitq_cfg {
    int   mode, v, l, ks, f_bits, sc, delta, max_c, n_steps;
    float centre, unit;
    float norm;    // 1/the usual error of a step
    float largest; // value
};

static constexpr int FITQ_NT   = 256;
static constexpr int FITQ_BINS = 1024; // 64 for each doubling of the cost

static __device__ __forceinline__ uint32_t fitq_k0(int ph) {
    return ph == 0 ? 0xA4B0A0D3u : ph == 1 ? 0x56A38BFBu : ph == 2 ? 0x67BC822Du : 0xED744423u;
}
static __device__ __forceinline__ uint32_t fitq_k1(int ph) {
    return ph == 0 ? 0xCA260199u : ph == 1 ? 0xE0A3BAE7u : ph == 2 ? 0x30541CA5u : 0x6764AA37u;
}

static __device__ __forceinline__ int fitq_bin(float cost) {
    const int b = (int) (fitq_as_uint(cost) >> 17) - (123 << 6); // from 2^-4 to 2^12
    return b < 0 ? 0 : b > FITQ_BINS - 1 ? FITQ_BINS - 1 : b;
}

// a limit that lets at most n candidates pass, or one full bin
static __device__ __forceinline__ float fitq_limit(const uint32_t * top, const uint32_t * hist, uint32_t n) {
    uint32_t sum = 0;
    int b = 0;
    while (b < 32 && sum + top[b] <= n) {
        sum += top[b++];
    }
    b *= 32;
    while (b < FITQ_BINS && sum + hist[b] <= n) {
        sum += hist[b++];
    }
    b += sum == 0;
    return b >= FITQ_BINS ? 3.0e38f : fitq_as_float((uint32_t) (b + (123 << 6)) << 17);
}

// the four coarse bytes of a step with 4 weights
template <int MODE> static __device__ __forceinline__ uint32_t fitq_bytes(uint32_t a, uint32_t b) {
    constexpr uint32_t m = 0x0F0F0F0Fu;
    if constexpr (MODE == GGML_FITQ_Q2) {
        return (a & m) + ((a >> 4) & m);
    } else if constexpr (MODE == GGML_FITQ_Q3) {
        return (a & m) + ((a >> 4) & m) + (b & m);
    } else {
        return (a & m) + ((a >> 4) & m) + (b & m) + ((b >> 4) & m);
    }
}

// the error of a step from the tables
template <int MODE, int V> static __device__ __forceinline__ float fitq_cost(const float * tab, uint32_t a, uint32_t b) {
    if constexpr (V == 16) {
        return tab[a & 0xFF] + tab[256 + ((a >> 8) & 0xFF)] + tab[512 + ((a >> 16) & 0xFF)] + tab[768 + (a >> 24)];
    } else if constexpr (V == 8) {
        constexpr uint32_t m = 0x0F0F0F0Fu;
        const uint32_t x = MODE == GGML_FITQ_U4 ? a & m        : (a & m) + ((a >> 4) & m);
        const uint32_t y = MODE == GGML_FITQ_U4 ? (a >> 4) & m : (b & m) + ((b >> 4) & m);
        return tab[x & 0xFF] + tab[64 + ((x >> 8) & 0xFF)] + tab[128 + ((x >> 16) & 0xFF)] + tab[192 + (x >> 24)] +
            tab[256 + (y & 0xFF)] + tab[320 + ((y >> 8) & 0xFF)] + tab[384 + ((y >> 16) & 0xFF)] + tab[448 + (y >> 24)];
    } else {
        const uint32_t x = fitq_bytes<MODE>(a, b);
        return tab[x & 0xFF] + tab[64 + ((x >> 8) & 0xFF)] + tab[128 + ((x >> 16) & 0xFF)] + tab[192 + (x >> 24)];
    }
}

static __device__ __forceinline__ float fitq_best(const fitq_cfg & c, float x, int k, uint32_t * f_best) {
    float best = 3.0e38f;
    for (int f = 0; f < 1 << c.f_bits; f++) {
        const float d = x - ((float) (c.sc*k + c.delta*f) - c.centre)*c.unit;
        if (d*d < best) {
            best = d*d;
            if (f_best) {
                *f_best = f;
            }
        }
    }
    return best;
}

// x: tiles of 256 weights in units of the scale of their row.
// weight: of the 16 columns. back: n_steps*KEEP per tile
template <int MODE, int V, int KEEP>
static __global__ void fitq_encode_kernel(const float * __restrict__ x, const float * __restrict__ weight, uint32_t * __restrict__ words,
         uint32_t * __restrict__ back, const fitq_cfg c, const int n_words) {
    constexpr int CAP  = 2*KEEP;
    constexpr int HASH = 4*KEEP;

    __shared__ float    s_x[256];
    __shared__ float    s_w[16];
    __shared__ float    s_tab[V == 16 ? 1024 : V == 8 ? 512 : 256];
    __shared__ float    s_cost [KEEP];
    __shared__ uint32_t s_state[KEEP]; // the bits that stay
    __shared__ float    l_cost [CAP];
    __shared__ uint32_t l_state[CAP];
    __shared__ uint32_t l_from [CAP];
    __shared__ uint32_t s_hash [HASH];
    __shared__ uint32_t s_hist [FITQ_BINS];
    __shared__ uint32_t s_top  [32]; // of 32 bins each
    __shared__ uint32_t s_path [64];
    __shared__ uint32_t s_n, s_list, s_start;
    __shared__ float    s_cut, s_min;

    const int tid  = threadIdx.x;
    const int tile = blockIdx.x;

    s_x[tid] = x[(size_t) tile*256 + tid];
    if (tid < 16) {
        s_w[tid] = weight ? weight[tid] : 1.0f;
    }

    const int      n_steps = c.n_steps;
    const int      lg      = c.l - c.ks;
    const uint32_t mask_g  = (1u << lg) - 1;
    uint32_t * bk = back + (size_t) tile*n_steps*KEEP;

    // first from the middle, to see with which bits the ring
    // begins best. Then again with this start and end
    for (int run = 0; run < 2; run++) {
        const int roll = run == 0 ? n_steps/2 : 0;
        if (tid == 0) {
            s_n        = 1;
            s_cost [0] = 0.0f;
            s_state[0] = run == 0 ? 0 : s_start;
        }
        __syncthreads();
        const uint32_t start = s_start;

        for (int i = 0; i < n_steps; i++) {
            const int t = (i + roll)%n_steps;
            const uint32_t k0 = fitq_k0(t & 3);
            const uint32_t k1 = fitq_k1(t & 3);

            // the errors of the values of each weight. Without what
            // no value can avoid, else one large weight hides the rest
            const auto beyond = [&](float x) {
                const float d = fabsf(x) - c.largest;
                return d > 0.0f ? d*d : 0.0f;
            };
            if constexpr (V == 16) {
                for (int j = tid; j < 1024; j += FITQ_NT) {
                    float sum = 0.0f;
                    for (int q = 0; q < 4; q++) {
                        const int bits = (j >> 2*q) & 3;
                        const int k    = MODE == GGML_FITQ_TER ? (bits & 1) + (bits >> 1) : bits;
                        const float x  = s_x[t*16 + 4*q + (j >> 8)];
                        const float d  = x - ((float) k - c.centre)*c.unit;
                        sum += (d*d - beyond(x))*s_w[4*q + (j >> 8)];
                    }
                    s_tab[j] = fmaxf(0.0f, sum*c.norm);
                }
            } else {
                for (int j = tid; j < V*64; j += FITQ_NT) {
                    const float x = s_x[t*V + (j >> 6)];
                    const float f = s_w[(t*V + (j >> 6)) & 15]*c.norm;
                    s_tab[j] = (j & 63) <= c.max_c ? fmaxf(0.0f, (fitq_best(c, x, j & 63, nullptr) - beyond(x))*f) : 0.0f;
                }
            }
            for (int j = tid; j < FITQ_BINS; j += FITQ_NT) {
                s_hist[j] = 0;
            }
            for (int j = tid; j < HASH; j += FITQ_NT) {
                s_hash[j] = 0xFFFFFFFFu;
            }
            if (tid < 32) {
                s_top[tid] = 0;
            }
            if (tid == 0) {
                s_list = 0;
                s_min  = 3.0e38f;
            }
            const int n = s_n;

            // the last steps write the bits of the start again
            const int rest    = (n_steps - 1 - i)*c.ks;
            const int n_fixed = run == 1 && rest < lg ? (lg - rest < c.ks ? lg - rest : c.ks) : 0;
            const uint32_t fixed = n_fixed > 0 ? (start >> rest) & ((1u << n_fixed) - 1) : 0;
            const int n_exp   = 1 << (c.ks - n_fixed);
            __syncthreads();

            float cut = 3.0e38f;
            if (n*n_exp > CAP) {
                const int stride = n_exp > 32 ? n_exp/32 : 1;
                for (int j = tid; j < n; j += FITQ_NT) {
                    const uint32_t s0 = (s_state[j] << c.ks) | ((uint32_t) ((j*5 + t)%stride) << n_fixed) | fixed;
                    const float    cj = s_cost[j];
                    uint32_t a = s0*k0;
                    uint32_t b = s0*k1;
                    const uint32_t da = (k0 << n_fixed)*stride;
                    const uint32_t db = (k1 << n_fixed)*stride;
                    for (int e = 0; e < n_exp; e += stride, a += da, b += db) {
                        const int bin = fitq_bin(cj + fitq_cost<MODE, V>(s_tab, a, b));
                        atomicAdd(&s_hist[bin], 1u);
                        atomicAdd(&s_top[bin >> 5], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    // room for doubles and for the error of this look
                    s_cut = fitq_limit(s_top, s_hist, (KEEP*11/8)/stride);
                }
                __syncthreads();
                cut = s_cut;
                for (int j = tid; j < FITQ_BINS; j += FITQ_NT) {
                    s_hist[j] = 0;
                }
                if (tid < 32) {
                    s_top[tid] = 0;
                }
                __syncthreads();
            }

            for (int j = tid; j < n; j += FITQ_NT) {
                const uint32_t s0 = (s_state[j] << c.ks) | fixed;
                const float    cj = s_cost[j];
                uint32_t a = s0*k0;
                uint32_t b = s0*k1;
                const uint32_t da = k0 << n_fixed;
                const uint32_t db = k1 << n_fixed;
                for (int e = 0; e < n_exp; e++, a += da, b += db) {
                    const float cost = cj + fitq_cost<MODE, V>(s_tab, a, b);
                    if (cost < cut) {
                        const uint32_t at = atomicAdd(&s_list, 1u);
                        if (at < CAP) {
                            l_cost [at] = cost;
                            l_state[at] = s0 | ((uint32_t) e << n_fixed);
                            l_from [at] = j;
                        }
                    }
                }
            }
            __syncthreads();

            // of the ones that go on with the same bits only the best
            const int m = s_list < CAP ? s_list : CAP;
            const auto slot_of = [&](uint32_t s) {
                return ((s & mask_g)*0x9E3779B1u) >> (32 - fitq_log2(HASH));
            };
            for (int j = tid; j < m; j += FITQ_NT) {
                atomicMin(&s_hash[slot_of(l_state[j])], ((fitq_as_uint(l_cost[j]) >> 10) << 11) | j);
            }
            __syncthreads();
            for (int j = tid; j < m; j += FITQ_NT) {
                const uint32_t w = s_hash[slot_of(l_state[j])] & 2047;
                if (w != (uint32_t) j && ((l_state[w] ^ l_state[j]) & mask_g) == 0) {
                    l_from[j] |= 0x80000000u;
                } else {
                    const int bin = fitq_bin(l_cost[j]);
                    atomicAdd(&s_hist[bin], 1u);
                    atomicAdd(&s_top[bin >> 5], 1u);
                    atomicMin((uint32_t *) &s_min, fitq_as_uint(l_cost[j]));
                }
            }
            __syncthreads();
            if (tid == 0) {
                s_cut = fitq_limit(s_top, s_hist, KEEP);
                s_n   = 0;
            }
            __syncthreads();
            cut = s_cut;
            const float low = s_min;
            for (int j = tid; j < m; j += FITQ_NT) {
                if ((l_from[j] >> 31) == 0 && l_cost[j] < cut) {
                    const uint32_t at = atomicAdd(&s_n, 1u);
                    if (at < KEEP) {
                        s_cost [at] = l_cost[j] - low;
                        s_state[at] = l_state[j] & mask_g;
                        bk[i*KEEP + at] = l_from[j] | ((l_state[j] & ((1u << c.ks) - 1)) << 16);
                    }
                }
            }
            __syncthreads();
            if (tid == 0 && s_n > KEEP) {
                s_n = KEEP;
            }
            __syncthreads();
        }

        if (tid == 0) {
            int best = 0;
            for (int j = 1; j < (int) s_n; j++) {
                best = s_cost[j] < s_cost[best] ? j : best;
            }
            for (int i = n_steps - 1; i >= 0; i--) {
                const uint32_t b = bk[i*KEEP + best];
                s_path[(i + roll)%n_steps] = b >> 16;
                best = b & 0x3FF;
            }
            if (run == 0) {
                // the bits before step 0
                uint32_t s = 0;
                for (int i = 0; i < 32/c.ks + 1; i++) {
                    const int at = n_steps - 1 - i;
                    if (i*c.ks < 32) {
                        s |= s_path[at] << (i*c.ks);
                    }
                }
                s_start = s & mask_g;
            }
        }
        __syncthreads();
    }

    // the words
    if (tid == 0) {
        uint32_t w[48];
        for (int i = 0; i < n_words; i++) {
            w[i] = 0;
        }
        const int n_bits   = n_steps*c.ks;
        const int n_coarse = (n_bits + 31)/32;
        for (int t = 0; t < n_steps; t++) {
            const uint32_t bits = s_path[t];
            const int at    = t*c.ks;
            const int shift = 32 - (at & 31) - c.ks;
            if (shift >= 0) {
                w[at >> 5] |= bits << shift;
            } else {
                w[at >> 5]       |= bits >> -shift;
                w[(at >> 5) + 1] |= bits << (32 + shift);
            }
        }
        const uint32_t k0[4] = { fitq_k0(0), fitq_k0(1), fitq_k0(2), fitq_k0(3) };
        const uint32_t k1[4] = { fitq_k1(0), fitq_k1(1), fitq_k1(2), fitq_k1(3) };
        for (int t = 0; t < n_steps; t++) {
            const uint32_t s = ggml_fitq_state(w, t, c.ks, c.l, n_bits);
            uint32_t f = 0;
            for (int q = 0; q < V/4; q++) {
                const uint32_t cw = ggml_fitq_coarse(s, t & 3, c.mode, q, k0, k1);
                for (int e = 0; e < 4; e++) {
                    uint32_t f_best = 0;
                    fitq_best(c, s_x[t*V + 4*q + e], (cw >> 8*e) & 0xFF, &f_best);
                    f |= f_best << 8*e;
                }
            }
            uint32_t * u = w + n_coarse;
            if (c.f_bits == 1) {
                u[t >> 3] |= f << (t & 7);
            } else if (c.f_bits == 2) {
                u[t >> 2] |= f << 2*(t & 3);
            } else if (c.f_bits == 4) {
                u[t >> 1] |= f << 4*(t & 1);
            } else if (c.f_bits == 3) {
                u += 3*(t >> 3);
                const int j = t & 7;
                if (j < 6) {
                    u[j >> 1] |= f << 3*(j & 1);
                } else if (j == 6) {
                    u[0] |= (f & 0x03030303u) << 6;
                    u[1] |= (f & 0x04040404u) << 4;
                } else {
                    u[1] |= (f & 0x01010101u) << 7;
                    u[2] |= (f & 0x06060606u) << 5;
                }
            }
        }
        for (int i = 0; i < n_words; i++) {
            words[(size_t) tile*n_words + i] = w[i];
        }
    }
}

template <int KEEP>
static void fitq_encode_launch(const ggml_fitq_code & c, const float * x, const float * weight, uint32_t * words, uint32_t * back, int n_tiles, cudaStream_t stream) {
    fitq_cfg cfg = { c.mode, c.v, c.l, c.ks, c.f_bits, c.sc, c.delta, c.max_c, 256/c.v, c.centre, c.unit, 0.0f, 0.0f };
    cfg.norm    = powf(2.0f, c.words/4.0f)/c.v; // the error of the best possible code: 2^(-2*bits)
    cfg.largest = std::max(c.centre, (float) (c.sc*c.max_c + c.delta*((1 << c.f_bits) - 1)) - c.centre)*c.unit;
    const auto run = [&](auto kernel) {
        kernel<<<n_tiles, FITQ_NT, 0, stream>>>(x, weight, words, back, cfg, c.words);
    };
    switch (c.mode*100 + c.v) {
        case GGML_FITQ_LIN*100 + 16: run(fitq_encode_kernel<GGML_FITQ_LIN, 16, KEEP>); break;
        case GGML_FITQ_TER*100 + 16: run(fitq_encode_kernel<GGML_FITQ_TER, 16, KEEP>); break;
        case GGML_FITQ_U4 *100 +  8: run(fitq_encode_kernel<GGML_FITQ_U4,   8, KEEP>); break;
        case GGML_FITQ_Q2 *100 +  8: run(fitq_encode_kernel<GGML_FITQ_Q2,   8, KEEP>); break;
        case GGML_FITQ_Q2 *100 +  4: run(fitq_encode_kernel<GGML_FITQ_Q2,   4, KEEP>); break;
        case GGML_FITQ_Q3 *100 +  4: run(fitq_encode_kernel<GGML_FITQ_Q3,   4, KEEP>); break;
        case GGML_FITQ_Q4 *100 +  4: run(fitq_encode_kernel<GGML_FITQ_Q4,   4, KEEP>); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

// one tile per block, a thread per weight
static __global__ void fitq_decode_kernel(const uint32_t * __restrict__ w, float * __restrict__ y, const int mode, const int v, const int l, const int ks,
        const int f_bits, const int sc, const int delta, const float centre, const float unit, const int n_words) {
    const uint32_t k0[4] = { fitq_k0(0), fitq_k0(1), fitq_k0(2), fitq_k0(3) };
    const uint32_t k1[4] = { fitq_k1(0), fitq_k1(1), fitq_k1(2), fitq_k1(3) };
    const uint32_t * tile = w + (size_t) blockIdx.x*n_words;
    const int i       = threadIdx.x;
    const int t       = i/v;
    const int n_steps = 256/v;
    const uint32_t s = ggml_fitq_state(tile, t, ks, l, n_steps*ks);
    const uint32_t x = ggml_fitq_coarse(s, t & 3, mode, i%v/4, k0, k1);
    const uint32_t f = ggml_fitq_fine(tile + (n_steps*ks + 31)/32, t, f_bits);
    const int q = sc*((x >> 8*(i%4)) & 0xFF) + delta*((f >> 8*(i%4)) & 0xFF);
    y[(size_t) blockIdx.x*256 + i] = ((float) q - centre)*unit;
}

static const ggml_fitq_code * fitq_code_param(const ggml_tensor * op) {
    const int code = op->op_params[GGML_INTERNAL_OP_PARAMS];
    return code >= 0 && code < GGML_FITQ_N_CODES ? &ggml_fitq_codes[code] : nullptr;
}

bool ggml_cuda_fitq_encode_supported(const ggml_tensor * op) {
    const ggml_tensor *    x = op->src[0];
    const ggml_tensor *    w = op->src[1];
    const ggml_fitq_code * c = fitq_code_param(op);
    if (w != nullptr && (w->type != GGML_TYPE_F32 || ggml_nelements(w) != 16)) {
        return false;
    }
    return c != nullptr && x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == 256 &&
        op->type == GGML_TYPE_I32 && op->ne[0] == c->words && ggml_nrows(op) == ggml_nrows(x);
}

void ggml_cuda_fitq_encode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_fitq_code & c = *fitq_code_param(dst);
    const int      n_keep  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int      keep    = n_keep <= 128 ? 128 : n_keep <= 256 ? 256 : n_keep <= 512 ? 512 : 1024;
    const int64_t  n_tiles = ggml_nrows(dst);
    const int64_t  n_max   = 512; // tiles per launch
    const float *  x       = (const float *) dst->src[0]->data;
    const float *  weight  = dst->src[1] ? (const float *) dst->src[1]->data : nullptr;
    uint32_t *     words   = (uint32_t *) dst->data;
    cudaStream_t   stream  = ctx.stream();
    ggml_cuda_pool_alloc<uint32_t> back(ctx.pool(), std::min(n_tiles, n_max)*(256/c.v)*keep);
    for (int64_t at = 0; at < n_tiles; at += n_max) {
        const int n = (int) std::min(n_tiles - at, n_max);
        switch (keep) {
            case  128: fitq_encode_launch< 128>(c, x + at*256, weight, words + at*c.words, back.get(), n, stream); break;
            case  256: fitq_encode_launch< 256>(c, x + at*256, weight, words + at*c.words, back.get(), n, stream); break;
            case  512: fitq_encode_launch< 512>(c, x + at*256, weight, words + at*c.words, back.get(), n, stream); break;
            default:   fitq_encode_launch<1024>(c, x + at*256, weight, words + at*c.words, back.get(), n, stream); break;
        }
    }
}

bool ggml_cuda_fitq_decode_supported(const ggml_tensor * op) {
    const ggml_tensor *    w = op->src[0];
    const ggml_fitq_code * c = fitq_code_param(op);
    return c != nullptr && w != nullptr && w->type == GGML_TYPE_I32 && ggml_is_contiguous(w) && w->ne[0] == c->words &&
        op->type == GGML_TYPE_F32 && op->ne[0] == 256 && ggml_nrows(op) == ggml_nrows(w);
}

void ggml_cuda_fitq_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_fitq_code & c = *fitq_code_param(dst);
    fitq_decode_kernel<<<ggml_nrows(dst), 256, 0, ctx.stream()>>>((const uint32_t *) dst->src[0]->data, (float *) dst->data,
        c.mode, c.v, c.l, c.ks, c.f_bits, c.sc, c.delta, c.centre, c.unit, c.words);
    CUDA_CHECK(cudaGetLastError());
}
