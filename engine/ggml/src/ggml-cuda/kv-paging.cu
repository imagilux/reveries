// sparse attention with K and V in pinned host memory

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "kv-paging.cuh"
#include "mma.cuh"

#include <algorithm>
#include <cmath>

#define KV_BLOCK_SIZE 256
#define KV_BINS       256 // one thread per bin
#define KV_ALIGN      256 // of the parts of the result of select

static_assert(KV_BLOCK_SIZE == KV_BINS, "the histogram kernels need one thread per bin");

// params: address of K, address of V (int64), bytes per row
// with slots: slots (K, then V), map cell -> slot,
// bytes per row | slots << 32
struct kv_rows {
    char          * k;
    char          * v;   // nullptr: V is a part of K
    const int32_t * map; // nullptr: the row of a cell is at its index
    int64_t         row_size;
};

static kv_rows kv_rows_init(const ggml_tensor * op) {
    int64_t p[3];
    memcpy(p, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));
    const int64_t n_slots = p[2] >> 32;
    if (n_slots > 0) {
        const int64_t row_size = p[2] & 0xffffffff;
        char * k = (char *) (intptr_t) p[0];
        return { k, k ? k + n_slots*row_size : nullptr, (const int32_t *) (intptr_t) p[1], row_size };
    }
    return { (char *) (intptr_t) p[0], (char *) (intptr_t) p[1], nullptr, p[2] };
}

// true if the device can use the host address
static bool kv_rows_mapped(const kv_rows & rows) {
    for (const void * ptr : { (const void *) rows.k, (const void *) rows.v, (const void *) rows.map }) {
        if (ptr == nullptr) {
            continue;
        }
        cudaPointerAttributes attr;
        if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (attr.devicePointer != ptr) {
            return false;
        }
    }
    return true;
}

static bool kv_pool_supported(const ggml_tensor * map, const ggml_tensor * slots) {
    return map != nullptr && slots != nullptr && map->type == GGML_TYPE_I32 && slots->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(map) && ggml_is_contiguous(slots) && slots->ne[0] % 2 == 1 && slots->ne[0]/2 <= 65536;
}

// store: writes the new rows to host memory

bool ggml_cuda_kv_store_supported(const ggml_tensor * op) {
    const ggml_tensor * k     = op->src[0];
    const ggml_tensor * v     = op->src[1];
    const ggml_tensor * cells = op->src[2];
    const kv_rows       rows  = kv_rows_init(op);

    return k != nullptr && cells != nullptr && (op->src[3] == nullptr || kv_pool_supported(op->src[3], op->src[4])) &&
        (v == nullptr || (v->type == GGML_TYPE_F32 && ggml_is_contiguous(v) && ggml_are_same_shape(k, v))) &&
        k->type == GGML_TYPE_F32 && cells->type == GGML_TYPE_I64 && ggml_is_contiguous(k) && ggml_is_contiguous(cells) &&
        k->ne[0] % 8 == 0 && rows.row_size == k->ne[0]*(int64_t) sizeof(half) && ggml_nelements(cells) == ggml_nrows(k) &&
        kv_rows_mapped(rows);
}

// each thread converts and writes 16 bytes
static __global__ void kv_store_kernel(const float * k, const float * v, const int64_t * cells, char * host_k, char * host_v, const int32_t * rows_map, int32_t * map, int32_t * slots, const int64_t n, const int n_embd) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int     n_vec = n_embd/8;
    if (i >= (v ? 2 : 1)*n*n_vec) {
        return;
    }
    const bool    is_v = i >= n*n_vec;
    const int64_t j    = is_v ? i - n*n_vec : i;
    const int64_t row  = j / n_vec;
    const int     col  = j % n_vec;
    const float * src  = (is_v ? v : k) + row*n_embd + 8*col;
    const int64_t at   = rows_map ? rows_map[cells[row]] : cells[row];

    __align__(16) half tmp[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        tmp[c] = ggml_cuda_cast<half>(src[c]);
    }
    if (at >= 0) {
        ((int4 *) ((is_v ? host_v : host_k) + at*n_embd*sizeof(half)))[col] = *(const int4 *) tmp;
    }

    if (map != nullptr && !is_v && col == 0) {
        const int32_t s = map[cells[row]];
        if (s >= 0) {
            slots[s] = -1;
            map[cells[row]] = -1;
        }
    }
}

void ggml_cuda_kv_store(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k    = dst->src[0];
    const ggml_tensor * v    = dst->src[1];
    const kv_rows       rows = kv_rows_init(dst);
    GGML_ASSERT(rows.k != nullptr && (v == nullptr || rows.v != nullptr));

    const int64_t n          = ggml_nrows(k);
    const int64_t num_blocks = ((v ? 2 : 1)*n*(k->ne[0]/8) + KV_BLOCK_SIZE - 1)/KV_BLOCK_SIZE;
    kv_store_kernel<<<num_blocks, KV_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) k->data, v ? (const float *) v->data : nullptr, (const int64_t *) dst->src[2]->data, rows.k, rows.v, rows.map,
        dst->src[3] ? (int32_t *) dst->src[3]->data : nullptr, dst->src[3] ? (int32_t *) dst->src[4]->data : nullptr, n, (int) k->ne[0]);
}

// select: picks the best cells of each token

#define KV_N_EMBD     128
#define KV_N_HEAD     4
#define KV_SCORE_KEYS 64     // keys per block
#define KV_MAX_COLS   12288  // rows up to this size need no filter
#define KV_MAX_CAND   6144   // candidates that the block takes from the filter
#define KV_CAND       16384  // candidates that the filter stores per row
#define KV_SAMPLES    16     // samples per thread of a block

// what the filter leaves of a row
struct kv_cand {
    uint32_t least;          // key of the weakest candidate
    int32_t  n;
    int32_t  pad[2];
    int2     part[64];       // start and number of the candidates of each block
};

static size_t kv_select_pad(const size_t size) {
    return (size + KV_ALIGN - 1)/KV_ALIGN*KV_ALIGN;
}

static size_t kv_select_size(const int64_t n_kv, const int64_t n_tokens, const int64_t n_top, const int64_t chunk) {
    return kv_select_pad(n_top*n_tokens*sizeof(int32_t)) + kv_select_pad(chunk*n_kv*sizeof(float)) +
        (n_kv > KV_MAX_COLS ? kv_select_pad(chunk*sizeof(kv_cand)) + chunk*KV_CAND*sizeof(int32_t) : 0);
}

bool ggml_cuda_kv_select_supported(const ggml_tensor * op) {
    const ggml_tensor * q       = op->src[0];
    const ggml_tensor * keys    = op->src[1];
    const ggml_tensor * w       = op->src[2];
    const ggml_tensor * visible = op->src[3];
    for (const ggml_tensor * t : { q, keys, w, visible }) {
        if (t == nullptr) {
            return false;
        }
    }
    const int64_t n_kv     = keys->ne[2];
    const int64_t n_tokens = q->ne[2];
    const int64_t chunk    = op->op_params[GGML_INTERNAL_OP_PARAMS];

    return op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        q->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && keys->type == GGML_TYPE_F16 &&
        q->ne[0] == KV_N_EMBD && q->ne[1] == KV_N_HEAD && keys->ne[0] == KV_N_EMBD && keys->ne[1] == 1 && q->ne[3] == 1 && keys->ne[3] == 1 &&
        ggml_is_contiguous(q) && ggml_is_contiguous(w) && keys->nb[2] == KV_N_EMBD*sizeof(half) && w->ne[0] == KV_N_HEAD && w->ne[1] == n_tokens &&
        visible->type == GGML_TYPE_I32 && ggml_is_contiguous(visible) && n_kv % 256 == 0 &&
        ggml_nelements(visible) >= n_kv + n_kv/32 + 2*n_tokens &&
        chunk > 0 && op->ne[0] <= 2048 && op->ne[0] <= n_kv && ggml_nbytes(op) >= kv_select_size(n_kv, n_tokens, op->ne[0], chunk);
}

// scores the keys of a tile for T tokens
template <int T, int N_THREADS>
static __global__ void kv_score_kernel(
        const float * q, const half * keys, const float * w, const int32_t * pos, const uint32_t * bits, const int32_t * toks, float * scores,
        const int64_t n_kv, const int n_tokens) {
    constexpr int N_LANES = N_THREADS/T;           // threads per token
    constexpr int N_KEYS  = KV_SCORE_KEYS/N_LANES; // keys per thread
    static_assert(N_LANES*N_KEYS == KV_SCORE_KEYS, "the threads of a token must cover the keys");

    __shared__ half2  s_keys[KV_SCORE_KEYS][KV_N_EMBD/2 + 1]; // the padding avoids bank conflicts
    __shared__ float2 s_q[KV_N_HEAD][T][KV_N_EMBD/2];

    const int     tid  = threadIdx.x;
    const int64_t key0 = (int64_t) blockIdx.x*KV_SCORE_KEYS; // n_kv is a multiple
    const int     tok0 = blockIdx.y*T;

    // the tokens see no cell here
    static_assert(KV_SCORE_KEYS == 64, "two words of bits per block");
    uint32_t any = 0;
#pragma unroll
    for (int i = 0; i < T; ++i) {
        if (tok0 + i < n_tokens) {
            const uint32_t * b = bits + toks[2*(tok0 + i) + 1]*(n_kv/32) + key0/32;
            any |= b[0] | b[1];
        }
    }
    if (any == 0) {
        for (int i = tid; i < T*KV_SCORE_KEYS; i += N_THREADS) {
            if (tok0 + i/KV_SCORE_KEYS < n_tokens) {
                scores[(int64_t) (tok0 + i/KV_SCORE_KEYS)*n_kv + key0 + i%KV_SCORE_KEYS] = -INFINITY;
            }
        }
        return;
    }

    for (int i = tid; i < KV_SCORE_KEYS*(KV_N_EMBD/8); i += N_THREADS) {
        const int key = i / (KV_N_EMBD/8);
        const int col = i % (KV_N_EMBD/8);
        const int4 x = ((const int4 *) (keys + (key0 + key)*KV_N_EMBD))[col];
        const half2 * h = (const half2 *) &x;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s_keys[key][4*col + c] = h[c];
        }
    }
#pragma unroll
    for (int i = tid; i < KV_N_HEAD*T*(KV_N_EMBD/4); i += N_THREADS) {
        const int head = i / (T*(KV_N_EMBD/4));
        const int tok  = i / (KV_N_EMBD/4) % T;
        const int col  = i % (KV_N_EMBD/4);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tok0 + tok < n_tokens) {
            v = ((const float4 *) (q + ((int64_t) (tok0 + tok)*KV_N_HEAD + head)*KV_N_EMBD))[col];
        }
        s_q[head][tok][2*col + 0] = make_float2(v.x, v.y);
        s_q[head][tok][2*col + 1] = make_float2(v.z, v.w);
    }
    __syncthreads();

    const int lane = tid % N_LANES;
    const int tok  = tid / N_LANES;
    float qk[KV_N_HEAD][N_KEYS] = { { 0.0f } };
#pragma unroll 8
    for (int c = 0; c < KV_N_EMBD/2; ++c) {
        float2 k_val[N_KEYS];
#pragma unroll
        for (int j = 0; j < N_KEYS; ++j) {
            k_val[j] = __half22float2(s_keys[lane + j*N_LANES][c]);
        }
#pragma unroll
        for (int h = 0; h < KV_N_HEAD; ++h) {
            const float2 q_val = s_q[h][tok][c];
#pragma unroll
            for (int j = 0; j < N_KEYS; ++j) {
                qk[h][j] = fmaf(k_val[j].x, q_val.x, qk[h][j]);
                qk[h][j] = fmaf(k_val[j].y, q_val.y, qk[h][j]);
            }
        }
    }

    if (tok0 + tok >= n_tokens) {
        return;
    }
    const float   * wt = w    + (int64_t) (tok0 + tok)*KV_N_HEAD;
    const int32_t * tt = toks + (int64_t) (tok0 + tok)*2;
    const uint32_t * b = bits + tt[1]*(n_kv/32);
#pragma unroll
    for (int j = 0; j < N_KEYS; ++j) {
        const int64_t cell = key0 + lane + j*N_LANES;
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < KV_N_HEAD; ++h) {
            score += fmaxf(qk[h][j], 0.0f)*wt[h];
        }
        const bool visible = ((b[cell/32] >> (cell%32)) & 1) && pos[cell] <= tt[0];
        scores[(int64_t) (tok0 + tok)*n_kv + cell] = visible ? score : -INFINITY;
    }
}

// the same scores for one or two tokens: a thread per key, the
// blocks walk the tiles, the next tile loads during this one
template <int T>
static __global__ void __launch_bounds__(KV_SCORE_KEYS) kv_score_walk_kernel(
        const float * q, const half * keys, const float * w, const int32_t * pos, const uint32_t * bits, const int32_t * toks, float * scores,
        const int64_t n_kv, const int n_tokens) {
    constexpr int N_LOADS = KV_N_EMBD/8;

    __shared__ half2  s_keys[KV_SCORE_KEYS][KV_N_EMBD/2 + 1];
    __shared__ float2 s_q[KV_N_HEAD][T][KV_N_EMBD/2];

    const int     tid     = threadIdx.x;
    const int64_t n_tiles = n_kv/KV_SCORE_KEYS;

#pragma unroll
    for (int i = tid; i < KV_N_HEAD*T*(KV_N_EMBD/4); i += KV_SCORE_KEYS) {
        const int head = i / (T*(KV_N_EMBD/4));
        const int tok  = i / (KV_N_EMBD/4) % T;
        const int col  = i % (KV_N_EMBD/4);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tok < n_tokens) {
            v = ((const float4 *) (q + ((int64_t) tok*KV_N_HEAD + head)*KV_N_EMBD))[col];
        }
        s_q[head][tok][2*col + 0] = make_float2(v.x, v.y);
        s_q[head][tok][2*col + 1] = make_float2(v.z, v.w);
    }

    int4 xs[N_LOADS];
    auto load = [&](const int64_t tile) {
#pragma unroll
        for (int u = 0; u < N_LOADS; ++u) {
            const int i = tid + u*KV_SCORE_KEYS;
            xs[u] = ((const int4 *) (keys + (tile*KV_SCORE_KEYS + i/(KV_N_EMBD/8))*KV_N_EMBD))[i % (KV_N_EMBD/8)];
        }
    };
    int64_t tile = blockIdx.x;
    if (tile < n_tiles) {
        load(tile);
    }
    for (; tile < n_tiles; tile += gridDim.x) {
        const int64_t key0 = tile*KV_SCORE_KEYS;
        uint32_t any = 0;
#pragma unroll
        for (int i = 0; i < T; ++i) {
            if (i < n_tokens) {
                const uint32_t * b = bits + toks[2*i + 1]*(n_kv/32) + key0/32;
                any |= b[0] | b[1];
            }
        }
        __syncthreads(); // the last tile is read
#pragma unroll
        for (int u = 0; u < N_LOADS; ++u) {
            const int i = tid + u*KV_SCORE_KEYS;
            const half2 * h = (const half2 *) &xs[u];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_keys[i / (KV_N_EMBD/8)][4*(i % (KV_N_EMBD/8)) + c] = h[c];
            }
        }
        __syncthreads();
        if (tile + gridDim.x < n_tiles) {
            load(tile + gridDim.x);
        }
        if (any == 0) {
            for (int i = tid; i < T*KV_SCORE_KEYS; i += KV_SCORE_KEYS) {
                if (i/KV_SCORE_KEYS < n_tokens) {
                    scores[(int64_t) (i/KV_SCORE_KEYS)*n_kv + key0 + i%KV_SCORE_KEYS] = -INFINITY;
                }
            }
            continue;
        }

        // as in kv_score_kernel, for each token and head
        float qk[T][KV_N_HEAD] = { { 0.0f } };
#pragma unroll 8
        for (int c = 0; c < KV_N_EMBD/2; ++c) {
            const float2 k_val = __half22float2(s_keys[tid][c]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
#pragma unroll
                for (int h = 0; h < KV_N_HEAD; ++h) {
                    const float2 q_val = s_q[h][t][c];
                    qk[t][h] = fmaf(k_val.x, q_val.x, qk[t][h]);
                    qk[t][h] = fmaf(k_val.y, q_val.y, qk[t][h]);
                }
            }
        }

        const int64_t cell = key0 + tid;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < n_tokens) {
                const float   * wt = w    + (int64_t) t*KV_N_HEAD;
                const int32_t * tt = toks + (int64_t) t*2;
                const uint32_t * b = bits + tt[1]*(n_kv/32);
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < KV_N_HEAD; ++h) {
                    score += fmaxf(qk[t][h], 0.0f)*wt[h];
                }
                const bool visible = ((b[cell/32] >> (cell%32)) & 1) && pos[cell] <= tt[0];
                scores[(int64_t) t*n_kv + cell] = visible ? score : -INFINITY;
            }
        }
    }
}

// gemm: matrix cores score prompt chunks; a wave takes 4
// tokens (16 rows: token and head), the keys come in tiles
// of 64; q is split in a 16-bit part and its 16-bit rest,
// so the scores keep about 22 bits of q
#define KV_WMMA_TOKENS 32
#define KV_WMMA_KEYS   64
#define KV_WMMA_PAD    (KV_N_EMBD + 8) // halves per row

static __global__ void __launch_bounds__(256) kv_score_wmma_kernel(
        const float * q, const half * keys, const float * w, const int32_t * pos, const uint32_t * bits, const int32_t * toks, float * scores,
        const int64_t n_kv, const int n_tokens, const int n_split) {
#if defined(AMD_WMMA_AVAILABLE) && defined(RDNA4) // a lane holds 8 whole rows
    using namespace ggml_cuda_mma;
    constexpr data_layout il = get_input_data_layout();
    typedef tile<16, 8, half2, il>                   tile_in;
    typedef tile<16, 16, float, DATA_LAYOUT_J_MAJOR> tile_acc;
    constexpr int N_ET = KV_N_EMBD/16;
    static_assert(2*KV_WMMA_KEYS == KV_WMMA_TOKENS*KV_N_HEAD, "rows of q and of two key tiles");

    // q of 32 tokens, staged twice, then two key tiles
    __shared__ half    s_rows[2*KV_WMMA_KEYS*KV_WMMA_PAD];
    __shared__ float   s_w[KV_WMMA_TOKENS][KV_N_HEAD];
    __shared__ int32_t s_tok[KV_WMMA_TOKENS][2];

    // the tiles take the lane from threadIdx.x
    const int tid  = threadIdx.y*32 + threadIdx.x;
    const int wave = threadIdx.y;
    const int tok0 = blockIdx.y*KV_WMMA_TOKENS;

    for (int i = tid; i < KV_WMMA_TOKENS*KV_N_HEAD; i += 256) {
        const int t = i / KV_N_HEAD;
        s_w[t][i % KV_N_HEAD] = tok0 + t < n_tokens ? w[(int64_t) (tok0 + t)*KV_N_HEAD + i % KV_N_HEAD] : 0.0f;
    }
    for (int t = tid; t < KV_WMMA_TOKENS; t += 256) {
        s_tok[t][0] = tok0 + t < n_tokens ? toks[2*(tok0 + t) + 0] : -1;
        s_tok[t][1] = tok0 + t < n_tokens ? toks[2*(tok0 + t) + 1] : 0;
    }

    // q into registers, row 4*token + head
    tile_in a_hi[N_ET];
    tile_in a_lo[N_ET];
    for (int part = 0; part < 2; ++part) {
        for (int i = tid; i < KV_WMMA_TOKENS*KV_N_HEAD*(KV_N_EMBD/4); i += 256) {
            const int r = i / (KV_N_EMBD/4);
            const int c = i % (KV_N_EMBD/4);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tok0 + r/KV_N_HEAD < n_tokens) {
                v = ((const float4 *) (q + ((int64_t) tok0*KV_N_HEAD + r)*KV_N_EMBD))[c];
            }
            const float x[4] = { v.x, v.y, v.z, v.w };
            half h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half hi = __float2half(x[j]);
                h[j] = part == 0 ? hi : __float2half(x[j] - __half2float(hi));
            }
            ggml_cuda_memcpy_1<sizeof(h)>(&s_rows[r*KV_WMMA_PAD + 4*c], h);
        }
        __syncthreads();
#pragma unroll
        for (int et = 0; et < N_ET; ++et) {
            load_generic(part == 0 ? a_hi[et] : a_lo[et], (const half2 *) &s_rows[(16*wave)*KV_WMMA_PAD + 16*et], KV_WMMA_PAD/2);
        }
        __syncthreads();
    }

    const int64_t n_tiles = n_kv/KV_WMMA_KEYS;
    constexpr int N_LOADS = KV_WMMA_KEYS*(KV_N_EMBD/8)/256;
    int4 xs[N_LOADS];
    auto load = [&](const int64_t tile) {
#pragma unroll
        for (int u = 0; u < N_LOADS; ++u) {
            const int i = tid + u*256;
            xs[u] = ((const int4 *) (keys + (tile*KV_WMMA_KEYS + i/(KV_N_EMBD/8))*KV_N_EMBD))[i % (KV_N_EMBD/8)];
        }
    };
    int64_t tile = blockIdx.x;
    if (tile < n_tiles) {
        load(tile);
    }
    for (int buf = 0; tile < n_tiles; tile += n_split, buf ^= 1) {
        const int64_t key0 = tile*KV_WMMA_KEYS;
        half * kb = s_rows + buf*KV_WMMA_KEYS*KV_WMMA_PAD;
#pragma unroll
        for (int u = 0; u < N_LOADS; ++u) {
            const int i = tid + u*256;
            ggml_cuda_memcpy_1<16>(&kb[(i/(KV_N_EMBD/8))*KV_WMMA_PAD + 8*(i % (KV_N_EMBD/8))], &xs[u]);
        }
        // past this, every wave is done with the other buffer
        __syncthreads();
        if (tile + n_split < n_tiles) {
            load(tile + n_split);
        }
#pragma unroll
        for (int nt = 0; nt < KV_WMMA_KEYS/16; ++nt) {
            tile_acc acc;
#pragma unroll
            for (int et = 0; et < N_ET; ++et) {
                tile_in b;
                load_generic(b, (const half2 *) &kb[(16*nt)*KV_WMMA_PAD + 16*et], KV_WMMA_PAD/2);
                mma(acc, a_hi[et], b);
                mma(acc, a_lo[et], b);
            }
            // a lane holds every head of its tokens for one key
            float sc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            uint32_t mine = 0;
            int col = 0;
#pragma unroll
            for (int l = 0; l < tile_acc::ne; ++l) {
                const int t = acc.get_i(l) / KV_N_HEAD;
                sc[t] += fmaxf(acc.x[l], 0.0f)*s_w[4*wave + t][acc.get_i(l) % KV_N_HEAD];
                mine |= 1u << t;
                col = acc.get_j(l);
            }
            const int64_t cell = key0 + 16*nt + col;
            const int32_t p = pos[cell];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int tb = 4*wave + t;
                if (((mine >> t) & 1) && s_tok[tb][0] >= 0) {
                    const uint32_t * b = bits + s_tok[tb][1]*(n_kv/32);
                    const bool visible = ((b[cell/32] >> (cell%32)) & 1) && p <= s_tok[tb][0];
                    scores[(int64_t) (tok0 + tb)*n_kv + cell] = visible ? sc[t] : -INFINITY;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, keys, w, pos, bits, toks, scores, n_kv, n_tokens, n_split);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE) && defined(RDNA4)
}

// keys that sort like the floats
static __device__ __forceinline__ uint32_t kv_order(const float x) {
    const uint32_t bits = __float_as_uint(x);
    return bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u);
}

#define KV_ORDER_NEG_INF 0x007fffffu

// the bin with the rank-th largest value
static __device__ int2 kv_find_bin(const int32_t n, const int rank, int32_t * sums, int2 * found) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = KV_BLOCK_SIZE/warp_size;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    int from = n; // values in this bin and the ones above it in the warp
#pragma unroll
    for (int d = 1; d < warp_size; d *= 2) {
        const int x = ggml_cuda_shfl(from, min(lane + d, warp_size - 1));
        from += lane + d < warp_size ? x : 0;
    }
    if (lane == 0) {
        sums[warp] = from;
    }
    if (tid == 0) {
        *found = make_int2(0, rank);
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < n_warps; ++w) {
        from += w > warp ? sums[w] : 0;
    }
    if (from >= rank && from - n < rank) {
        *found = make_int2(tid, rank - (from - n));
    }
    __syncthreads();
    const int2 res = *found;
    __syncthreads();
    return res;
}

// estimates a key that a few more than n_top reach
static __global__ void kv_sample_kernel(const float * scores, kv_cand * cand, const int64_t n_kv, const int rank0) {
    __shared__ int32_t bins[KV_BINS];
    __shared__ int32_t sums[KV_BLOCK_SIZE/ggml_cuda_get_physical_warp_size()];
    __shared__ int2    found;
    const int     tid  = threadIdx.x;
    const float * s    = scores + blockIdx.x*n_kv;
    const int64_t step = n_kv/(KV_BLOCK_SIZE*KV_SAMPLES);

    uint32_t keys[KV_SAMPLES];
#pragma unroll
    for (int i = 0; i < KV_SAMPLES; ++i) {
        const int64_t j = i*KV_BLOCK_SIZE + tid;
        keys[i] = kv_order(s[j*step + (j*7) % step]);
    }
    // 16 of the 32 bits, rounded down
    uint32_t prefix = 0;
    int      rank   = rank0;
    for (int pass = 0; pass < 2; ++pass) {
        bins[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < KV_SAMPLES; ++i) {
            if (pass == 0 || (keys[i] >> 24) == prefix) {
                atomicAdd(&bins[(keys[i] >> (24 - 8*pass)) & 255], 1);
            }
        }
        __syncthreads();
        const int2 bin = kv_find_bin(bins[tid], rank, sums, &found);
        prefix = (prefix << 8) | bin.x;
        rank   = bin.y;
    }
    if (tid == 0) {
        cand[blockIdx.x].least = prefix << 16;
        cand[blockIdx.x].n     = 0;
    }
}

// lists the cells that reach the estimate
static __global__ void kv_filter_kernel(const float * scores, kv_cand * cand, int32_t * cells, const int64_t n_kv, const int n_cols, const int n_blocks) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = KV_BLOCK_SIZE/warp_size;
    __shared__ int32_t warp_counts[n_warps];
    __shared__ int32_t s_start;
    const int     row   = blockIdx.x / n_blocks;
    const int     block = blockIdx.x % n_blocks;
    const int     tid   = threadIdx.x;
    const int     lane  = tid % warp_size;
    const int     warp  = tid / warp_size;
    const float * s     = scores + row*n_kv;
    const int64_t begin = (int64_t) block*n_cols;
    const int64_t end   = min(begin + n_cols, n_kv);
    const uint32_t least = max(cand[row].least, KV_ORDER_NEG_INF + 1); // not the cells that the token does not see

    // the columns of a warp are contiguous
    const int     per_warp = n_cols/n_warps;
    const int64_t w_begin  = begin + (int64_t) warp*per_warp;
    const int64_t w_end    = min(w_begin + per_warp, end);

    int n = 0;
    for (int64_t i = w_begin + lane; i < w_end; i += warp_size) {
        n += kv_order(s[i]) >= least;
    }
    n = warp_reduce_sum<warp_size>(n);
    if (lane == 0) {
        warp_counts[warp] = n;
    }
    __syncthreads();
    int before = 0;
    int total  = 0;
#pragma unroll
    for (int w = 0; w < n_warps; ++w) {
        before += w < warp ? warp_counts[w] : 0;
        total  += warp_counts[w];
    }
    if (tid == 0) {
        s_start = total > 0 ? atomicAdd(&cand[row].n, total) : 0;
        cand[row].part[block] = make_int2(s_start, total);
    }
    __syncthreads();
    if (n == 0 || s_start + total > KV_CAND) {
        return; // the same in all the lanes of the warp
    }
    int32_t * dst = cells + (int64_t) row*KV_CAND + s_start + before;
    for (int64_t i0 = w_begin; i0 < w_end; i0 += warp_size) {
        const int64_t i   = i0 + lane;
        const bool    hit = i < w_end && kv_order(s[i]) >= least;
        const ggml_cuda_thread_mask_t hits = ggml_cuda_ballot(hit);
        if (hit) {
            dst[ggml_cuda_popc(hits & (((ggml_cuda_thread_mask_t) 1 << lane) - 1))] = (int32_t) i;
        }
        dst += ggml_cuda_popc(hits);
    }
}

// the exact picks among the candidates
static __global__ void kv_pick_kernel(const float * scores, const kv_cand * cand, const int32_t * cells, int32_t * picks, const int64_t n_kv, const int n_cols, const int n_blocks, const int n_top, const int first) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = KV_BLOCK_SIZE/warp_size;
    __shared__ uint32_t s_keys[KV_MAX_COLS]; // in cell order
    __shared__ int32_t  bins[KV_BINS];
    __shared__ int32_t  sums[n_warps];
    __shared__ int2     found;
    __shared__ int2     warp_counts[n_warps];
    __shared__ int2     s_part[65]; // start of each block in the list, in cell order
    uint32_t * s_cells = s_keys + KV_MAX_CAND;

    const int       row  = blockIdx.x;
    const int       tid  = threadIdx.x;
    const int       lane = tid % warp_size;
    const int       warp = tid / warp_size;
    const float   * s    = scores + row*n_kv;
    int32_t       * dst  = picks + (int64_t) row*n_top;

    // 0 columns or 1 candidates in shared memory, 2 global
    int     mode = n_kv <= KV_MAX_COLS ? 0 : 2;
    int64_t n    = n_kv;
    if (cand != nullptr) {
        const int n_cand = cand[row].n;
        if (n_cand <= KV_MAX_CAND && (n_cand >= n_top || cand[row].least <= KV_ORDER_NEG_INF)) {
            mode = 1;
            n    = n_cand;
        }
    }
    if (mode == 0) {
        for (int64_t i = tid; i < n; i += KV_BLOCK_SIZE) {
            s_keys[i] = kv_order(s[i]);
        }
    } else if (mode == 1) {
        if (tid < n_blocks) {
            s_part[tid] = cand[row].part[tid];
        }
        __syncthreads();
        if (tid == 0) {
            int sum = 0;
            for (int b = 0; b < n_blocks; ++b) {
                const int c = s_part[b].y;
                s_part[b].y = sum;
                sum += c;
            }
        }
        __syncthreads();
        const int32_t * list = cells + (int64_t) row*KV_CAND;
#pragma unroll 4
        for (int i = tid; i < n; i += KV_BLOCK_SIZE) {
            const int32_t cell = list[i];
            const int2    part = s_part[cell/n_cols];
            const int     j    = part.y + i - part.x;
            s_keys [j] = kv_order(s[cell]);
            s_cells[j] = cell;
        }
    }
    auto key_of = [&](const int64_t i) { return mode == 2 ? kv_order(s[i]) : s_keys[i]; };

    // the key of the last pick, 8 bits at a time
    uint32_t last = 0;
    int      rank = min((int64_t) n_top, n);
    for (int shift = 24; shift >= 0; shift -= 8) {
        bins[tid] = 0;
        __syncthreads();
        for (int64_t i = tid; i < n; i += KV_BLOCK_SIZE) {
            const uint32_t key = key_of(i);
            if (shift == 24 || (key >> (shift + 8)) == last) {
                atomicAdd(&bins[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        const int2 bin = kv_find_bin(bins[tid], rank, sums, &found);
        last = (last << 8) | bin.x;
        rank = bin.y;
    }
    if (last == KV_ORDER_NEG_INF) {
        rank = 0; // the token sees fewer cells than it can pick
    }

    int above = 0;
    int equal = 0;
    for (int64_t i0 = 0; i0 < n; i0 += KV_BLOCK_SIZE) {
        const int64_t  i   = i0 + tid;
        const uint32_t key = i < n ? key_of(i) : 0;
        const bool     is_above = i < n && key >  last;
        const bool     is_equal = i < n && key == last;
        const ggml_cuda_thread_mask_t m_above = ggml_cuda_ballot(is_above);
        const ggml_cuda_thread_mask_t m_equal = ggml_cuda_ballot(is_equal);
        if (lane == 0) {
            warp_counts[warp] = make_int2(ggml_cuda_popc(m_above), ggml_cuda_popc(m_equal));
        }
        __syncthreads();
        int2 before = make_int2(0, 0);
        int2 total  = make_int2(0, 0);
#pragma unroll
        for (int w = 0; w < n_warps; ++w) {
            const int2 c = warp_counts[w];
            before.x += w < warp ? c.x : 0;
            before.y += w < warp ? c.y : 0;
            total.x  += c.x;
            total.y  += c.y;
        }
        __syncthreads();
        const ggml_cuda_thread_mask_t lower = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;
        const int n_above = above + before.x + ggml_cuda_popc(m_above & lower);
        const int n_equal = equal + before.y + ggml_cuda_popc(m_equal & lower);
        if (is_above || (is_equal && n_equal < rank)) {
            dst[n_above + min(n_equal, rank)] = first + (mode == 1 ? (int32_t) s_cells[i] : (int32_t) i);
        }
        above += total.x;
        equal += total.y;
    }
    for (int i = above + min(equal, rank) + tid; i < n_top; i += KV_BLOCK_SIZE) {
        dst[i] = -1;
    }
}

static __global__ void kv_visible_kernel(const int32_t * pos, const uint32_t * bits, const int32_t * toks, int32_t * picks, const int64_t n_kv, const int first) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; // n_kv is a multiple of the block size
    const int32_t * tok = toks + (int64_t) blockIdx.y*2;
    const bool visible = ((bits[tok[1]*(n_kv/32) + i/32] >> (i%32)) & 1) && pos[i] <= tok[0];
    picks[blockIdx.y*n_kv + i] = visible ? first + (int32_t) i : -1;
}

void ggml_cuda_kv_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * keys    = dst->src[1];
    const ggml_tensor * w       = dst->src[2];
    const ggml_tensor * visible = dst->src[3];
    cudaStream_t stream = ctx.stream();

    const int64_t n_kv     = keys->ne[2];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_top    = dst->ne[0];
    const int64_t chunk    = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    const int     first    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const bool    filter   = n_kv > KV_MAX_COLS;

    const int32_t  * pos  = (const int32_t  *) visible->data;
    const uint32_t * bits = (const uint32_t *) pos + n_kv;
    const int32_t  * toks = pos + ggml_nelements(visible) - 2*n_tokens;

    if (n_top == n_kv) {
        kv_visible_kernel<<<dim3(n_kv/KV_BLOCK_SIZE, n_tokens), KV_BLOCK_SIZE, 0, stream>>>(pos, bits, toks, (int32_t *) dst->data, n_kv, first);
        return;
    }

    int32_t * picks  = (int32_t *) dst->data;
    float   * scores = (float   *) ((char *) dst->data + kv_select_pad(n_top*n_tokens*sizeof(int32_t)));
    kv_cand * cand   = (kv_cand *) ((char *) scores    + kv_select_pad(chunk*n_kv*sizeof(float)));
    int32_t * cells  = (int32_t *) ((char *) cand      + kv_select_pad(chunk*sizeof(kv_cand)));

    const int  cc   = ggml_cuda_info().devices[ctx.device].cc;
    const int  nsm  = ggml_cuda_info().devices[ctx.device].nsm;
    const bool wmma = ctx.gemm && GGML_CUDA_CC_IS_RDNA4(cc); // gemm
    const int n_blocks = (int) std::min<int64_t>((n_kv + 1023)/1024, 64);
    const int n_cols   = (int) ((n_kv + n_blocks*KV_BLOCK_SIZE - 1)/(n_blocks*KV_BLOCK_SIZE)*KV_BLOCK_SIZE);

    // 5 standard deviations above the expected rank
    const double share = (double) n_top/n_kv;
    const double mean  = share*KV_BLOCK_SIZE*KV_SAMPLES;
    const int    rank  = (int) std::min<double>(KV_BLOCK_SIZE*KV_SAMPLES, ceil(mean + 5.0*sqrt(mean*(1.0 - share)) + 1.0));

    for (int64_t i = 0; i < n_tokens; i += chunk) {
        const int     n = (int) std::min(chunk, n_tokens - i);
        const float * qd = (const float *) q->data + i*KV_N_HEAD*KV_N_EMBD;
        const float * wd = (const float *) w->data + i*KV_N_HEAD;
        const int32_t * td = toks + 2*i;
        const int64_t num_blocks = n_kv/KV_SCORE_KEYS;

        const int n_walk = (int) std::min<int64_t>(num_blocks, 2048);
        if (n == 1) {
            kv_score_walk_kernel<1><<<n_walk, KV_SCORE_KEYS, 0, stream>>>(
                qd, (const half *) keys->data, wd, pos, bits, td, scores, n_kv, n);
        } else if (n == 2) {
            kv_score_walk_kernel<2><<<n_walk, KV_SCORE_KEYS, 0, stream>>>(
                qd, (const half *) keys->data, wd, pos, bits, td, scores, n_kv, n);
        } else if (wmma && n > 16) {
            ctx.tuned.n_gemm++;
            const int n_tok   = (n + KV_WMMA_TOKENS - 1)/KV_WMMA_TOKENS;
            const int n_split = (int) std::clamp<int64_t>(4*nsm/n_tok, 1, n_kv/KV_WMMA_KEYS);
            kv_score_wmma_kernel<<<dim3(n_split, n_tok), dim3(32, 8), 0, stream>>>(
                qd, (const half *) keys->data, wd, pos, bits, td, scores, n_kv, n, n_split);
        } else {
            kv_score_kernel<8, 256><<<dim3(num_blocks, (n + 7)/8), 256, 0, stream>>>(
                qd, (const half *) keys->data, wd, pos, bits, td, scores, n_kv, n);
        }
        if (filter) {
            kv_sample_kernel<<<n, KV_BLOCK_SIZE, 0, stream>>>(scores, cand, n_kv, rank);
            kv_filter_kernel<<<n*n_blocks, KV_BLOCK_SIZE, 0, stream>>>(scores, cand, cells, n_kv, n_cols, n_blocks);
        }
        kv_pick_kernel<<<n, KV_BLOCK_SIZE, 0, stream>>>(scores, filter ? cand : nullptr, cells, picks + i*n_top, n_kv, n_cols, n_blocks, (int) n_top, first);
    }
}

// mask: 0 for a pick, -inf for -1

bool ggml_cuda_kv_mask_supported(const ggml_tensor * op) {
    const ggml_tensor * picks = op->src[0];
    return picks != nullptr && picks->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F16 &&
        ggml_is_contiguous(picks) && ggml_is_contiguous(op) && ggml_nelements(picks) == ggml_nelements(op);
}

static __global__ void kv_mask_kernel(const int32_t * picks, half * mask, const int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        mask[i] = ggml_cuda_cast<half>(picks[i] >= 0 ? 0.0f : -INFINITY);
    }
}

void ggml_cuda_kv_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n = ggml_nelements(dst);
    kv_mask_kernel<<<(n + 4*KV_BLOCK_SIZE - 1)/(4*KV_BLOCK_SIZE), KV_BLOCK_SIZE, 0, ctx.stream()>>>((const int32_t *) dst->src[0]->data, (half *) dst->data, n);
}

// list: the cells that a mask shows to each token, then -1

// in fattn.cu
void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream);

bool ggml_cuda_kv_list_supported(const ggml_tensor * op) {
    const ggml_tensor * mask = op->src[0];
    return mask != nullptr && mask->type == GGML_TYPE_F16 && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        mask->nb[0] == sizeof(half) && mask->ne[2] == 1 && mask->ne[3] == 1 && op->ne[0] <= mask->ne[0] &&
        ggml_nelements(op) >= (op->ne[0] + 1)*mask->ne[1]; // the counts are at the end
}

void ggml_cuda_kv_list(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask = dst->src[0];
    int32_t * cells = (int32_t *) dst->data;
    ggml_cuda_flash_attn_ext_compact_mask(mask, cells, cells + dst->ne[0]*mask->ne[1], (int) mask->ne[1], 1, (int) dst->ne[0], ctx.stream());
}

// load: copies the picked rows, K then V

static int64_t kv_load_n_first(const ggml_tensor * op) {
    int64_t n;
    memcpy(&n, &op->op_params[GGML_INTERNAL_OP_PARAMS + 6], sizeof(n));
    return n;
}

bool ggml_cuda_kv_load_supported(const ggml_tensor * op) {
    const ggml_tensor * picks = op->src[1];
    const kv_rows       rows  = kv_rows_init(op);
    return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_Q8_0) && ggml_is_contiguous(op) && op->ne[2] <= 2 && op->ne[3] == 1 &&
        rows.row_size == (int64_t) ggml_row_size(op->type, op->ne[0]) &&
        (rows.row_size % 16 == 0 || (picks == nullptr && rows.map == nullptr)) && // the kernels copy 16 bytes at a time
        (picks == nullptr ? kv_load_n_first(op) <= op->ne[1] :
            picks->type == GGML_TYPE_I32 && ggml_is_contiguous(picks) && ggml_nelements(picks) == op->ne[1]) &&
        kv_rows_mapped(rows);
}

// 16 bytes per thread keep the bus busy
static __global__ void kv_load_kernel(const int32_t * picks, const int32_t * rows_map, const char * k, const char * v, int4 * dst, const int64_t n, const int64_t row_size, const int n_planes) {
    const int64_t i     = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int     n_vec = row_size/16;
    if (i >= n_planes*n*n_vec) {
        return;
    }
    const bool    is_v = i >= n*n_vec;
    const int64_t j    = is_v ? i - n*n_vec : i;
    const int32_t cell = picks[j / n_vec];
    const int64_t at   = cell >= 0 && rows_map ? rows_map[cell] : cell;
    int4 x = make_int4(0, 0, 0, 0);
    if (at >= 0) {
        x = ((const int4 *) ((is_v ? v : k) + at*row_size))[j % n_vec];
    }
    dst[i] = x;
}

// a range via the map, the host copies rows without a slot
static __global__ void kv_gather_kernel(const int32_t * rows_map, const char * k, const char * v, char * dst, const int64_t dst_v, const int64_t n, const int64_t row_size, const int n_planes) {
    const int64_t i     = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int     n_vec = row_size/16;
    if (i >= n_planes*n*n_vec) {
        return;
    }
    const bool    is_v = i >= n*n_vec;
    const int64_t j    = is_v ? i - n*n_vec : i;
    const int64_t row  = j / n_vec;
    const int32_t at   = rows_map[row];
    if (at >= 0) {
        ((int4 *) (dst + (is_v ? dst_v : 0) + row*row_size))[j % n_vec] = ((const int4 *) ((is_v ? v : k) + at*row_size))[j % n_vec];
    }
}

void ggml_cuda_kv_load(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * picks = dst->src[1];
    const kv_rows       rows  = kv_rows_init(dst);
    const int           n_planes = (int) dst->ne[2];
    GGML_ASSERT(rows.k != nullptr && (n_planes == 1 || rows.v != nullptr));

    const int64_t n = picks != nullptr ? dst->ne[1] : kv_load_n_first(dst);
    const int64_t num_blocks = (n_planes*n*(rows.row_size/16) + KV_BLOCK_SIZE - 1)/KV_BLOCK_SIZE;
    if (picks != nullptr) {
        kv_load_kernel<<<num_blocks, KV_BLOCK_SIZE, 0, ctx.stream()>>>((const int32_t *) picks->data, rows.map, rows.k, rows.v, (int4 *) dst->data, n, rows.row_size, n_planes);
        return;
    }
    if (rows.map != nullptr) {
        if (n > 0) {
            kv_gather_kernel<<<num_blocks, KV_BLOCK_SIZE, 0, ctx.stream()>>>(rows.map, rows.k, rows.v, (char *) dst->data, (int64_t) dst->nb[2], n, rows.row_size, n_planes);
        }
        return;
    }

    cudaPointerAttributes attr;
    CUDA_CHECK(cudaPointerGetAttributes(&attr, rows.k));
    const auto kind = attr.type == cudaMemoryTypeHost ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    CUDA_CHECK(cudaMemcpyAsync(dst->data,                        rows.k, n*rows.row_size, kind, ctx.stream()));
    if (n_planes == 2) {
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + dst->nb[2], rows.v, n*rows.row_size, kind, ctx.stream()));
    }
}

// assign: finds a slot of the pool for each pick

#define KV_ASSIGN_THREADS 512
#define KV_MAX_PICKS      5120

bool ggml_cuda_kv_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * picks = op->src[1];
    return picks != nullptr && picks->type == GGML_TYPE_I32 && ggml_is_contiguous(picks) && ggml_nelements(picks) <= KV_MAX_PICKS &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) && op->ne[0] == picks->ne[0] && op->ne[1] == 3*picks->ne[1] + 1 &&
        kv_pool_supported(op->src[2], op->src[3]) && op->src[3]->ne[0]/2 >= ggml_nelements(picks);
}

static __global__ void kv_assign_kernel(const int32_t * picks, int32_t * map, int32_t * slots, int32_t * dst, const int n_picks, const int n_slots) {
    __shared__ int32_t  ages[256];
    __shared__ int32_t  s_miss;
    __shared__ int32_t  s_free;
    __shared__ int32_t  s_age;
    __shared__ uint16_t miss[KV_MAX_PICKS]; // picks whose cells are missing, each cell once
    __shared__ uint16_t free[KV_MAX_PICKS]; // the slots for them
    const int tid = threadIdx.x;
    int32_t * last  = slots + n_slots;
    int32_t * fills = dst + n_picks;
    const int32_t now = slots[2*n_slots] + 1;

    if (tid < 256) {
        ages[tid] = 0;
    }
    if (tid == 0) {
        s_miss = 0;
        s_free = 0;
    }
    __syncthreads();

    // the first thread that misses a cell claims it
#pragma unroll 4
    for (int i = tid; i < n_picks; i += KV_ASSIGN_THREADS) {
        const int32_t cell = picks[i];
        if (cell < 0) {
            continue;
        }
        const int32_t s = map[cell];
        if (s >= 0) {
            last[s] = now;
        } else if (s == -1 && atomicCAS(&map[cell], -1, -2) == -1) {
            miss[atomicAdd(&s_miss, 1)] = (uint16_t) i;
        }
    }
    __syncthreads();

    const int n_miss = s_miss;
    if (n_miss > 0) {
        // the slots that are unused for longest
        auto age_of = [&](const int s) { return slots[s] < 0 ? 255 : min(now - last[s], 255); };
#pragma unroll 4
        for (int s = tid; s < n_slots; s += KV_ASSIGN_THREADS) {
            atomicAdd(&ages[age_of(s)], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int age = 255;
            for (int n = ages[age]; age > 1 && n < n_miss; ) {
                n += ages[--age];
            }
            s_age = age;
        }
        __syncthreads();
        const int least = s_age;
        for (int older = 1; older >= 0; --older) {
#pragma unroll 4
            for (int s = tid; s < n_slots; s += KV_ASSIGN_THREADS) {
                const int age = age_of(s);
                if (older ? age > least : age == least) {
                    const int n = atomicAdd(&s_free, 1);
                    if (n < n_miss) {
                        free[n] = (uint16_t) s;
                    }
                }
            }
            __syncthreads();
        }
        for (int m = tid; m < n_miss; m += KV_ASSIGN_THREADS) {
            const int32_t s    = free[m];
            const int32_t cell = picks[miss[m]];
            const int32_t old  = slots[s];
            if (old >= 0) {
                map[old] = -1;
            }
            slots[s]  = cell;
            last[s]   = now;
            map[cell] = s;
            fills[2*m + 0] = cell;
            fills[2*m + 1] = s;
        }
        __syncthreads();
    }
    if (tid == 0) {
        fills[2*n_picks]   = n_miss;
        slots[2*n_slots]   = now;
    }
#pragma unroll 4
    for (int i = tid; i < n_picks; i += KV_ASSIGN_THREADS) {
        const int32_t cell = picks[i];
        dst[i] = cell >= 0 ? map[cell] : 0;
    }
}

void ggml_cuda_kv_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * picks = dst->src[1];
    kv_assign_kernel<<<1, KV_ASSIGN_THREADS, 0, ctx.stream()>>>(
        (const int32_t *) picks->data, (int32_t *) dst->src[2]->data, (int32_t *) dst->src[3]->data, (int32_t *) dst->data,
        (int) ggml_nelements(picks), (int) (dst->src[3]->ne[0]/2));
}

// fill: copies the missing rows to their slots

#define KV_FILL_BLOCKS 128

bool ggml_cuda_kv_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * assign = op->src[0];
    const ggml_tensor * pool   = op->src[1];
    const kv_rows       rows   = kv_rows_init(op);
    return assign != nullptr && assign->type == GGML_TYPE_I32 && ggml_is_contiguous(assign) && assign->ne[1] % 3 == 1 &&
        pool != nullptr && pool->type == GGML_TYPE_F16 && ggml_is_contiguous(pool) && pool->ne[2] <= 2 && pool->ne[3] == 1 &&
        rows.row_size == (int64_t) ggml_row_size(pool->type, pool->ne[0]) && rows.row_size % 16 == 0 && kv_rows_mapped(rows);
}

static __global__ void kv_fill_kernel(const int32_t * fills, const int32_t * n_fills, const int32_t * rows_map, const char * k, const char * v, char * pool, const int64_t row_size, const int64_t pool_v, const int n_planes) {
    const int     n_vec = row_size/16;
    const int64_t n     = (int64_t) *n_fills*n_planes*n_vec;
#pragma unroll 4
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t row  = i / (n_planes*n_vec);
        const int     col  = i % (n_planes*n_vec); // K, then V
        const int64_t cell = fills[2*row + 0];
        const int64_t slot = fills[2*row + 1];
        const int64_t at   = rows_map ? rows_map[cell] : cell;
        const bool    is_v = col >= n_vec;
        if (at >= 0) {
            ((int4 *) (pool + (is_v ? pool_v : 0) + slot*row_size))[col % n_vec] = ((const int4 *) ((is_v ? v : k) + at*row_size))[col % n_vec];
        }
    }
}

void ggml_cuda_kv_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * pool = dst->src[1];
    const kv_rows       rows = kv_rows_init(dst);
    GGML_ASSERT(rows.k != nullptr && (pool->ne[2] == 1 || rows.v != nullptr));

    const int64_t   n_picks = dst->ne[0]*((dst->ne[1] - 1)/3);
    const int32_t * fills   = (const int32_t *) dst->data + n_picks;
    kv_fill_kernel<<<KV_FILL_BLOCKS, KV_BLOCK_SIZE, 0, ctx.stream()>>>(fills, fills + 2*n_picks, rows.map, rows.k, rows.v, (char *) pool->data, rows.row_size, (int64_t) pool->nb[2], (int) pool->ne[2]);
}
