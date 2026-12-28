#pragma once

// FITQ 2.0: weights in tiles of 16 x 16, each one ring of bits.
// Includes or derived from FITQ by Morrowmake
// (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#ifndef GGML_FITQ_FN
#define GGML_FITQ_FN static inline
#endif

enum ggml_fitq_mode {
    GGML_FITQ_Q2  = 1,  // two nibbles of a byte
    GGML_FITQ_Q3  = 2,  // three
    GGML_FITQ_Q4  = 3,  // four
    GGML_FITQ_U4  = 16, // one, 8 weights per step
    GGML_FITQ_TER = 17, // 0, 1, 1, 2, 16 weights per step
    GGML_FITQ_LIN = 19, // two bits, 16 weights per step
};

struct ggml_fitq_code {
    const char * name;
    int   mode;
    int   v;       // weights per step
    int   l;       // bits of a state
    int   ks;      // new bits per step
    int   f_bits;  // fine bits per weight
    int   sc;      // value = sc*coarse + delta*fine
    int   delta;
    int   words;   // of a tile
    int   max_c;   // largest coarse value
    float centre;
    float unit;    // for weights with a variance of 1
};

#define GGML_FITQ_N_CODES 15

#ifdef __cplusplus
static constexpr ggml_fitq_code ggml_fitq_codes[GGML_FITQ_N_CODES] = {
#else
static const struct ggml_fitq_code ggml_fitq_codes[GGML_FITQ_N_CODES] = {
#endif
    { "fq0p5",  GGML_FITQ_LIN, 16, 32,  8, 0, 1, 0,  4,  3,   1.5f, 0.75292885303497314f },
    { "fq0p75", GGML_FITQ_TER, 16, 32, 12, 0, 1, 0,  6,  2,   1.0f, 1.2829744815826416f  },
    { "fq1",    GGML_FITQ_U4,   8, 32,  8, 0, 1, 0,  8, 15,   7.5f, 0.20955482125282288f },
    { "fq1p25", GGML_FITQ_Q2,   8, 32, 10, 0, 1, 0, 10, 30,  15.0f, 0.14909799396991730f },
    { "fq1p5",  GGML_FITQ_Q2,   8, 32, 12, 0, 1, 0, 12, 30,  15.0f, 0.15032513439655304f },
    { "fq1p75", GGML_FITQ_Q2,   4, 32,  7, 0, 1, 0, 14, 30,  15.0f, 0.16106264293193817f },
    { "fq2",    GGML_FITQ_Q3,   4, 32,  8, 0, 1, 0, 16, 45,  22.5f, 0.12524485588073730f },
    { "fq2p5",  GGML_FITQ_Q3,   4, 32, 10, 0, 1, 0, 20, 45,  22.5f, 0.13025465607643127f },
    { "fq3",    GGML_FITQ_Q2,   4, 32,  8, 1, 1, 8, 24, 30,  19.0f, 0.14904826879501343f },
    { "fq3p5",  GGML_FITQ_Q2,   4, 24,  6, 2, 1, 4, 28, 30,  21.0f, 0.14546477794647217f },
    { "fq4",    GGML_FITQ_Q3,   4, 32,  8, 2, 1, 4, 32, 45,  28.5f, 0.12019883841276169f },
    { "fq4p5",  GGML_FITQ_Q3,   4, 32, 10, 2, 1, 4, 36, 45,  28.5f, 0.12347698956727982f },
    { "fq5",    GGML_FITQ_Q3,   4, 32,  8, 3, 4, 7, 40, 45, 114.5f, 0.03301749005913734f },
    { "fq5p5",  GGML_FITQ_Q3,   4, 24,  6, 4, 3, 4, 44, 45,  97.5f, 0.03854004666209221f },
    { "fq6",    GGML_FITQ_Q4,   4, 32,  8, 4, 3, 4, 48, 60, 120.0f, 0.03549775481224060f },
};

// four coarse values, one per byte. x: the state, ph: step & 3,
// q: which four of the step
GGML_FITQ_FN uint32_t ggml_fitq_coarse(uint32_t x, int ph, int mode, int q, const uint32_t * k0, const uint32_t * k1) {
    const uint32_t a = x*k0[ph];
    if (mode == GGML_FITQ_Q3 || mode == GGML_FITQ_Q4) {
        const uint32_t b = x*k1[ph];
        const uint32_t s = a - 15u*((a >> 4) & 0x0F0F0F0Fu);
        return mode == GGML_FITQ_Q3 ? s + (b & 0x0F0F0F0Fu) : s + (b - 15u*((b >> 4) & 0x0F0F0F0Fu));
    }
    if (mode == GGML_FITQ_Q2) {
        const uint32_t y = q == 0 ? a : x*k1[ph];
        return y - 15u*((y >> 4) & 0x0F0F0F0Fu);
    }
    if (mode == GGML_FITQ_U4) {
        return (a >> (4*q)) & 0x0F0F0F0Fu;
    }
    if (mode == GGML_FITQ_TER) {
        return ((a - ((a >> 1) & 0x55555555u)) >> (2*q)) & 0x03030303u;
    }
    return (a >> (2*q)) & 0x03030303u;
}

static const uint32_t ggml_fitq_k0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t ggml_fitq_k1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

// four fine values of a step, one per byte. w: after the coarse
// words
GGML_FITQ_FN uint32_t ggml_fitq_fine(const uint32_t * w, int t, int f_bits) {
    if (f_bits == 1) {
        return (w[t >> 3] >> (t & 7)) & 0x01010101u;
    }
    if (f_bits == 2) {
        return (w[t >> 2] >> (2*(t & 3))) & 0x03030303u;
    }
    if (f_bits == 4) {
        return (w[t >> 1] >> (4*(t & 1))) & 0x0F0F0F0Fu;
    }
    if (f_bits == 3) {
        const uint32_t * u = w + 3*(t >> 3);
        const int s = t & 7;
        if (s < 6) {
            return (u[s >> 1] >> (3*(s & 1))) & 0x07070707u;
        }
        return s == 6 ? ((u[0] >> 6) & 0x03030303u) | ((u[1] >> 4) & 0x04040404u)
                      : ((u[1] >> 7) & 0x01010101u) | ((u[2] >> 5) & 0x06060606u);
    }
    return 0;
}

// the l bits that end with step t, of a ring with n bits
GGML_FITQ_FN uint32_t ggml_fitq_state(const uint32_t * w, int t, int ks, int l, int n) {
    int from = (t + 1)*ks - l;
    from += from < 0 ? n : 0;
    // two or three words, the ring may end inside
    uint64_t x = 0;
    int have = 0;
    while (have < l) {
        const int bit  = from & 31;
        const int left = 32 - bit < n - from ? 32 - bit : n - from;
        const int take = left < l - have ? left : l - have;
        const uint32_t part = (w[from >> 5] << bit) >> (32 - take);
        x = (x << take) | part;
        have += take;
        from += take;
        from  = from == n ? 0 : from;
    }
    return (uint32_t) x;
}

// For products with more tokens, a GPU unpacks the weights first
#define GGML_FITQ_UNPACK_TOKENS 32

// with size bytes each. So many rows at a time: 128 MiB, and as
// much for the results if that's a part of the rows
GGML_FITQ_FN int64_t ggml_fitq_part(int64_t n_cols, int64_t n_rows, int64_t n_tokens, int64_t size) {
    const int64_t most = 128*1024*1024;
    if (n_rows*n_cols*size <= most) {
        return n_rows;
    }
    const int64_t a = most/(n_cols*size)/16*16;
    const int64_t b = most/(n_tokens*4)/16*16;
    const int64_t n = a < b ? a : b;
    return n < 16 ? 16 : n < n_rows ? n : n_rows;
}

// the memory for that in bytes: weights, inputs and (on some
// GPUs) results as BF16, or the weights as F32
GGML_FITQ_FN int64_t ggml_fitq_work(int64_t n_cols, int64_t n_rows, int64_t n_tokens) {
    int64_t res = 0;
    if (n_tokens <= GGML_FITQ_UNPACK_TOKENS) {
        return res;
    }
    for (int64_t size = 2; size <= 4; size += 2) {
        const int64_t part = ggml_fitq_part(n_cols, n_rows, n_tokens, size);
        const int64_t n = part*n_cols*size + (size == 2 ? 2*(n_cols + part)*n_tokens : 0) + (part < n_rows ? 4*part*n_tokens : 0);
        res = n > res ? n : res;
    }
    return res;
}

#ifdef __cplusplus
extern "C" {
#endif

// the code of a type, NULL for the types of others
GGML_API const struct ggml_fitq_code * ggml_fitq_code_of(enum ggml_type type);

// A matrix: strips of 16 rows, their tiles one after the other.
// The scale of each row is a tensor of its own (NAME.scale)
GGML_API void ggml_fitq_to_float(enum ggml_type type, const void * w, const float * scale, int64_t n_rows, int64_t n_per_row, float * dst);

// n values (0..240) of a ring, n = 256 for a tile
GGML_API void ggml_fitq_decode(const struct ggml_fitq_code * c, const uint32_t * w, int n, uint8_t * q);

// the best ring of a search with n_keep states for x[n], in
// units of the scale of its row. weight: what an error costs in
// each of the 16 columns, or NULL. Returns the squared error
GGML_API float ggml_fitq_encode(const struct ggml_fitq_code * c, const float * x, int n, int n_keep, const float * weight, uint32_t * w);

#ifdef __cplusplus
}
#endif
