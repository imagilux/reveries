#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include "fitq.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#include <cstdint>

void ggml_cpu_fitq_rows(ggml_type type, const void * w, int64_t n_cols, int64_t r0, int64_t r1, int n, const void * const * x, float * const * y) {
    const ggml_fitq_code * c = ggml_fitq_code_of(type);
    const int64_t n_tiles = n_cols/16;
    uint8_t q[256];
    for (int64_t strip = (r0 + 15)/16; 16*strip < r1; strip++) {
        const uint32_t * tile = (const uint32_t *) w + strip*n_tiles*c->words;
        for (int j = 0; j < n; j++) {
            for (int r = 0; r < 16; r++) {
                y[j][16*strip + r] = 0.0f;
            }
        }
        for (int64_t k = 0; k < n_tiles; k++, tile += c->words) {
            ggml_fitq_decode(c, tile, 256, q);
            for (int j = 0; j < n; j++) {
                const block_q8_0 & b = ((const block_q8_0 *) x[j])[k/2];
                const int8_t * a = b.qs + 16*(k%2);
                const float    s = GGML_CPU_FP16_TO_FP32(b.d)*c->unit;
                int32_t all = 0;
                for (int i = 0; i < 16; i++) {
                    all += a[i];
                }
                const float low = c->centre*(float) all;
                float * out = y[j] + 16*strip;
                for (int r = 0; r < 16; r++) {
                    int32_t sum = 0;
                    for (int i = 0; i < 16; i++) {
                        sum += (int32_t) q[16*r + i]*a[i];
                    }
                    out[r] += s*((float) sum - low);
                }
            }
        }
    }
}
