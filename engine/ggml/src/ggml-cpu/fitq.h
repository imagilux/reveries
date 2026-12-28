#pragma once

// products with FITQ weights on the CPU

#include "ggml-fitq.h"

#ifdef __cplusplus
extern "C" {
#endif

// y[j][row] = w[row]*x[j] for the strips of 16 rows that begin
// in [r0, r1), without the scales of the rows. x: Q8_0
void ggml_cpu_fitq_rows(enum ggml_type type, const void * w, int64_t n_cols, int64_t r0, int64_t r1, int n, const void * const * x, float * const * y);

#ifdef __cplusplus
}
#endif
