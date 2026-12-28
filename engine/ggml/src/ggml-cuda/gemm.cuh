#pragma once

#include "common-context.cuh"

// gemm: prompt kernels of reveries for RDNA4

// from 9 tokens: F32 weights, or at most 8 rows of F32 or
// BF16 weights; from 17 all BF16 and F16 weights. false if
// not used
bool ggml_cuda_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// BF16 values in tiles of 16 x 16, for the matrix units. Of a
// tile, thread i has 8 values: row i%16, from column i/16*8 on.
// n_cols is a multiple of 32. Only for RDNA4
struct ggml_cuda_tiles {
    const void *  w;          // a strip of 16 rows after the other
    const void *  x;          // the same for the tokens
    const float * scale;      // of the rows, or nullptr
    int           scale_step; // 0: one for all
    float         unit;       // a factor for all results
    float *       y;
    int64_t       stride_y;
    int           n_cols;
    int           n_rows;
    int           n_tokens;
};
size_t ggml_cuda_tiles_size  (int64_t n_cols, int64_t n_rows); // bytes
void   ggml_cuda_tiles_inputs(const float * x, int64_t stride_x, void * tiles, int n_cols, int n_tokens, cudaStream_t stream);
void   ggml_cuda_tiles_mul   (const ggml_cuda_tiles & t, cudaStream_t stream);
