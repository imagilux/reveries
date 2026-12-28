#pragma once

#include "common-context.cuh"

#ifndef GGML_FITQ_FN
#define GGML_FITQ_FN static __host__ __device__ __forceinline__
#endif
#include "ggml-fitq.h"

// products with FITQ weights, see ggml-fitq.h

bool ggml_cuda_fitq_supported(const ggml_tensor * op);

// with the scales of the rows
void ggml_cuda_fitq_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// single rows of a product (ggml_internal_fitq_rows)
bool ggml_cuda_fitq_rows_supported(const ggml_tensor * op);
void ggml_cuda_fitq_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
