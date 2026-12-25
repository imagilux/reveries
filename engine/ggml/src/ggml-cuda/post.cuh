#include "common-context.cuh"

// internal op: I32 values to pinned host memory, for a CPU that
// waits for them while the graph runs on

bool ggml_cuda_post_supported(const ggml_tensor * op);

void ggml_cuda_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
