#include "common-context.cuh"

// internal op: I32 values to pinned host memory, for a CPU that
// waits for them while the graph runs on

bool ggml_cuda_post_supported(const ggml_tensor * op);

void ggml_cuda_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// rows from the host, in place; the second address has the source
// of each row, -1 keeps the row. Without it: all, in order
bool ggml_cuda_take_supported(const ggml_tensor * op);
void ggml_cuda_take(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// keeps the GPU awake: the n-th one ends when the host has n
bool ggml_cuda_hold_supported(const ggml_tensor * op);
void ggml_cuda_hold(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
