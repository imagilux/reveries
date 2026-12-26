#include "common-context.cuh"

// internal ops for K and V in pinned host memory

bool ggml_cuda_kv_store_supported (const ggml_tensor * op);
bool ggml_cuda_kv_select_supported(const ggml_tensor * op);
bool ggml_cuda_kv_mask_supported  (const ggml_tensor * op);
bool ggml_cuda_kv_list_supported  (const ggml_tensor * op);
bool ggml_cuda_kv_load_supported  (const ggml_tensor * op);
bool ggml_cuda_kv_assign_supported(const ggml_tensor * op);
bool ggml_cuda_kv_fill_supported  (const ggml_tensor * op);

void ggml_cuda_kv_store (ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_kv_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_kv_mask  (ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_kv_list  (ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_kv_load  (ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_kv_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_kv_fill  (ggml_backend_cuda_context & ctx, ggml_tensor * dst);
