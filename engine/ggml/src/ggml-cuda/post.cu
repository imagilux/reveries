#include "common-context.cuh"
#include "common-launch.cuh"
#include "post.cuh"

// params: addresses of host memory
static char * post_host(const ggml_tensor * op, int i) {
    int64_t addr;
    memcpy(&addr, (const char *) &op->op_params[GGML_INTERNAL_OP_PARAMS] + i*sizeof(addr), sizeof(addr));
    return (char *) (intptr_t) addr;
}

// nullptr: only measured
static bool post_is_pinned(const void * host) {
    cudaPointerAttributes attr;
    if (host != nullptr && cudaPointerGetAttributes(&attr, host) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return host == nullptr || (attr.type == cudaMemoryTypeHost && attr.devicePointer == host);
}

static bool post_is_plain(const ggml_tensor * t) {
    return t != nullptr && (t->type == GGML_TYPE_I32 || t->type == GGML_TYPE_F32) && ggml_is_contiguous(t);
}

// without a graph, HIP can hold kernels back
static void post_flush(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusNone) {
        (void) cudaStreamQuery(stream);
        (void) cudaGetLastError(); // "not ready" is fine
    }
}

bool ggml_cuda_post_supported(const ggml_tensor * op) {
    return post_is_plain(op->src[0]) && post_is_pinned(post_host(op, 0));
}

// each value tells the CPU itself that it is there
static __global__ void post_kernel(const int32_t * values, int32_t * host, const int n) {
    ggml_cuda_pdl_sync();
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        *(volatile int32_t *) (host + i) = values[i];
    }
    __threadfence_system();
}

void ggml_cuda_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n = (int) ggml_nelements(dst);
    // floats: a few reads and writes per lane
    const dim3 blocks(dst->src[0]->type == GGML_TYPE_F32 ? (n + 1023)/1024 : 1);
    const dim3 lanes (dst->src[0]->type == GGML_TYPE_F32 ? 256 : 32);
    const ggml_cuda_kernel_launch_params launch_params(blocks, lanes, 0, ctx.stream());
    ggml_cuda_kernel_launch(post_kernel, launch_params, (const int32_t *) dst->src[0]->data, (int32_t *) post_host(dst, 0), n);
    post_flush(ctx.stream());
}

bool ggml_cuda_take_supported(const ggml_tensor * op) {
    return post_is_plain(op->src[0]) && op->src[0]->ne[0] % 4 == 0 &&
        post_is_pinned(post_host(op, 0)) && post_is_pinned(post_host(op, 1));
}

// grid: parts of a row, rows
static __global__ void take_kernel(const float4 * host, const int32_t * at, float4 * dst, const int n) {
    ggml_cuda_pdl_sync();
    const int row  = blockIdx.y;
    const int from = at == nullptr ? row : *(volatile const int32_t *) (at + row);
    if (from < 0) {
        return;
    }
    const float4 * src = host + (int64_t) from*n;
    float4       * res = dst  + (int64_t) row*n;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        res[i] = src[i];
    }
}

void ggml_cuda_take(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n = (int) (dst->ne[0]/4);
    const dim3 grid((n + 511)/512, ggml_nrows(dst));
    const ggml_cuda_kernel_launch_params launch_params(grid, 128, 0, ctx.stream());
    ggml_cuda_kernel_launch(take_kernel, launch_params, (const float4 *) post_host(dst, 0), (const int32_t *) post_host(dst, 1), (float4 *) dst->data, n);
}

#ifdef GGML_USE_HIP
bool ggml_cuda_hold_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 && post_is_pinned(post_host(op, 0));
}

// some cards sleep after 0.1 ms without work and wake up slowly
static __global__ void hold_kernel(int32_t * count, const int32_t * done) {
    const int32_t n = ++count[0];
    for (int i = 0; i < 40000 && *(volatile const int32_t *) done < n; ++i) {
        __asm__ volatile("s_sleep 20");
    }
}

void ggml_cuda_hold(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_kernel_launch_params launch_params(1, 1, 0, ctx.stream());
    ggml_cuda_kernel_launch(hold_kernel, launch_params, (int32_t *) dst->data, (const int32_t *) post_host(dst, 0));
    post_flush(ctx.stream());
}
#else
bool ggml_cuda_hold_supported(const ggml_tensor *) {
    return false;
}

void ggml_cuda_hold(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("not supported");
}
#endif
