#include "common-context.cuh"
#include "common-launch.cuh"
#include "post.cuh"

// params: address of the host memory
static int32_t * post_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (int32_t *) (intptr_t) addr;
}

bool ggml_cuda_post_supported(const ggml_tensor * op) {
    const ggml_tensor * values = op->src[0];
    if (values == nullptr || values->type != GGML_TYPE_I32 || !ggml_is_contiguous(values)) {
        return false;
    }
    int32_t * host = post_host(op);
    cudaPointerAttributes attr;
    if (host != nullptr && cudaPointerGetAttributes(&attr, host) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return host == nullptr || (attr.type == cudaMemoryTypeHost && attr.devicePointer == host);
}

// each value tells the CPU itself that it is there
static __global__ void post_kernel(const int32_t * values, int32_t * host, const int n) {
    ggml_cuda_pdl_sync();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        *(volatile int32_t *) (host + i) = values[i];
    }
    __threadfence_system();
}

void ggml_cuda_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params(1, 32, 0, stream);
    ggml_cuda_kernel_launch(post_kernel, launch_params, (const int32_t *) dst->src[0]->data, post_host(dst), (int) ggml_nelements(dst));

    // without a graph, HIP can hold kernels back
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusNone) {
        (void) cudaStreamQuery(stream);
        (void) cudaGetLastError(); // "not ready" is fine
    }
}
