#pragma once

#include "common-context.cuh"

// HIP launches the kernels of a captured graph one by one, and
// the GPU needs about 2 us for each. With replay it gets a graph
// as one buffer of commands: about 0.3 us for each kernel

struct ggml_cuda_graph_instance;

// can this GPU do it?
bool ggml_cuda_replay_supported(int device);

// can the CPU write to the GPU's memory? replay needs that
bool ggml_cuda_replay_rebar(int device);

// copies in GPU memory: as a kernel if graphs are replayed, and
// on AMD if there are gaps between the rows
void ggml_cuda_replay_copy(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size);
void ggml_cuda_replay_copy(ggml_backend_cuda_context & ctx, void * dst, size_t dst_pitch, const void * src, size_t src_pitch, size_t width, size_t height);

// zeros in GPU memory, the same way
void ggml_cuda_replay_zero(ggml_backend_cuda_context & ctx, void * dst, size_t size);

// before an executable is updated: the GPU no longer needs it
void ggml_cuda_replay_forget(ggml_cuda_graph_instance & instance);

// for a new or updated executable: can it be replayed?
void ggml_cuda_replay_check(ggml_cuda_graph_instance & instance, cudaGraph_t graph);

// launches a graph that was launched before
void ggml_cuda_replay_launch(ggml_backend_cuda_context & ctx, ggml_cuda_graph_instance & instance);

// before HIP uses the stream again (ctx.stream() does it)
void ggml_cuda_replay_end(ggml_backend_cuda_context & ctx);

// before the queues of a context are destroyed
void ggml_cuda_replay_close(ggml_backend_cuda_context & ctx);

// before memory is freed: until all launches are done
void ggml_cuda_replay_wait();

// without HIP: small data in the queue that computes, or copies
// with both DMA engines (copy_on). false: HIP has to do it
bool ggml_cuda_replay_upload  (ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size);
bool ggml_cuda_replay_download(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size);

// events between such queues, false: it is one of HIP
bool ggml_cuda_replay_event_record(ggml_backend_cuda_context & ctx, cudaEvent_t event);
bool ggml_cuda_replay_event_wait(ggml_backend_cuda_context & ctx, cudaEvent_t event);
bool ggml_cuda_replay_event_synchronize(cudaEvent_t event);
void ggml_cuda_replay_event_free(cudaEvent_t event);
