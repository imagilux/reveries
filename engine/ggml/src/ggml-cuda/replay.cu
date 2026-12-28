#include "graph.cuh"
#include "common-launch.cuh"
#include "replay.cuh"

// all lanes of all groups take turns
template <typename T>
static __global__ void replay_copy_kernel(char * dst, const size_t dst_pitch, const char * src, const size_t src_pitch, const uint32_t n, const uint32_t rows) {
    for (uint64_t i = blockIdx.x*blockDim.x + threadIdx.x; i < (uint64_t) n*rows; i += gridDim.x*blockDim.x) {
        const uint32_t row = rows == 1 ? 0 : (uint32_t) i/n;
        const uint32_t col = (uint32_t) i - row*n;
        ((T *) (dst + row*dst_pitch))[col] = ((const T *) (src + row*src_pitch))[col];
    }
}

static __global__ void replay_zero_kernel(uint8_t * dst, const uint32_t n) {
    for (uint32_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        dst[i] = 0;
    }
}

// 8 waves per group, never a multiple of 2048 waves
static int replay_groups(const uint64_t n) {
    return (int) std::min<uint64_t>((n + 2047)/2048, 500);
}

void ggml_cuda_replay_copy(ggml_backend_cuda_context & ctx, void * dst, size_t dst_pitch, const void * src, size_t src_pitch, size_t width, size_t height) {
    const size_t bits = (size_t) dst | (size_t) src | width | (height > 1 ? dst_pitch | src_pitch : 0);
    const size_t size = bits % 16 == 0 ? 16 : bits % 4 == 0 ? 4 : 1;
    const uint64_t n  = width/size;
    if (!ctx.replay_on || n == 0 || height == 0 || n*height > UINT32_MAX/2) {
        if (height == 1) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, width, cudaMemcpyDeviceToDevice, ctx.stream()));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, height, cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        return;
    }
    const ggml_cuda_kernel_launch_params launch_params(replay_groups(n*height), 256, 0, ctx.stream());
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params, (char *) dst, dst_pitch, (const char *) src, src_pitch, (uint32_t) n, (uint32_t) height);
    };
    if (size == 16) {
        launch(replay_copy_kernel<int4>);
    } else if (size == 4) {
        launch(replay_copy_kernel<int32_t>);
    } else {
        launch(replay_copy_kernel<uint8_t>);
    }
}

void ggml_cuda_replay_copy(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size) {
    ggml_cuda_replay_copy(ctx, dst, size, src, size, size, 1);
}

void ggml_cuda_replay_zero(ggml_backend_cuda_context & ctx, void * dst, size_t size) {
    if (!ctx.replay_on || size == 0 || size > UINT32_MAX/2) {
        CUDA_CHECK(cudaMemsetAsync(dst, 0, size, ctx.stream()));
        return;
    }
    const ggml_cuda_kernel_launch_params launch_params(replay_groups(size), 256, 0, ctx.stream());
    ggml_cuda_kernel_launch(replay_zero_kernel, launch_params, (uint8_t *) dst, (uint32_t) size);
}

#if defined(GGML_HIP_HSA) && defined(USE_CUDA_GRAPH)

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#if defined(__x86_64__)
#include <smmintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

// Packets and registers: ROCR-Runtime (AqlQueue::ExecutePM4),
// Linux (amdgpu/nvd.h) and Mesa (RADV). The values are those
// that the GPU's firmware sets when HIP launches the kernel

// the start of a kernel object, see LLVM's AMDGPU guide
struct replay_descriptor {
    uint32_t group_size;
    uint32_t private_size;
    uint32_t kernarg_size;
    uint32_t reserved0;
    int64_t  entry;
    uint32_t reserved1[5];
    uint32_t rsrc3;
    uint32_t rsrc1;
    uint32_t rsrc2;
    uint16_t properties;
    uint16_t preload;
    uint32_t reserved2;
};
static_assert(sizeof(replay_descriptor) == 64, "unexpected size");

// AMD's packet for a buffer of commands
struct replay_packet {
    uint16_t     header;
    uint16_t     format;
    uint32_t     jump[4];
    uint32_t     remaining;
    uint32_t     reserved[8];
    hsa_signal_t signal;
};
static_assert(sizeof(replay_packet) == 64, "unexpected size");

enum : uint32_t {
    PM4_DISPATCH_DIRECT = 0x15,
    PM4_WRITE_DATA      = 0x37,
    PM4_INDIRECT_BUFFER = 0x3f,
    PM4_EVENT_WRITE     = 0x46,
    PM4_ACQUIRE_MEM     = 0x58,
    PM4_SET_SH_REG      = 0x76,
};

enum : uint32_t { // byte addresses
    COMPUTE_START_X      = 0xb810,
    COMPUTE_NUM_THREAD_X = 0xb81c,
    COMPUTE_PGM_LO       = 0xb830,
    COMPUTE_PGM_RSRC1    = 0xb848,
    COMPUTE_PGM_RSRC3    = 0xb8a0,
    COMPUTE_USER_DATA_0  = 0xb900,
};

enum : uint32_t { // caches: scalar and vector L0, L2
    GLK_INV = 1u << 7,
    GLV_INV = 1u << 8,
    GL2_INV = 1u << 14,
    GL2_WB  = 1u << 15,
};

// a part of a graph
struct replay_piece {
    uint32_t start  = 0;
    uint32_t dwords = 0; // 0: a kernel that needs a packet
    hsa_kernel_dispatch_packet_t packet {};
};

struct replay_writer {
    std::vector<replay_piece>                 pieces;
    std::vector<uint32_t>                     data;
    std::map<uint32_t, std::vector<uint32_t>> regs; // what is set
    bool open = false;

    void begin() {
        open = true;
        pieces.emplace_back();
        pieces.back().start = (uint32_t) data.size();
        regs.clear();
        caches(GLK_INV | GLV_INV | GL2_INV | GL2_WB); // copies wrote to the memory
        set(COMPUTE_START_X, { 0, 0, 0 });
    }

    void end() {
        if (open) {
            wait();
            pieces.back().dwords = (uint32_t) data.size() - pieces.back().start;
            open = false;
        }
    }

    static uint32_t head(uint32_t op, size_t n) {
        return 3u << 30 | (uint32_t) (n - 1) << 16 | op << 8;
    }

    void packet(uint32_t op, std::initializer_list<uint32_t> body) {
        data.push_back(head(op, body.size()));
        data.insert(data.end(), body);
    }

    void set(uint32_t reg, const std::vector<uint32_t> & values) {
        std::vector<uint32_t> & old = regs[reg];
        if (old != values) {
            data.push_back(head(PM4_SET_SH_REG, values.size() + 1));
            data.push_back((reg - 0xb000)/4);
            data.insert(data.end(), values.begin(), values.end());
            old = values;
        }
    }

    // until all kernels before are done
    void wait() {
        packet(PM4_EVENT_WRITE, { 7u | 4u << 8 }); // CS_PARTIAL_FLUSH
    }

    void caches(uint32_t what) {
        packet(PM4_ACQUIRE_MEM, { 0, 0xffffffff, 0xff, 0, 0, 1, what });
    }
};

// a signal that others wait for: a batch of copies, or a point
// in a queue. Only used again when nobody waits for it any more
struct replay_point {
    hsa_signal_t signal {};
    std::vector<std::pair<hsa_queue_t *, uint64_t>> packets; // that wait
    std::vector<hsa_signal_t>                       copies;  // the same

    void reuse();
};

// a copy that may still run
struct replay_flight {
    const char * dst;
    const char * src;
    size_t       size;
    size_t       batch;

    static bool meet(const char * a, size_t n, const char * b, size_t m) { return a < b + m && b < a + n; }

    // is the order of the two important?
    bool blocks(const char * to, const char * from, size_t n) const {
        return meet(to, n, dst, size) || meet(to, n, src, size) || meet(from, n, dst, size);
    }
};

struct ggml_cuda_replay {
    const int     device;
    hsa_queue_t * queue = nullptr;
    hsa_agent_t   gpu {};
    hsa_agent_t   cpu {};
    hsa_signal_t  gate {};    // 1: the queue stands still
    hsa_signal_t  running {}; // launches that are not done
    hsa_amd_hdp_flush_t hdp {};

    std::vector<replay_point>   marks;   // take turns
    size_t next_mark = 0;

    // copies of a second stream, the DMA engines get them directly
    std::vector<replay_point>   batches; // take turns
    std::vector<replay_point *> deps;    // the copies wait for them
    std::vector<replay_flight>  flights; // later ones can overtake
    std::vector<uint32_t>       engines;
    size_t oldest   = 0;     // all batches before it are done
    size_t batch    = 0;
    size_t n_copies = 0;
    bool   open     = false; // the batch can get more copies
    bool   waits    = false; // no copy has taken the last deps

    char * memory = nullptr;
    std::map<size_t, size_t> used; // start -> end
    std::unordered_map<uint64_t, replay_descriptor> kernels;

    // small uploads take turns in the first part of the memory
    std::vector<hsa_signal_t> uploads;
    size_t   upload = 0;
    uint32_t n_write_back = 0; // dwords, behind the uploads

    static constexpr size_t SPLIT       = 4u << 20;     // larger copies use both engines
    static constexpr size_t MEMORY      = 16u << 20;
    static constexpr size_t N_POINTS    = 256;
    static constexpr size_t MAX_DEPS    = 4;            // the runtime has an array of 5
    static constexpr size_t MAX_FLIGHTS = 128;
    static constexpr size_t N_UPLOADS   = 64;
    static constexpr size_t UPLOAD      = 16384;       // bytes
    static constexpr size_t UPLOAD_SLOT = UPLOAD + 256; // with the commands

    explicit ggml_cuda_replay(int device) : device(device) {}
    ~ggml_cuda_replay();
    void     close();
    bool     init(ggml_backend_cuda_context & ctx);
    bool     init_copies();
    bool     copy(void * dst, const void * src, size_t size, bool to_gpu);
    std::vector<replay_point *> pending(size_t last);
    void     depend(replay_point * point);
    void     depend(const ggml_cuda_replay & other, const std::vector<replay_point *> & points);
    bool     has_mark(const replay_point * p) const { return p >= marks.data() && p < marks.data() + marks.size(); }
    bool     has_batch(const replay_point * p) const { return p >= batches.data() && p < batches.data() + batches.size(); }
    void     write(void * dst, const void * src, size_t size);
    void     write_back(hsa_signal_t signal);
    void     jump(uint64_t code, uint32_t dwords, hsa_signal_t signal);
    void     flush(const void * last) const;
    bool     mark(cudaStream_t stream) const;
    void     wait() const;
    char   * alloc(size_t size);
    uint64_t push(const void * packet);
    bool     listen(cudaGraphExec_t graph, cudaStream_t stream, std::vector<hsa_kernel_dispatch_packet_t> & res);
    bool     record(ggml_cuda_graph_instance & instance, cudaStream_t stream);

    const replay_descriptor * descriptor(uint64_t kernel);
    const char * translate(const std::vector<hsa_kernel_dispatch_packet_t> & packets, int n_kernels,
        uint64_t args_at, std::vector<char> & args, replay_writer & out);
};

struct ggml_cuda_replay_commands {
    std::shared_ptr<ggml_cuda_replay> owner;
    size_t       at     = 0; // in the memory: arguments, commands
    size_t       n_args = 0;
    std::vector<replay_piece> pieces;

    ~ggml_cuda_replay_commands() {
        owner->wait();
        owner->used.erase(at);
    }
};

static __global__ void replay_queue_kernel(uint64_t * res) {
    *res = (uint64_t) __builtin_amdgcn_queue_ptr();
}

static __global__ void replay_marker_kernel() {}

// events that HIP does not know
struct replay_event {
    ggml_cuda_replay * owner = nullptr;
    size_t             at    = 0;
    bool               is_mark = false; // or a batch of copies
    std::vector<replay_point *> deps;   // no batch has them
};
static std::unordered_map<cudaEvent_t, replay_event> replay_events;

static std::mutex                   replay_mutex;
static std::set<ggml_cuda_replay *> replay_all;
static std::atomic<bool>            replay_failed { false };

// all is done, and nothing refers to it any more
void ggml_cuda_replay::close() {
    wait();
    std::lock_guard<std::mutex> lock(replay_mutex);
    replay_all.erase(this);
    for (auto * points : { &marks, &batches }) {
        for (replay_point & p : *points) {
            p.reuse(); // others may still look at the signal
        }
    }
    for (auto it = replay_events.begin(); it != replay_events.end(); ) {
        it = it->second.owner == this ? replay_events.erase(it) : std::next(it);
    }
    const auto is_ours = [&](const replay_point * p) { return has_mark(p) || has_batch(p); };
    const auto drop    = [&](std::vector<replay_point *> & points) { points.erase(std::remove_if(points.begin(), points.end(), is_ours), points.end()); };
    for (auto & [event, e] : replay_events) {
        drop(e.deps);
    }
    const auto is_batch = [&](hsa_signal_t signal) {
        return std::any_of(batches.begin(), batches.end(), [&](const replay_point & b) { return b.signal.handle == signal.handle; });
    };
    for (ggml_cuda_replay * other : replay_all) {
        drop(other->deps);
        for (auto * points : { &other->marks, &other->batches }) {
            for (replay_point & p : *points) {
                p.packets.erase(std::remove_if(p.packets.begin(), p.packets.end(), [&](const auto & x) { return x.first == queue; }), p.packets.end());
                p.copies.erase(std::remove_if(p.copies.begin(), p.copies.end(), is_batch), p.copies.end());
            }
        }
    }
}

ggml_cuda_replay::~ggml_cuda_replay() {
    close();
    if (memory != nullptr) {
        hsa_amd_memory_pool_free(memory);
    }
    std::vector<hsa_signal_t> signals = uploads;
    signals.push_back(gate);
    signals.push_back(running);
    for (const auto * points : { &marks, &batches }) {
        for (const replay_point & p : *points) {
            signals.push_back(p.signal);
        }
    }
    for (hsa_signal_t signal : signals) {
        if (signal.handle != 0) {
            hsa_signal_destroy(signal);
        }
    }
}

// only the GPU and this thread look at them, so no interrupts
static bool replay_signal(hsa_signal_t & signal) {
    return hsa_amd_signal_create(0, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &signal) == HSA_STATUS_SUCCESS;
}

static void replay_signal_wait(hsa_signal_t signal) {
    while (signal.handle != 0 && hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) > 0) {}
}

// the CPU agent local to the GPU: its system RAM is what the CPU writes and
// the command processor fetches; fall back to the first CPU agent
static hsa_agent_t replay_cpu_agent(hsa_agent_t gpu) {
    hsa_agent_t cpu {};
    hsa_agent_get_info(gpu, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_NEAREST_CPU, &cpu);
    if (cpu.handle == 0) {
        hsa_iterate_agents([](hsa_agent_t agent, void * data) {
            hsa_device_type_t type;
            hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
            hsa_agent_t & cpu = *(hsa_agent_t *) data;
            cpu = type == HSA_DEVICE_TYPE_CPU && cpu.handle == 0 ? agent : cpu;
            return HSA_STATUS_SUCCESS;
        }, &cpu);
    }
    return cpu;
}

void replay_point::reuse() {
    replay_signal_wait(signal);
    for (const auto & [queue, packet] : packets) {
        while (hsa_queue_load_read_index_scacquire(queue) <= packet) {
            std::this_thread::yield();
        }
    }
    for (hsa_signal_t batch : copies) {
        replay_signal_wait(batch);
    }
    packets.clear();
    copies.clear();
}

// the calling thread may use another GPU at the moment
struct replay_device {
    const int last = ggml_cuda_get_device();
    explicit replay_device(int device) {
        ggml_cuda_set_device(device);
    }
    ~replay_device() {
        if (ggml_cuda_get_device() != last) {
            CUDA_CHECK(cudaSetDevice(last));
        }
    }
};

// an empty kernel: HIP puts all that the stream waits for before
// it, and later waits for it. false: the stream has a new queue
bool ggml_cuda_replay::mark(cudaStream_t stream) const {
    const replay_device current(device);
    const uint64_t before = hsa_queue_load_write_index_scacquire(queue);
    replay_marker_kernel<<<1, 1, 0, stream>>>();
    CUDA_CHECK(cudaGetLastError());
    return hsa_queue_load_write_index_scacquire(queue) != before;
}

void ggml_cuda_replay::wait() const {
    replay_signal_wait(running);
    for (hsa_signal_t signal : uploads) {
        replay_signal_wait(signal);
    }
    for (const auto * points : { &marks, &batches }) {
        for (const replay_point & p : *points) {
            replay_signal_wait(p.signal);
        }
    }
}

void ggml_cuda_replay_close(ggml_backend_cuda_context & ctx) {
    if (ctx.replay != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream())); // no packet of ours is left
        ctx.replay->close();
    }
}

void ggml_cuda_replay_wait() {
    std::lock_guard<std::mutex> lock(replay_mutex);
    for (const ggml_cuda_replay * replay : replay_all) {
        replay->wait();
    }
}

bool ggml_cuda_replay::init(ggml_backend_cuda_context & ctx) {
    const replay_device current(device);
    const cudaStream_t stream = ctx.stream();
    // a kernel knows the queue it runs in
    uint64_t * res = nullptr;
    CUDA_CHECK(cudaMallocHost((void **) &res, sizeof(uint64_t)));
    *res = 0;
    replay_queue_kernel<<<1, 1, 0, stream>>>(res);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    queue = (hsa_queue_t *) *res;
    CUDA_CHECK(cudaFreeHost(res));
    if (queue == nullptr || queue->size < 1024 || (queue->size & (queue->size - 1)) != 0 || queue->type == HSA_QUEUE_TYPE_SINGLE) {
        return false;
    }

    if (!mark(stream) || hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_AGENT, &gpu) != HSA_STATUS_SUCCESS) {
        return false;
    }
    cpu = replay_cpu_agent(gpu);
    if (cpu.handle == 0) {
        GGML_LOG_WARN("%s: no CPU agent, replay is off\n", __func__);
        return false;
    }
    // The command processor fetches this buffer like an instruction fetch:
    // the memory must be mapped EXECUTABLE in the queue's context. Two
    // allocations fail on gfx1200: the GPU's coarse VRAM pool is not
    // CPU-writable there (ROCm PR #18778), so the CPU memcpy faults, and hip
    // allocations (hipMallocManaged etc.) are CPU-writable but not
    // executable-mapped, so the CP faults on the fetch. ROCR's own
    // ExecutePM4 avoids both by allocating its IB from the CPU agent's
    // kernarg pool with the executable flag (amd_gpu_agent.cpp,
    // InitAllocators); do the same, trying the fine-grained pools kernarg
    // first until one accepts the allocation.
    std::vector<hsa_amd_memory_pool_t> pools;
    hsa_amd_agent_iterate_memory_pools(cpu, [](hsa_amd_memory_pool_t pool, void * data) {
        hsa_amd_segment_t segment {};
        uint32_t flags = 0;
        if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) != HSA_STATUS_SUCCESS) {
            return HSA_STATUS_SUCCESS; // unknown segment: skip the pool
        }
        if (segment == HSA_AMD_SEGMENT_GLOBAL) {
            hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
        }
        if (segment == HSA_AMD_SEGMENT_GLOBAL && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED)) {
            ((std::vector<hsa_amd_memory_pool_t> *) data)->push_back(pool);
        }
        return HSA_STATUS_SUCCESS;
    }, &pools);
    std::stable_partition(pools.begin(), pools.end(), [](hsa_amd_memory_pool_t pool) {
        uint32_t flags = 0;
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
        return (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) != 0;
    });
    for (hsa_amd_memory_pool_t pool : pools) {
        if (hsa_amd_memory_pool_allocate(pool, MEMORY, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, (void **) &memory) == HSA_STATUS_SUCCESS) {
            break;
        }
        memory = nullptr;
    }
    if (memory == nullptr) {
        GGML_LOG_WARN("%s: no CPU fine-grained pool accepted a %zu MiB executable allocation, replay is off\n",
            __func__, MEMORY >> 20);
        return false;
    }
    const hsa_agent_t both[2] = { gpu, cpu };
    if (hsa_amd_agents_allow_access(2, both, nullptr, memory) != HSA_STATUS_SUCCESS) {
        GGML_LOG_WARN("%s: the GPU cannot reach the command buffer, replay is off\n", __func__);
        return false; // allow_access maps the CPU's memory into the GPU VM
    }
    // jump() and translate() use the buffer as both a host pointer and a GPU
    // address; pin that assumption for this pool
    hsa_amd_pointer_info_t info {};
    info.size = sizeof(info);
    if (hsa_amd_pointer_info(memory, &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS ||
        info.hostBaseAddress != info.agentBaseAddress) {
        GGML_LOG_WARN("%s: command buffer host and GPU addresses differ, replay is off\n", __func__);
        return false;
    }
    hsa_agent_get_info(gpu, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_HDP_FLUSH, &hdp);
    if (!replay_signal(gate) || !replay_signal(running)) {
        return false;
    }
    uploads.resize(N_UPLOADS);
    for (hsa_signal_t & signal : uploads) {
        if (!replay_signal(signal)) {
            return false;
        }
    }
    marks.resize(N_POINTS);
    for (replay_point & p : marks) {
        if (!replay_signal(p.signal)) {
            return false;
        }
    }
    replay_writer out;
    out.caches(GLK_INV | GLV_INV | GL2_INV | GL2_WB);
    n_write_back = out.data.size();
    char * at = memory + N_UPLOADS*UPLOAD_SLOT;
    memcpy(at, out.data.data(), 4*n_write_back);
    flush(at + 4*n_write_back - 4);
    used[0] = N_UPLOADS*UPLOAD_SLOT + 4096;
    std::lock_guard<std::mutex> lock(replay_mutex);
    replay_all.insert(this);
    return true;
}

char * ggml_cuda_replay::alloc(size_t size) {
    size_t at = 0;
    for (const auto & [start, end] : used) {
        if (start - at >= size) {
            break;
        }
        at = end;
    }
    if (at + size > MEMORY) {
        return nullptr;
    }
    used[at] = at + size;
    return memory + at;
}

// HIP's queues take packets from several threads
uint64_t ggml_cuda_replay::push(const void * packet) {
    const uint64_t at = hsa_queue_add_write_index_screlease(queue, 1);
    while (at - hsa_queue_load_read_index_scacquire(queue) >= queue->size) {
        std::this_thread::yield();
    }
    uint32_t * slot = (uint32_t *) queue->base_address + 16*(at & (queue->size - 1));
    memcpy(slot + 1, (const uint32_t *) packet + 1, 60);
    __atomic_store_n(slot, *(const uint32_t *) packet, __ATOMIC_RELEASE);
    hsa_signal_store_screlease(queue->doorbell_signal, at);
    return at;
}

// starts a buffer of commands when all before is done
void ggml_cuda_replay::jump(uint64_t code, uint32_t dwords, hsa_signal_t signal) {
    replay_packet packet = {};
    packet.header    = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE | 1 << HSA_PACKET_HEADER_BARRIER;
    packet.format    = 1;
    packet.jump[0]   = replay_writer::head(PM4_INDIRECT_BUFFER, 3);
    packet.jump[1]   = (uint32_t) code;
    packet.jump[2]   = (uint32_t) (code >> 32) & 0xffff;
    packet.jump[3]   = dwords | 1u << 23;
    packet.remaining = 10;
    packet.signal    = signal;
    push(&packet);
}

// the GPU sees what the CPU wrote to its memory
void ggml_cuda_replay::flush(const void * last) const {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (hdp.HDP_MEM_FLUSH_CNTL != nullptr) {
        *(volatile uint32_t *) hdp.HDP_MEM_FLUSH_CNTL = 1;
    }
    (void) *(const volatile uint32_t *) last;
}

// before HIP or a copy reads or writes the memory, past L2
void ggml_cuda_replay::write_back(hsa_signal_t signal) {
    jump((uint64_t) (memory + N_UPLOADS*UPLOAD_SLOT), n_write_back, signal);
}

// the data are a part of the commands
void ggml_cuda_replay::write(void * dst, const void * src, size_t size) {
    hsa_signal_t signal = uploads[upload];
    char * at = memory + upload*UPLOAD_SLOT;
    upload = (upload + 1) % N_UPLOADS;
    replay_signal_wait(signal);

    replay_writer out;
    out.caches(GLK_INV | GLV_INV | GL2_INV | GL2_WB); // the write goes past them
    out.data.insert(out.data.end(), { replay_writer::head(PM4_WRITE_DATA, 3 + size/4), 5u << 8 | 1u << 20, // memory, confirmed
            (uint32_t) (uint64_t) dst, (uint32_t) ((uint64_t) dst >> 32) });
    const size_t n = 4*out.data.size();
    memcpy(at, out.data.data(), n);
    memcpy(at + n, src, size);
    flush(at + n + size - 4);
    hsa_signal_store_relaxed(signal, 1);
    jump((uint64_t) at, (uint32_t) (n + size)/4, signal);
}

// from GPU memory: a plain copy takes 15 us per kernel
#if defined(__x86_64__)
__attribute__((target("sse4.1")))
static void replay_read(void * dst, const void * src, size_t size) {
    if ((uintptr_t) src % 16 != 0) {
        memcpy(dst, src, size);
        return;
    }
    size_t i = 0;
    for (; i + 16 <= size; i += 16) {
        _mm_storeu_si128((__m128i *) ((char *) dst + i), _mm_stream_load_si128((__m128i *) ((char *) src + i)));
    }
    memcpy((char *) dst + i, (const char *) src + i, size - i);
}
#else
static void replay_read(void * dst, const void * src, size_t size) {
    memcpy(dst, src, size);
}
#endif

// launches a graph with HIP and copies its packets
bool ggml_cuda_replay::listen(cudaGraphExec_t graph, cudaStream_t stream, std::vector<hsa_kernel_dispatch_packet_t> & res) {
    // the gate is closed in no case for long
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;
    std::thread guard;
    hsa_signal_store_screlease(gate, 1);
    try {
        guard = std::thread([&] {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait_for(lock, std::chrono::milliseconds(200), [&] { return done; });
            hsa_signal_store_screlease(gate, 0);
        });
    } catch (const std::system_error &) { // too many threads
        CUDA_CHECK(cudaGraphLaunch(graph, stream));
        return false;
    }
    // the GPU waits here, so the packets stay as they are
    hsa_barrier_and_packet_t hold = {};
    hold.header        = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE | 1 << HSA_PACKET_HEADER_BARRIER;
    hold.dep_signal[0] = gate;
    const uint64_t from = push(&hold) + 1;

    CUDA_CHECK(cudaGraphLaunch(graph, stream));
    const uint64_t to = hsa_queue_load_write_index_scacquire(queue);
    if (to - from < queue->size) {
        for (uint64_t i = from; i < to; ++i) {
            res.push_back(((const hsa_kernel_dispatch_packet_t *) queue->base_address)[i & (queue->size - 1)]);
        }
    }
    const bool held = hsa_signal_load_scacquire(gate) == 1;
    {
        std::lock_guard<std::mutex> lock(mutex);
        done = true;
    }
    cv.notify_one();
    guard.join();
    return held && !res.empty();
}

const replay_descriptor * ggml_cuda_replay::descriptor(uint64_t kernel) {
    auto it = kernels.find(kernel);
    if (it == kernels.end()) {
        replay_descriptor d;
        if (hsa_memory_copy(&d, (const void *) kernel, sizeof(d)) != HSA_STATUS_SUCCESS) {
            return nullptr;
        }
        it = kernels.emplace(kernel, d).first;
    }
    return &it->second;
}

// the size of the arguments, 0: not known
static size_t replay_n_args(const hsa_kernel_dispatch_packet_t & packet, const replay_descriptor & d) {
    if (d.kernarg_size > 0) {
        return d.kernarg_size;
    }
    // some libraries do not tell: what is there, at most 4 KiB
    hsa_amd_pointer_info_t info;
    info.size = sizeof(info);
    if (hsa_amd_pointer_info(packet.kernarg_address, &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS || info.type != HSA_EXT_POINTER_TYPE_HSA) {
        return 0;
    }
    return std::min<size_t>(4096, info.sizeInBytes - ((const char *) packet.kernarg_address - (const char *) info.agentBaseAddress));
}

// nullptr, or why it is not possible
const char * ggml_cuda_replay::translate(const std::vector<hsa_kernel_dispatch_packet_t> & packets, const int n_kernels,
        const uint64_t args_at, std::vector<char> & args, replay_writer & out) {
    int n = 0;
    for (const hsa_kernel_dispatch_packet_t & p : packets) {
        if ((p.header >> HSA_PACKET_HEADER_TYPE & 0xff) != HSA_PACKET_TYPE_KERNEL_DISPATCH) {
            // HIP's packet at the end of a graph
            if (n == n_kernels) {
                continue;
            }
            return "other packets";
        }
        const replay_descriptor * found = descriptor(p.kernel_object);
        if (found == nullptr) {
            return "no descriptor";
        }
        const replay_descriptor & d = *found;

        // our own copy of the packet and the arguments
        const size_t at     = args.size();
        const size_t n_args = d.properties & 8 ? replay_n_args(p, d) : 0;
        if (n_args == 0 && (d.properties & 8)) {
            return "arguments of unknown size";
        }
        args.resize(GGML_PAD(at + 64 + n_args, 64));
        memcpy(args.data() + at, &p, 64);
        replay_read(args.data() + at + 64, p.kernarg_address, n_args);
        n++;

        const uint32_t size[3] = { p.workgroup_size_x, p.workgroup_size_y, p.workgroup_size_z };
        const uint32_t grid[3] = { p.grid_size_x, p.grid_size_y, p.grid_size_z };
        // bits 1 to 3: the pointers to packet, queue and arguments
        bool simple = p.private_segment_size == 0 && d.private_size == 0 && (d.properties & 0x871) == 0 && d.preload == 0;
        for (int i = 0; i < 3; ++i) {
            simple = simple && size[i] != 0 && grid[i] != 0 && grid[i] % size[i] == 0;
        }
        if (!simple) {
            // a stack: the firmware knows how
            out.end();
            replay_piece piece;
            piece.packet = p;
            const int fence = out.pieces.empty() ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT; // copies before
            piece.packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE | 1 << HSA_PACKET_HEADER_BARRIER |
                fence << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE | HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
            piece.packet.kernarg_address = (void *) (args_at + at + 64);
            out.pieces.push_back(piece);
            continue;
        }

        std::vector<uint32_t> user;
        const auto pointer = [&](uint64_t value) {
            user.push_back((uint32_t) value);
            user.push_back((uint32_t) (value >> 32));
        };
        if (d.properties & 2) {
            pointer(args_at + at);
        }
        if (d.properties & 4) {
            pointer((uint64_t) queue);
        }
        if (d.properties & 8) {
            pointer(args_at + at + 64);
        }

        const bool first = !out.open;
        if (first) {
            out.begin();
        }
        const uint64_t code  = p.kernel_object + d.entry;
        const uint32_t local = (p.group_segment_size + 511)/512;
        out.set(COMPUTE_PGM_LO,       { (uint32_t) (code >> 8), (uint32_t) (code >> 40) });
        out.set(COMPUTE_PGM_RSRC1,    { d.rsrc1, d.rsrc2 | local << 15 });
        out.set(COMPUTE_PGM_RSRC3,    { d.rsrc3 });
        out.set(COMPUTE_NUM_THREAD_X, { size[0], size[1], size[2] });
        if (!user.empty()) {
            out.set(COMPUTE_USER_DATA_0, user);
        }
        if (!first) {
            out.wait();
            out.caches(GLK_INV | GLV_INV);
        }
        // the grid counts threads; bit 15: 32 lanes per wave
        out.data.insert(out.data.end(), { replay_writer::head(PM4_DISPATCH_DIRECT, 4) | 2, grid[0], grid[1], grid[2],
                0x1065u | (d.properties >> 10 & 1u) << 15 });
    }
    out.end();
    return n == n_kernels ? nullptr : "another number of kernels";
}

bool ggml_cuda_replay::record(ggml_cuda_graph_instance & instance, cudaStream_t stream) {
    std::vector<hsa_kernel_dispatch_packet_t> packets;
    if (!listen(instance, stream, packets)) {
        return false;
    }

    // the size of the arguments is only known after a first pass
    std::vector<char> args;
    replay_writer     out;
    const char * why = translate(packets, instance.n_kernels, 0, args, out);
    char * at = why == nullptr ? alloc(GGML_PAD(args.size() + 4*out.data.size(), 4096)) : nullptr;
    if (at == nullptr) {
        GGML_LOG_DEBUG("%s: %d kernels: %s\n", __func__, instance.n_kernels, why != nullptr ? why : "no memory left");
        return true;
    }
    const size_t n_args = args.size();
    args.clear();
    out = replay_writer();
    translate(packets, instance.n_kernels, (uint64_t) at, args, out);
    GGML_ASSERT(args.size() == n_args);

    memcpy(at, args.data(), args.size());
    memcpy(at + n_args, out.data.data(), 4*out.data.size());
    flush(at + n_args + 4*out.data.size() - 4);

    auto commands = std::make_shared<ggml_cuda_replay_commands>();
    commands->at     = at - memory;
    commands->n_args = n_args;
    commands->pieces = out.pieces;
    instance.commands = commands;
    return true;
}

bool ggml_cuda_replay_supported(int device) {
    // several copies count down one signal in RAM
    int atomics = 0;
    return GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) &&
        hipDeviceGetAttribute(&atomics, hipDeviceAttributeHostNativeAtomicSupported, ggml_cuda_info().devices[device].physical_device) == hipSuccess && atomics != 0;
}

void ggml_cuda_replay_forget(ggml_cuda_graph_instance & instance) {
    instance.commands  = nullptr;
    instance.n_kernels = 0;
}

void ggml_cuda_replay_check(ggml_cuda_graph_instance & instance, cudaGraph_t graph) {
    size_t n = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
    bool ok = true;
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        ok = ok && type == cudaGraphNodeTypeKernel;
    }
    instance.n_kernels = ok ? (int) n : 0;
}

static bool replay_ready(ggml_backend_cuda_context & ctx) {
    if (ctx.replay_on && ctx.replay == nullptr) {
        ctx.replay = std::make_shared<ggml_cuda_replay>(ctx.device);
        ctx.replay_on = ctx.replay->init(ctx);
        if (!ctx.replay_on) {
            replay_failed = true;
            GGML_LOG_WARN("%s: not possible here, HIP launches the kernels\n", __func__);
        }
    }
    return ctx.replay_on;
}

void ggml_cuda_replay_launch(ggml_backend_cuda_context & ctx, ggml_cuda_graph_instance & instance) {
    if (!replay_ready(ctx) || instance.n_kernels == 0) {
        CUDA_CHECK(cudaGraphLaunch(instance, ctx.stream()));
        return;
    }

    ggml_cuda_replay & replay = *ctx.replay;
    if (!ctx.replay_clean) {
        // what HIP's stream waits for is not a part of the graph
        if (!replay.mark(ctx.stream())) {
            ctx.replay_on = false;
            CUDA_CHECK(cudaGraphLaunch(instance, ctx.stream()));
            return;
        }
        ctx.replay_clean = true;
    }
    if (instance.commands == nullptr) {
        if (!replay.record(instance, ctx.stream()) || instance.commands == nullptr) {
            instance.n_kernels = 0; // not possible
            return;
        }
        instance.commands->owner = ctx.replay;
        return;
    }

    const ggml_cuda_replay_commands & commands = *instance.commands;
    const uint64_t code = (uint64_t) (replay.memory + commands.at + commands.n_args);
    hsa_signal_add_relaxed(replay.running, 1);
    for (const replay_piece & piece : commands.pieces) {
        const hsa_signal_t signal = &piece == &commands.pieces.back() ? replay.running : hsa_signal_t {};
        if (piece.dwords == 0) {
            hsa_kernel_dispatch_packet_t packet = piece.packet;
            packet.completion_signal = signal;
            replay.push(&packet);
            continue;
        }
        replay.jump(code + 4*piece.start, piece.dwords, signal);
    }
    ctx.replay_open = true;
    ctx.tuned.n_replay++;
}

void ggml_cuda_replay_end(ggml_backend_cuda_context & ctx) {
    if (ctx.replay_open) {
        ctx.replay_open = false;
        if (ctx.copy_on) {
            std::lock_guard<std::mutex> lock(replay_mutex);
            ctx.replay->open = false;
            for (const replay_point * p : ctx.replay->deps) {
                replay_signal_wait(p->signal);
            }
            ctx.replay->deps.clear();
            ctx.replay->wait();
            ctx.replay->flights.clear();
            return;
        }
        ctx.replay->write_back({}); // HIP does not know what is old in L2
        if (!ctx.replay->mark(ctx.stream())) {
            ctx.replay->wait();
            ctx.replay_on = false;
        }
    }
}

bool ggml_cuda_replay::init_copies() {
    const replay_device current(device);
    void * mem = nullptr;
    CUDA_CHECK(cudaMalloc(&mem, 4096));
    hsa_amd_pointer_info_t info;
    info.size = sizeof(info);
    const bool ok = hsa_amd_pointer_info(mem, &info, nullptr, nullptr, nullptr) == HSA_STATUS_SUCCESS;
    CUDA_CHECK(cudaFree(mem));
    if (!ok) {
        return false;
    }
    gpu = info.agentOwner;
    cpu = replay_cpu_agent(gpu);
    if (cpu.handle == 0) {
        GGML_LOG_WARN("%s: no CPU agent, copies are off\n", __func__);
        return false;
    }
    uint32_t n_engines = 0;
    hsa_agent_get_info(gpu, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_NUM_SDMA_ENG, &n_engines);
    for (uint32_t i = 0; i < std::min(n_engines, 2u); ++i) {
        engines.push_back(1u << i);
    }
    if (engines.empty()) {
        return false;
    }
    batches.resize(N_POINTS);
    for (replay_point & b : batches) {
        if (!replay_signal(b.signal)) {
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(replay_mutex);
    replay_all.insert(this);
    return true;
}

// one more copy for the batch, false: HIP has to do it
bool ggml_cuda_replay::copy(void * dst, const void * src, size_t size, bool to_gpu) {
    // pinned memory of the CPU, the GPU may see it elsewhere
    const char * host = (const char *) (to_gpu ? src : dst);
    hsa_amd_pointer_info_t info;
    info.size = sizeof(info);
    if (hsa_amd_pointer_info(host, &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS ||
        (info.type != HSA_EXT_POINTER_TYPE_HSA && info.type != HSA_EXT_POINTER_TYPE_LOCKED)) {
        return false;
    }
    const size_t offset = host - (const char *) info.hostBaseAddress;
    if (offset + size > info.sizeInBytes) {
        return false;
    }
    const char * from = to_gpu ? (const char *) info.agentBaseAddress + offset : (const char *) src;
    char       * to   = to_gpu ? (char *) dst : (char *) info.agentBaseAddress + offset;
    for (const replay_flight & f : flights) {
        if (f.blocks(to, from, size) && hsa_signal_load_scacquire(batches[f.batch].signal) > 0) {
            depend(&batches[f.batch]);
        }
    }
    const auto forget = [&](auto done) { flights.erase(std::remove_if(flights.begin(), flights.end(), done), flights.end()); };
    if (!open) {
        const size_t next = (batch + 1) % batches.size();
        batches[next].reuse();
        forget([&](const replay_flight & f) { return f.batch == next; });
        oldest = oldest == next ? (next + 1) % batches.size() : oldest;
        batch  = next;
        open   = true;
    }
    if (flights.size() >= MAX_FLIGHTS) {
        forget([&](const replay_flight & f) { return hsa_signal_load_scacquire(batches[f.batch].signal) < 1; });
    }
    flights.push_back({ to, from, size, batch });
    // one engine alone does not fill the bus
    const hsa_signal_t signal = batches[batch].signal;
    std::vector<hsa_signal_t> before;
    for (size_t i = 0; i < deps.size(); ) {
        if (hsa_signal_load_scacquire(deps[i]->signal) < 1) {
            deps.erase(deps.begin() + i);
            continue;
        }
        std::vector<hsa_signal_t> & copies = deps[i]->copies;
        if (copies.empty() || copies.back().handle != signal.handle) {
            copies.push_back(signal);
        }
        before.push_back(deps[i++]->signal);
    }
    waits = false;
    const size_t part = size < SPLIT ? size : GGML_PAD(size/engines.size(), 4096);
    for (size_t i = 0; i < size; i += part) {
        hsa_signal_add_relaxed(signal, 1);
        if (hsa_amd_memory_async_copy_on_engine(to + i, to_gpu ? gpu : cpu, from + i, to_gpu ? cpu : gpu, std::min(part, size - i),
                    (uint32_t) before.size(), before.data(), signal,
                    (hsa_amd_sdma_engine_id_t) engines[n_copies++ % engines.size()], false) != HSA_STATUS_SUCCESS) {
            hsa_signal_subtract_relaxed(signal, 1);
            replay_signal_wait(signal); // the first part
            return false;
        }
    }
    return true;
}

// the batches up to this one that are not done: a short batch
// can overtake a long one, as there are two engines
std::vector<replay_point *> ggml_cuda_replay::pending(size_t last) {
    std::vector<replay_point *> res;
    const size_t n = batches.size();
    if ((last + n - oldest) % n > (batch + n - oldest) % n) {
        return res; // from an earlier turn
    }
    for (size_t i = oldest; ; i = (i + 1) % n) {
        if (hsa_signal_load_scacquire(batches[i].signal) > 0) {
            res.push_back(&batches[i]);
        } else if (res.empty() && i != batch) {
            oldest = (i + 1) % n;
        }
        if (i == last) {
            return res;
        }
    }
}

// the next copies wait for this point
void ggml_cuda_replay::depend(replay_point * point) {
    if (std::find(deps.begin(), deps.end(), point) == deps.end()) {
        deps.push_back(point);
    }
    while (deps.size() > MAX_DEPS) {
        replay_signal_wait(deps.front()->signal);
        deps.erase(deps.begin());
    }
    open = false; // they are another batch
}

// the same for an event of another context
void ggml_cuda_replay::depend(const ggml_cuda_replay & other, const std::vector<replay_point *> & points) {
    const auto age = [&](const replay_point * p) { return (other.next_mark + N_POINTS - 1 - (p - other.marks.data())) % N_POINTS; };
    for (replay_point * p : points) {
        if (other.has_mark(p)) { // its queue works in order: the last mark covers the others
            if (std::any_of(deps.begin(), deps.end(), [&](const replay_point * d) { return other.has_mark(d) && age(d) <= age(p); })) {
                continue;
            }
            deps.erase(std::remove_if(deps.begin(), deps.end(), [&](const replay_point * d) { return other.has_mark(d); }), deps.end());
        }
        if (!has_batch(p)) {
            depend(p);
        }
    }
    waits = true;
}

// can the second stream go on without HIP?
static bool replay_copies(ggml_backend_cuda_context & ctx) {
    if (!ctx.copy_on || ctx.replay_hold || replay_failed) { // failed: the queue that computes could not wait for them
        return false;
    }
    if (ctx.replay == nullptr) {
        ctx.replay  = std::make_shared<ggml_cuda_replay>(ctx.device);
        ctx.copy_on = ctx.replay->init_copies();
    }
    if (ctx.copy_on && !ctx.replay_clean) {
        ctx.replay_clean = cudaStreamQuery(ctx.stream()) == cudaSuccess;
    }
    return ctx.copy_on && ctx.replay_clean;
}

bool ggml_cuda_replay_upload(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size) {
    if (ctx.copy_on) {
        if (size == 0 || !replay_copies(ctx)) {
            return false;
        }
        std::lock_guard<std::mutex> lock(replay_mutex);
        const bool ok = ctx.replay->copy(dst, src, size, true);
        ctx.replay_open = ctx.replay_open || ok;
        return ok;
    }
    if (!ctx.replay_on || ctx.replay == nullptr || !ctx.replay_clean ||
            size == 0 || size > ggml_cuda_replay::UPLOAD || size % 4 != 0 || (uint64_t) dst % 4 != 0) {
        return false;
    }
    ctx.replay->write(dst, src, size);
    ctx.replay_open = true;
    return true;
}

bool ggml_cuda_replay_download(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size) {
    if (size == 0 || !replay_copies(ctx)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(replay_mutex);
    const bool ok = ctx.replay->copy(dst, src, size, false);
    ctx.replay_open = ctx.replay_open || ok;
    return ok;
}

bool ggml_cuda_replay_event_record(ggml_backend_cuda_context & ctx, cudaEvent_t event) {
    if (!ctx.copy_on && !ctx.replay_hold && replay_ready(ctx)) {
        if (!ctx.replay_clean) {
            ctx.replay_clean = ctx.replay->mark(ctx.stream());
        }
        if (ctx.replay_clean) {
            std::lock_guard<std::mutex> lock(replay_mutex);
            ggml_cuda_replay & replay = *ctx.replay;
            const size_t at = replay.next_mark;
            replay.next_mark = (at + 1) % replay.marks.size();
            replay.marks[at].reuse();
            hsa_signal_store_relaxed(replay.marks[at].signal, 1);
            replay.write_back(replay.marks[at].signal);
            ctx.replay_open = true;
            replay_events[event] = { &replay, at, true, {} };
            return true;
        }
    }
    std::lock_guard<std::mutex> lock(replay_mutex);
    if (ctx.copy_on && ctx.replay_open) {
        ggml_cuda_replay & replay = *ctx.replay;
        replay_events[event] = { &replay, replay.batch, false, replay.waits ? replay.deps : std::vector<replay_point *>() };
        replay.open = false;
        return true;
    }
    replay_events.erase(event);
    return false;
}

// what the event still waits for, nullptr: an event of HIP
static const ggml_cuda_replay * replay_pending(cudaEvent_t event, std::vector<replay_point *> & res) {
    const auto it = replay_events.find(event);
    if (it == replay_events.end()) {
        return nullptr;
    }
    const replay_event & e = it->second;
    if (!e.is_mark) {
        res = e.owner->pending(e.at);
    } else if (hsa_signal_load_scacquire(e.owner->marks[e.at].signal) > 0) {
        res.push_back(&e.owner->marks[e.at]);
    }
    for (replay_point * p : e.deps) {
        if (hsa_signal_load_scacquire(p->signal) > 0) {
            res.push_back(p);
        }
    }
    return e.owner;
}

bool ggml_cuda_replay_event_wait(ggml_backend_cuda_context & ctx, cudaEvent_t event) {
    const bool copies = replay_copies(ctx);
    const bool ready  = replay_ready(ctx);
    std::lock_guard<std::mutex> lock(replay_mutex);
    std::vector<replay_point *> pending;
    const ggml_cuda_replay * owner = replay_pending(event, pending);
    if (owner == nullptr) {
        return false;
    }
    if (copies) {
        ctx.replay->depend(*owner, pending);
        ctx.replay_open = true;
        return true;
    }
    if (!ready) {
        for (const replay_point * p : pending) {
            replay_signal_wait(p->signal);
        }
        return true;
    }
    ctx.replay_open = true;
    pending.erase(std::remove_if(pending.begin(), pending.end(), [&](const replay_point * p) { return ctx.replay->has_mark(p); }), pending.end()); // the queue works in order
    for (size_t i = 0; i < pending.size(); i += 5) {
        hsa_barrier_and_packet_t packet = {};
        packet.header = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE | 1 << HSA_PACKET_HEADER_BARRIER;
        const size_t n = std::min<size_t>(5, pending.size() - i);
        for (size_t k = 0; k < n; ++k) {
            packet.dep_signal[k] = pending[i + k]->signal;
        }
        const uint64_t at = ctx.replay->push(&packet);
        for (size_t k = 0; k < n; ++k) {
            pending[i + k]->packets.push_back({ ctx.replay->queue, at });
        }
    }
    return true;
}

bool ggml_cuda_replay_event_synchronize(cudaEvent_t event) {
    std::vector<replay_point *> pending;
    {
        std::lock_guard<std::mutex> lock(replay_mutex);
        if (replay_pending(event, pending) == nullptr) {
            return false;
        }
    }
    for (const replay_point * p : pending) {
        replay_signal_wait(p->signal);
    }
    return true;
}

void ggml_cuda_replay_event_free(cudaEvent_t event) {
    std::lock_guard<std::mutex> lock(replay_mutex);
    replay_events.erase(event);
}

#else

bool ggml_cuda_replay_supported(int) {
    return false;
}

void ggml_cuda_replay_end(ggml_backend_cuda_context &) {}

void ggml_cuda_replay_close(ggml_backend_cuda_context &) {}

void ggml_cuda_replay_wait() {}

bool ggml_cuda_replay_upload(ggml_backend_cuda_context &, void *, const void *, size_t) { return false; }

bool ggml_cuda_replay_download(ggml_backend_cuda_context &, void *, const void *, size_t) { return false; }

bool ggml_cuda_replay_event_record(ggml_backend_cuda_context &, cudaEvent_t) { return false; }

bool ggml_cuda_replay_event_wait(ggml_backend_cuda_context &, cudaEvent_t) { return false; }

bool ggml_cuda_replay_event_synchronize(cudaEvent_t) { return false; }

void ggml_cuda_replay_event_free(cudaEvent_t) {}

#ifdef USE_CUDA_GRAPH
void ggml_cuda_replay_forget(ggml_cuda_graph_instance &) {}

void ggml_cuda_replay_check(ggml_cuda_graph_instance &, cudaGraph_t) {}

void ggml_cuda_replay_launch(ggml_backend_cuda_context & ctx, ggml_cuda_graph_instance & instance) {
    CUDA_CHECK(cudaGraphLaunch(instance, ctx.stream()));
}
#endif // USE_CUDA_GRAPH

#endif
