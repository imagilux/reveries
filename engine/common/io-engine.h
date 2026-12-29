#pragma once

// --io-engine genesis|reveries

#include "llama.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct common_params;
struct common_io_engine_state;

enum common_io_switch {
    COMMON_IO_AUTO, // on if it is possible and useful here
    COMMON_IO_ON,   // the same, with a warning if it is not possible
    COMMON_IO_OFF,
};

// the value of --io-engine
struct common_params_io_engine {
    bool reveries = false;

    common_io_switch kv_paging       = COMMON_IO_AUTO;
    common_io_switch prefetch_token  = COMMON_IO_AUTO;
    common_io_switch prefetch_prompt = COMMON_IO_AUTO;
    common_io_switch lookup_gpu      = COMMON_IO_AUTO;
    common_io_switch gemv            = COMMON_IO_AUTO;
    common_io_switch gemm            = COMMON_IO_AUTO;
    common_io_switch ram_lock        = COMMON_IO_AUTO;
    common_io_switch fuse            = COMMON_IO_AUTO;
    common_io_switch replay          = COMMON_IO_AUTO;
    common_io_switch short_list      = COMMON_IO_AUTO;
    common_io_switch cpu_share       = COMMON_IO_AUTO;
    common_io_switch second_gpu      = COMMON_IO_AUTO;
    common_io_switch draft_vocab     = COMMON_IO_AUTO;
    common_io_switch draft_pass      = COMMON_IO_AUTO;
    common_io_switch draft_depth     = COMMON_IO_AUTO;

    bool        prefetch_copy = false; // prefetch_token without the post from within a graph
    int32_t     fixed_bits = 0;  // bits of the fixed weights, 0 = as in the file, -1 = auto
    std::string fixed_file;      // or a file of llama-fitq with them
    int32_t     draft_copy = -1; // most tokens, 0 = off, -1 = auto
    uint32_t    kv_pool    = 8192;
    int64_t     kv_ram     = -1; // bytes for the rows of the KV cache, 0 = all, -1 = auto
    std::string kv_dir;          // folder of the file with the other rows, empty = /var/tmp
    std::string kv_heads;        // file with what each head needs of a chat, empty = off
    float       kv_heads_score = 0.9995f;
    bool        hkv        = false; // K and V in 8 bits in RAM, in 5 and 4 on the GPU
    uint32_t    hkv_recall = 1024;  // rows with more than 1/n of the attention are read from RAM
    int64_t     expert_ram = -1; // bytes, 0 = all the experts, -1 = auto
    int64_t     ram_max    = -1; // experts + KV cache in RAM, 0 = off, -1 = auto
    float       cache_routing     = 0.0f; // 0.1 = 10%, 0 = off
    float       cache_routing_max = 0.0f; // the trial tries up to this, 0 = never
    bool        tune = true;          // try the choices that can be switched, keep the fastest
    std::string expert_heat;

    std::vector<std::string> warnings; // mistakes in the value, shown when the model is loaded

    // what the plan chose
    bool planned  = false;
    bool no_draft   = false; // the draft model does not fit
    int32_t kv_windows = -1; // older tokens go to RAM (kv_heads, hkv), -1 = if it is free
    bool two_layers = true; // prefetch_prompt: whole layers ahead
    double kv_share = 0.0;  // share of KV rows in RAM, the rest in a file, 0 = all
    bool one_tensor = false; // prefetch_prompt: one expert tensor at a time
    bool lowering = true; // sizes that are too large may be lowered
    bool lookup_both = false; // the GPU and the CPU can look up, the trial chooses
    ggml_backend_dev_t second_dev = nullptr; // a GPU that only computes experts
    int64_t second_size = 0;  // its memory for them
    int64_t ram_cap = 0;      // the limit for the experts and the KV cache in RAM, 0 = none
    int64_t expert_cached = 0; // experts beside those in pinned RAM, in the page cache
    uint32_t cpu_batch = 0;   // cpu-share: batches up to this do not copy their experts either
    std::string idle;     // why there is nothing to move
    std::string why_kv_paging; // why these are off
    std::string why_second_gpu;
    std::string why_prefetch_token;
    std::string why_prefetch_prompt;
    std::string why_gemv;
    std::string why_gemm;
    std::string why_replay;
    std::string why_ram_lock;
    std::string why_cpu_share;
    std::string why_draft_copy;
    bool must_kv_paging       = false; // the user asked for these with =on
    bool must_prefetch_token  = false;
    bool must_second_gpu      = false;
    bool must_prefetch_prompt = false;
    bool must_draft_copy      = false;

    std::shared_ptr<common_io_engine_state> state; // what the plan started from, to make it again
    int n_retry = 0;
};

// throws if the engine is unknown, else it only warns
common_params_io_engine common_io_engine_parse(const std::string & value);

// fixed-weights: the type with this many bits
ggml_type common_io_engine_fixed_type(int32_t bits);

// settings of ROCm, before it is loaded
void common_io_engine_early(int argc, char ** argv);

// the value that gives these options
std::string common_io_engine_str(const common_params_io_engine & io);

// the text for --help
std::string common_io_engine_help();

llama_io_engine_params common_io_engine_to_llama(const common_params_io_engine & io);


// false: it cannot run on this PC, the user knows why
bool common_io_engine_plan(common_params & params);

// what to tell if the CPU cannot write to the memory of these
// GPUs, as replay needs it. empty: the engine can go on
std::vector<std::string> common_io_engine_rebar(const common_params_io_engine & io, const std::vector<std::string> & gpus);

// asks for less memory, false if nothing is left to lower
bool common_io_engine_retry_model  (common_params & params);
bool common_io_engine_retry_context(common_params & params, llama_context_params & cparams);

// drafts whose experts fit in the cache
void common_io_engine_fit(common_params & params, const llama_context * ctx);

// lists what runs
void common_io_engine_report(const common_params & params, const llama_context * ctx);

// after the warm-up: tries the choices, keeps the fastest
void common_io_engine_tune(common_params & params, llama_context * ctx);

// all models are loaded: what the GPU reads stays in place
void common_io_engine_settle(const common_params & params, const std::vector<llama_context *> & ctxs);


// what the PC has
struct common_io_pc {
    std::vector<int64_t> gpus;    // free bytes of each GPU that the model uses
    std::vector<int64_t> margins; // bytes to leave free there, see --fit-target
    bool    gpu_shares_ram = false; // an integrated GPU
    bool    gpu_lookup     = false; // the GPUs look up experts faster than the CPU
    int64_t ram            = 0;     // bytes available, 0 = unknown
    int64_t ram_huge       = -1;    // bytes free in blocks of 2 MiB or more, -1 = unknown
    bool    two_queues     = true;  // the GPUs copy and compute at the same time
    bool    pinned         = true;  // the GPUs can copy from pinned RAM on their own
    int64_t pinned_max     = 0;     // bytes of RAM that the GPU driver can pin, 0 = no limit
    bool    drive          = true;  // experts can be read from the model file when they are needed
    int64_t kv_drive       = -1;    // bytes free for a file of KV rows, -1 = not possible
    std::string kv_why;             // why not
    bool    gemv           = false; // a GPU has decode kernels tuned for it
    bool    replay         = false; // a GPU can launch a graph as one buffer
    int64_t memlock        = -1;    // bytes that may be locked in RAM, -1 = no limit
    int     vm_move_locked = -1;    // vm.compact_unevictable_allowed, -1 = unknown
    int     vm_compact_bg  = -1;    // vm.compaction_proactiveness, -1 = unknown
    double  link_gbps      = 0.0;   // slowest copy from RAM to a GPU, GB/s, 0 = unknown
};

// GB/s that a link keeps up: the median, so a copy that looks
// fast or has to wait does not count. 0 = not measured
double common_io_link_gbps(std::vector<double> samples);

// a GPU that could run layers
struct common_io_gpu {
    double  link_gbps = 0.0;  // copies from RAM, 0 = unknown
    int64_t free      = 0;    // bytes for experts
    bool    listed    = true; // the model may use it (--device)
};

// second-gpu: the GPU with the fastest link gets the layers, the
// one with the slowest only computes experts. -1 = none, and why
// model: bytes of all the weights
struct common_io_two_gpus {
    int first  = -1;
    int second = -1;
    std::string why;
};
common_io_two_gpus common_io_engine_second_gpu(common_io_switch wish, const std::vector<common_io_gpu> & gpus, int64_t model);

// most tokens of a draft with a copy from the chat, by the GPU
// memory that taking back one more token needs
int32_t common_io_engine_draft_copy(int32_t wish, int64_t bytes_per_token, int64_t memory);

// the same, for passes of up to n_batch tokens
int32_t common_io_engine_fit_copy(int32_t n_copy, int32_t n_batch);

// cache-routing: the entry to use, by the ms per token of off
// and of larger and larger values. 0 = off is fast enough
size_t common_io_engine_routing(const std::vector<double> & ms);

// the share of missing experts that the CPU computes, and why
float common_io_engine_cpu_share(const common_params_io_engine & io, const common_io_pc & pc, std::string & why);

// cpu-share: up to how many tokens a batch leaves its experts
// to the CPU, by the ms of n tokens there and with copies
uint32_t common_io_engine_cpu_batch(uint32_t n, double cpu_ms, double copy_ms, uint32_t n_max);

struct common_io_model {
    uint32_t n_expert    = 0;
    uint32_t n_ctx_train = 0; // of all the chats together
    uint32_t n_ctx_min   = 4096;
    uint32_t n_expert_used = 0; // by each token in a layer, 0 = not known
    int64_t  file_bytes    = 0; // of the model files with the draft model, 0 = not known
};

// what can be chosen
struct common_io_sizes {
    uint32_t n_ctx    = 0;
    uint32_t n_ubatch = 0;
    int64_t  cache    = 0;        // bytes on the GPUs for the most used experts
    bool     experts_ram = false; // the experts are in RAM and not on the GPUs
    bool     draft       = true;  // with the draft model or the draft head, if there is any
    int32_t  fixed_bits  = 0;     // of the weights that every token needs, 0 = as in the file

    bool kv_paging       = false;
    bool prefetch_token  = false;
    bool prefetch_prompt = false;
    bool two_layers      = false; // whole layers ahead, with memory for two of them
    bool one_tensor      = false; // one expert tensor at a time, if a layer does not fit
    bool lookup_gpu      = false;

    double  kv_share   = 0.0;   // share of KV rows in RAM, the rest in a file, 0 = all
    bool    kv_windows = true;  // heads can move older tokens to RAM (kv-heads), or all (hkv)
    bool    mapped     = false; // the model file is mapped
    bool    direct_io  = false; // no second copy of the file in the page cache
    int64_t expert_ram = 0;     // mapped: pinned bytes for the experts, 0 = none
    int64_t expert_cached = 0;  // the driver pins no more: bytes for the page cache
    int64_t prompt_ram = 0;     // bytes for the prompts that the server keeps
    bool    ram_lock   = false; // the experts in pinned RAM are locked
    bool    small_pages = false; // no huge pages: too few large blocks are free
};

// what the user gave, 0 or false if it is open
struct common_io_wish {
    uint32_t n_ctx       = 0;
    uint32_t n_batch     = 0;
    uint32_t n_ubatch    = 0;
    int64_t  cache       = 0;
    bool     placement   = false; // where the weights go
    bool     load_mode   = false;
    bool     mapped      = false; // load_mode: the model file is mapped
    bool     no_lowering = false; // --fit off
    bool     draft       = false; // there is a draft model or a draft head
    int64_t  prompt_ram       = 0;
    bool     prompt_ram_given = false; // and not the default

    common_params_io_engine io;
};

// the memory that some sizes need
struct common_io_need {
    struct gpu {
        int64_t main    = 0; // the part of model without a draft model
        int64_t model   = 0;
        int64_t context = 0; // without the cache
        int64_t compute = 0;
        int64_t cache   = 0;
        int64_t lent    = 0; // part of compute that holds experts while writing
        int64_t work    = 0; // for large products, not in total()
        int64_t total() const { return model + context + compute + cache; }
    };
    std::vector<gpu> gpus;
    int64_t experts     = 0; // the experts in RAM that a cache can serve
    int64_t ram_weights = 0; // the rest of the weights in RAM
    int64_t ram_context = 0;
    int64_t ram_heads   = 0; // of it, for the older tokens of single heads, or all of them
    bool    hkv         = false; // all of them (hkv)
    int64_t ram_compute = 0;

    // why a part does not run, empty if it does
    std::string why_kv_paging;
    std::string why_prefetch_token;
    std::string why_prefetch_prompt;
    std::string why_lookup_gpu;
    int64_t     expert_ram_min = 0; // for the experts that one step can need
};

struct common_io_plan {
    common_io_need need; // what it was made with
    std::string idle; // why there is nothing to move, empty otherwise
    bool whole = false; // idle: the GPUs hold the whole model
    bool reset = false; // llama.cpp has to choose the sizes and the placement
    bool forced = false; // the sizes do not fit, but --fit off keeps them
    common_io_sizes sizes;
    int64_t ram_cap = 0; // experts + KV cache in RAM, 0 = no limit
    std::vector<std::string> warnings; // something that the user gave is not used, or not as given

    // why a part does not run, empty if it does
    std::string why_kv_paging;
    std::string why_prefetch_token;
    std::string why_prefetch_prompt;
    std::string why_lookup_gpu;
    std::string why_ram_lock;
};

// the needs with these sizes, false if not possible
using common_io_measure = std::function<bool(const common_io_sizes & sizes, common_io_need & need)>;

common_io_plan common_io_engine_decide(const common_io_wish & wish, const common_io_pc & pc, const common_io_model & model, const common_io_measure & measure);
