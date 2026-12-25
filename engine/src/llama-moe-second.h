#pragma once

#include "ggml-cpp.h"

#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// copy of the graph of t in ctx: map replaces tensors, host weights
// are kept, nullptr if the graph has any other leaf
ggml_tensor * llama_moe_cache_copy_graph(ggml_context * ctx, ggml_tensor * t, std::unordered_map<const ggml_tensor *, ggml_tensor *> & map);

// A second GPU that only computes experts, for the GPU that runs the
// layers. It keeps experts that the first one often misses. Only
// their input and output cross its link, not the experts.
class llama_moe_second {
public:
    static constexpr int32_t max_tokens = 16; // of a pass
    static constexpr int32_t max_pairs  = 32; // experts of a layer

    // an expert of a token, row: its place in the output
    struct pair {
        int32_t key;
        int32_t token;
        int32_t row;
    };

    struct layout {
        std::vector<ggml_tensor *> experts; // tensors of one layer
        int32_t n_layer;
        int32_t n_expert;
        int32_t n_used; // per token
        int64_t n_in;
        int64_t n_out;
    };

    // size: memory for experts; without data it only measures
    llama_moe_second(ggml_backend_dev_t dev, ggml_backend_t main, const layout & l, size_t size, bool no_alloc);
    ~llama_moe_second();

    // not empty if this GPU cannot do it
    std::string why;

    int32_t n_slots() const { return (int32_t) key_of.size(); }
    bool    fits(const std::vector<ggml_tensor *> & experts) const;

    // graph: the input to the host, and the results from there
    ggml_tensor * build_send(ggml_context * ctx, ggml_tensor * input) const;
    ggml_tensor * build_take(ggml_context * ctx, ggml_tensor * output, int32_t il) const;
    float       * host_input() const { return input; }

    // the experts of n pairs: res is built from the other tensors
    bool has_graph(int32_t n) const { return graphs[n].gf != nullptr; }
    bool add_graph(int32_t n, ggml_tensor * x, ggml_tensor * ids, ggml_tensor * res, const std::vector<ggml_tensor *> & experts);

    // before the layers of a pass
    void begin();

    // a token of layer il uses this expert
    void use(int32_t key, int64_t clock);
    bool holds(int32_t key) const;

    // starts the experts, the first GPU waits for the results
    void compute(int32_t il, const std::vector<pair> & pairs);

    // a slot for an expert that was missing, -1: not worth it
    int32_t place(int32_t key);
    ggml_backend_t queue() const { return loads.get(); }
    ggml_tensor *  bank(size_t i) const { return banks[i]; }

    bool    keeps(int32_t key) const { return slot_of[key] >= 0; }

    bool    on = true;
    bool    always     = false; // only for tests: all experts here
    int64_t n_computed = 0;
    int64_t n_loaded   = 0;

private:
    static constexpr float half_life = 512.0f; // tokens

    struct graph {
        ggml_context_ptr ctx;
        ggml_cgraph    * gf = nullptr;
    };

    float value(int32_t key) const;

    ggml_backend_t     main; // of the first GPU
    ggml_backend_ptr   backend;
    ggml_backend_ptr   loads;
    ggml_backend_ptr   awake;
    layout             shape;

    ggml_context_ptr           ctx;
    ggml_backend_buffer_ptr    buf;
    ggml_backend_buffer_ptr    buf_graph; // the graphs take turns
    std::vector<ggml_tensor *> banks;     // [n_slots] of each tensor
    std::vector<graph>         graphs;    // [max_pairs + 1]
    graph                      hold;

    // memory that both GPUs reach
    ggml_backend_buffer_ptr buf_host;
    float   * input   = nullptr; // [n_in, max_tokens]
    float   * results = nullptr; // [n_out, max_pairs]
    int32_t * tokens  = nullptr; // [max_pairs]
    int32_t * slots   = nullptr; // [max_pairs]
    int32_t * rows    = nullptr; // [n_used*max_tokens, n_layer]
    int32_t * release = nullptr; // see hold

    ggml_backend_event_ptr              done;
    std::vector<ggml_backend_event_ptr> loaded; // per pass, in turns

    std::vector<int32_t> slot_of; // [n_layer*n_expert], -1
    std::vector<int32_t> key_of;  // [n_slots], -1
    std::vector<int64_t> since;   // [n_slots] pass of the load
    std::vector<float>   uses;    // [n_layer*n_expert], decays
    std::vector<int64_t> last;    // [n_layer*n_expert] clock
    std::vector<int32_t> busy;    // slots of this layer
    std::vector<std::vector<int32_t>> n_rows; // [n_layer] set rows
    int32_t      n_filled = 0;
    int64_t      pass     = 0;
    int32_t      n_hold   = 0;
    std::minstd_rand rng;
};
