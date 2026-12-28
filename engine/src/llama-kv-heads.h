#pragma once

#include "llama-batch.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct llama_hparams;
struct llama_model;

// [layer] -> what each KV head keeps
using llama_kv_heads_map = std::map<int32_t, std::vector<llama_kv_head>>;

// the settings of a KV cache that decide what a choice takes
struct llama_kv_heads_params {
    uint32_t  kv_size   = 0;
    uint32_t  n_seq_max = 1;
    uint32_t  n_ubatch  = 0;
    ggml_type type_k    = GGML_TYPE_F16;
    ggml_type type_v    = GGML_TYPE_F16;

    // rows for a window: all chats and a pass, at most kv_size
    uint32_t n_rows(uint32_t window) const;

    // the two ways to keep less: a window, or fewer bits
    bool cuts   (const llama_kv_head & h) const { return h.window > 0 && n_rows(h.window) < kv_size; }
    bool shrinks(const llama_kv_head & h, int64_t n_embd_k, int64_t n_embd_v) const {
        return smaller(type_k, h.type, n_embd_k) != type_k || smaller(type_v, h.type, n_embd_v) != type_v;
    }
    // bytes for the tokens that leave the GPU, at most
    size_t ram(const std::vector<llama_kv_head> & heads, int64_t n_embd_k, int64_t n_embd_v) const;

    // of K or V: the one of a head if it takes less and its blocks
    // fit into the head
    static ggml_type smaller(ggml_type type, ggml_type type_head, int64_t n_embd_head);
};

// how much of a chat each head needs. For queries late in a
// chat: the output of a head from its last tokens only, or from
// K and V in fewer bits, against its full output (mean cosine of
// the queries)
struct llama_kv_heads_profile {
    // the windows that are compared, in tokens, then the types
    static const std::vector<uint32_t>  & windows();
    static const std::vector<ggml_type> & types();
    static size_t n_variants() { return windows().size() + types().size(); }

    // queries this late in a chat, in tokens (0 = too early)
    static uint32_t part_of(uint32_t n_past);
    // a KV cache of this size needs queries from there on, and so
    // many of them
    static uint32_t part_for(uint32_t kv_size);
    static constexpr uint32_t min_queries = 256;
    // queries of a pass, 0 if it is too short
    static uint32_t n_probe(uint32_t n_tokens) { return n_tokens < min_ubatch ? 0 : std::min(std::max(n_tokens/32, 16u), 64u); }
    static constexpr uint32_t min_ubatch = 256;

    struct scores {
        uint32_t n_head    = 0;
        uint32_t n_head_kv = 0;
        uint64_t n_queries = 0;
        std::vector<double>   sums; // [n_variants*n_head]
        std::vector<uint64_t> low;  // queries far from it, < 0.9
    };
    std::map<uint32_t, std::map<int32_t, scores>> parts; // [tokens][layer]

    // set by hand, before the scores
    llama_kv_heads_map keep;

    std::string id; // of the model
    static std::string model_id(const llama_model & model);

    // false: not a file for this model (why). is_new: no file yet,
    // or an empty one
    bool load(const std::string & path, bool & is_new, std::string & why);
    // false: the layers are not those of the model (why)
    bool check(const llama_hparams & hparams, std::string & why) const;
    bool save(const std::string & path) const;

    // stats of a layer [3, n_head, n_queries, n_variants]: a*a,
    // a*b, b*b, a = the output, b = of the variant. n_past: of
    // each query
    void add(int32_t il, const float * stats, int64_t n_head, int64_t n_head_kv, const std::vector<uint32_t> & n_past);

    // of the layer with the fewest
    uint64_t n_queries(uint32_t part) const;
    // of the best part from this one on
    uint64_t n_queries_from(uint32_t part) const;

    // for each KV head a window and a type: the least memory with
    // this score, the mean cosine of all heads. n_embd_head: values
    // of K and V of a head. from: the part that was used, 0 = no
    // chat was long enough so far
    using n_embd_head_t = std::function<std::pair<int64_t, int64_t>(int32_t il)>;
    // A window changes few answers, but much, fewer bits change all
    // a little. At the same cosine, the answers of Inkling 2 Mini
    // moved 3 to 9 times as far with windows
    static constexpr double window_loss = 8.0;
    // one more run of heads takes as long as reading so many bytes
    static constexpr double run_size = 3 << 20;
    llama_kv_heads_map choose(const llama_kv_heads_params & params, const n_embd_head_t & n_embd_head, float score, uint32_t & from) const;
};

// K and V of layers whose heads keep different parts of a chat
// on the GPU: all of it, or the last tokens. Their other rows
// move to RAM and come back when a chat gets shorter. Heads can
// also have K and V in fewer bits
class llama_kv_heads {
public:
    // neighbouring KV heads of a layer that keep the same
    struct run {
        int32_t   il;
        int32_t   first;
        int32_t   n;
        int32_t   group;
        ggml_type type; // see llama_kv_head

        ggml_tensor * k; // [n_embd_head_k*n, rows]
        ggml_tensor * v;

        size_t at; // of its rows in the RAM of the group
    };

    llama_kv_heads(const llama_model & model, const llama_hparams & hparams, const llama_kv_heads_map & keep,
            const llama_kv_heads_params & params, bool offload, bool no_alloc);

    // what this KV cache lacks for it, nullptr if nothing
    static const char * missing(const llama_hparams & hparams, ggml_type type_k, ggml_type type_v, bool v_trans, uint32_t n_stream);

    bool has(int32_t il) const { return runs.count(il) > 0; }
    const std::vector<run> & get_runs(int32_t il) const { return runs.at(il); }

    // without data: the type, the size and the device of K or V as
    // if all heads kept everything
    ggml_tensor * get_like(int32_t il, bool is_v) const { return likes.at(il).at(is_v); }

    int32_t n_runs() const {
        int32_t res = 0;
        for (const auto & [il, rs] : runs) {
            res += (int32_t) rs.size();
        }
        return res;
    }

    // a group: the runs with the same window. 0 = all tokens,
    // there the row of a token is its cell
    int32_t  n_groups() const { return (int32_t) groups.size(); }
    uint32_t get_window(int32_t g) const { return groups[g].window; }

    // rows in use, in steps for the graph
    uint32_t get_n_rows(int32_t g) const;
    uint32_t get_n_rows_max(int32_t g) const { return groups[g].n_rows; }

    // rows of the new tokens, and the cell of each row or -1
    const std::vector<int32_t> & get_idxs (int32_t g) const { return groups[g].idxs; }
    const std::vector<int32_t> & get_cells(int32_t g) const { return groups[g].cell; }

    void set_sched(ggml_backend_sched_t s) { sched = s; }

    // rows for the tokens in these cells and for the ones that
    // they need. restore: set_rows follows, no pass
    void apply(const std::vector<uint32_t> & idxs, const llama_ubatch & ubatch, const llama_kv_cells & cells, bool restore);

    // all rows are free
    void clear();
    // the chat got more cells
    void changed(llama_seq_id seq_id);

    // whole rows of a layer for a saved chat, as without all this
    void sync_rows(const llama_kv_cells & cells);
    void get_rows(int32_t il, uint32_t cell, uint32_t n, bool is_v, uint8_t * dst) const;
    void set_rows(int32_t il, uint32_t cell, uint32_t n, bool is_v, const uint8_t * src);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // for the log and the report
    struct stats {
        uint32_t n_heads       = 0; // KV heads of the layers
        uint32_t n_heads_cut   = 0; // with a window
        uint32_t n_heads_small = 0; // with fewer bits
        size_t   size_gpu      = 0;
        size_t   size_full     = 0; // with everything
        size_t   size_ram      = 0; // of the other rows, at most
        uint64_t n_saved       = 0; // rows copied to RAM
        uint64_t n_loaded      = 0; // and back
    };
    const stats & get_stats() const { return st; }

private:
    struct group {
        uint32_t window = 0;
        uint32_t n_rows = 0;
        uint32_t n_used = 0; // rows up to the last one in use
        uint32_t hand   = 0; // the next row to take

        std::vector<int32_t> cell;  // row -> cell, -1 = free
        std::vector<int32_t> row;   // cell -> row, -1 = none
        std::vector<uint8_t> saved; // cell -> its row is in RAM
        std::vector<uint8_t> fresh; // row -> not computed yet
        std::vector<int32_t> idxs;

        // [seq] all tokens from this position on have a row
        std::vector<llama_pos> low;

        size_t row_ram = 0; // bytes of a cell, all runs
        std::unique_ptr<uint8_t[]> ram;
    };

    // a chat of the pass: its first new position, its new tokens,
    // and the first position that they need
    struct chat { llama_seq_id id; llama_pos first; uint32_t n_new; llama_pos low; };

    std::vector<chat> get_chats(const llama_ubatch & ubatch, const llama_kv_cells & cells);
    void              set_low  (std::vector<chat> & chats, const llama_ubatch & ubatch, const llama_kv_cells & cells, const group & g) const;

    bool    is_needed(const std::vector<chat> & chats, const llama_kv_cells & cells, uint32_t c) const;
    bool    is_wanted(const group & g, const llama_kv_cells & cells, uint32_t c) const;
    int32_t take_row (int32_t g, const std::vector<chat> & chats, const llama_kv_cells & cells);
    void    load_rows(int32_t g, const chat & s, const std::vector<chat> & chats, const llama_kv_cells & cells);
    void    save_rows(int32_t g, uint32_t first, uint32_t n, const llama_kv_cells & cells);

    // rows [first, first + n) of a group, all runs, through
    // pinned memory
    void copy_rows(int32_t g, uint32_t first, uint32_t n, bool to_gpu);
    ggml_backend_t backend_of(const ggml_tensor * t) const;
    void sync() const;

    const llama_kv_heads_params params;

    std::map<int32_t, std::vector<run>> runs; // [layer]
    std::map<int32_t, std::array<ggml_tensor *, 2>> likes;
    ggml_context_ptr ctx_likes;
    std::vector<std::vector<const run *>> of_group;
    std::vector<group> groups;

    // [seq] tokens at a position that has one already, as those
    // of an image: a window has more tokens than positions then
    struct shared {
        int64_t   n    = 0;  // at most, -1 = unknown
        llama_pos last = -1; // the last such position
    };
    std::vector<shared> same_pos;

    llama_memory_bufs bufs;

    ggml_backend_dev_t      dev = nullptr; // of the pinned memory
    ggml_backend_buffer_ptr buf_copy;
    size_t                  size_copy = 0;

    ggml_backend_sched_t sched = nullptr;

    stats st;
};
