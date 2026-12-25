#include "llama-moe-second.h"

#include "ggml-alloc.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>

static constexpr size_t GRAPH_SIZE = 32*1024*1024;

static ggml_context_ptr second_ctx(size_t n_tensors, bool graph) {
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors*ggml_tensor_overhead() + (graph ? ggml_graph_overhead_custom(n_tensors, false) : 0),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    return ggml_context_ptr(ggml_init(params));
}

// an op with addresses of host memory
static ggml_tensor * second_op(ggml_context * ctx, ggml_tensor * a, const char * id, const void * first, const void * second) {
    ggml_tensor * res = ggml_custom_inplace(ctx, a, nullptr, 0, nullptr, 1, const_cast<char *>(id));
    const int64_t addr[2] = { (intptr_t) first, (intptr_t) second };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
    return res;
}

llama_moe_second::llama_moe_second(ggml_backend_dev_t dev, ggml_backend_t main, const layout & l, size_t size, bool no_alloc) : main(main), shape(l), graphs(max_pairs + 1) {
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    ggml_backend_buffer_type_t buft      = ggml_backend_dev_buffer_type(dev);
    ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(main));
    if (!props.caps.async || !props.caps.events || buft_host == nullptr || ggml_backend_dev_backend_reg(dev) != ggml_backend_dev_backend_reg(ggml_backend_get_device(main))) {
        why = "the two GPUs have no common events and host memory";
        return;
    }
    if (l.n_in % 4 != 0 || l.n_out % 4 != 0) {
        why = "the experts have an odd size";
        return;
    }
    size_t expert_size = 0;
    for (const ggml_tensor * w : l.experts) {
        expert_size += w->nb[2];
    }
    const int32_t n = (int32_t) std::min<size_t>(size > GRAPH_SIZE ? (size - GRAPH_SIZE)/expert_size : 0, (size_t) l.n_layer*l.n_expert);
    if (n < std::min(2*max_pairs, l.n_layer*l.n_expert)) {
        why = "it has too little free memory";
        return;
    }
    ctx = second_ctx(l.experts.size(), false);
    for (const ggml_tensor * w : l.experts) {
        banks.push_back(ggml_new_tensor_3d(ctx.get(), w->type, w->ne[0], w->ne[1], n));
        ggml_format_name(banks.back(), "moe_second.%zu", banks.size() - 1);
    }
    key_of.assign(n, -1);
    since.assign(n, 0);
    if (no_alloc) {
        return;
    }

    backend.reset(ggml_backend_dev_init(dev, "reveries,gemv"));
    loads.reset(ggml_backend_dev_init(dev, nullptr));
    awake.reset(ggml_backend_dev_init(dev, "reveries,low"));
    done.reset(ggml_backend_event_new(dev));
    for (int i = 0; i < 4; ++i) {
        loaded.emplace_back(ggml_backend_event_new(dev));
    }
    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    buf_graph.reset(ggml_backend_buft_alloc_buffer(buft, GRAPH_SIZE));

    // the parts of the host memory
    const size_t n_rows_max = (size_t) l.n_used*max_tokens;
    size_t offset = 0;
    auto part = [&](size_t bytes) {
        const size_t res = offset;
        offset += GGML_PAD(bytes, 256);
        return res;
    };
    const size_t at_input   = part(l.n_in*max_tokens*sizeof(float));
    const size_t at_results = part(l.n_out*max_pairs*sizeof(float));
    const size_t at_tokens  = part(max_pairs*sizeof(int32_t));
    const size_t at_slots   = part(max_pairs*sizeof(int32_t));
    const size_t at_rows    = part(n_rows_max*l.n_layer*sizeof(int32_t));
    const size_t at_release = part(sizeof(int32_t));
    buf_host.reset(ggml_backend_buft_alloc_buffer(buft_host, offset));
    if (!backend || !loads || !awake || !done || !loaded.back() || !buf || !buf_graph || !buf_host) {
        why = "it did not give the queues or the memory";
        return;
    }
    // kernels can read behind the rows of an expert
    ggml_backend_buffer_clear(buf.get(), 0);
    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf_host.get());
    memset(base, 0, offset);
    input   = (float   *) (base + at_input);
    results = (float   *) (base + at_results);
    tokens  = (int32_t *) (base + at_tokens);
    slots   = (int32_t *) (base + at_slots);
    rows    = (int32_t *) (base + at_rows);
    release = (int32_t *) (base + at_release);
    std::fill_n(rows, n_rows_max*l.n_layer, -1);

    const size_t n_keys = (size_t) l.n_layer*l.n_expert;
    slot_of.assign(n_keys, -1);
    uses.assign(n_keys, 0.0f);
    last.assign(n_keys, 0);
    n_rows.resize(l.n_layer);

    // keeps the GPU awake between the layers, if it can
    hold.ctx = second_ctx(4, true);
    ggml_tensor * count = ggml_new_tensor_1d(hold.ctx.get(), GGML_TYPE_I32, 1);
    ggml_backend_tensor_alloc(buf_graph.get(), count, ggml_backend_buffer_get_base(buf_graph.get()));
    ggml_tensor * op = second_op(hold.ctx.get(), count, "ggml_internal_hold", release, nullptr);
    ggml_backend_view_init(op);
    if (ggml_backend_supports_op(awake.get(), op)) {
        const int32_t zero = 0;
        ggml_backend_tensor_set(count, &zero, 0, sizeof(zero));
        hold.gf = ggml_new_graph_custom(hold.ctx.get(), 4, false);
        ggml_build_forward_expand(hold.gf, op);
    }
}

llama_moe_second::~llama_moe_second() {
    if (release != nullptr) {
        *(volatile int32_t *) release = INT32_MAX;
    }
    for (ggml_backend_t b : { awake.get(), loads.get(), backend.get() }) {
        if (b != nullptr) {
            ggml_backend_synchronize(b);
        }
    }
}

bool llama_moe_second::fits(const std::vector<ggml_tensor *> & experts) const {
    return experts.size() == shape.experts.size() && std::equal(experts.begin(), experts.end(), shape.experts.begin(), [](const ggml_tensor * a, const ggml_tensor * b) {
        return a->type == b->type && ggml_are_same_shape(a, b) && ggml_are_same_stride(a, b);
    });
}

ggml_tensor * llama_moe_second::build_send(ggml_context * ctx, ggml_tensor * x) const {
    return second_op(ctx, x, "ggml_internal_post", input, nullptr);
}

ggml_tensor * llama_moe_second::build_take(ggml_context * ctx, ggml_tensor * output, int32_t il) const {
    return second_op(ctx, output, "ggml_internal_take", results, rows != nullptr ? rows + (size_t) il*shape.n_used*max_tokens : nullptr);
}

bool llama_moe_second::add_graph(int32_t n, ggml_tensor * x, ggml_tensor * ids, ggml_tensor * res, const std::vector<ggml_tensor *> & experts) {
    graph & g = graphs[n];
    const size_t n_tensors = 64;
    g.ctx = second_ctx(n_tensors, true);
    ggml_context * c = g.ctx.get();

    // one token with n experts, each with its own input
    ggml_tensor * mem_x   = ggml_new_tensor_3d(c, GGML_TYPE_F32, shape.n_in, n, 1);
    ggml_tensor * mem_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, GGML_PAD(n, 4));
    ggml_tensor * new_x   = second_op(c, mem_x,   "ggml_internal_take", input, tokens);
    ggml_tensor * new_ids = second_op(c, mem_ids, "ggml_internal_take", slots, nullptr);

    std::unordered_map<const ggml_tensor *, ggml_tensor *> map;
    map[x]   = new_x;
    map[ids] = ggml_view_2d(c, new_ids, n, 1, n*sizeof(int32_t), 0);
    for (size_t i = 0; i < experts.size(); ++i) {
        map[experts[i]] = banks[i];
    }
    ggml_tensor * out = llama_moe_cache_copy_graph(c, res, map);
    if (out == nullptr || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || ggml_nelements(out) != shape.n_out*n) {
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(c, n_tensors, false);
    ggml_build_forward_expand(gf, new_ids);
    ggml_build_forward_expand(gf, second_op(c, out, "ggml_internal_post", results, nullptr));

    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf_graph.get());
    size_t offset = 256; // after the count of hold
    for (ggml_tensor * t = ggml_get_first_tensor(c); t != nullptr; t = ggml_get_next_tensor(c, t)) {
        if (t->data != nullptr) {
            continue;
        }
        if (t->view_src != nullptr) {
            ggml_backend_view_init(t);
            continue;
        }
        const size_t bytes = ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buf_graph.get()), t);
        if (offset + bytes > GRAPH_SIZE) {
            return false;
        }
        ggml_backend_tensor_alloc(buf_graph.get(), t, base + offset);
        offset += GGML_PAD(bytes, 256);
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_supports_op(backend.get(), ggml_graph_node(gf, i))) {
            return false;
        }
    }
    g.gf = gf;
    return true;
}

void llama_moe_second::begin() {
    auto * event = loaded[pass % loaded.size()].get();
    ggml_backend_event_synchronize(event); // some passes old
    ggml_backend_event_record(event, loads.get());
    ++pass;
    if (on && hold.gf != nullptr) {
        ggml_backend_graph_compute_async(awake.get(), hold.gf);
        *(volatile int32_t *) release = n_hold++; // ends the one before
    }
}

float llama_moe_second::value(int32_t key) const {
    return uses[key] > 0.0f ? std::log2(uses[key]) + last[key]/half_life : -1e9f;
}

void llama_moe_second::use(int32_t key, int64_t clock) {
    uses[key] = uses[key]*std::exp2((last[key] - clock)/half_life) + 1.0f;
    last[key] = clock;
}

bool llama_moe_second::holds(int32_t key) const {
    const int32_t s = slot_of[key];
    return on && s >= 0 && pass >= since[s] + 2;
}

void llama_moe_second::compute(int32_t il, const std::vector<pair> & pairs) {
    int32_t * at = rows + (size_t) il*shape.n_used*max_tokens;
    for (int32_t row : n_rows[il]) {
        at[row] = -1;
    }
    n_rows[il].clear();
    busy.clear();
    if (pairs.empty()) {
        return;
    }
    const int32_t n = (int32_t) pairs.size();
    int64_t newest = 0;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t s = slot_of[pairs[i].key];
        tokens[i] = pairs[i].token;
        slots[i]  = s;
        at[pairs[i].row] = i;
        n_rows[il].push_back(pairs[i].row);
        busy.push_back(s);
        newest = std::max(newest, since[s]);
    }
    // just loaded: normally there already
    if (newest + (int64_t) loaded.size() >= pass) {
        ggml_backend_event_wait(backend.get(), loaded[newest % loaded.size()].get());
    }
    ggml_backend_graph_compute_async(backend.get(), graphs[n].gf);
    ggml_backend_event_record(done.get(), backend.get());
    ggml_backend_event_wait(main, done.get());
    n_computed += n;
}

int32_t llama_moe_second::place(int32_t key) {
    if (!on || slot_of[key] >= 0) {
        return -1;
    }
    int32_t s = -1;
    if (n_filled < n_slots()) {
        s = n_filled++;
    } else {
        // the least useful of some
        for (int i = 0; i < 48; ++i) {
            const int32_t c = (int32_t) (rng() % key_of.size());
            if ((s < 0 || value(key_of[c]) < value(key_of[s])) && std::find(busy.begin(), busy.end(), c) == busy.end()) {
                s = c;
            }
        }
        if (s < 0 || value(key) <= value(key_of[s]) + 1.0f) {
            return -1;
        }
        slot_of[key_of[s]] = -1;
    }
    key_of[s]    = key;
    slot_of[key] = s;
    since[s]     = pass;
    n_loaded++;
    return s;
}
