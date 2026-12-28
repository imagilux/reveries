#include "moments.h"

#include "ggml-alloc.h"
#include "../../ggml/src/ggml-impl.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <thread>

static int n_cores() {
    return (int) std::max(1u, std::thread::hardware_concurrency()/2);
}

ggml_backend_t fitq_open(ggml_backend_dev_t dev) {
    ggml_backend_t res = ggml_backend_dev_init(dev, nullptr);
    const auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
    if (res && set_n_threads) {
        set_n_threads(res, n_cores());
    }
    return res;
}

void fitq_parallel(int64_t n, const std::function<void(int64_t, int64_t)> & work) {
    const int64_t n_threads = std::min<int64_t>(n, n_cores());
    std::vector<std::thread> threads;
    for (int64_t t = 1; t < n_threads; t++) {
        threads.emplace_back(work, n*t/n_threads, n*(t + 1)/n_threads);
    }
    if (n > 0) {
        work(0, n/n_threads);
    }
    for (auto & t : threads) {
        t.join();
    }
}

bool fitq_moments::fits(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    // what chooses experts or tokens stays exact, small ones are
    // not worth it, and single rows are read of token_embd
    if (strstr(w->name, "gate_inp") || strstr(w->name, "indexer") || strstr(w->name, "token_embd") || !strstr(w->name, ".weight") || ggml_nelements(w) < 1 << 20) {
        return false;
    }
    // its scales would be lost, or it cannot be quantized again
    if (ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) || ggml_quantize_requires_imatrix(w->type)) {
        return false;
    }
    return w->op == GGML_OP_NONE && w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        w->view_src == nullptr && ggml_n_dims(w) == 2 && w->ne[0] >= 256 && w->ne[1] >= 256 && w->ne[0]%32 == 0 && w->ne[1]%16 == 0 &&
        x->type == GGML_TYPE_F32 && x->ne[2]*x->ne[3] == 1;
}

// the tensor that a view shows from its start
static const ggml_tensor * root_of(const ggml_tensor * x) {
    while (x->view_src && x->view_offs == 0 && ggml_nbytes(x) == ggml_nbytes(x->view_src)) {
        x = x->view_src;
    }
    return x;
}

void fitq_moments::collect(const std::vector<int> & which) {
    learning = false;
    wanted.assign(inputs.size(), 0);
    for (int i : which) {
        wanted[i] = 1;
        fitq_input & input = inputs[i];
        input.n_tokens = 0;
        input.sum.assign(input.n*(input.n + 1)/2, 0.0f);
    }
}

bool fitq_moments::on_eval(ggml_tensor * t, bool ask, void * user_data) {
    return ((fitq_moments *) user_data)->see(t, ask);
}

bool fitq_moments::see(ggml_tensor * t, bool ask) {
    if (!fits(t)) {
        return !ask;
    }
    const std::string name = t->src[0]->name;
    if (learning) {
        if (ask && by_name.count(name) == 0) {
            // the same values can have several shapes
            const int64_t n = t->src[1]->ne[0];
            const auto    x = std::make_pair(root_of(t->src[1]), n);
            auto it = by_node.find(x);
            if (it == by_node.end()) {
                it = by_node.emplace(x, (int) inputs.size()).first;
                fitq_input input;
                input.name = name;
                input.n    = n;
                inputs.push_back(std::move(input));
            }
            by_name[name] = (int) matrices.size();
            matrices.push_back({ name, t->src[0], it->second });
        }
        return !ask;
    }
    const auto it = by_name.find(name);
    if (it == by_name.end()) {
        return !ask;
    }
    fitq_input & input = inputs[matrices[it->second].input];
    const int i = matrices[it->second].input;
    if (i >= (int) wanted.size() || !wanted[i] || input.name != name) {
        return !ask;
    }
    if (!ask) {
        add(t->src[1], input);
    }
    return true;
}

void fitq_moments::add(const ggml_tensor * x, fitq_input & input) {
    const int64_t n        = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    GGML_ASSERT(n == input.n && (int64_t) input.sum.size() == n*(n + 1)/2);
    ggml_backend_buffer_type_t place = ggml_backend_buffer_get_type(x->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(place);
    if (!dev || !ggml_backend_dev_supports_buft(dev, place)) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); // in main memory
    }
    device & d = devices[dev];
    if (!d.backend) {
        d.backend.reset(fitq_open(dev));
    }

    ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), x->type, n, n_tokens, 1, 1);
    v->nb[1]  = x->nb[1];
    v->nb[2]  = v->nb[3] = x->nb[1]*n_tokens;
    v->buffer = x->buffer;
    v->data   = x->data;
    ggml_tensor * y = ggml_cont(ctx.get(), ggml_transpose(ctx.get(), v));
    ggml_tensor * h = ggml_mul_mat(ctx.get(), y, y);

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(d.backend.get());
    const size_t align  = ggml_backend_buft_get_alignment(buft);
    const size_t size_y = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, y), align);
    const size_t size   = size_y + ggml_backend_buft_get_alloc_size(buft, h);
    if (!d.buffer || ggml_backend_buffer_get_size(d.buffer.get()) < size) {
        d.buffer.reset();
        d.buffer.reset(ggml_backend_buft_alloc_buffer(buft, size));
        if (!d.buffer) {
            throw std::runtime_error("no memory for the moments of " + input.name);
        }
    }
    char * base = (char *) ggml_backend_buffer_get_base(d.buffer.get());
    ggml_backend_tensor_alloc(d.buffer.get(), y, base);
    ggml_backend_tensor_alloc(d.buffer.get(), h, base + size_y);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, h);
    if (ggml_backend_graph_compute(d.backend.get(), gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("cannot compute the moments of " + input.name);
    }
    if (pause) {
        pause();
    }
    staging.resize(n*n);
    ggml_backend_tensor_get(h, staging.data(), 0, ggml_nbytes(h));
    fitq_parallel(n, [&](int64_t r0, int64_t r1) {
        for (int64_t i = r0; i < r1; i++) {
            const float * src = staging.data() + i*n + i;
            float *       dst = input.sum.data() + input.at(i, i);
            for (int64_t j = 0; j < n - i; j++) {
                dst[j] += src[j];
            }
        }
    });
    input.n_tokens += n_tokens;
}
