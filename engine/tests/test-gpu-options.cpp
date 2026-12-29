// gemv, gemm, fuse, replay, on and off: same numbers, and used
//   test-gpu-options [PART/PARTS]
//   test-gpu-options replay
//   test-gpu-options tokens
// shows up to how many tokens a pass keeps the numbers of one
//   test-gpu-options sums
// shows the error of llama.cpp's attention over many cells
//   test-gpu-options bench [quick] [PARAMS] [TYPE] [KxROWS[xN]]
// times the products with other device params, as CSV

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

static int n_ok   = 0;
static int n_fail = 0;

static void check(bool ok, const std::string & name, const std::string & what) {
    (ok ? n_ok : n_fail)++;
    if (!ok) {
        printf("FAIL %s: %s\n", name.c_str(), what.c_str());
    }
}

typedef bool    (*has_kernels_t)(ggml_backend_dev_t);
typedef int64_t (*count_t)(ggml_backend_t, const char *);

static const char * const options[] = { "gemv", "gemm", "fuse" };
enum { GEMV = 1, GEMM = 2, FUSE = 4 };

// the types with a wide MMVQ launch
static const std::vector<ggml_type> wide_types = {
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL,
};

// also for long rows with one token
static bool wide_long(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL;
}

static std::string params_of(int set) {
    std::string res = "reveries";
    for (int i = 0; i < 3; ++i) {
        res += set & (1 << i) ? std::string(",") + options[i] : "";
    }
    return res;
}

struct graph_builder {
    ggml_context * ctx;
    ggml_cgraph  * gf;

    // random numbers, or expert ids for I32
    ggml_tensor * input(ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) const {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
        ggml_set_input(t);
        return t;
    }
};

struct test {
    std::string name;
    int         uses;  // the options that act on it
    int         exact; // of them: every bit stays the same
    std::function<ggml_tensor * (const graph_builder &)> build;
    double limit = 1e-10; // of the NMSE where bits may change
};

static std::vector<uint8_t> make_data(const ggml_tensor * t, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> data(ggml_nbytes(t));
    const int64_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> all(t->ne[0]);
        for (int64_t i = 0; i < ggml_nrows(t); ++i) {
            for (size_t j = 0; j < all.size(); ++j) {
                all[j] = (int32_t) j;
            }
            std::shuffle(all.begin(), all.end(), rng);
            memcpy(data.data() + i*t->nb[1], all.data(), all.size()*sizeof(int32_t));
        }
        return data;
    }
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> f(n);
    for (float & v : f) {
        v = dist(rng);
    }
    if (strcmp(t->name, "mask") == 0) { // some cells are not seen
        for (int64_t i = 0; i < n; ++i) {
            f[i] = i % 7 == 3 || i % t->ne[0] > t->ne[0] - t->ne[0]/9 ? -INFINITY : f[i];
        }
    }
    if (t->type == GGML_TYPE_F32) {
        memcpy(data.data(), f.data(), data.size());
    } else {
        const std::vector<float> ones(t->ne[0], 1.0f);
        ggml_quantize_chunk(t->type, f.data(), data.data(), 0, ggml_nrows(t), t->ne[0], ones.data());
    }
    return data;
}

// the inputs are the same in every run
static std::vector<float> run(ggml_backend_t backend, const test & t, std::map<std::string, std::vector<uint8_t>> & inputs) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_tensor * out = t.build({ ctx.get(), gf });
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            return {};
        }
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        return {};
    }
    int id = 0;
    for (ggml_tensor * x = ggml_get_first_tensor(ctx.get()); x; x = ggml_get_next_tensor(ctx.get(), x)) {
        if (x->flags & GGML_TENSOR_FLAG_INPUT) {
            const std::string key = std::to_string(id++) + " " + ggml_type_name(x->type) + " " + std::to_string(x->ne[0]) + "x" +
                std::to_string(x->ne[1]) + "x" + std::to_string(x->ne[2]);
            std::vector<uint8_t> & data = inputs[key];
            if (data.empty()) {
                data = make_data(x, 17 + id);
            }
            ggml_backend_tensor_set(x, data.data(), 0, data.size());
        }
    }
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        return {};
    }
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    // the third time as a recorded graph
    std::vector<float> again(res.size());
    for (int i = 0; i < 2; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_tensor_get(out, again.data(), 0, ggml_nbytes(out));
    check(memcmp(res.data(), again.data(), ggml_nbytes(out)) == 0, t.name, "other numbers as a recorded graph");
    return res;
}

static double nmse(const std::vector<float> & ref, const std::vector<float> & x) {
    double err = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        err += (double) (ref[i] - x[i])*(ref[i] - x[i]);
        sum += (double) ref[i]*ref[i];
    }
    return sum > 0.0 && std::isfinite(err) ? err/sum : 1.0;
}

static ggml_tensor * activation(const graph_builder & b, ggml_tensor * x, float scale) {
    ggml_tensor * act = ggml_scale(b.ctx, ggml_tanh(b.ctx, ggml_scale(b.ctx, x, scale)), 8.0f);
    return ggml_sqr(b.ctx, ggml_relu(b.ctx, act));
}

// attention over a KV cache, for tokens from the first one on
struct attention {
    ggml_type type;
    int64_t   dim, heads, heads_kv, cells;
    int64_t   streams = 1;
    int64_t   bins    = 0;     // of the bias
    bool      sinks   = false;
    float     scale   = 0.5f;
    int64_t   tokens  = 16;    // in all
    int64_t   masks   = 1;     // that the heads take in turn

    std::string name() const {
        return "attention " + std::string(ggml_type_name(type)) + " " + std::to_string(cells) + " cells, " + std::to_string(heads) + "/" +
            std::to_string(heads_kv) + " heads of " + std::to_string(dim) + (streams > 1 ? ", streams" : "") + (bins ? ", bias" : "") + (sinks ? ", sinks" : "") + (masks > 1 ? ", masks" : "");
    }

    ggml_tensor * build(const graph_builder & b, int64_t first, int64_t n) const {
        ggml_context * c = b.ctx;
        const auto cache = [&]() { // the heads of a cell are neighbours
            ggml_tensor * x = b.input(type, dim, heads_kv, cells*streams);
            return ggml_permute(c, ggml_view_4d(c, x, dim, heads_kv, cells, streams, x->nb[1], x->nb[2], x->nb[2]*cells, 0), 0, 2, 1, 3);
        };
        ggml_tensor * k = cache();
        ggml_tensor * v = cache();
        ggml_tensor * q = b.input(GGML_TYPE_F32, dim, heads, tokens*streams);
        ggml_tensor * m = b.input(GGML_TYPE_F16, cells, tokens, streams*masks);
        ggml_set_name(m, "mask");
        q = ggml_view_4d(c, q, dim, heads, n, streams, q->nb[1], q->nb[2], q->nb[2]*tokens, first*q->nb[2]);
        m = ggml_view_4d(c, m, cells, n, masks, streams, m->nb[1], m->nb[2], m->nb[2]*masks, first*m->nb[1]);
        ggml_tensor * cur = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), k, v, ggml_cont(c, m), scale, 0.0f, 0.0f);
        if (bins > 0) {
            ggml_tensor * bias = b.input(GGML_TYPE_F32, bins, heads, tokens);
            ggml_tensor * idx  = b.input(GGML_TYPE_I32, cells, tokens);
            bias = ggml_view_3d(c, bias, bins, heads, n, bias->nb[1], bias->nb[2], first*bias->nb[2]);
            idx  = ggml_view_2d(c, idx, cells, n, idx->nb[1], first*idx->nb[1]);
            ggml_flash_attn_ext_set_bias(cur, bias, idx);
        }
        if (sinks) {
            ggml_flash_attn_ext_set_sinks(cur, b.input(GGML_TYPE_F32, heads));
        }
        return ggml_cont_2d(c, cur, dim*heads, n*streams);
    }
};

static std::vector<attention> make_attention() {
    std::vector<attention> res;
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_Q4_0 }) {
        for (int64_t dim : { 64, 128, 256 }) {
            res.push_back({ type, dim, 8,  8, 256 });
            res.push_back({ type, dim, 8,  4, 4096,  1, 0,   false, 0.01f }); // all cells count
            res.push_back({ type, dim, 12, 4, 2080,  1, dim < 256 ? 300 : 0 }); // no bias with 256
            res.push_back({ type, dim, 16, 2, 10240, 1, 0,   true  });
            res.push_back({ type, dim, 5,  1, 32,    2 });
        }
        res.push_back({ type, 128, 6, 2, 50016, 1, 1025, true });
        res.push_back({ type, 128, 8, 4, 512, 1, 0, true, 0.5f, 16, 4 });
    }
    return res;
}

static std::vector<test> make_tests() {
    std::vector<test> res;
    const auto str = [](int64_t v) { return std::to_string(v); };

    // quantized products
    const auto product = [&](ggml_type type, int64_t rows, int64_t tokens, int64_t k, int uses, int exact) {
        // llama.cpp rounds the inputs from so many tokens on
        const int64_t rounds  = type == GGML_TYPE_Q5_K ? 3 : type == GGML_TYPE_Q6_K ? 5 : 9;
        const bool    rounded = type != GGML_TYPE_F32 && tokens >= rounds && (uses & GEMV); // gemv does not
        res.push_back({ std::string("product ") + ggml_type_name(type) + " " + str(rows) + "x" + str(k) + ", tokens " + str(tokens),
            uses, exact, [=](const graph_builder & b) {
                return ggml_mul_mat(b.ctx, b.input(type, k, rows), b.input(GGML_TYPE_F32, k, tokens));
            }, rounded ? 1e-5 : 1e-10 });
    };
    for (ggml_type type : wide_types) {
        product(type, 4096, 1, 512,  GEMV, GEMV);
        product(type, 4099, 1, 512,  GEMV, GEMV);
        product(type, 16,   1, 512,  0,    0); // too few rows
        product(type, 4096, 1, 8192, wide_long(type) ? GEMV : 0, GEMV);
        product(type, 64,   1, 8192, 0,    0);
        product(type, 64,   2, 8192, GEMV, 0);
        product(type, 21,   2, 8192, GEMV, 0);
        product(type, 4099, 2, 8192, GEMV, 0);
        product(type, 21,   2, 256,  0,    0); // too short
        product(type, 4099, 2, 256,  0,    0);
        product(type, 2048, 3, 512,  0,    0);
    }
    for (ggml_type type : { GGML_TYPE_MXFP4, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_K, GGML_TYPE_IQ4_XS }) {
        product(type, 512,  1, 1024, 0, 0);
        product(type, 512,  2, 1024, 0, 0);
        product(type, 4096, 1, 512,  0, 0);
        product(type, 64,   2, 8192, 0, 0);
    }
    // launches that fill the wave slots get empty groups
    for (int64_t rows : { 768, 896, 1024, 1792, 2045, 2048, 4096, 16384 }) {
        product(GGML_TYPE_Q6_K,  rows, 1, 2048, 0, 0);
        product(GGML_TYPE_Q8_0,  rows, 2, 256, 0, 0);
        product(GGML_TYPE_MXFP4, rows, 1, 256, 0, 0);
        product(GGML_TYPE_MXFP4, rows, 2, 256, 0, 0);
    }

    // F32 and BF16 products
    for (int64_t rows : { 1, 7, 64, 300, 512 }) {
        product(GGML_TYPE_F32, rows, 1, 1024, GEMV, 0);
        product(GGML_TYPE_F32, rows, 2, 1024, GEMV, 0);
        for (int64_t tokens : { 3, 8, 15, 16 }) {
            product(GGML_TYPE_F32, rows, tokens, 1024, GEMV | (tokens > 8 && rows % 4 == 0 ? GEMM : 0), 0);
        }
    }
    product(GGML_TYPE_F32, 64, 1, 1022, 0, 0);
    for (int64_t tokens : { 9, 17, 100, 512, 1000 }) {
        const int few = tokens <= 16 ? GEMV : 0; // before gemm
        for (int64_t rows : { 4, 8, 32, 76, 128, 300 }) {
            product(GGML_TYPE_F32, rows, tokens, 1024, few | GEMM, 0);
        }
        product(GGML_TYPE_F32, 1,  tokens, 1024, GEMV, 0); // turned around
        product(GGML_TYPE_F32, 77, tokens, 1024, few, 0); // not in steps of 16 bytes
        product(GGML_TYPE_F32, 12, tokens, 1024, few, 0);
        product(GGML_TYPE_F32, 128, tokens, 1000, few, 0);
        product(GGML_TYPE_BF16, 4, tokens, 1024, few | GEMM, 0);
        product(GGML_TYPE_BF16, 8, tokens, 1024, few | GEMM, 0);
        for (ggml_type type : { GGML_TYPE_BF16, GGML_TYPE_F16 }) {
            // other sizes: a captured graph doesn't see the types
            const int more = type == GGML_TYPE_F16 ? 4 : 0;
            product(type, 128 + more, tokens, 1024, tokens > 16 ? GEMM : 0, 0);
            product(type, 300 + more, tokens, 1024, tokens > 16 ? GEMM : 0, 0);
            product(type, 128 + more, tokens, 1040, 0, 0); // half a tile
            product(type, 24  + more, tokens, 1024, 0, 0);
        }
        // too large for F16, so some models ask for more
        for (ggml_prec prec : { GGML_PREC_BF16, GGML_PREC_F32 }) {
            if (tokens > 16) {
                const bool bf16 = prec == GGML_PREC_BF16;
                const int64_t rows = bf16 ? 136 : 140;
                res.push_back({ "product f16 " + str(rows) + "x1024 for " + str(tokens) + " tokens, large inputs", bf16 ? GEMM : 0, 0, [=](const graph_builder & b) {
                    ggml_tensor * x = ggml_scale(b.ctx, b.input(GGML_TYPE_F32, 1024, tokens), 1e6f);
                    ggml_tensor * y = ggml_mul_mat(b.ctx, b.input(GGML_TYPE_F16, 1024, rows), x);
                    ggml_prec_set_acc(y, prec);
                    return y;
                } });
            }
        }
    }
    // up to 16 tokens in pairs
    for (int64_t tokens : { 3, 4, 9, 15, 16, 17 }) {
        for (ggml_type type : { GGML_TYPE_Q6_K, GGML_TYPE_Q5_K }) {
            product(type, 128,  tokens, 3072, tokens <= 16 ? GEMV : 0, 0);
            product(type, 3072, tokens, 2048, tokens <= 16 ? GEMV : 0, 0);
            product(type, 3072, tokens, 1536, 0, 0); // too short
        }
        for (int64_t rows : { 24, 128, 3072, 4099 }) {
            product(GGML_TYPE_Q8_0, rows, tokens, 3072, tokens <= 16 ? GEMV : 0, 0);
        }
        product(GGML_TYPE_Q8_0, 3072, tokens, 512, 0, 0); // too short
    }

    // products of experts
    const auto experts = [&](ggml_type type, int64_t rows, int64_t tokens, int uses, int exact) {
        res.push_back({ std::string("experts ") + ggml_type_name(type) + " " + str(rows) + " rows, tokens " + str(tokens),
            uses, exact, [=](const graph_builder & b) {
                ggml_tensor * ids = b.input(GGML_TYPE_I32, 16, tokens);
                ids = ggml_view_2d(b.ctx, ids, 4, tokens, ids->nb[1], 0);
                return ggml_mul_mat_id(b.ctx, b.input(type, 1024, rows, 16), b.input(GGML_TYPE_F32, 1024, 4, tokens), ids);
            } });
    };
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
        experts(type, 2048, 1, GEMV, GEMV);
        experts(type, 16,   1, 0,    0);
        experts(type, 2048, 2, 0,    0);
    }
    for (int64_t rows : { 512, 2047, 2048, 4096 }) {
        experts(GGML_TYPE_MXFP4, rows, 1, 0, 0);
        experts(GGML_TYPE_MXFP4, rows, 2, 0, 0);
    }

    // a product and its bias, one row or one per token
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_Q4_K, GGML_TYPE_IQ3_XXS }) {
        const bool wide = std::find(wide_types.begin(), wide_types.end(), type) != wide_types.end();
        for (int64_t rows : { 4096, 64 }) {
            const int64_t k = rows == 64 ? 8192 : 512;
            for (int64_t tokens : { 1, 2, 3 }) {
                for (bool one : { false, true }) {
                    const bool gemv = wide && (tokens == (rows == 64 ? 2 : 1) || (type == GGML_TYPE_Q8_0 && tokens == 3 && k == 8192));
                    res.push_back({ std::string("bias ") + ggml_type_name(type) + " " + str(rows) + "x" + str(k) + ", tokens " + str(tokens) + (one ? ", one row" : ""),
                        (tokens == 2 ? FUSE : 0) | (gemv ? GEMV : 0), tokens == 1 ? GEMV : tokens == 2 ? FUSE : 0, [=](const graph_builder & b) {
                            ggml_tensor * mm = ggml_mul_mat(b.ctx, b.input(type, k, rows), b.input(GGML_TYPE_F32, k, tokens));
                            return ggml_add(b.ctx, mm, b.input(GGML_TYPE_F32, rows, one ? 1 : tokens));
                        } });
                }
            }
        }
    }

    // softplus, SILU or sigmoid times one row
    for (ggml_unary_op op : { GGML_UNARY_OP_SOFTPLUS, GGML_UNARY_OP_SILU, GGML_UNARY_OP_SIGMOID }) {
        for (int64_t tokens : { 1, 2, 33 }) {
            res.push_back({ std::string(ggml_unary_op_name(op)) + " times a row, tokens " + str(tokens), tokens > 1 ? FUSE : 0, FUSE, [=](const graph_builder & b) {
                ggml_tensor * x = ggml_unary(b.ctx, b.input(GGML_TYPE_F32, 1024, tokens), op);
                return ggml_mul(b.ctx, x, b.input(GGML_TYPE_F32, 1024));
            } });
        }
    }

    // the activation of the experts, alone and with a product
    for (attention a : make_attention()) {
        for (int64_t tokens : { 1, 2, 5, 16, 17, 100 }) {
            a.tokens = tokens;
            // the condition of llama.cpp's kernel for prompts
            const bool prompts = tokens > 16 && a.heads > a.heads_kv && a.cells % 256 == 0 && a.masks == 1;
            res.push_back({ a.name() + ", tokens " + str(tokens), tokens <= 16 ? GEMV : prompts ? GEMM : 0, 0, [=](const graph_builder & b) {
                return a.build(b, 0, a.tokens);
            }, 5e-4 }); // both round the queries to 8 bits
        }
    }
    for (float scale : { 0.0f, 0.125f, 2.0f }) {
        const std::string at = " at " + std::to_string(scale).substr(0, 5);
        for (int64_t tokens : { 1, 2, 64 }) {
            res.push_back({ "activation" + at + ", tokens " + str(tokens), FUSE, FUSE, [=](const graph_builder & b) {
                ggml_tensor * act = activation(b, b.input(GGML_TYPE_F32, 1024, tokens), scale);
                return ggml_add(b.ctx, act, b.input(GGML_TYPE_F32, 1024, tokens)); // not all zero
            } });
            for (ggml_type type : { GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
                const bool wide = type != GGML_TYPE_MXFP4 && tokens == 1;
                res.push_back({ std::string("activation and experts ") + ggml_type_name(type) + at + ", tokens " + str(tokens),
                    FUSE | (wide ? GEMV : 0), FUSE | GEMV, [=](const graph_builder & b) {
                        ggml_tensor * ids = b.input(GGML_TYPE_I32, 16, tokens);
                        ids = ggml_view_2d(b.ctx, ids, 4, tokens, ids->nb[1], 0);
                        ggml_build_forward_expand(b.gf, ids); // as in a model
                        ggml_tensor * act = activation(b, b.input(GGML_TYPE_F32, 1024, 4, tokens), scale);
                        ggml_tensor * out = ggml_mul_mat_id(b.ctx, b.input(type, 1024, 512, 16), act, ids);
                        return ggml_add(b.ctx, out, b.input(GGML_TYPE_F32, 512, 4, tokens));
                    } });
            }
        }
    }
    return res;
}

// the numbers of a token do not depend on the others in the
// pass: drafts do not change the answers
struct token_op {
    std::string name;
    int64_t     keeps; // for so many tokens, 0 = not promised
    // the op on n of 16 tokens, from the first one
    std::function<ggml_tensor * (const graph_builder &, int64_t first, int64_t n)> build;
};

static std::vector<token_op> make_token_ops() {
    std::vector<token_op> res;
    const auto str = [](int64_t v) { return std::to_string(v); };
    const auto view = [](const graph_builder & b, ggml_tensor * x, int64_t first, int64_t n) {
        return ggml_view_2d(b.ctx, x, x->ne[0], n, x->nb[1], first*x->nb[1]);
    };
    const auto product = [&](ggml_type type, int64_t rows, int64_t k, int64_t keeps) {
        res.push_back({ std::string("product ") + ggml_type_name(type) + " " + str(rows) + "x" + str(k), keeps, [=](const graph_builder & b, int64_t first, int64_t n) {
            ggml_tensor * w = b.input(type, k, rows);
            return ggml_mul_mat(b.ctx, w, view(b, b.input(GGML_TYPE_F32, k, 16), first, n));
        } });
    };
    std::vector<ggml_type> types = wide_types;
    types.insert(types.end(), { GGML_TYPE_MXFP4, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS });
    for (ggml_type type : types) {
        const bool wide = std::find(wide_types.begin(), wide_types.end(), type) != wide_types.end();
        const bool in_pairs = type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K;
        for (int64_t rows : { 40, 512, 1024, 2048, 4099 }) {
            for (int64_t k : { 8192, 4096, 2048, 1024 }) {
                const int64_t keeps = in_pairs ? (k >= 2048 ? 16 : 0) : wide && k >= 4096 ? 2 : 0;
                product(type, rows, k, type == GGML_TYPE_Q8_0 ? 16 : keeps);
            }
        }
    }
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        for (int64_t rows : { 1, 4, 16, 64, 77, 128, 512, 4096 }) {
            for (int64_t k : { 4096, 1024 }) {
                product(type, rows, k, type == GGML_TYPE_F32 || rows <= 8 ? 16 : 0);
            }
        }
    }
    // the choice of experts with a bias
    for (int64_t rows : { 32, 128 }) {
        res.push_back({ "product f32 " + str(rows) + "x2880 and a bias", 16, [=](const graph_builder & b, int64_t first, int64_t n) {
            ggml_tensor * w    = b.input(GGML_TYPE_F32, 2880, rows);
            ggml_tensor * bias = b.input(GGML_TYPE_F32, rows);
            return ggml_add(b.ctx, ggml_mul_mat(b.ctx, w, view(b, b.input(GGML_TYPE_F32, 2880, 16), first, n)), bias);
        } });
    }
    for (ggml_type type : { GGML_TYPE_MXFP4, GGML_TYPE_Q3_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
        for (int64_t rows : { 512, 2048 }) {
            const int64_t keeps = type == GGML_TYPE_MXFP4 || type == GGML_TYPE_Q3_K ? 16 : 0;
            res.push_back({ std::string("experts ") + ggml_type_name(type) + " " + str(rows) + " rows", keeps, [=](const graph_builder & b, int64_t first, int64_t n) {
                ggml_tensor * w   = b.input(type, 1024, rows, 16);
                ggml_tensor * x   = b.input(GGML_TYPE_F32, 1024, 4, 16);
                ggml_tensor * ids = b.input(GGML_TYPE_I32, 16, 16);
                x   = ggml_view_3d(b.ctx, x, 1024, 4, n, x->nb[1], x->nb[2], first*x->nb[2]);
                ids = ggml_view_2d(b.ctx, ids, 4, n, ids->nb[1], first*ids->nb[1]);
                return ggml_mul_mat_id(b.ctx, w, x, ids);
            } });
        }
    }
    for (int64_t n_kv : { 256, 4096 }) {
        for (int64_t heads_kv : { 1, 8 }) {
            res.push_back({ "attention, " + str(n_kv) + " cells, " + str(heads_kv) + " heads", 0, [=](const graph_builder & b, int64_t first, int64_t n) {
                const int64_t dim = 128, heads = 32;
                ggml_tensor * q = b.input(GGML_TYPE_F32, dim, heads, 16);
                ggml_tensor * k = b.input(GGML_TYPE_F16, dim, n_kv, heads_kv);
                ggml_tensor * v = b.input(GGML_TYPE_F16, dim, n_kv, heads_kv);
                q = ggml_view_3d(b.ctx, q, dim, heads, n, q->nb[1], q->nb[2], first*q->nb[2]);
                ggml_tensor * cur = ggml_flash_attn_ext(b.ctx, ggml_permute(b.ctx, q, 0, 2, 1, 3), k, v, nullptr, 0.1f, 0.0f, 0.0f);
                return ggml_reshape_2d(b.ctx, cur, dim*heads, n);
            } });
        }
    }
    for (const attention & a : make_attention()) {
        if (a.streams == 1) {
            res.push_back({ a.name(), 16, [=](const graph_builder & b, int64_t first, int64_t n) { return a.build(b, first, n); } });
        }
    }
    for (int64_t n_top : { 256, 2048 }) {
        res.push_back({ "attention, " + str(n_top) + " cells of a list for each token", 16, [=](const graph_builder & b, int64_t first, int64_t n) {
            const int64_t dim = 256, heads = 16, n_kv = 4096;
            ggml_tensor * q    = b.input(GGML_TYPE_F32, dim, heads, 16);
            ggml_tensor * k    = b.input(GGML_TYPE_F16, dim, n_kv);
            ggml_tensor * v    = b.input(GGML_TYPE_F16, dim, n_kv);
            ggml_tensor * list = b.input(GGML_TYPE_I32, n_top, 16);
            ggml_tensor * mask = b.input(GGML_TYPE_F16, n_top, 16);
            q    = ggml_view_4d(b.ctx, q, dim, 1, heads, n, q->nb[1], q->nb[1], q->nb[2], first*q->nb[2]);
            list = ggml_view_2d(b.ctx, list, n_top, n, list->nb[1], first*list->nb[1]);
            mask = ggml_view_4d(b.ctx, mask, n_top, 1, 1, n, mask->nb[1], mask->nb[1], mask->nb[1], first*mask->nb[1]);
            return ggml_flash_attn_ext_rows(b.ctx, q, k, v, mask, list, 0.1f, 0.0f, 0.0f);
        } });
    }
    return res;
}

static void test_tokens(ggml_backend_dev_t dev, bool show, int part, int n_part) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, "reveries,gemv,gemm,fuse"));
    int n_op = 0;
    for (const token_op & op : make_token_ops()) {
        if (!show && (op.keeps == 0 || n_op++ % n_part != part)) {
            continue;
        }
        std::map<std::string, std::vector<uint8_t>> inputs;
        const auto pass = [&](int64_t first, int64_t n) {
            return run(backend.get(), { op.name, 0, 0, [&](const graph_builder & b) { return op.build(b, first, n); } }, inputs);
        };
        const int64_t n_max = show ? 16 : op.keeps;
        std::vector<std::vector<float>> one;
        for (int64_t i = 0; i < n_max; ++i) {
            one.push_back(pass(i, 1));
        }
        if (one[0].empty()) {
            check(show, op.name, "does not run");
            continue;
        }
        const size_t size = one[0].size();
        std::string good;
        for (int64_t n = 2; n <= n_max; ++n) {
            const std::vector<float> all = pass(0, n);
            bool same = all.size() == n*size;
            for (int64_t i = 0; same && i < n; ++i) {
                same = memcmp(all.data() + i*size, one[i].data(), size*sizeof(float)) == 0;
            }
            check(same || n > op.keeps, op.name, "other numbers beside " + std::to_string(n - 1) + " tokens");
            good += same ? " " + std::to_string(n) : " -";
        }
        if (show) {
            printf("  %-52s same for:%s\n", op.name.c_str(), good.c_str());
        }
    }
}

// a plain copy and one with gaps take turns in a captured graph
// (HIP can crash there)
static void test_gaps(ggml_backend_dev_t dev) {
    for (const char * params : { "reveries", "reveries,replay" }) {
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, params));
        const int64_t width = 256, rows = 4, stride = 16;
        std::vector<uint8_t> mem(16*ggml_tensor_overhead() + ggml_graph_overhead());
        std::vector<float>   data(width*stride*rows);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = (float) i;
        }
        int n_wrong = 0;
        for (int i = 0; i < 200; ++i) {
            const int64_t step = i % 2 == 0 ? 1 : 1 + i % (stride - 1);
            ggml_init_params ip = { mem.size(), mem.data(), true };
            ggml_context_ptr ctx(ggml_init(ip));
            ggml_tensor * x   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, stride*rows);
            ggml_tensor * out = ggml_scale(ctx.get(), ggml_cont(ctx.get(), ggml_view_2d(ctx.get(), x, width, rows, step*x->nb[1], 0)), 2.0f);
            ggml_cgraph * gf  = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
            ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
            std::vector<float> got(width*rows);
            bool ok = true;
            for (int j = 0; j < 3; ++j) {
                ok = ok && ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS;
                ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
                for (int64_t c = 0; ok && c < width*rows; ++c) {
                    ok = got[c] == 2.0f*data[c/width*step*width + c % width];
                }
            }
            n_wrong += !ok;
        }
        check(n_wrong == 0, "copies with gaps", std::to_string(n_wrong) + " of 200 wrong");
    }
}

// many cells with about the same weight: 16 bits are not enough
// for their sums. Against a plain calculation
static void test_sums(ggml_backend_dev_t dev, bool show) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, show ? "reveries" : "reveries,gemv,gemm"));
    const int64_t cells = 32768, heads = 4, heads_kv = 2;
    const float   scale = 0.02f;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const auto numbers = [&](int64_t n, float least) {
        std::vector<float> res(n);
        for (float & x : res) {
            x = least + (1.0f - least)*dist(rng);
        }
        return res;
    };
    for (int64_t dim : { 64, 128, 256 }) {
        const std::vector<float> k0 = numbers(dim*heads_kv*cells, -1.0f);
        std::vector<float>       v0 = numbers(dim*heads_kv*cells, 0.0f);
        const std::vector<float> q0 = numbers(dim*heads*2048, -1.0f);
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            if (type == GGML_TYPE_Q8_0) { // sums beyond the largest F16
                for (float & x : v0) {
                    x *= 100.0f;
                }
            }
            // as the cache has them
            std::vector<uint8_t> kd(ggml_row_size(type, dim*heads_kv)*cells);
            std::vector<uint8_t> vd(kd.size());
            ggml_quantize_chunk(type, k0.data(), kd.data(), 0, cells, dim*heads_kv, nullptr);
            ggml_quantize_chunk(type, v0.data(), vd.data(), 0, cells, dim*heads_kv, nullptr);
            std::vector<float> k1(k0.size());
            std::vector<float> v1(v0.size());
            ggml_get_type_traits(type)->to_float(kd.data(), k1.data(), (int64_t) k1.size());
            ggml_get_type_traits(type)->to_float(vd.data(), v1.data(), (int64_t) v1.size());
            for (int64_t tokens : { 1, 16, 17, 2048 }) {
                ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                ggml_context_ptr ctx(ggml_init(ip));
                ggml_context * c = ctx.get();
                ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, dim, heads, tokens);
                ggml_tensor * k = ggml_new_tensor_3d(c, type, dim, heads_kv, cells);
                ggml_tensor * v = ggml_new_tensor_3d(c, type, dim, heads_kv, cells);
                ggml_tensor * m = ggml_new_tensor_2d(c, GGML_TYPE_F16, cells, tokens);
                ggml_tensor * out = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3), m, scale, 0.0f, 0.0f);
                ggml_cgraph * gf = ggml_new_graph(c);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend.get()));
                const std::string name = "sums over " + std::to_string(cells) + " cells, " + ggml_type_name(type) + ", heads of " + std::to_string(dim) + ", tokens " + std::to_string(tokens);
                if (!buf) {
                    check(false, name, "no memory");
                    return;
                }
                ggml_backend_buffer_clear(buf.get(), 0);
                ggml_backend_tensor_set(q, q0.data(), 0, ggml_nbytes(q));
                ggml_backend_tensor_set(k, kd.data(), 0, kd.size());
                ggml_backend_tensor_set(v, vd.data(), 0, vd.size());
                check(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS, name, "does not run");
                std::vector<float> got(ggml_nelements(out));
                ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
                double err = 0.0;
                double all = 0.0;
                for (int64_t token : { (int64_t) 0, tokens - 1 }) {
                    for (int64_t head : { (int64_t) 0, heads - 1 }) {
                        const float * x  = &q0[(token*heads + head)*dim];
                        const int64_t at = head/(heads/heads_kv)*dim;
                        std::vector<double> res(dim);
                        double sum = 0.0;
                        for (int64_t i = 0; i < cells; ++i) {
                            const float * row = &k1[i*dim*heads_kv + at];
                            float s = 0.0f;
                            for (int64_t j = 0; j < dim; ++j) {
                                s += x[j]*row[j];
                            }
                            const double w = std::exp((double) (s*scale));
                            sum += w;
                            for (int64_t j = 0; j < dim; ++j) {
                                res[j] += w*v1[i*dim*heads_kv + at + j];
                            }
                        }
                        for (int64_t j = 0; j < dim; ++j) {
                            const double y = res[j]/sum;
                            const double d = got[(token*heads + head)*dim + j] - y;
                            err += d*d;
                            all += y*y;
                        }
                    }
                }
                if (show) {
                    printf("  %-72s NMSE %.1e\n", name.c_str(), err/all);
                } else {
                    check(err < 1e-7*all, name, "NMSE " + std::to_string(err/all*1e9) + "e-9");
                }
            }
        }
    }
}

static void test_options(ggml_backend_dev_t dev, count_t count, bool has_kernels, int part, int n_part) {
    std::vector<ggml_backend_ptr> backends;
    for (int set = 0; set < 8; ++set) {
        backends.emplace_back(ggml_backend_dev_init(dev, params_of(set).c_str()));
    }
    const int has = has_kernels ? GEMV | GEMM | FUSE : FUSE; // the others need RDNA4
    double  worst = 0.0;
    int     used[3] = {};
    int64_t n_pad = 0;
    int n_test = 0;
    for (const test & t : make_tests()) {
        if (n_test++ % n_part != part) {
            continue;
        }
        std::map<std::string, std::vector<uint8_t>> inputs;
        const std::vector<float> ref = run(backends[0].get(), t, inputs);
        if (ref.empty()) {
            check(false, t.name, "does not run");
            continue;
        }
        for (int set = 0; set < 8; ++set) {
            const std::string name = t.name + " with " + params_of(set);
            int64_t before[3];
            for (int i = 0; i < 3; ++i) {
                before[i] = count(backends[set].get(), options[i]);
            }
            const std::vector<float> res = run(backends[set].get(), t, inputs);
            for (int i = 0; i < 3; ++i) {
                const int  bit  = 1 << i;
                const bool did  = count(backends[set].get(), options[i]) > before[i];
                const bool late = bit == GEMM && (set & t.uses & has & GEMV); // gemv took it
                const bool want = (set & t.uses & has & bit) && !late;
                check(did == want, name, std::string(options[i]) + (want ? " did not act" : " acted"));
                used[i] += did;
            }
            const int acts = set & t.uses & has;
            if ((acts & ~t.exact) == 0) {
                check(res.size() == ref.size() && memcmp(res.data(), ref.data(), ref.size()*sizeof(float)) == 0, name,
                    "not the same numbers, NMSE " + std::to_string(res.size() == ref.size() ? nmse(ref, res) : 1.0));
            } else {
                const double err = res.size() == ref.size() ? nmse(ref, res) : 1.0;
                worst = std::max(worst, err);
                check(err < t.limit, name, "NMSE " + std::to_string(err*1e9) + "e-9");
            }
        }
    }
    for (int set = 0; set < 8; ++set) {
        const int64_t n = count(backends[set].get(), "pad");
        check(n == 0 || (set & has & GEMV), params_of(set), "padded without gemv");
        n_pad += n;
    }
    printf("  used: gemv %d, gemm %d, fuse %d times, padded %d, worst NMSE %.1e\n", used[0], used[1], used[2], (int) n_pad, worst);
}

// a graph of its own memory that is computed again and again
struct replay_graph {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_cgraph           * gf;
    ggml_tensor           * x;
    ggml_tensor           * ids;
    ggml_tensor           * out;

    // kind 0: small kernels, 1: also local memory, 2: also a copy,
    // 3: also some of a library, and some with a stack
    // 4: 16-bit and FITQ weights, first copied into tiles
    replay_graph(ggml_backend_t backend, int kind, int n_layer) {
        const int64_t n = 256, n_token = kind >= 3 ? 40 : 7;
        ggml_init_params ip = { (size_t) (24*n_layer + 64)*ggml_tensor_overhead() + ggml_graph_overhead_custom(24*n_layer + 64, false), nullptr, true };
        ctx.reset(ggml_init(ip));
        ggml_context * c = ctx.get();
        gf  = ggml_new_graph_custom(c, 24*n_layer + 64, false);
        x   = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, n_token);
        ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_token);
        ggml_tensor * w = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, n, n);
        ggml_tensor * v = ggml_new_tensor_1d(c, GGML_TYPE_F32, n);
        ggml_tensor * down = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, 20);
        ggml_tensor * up   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 20, n);
        ggml_tensor * bf16 = ggml_new_tensor_2d(c, GGML_TYPE_BF16, n, n);
        ggml_tensor * f16  = ggml_new_tensor_2d(c, GGML_TYPE_F16,  n, n);
        ggml_tensor * fitq = ggml_new_tensor_2d(c, GGML_TYPE_FQ5,  n, n);
        ggml_tensor * cur = x;
        for (int i = 0; i < n_layer; ++i) {
            ggml_tensor * y = ggml_mul(c, ggml_rms_norm(c, cur, 1e-6f), v);
            y = ggml_mul_mat(c, w, y);
            y = ggml_get_rows(c, ggml_gelu(c, y), ids);
            if (kind == 1) {
                ggml_tensor * order = ggml_reshape_1d(c, ggml_argsort(c, y, GGML_SORT_ORDER_DESC), n*n_token);
                ggml_tensor * picks = ggml_get_rows(c, ggml_reshape_2d(c, v, 1, n), order);
                y = ggml_add(c, ggml_soft_max(c, y), ggml_reshape_2d(c, picks, n, n_token));
            }
            if (kind == 2 && i % 5 == 4 && i < 20) {
                y = ggml_cont(c, ggml_transpose(c, ggml_cont(c, ggml_transpose(c, y))));
                y = ggml_cpy(c, y, ggml_new_tensor_2d(c, GGML_TYPE_F32, n, n_token));
            }
            if (kind == 3) {
                y = ggml_mul_mat(c, up, ggml_mul_mat(c, down, y));
                ggml_tensor * q = ggml_permute(c, ggml_reshape_3d(c, y, n/4, 4, n_token), 0, 2, 1, 3);
                ggml_tensor * k = ggml_cast(c, ggml_cont(c, q), GGML_TYPE_F16);
                y = ggml_add(c, y, ggml_reshape_2d(c, ggml_flash_attn_ext(c, q, k, k, nullptr, 0.125f, 0.0f, 0.0f), n, n_token));
            }
            if (kind == 4) {
                y = ggml_mul_mat(c, bf16, ggml_rms_norm(c, ggml_mul_mat(c, f16, y), 1e-6f));
                y = ggml_mul_mat_ext(c, fitq, ggml_rms_norm(c, y, 1e-6f), v, nullptr);
            }
            cur = ggml_add(c, cur, y);
        }
        out = cur;
        ggml_build_forward_expand(gf, out);
        buf.reset(ggml_backend_alloc_ctx_tensors(c, backend));
        for (ggml_tensor * t : { w, v, down, up, bf16, f16 }) {
            const std::vector<uint8_t> data = make_data(t, 5);
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        }
        // any bits are a matrix
        std::mt19937 rng(5);
        std::vector<uint32_t> bits(ggml_nbytes(fitq)/sizeof(uint32_t));
        std::generate(bits.begin(), bits.end(), std::ref(rng));
        ggml_backend_tensor_set(fitq, bits.data(), 0, ggml_nbytes(fitq));
    }

    std::vector<float> run(ggml_backend_t backend, uint32_t seed) {
        const std::vector<uint8_t> in_x = make_data(x, seed), in_ids = make_data(ids, seed);
        // like llama.cpp: the copies are in the queue of the GPU
        ggml_backend_tensor_set_async(backend, x,   in_x.data(),   0, in_x.size());
        ggml_backend_tensor_set_async(backend, ids, in_ids.data(), 0, in_ids.size());
        ggml_backend_graph_compute_async(backend, gf);
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get_async(backend, out, res.data(), 0, ggml_nbytes(out));
        ggml_backend_synchronize(backend);
        return res;
    }
};

static void test_replay(ggml_backend_dev_t dev, count_t count, bool has_replay) {
    int64_t n_replay = 0;
    // several graphs in turns, some of them longer than a chunk
    for (const std::vector<std::array<int, 2>> & kinds : std::vector<std::vector<std::array<int, 2>>> {
            { { 0, 1 } }, { { 3, 8 } }, { { 4, 6 } }, { { 0, 12 }, { 1, 9 }, { 2, 15 } }, { { 0, 200 }, { 1, 130 }, { 2, 60 }, { 3, 40 }, { 4, 30 } } }) {
        ggml_backend_ptr hip(ggml_backend_dev_init(dev, "reveries,gemm"));
        ggml_backend_ptr own(ggml_backend_dev_init(dev, "reveries,gemm,replay"));
        std::vector<replay_graph> a, b;
        for (const auto & [kind, n_layer] : kinds) {
            a.emplace_back(hip.get(), kind, n_layer);
            b.emplace_back(own.get(), kind, n_layer);
        }
        for (int i = 0; i < 40; ++i) {
            const size_t j = i % 3 == 2 ? (i/3) % kinds.size() : i % kinds.size();
            const std::string name = "graph " + std::to_string(j) + " of " + std::to_string(kinds.size()) + " with replay";
            const std::vector<float> ref = a[j].run(hip.get(), 100 + i);
            const std::vector<float> res = b[j].run(own.get(), 100 + i);
            check(memcmp(ref.data(), res.data(), ref.size()*sizeof(float)) == 0, name, "other numbers in run " + std::to_string(i));
            if (i == 25) {
                // as if the chat had grown: this graph is new
                a[j] = replay_graph(hip.get(), kinds[j][0], kinds[j][1] + 1);
                b[j] = replay_graph(own.get(), kinds[j][0], kinds[j][1] + 1);
            }
        }
        check(count(hip.get(), "replay") == 0, "reveries", "replay acted");
        check((count(own.get(), "replay") > 0) == has_replay, "reveries,replay", has_replay ? "did not act" : "acted");
        n_replay += count(own.get(), "replay");
    }
    printf("  replayed: %d graphs\n", (int) n_replay);
}

// 16 products with the same weights, whose data come over a
// second queue. A graph that does not wait for them, or the
// other way round, reads the weights of another turn
struct copy_graph {
    static constexpr int64_t n = 1024, n_row = 2048, n_prod = 16;

    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_cgraph           * gf;
    ggml_tensor           * w;
    ggml_tensor           * x;
    ggml_tensor           * out;

    copy_graph(ggml_backend_t backend, ggml_tensor * weights) : w(weights) {
        ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true };
        ctx.reset(ggml_init(ip));
        gf = ggml_new_graph_custom(ctx.get(), 64, false);
        x  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
        ggml_tensor * outs = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_row, n_prod);
        for (int64_t i = 0; i < n_prod; ++i) {
            ggml_tensor * y = ggml_mul_mat(ctx.get(), w, x);
            ggml_build_forward_expand(gf, ggml_cpy(ctx.get(), y, ggml_view_1d(ctx.get(), outs, n_row, i*outs->nb[1])));
        }
        out = outs;
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        const std::vector<uint8_t> data = make_data(x, 3);
        ggml_backend_tensor_set(x, data.data(), 0, data.size());
    }
};

// another GPU of the same backend, or nullptr
static ggml_backend_dev_t other_gpu(ggml_backend_dev_t dev) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d != dev && ggml_backend_dev_backend_reg(d) == ggml_backend_dev_backend_reg(dev)) {
            return d;
        }
    }
    return nullptr;
}

// second: a GPU that the same thread uses in between, or nullptr
static void test_copies(ggml_backend_dev_t dev, ggml_backend_dev_t second, count_t count, bool has_replay) {
    typedef void (*hold_t)(ggml_backend_t, bool);
    const auto hold = (hold_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_replay_hold");
    ggml_backend_ptr hip(ggml_backend_dev_init(dev, "reveries"));
    ggml_backend_ptr own(ggml_backend_dev_init(dev, "reveries,replay"));
    ggml_backend_ptr queue(ggml_backend_dev_init(dev, "copy,replay"));
    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, copy_graph::n, copy_graph::n_row);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), own.get()));
    copy_graph a(hip.get(), w), b(own.get(), w);

    ggml_backend_ptr away(second ? ggml_backend_dev_init(second, nullptr) : nullptr);
    ggml_context_ptr ctx_away(ggml_init(ip));
    ggml_tensor * w_away = ggml_new_tensor_2d(ctx_away.get(), GGML_TYPE_F32, copy_graph::n, copy_graph::n_row);
    ggml_backend_buffer_ptr buf_away(away ? ggml_backend_alloc_ctx_tensors(ctx_away.get(), away.get()) : nullptr);
    std::unique_ptr<copy_graph> c(away ? new copy_graph(away.get(), w_away) : nullptr);
    const auto go_away = [&]() {
        if (c) {
            ggml_backend_graph_compute(away.get(), c->gf);
        }
    };

    // the weights of four turns, in pinned memory and in other
    const size_t size = ggml_nbytes(w), size_out = ggml_nbytes(a.out);
    ggml_backend_buffer_ptr pinned(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), 6*size));
    char * host = (char *) ggml_backend_buffer_get_base(pinned.get());
    std::vector<std::vector<uint8_t>> data;
    std::vector<std::vector<char>>    refs;
    for (int i = 0; i < 4; ++i) {
        data.push_back(make_data(w, 50 + i));
        memcpy(host + i*size, data[i].data(), size);
        ggml_backend_tensor_set(w, data[i].data(), 0, size);
        ggml_backend_graph_compute(hip.get(), a.gf);
        refs.emplace_back(size_out);
        ggml_backend_tensor_get(a.out, refs[i].data(), 0, size_out);
    }

    std::mt19937 rng(11);
    std::vector<ggml_backend_event_ptr> events;
    for (int i = 0; i < 8; ++i) {
        events.emplace_back(ggml_backend_event_new(dev));
    }
    ggml_backend_ptr more;
    for (int i = 0; i < 900; ++i) {
        const std::string name = "copies, turn " + std::to_string(i);
        if (hold && i % 100 >= 80) { // HIP does some
            hold(own.get(),   i % 100 < 90);
            hold(queue.get(), i % 100 < 90);
        }
        if (i % 150 == 0) { // queues come and go
            more.reset(ggml_backend_dev_init(dev, "copy,replay"));
        }
        const int turn = i % 4;
        ggml_backend_event_t done_graph = events[0].get(), done_copy = events[1].get();
        if (i % 4 == 0) {
            go_away();
        }
        // the graph of the turn before still reads the weights
        ggml_backend_event_record(done_graph, own.get());
        ggml_backend_event_wait(queue.get(), done_graph);
        ggml_backend_event_wait(more.get(),  done_graph);
        std::vector<size_t> cuts = { 0, size };
        for (int k = rng() % 12; k > 0; --k) {
            cuts.push_back(rng() % (size/64)*64);
        }
        std::sort(cuts.begin(), cuts.end());
        if (i % 5 == 3) { // first the wrong ones: the last copy counts
            const size_t part = size/2 - 4096*(rng() % 512);
            ggml_backend_tensor_set_async(queue.get(), w, host + (turn + 1) % 4*size, rng() % 2 ? 0 : size - part, part);
            ggml_backend_event_record(events[6].get(), queue.get());
            ggml_backend_event_wait(more.get(), events[6].get());
        }
        std::vector<ggml_backend_event_t> open;
        for (size_t k = 0; k + 1 < cuts.size(); ++k) {
            const char * src = i % 7 == 6 ? (const char *) data[turn].data() : host + turn*size;
            ggml_backend_t by = k % 3 == 2 ? more.get() : queue.get();
            ggml_backend_tensor_set_async(by, w, src + cuts[k], cuts[k], cuts[k + 1] - cuts[k]);
            if (i % 3 == 0 && open.size() < 4) { // many small batches
                open.push_back(events[2 + open.size()].get());
                ggml_backend_event_record(open.back(), by);
            }
        }
        for (ggml_backend_event_t e : open) {
            ggml_backend_event_wait(i % 2 ? queue.get() : own.get(), e);
        }
        ggml_backend_event_record(events[7].get(), more.get());
        ggml_backend_event_wait(i % 2 ? queue.get() : own.get(), events[7].get()); // or by way of the queue
        ggml_backend_event_record(done_copy, queue.get());
        ggml_backend_event_wait(own.get(), done_copy);
        ggml_backend_graph_compute_async(own.get(), b.gf);

        if (i % 5 == 0) {
            go_away();
        }
        // the results take the same way back
        ggml_backend_event_record(done_graph, own.get());
        ggml_backend_event_wait(queue.get(), done_graph);
        ggml_backend_tensor_get_async(queue.get(), b.out, host + 4*size, 0, size_out);
        if (i % 2) {
            ggml_backend_event_record(done_copy, queue.get());
            ggml_backend_event_synchronize(done_copy);
        } else {
            ggml_backend_synchronize(queue.get());
        }
        check(memcmp(host + 4*size, refs[turn].data(), size_out) == 0, name, "other numbers");
    }
    check((count(own.get(), "replay") > 0) == has_replay, "copies", has_replay ? "no graph was replayed" : "replay acted");
    printf("  copies over a second queue: 900 turns%s, %d graphs replayed\n", away ? ", beside another GPU" : "", (int) count(own.get(), "replay"));
}

// events in another order than usual, and queues and memory that
// go away while others still wait for them
static void test_order(ggml_backend_dev_t dev) {
    ggml_backend_ptr own(ggml_backend_dev_init(dev, "reveries,replay"));
    ggml_backend_ptr queue(ggml_backend_dev_init(dev, "copy,replay"));
    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, copy_graph::n, copy_graph::n_row);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), own.get()));
    copy_graph g(own.get(), w);

    const size_t size = ggml_nbytes(w), size_out = ggml_nbytes(g.out);
    const auto pinned = [&](size_t n) { return ggml_backend_buffer_ptr(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), n)); };
    ggml_backend_buffer_ptr memory = pinned(3*size);
    char * host = (char *) ggml_backend_buffer_get_base(memory.get());
    char * back = host + 2*size;
    std::vector<char> refs[2];
    for (int i = 0; i < 2; ++i) {
        const std::vector<uint8_t> data = make_data(w, 60 + i);
        memcpy(host + i*size, data.data(), size);
        ggml_backend_tensor_set(w, host + i*size, 0, size);
        ggml_backend_graph_compute(own.get(), g.gf);
        refs[i].resize(size_out);
        ggml_backend_tensor_get(g.out, refs[i].data(), 0, size_out);
    }
    ggml_backend_event_ptr first(ggml_backend_event_new(dev)), last(ggml_backend_event_new(dev));
    for (int i = 0; i < 200; ++i) {
        const int  now = i % 2;
        const auto good = [&](const char * what) { check(memcmp(back, refs[now].data(), size_out) == 0, what, "other numbers in turn " + std::to_string(i)); };
        ggml_backend_tensor_set(w, host + now*size, 0, size);

        // an older event after a newer one: both graphs are done
        ggml_backend_graph_compute_async(own.get(), g.gf);
        ggml_backend_event_record(first.get(), own.get());
        ggml_backend_graph_compute_async(own.get(), g.gf);
        ggml_backend_event_record(last.get(), own.get());
        ggml_backend_event_wait(queue.get(), last.get());
        ggml_backend_event_wait(queue.get(), first.get());
        ggml_backend_tensor_set_async(queue.get(), w, host + (1 - now)*size, 0, size);
        ggml_backend_synchronize(queue.get());
        ggml_backend_tensor_get(g.out, back, 0, size_out);
        good("an older event");

        // the queue that computes copies, too, then waits
        ggml_backend_tensor_set_async(queue.get(), w, host + now*size, 0, size);
        ggml_backend_synchronize(queue.get());
        memset(back, 0, size_out);
        ggml_backend_graph_compute_async(own.get(), g.gf);
        ggml_backend_tensor_get_async(own.get(), g.out, back, 0, size_out);
        ggml_backend_tensor_get_async(queue.get(), w, host + 2*size + size_out, 0, 4096);
        ggml_backend_event_record(first.get(), queue.get());
        ggml_backend_event_wait(own.get(), first.get());
        ggml_backend_event_record(last.get(), own.get());
        ggml_backend_event_synchronize(last.get());
        good("a copy of the queue that computes");

        // a queue goes away while another one waits for it
        {
            ggml_backend_ptr away(ggml_backend_dev_init(dev, "copy,replay"));
            ggml_backend_event_wait(away.get(), last.get());
            ggml_backend_tensor_set_async(away.get(), w, host + (1 - now)*size, 0, size);
            ggml_backend_event_record(first.get(), away.get());
            ggml_backend_graph_compute_async(own.get(), g.gf);
            ggml_backend_graph_compute_async(own.get(), g.gf);
            ggml_backend_event_wait(own.get(), first.get());
        }
        ggml_backend_event_record(last.get(), own.get());
        ggml_backend_event_wait(queue.get(), last.get());

        // memory goes away right after a copy
        {
            ggml_backend_buffer_ptr data = pinned(size);
            memcpy(ggml_backend_buffer_get_base(data.get()), host + now*size, size);
            ggml_backend_tensor_set_async(queue.get(), w, ggml_backend_buffer_get_base(data.get()), 0, size);
        }
        ggml_backend_event_record(first.get(), queue.get());
        ggml_backend_event_wait(own.get(), first.get());
        ggml_backend_graph_compute_async(own.get(), g.gf);
        ggml_backend_synchronize(own.get());
        ggml_backend_tensor_get(g.out, back, 0, size_out);
        good("a queue and memory that went away");
    }
    printf("  events in another order: 200 turns\n");
}

// one kernel per product, weights that are not in the cache
static double time_products(ggml_backend_t backend, ggml_tensor * pool, ggml_type type, int64_t rows, int64_t k, int64_t tokens, int64_t experts, int reps) {
    const size_t  size = ggml_row_size(type, k)*rows*std::max<int64_t>(experts, 1);
    const int64_t n    = std::clamp<int64_t>(((size_t) 160 << 20)/size, 1, 1500);
    ggml_init_params ip = { (size_t) (4*n + 64)*ggml_tensor_overhead() + ggml_graph_overhead_custom(4*n + 64, false), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * x   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, experts ? 1 : tokens, experts ? tokens : 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, std::max<int64_t>(experts, 1), tokens);
    std::vector<ggml_tensor *> outs;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 4*n + 64, false);
    for (int64_t i = 0; i < n; ++i) {
        ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), type, k, rows, std::max<int64_t>(experts, 1));
        w->data   = (char *) pool->data + i*size;
        w->buffer = pool->buffer;
        ggml_tensor * out = experts ? ggml_mul_mat_id(ctx.get(), w, x, ids) : ggml_mul_mat(ctx.get(), w, x);
        ggml_build_forward_expand(gf, out);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf || (size_t) n*size > ggml_nbytes(pool)) {
        return 0.0;
    }
    const std::vector<float> ones(ggml_nelements(x), 1.0f);
    ggml_backend_tensor_set(x, ones.data(), 0, ggml_nbytes(x));
    std::vector<int32_t> order(ggml_nelements(ids));
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = (int32_t) (i % ids->ne[0]);
    }
    ggml_backend_tensor_set(ids, order.data(), 0, ggml_nbytes(ids));
    std::vector<double> us;
    for (int i = 0; i < reps + 3; ++i) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute(backend, gf);
        if (i >= 3) { // the first ones record the graph
            us.push_back((double) (ggml_time_us() - t0)/n);
        }
    }
    std::sort(us.begin(), us.end());
    return us[us.size()/2];
}

static void bench(ggml_backend_dev_t dev, const std::vector<std::string> & params, const std::vector<ggml_type> & types,
        const std::vector<std::array<int64_t, 3>> & given, bool quick) {
    std::vector<ggml_backend_ptr> backends;
    printf("type,tokens,experts,columns,rows");
    for (const std::string & p : params) {
        backends.emplace_back(ggml_backend_dev_init(dev, p.c_str()));
        std::string name = p;
        std::replace(name.begin(), name.end(), ',', ' ');
        printf(",%s", name.c_str());
    }
    printf("\n");
    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * pool = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) 1200 << 20);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backends[0].get()));
    if (!buf) {
        printf("not enough GPU memory\n");
        return;
    }
    ggml_backend_buffer_clear(buf.get(), 0);
    std::vector<int64_t> columns = { 768, 1024, 1536, 2048, 3072, 4096, 8192 };
    std::vector<int64_t> heights = { 16, 64, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 32768 };
    if (quick) {
        columns = { 768, 1536, 3072, 4096 };
        heights = { 16, 128, 512, 1024, 4096 };
    }
    std::vector<std::array<int64_t, 3>> shapes = given;
    for (int64_t k : given.empty() ? columns : std::vector<int64_t>()) {
        for (int64_t rows : heights) {
            shapes.push_back({ k, rows, 0 });
        }
    }
    for (ggml_type type : types) {
        for (int kind = 0; kind < 4; ++kind) {
            const int64_t experts = kind < 2 ? 0 : 4;
            for (const auto & [k, rows, given_tokens] : shapes) {
                const int64_t tokens = given_tokens ? given_tokens : 1 + kind % 2;
                if (given_tokens && kind % 2) {
                    continue;
                }
                const size_t size = ggml_row_size(type, k)*rows*std::max<int64_t>(experts, 1);
                if (size > ((size_t) 1200 << 20) || (given.empty() && ((experts && rows > 8192) || ggml_row_size(type, k)*rows > ((size_t) 300 << 20)))) {
                    continue;
                }
                // in turns, so that a drift hits all
                std::vector<double> best(params.size(), 1e9);
                for (int i = 0; i < 3; ++i) {
                    for (size_t j = 0; j < best.size(); ++j) {
                        best[j] = std::min(best[j], time_products(backends[j].get(), pool, type, rows, k, tokens, experts, 5));
                    }
                }
                printf("%s,%d,%d,%d,%d", ggml_type_name(type), (int) tokens, (int) experts, (int) k, (int) rows);
                for (double us : best) {
                    printf(",%.2f", us);
                }
                printf("\n");
            }
        }
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0); // the ROCm runtime can crash at exit
    ggml_backend_load_all();
    int n_dev  = 0;
    int part   = 1;
    int n_part = 1;
    if (argc > 1 && sscanf(argv[1], "%d/%d", &part, &n_part) == 2 && (part < 1 || part > n_part)) {
        printf("no such part\n");
        return 1;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto * has_kernels = (has_kernels_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_gemv");
        auto * count       = (count_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_tuned_count");
        const auto has     = [&](const char * name) {
            auto * get = (has_kernels_t) ggml_backend_reg_get_proc_address(reg, name);
            return get != nullptr && get(dev);
        };
        const bool has_replay = has("ggml_backend_dev_replay") && has("ggml_backend_dev_rebar");
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || !has_kernels || !count) {
            continue;
        }
        printf("testing %s (%s)%s%s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), has_kernels(dev) ? "" : ", no gemv and gemm",
            has("ggml_backend_dev_replay") && !has_replay ? ", no Resizable BAR and so no replay" : "");
        n_dev++;
        if (argc > 1 && strcmp(argv[1], "bench") == 0) {
            std::vector<std::string> params;
            std::vector<ggml_type>   types;
            std::vector<std::array<int64_t, 3>> shapes;
            bool quick = false;
            for (int j = 2; j < argc; ++j) {
                quick = quick || strcmp(argv[j], "quick") == 0;
                int k, rows, tokens = 0;
                if (sscanf(argv[j], "%dx%dx%d", &k, &rows, &tokens) >= 2 && k > 0 && rows > 0 && tokens >= 0) {
                    shapes.push_back({ k, rows, tokens });
                }
                if (strncmp(argv[j], "reveries", 8) == 0) {
                    params.push_back(argv[j]);
                }
                for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
                    if (ggml_type_name((ggml_type) type) && strcmp(argv[j], ggml_type_name((ggml_type) type)) == 0) {
                        types.push_back((ggml_type) type);
                    }
                }
            }
            if (params.empty()) {
                params = { "reveries", "reveries,gemv" };
            }
            bench(dev, params, types.empty() ? wide_types : types, shapes, quick);
            continue;
        }
        if (argc > 1 && strcmp(argv[1], "replay") == 0) {
            test_replay(dev, count, has_replay);
            test_copies(dev, other_gpu(dev), count, has_replay);
            test_order(dev);
            continue;
        }
        if (argc > 1 && strcmp(argv[1], "tokens") == 0) {
            test_tokens(dev, true, 0, 1);
            continue;
        }
        if (argc > 1 && strcmp(argv[1], "sums") == 0) {
            test_sums(dev, true);
            continue;
        }
        test_options(dev, count, has_kernels(dev), part - 1, n_part);
        if (part == 1) {
            test_replay(dev, count, has_replay);
            test_copies(dev, other_gpu(dev), count, has_replay);
            test_order(dev);
            test_gaps(dev);
        }
        if (has_kernels(dev)) {
            test_tokens(dev, false, part - 1, n_part);
            if (part == n_part) {
                test_sums(dev, false);
            }
        }
    }
    if (n_dev == 0) {
        printf("no GPU with these options\n");
        return 0;
    }
    printf("%d checks passed, %d failed\n", n_ok, n_fail);
    fflush(stdout);
    return n_fail > 0;
}
