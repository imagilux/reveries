// gemv, gemm and fuse, each on and off: same numbers, and used
//   test-gpu-options [PART/PARTS]
//   test-gpu-options tokens
// shows up to how many tokens a pass keeps the numbers of one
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

static std::vector<test> make_tests() {
    std::vector<test> res;
    const auto str = [](int64_t v) { return std::to_string(v); };

    // quantized products
    const auto product = [&](ggml_type type, int64_t rows, int64_t tokens, int64_t k, int uses, int exact) {
        // llama.cpp rounds the inputs from 9 tokens on, gemv not
        const bool rounded = type != GGML_TYPE_F32 && tokens > 8 && (uses & GEMV);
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
        product(GGML_TYPE_BF16, 128, tokens, 1024, 0, 0);
    }
    // Q8_0, up to 16 tokens in pairs
    for (int64_t tokens : { 3, 4, 9, 15, 16, 17 }) {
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
        for (int64_t rows : { 40, 512, 1024, 2048, 4099 }) {
            for (int64_t k : { 8192, 4096, 1024 }) {
                product(type, rows, k, type == GGML_TYPE_Q8_0 ? 16 : wide && k >= (type == GGML_TYPE_Q5_K ? 8192 : 4096) ? 2 : 0);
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
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || !has_kernels || !count) {
            continue;
        }
        printf("testing %s (%s)%s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), has_kernels(dev) ? "" : ", no gemv and gemm");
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
        if (argc > 1 && strcmp(argv[1], "tokens") == 0) {
            test_tokens(dev, true, 0, 1);
            continue;
        }
        test_options(dev, count, has_kernels(dev), part - 1, n_part);
        if (has_kernels(dev)) {
            test_tokens(dev, false, part - 1, n_part);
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
