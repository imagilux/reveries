// products with FITQ weights: each device against the decoded
// weights, the encoder, and the parts of tools/fitq

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-fitq.h"
#include "../tools/fitq/allocate.h"
#include "../tools/fitq/encode.h"
#include "../tools/fitq/temperature.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int n_ok   = 0;
static int n_fail = 0;

static void check(bool ok, const std::string & what) {
    (ok ? n_ok : n_fail)++;
    if (!ok) {
        printf("FAIL %s\n", what.c_str());
    }
}

static double nmse(const std::vector<float> & ref, const std::vector<float> & got) {
    double a = 0.0;
    double b = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double d = (double) ref[i] - got[i];
        a += d*d;
        b += (double) ref[i]*ref[i];
    }
    return b > 0.0 ? a/b : a;
}

struct matrix {
    ggml_type             type;
    int64_t               n_cols;
    int64_t               n_rows;
    std::vector<uint32_t> bits;
    std::vector<float>    scale;
    std::vector<float>    values;
};

// any bits are weights
static matrix random_matrix(ggml_type type, int64_t n_cols, int64_t n_rows, std::mt19937 & rng) {
    matrix m = { type, n_cols, n_rows, {}, {}, {} };
    m.bits.resize(ggml_row_size(type, n_cols)*n_rows/4);
    std::generate(m.bits.begin(), m.bits.end(), rng);
    m.scale.resize(n_rows);
    std::uniform_real_distribution<float> dist(0.01f, 2.0f);
    std::generate(m.scale.begin(), m.scale.end(), [&]() { return dist(rng); });
    m.values.resize(n_cols*n_rows);
    ggml_fitq_to_float(type, m.bits.data(), m.scale.data(), n_rows, n_cols, m.values.data());
    return m;
}

// with the inputs in 8 bits, as in Q8_0, or as they are
static std::vector<float> expected(const matrix & m, const std::vector<float> & x, bool exact = false) {
    const int64_t n_tokens = x.size()/m.n_cols;
    std::vector<double> in(x.begin(), x.end());
    for (size_t i = 0; i < x.size() && !exact; i += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            amax = std::max(amax, std::fabs(x[i + j]));
        }
        const float d  = amax/127.0f;
        const float id = d > 0.0f ? 1.0f/d : 0.0f;
        const float dd = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
        for (int j = 0; j < 32; j++) {
            in[i + j] = (double) std::nearbyint(x[i + j]*id)*dd;
        }
    }
    std::vector<float> res(m.n_rows*n_tokens);
    for (int64_t t = 0; t < n_tokens; t++) {
        for (int64_t r = 0; r < m.n_rows; r++) {
            double sum = 0.0;
            for (int64_t c = 0; c < m.n_cols; c++) {
                sum += m.values[r*m.n_cols + c]*in[t*m.n_cols + c];
            }
            res[t*m.n_rows + r] = (float) sum;
        }
    }
    return res;
}

static bool product(ggml_backend_t backend, const matrix & m, const std::vector<float> & x, bool one_scale, std::vector<float> & res, int64_t n_chats = 1, bool precise = false) {
    const int64_t n_tokens = x.size()/m.n_cols/n_chats;
    ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), m.type, m.n_cols, m.n_rows);
    ggml_tensor * s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, one_scale ? 1 : m.n_rows);
    ggml_tensor * b = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, m.n_cols, n_tokens, n_chats);
    ggml_tensor * y = ggml_mul_mat_ext(ctx.get(), w, b, s, nullptr);
    if (precise) {
        ggml_prec_set_acc(y, GGML_PREC_F32);
    }
    if (!ggml_backend_supports_op(backend, y)) {
        return false;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_backend_tensor_set(w, m.bits.data(),  0, ggml_nbytes(w));
    ggml_backend_tensor_set(s, m.scale.data(), 0, ggml_nbytes(s));
    ggml_backend_tensor_set(b, x.data(),       0, ggml_nbytes(b));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, y);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    res.resize(ggml_nelements(y));
    ggml_backend_tensor_get(y, res.data(), 0, ggml_nbytes(y));
    return true;
}

static void test_products(ggml_backend_t backend, const char * name) {
    std::mt19937 rng(1);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const bool cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    // an input between two steps: on some CPUs the other one
    const double limit = cpu ? 1e-7 : 1e-10;
    const double limit_blas = 2e-5; // a BF16 number has 8 bits
    double worst      = 0.0;
    double worst_blas = 0.0;
    for (int code = 0; code < GGML_FITQ_N_CODES; code++) {
        const ggml_type type = (ggml_type) (GGML_TYPE_FQ0P5 + code);
        const std::vector<std::pair<int64_t, int64_t>> sizes = { { 32, 16 }, { 96, 48 }, { 1056, 272 }, { 2048, 128 } };
        for (const auto & [n_cols, n_rows] : sizes) {
            const matrix m = random_matrix(type, n_cols, n_rows, rng);
            std::vector<float> x(n_cols*150);
            std::generate(x.begin(), x.end(), [&]() { return normal(rng)*(rng()%64 == 0 ? 20.0f : 1.0f); });
            std::fill(x.begin() + n_cols, x.begin() + n_cols + 32, 0.0f);
            const std::vector<float> ref   = expected(m, x);
            const std::vector<float> exact = expected(m, x, true);
            std::vector<float> alone; // each token on its own
            for (const int64_t n : { 1, 2, 3, 7, 16, 17, 32, 33, 130, 150 }) {
                if (cpu && n > 33) {
                    continue;
                }
                const std::string what = std::string(name) + " " + ggml_type_name(type) + " " + std::to_string(n_cols) + "x" + std::to_string(n_rows) + ", " + std::to_string(n) + " tokens";
                std::vector<float> got;
                if (!product(backend, m, { x.begin(), x.begin() + n*n_cols }, false, got)) {
                    check(false, what + ": not possible");
                    continue;
                }
                // long prompts on a GPU: weights and inputs in BF16
                const bool blas = !cpu && n > 32;
                const auto & r = blas ? exact : ref;
                const double diff = nmse({ r.begin(), r.begin() + n*n_rows }, got);
                (blas ? worst_blas : worst) = std::max(blas ? worst_blas : worst, diff);
                char text[32];
                snprintf(text, sizeof(text), ": NMSE %.1e", diff);
                check(diff < (blas ? limit_blas : limit), what + text);
                if (n > 16) {
                    continue;
                }
                for (int64_t t = alone.size()/n_rows; t < n; t++) {
                    std::vector<float> one;
                    product(backend, m, { x.begin() + t*n_cols, x.begin() + (t + 1)*n_cols }, false, one);
                    alone.insert(alone.end(), one.begin(), one.end());
                }
                check(memcmp(alone.data(), got.data(), got.size()*sizeof(float)) == 0, what + ": other bits than alone");
            }
        }
        // the tokens of 3 chats, as Mamba has them
        {
            const matrix m = random_matrix(type, 96, 48, rng);
            for (const int64_t n : { 1, 5, 20 }) {
                std::vector<float> x(96*n*3);
                std::generate(x.begin(), x.end(), [&]() { return normal(rng); });
                std::vector<float> flat;
                std::vector<float> chats;
                check(product(backend, m, x, false, flat) && product(backend, m, x, false, chats, 3) && flat == chats,
                    std::string(name) + " " + ggml_type_name(type) + ": 3 chats with " + std::to_string(n) + " tokens");
            }
        }
        // too large for F16, also marked as precise
        for (const int64_t n : { 20, 40 }) {
            for (const bool precise : { false, true }) {
                const matrix m = random_matrix(type, 96, 48, rng);
                std::vector<float> x(96*n);
                std::generate(x.begin(), x.end(), [&]() { return 1e6f*normal(rng); });
                std::vector<float> got;
                const bool blas = !cpu && n > 32;
                check(product(backend, m, x, false, got, 1, precise) && nmse(expected(m, x, blas), got) < (blas ? limit_blas : limit),
                    std::string(name) + " " + ggml_type_name(type) + ": large inputs, " + std::to_string(n) + " tokens" + (precise ? ", precise" : ""));
            }
        }
        // one scale for all rows
        matrix m = random_matrix(type, 64, 32, rng);
        std::fill(m.scale.begin(), m.scale.end(), 0.5f);
        ggml_fitq_to_float(type, m.bits.data(), m.scale.data(), m.n_rows, m.n_cols, m.values.data());
        for (const int n : { 20, 50 }) {
            const bool blas = !cpu && n > 32;
            std::vector<float> x(64*n);
            std::generate(x.begin(), x.end(), [&]() { return normal(rng); });
            std::vector<float> got;
            check(product(backend, m, x, true, got) && nmse(expected(m, x, blas), got) < (blas ? limit_blas : limit),
                std::string(name) + " " + ggml_type_name(type) + ": one scale, " + std::to_string(n) + " tokens");
        }
    }
    // over 64 M weights: in parts, the last one is small
    if (!cpu) {
        const matrix m = random_matrix(GGML_TYPE_FQ3, 8192, 8240, rng);
        std::vector<float> x(8192*33);
        std::generate(x.begin(), x.end(), [&]() { return normal(rng); });
        std::vector<float> got;
        const bool   ok   = product(backend, m, x, false, got);
        const double diff = ok ? nmse(expected(m, x, true), got) : 1.0;
        check(diff < limit_blas, std::string(name) + ": a matrix in two parts, NMSE " + std::to_string(diff));
        worst_blas = std::max(worst_blas, diff);
    }
    printf("%s: largest NMSE %.1e, prompts %.1e\n", name, worst, worst_blas);
}

// some rows of a product, for draft heads: the same numbers
static void test_rows(ggml_backend_t backend, const char * name) {
    std::mt19937 rng(6);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int64_t n_rows   = 256;
    const int64_t n_tokens = 3;
    const int64_t n_picks  = 40;
    for (int code = 0; code < 2*GGML_FITQ_N_CODES; code++) {
        const int64_t n_cols = code < GGML_FITQ_N_CODES ? 512 : 3584;
        const matrix m = random_matrix((ggml_type) (GGML_TYPE_FQ0P5 + code%GGML_FITQ_N_CODES), n_cols, n_rows, rng);
        std::vector<float> x(n_cols*n_tokens);
        std::generate(x.begin(), x.end(), [&]() { return normal(rng); });
        std::vector<int32_t> picks(n_picks*n_tokens);
        std::generate(picks.begin(), picks.end(), [&]() { return (int32_t) (rng()%n_rows); });
        picks[3] = 0; // none

        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(ip));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), m.type, n_cols, n_rows);
        ggml_tensor * s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_rows);
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_cols, n_tokens);
        ggml_tensor * p = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_picks, n_tokens);
        ggml_tensor * y = ggml_mul_mat_ext(ctx.get(), w, t, s, nullptr);
        ggml_tensor * z = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rows, n_tokens);
        ggml_tensor * args[4] = { w, t, s, p };
        ggml_tensor * some = ggml_custom_inplace(ctx.get(), z, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_fitq_rows"));
        if (!ggml_backend_supports_op(backend, some)) {
            check(false, std::string(name) + " " + ggml_type_name(m.type) + ": no single rows");
            continue;
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        const std::vector<float> before(n_rows*n_tokens, -7.0f);
        ggml_backend_tensor_set(w, m.bits.data(),  0, ggml_nbytes(w));
        ggml_backend_tensor_set(s, m.scale.data(), 0, ggml_nbytes(s));
        ggml_backend_tensor_set(t, x.data(),       0, ggml_nbytes(t));
        ggml_backend_tensor_set(p, picks.data(),   0, ggml_nbytes(p));
        ggml_backend_tensor_set(z, before.data(),  0, ggml_nbytes(z));
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, y);
        ggml_build_forward_expand(gf, some);
        ggml_backend_graph_compute(backend, gf);
        std::vector<float> all(n_rows*n_tokens);
        std::vector<float> got(n_rows*n_tokens);
        ggml_backend_tensor_get(y, all.data(), 0, ggml_nbytes(y));
        ggml_backend_tensor_get(some, got.data(), 0, ggml_nbytes(z));
        std::vector<float> want = before;
        for (int64_t j = 0; j < n_tokens; j++) {
            for (int64_t i = 0; i < n_picks; i++) {
                const int32_t r = picks[j*n_picks + i];
                want[j*n_rows + r] = r ? all[j*n_rows + r] : -7.0f;
            }
        }
        check(memcmp(want.data(), got.data(), want.size()*sizeof(float)) == 0, std::string(name) + " " + ggml_type_name(m.type) + ": single rows of " + std::to_string(n_cols) + " columns differ");
    }
}

// error of the encoder for normal weights, with few states
static void test_encoder() {
    static const float max_error[GGML_FITQ_N_CODES] = {
        0.62f, 0.45f, 0.35f, 0.25f, 0.20f, 0.14f, 0.105f, 0.055f, 0.030f, 0.018f, 0.011f, 0.0050f, 0.0045f, 0.0022f, 0.0022f
    };
    std::mt19937 rng(2);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int code = 0; code < GGML_FITQ_N_CODES; code++) {
        const ggml_type type = (ggml_type) (GGML_TYPE_FQ0P5 + code);
        const ggml_fitq_code * c = ggml_fitq_code_of(type);
        double error = 0.0;
        double all   = 0.0;
        bool   same  = true;
        for (int tile = 0; tile < 4; tile++) {
            std::vector<float> x(256);
            std::generate(x.begin(), x.end(), [&]() { return normal(rng); });
            std::vector<uint32_t> w(c->words);
            const float e = ggml_fitq_encode(c, x.data(), 256, 16, nullptr, w.data());
            std::vector<float> y(256);
            const std::vector<float> ones(16, 1.0f);
            ggml_fitq_to_float(type, w.data(), ones.data(), 16, 16, y.data());
            double sum = 0.0;
            for (int i = 0; i < 256; i++) {
                sum += (double) (x[i] - y[i])*(x[i] - y[i]);
                all += (double) x[i]*x[i];
            }
            same   = same && std::fabs(sum - e) < 1e-3*sum + 1e-4;
            error += sum;
        }
        check(same, std::string("encoder ") + c->name + ": another error than it says");
        check(error/all < max_error[code], std::string("encoder ") + c->name + ": error " + std::to_string(error/all));
    }
}

// the choice for a size against all possible ones
static void test_allocate() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> dist(0.1, 1.0);
    double worst = 1.0;
    double sum   = 0.0;
    const int n_try = 200;
    for (int t = 0; t < n_try; t++) {
        std::vector<std::vector<fitq_option>> options(6);
        int64_t low  = 0;
        int64_t high = 0;
        for (auto & o : options) {
            const double  s = std::pow(10.0, 3.0*dist(rng));
            const int64_t n = (int64_t) (1000*dist(rng));
            for (int bits = 2; bits <= 6; bits++) {
                o.push_back({ n*bits, s*std::pow(4.0, -bits) });
            }
            low  += 2*n;
            high += 6*n;
        }
        const int64_t limit = low + (int64_t) ((double) (high - low)*dist(rng));
        const std::vector<int> res = fitq_allocate(options, limit);
        const auto total = [&](const std::vector<int> & v, int64_t & cost) {
            double damage = 0.0;
            cost = 0;
            for (size_t i = 0; i < v.size(); i++) {
                cost   += options[i][v[i]].cost;
                damage += options[i][v[i]].damage;
            }
            return damage;
        };
        double best = 1e30;
        for (int k = 0; k < 15625; k++) {
            std::vector<int> v;
            for (int i = 0, x = k; i < 6; i++, x /= 5) {
                v.push_back(x%5);
            }
            int64_t cost = 0;
            const double damage = total(v, cost);
            if (cost <= limit) {
                best = std::min(best, damage);
            }
        }
        int64_t cost = 0;
        const double damage = res.size() == 6 ? total(res, cost) : 1e30;
        check(cost <= limit, "allocate: too large");
        worst = std::max(worst, damage/best);
        sum  += damage/best;
        std::vector<int> none = fitq_allocate(options, low - 1);
        check(none.empty(), "allocate: a size that is not possible");
    }
    check(sum/n_try < 1.1 && worst < 2.0, "allocate: damage " + std::to_string(sum/n_try) + " times the least, at most " + std::to_string(worst));
}

// inputs that vary together, as in a model
static fitq_input some_input(int64_t n, std::mt19937 & rng) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int64_t n_tokens = 4*n;
    const int64_t n_parts  = n/8;
    std::vector<float> parts(n*n_parts);
    std::generate(parts.begin(), parts.end(), [&]() { return normal(rng); });
    std::vector<float> x(n_tokens*n);
    for (int64_t t = 0; t < n_tokens; t++) {
        std::vector<float> f(n_parts);
        std::generate(f.begin(), f.end(), [&]() { return normal(rng); });
        for (int64_t i = 0; i < n; i++) {
            float v = 0.5f*normal(rng);
            for (int64_t k = 0; k < n_parts; k++) {
                v += parts[i*n_parts + k]*f[k];
            }
            x[t*n + i] = v;
        }
    }
    fitq_input input;
    input.n        = n;
    input.n_tokens = n_tokens;
    input.sum.assign(n*(n + 1)/2, 0.0f);
    for (int64_t t = 0; t < n_tokens; t++) {
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = i; j < n; j++) {
                input.sum[input.at(i, j)] += x[t*n + i]*x[t*n + j];
            }
        }
    }
    return input;
}

// sum of (a - b)*H*(a - b)^T over the rows
static double product_error(const fitq_factor & f, const std::vector<float> & a, const std::vector<float> & b) {
    const int64_t n = f.n;
    double sum = 0.0;
    for (size_t r = 0; r < a.size()/n; r++) {
        for (int64_t i = 0; i < n; i++) {
            double v = 0.0;
            for (int64_t j = 0; j < n; j++) {
                v += (double) f.h[i*n + j]*(a[r*n + j] - b[r*n + j]);
            }
            sum += v*(a[r*n + i] - b[r*n + i]);
        }
    }
    return sum;
}

// a matrix with and without the correction of errors by the
// later columns, and with mixed inputs
static void test_feedback(ggml_backend_t backend, const char * name) {
    std::mt19937 rng(4);
    const int64_t n      = 256;
    const int64_t n_rows = 32;
    const fitq_input input = some_input(n, rng);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    std::vector<float> w(n*n_rows);
    std::generate(w.begin(), w.end(), [&]() { return normal(rng); });

    const std::vector<float> signs = fitq_signs(n);
    std::vector<float> back = w;
    fitq_mix  (back.data(), n_rows, signs);
    fitq_unmix(back.data(), n_rows, signs);
    check(nmse(w, back) < 1e-10, "mixed and back");

    double expected = 0.0;
    for (int mixed = 0; mixed < 2; mixed++) {
        const fitq_factor f = fitq_make_factor(input, 0.01f, mixed ? signs : std::vector<float>());
        const std::vector<float> cost = fitq_mixed_cost(f);
        expected = mixed ? expected/f.after : std::accumulate(cost.begin(), cost.end(), 0.0);
        check(!mixed || std::fabs(expected - 1.0) < 1e-3, std::string(name) + ": mixed inputs cost " + std::to_string(expected) + " of what was expected");
        std::vector<float> m = w;
        if (mixed) {
            fitq_mix(m.data(), n_rows, signs);
        }
        double error[2];
        for (int feedback = 0; feedback < 2; feedback++) {
            fitq_encode_params p;
            p.code     = GGML_TYPE_FQ3 - GGML_TYPE_FQ0P5;
            p.n_keep   = 16;
            p.feedback = feedback;
            fitq_encoded res;
            const std::string what = std::string(name) + (mixed ? " mixed" : "") + (feedback ? " with" : " without") + " feedback";
            if (!fitq_encode(backend, f, m.data(), n_rows, p, res)) {
                check(false, what);
                return;
            }
            std::vector<float> y;
            fitq_decode(res, y);
            error[feedback] = product_error(f, m, y);
            check(std::fabs(error[feedback]/res.error - 1.0) < 1e-3, what + ": error " + std::to_string(error[feedback]) + ", it says " + std::to_string(res.error));
            check(res.mse < 0.06 && std::fabs(nmse(m, y)/res.mse - 1.0) < 1e-3, what + ": weights " + std::to_string(res.mse));
        }
        printf("%s%s: errors of products %.2f times smaller with feedback, %.2f expected\n", name, mixed ? ", mixed inputs" : "", error[0]/error[1], f.before/f.after);
        check(error[1] < 0.6*error[0], std::string(name) + ": feedback does not help");
    }
}

// random errors are as large as those of a search: they say what
// the errors of a code would do to a model
static void test_errors() {
    std::mt19937 rng(6);
    const int64_t n      = 256;
    const int64_t n_rows = 500; // not a multiple of what is done at once
    const fitq_factor f = fitq_make_factor(some_input(n, rng), 0.01f);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    std::vector<float> w(n*n_rows);
    std::generate(w.begin(), w.end(), [&]() { return normal(rng); });
    const int    code = GGML_TYPE_FQ3 - GGML_TYPE_FQ0P5;
    const double size = 0.01;
    double sum = 0.0;
    for (float x : w) {
        sum += (double) x*x/n;
    }
    std::vector<float> q = w;
    fitq_add_errors(f, q.data(), n_rows, size, 1);
    const double ratio = product_error(f, w, q)/(size*sum*std::accumulate(f.cost.begin(), f.cost.end(), 0.0));
    check(std::fabs(ratio - 1.0) < 0.05, "random errors " + std::to_string(ratio) + " times as large as they should be");
    std::vector<float> again = w;
    fitq_add_errors(f, again.data(), n_rows, size, 1);
    check(q == again, "random errors: others with the same seed");

    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    const int64_t n_some = 64;
    fitq_encode_params p;
    p.code   = code;
    p.n_keep = 32;
    fitq_encoded res;
    const bool   ok       = fitq_encode(cpu.get(), f, w.data(), n_some, p, res);
    const double expected = fitq_expected_error(w.data(), n_some, f.cost, code);
    check(ok && std::fabs(expected/res.error - 1.0) < 0.5, "expected error " + std::to_string(expected/res.error) + " times the real one");
    printf("random errors %.3f times what they should be, forecast %.2f times the error of a search\n", ratio, expected/res.error);
}

// Some models have a token with a few inputs that are thousands
// of times larger than all others. Rounding must not break that
static void test_spikes() {
    std::mt19937 rng(8);
    const int64_t n       = 6144;
    const int64_t n_rows  = 1000;
    const int     n_parts = 8;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> parts(n*n_parts);
    std::generate(parts.begin(), parts.end(), [&]() { return normal(rng); });
    std::vector<float> spikes(n, 0.0f);
    for (int i : { 3, 40, 41, 3000, 6000 }) {
        spikes[i] = 30000.0f + i;
    }
    fitq_input input;
    input.n        = n;
    input.n_tokens = 1;
    input.sum.resize(n*(n + 1)/2);
    fitq_parallel(n, [&](int64_t r0, int64_t r1) {
        for (int64_t i = r0; i < r1; i++) {
            for (int64_t j = i; j < n; j++) {
                float v = (i == j ? 1.0f : 0.0f) + spikes[i]*spikes[j];
                for (int k = 0; k < n_parts; k++) {
                    v += parts[i*n_parts + k]*parts[j*n_parts + k];
                }
                input.sum[input.at(i, j)] = v;
            }
        }
    });
    const fitq_factor f = fitq_make_factor(input, 0.01f);
    const auto fine = [&](const std::vector<float> & cost) {
        return std::all_of(cost.begin(), cost.end(), [&](float x) { return x >= f.least && std::isfinite(x); });
    };
    check(fine(f.cost), "spikes: a cost is too small");
    // mixed, all inputs of a block are almost the same
    const std::vector<float> cost  = fitq_mixed_cost(f);
    const fitq_factor        mixed = fitq_make_factor(input, 0.01f, fitq_signs(n));
    const double ratio = std::accumulate(cost.begin(), cost.end(), 0.0)/mixed.after;
    check(fine(cost) && fine(mixed.cost), "spikes: a cost of mixed inputs is too small");
    check(std::fabs(ratio - 1.0) < 0.01, "spikes: mixed inputs cost " + std::to_string(1.0/ratio) + " of what was expected");

    std::vector<float> w(n*n_rows);
    std::generate(w.begin(), w.end(), [&]() { return normal(rng); });
    std::vector<float> q = w;
    fitq_add_errors(f, q.data(), n_rows, 0.01, 1);
    double error    = 0.0;
    double expected = 0.0;
    for (int64_t r = 0; r < n_rows; r++) {
        std::vector<double> sum(n_parts + 1, 0.0);
        double size = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double e = q[r*n + i] - w[r*n + i];
            error += (1.0 + f.least)*e*e;
            size  += (double) w[r*n + i]*w[r*n + i]/n;
            for (int k = 0; k < n_parts; k++) {
                sum[k] += e*parts[i*n_parts + k];
            }
            sum[n_parts] += e*spikes[i];
        }
        for (double x : sum) {
            error += x*x;
        }
        expected += 0.01*size*std::accumulate(f.cost.begin(), f.cost.end(), 0.0);
    }
    check(std::fabs(error/expected - 1.0) < 0.25, "spikes: errors " + std::to_string(error/expected) + " times as large as they should be");
    printf("spikes: errors %.2f times what they should be\n", error/expected);
}

// a few weights far beyond the values of a code: the search of a
// device must not lose its way
static void test_large(ggml_backend_t backend, const char * name) {
    std::mt19937 rng(5);
    const int64_t n      = 128;
    const int64_t n_rows = 32;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> w(n*n_rows);
    for (size_t i = 0; i < w.size(); i++) {
        w[i] = normal(rng);
        if (i%97 == 5) {
            w[i] = (i%2 ? 1.0f : -1.0f)*(float) (3 + i%13);
        }
    }
    fitq_input input;
    input.n        = n;
    input.n_tokens = 1;
    input.sum.assign(n*(n + 1)/2, 0.0f);
    for (int64_t i = 0; i < n; i++) {
        input.sum[input.at(i, i)] = 1.0f;
    }
    const fitq_factor f = fitq_make_factor(input, 0.01f);
    double worst = 0.0;
    for (int code = 0; code < GGML_FITQ_N_CODES; code++) {
        const ggml_fitq_code * c = &ggml_fitq_codes[code];
        fitq_encode_params p;
        p.code   = code;
        p.n_keep = 128;
        fitq_encoded res;
        if (!fitq_encode(backend, f, w.data(), n_rows, p, res)) {
            check(false, std::string(name) + ": cannot encode " + c->name);
            continue;
        }
        double error = 0.0; // of the plain search
        double all   = 0.0;
        std::vector<float> x(256);
        std::vector<uint32_t> words(c->words);
        for (int64_t r0 = 0; r0 < n_rows; r0 += 16) {
            std::vector<double> size(16);
            for (int64_t r = 0; r < 16; r++) {
                for (int64_t i = 0; i < n; i++) {
                    size[r] += (double) w[(r0 + r)*n + i]*w[(r0 + r)*n + i];
                }
                all    += size[r];
                size[r] = std::sqrt(size[r]/n);
            }
            for (int64_t c0 = 0; c0 < n; c0 += 16) {
                for (int i = 0; i < 256; i++) {
                    x[i] = (float) (w[(r0 + i/16)*n + c0 + i%16]/size[i/16]);
                }
                ggml_fitq_encode(c, x.data(), 256, 48, nullptr, words.data());
                std::vector<float> y(256);
                const std::vector<float> ones(16, 1.0f);
                ggml_fitq_to_float((ggml_type) (GGML_TYPE_FQ0P5 + code), words.data(), ones.data(), 16, 16, y.data());
                for (int i = 0; i < 256; i++) {
                    error += std::pow((x[i] - y[i])*size[i/16], 2.0);
                }
            }
        }
        error /= all;
        worst = std::max(worst, res.mse/error);
        check(res.mse < 1.05*error, std::string(name) + " " + c->name + ", large weights: error " + std::to_string(res.mse) + ", plain search " + std::to_string(error));
    }
    printf("%s: large weights, error at most %.2f times that of a plain search\n", name, worst);
}

// a card that is too hot at first
static void test_temperature() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("test-fitq-" + std::to_string(std::random_device()()));
    const auto set = [&](const std::string & file, const std::string & text) {
        fs::create_directories(dir / "hwmon3");
        std::ofstream(dir / "new") << text << "\n";
        fs::rename(dir / "new", dir / "hwmon3" / file); // at once
    };
    check(!fitq_temperature(dir.string()).known(), "temperature: a sensor in an empty folder");
    fitq_temperature("").wait();
    set("temp1_label", "edge");
    set("temp1_input", "61000");
    fitq_temperature edge(dir.string());
    check(edge.known() && edge.read() == 61 && edge.limit() == 90, "temperature: one sensor");
    set("temp2_label", "junction");
    set("temp2_input", "97000");
    set("temp2_crit", "105000");
    set("temp3_label", "mem");
    set("temp3_input", "99000");
    fitq_temperature t(dir.string());
    check(t.read() == 97 && t.limit() == 85, "temperature: not the hottest spot");
    check(fitq_temperature(dir.string(), 70).limit() == 70, "temperature: another limit");
    fitq_temperature(dir.string(), 0).wait();
    std::thread cooler([&] {
        for (int x : { 90, 84, -1, 79, 76 }) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            set("temp2_input", x < 0 ? "" : std::to_string(x*1000));
        }
    });
    t.wait();
    const int then = t.read();
    cooler.join();
    check(then == 76 && t.paused() > 0.1 && t.paused() < 10.0, "temperature: went on at " + std::to_string(then) + " after " + std::to_string(t.paused()) + " s");
    const double before = t.paused();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    t.wait();
    check(t.paused() == before, "temperature: a pause without a reason");
    std::error_code ec;
    fs::remove_all(dir, ec);
}

int main() {
    std::mt19937 rng(7);
    ggml_backend_load_all();
    test_encoder();
    test_allocate();
    test_errors();
    test_spikes();
    test_temperature();
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_fitq")) {
            const matrix m = random_matrix(GGML_TYPE_FQ4, 96, 48, rng);
            ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
            std::vector<float> y;
            check(!product(backend.get(), m, std::vector<float>(96, 1.0f), false, y), std::string(ggml_backend_dev_name(dev)) + ": says that it knows FITQ types");
            printf("%s: no kernels for FITQ types\n", ggml_backend_dev_name(dev));
            continue;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        test_products(backend.get(), ggml_backend_dev_name(dev));
        test_feedback(backend.get(), ggml_backend_dev_name(dev));
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            test_large(backend.get(), ggml_backend_dev_name(dev));
            test_rows(backend.get(), ggml_backend_dev_name(dev));
        }
    }
    printf("%d ok, %d failed\n", n_ok, n_fail);
    return n_fail == 0 ? 0 : 1;
}
