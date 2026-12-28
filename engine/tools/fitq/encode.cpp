#include "encode.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "../../ggml/src/ggml-fitq.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

static constexpr int64_t NB = 16; // columns of a tile

// more at a time is not faster, and pauses would come later
static constexpr int64_t MAX_ROWS = 8192;

double fitq_code_error(int code) {
    static const double error[GGML_FITQ_N_CODES] = {
        0.57, 0.41, 0.29, 0.20, 0.145, 0.107, 0.0732, 0.0375, 0.0189, 0.0097, 0.0051, 0.0025, 0.0013, 0.0007, 0.0004,
    };
    return error[code];
}

// L*L^T of a positive block. No pivot can be smaller than the
// damping, only rounding could take it there
static void cholesky(const float * d, int64_t stride, double least, float (&res)[NB][NB]) {
    double l[NB][NB] = {};
    for (int i = 0; i < NB; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = d[i*stride + j];
            for (int k = 0; k < j; k++) {
                sum -= l[i][k]*l[j][k];
            }
            l[i][j]   = i == j ? std::sqrt(std::max(sum, least)) : sum/l[j][j];
            res[i][j] = (float) l[i][j];
        }
    }
}

std::vector<float> fitq_signs(int64_t n) {
    std::vector<float> res(n);
    uint64_t x = 0x9E3779B97F4A7C15ull*(uint64_t) n;
    for (float & s : res) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = (x >> 32) & 1 ? 1.0f : -1.0f;
    }
    return res;
}

// before: the signs come before the transform, else after it
static void mix(float * rows, int64_t n_rows, const std::vector<float> & signs, bool before) {
    const int64_t n    = signs.size();
    const float   norm = 1.0f/std::sqrt((float) FITQ_BLOCK);
    fitq_parallel(n_rows, [&](int64_t a, int64_t b) {
        for (int64_t r = a; r < b; r++) {
            float * row = rows + r*n;
            for (int64_t i = 0; i < n; i++) {
                row[i] *= before ? signs[i]*norm : norm;
            }
            for (int64_t i = 0; i < n; i += FITQ_BLOCK) {
                float * x = row + i;
                for (int64_t h = 1; h < FITQ_BLOCK; h *= 2) {
                    for (int64_t j = 0; j < FITQ_BLOCK; j += 2*h) {
                        for (int64_t k = j; k < j + h; k++) {
                            const float u = x[k];
                            const float v = x[k + h];
                            x[k]     = u + v;
                            x[k + h] = u - v;
                        }
                    }
                }
            }
            for (int64_t i = 0; !before && i < n; i++) {
                row[i] *= signs[i];
            }
        }
    });
}

void fitq_mix(float * rows, int64_t n_rows, const std::vector<float> & signs) {
    mix(rows, n_rows, signs, true);
}

void fitq_unmix(float * rows, int64_t n_rows, const std::vector<float> & signs) {
    mix(rows, n_rows, signs, false);
}

static void factorize(fitq_factor & res);

fitq_factor fitq_make_factor(const fitq_input & input, float damping, const std::vector<float> & signs) {
    const int64_t n = input.n;
    fitq_factor res;
    res.n = n;
    res.h.resize(n*n);
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        sum += input.sum[input.at(i, i)];
    }
    if (!std::isfinite(sum)) {
        throw std::runtime_error("the inputs of " + input.name + " are not finite");
    }
    const float mean = sum > 0.0 ? (float) (sum/n) : 1.0f;
    res.least = std::max(damping, 1e-6f)*mean;
    fitq_parallel(n, [&](int64_t r0, int64_t r1) {
        for (int64_t i = r0; i < r1; i++) {
            for (int64_t j = 0; j < n; j++) {
                res.h[i*n + j] = input.sum[i <= j ? input.at(i, j) : input.at(j, i)];
            }
        }
    });
    if (!signs.empty()) {
        // both sides. The matrix is symmetric, before and after
        fitq_mix(res.h.data(), n, signs);
        fitq_parallel(n/16, [&](int64_t a, int64_t b) {
            for (int64_t i = 16*a; i < 16*b; i++) {
                for (int64_t j = 0; j < i; j++) {
                    // each pair once, by the row with the higher number
                    std::swap(res.h[i*n + j], res.h[j*n + i]);
                }
            }
        });
        fitq_mix(res.h.data(), n, signs);
    }
    for (int64_t i = 0; i < n; i++) {
        float & d = res.h[i*n + i];
        d = d > 0.0f ? d + res.least : mean; // an input that is never used is on its own
        res.before += d;
    }
    factorize(res);
    return res;
}

// from the last block to the first
static void factorize(fitq_factor & res) {
    const int64_t n = res.n;
    std::vector<float> h = res.h;
    const int64_t n_blocks = n/NB;
    res.a.assign(n*n, 0.0f);
    res.d.resize(n*NB);
    res.cost.resize(n);
    res.after = 0.0;
    for (int64_t b = n_blocks - 1; b >= 0; b--) {
        const int64_t c0 = b*NB;
        for (int64_t c = c0; c < c0 + NB; c++) {
            h[c*n + c] = std::max(h[c*n + c], res.least);
        }
        double tr = 0.0;
        for (int k = 0; k < NB; k++) {
            for (int q = 0; q < NB; q++) {
                res.d[(c0 + k)*NB + q] = h[(c0 + std::max(k, q))*n + c0 + std::min(k, q)];
            }
            res.cost[c0 + k] = h[(c0 + k)*n + c0 + k];
            tr += res.cost[c0 + k];
        }
        res.after  += tr;
        if (c0 == 0) {
            break;
        }
        // The rows of h for these columns, h[c0 + k][i] with i < c0,
        // become y = L^-1*h, and A gets L^-T*y. An inverse of L*L^T
        // would lose too much if the columns are almost the same
        float l[NB][NB] = {};
        cholesky(&h[c0*n + c0], n, res.least, l);
        const auto solve = [&](float * dst, const std::vector<float> & from, int k, int q0, int q1, bool lower) {
            for (int q = q0; q < q1; q++) {
                const float   f   = lower ? l[k][q] : l[q][k];
                const float * src = &from[(c0 + q)*n];
                for (int64_t i = 0; i < c0; i++) {
                    dst[i] -= f*src[i];
                }
            }
            const float f = 1.0f/l[k][k];
            for (int64_t i = 0; i < c0; i++) {
                dst[i] *= f;
            }
        };
        for (int k = 0; k < NB; k++) {
            solve(&h[(c0 + k)*n], h, k, 0, k, true);
        }
        for (int k = NB - 1; k >= 0; k--) {
            std::copy_n(&h[(c0 + k)*n], c0, &res.a[(c0 + k)*n]);
            solve(&res.a[(c0 + k)*n], res.a, k, k + 1, NB, false);
        }
        // the lower triangle of what is left
        const auto update = [&](int64_t i) {
            float * dst = &h[i*n];
            float   f[NB];
            const float * src[NB];
            for (int k = 0; k < NB; k++) {
                src[k] = &h[(c0 + k)*n];
                f[k]   = src[k][i];
            }
            for (int k = 0; k < NB; k += 4) {
                const float * x0 = src[k];
                const float * x1 = src[k + 1];
                const float * x2 = src[k + 2];
                const float * x3 = src[k + 3];
                for (int64_t j = 0; j <= i; j++) {
                    dst[j] -= f[k]*x0[j] + f[k + 1]*x1[j] + f[k + 2]*x2[j] + f[k + 3]*x3[j];
                }
            }
        };
        if (c0 < 512) {
            for (int64_t i = 0; i < c0; i++) {
                update(i);
            }
        } else {
            // rows get longer: pairs of a short and a long one
            fitq_parallel(c0/2, [&](int64_t r0, int64_t r1) {
                for (int64_t i = r0; i < r1; i++) {
                    update(i);
                    update(c0 - 1 - i);
                }
            });
        }
    }
}

// Mixing stays within FITQ_BLOCK columns. What the later columns
// explain is the same for both, so only these blocks change
std::vector<float> fitq_mixed_cost(const fitq_factor & factor) {
    const int64_t n  = factor.n;
    const int64_t nb = FITQ_BLOCK;
    if (n%nb != 0) {
        return {};
    }
    const std::vector<float> signs = fitq_signs(n);
    std::vector<float> cost;
    for (int64_t c0 = 0; c0 < n; c0 += nb) {
        // the block without what later ones explain: A*D*A^T
        fitq_factor f;
        f.n     = nb;
        f.least = factor.least;
        f.h.assign(nb*nb, 0.0f);
        const auto a = [&](int64_t i, int64_t j) { // row i, column j of A
            return i/NB == j/NB ? (i == j ? 1.0f : 0.0f) : i < j ? factor.a[(c0 + j)*n + c0 + i] : 0.0f;
        };
        for (int64_t p = 0; p < nb; p += NB) {
            for (int64_t i = 0; i < p + NB; i++) {
                float ad[NB] = {};
                for (int k = 0; k < NB; k++) {
                    for (int q = 0; q < NB; q++) {
                        ad[q] += a(i, p + k)*factor.d[(c0 + p + k)*NB + q];
                    }
                }
                for (int64_t j = 0; j < p + NB; j++) {
                    for (int q = 0; q < NB; q++) {
                        f.h[i*nb + j] += ad[q]*a(j, p + q);
                    }
                }
            }
        }
        const std::vector<float> s(signs.begin() + c0, signs.begin() + c0 + nb);
        for (int pass = 0; pass < 2; pass++) {
            fitq_mix(f.h.data(), nb, s);
            for (int64_t i = 0; i < nb; i++) {
                for (int64_t j = 0; j < i; j++) {
                    std::swap(f.h[i*nb + j], f.h[j*nb + i]);
                }
            }
        }
        factorize(f);
        cost.insert(cost.end(), f.cost.begin(), f.cost.end());
    }
    return cost;
}

// CPU versions of the operations of ggml-cuda/fitq-encode.cu
static void encode_on_cpu(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(userdata);
    const int              code = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    const int              keep = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const ggml_fitq_code * c    = &ggml_fitq_codes[code];
    const float *          x    = (const float *) dst->src[0]->data;
    const float *          cost = dst->src[1] ? (const float *) dst->src[1]->data : nullptr;
    for (int64_t t = ith; t < ggml_nrows(dst); t += nth) {
        ggml_fitq_encode(c, x + 256*t, 256, keep, cost, (uint32_t *) dst->data + c->words*t);
    }
}
static void decode_on_cpu(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(userdata);
    const ggml_fitq_code * c = &ggml_fitq_codes[dst->op_params[GGML_INTERNAL_OP_PARAMS]];
    const uint32_t *       w = (const uint32_t *) dst->src[0]->data;
    for (int64_t t = ith; t < ggml_nrows(dst); t += nth) {
        uint8_t q[256];
        float * y = (float *) dst->data + 256*t;
        ggml_fitq_decode(c, w + c->words*t, 256, q);
        for (int i = 0; i < 256; i++) {
            y[i] = ((float) q[i] - c->centre)*c->unit;
        }
    }
}

// a device knows them by their name
static ggml_tensor * op_encode(ggml_context * ctx, ggml_tensor * x, ggml_tensor * cost, int code, int n_keep, bool cpu) {
    ggml_tensor * args[2] = { x, cost };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_fitq_codes[code].words, x->ne[1], 1, 1, args, cost ? 2 : 1, cpu ? encode_on_cpu : nullptr, GGML_N_TASKS_MAX,
        cpu ? nullptr : const_cast<char *>("ggml_internal_fitq_encode"));
    res->op_params[GGML_INTERNAL_OP_PARAMS]     = code;
    res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = n_keep;
    return res;
}
static ggml_tensor * op_decode(ggml_context * ctx, ggml_tensor * w, int code, bool cpu) {
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, 256, w->ne[1], 1, 1, &w, 1, cpu ? decode_on_cpu : nullptr, GGML_N_TASKS_MAX,
        cpu ? nullptr : const_cast<char *>("ggml_internal_fitq_decode"));
    res->op_params[GGML_INTERNAL_OP_PARAMS] = code;
    return res;
}

bool fitq_can_encode(ggml_backend_dev_t dev) {
    ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 16);
    return ggml_backend_dev_supports_op(dev, op_encode(ctx.get(), x, nullptr, 0, 256, false));
}

// a graph of a few operations, its tensors stay in one buffer
class small_graph {
public:
    explicit small_graph(ggml_backend_t backend) : backend(backend) {
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    }
    ggml_context * begin() {
        ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx.reset(ggml_init(ip));
        gf = ggml_new_graph(ctx.get());
        return ctx.get();
    }
    void run(std::initializer_list<ggml_tensor *> results) {
        for (ggml_tensor * t : results) {
            ggml_build_forward_expand(gf, t);
        }
        if (!ggml_gallocr_alloc_graph(alloc.get(), gf) || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("cannot compute a step of the encoder");
        }
    }
private:
    ggml_backend_t       backend;
    ggml_gallocr_ptr     alloc;
    ggml_context_ptr     ctx;
    ggml_cgraph *        gf = nullptr;
};

// how much larger than its RMS the scale of a row should be:
// large weights in columns that matter need a place among the
// values
static float row_stretch(const float * x, int64_t n, const std::vector<float> & cost, double sum, const ggml_fitq_code & c, double error, double * expected = nullptr) {
    const float limit = std::max(c.centre, (float) (c.sc*c.max_c + c.delta*((1 << c.f_bits) - 1)) - c.centre)*c.unit;
    std::vector<std::pair<float, float>> large;
    for (int64_t i = 0; i < n; i++) {
        const float v = std::fabs(x[i]);
        if (v > limit) {
            large.emplace_back(v, cost[i]);
        }
    }
    float  best       = 1.0f;
    double best_total = 0.0;
    for (float f = 1.0f; f < 4.0f && !large.empty(); f *= 1.04f) {
        double total = error*f*sum; // measured: grows with f, not f*f
        for (const auto & [v, d] : large) {
            const double over = std::max(0.0f, v - f*limit);
            total += d*over*over;
        }
        if (f == 1.0f || total < best_total) {
            best_total = total;
            best       = f;
        }
    }
    if (expected) {
        *expected = large.empty() ? error*sum : best_total;
    }
    return best;
}

double fitq_expected_error(const float * w, int64_t n_rows, const std::vector<float> & cost, int code) {
    const int64_t n   = cost.size();
    const double  sum = std::accumulate(cost.begin(), cost.end(), 0.0);
    std::vector<double> error(n_rows);
    fitq_parallel(n_rows, [&](int64_t a, int64_t b) {
        std::vector<float> x(n);
        for (int64_t r = a; r < b; r++) {
            double s2 = 0.0;
            for (int64_t i = 0; i < n; i++) {
                s2 += (double) w[r*n + i]*w[r*n + i];
            }
            s2 /= n;
            const float f = s2 > 0.0 ? (float) (1.0/std::sqrt(s2)) : 0.0f;
            for (int64_t i = 0; i < n; i++) {
                x[i] = w[r*n + i]*f;
            }
            double e = 0.0;
            row_stretch(x.data(), n, cost, sum, ggml_fitq_codes[code], fitq_code_error(code), &e);
            error[r] = s2*e;
        }
    });
    return std::accumulate(error.begin(), error.end(), 0.0);
}

bool fitq_encode(ggml_backend_t backend, const fitq_factor & factor, const float * w, int64_t n_rows, const fitq_encode_params & params, fitq_encoded & res) {
    const int64_t          n   = factor.n;
    const ggml_fitq_code & c   = ggml_fitq_codes[params.code];
    const bool             cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    GGML_ASSERT(n%32 == 0 && n_rows%16 == 0);
    res.code   = params.code;
    res.n_cols = n;
    res.n_rows = n_rows;
    res.words.assign(n_rows/16*(n/16)*c.words, 0);
    res.scale.resize(n_rows);
    res.error = res.energy = 0.0;

    // rows at a time: w, the targets, the values and a product
    const int64_t n_fixed = 2*n*n*(int64_t) sizeof(float);
    const int64_t n_chunk = std::min(n_rows, std::max<int64_t>(2048, std::min(MAX_ROWS, (params.n_bytes - n_fixed)/(5*n*(int64_t) sizeof(float))/16*16)));

    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * t_h = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
    ggml_tensor * t_a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
    ggml_tensor * t_w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n_chunk);
    ggml_tensor * t_t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n_chunk);
    ggml_tensor * t_q = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n_chunk);
    ggml_tensor * t_c = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        return false;
    }
    ggml_backend_tensor_set(t_h, factor.h.data(), 0, ggml_nbytes(t_h));
    ggml_backend_tensor_set(t_a, factor.a.data(), 0, ggml_nbytes(t_a));

    // without feedback the errors cost what the moments say
    std::vector<float> cost = factor.cost;
    for (int64_t i = 0; !params.feedback && i < n; i++) {
        cost[i] = factor.h[i*n + i];
    }
    const double cost_sum = std::accumulate(cost.begin(), cost.end(), 0.0);
    std::vector<float> weight(n);
    for (int64_t i = 0; i < n; i += NB) {
        const float sum = std::accumulate(cost.begin() + i, cost.begin() + i + NB, 0.0f);
        for (int64_t k = i; k < i + NB; k++) {
            weight[k] = params.weigh ? cost[k]*NB/sum : 1.0f;
        }
    }
    ggml_backend_tensor_set(t_c, weight.data(), 0, ggml_nbytes(t_c));

    small_graph g(backend);
    std::vector<float>    in(n*n_chunk);
    std::vector<uint32_t> words;
    double e2 = 0.0;
    double w2 = 0.0;
    for (int64_t r0 = 0; r0 < n_rows; r0 += n_chunk) {
        const int64_t n_r = std::min(n_chunk, n_rows - r0);
        // in units of the mean size of a row
        fitq_parallel(n_r, [&](int64_t a, int64_t b) {
            for (int64_t r = a; r < b; r++) {
                const float * src = w + (r0 + r)*n;
                double sum = 0.0;
                for (int64_t i = 0; i < n; i++) {
                    sum += (double) src[i]*src[i];
                }
                float s = (float) std::sqrt(sum/n);
                float f = s > 0.0f ? 1.0f/s : 0.0f;
                for (int64_t i = 0; i < n; i++) {
                    in[r*n + i] = src[i]*f;
                }
                const float more = params.weigh ? row_stretch(&in[r*n], n, cost, cost_sum, c, fitq_code_error(params.code)) : 1.0f;
                for (int64_t i = 0; more > 1.0f && i < n; i++) {
                    in[r*n + i] /= more;
                }
                res.scale[r0 + r] = s*more;
            }
        });
        ggml_backend_tensor_set(t_w, in.data(), 0, n*n_r*sizeof(float));
        ggml_backend_tensor_set(t_t, in.data(), 0, n*n_r*sizeof(float));

        const size_t nb = n*sizeof(float);
        for (int64_t k = 0; k < n/16; k++) {
            ggml_context * cg = g.begin();
            const auto block = [&](ggml_tensor * t, int64_t from, int64_t len) {
                return ggml_view_2d(cg, t, len, n_r, nb, from*sizeof(float));
            };
            ggml_tensor * x = ggml_reshape_2d(cg, ggml_cont(cg, block(t_t, 16*k, 16)), 256, n_r/16);
            ggml_tensor * u = op_encode(cg, x, ggml_view_1d(cg, t_c, 16, 16*k*sizeof(float)), params.code, params.n_keep, cpu);
            ggml_set_output(u);
            ggml_tensor * q = ggml_reshape_2d(cg, op_decode(cg, u, params.code, cpu), 16, n_r);
            ggml_tensor * keep = ggml_cpy(cg, q, block(t_q, 16*k, 16));
            const int64_t rest = n - 16*(k + 1);
            if (params.feedback && rest > 0) {
                ggml_tensor * e = ggml_sub(cg, ggml_cont(cg, block(t_w, 16*k, 16)), q);
                ggml_tensor * a = ggml_view_2d(cg, t_a, 16, rest, nb, 16*(k + 1)*nb + 16*k*sizeof(float));
                ggml_tensor * p = ggml_mul_mat(cg, a, e);
                g.run({ keep, ggml_add_inplace(cg, block(t_t, 16*(k + 1), rest), p) });
            } else {
                g.run({ keep });
            }
            words.resize(n_r/16*c.words);
            ggml_backend_tensor_get(u, words.data(), 0, words.size()*sizeof(uint32_t));
            for (int64_t s = 0; s < n_r/16; s++) {
                memcpy(&res.words[((r0/16 + s)*(n/16) + k)*c.words], &words[s*c.words], c.words*sizeof(uint32_t));
            }
            if (params.pause) {
                params.pause();
            }
        }

        // the best scale for the products, and what stays wrong
        for (int64_t r1 = 0; r1 < n_r; r1 += 1024) {
            const int64_t n_1 = std::min<int64_t>(1024, n_r - r1);
            ggml_context * cg = g.begin();
            ggml_tensor * v_w = ggml_view_2d(cg, t_w, n, n_1, nb, r1*nb);
            ggml_tensor * v_q = ggml_view_2d(cg, t_q, n, n_1, nb, r1*nb);
            ggml_tensor * hq  = ggml_mul_mat(cg, t_h, v_q);
            ggml_tensor * hw  = ggml_mul_mat(cg, t_h, v_w);
            const auto sum = [&](ggml_tensor * x, ggml_tensor * y) { return ggml_sum_rows(cg, ggml_mul(cg, x, y)); };
            enum { QHQ, QHW, WHW, QQ, QW, WW, N_SUMS };
            ggml_tensor * t[N_SUMS] = { sum(hq, v_q), sum(hq, v_w), sum(hw, v_w), sum(v_q, v_q), sum(v_q, v_w), sum(v_w, v_w) };
            for (ggml_tensor * x : t) {
                ggml_set_output(x);
            }
            g.run({ t[QHQ], t[QHW], t[WHW], t[QQ], t[QW], t[WW] });
            if (params.pause) {
                params.pause();
            }
            std::vector<float> v[N_SUMS];
            for (int i = 0; i < N_SUMS; i++) {
                v[i].resize(n_1);
                ggml_backend_tensor_get(t[i], v[i].data(), 0, n_1*sizeof(float));
            }
            for (int64_t r = 0; r < n_1; r++) {
                float &      scale = res.scale[r0 + r1 + r];
                const double s2    = (double) scale*scale;
                const double f     = v[QHQ][r] > 0.0f ? std::min(1.25, std::max(0.8, (double) v[QHW][r]/v[QHQ][r])) : 1.0;
                scale = (float) (scale*f);
                res.error  += s2*(v[WHW][r] - 2.0*f*v[QHW][r] + f*f*v[QHQ][r]);
                res.energy += s2*v[WHW][r];
                e2 += s2*(v[WW][r] - 2.0*f*v[QW][r] + f*f*v[QQ][r]);
                w2 += s2*v[WW][r];
            }
        }
    }
    res.mse = w2 > 0.0 ? e2/w2 : 0.0;
    return true;
}

void fitq_add_errors(const fitq_factor & factor, float * w, int64_t n_rows, double error, uint32_t seed) {
    const int64_t n    = factor.n;
    const int64_t step = 64; // rows at a time
    fitq_parallel((n_rows + step - 1)/step, [&](int64_t a, int64_t b) {
        std::vector<float> e(step*n);
        for (int64_t g = a; g < b; g++) {
            const int64_t r0 = g*step;
            const int64_t m  = std::min(step, n_rows - r0);
            std::mt19937 rng(seed + (uint32_t) g);
            std::normal_distribution<float> normal;
            for (int64_t r = 0; r < m; r++) {
                const float * x = w + (r0 + r)*n;
                double sum = 0.0;
                for (int64_t i = 0; i < n; i++) {
                    sum += (double) x[i]*x[i];
                }
                const float size = (float) std::sqrt(error*sum/n);
                for (int64_t i = 0; i < n; i++) {
                    e[r*n + i] = size*normal(rng);
                }
            }
            // e*A = the random numbers, block by block
            for (int64_t c = NB; c < n; c++) {
                const float * f  = &factor.a[c*n];
                const int64_t c0 = c/NB*NB;
                for (int64_t r = 0; r < m; r++) {
                    float * x = &e[r*n];
                    float part[4*NB] = {};
                    int64_t i = 0;
                    for (; i + 4*NB <= c0; i += 4*NB) {
                        for (int k = 0; k < 4*NB; k++) {
                            part[k] += f[i + k]*x[i + k];
                        }
                    }
                    for (; i < c0; i++) {
                        part[0] += f[i]*x[i];
                    }
                    x[c] -= std::accumulate(part, part + 4*NB, 0.0f);
                }
            }
            for (int64_t i = 0; i < m*n; i++) {
                w[r0*n + i] -= e[i];
            }
        }
    });
}

bool fitq_product_error(ggml_backend_t backend, const fitq_factor & factor, const float * w, const float * q, int64_t n_rows, double & res) {
    const int64_t n       = factor.n;
    const int64_t n_chunk = std::min<int64_t>(n_rows, 2048);
    ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * t_h = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
    ggml_tensor * t_x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n_chunk);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        return false;
    }
    ggml_backend_tensor_set(t_h, factor.h.data(), 0, ggml_nbytes(t_h));
    small_graph g(backend);
    double sum[2] = {};
    std::vector<float> e(n*n_chunk);
    std::vector<float> rows(n_chunk);
    for (int64_t r0 = 0; r0 < n_rows; r0 += n_chunk) {
        const int64_t n_r = std::min(n_chunk, n_rows - r0);
        for (int pass = 0; pass < 2; pass++) {
            const float * a = w + r0*n;
            const float * c = q + r0*n;
            fitq_parallel(n_r*n, [&](int64_t i0, int64_t i1) {
                for (int64_t i = i0; i < i1; i++) {
                    e[i] = pass ? a[i] : a[i] - c[i];
                }
            });
            ggml_backend_tensor_set(t_x, e.data(), 0, n*n_r*sizeof(float));
            ggml_context * cg = g.begin();
            ggml_tensor *  v  = ggml_view_2d(cg, t_x, n, n_r, t_x->nb[1], 0);
            ggml_tensor *  y  = ggml_sum_rows(cg, ggml_mul(cg, ggml_mul_mat(cg, t_h, v), v));
            ggml_set_output(y);
            g.run({ y });
            ggml_backend_tensor_get(y, rows.data(), 0, n_r*sizeof(float));
            for (int64_t r = 0; r < n_r; r++) {
                sum[pass] += rows[r];
            }
        }
    }
    res = sum[1] > 0.0 ? sum[0]/sum[1] : 0.0;
    return true;
}

void fitq_decode(const fitq_encoded & m, std::vector<float> & w) {
    w.resize(m.n_cols*m.n_rows);
    const ggml_type type = (ggml_type) (GGML_TYPE_FQ0P5 + m.code);
    const size_t    size = ggml_row_size(type, m.n_cols)*16;
    fitq_parallel(m.n_rows/16, [&](int64_t a, int64_t b) {
        ggml_fitq_to_float(type, (const char *) m.words.data() + a*size, m.scale.data() + 16*a, 16*(b - a), m.n_cols, w.data() + 16*a*m.n_cols);
    });
}
