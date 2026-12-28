// paged sparse attention against the regular path

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

static int n_ok   = 0;
static int n_fail = 0;

static void check(bool ok, const char * what, const std::string & name) {
    (ok ? n_ok : n_fail)++;
    if (!ok) {
        printf("FAIL %s: %s\n", name.c_str(), what);
    }
}

// see kv_select_size in ggml-cuda/kv-paging.cu
static int64_t select_size(int64_t n_kv, int64_t n_tokens, int64_t n_top, int64_t chunk) {
    return GGML_PAD(n_top*n_tokens*4, 256) + GGML_PAD(chunk*n_kv*4, 256) + (n_kv > 12288 ? GGML_PAD(chunk*528, 256) + chunk*16384*4 : 0);
}

struct params {
    int64_t n_kv;
    int64_t n_tokens;
    int64_t chunk;   // tokens that select scores at a time
    int     n_seqs;
    float   used;    // share of the cells that hold a token
    bool    ties;    // many keys are equal
    bool    gather;  // load only the picked rows
    int64_t first = 0; // the cells before this one belong to other chats
    bool    near  = false; // picks may differ where scores tie within rounding (gemm)
};

static void run(ggml_backend_t backend, const params & p) {
    const int64_t n_embd = 256, n_head = 16, dim = 128, heads = 4;
    const int64_t n_kv = p.n_kv, n_tokens = p.n_tokens, n_top_ref = std::min<int64_t>(2048, n_kv);
    const int64_t first = p.first, n_rng = n_kv - first, n_top = std::min<int64_t>(2048, n_rng); // the paged path gets the cells from first on
    const std::string name = "n_kv=" + std::to_string(n_kv) + " n_tokens=" + std::to_string(n_tokens) + " chunk=" + std::to_string(p.chunk) + " n_seqs=" + std::to_string(p.n_seqs) +
        " used=" + std::to_string(p.used).substr(0, 4) + (p.ties ? " ties" : "") + (p.gather ? " gather" : " all rows") + (first ? " first=" + std::to_string(first) : "");

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), 2*n_kv*n_embd*sizeof(ggml_fp16_t)));
    ggml_fp16_t * host_k = (ggml_fp16_t *) ggml_backend_buffer_get_base(host.get());
    ggml_fp16_t * host_v = host_k + n_kv*n_embd;

    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_ptr(ggml_init(ip));
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, 1, n_head, n_tokens);
    ggml_tensor * k0   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_embd, 1, n_kv); // the cache on the device
    ggml_tensor * v0   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_embd, 1, n_kv);
    ggml_tensor * kc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens); // the rows of the new tokens
    ggml_tensor * vc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * cell = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_tensor * iq   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, n_tokens);
    ggml_tensor * ik   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, 1, n_kv);
    ggml_tensor * iw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads, n_tokens);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_tensor * mask8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 8);
    ggml_tensor * visible = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rng + n_rng/32*p.n_seqs + 2*n_tokens); // positions, cells of each sequence, tokens
    
    // regular path
    const float scale = 1.0f/sqrtf(n_embd);
    ggml_tensor * k1 = ggml_set_rows(ctx, ggml_reshape_2d(ctx, k0, n_embd, n_kv), kc, cell);
    ggml_tensor * v1 = ggml_set_rows(ctx, ggml_reshape_2d(ctx, v0, n_embd, n_kv), vc, cell);
    // at least 8 tokens, fewer use another kernel
    ggml_tensor * iq8 = iq;
    ggml_tensor * iw8 = iw;
    ggml_tensor * m8  = mask;
    if (n_tokens < 8) {
        iq8 = ggml_concat(ctx, iq, ggml_repeat_4d(ctx, ggml_view_3d(ctx, iq, dim, heads, 1, iq->nb[1], iq->nb[2], 0), dim, heads, 8 - n_tokens, 1), 2);
        iw8 = ggml_concat(ctx, iw, ggml_repeat_4d(ctx, ggml_view_2d(ctx, iw, heads, 1, iw->nb[1], 0), heads, 8 - n_tokens, 1, 1), 1);
        m8  = mask8;
    }
    ggml_tensor * scores = ggml_lightning_indexer(ctx, iq8, ik, iw8, m8);
    if (n_tokens < 8) {
        scores = ggml_cont(ctx, ggml_view_2d(ctx, scores, n_kv, n_tokens, scores->nb[1], 0));
    }
    ggml_set_output(scores);
    ggml_tensor * top    = ggml_top_k(ctx, scores, n_top_ref);
    ggml_tensor * tmask  = ggml_top_k_mask(ctx, mask, top, nullptr, nullptr, nullptr);
    ggml_tensor * ref    = ggml_flash_attn_ext(ctx, ggml_cont(ctx, ggml_permute(ctx, q, 0, 3, 2, 1)), ggml_reshape_3d(ctx, k1, n_embd, n_kv, 1), ggml_reshape_3d(ctx, v1, n_embd, n_kv, 1), tmask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(ref, GGML_PREC_F32);

    // paged path
    const int64_t rows_params[3] = { (intptr_t) host_k, (intptr_t) host_v, n_embd*(int64_t) sizeof(ggml_fp16_t) };
    ggml_tensor * a_store[] = { kc, vc, cell };
    ggml_tensor * stored = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, a_store, 3, nullptr, 1, const_cast<char *>("ggml_internal_kv_store"));
    memcpy(&stored->op_params[GGML_INTERNAL_OP_PARAMS], rows_params, sizeof(rows_params));
    const int64_t chunk = std::min(p.chunk, n_tokens);
    const int64_t size  = select_size(n_rng, n_tokens, n_top, chunk);
    ggml_tensor * a_select[] = { iq, ggml_view_3d(ctx, ik, dim, 1, n_rng, ik->nb[1], ik->nb[2], first*ik->nb[2]), iw, visible };
    ggml_tensor * select = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, (size + n_top*4 - 1)/(n_top*4), 1, 1, a_select, 4, nullptr, 1, const_cast<char *>("ggml_internal_kv_select"));
    select->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) chunk;
    select->op_params[GGML_INTERNAL_OP_PARAMS + 1] = p.gather ? (int32_t) first : 0; // else the lists point into the copy of the range
    ggml_tensor * picks = ggml_view_2d(ctx, select, n_top, n_tokens, select->nb[1], 0);
    ggml_tensor * pmask = ggml_custom_4d(ctx, GGML_TYPE_F16, n_top, 1, 1, n_tokens, &picks, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_mask"));
    ggml_tensor * a_load[] = { stored, picks };
    const int64_t n_rows = p.gather ? n_top*n_tokens : n_rng + 512; // all the rows: with room for more
    const int64_t load_params[3] = { rows_params[0] + (p.gather ? 0 : first*rows_params[2]), rows_params[1] + (p.gather ? 0 : first*rows_params[2]), rows_params[2] };
    ggml_tensor * rows = ggml_custom_4d(ctx, GGML_TYPE_F16, n_embd, n_rows, 2, 1, a_load, p.gather ? 2 : 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_load"));
    memcpy(&rows->op_params[GGML_INTERNAL_OP_PARAMS], load_params, sizeof(load_params));
    memcpy(&rows->op_params[GGML_INTERNAL_OP_PARAMS + 6], &n_rng, sizeof(n_rng));
    const size_t nb = rows->nb[1];
    ggml_tensor * out;
    if (p.gather) {
        out = ggml_flash_attn_ext(ctx, q, ggml_view_4d(ctx, rows, n_embd, n_top, 1, n_tokens, nb, nb*n_top, nb*n_top, 0), ggml_view_4d(ctx, rows, n_embd, n_top, 1, n_tokens, nb, nb*n_top, nb*n_top, rows->nb[2]), pmask, scale, 0.0f, 0.0f);
    } else {
        out = ggml_flash_attn_ext_rows(ctx, q, ggml_view_4d(ctx, rows, n_embd, n_rng, 1, 1, nb, nb*n_rng, nb*n_rng, 0), ggml_view_4d(ctx, rows, n_embd, n_rng, 1, 1, nb, nb*n_rng, nb*n_rng, rows->nb[2]), pmask, picks, scale, 0.0f, 0.0f);
    }
    ggml_prec_set_acc(out, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (ggml_tensor * t : { k1, v1, ref, stored, out }) {
        ggml_build_forward_expand(gf, t);
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            check(false, (std::string("not supported: ") + ggml_op_desc(ggml_graph_node(gf, i))).c_str(), name);
            return;
        }
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buf) {
        check(false, "out of memory", name);
        return;
    }

    // random cells for one or two sequences
    std::mt19937 rng((uint32_t) (n_kv*31 + n_tokens*7 + p.n_seqs));
    std::normal_distribution<float> normal;
    std::vector<int32_t>  d_pos(n_kv, -1), d_toks(2*n_tokens);
    std::vector<uint32_t> d_bits(n_kv/32*p.n_seqs, 0);
    std::vector<int32_t>  next(p.n_seqs, 0);
    for (int64_t i = 0; i < n_kv; ++i) {
        if (i < first || std::uniform_real_distribution<float>()(rng) >= p.used) {
            continue;
        }
        const int s = rng() % p.n_seqs;
        d_pos[i] = next[s]++;
        d_bits[s*(n_kv/32) + i/32] |= 1u << (i%32);
        if (rng() % 8 == 0) {
            d_bits[(s + 1) % p.n_seqs*(n_kv/32) + i/32] |= 1u << (i%32);
        }
    }
    std::vector<ggml_fp16_t> d_mask(n_kv*n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int s = t % p.n_seqs;
        d_toks[2*t + 0] = std::max<int32_t>(0, next[s] - 1 - (int32_t) (rng() % std::max<int64_t>(1, n_tokens)));
        d_toks[2*t + 1] = s;
        for (int64_t i = 0; i < n_kv; ++i) {
            const bool seen = ((d_bits[s*(n_kv/32) + i/32] >> (i%32)) & 1) && d_pos[i] <= d_toks[2*t];
            d_mask[t*n_kv + i] = ggml_fp32_to_fp16(seen ? 0.0f : -INFINITY);
        }
    }
    auto fill = [&](ggml_tensor * t, float s) {
        std::vector<float> f(ggml_nelements(t));
        for (float & x : f) {
            x = s*normal(rng);
        }
        if (t == ik && p.ties) { // a few different keys
            for (int64_t i = 0; i < n_kv; ++i) {
                std::copy_n(f.begin() + (i*7919 % 13)*dim, dim, f.begin() + i*dim);
            }
        }
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(f.size());
            ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
            ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
            if (t == k0 || t == v0) {
                memcpy(t == k0 ? host_k : host_v, h.data(), ggml_nbytes(t));
            }
        } else {
            ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        }
    };
    for (ggml_tensor * t : { q, k0, v0, kc, vc, iq, ik, iw }) {
        fill(t, 1.0f);
    }
    std::vector<int64_t> d_cell(n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        d_cell[t] = (t*37 + 5) % n_kv; // distinct: 37 is coprime with n_kv
    }
    ggml_backend_tensor_set(cell, d_cell.data(), 0, ggml_nbytes(cell));
    ggml_backend_tensor_set(mask, d_mask.data(), 0, ggml_nbytes(mask));
    for (int64_t t = 0; t < 8; ++t) {
        ggml_backend_tensor_set(mask8, d_mask.data() + (t < n_tokens ? t : 0)*n_kv, t*mask8->nb[1], mask8->nb[1]);
    }
    ggml_backend_tensor_set(visible, d_pos.data() + first, 0, n_rng*4);
    for (int s = 0; s < p.n_seqs; ++s) {
        ggml_backend_tensor_set(visible, d_bits.data() + s*(n_kv/32) + first/32, (n_rng + s*(n_rng/32))*4, n_rng/8);
    }
    ggml_backend_tensor_set(visible, d_toks.data(), (n_rng + p.n_seqs*(n_rng/32))*4, d_toks.size()*4);

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        check(false, "compute failed", name);
        return;
    }

    // the stored rows match set_rows
    std::vector<ggml_fp16_t> dk(n_kv*n_embd), dv(n_kv*n_embd);
    ggml_backend_tensor_get(k0, dk.data(), 0, ggml_nbytes(k0));
    ggml_backend_tensor_get(v0, dv.data(), 0, ggml_nbytes(v0));
    check(memcmp(dk.data(), host_k, ggml_nbytes(k0)) == 0 && memcmp(dv.data(), host_v, ggml_nbytes(v0)) == 0, "stored rows differ", name);

    // the same cells in cell order, then -1
    std::vector<int32_t> d_top(n_top_ref*n_tokens), d_picks(n_top*n_tokens);
    ggml_backend_tensor_get(top,   d_top.data(),   0, ggml_nbytes(top));
    ggml_backend_tensor_get(picks, d_picks.data(), 0, d_picks.size()*sizeof(int32_t));
    for (int32_t & c : d_picks) {
        c += c >= 0 && !p.gather ? (int32_t) first : 0;
    }
    std::vector<float> d_scores;
    if (p.near) {
        d_scores.resize(ggml_nelements(scores));
        ggml_backend_tensor_get(scores, d_scores.data(), 0, ggml_nbytes(scores));
    }
    bool same = true;
    for (int64_t t = 0; t < n_tokens && same; ++t) {
        std::vector<int32_t> want;
        for (int64_t i = 0; i < n_top_ref; ++i) {
            const int32_t c = d_top[t*n_top_ref + i];
            if (ggml_fp16_to_fp32(d_mask[t*n_kv + c]) == 0.0f) {
                want.push_back(c);
            }
        }
        std::sort(want.begin(), want.end());
        std::vector<int32_t> got(d_picks.begin() + t*n_top, d_picks.begin() + (t + 1)*n_top);
        if (n_top == n_rng) { // the hidden cells are -1 in their place
            got.erase(std::remove(got.begin(), got.end(), -1), got.end());
        } else {
            want.resize(n_top, -1);
        }
        same = want == got;
        if (!same && p.near) {
            // a differing pick must tie the last kept score
            std::vector<int32_t> a, b, diff;
            std::copy_if(want.begin(), want.end(), std::back_inserter(a), [](int32_t c) { return c >= 0; });
            std::copy_if(got.begin(),  got.end(),  std::back_inserter(b), [](int32_t c) { return c >= 0; });
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(diff));
            const float * row = d_scores.data() + t*n_kv;
            float cut = INFINITY;
            for (int32_t c : a) {
                cut = std::min(cut, row[c]);
            }
            same = std::all_of(diff.begin(), diff.end(), [&](int32_t c) { return fabsf(row[c] - cut) <= 1e-5f*std::max(fabsf(cut), 1.0f); });
        }
    }
    check(same, "picks differ", name);

    // both attentions against the exact one, for the first tokens
    std::vector<float> a(ggml_nelements(ref)), b(ggml_nelements(out)), d_q(ggml_nelements(q));
    ggml_backend_tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
    ggml_backend_tensor_get(out, b.data(), 0, ggml_nbytes(out));
    ggml_backend_tensor_get(q, d_q.data(), 0, ggml_nbytes(q));
    double err_a = 0, err_b = 0, sum = 0, diff = 0, sum_a = 0;
    for (int64_t t = 0; t < std::min<int64_t>(n_tokens, 4); ++t) {
        for (int64_t h = 0; h < n_head; ++h) {
            const float * qh = d_q.data() + (t*n_head + h)*n_embd;
            std::vector<double> w, res(n_embd, 0.0);
            std::vector<int32_t> cells;
            double w_max = -INFINITY, w_sum = 0;
            for (int64_t i = 0; i < n_top; ++i) {
                const int32_t c = d_picks[t*n_top + i];
                if (c < 0) {
                    continue;
                }
                double s = 0;
                for (int64_t e = 0; e < n_embd; ++e) {
                    s += (double) qh[e]*ggml_fp16_to_fp32(dk[c*n_embd + e]);
                }
                w.push_back(s*scale);
                cells.push_back(c);
                w_max = std::max(w_max, w.back());
            }
            for (double & x : w) {
                x = exp(x - w_max);
                w_sum += x;
            }
            for (size_t i = 0; i < w.size(); ++i) {
                for (int64_t e = 0; e < n_embd; ++e) {
                    res[e] += w[i]/w_sum*ggml_fp16_to_fp32(dv[cells[i]*n_embd + e]);
                }
            }
            for (int64_t e = 0; e < n_embd; ++e) {
                const double x = a[(t*n_head + h)*n_embd + e], y = b[(t*n_head + h)*n_embd + e];
                err_a += (x - res[e])*(x - res[e]);
                err_b += (y - res[e])*(y - res[e]);
                sum   += res[e]*res[e];
            }
        }
    }
    for (size_t i = 0; i < a.size(); ++i) { // both are [n_embd, n_head, ...tokens]
        diff  += (a[i] - b[i])*(double) (a[i] - b[i]);
        sum_a += a[i]*(double) a[i];
    }
    // the kernels sum in half precision
    check(diff/sum_a < 1e-4 && err_b/sum < 1e-4, "attention differs", name);
    printf("%s: NMSE regular %.1e, paged %.1e, between them %.1e\n", name.c_str(), err_a/sum, err_b/sum, diff/sum_a);
}

// every pick has to find its row in the pool
// a token gets the same cells and numbers alone as beside
// up to 15 others
static void run_beside(ggml_backend_t backend, int64_t n_kv) {
    const int64_t n_embd = 256, n_head = 16, dim = 128, heads = 4;
    const int64_t n_top = std::min<int64_t>(2048, n_kv);
    std::mt19937 rng((uint32_t) n_kv);
    std::normal_distribution<float> normal;
    const auto numbers = [&](int64_t n) {
        std::vector<float> res(n);
        std::generate(res.begin(), res.end(), [&]() { return normal(rng); });
        return res;
    };
    const auto halves = [&](int64_t n) {
        const std::vector<float> f = numbers(n);
        std::vector<ggml_fp16_t> res(n);
        ggml_fp32_to_fp16_row(f.data(), res.data(), n);
        return res;
    };
    const auto d_q  = numbers(n_embd*n_head*16);
    const auto d_iq = numbers(dim*heads*16);
    const auto d_iw = numbers(heads*16);
    const auto d_ik = halves(dim*n_kv);
    const auto d_k  = halves(n_embd*n_kv);
    const auto d_v  = halves(n_embd*n_kv);
    // one chat in all cells, the tokens are its last ones
    std::vector<int32_t> d_cells(n_kv + n_kv/32, -1);
    std::iota(d_cells.begin(), d_cells.begin() + n_kv, 0);

    typedef std::pair<std::vector<int32_t>, std::vector<float>> result;
    const auto pass = [&](int64_t first, int64_t n) {
        ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx_ptr(ggml_init(ip));
        ggml_context * ctx = ctx_ptr.get();
        ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, 1, n_head, n);
        ggml_tensor * iq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, n);
        ggml_tensor * iw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads, n);
        ggml_tensor * ik = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, 1, n_kv);
        ggml_tensor * k  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, n_kv);
        ggml_tensor * v  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, n_kv);
        ggml_tensor * visible = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv + n_kv/32 + 2*n);
        ggml_tensor * a_select[] = { iq, ik, iw, visible };
        ggml_tensor * select = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, (select_size(n_kv, n, n_top, n) + n_top*4 - 1)/(n_top*4), 1, 1, a_select, 4, nullptr, 1, const_cast<char *>("ggml_internal_kv_select"));
        select->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) n;
        ggml_tensor * picks = ggml_view_2d(ctx, select, n_top, n, select->nb[1], 0);
        ggml_tensor * mask  = ggml_custom_4d(ctx, GGML_TYPE_F16, n_top, 1, 1, n, &picks, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_mask"));
        ggml_tensor * out   = ggml_flash_attn_ext_rows(ctx, q, k, v, mask, picks, 1.0f/sqrtf(n_embd), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
        result res;
        if (!buf) {
            return res;
        }
        const auto set = [&](ggml_tensor * t, const float * all) {
            const size_t size = ggml_nelements(t)/n;
            ggml_backend_tensor_set(t, all + first*size, 0, ggml_nbytes(t));
        };
        set(q, d_q.data());
        set(iq, d_iq.data());
        set(iw, d_iw.data());
        ggml_backend_tensor_set(ik, d_ik.data(), 0, ggml_nbytes(ik));
        ggml_backend_tensor_set(k,  d_k.data(),  0, ggml_nbytes(k));
        ggml_backend_tensor_set(v,  d_v.data(),  0, ggml_nbytes(v));
        std::vector<int32_t> d_visible = d_cells;
        for (int64_t i = 0; i < n; ++i) {
            d_visible.push_back((int32_t) (n_kv - 16 + first + i)); // position
            d_visible.push_back(0);                                 // sequence
        }
        ggml_backend_tensor_set(visible, d_visible.data(), 0, ggml_nbytes(visible));
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            res.first.resize(n_top*n);
            res.second.resize(ggml_nelements(out));
            ggml_backend_tensor_get(picks, res.first.data(), 0, res.first.size()*sizeof(int32_t));
            ggml_backend_tensor_get(out, res.second.data(), 0, ggml_nbytes(out));
        }
        return res;
    };
    std::vector<result> alone;
    for (int64_t i = 0; i < 16; ++i) {
        alone.push_back(pass(i, 1));
    }
    const size_t size = alone[0].second.size();
    for (int64_t n = 2; n <= 16; ++n) {
        const std::string name = "n_kv=" + std::to_string(n_kv) + " beside " + std::to_string(n - 1) + " tokens";
        const result all = pass(0, n);
        bool cells = size > 0 && all.second.size() == n*size;
        bool bits  = cells;
        for (int64_t i = 0; bits && i < n; ++i) {
            cells = cells && std::equal(alone[i].first.begin(), alone[i].first.end(), all.first.begin() + i*n_top);
            bits  = memcmp(alone[i].second.data(), all.second.data() + i*size, size*sizeof(float)) == 0;
        }
        check(cells, "other cells", name);
        check(bits, "other numbers", name);
    }
}

// every pick has to find its row in the pool
// n_planes = 1: V is a part of K, only K has rows
static void run_pool(ggml_backend_t backend, int64_t n_kv, int64_t n_tokens, int64_t n_top, int64_t n_slots, int n_pass, float overlap, int n_planes = 2) {
    const int64_t n_embd = n_planes == 1 ? 576 : 256;
    const std::string name = "pool: n_kv=" + std::to_string(n_kv) + " n_tokens=" + std::to_string(n_tokens) + " n_top=" + std::to_string(n_top) + " n_slots=" + std::to_string(n_slots) + " overlap=" + std::to_string(overlap).substr(0, 4);
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)), 2*n_kv*n_embd*sizeof(ggml_fp16_t)));
    ggml_fp16_t * host_k = (ggml_fp16_t *) ggml_backend_buffer_get_base(host.get());
    std::mt19937 rng((uint32_t) (n_kv + n_slots + n_tokens));
    for (int64_t i = 0; i < 2*n_kv*n_embd; ++i) {
        host_k[i] = (ggml_fp16_t) (rng() & 0x3fff);
    }

    ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_ptr(ggml_init(ip));
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * kc    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * vc    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * cell  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_tensor * picks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, n_tokens);
    ggml_tensor * pool  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_embd, n_slots, n_planes);
    ggml_tensor * map   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
    ggml_tensor * slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2*n_slots + 1);
    const int64_t rows_params[3] = { (intptr_t) host_k, n_planes == 1 ? 0 : (intptr_t) (host_k + n_kv*n_embd), n_embd*(int64_t) sizeof(ggml_fp16_t) };
    ggml_tensor * a_store[] = { kc, n_planes == 1 ? nullptr : vc, cell, map, slots };
    ggml_tensor * stored = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, a_store, 5, nullptr, 1, const_cast<char *>("ggml_internal_kv_store"));
    memcpy(&stored->op_params[GGML_INTERNAL_OP_PARAMS], rows_params, sizeof(rows_params));
    ggml_tensor * a_assign[] = { stored, picks, map, slots };
    ggml_tensor * assign = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, 3*n_tokens + 1, 1, 1, a_assign, 4, nullptr, 1, const_cast<char *>("ggml_internal_kv_assign"));
    ggml_tensor * fill = ggml_custom_inplace(ctx, assign, &pool, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_fill"));
    memcpy(&fill->op_params[GGML_INTERNAL_OP_PARAMS], rows_params, sizeof(rows_params));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fill);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            check(false, "not supported", name);
            return;
        }
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    ggml_backend_tensor_memset(map,   0xff, 0, ggml_nbytes(map));
    ggml_backend_tensor_memset(slots, 0xff, 0, n_slots*4);
    ggml_backend_tensor_memset(slots, 0, n_slots*4, (n_slots + 1)*4);

    std::vector<int32_t> d_picks(n_top*n_tokens, -1), d_res(ggml_nelements(assign)), d_map(n_kv), d_slots(2*n_slots + 1);
    std::vector<ggml_fp16_t> d_pool(n_planes*n_slots*n_embd);
    std::vector<float> rows(n_embd*n_tokens);
    int64_t n_miss = 0, n_all = 0;
    bool rows_ok = true, state_ok = true;
    for (int pass = 0; pass < n_pass; ++pass) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            // some of the last picks, the others at random
            std::vector<int32_t> next;
            std::vector<char> used(n_kv, 0);
            const int64_t n = pass % 5 == 4 ? n_top/3 : n_top;
            for (int64_t i = 0; i < n_top && (int64_t) next.size() < n; ++i) {
                const int32_t c = d_picks[(pass > 0 ? t : 0)*n_top + i];
                if (c >= 0 && std::uniform_real_distribution<float>()(rng) < overlap) {
                    next.push_back(c);
                    used[c] = 1;
                }
            }
            while ((int64_t) next.size() < n) {
                const int32_t c = rng() % n_kv;
                if (!used[c]) {
                    next.push_back(c);
                    used[c] = 1;
                }
            }
            std::sort(next.begin(), next.end());
            next.resize(n_top, -1);
            std::copy(next.begin(), next.end(), d_picks.begin() + t*n_top);
        }
        std::vector<int64_t> d_cell(n_tokens);
        for (int64_t t = 0; t < n_tokens; ++t) { // half of the new rows replace rows that are picked now
            const int32_t c = d_picks[t*n_top + rng() % (n_top/3)];
            d_cell[t] = pass % 2 && c >= 0 && (t == 0 || c != d_cell[0]) ? c : (int64_t) (pass*2 + t) % n_kv;
        }
        if (n_tokens > 1 && d_cell[1] == d_cell[0]) {
            d_cell[1] = (d_cell[0] + 1) % n_kv;
        }
        for (ggml_tensor * t : { kc, vc }) {
            for (float & x : rows) {
                x = (float) (rng() % 4096)/64.0f;
            }
            ggml_backend_tensor_set(t, rows.data(), 0, ggml_nbytes(t));
        }
        ggml_backend_tensor_set(picks, d_picks.data(), 0, ggml_nbytes(picks));
        ggml_backend_tensor_set(cell,  d_cell.data(),  0, ggml_nbytes(cell));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            check(false, "compute failed", name);
            return;
        }
        ggml_backend_tensor_get(fill,  d_res.data(),   0, ggml_nbytes(fill));
        ggml_backend_tensor_get(pool,  d_pool.data(),  0, ggml_nbytes(pool));
        ggml_backend_tensor_get(map,   d_map.data(),   0, ggml_nbytes(map));
        ggml_backend_tensor_get(slots, d_slots.data(), 0, ggml_nbytes(slots));
        for (int64_t i = 0; i < n_top*n_tokens && rows_ok; ++i) {
            const int64_t c = d_picks[i], s = d_res[i];
            if (c < 0) {
                continue;
            }
            rows_ok = s >= 0 && s < n_slots && d_slots[s] == c && d_map[c] == s &&
                memcmp(d_pool.data() + s*n_embd,             host_k + c*n_embd,          n_embd*2) == 0 &&
                (n_planes == 1 || memcmp(d_pool.data() + (n_slots + s)*n_embd, host_k + (n_kv + c)*n_embd, n_embd*2) == 0);
        }
        int64_t n_map = 0, n_slot = 0;
        for (int64_t c = 0; c < n_kv; ++c) {
            n_map    += d_map[c] >= 0;
            state_ok &= d_map[c] >= -1 && d_map[c] < n_slots && (d_map[c] < 0 || d_slots[d_map[c]] == c);
        }
        for (int64_t s = 0; s < n_slots; ++s) {
            n_slot += d_slots[s] >= 0;
        }
        state_ok &= n_map == n_slot && d_slots[2*n_slots] == pass + 1;
        if (pass >= 8) {
            n_miss += d_res[3*n_top*n_tokens];
            n_all  += n_top*n_tokens;
        }
    }
    check(rows_ok,  "a pick got a wrong row", name);
    check(state_ok, "the state of the pool is inconsistent", name);
    printf("%s: %.0f%% of the picks loaded\n", name.c_str(), 100.0*n_miss/n_all);
}

// the list of the cells that a mask shows
static void run_list(ggml_backend_t backend, int64_t n_kv, int64_t n_tokens, int64_t n_top) {
    const std::string name = "list: n_kv=" + std::to_string(n_kv) + " n_tokens=" + std::to_string(n_tokens) + " n_top=" + std::to_string(n_top);
    ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_ptr(ggml_init(ip));
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_tensor * list = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, n_tokens + (n_tokens + n_top - 1)/n_top, 1, 1, &mask, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_list"));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, list);
    if (!ggml_backend_supports_op(backend, list)) {
        check(false, "not supported", name);
        return;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));

    // token t sees t % 4 quarters of n_top cells, or all of them
    std::mt19937 rng((uint32_t) (n_kv + n_top));
    std::vector<ggml_fp16_t> d_mask(n_kv*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t> want(n_top*n_tokens, -1), cells(n_kv);
    std::iota(cells.begin(), cells.end(), 0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t n = t % 5 == 0 ? n_top : n_top*(t % 5 - 1)/4;
        std::shuffle(cells.begin(), cells.end(), rng);
        std::copy(cells.begin(), cells.begin() + n, want.begin() + t*n_top);
        std::sort(want.begin() + t*n_top, want.begin() + t*n_top + n);
        for (int64_t i = 0; i < n; ++i) {
            d_mask[t*n_kv + cells[i]] = 0;
        }
    }
    ggml_backend_tensor_set(mask, d_mask.data(), 0, ggml_nbytes(mask));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        check(false, "compute failed", name);
        return;
    }
    std::vector<int32_t> got(n_top*n_tokens);
    ggml_backend_tensor_get(list, got.data(), 0, got.size()*sizeof(int32_t));
    check(got == want, "other cells", name);
}

struct recall_params {
    int64_t n_embd;   // of a head
    int64_t n_head;
    int64_t n_head_kv;
    int64_t n_kv;
    int64_t n_tokens;
    int32_t share;    // more than 1/share: read from RAM
    bool    bias;
};

// all rows in RAM in 8 bits, on the device in 5 and 4: what
// the device stores, and attention that reads some rows again
static void run_recall(ggml_backend_t backend, const recall_params & p) {
    const int64_t n_embd = p.n_embd, n_head = p.n_head, n_head_kv = p.n_head_kv, n_kv = p.n_kv, n_tokens = p.n_tokens;
    const int64_t n_row = n_embd*n_head_kv, n_step = 256, n_bins = 40;
    const std::string name = "recall: n_embd=" + std::to_string(n_embd) + " n_head=" + std::to_string(n_head) + "/" + std::to_string(n_head_kv) + " n_kv=" + std::to_string(n_kv) +
        " n_tokens=" + std::to_string(n_tokens) + " share=1/" + std::to_string(p.share) + (p.bias ? " bias" : "");
    const size_t row8 = ggml_row_size(GGML_TYPE_Q8_0, n_row);
    const ggml_type low[2] = { GGML_TYPE_Q5_0, GGML_TYPE_Q4_0 }; // K, V
    const size_t row_low[2] = { ggml_row_size(low[0], n_row), ggml_row_size(low[1], n_row) };
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)), 2*n_kv*row8));
    uint8_t * full = (uint8_t *) ggml_backend_buffer_get_base(host.get());
    memset(full, 0xff, 2*n_kv*row8);
    const int64_t addr[2] = { (intptr_t) full, (intptr_t) (full + n_kv*row8) };

    ggml_init_params ip = { 64*ggml_tensor_overhead() + 3*ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_ptr(ggml_init(ip));
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * kc    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_row, n_step);
    ggml_tensor * vc    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_row, n_step);
    ggml_tensor * cell  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64,  n_step);
    ggml_tensor * k     = ggml_new_tensor_2d(ctx, low[0], n_row, n_kv);
    ggml_tensor * v     = ggml_new_tensor_2d(ctx, low[1], n_row, n_kv);
    ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  n_embd, n_tokens, n_head);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16,  n_kv, n_tokens);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  n_head);
    ggml_tensor * bias  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  n_bins, n_head, n_tokens);
    ggml_tensor * bins  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,  n_kv, n_tokens);

    ggml_tensor * a_store[] = { kc, vc, cell, k, v };
    ggml_tensor * stored = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, a_store, 5, nullptr, 1, const_cast<char *>("ggml_internal_kv_store8"));
    memcpy(&stored->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
    const float scale = 1.0f/sqrtf(n_embd);
    // all tokens in one pass, and the second one alone
    const auto attn = [&](int64_t first, int64_t n) {
        const auto rows_of = [&](ggml_tensor * t) { return ggml_view_3d(ctx, t, n_embd, n_kv, n_head_kv, t->nb[1], t->nb[1]/n_head_kv, 0); };
        ggml_tensor * args[] = {
            ggml_view_3d(ctx, q, n_embd, n, n_head, q->nb[1], q->nb[2], first*q->nb[1]), rows_of(k), rows_of(v),
            ggml_view_2d(ctx, mask, n_kv, n, mask->nb[1], first*mask->nb[1]), p.bias ? sinks : nullptr, nullptr,
            p.bias ? ggml_view_3d(ctx, bias, n_bins, n_head, n, bias->nb[1], bias->nb[2], first*bias->nb[2]) : nullptr,
            p.bias ? ggml_view_2d(ctx, bins, n_kv, n, bins->nb[1], first*bins->nb[1]) : nullptr,
        };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, n_embd, n_head, n, 1, args, 8, nullptr, 1, const_cast<char *>("ggml_internal_kv_recall"));
        int32_t * params = &res->op_params[GGML_INTERNAL_OP_PARAMS];
        memcpy(params, &scale, sizeof(scale));
        params[1] = p.share;
        memcpy(params + 2, addr, sizeof(addr));
        return res;
    };
    const int64_t one = n_tokens > 1 ? 1 : 0;
    ggml_tensor * all   = attn(0, n_tokens);
    ggml_tensor * alone = attn(one, 1);
    ggml_cgraph * gf_store = ggml_new_graph(ctx);
    ggml_cgraph * gf       = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_store, stored);
    ggml_build_forward_expand(gf, all);
    ggml_build_forward_expand(gf, alone);
    if (!ggml_backend_supports_op(backend, stored) || !ggml_backend_supports_op(backend, all)) {
        printf("%s: not for this GPU\n", name.c_str());
        return;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));

    std::mt19937 rng((uint32_t) (n_kv + 7*n_embd + 31*n_head + n_tokens));
    std::normal_distribution<float> normal;
    std::vector<int64_t> cells(n_kv);
    std::iota(cells.begin(), cells.end(), 0);
    std::shuffle(cells.begin(), cells.end(), rng);
    std::vector<float>   d[2] = { std::vector<float>(n_kv*n_row), std::vector<float>(n_kv*n_row) }; // in 8 bits
    std::vector<uint8_t> want8(2*n_kv*row8), want[2] = { std::vector<uint8_t>(n_kv*row_low[0]), std::vector<uint8_t>(n_kv*row_low[1]) };
    std::vector<float>   rows(n_step*n_row);
    for (int64_t i = 0; i < n_kv; i += n_step) {
        for (int is_v = 0; is_v < 2; ++is_v) {
            for (int64_t j = 0; j < n_step; ++j) {
                float * x = rows.data() + j*n_row;
                for (int64_t c = 0; c < n_row; ++c) {
                    x[c] = (i + j) % 97 == 5 && c < 32 ? 0.0f : normal(rng);
                }
                const size_t at = (is_v*n_kv + cells[i + j]);
                float * y = d[is_v].data() + cells[i + j]*n_row;
                ggml_quantize_chunk(GGML_TYPE_Q8_0, x, want8.data() + at*row8, 0, 1, n_row, nullptr);
                ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(want8.data() + at*row8, y, n_row);
                ggml_quantize_chunk(low[is_v], y, want[is_v].data() + cells[i + j]*row_low[is_v], 0, 1, n_row, nullptr);
            }
            ggml_backend_tensor_set(is_v ? vc : kc, rows.data(), 0, rows.size()*sizeof(float));
        }
        ggml_backend_tensor_set(cell, cells.data() + i, 0, n_step*sizeof(int64_t));
        if (ggml_backend_graph_compute(backend, gf_store) != GGML_STATUS_SUCCESS) {
            check(false, "compute failed", name);
            return;
        }
    }
    check(memcmp(full, want8.data(), want8.size()) == 0, "other rows in RAM", name);
    for (int is_v = 0; is_v < 2; ++is_v) {
        std::vector<uint8_t> have(want[is_v].size());
        ggml_backend_tensor_get(is_v ? v : k, have.data(), 0, have.size());
        check(have == want[is_v], "other rows on the device", name);
    }

    // half of the queries look for a few rows, the others for none
    std::vector<float>       d_q(n_embd*n_tokens*n_head), d_sinks(n_head), d_bias(n_bins*n_head*n_tokens);
    std::vector<ggml_fp16_t> d_mask(n_kv*n_tokens);
    std::vector<int32_t>     d_bins(n_kv*n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_head; ++h) {
            float * x = d_q.data() + (h*n_tokens + t)*n_embd;
            const float * row = d[0].data() + (rng() % n_kv)*n_row + h*n_head_kv/n_head*n_embd;
            const float   f   = h % 2 ? 0.2f + 0.1f*(h % 8) : 0.0f;
            for (int64_t c = 0; c < n_embd; ++c) {
                x[c] = normal(rng) + f*row[c];
            }
        }
        for (int64_t i = 0; i < n_kv; ++i) {
            d_mask[t*n_kv + i] = ggml_fp32_to_fp16(n_kv > 256 && (i + t) % 11 == 3 ? -INFINITY : 0.0f);
            d_bins[t*n_kv + i] = (int32_t) (rng() % (n_bins + 2)) - 1; // the first and the last have no bias
        }
    }
    for (float & x : d_sinks) {
        x = normal(rng);
    }
    for (float & x : d_bias) {
        x = normal(rng);
    }
    ggml_backend_tensor_set(q,     d_q.data(),     0, ggml_nbytes(q));
    ggml_backend_tensor_set(mask,  d_mask.data(),  0, ggml_nbytes(mask));
    ggml_backend_tensor_set(sinks, d_sinks.data(), 0, ggml_nbytes(sinks));
    ggml_backend_tensor_set(bias,  d_bias.data(),  0, ggml_nbytes(bias));
    ggml_backend_tensor_set(bins,  d_bins.data(),  0, ggml_nbytes(bins));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        check(false, "compute failed", name);
        return;
    }
    std::vector<float> got(ggml_nelements(all)), got_one(ggml_nelements(alone));
    ggml_backend_tensor_get(all,   got.data(),     0, ggml_nbytes(all));
    ggml_backend_tensor_get(alone, got_one.data(), 0, ggml_nbytes(alone));
    check(memcmp(got.data() + one*n_embd*n_head, got_one.data(), ggml_nbytes(alone)) == 0, "a token alone gets other numbers", name);

    // the same on the CPU
    std::vector<float> d4[2];
    for (int is_v = 0; is_v < 2; ++is_v) {
        d4[is_v].resize(n_kv*n_row);
        ggml_get_type_traits(low[is_v])->to_float(want[is_v].data(), d4[is_v].data(), n_kv*n_row);
    }
    struct results {
        double  err = 0.0, sum = 0.0, err4 = 0.0;
        int64_t n_read = 0;
    };
    std::vector<results>     of_thread(4);
    std::vector<std::thread> threads;
    for (results & r : of_thread) {
        threads.emplace_back([&, first = &r - of_thread.data()]() {
            std::vector<double> s(n_kv), base(n_kv);
            for (int64_t j = first; j < n_tokens*n_head; j += (int64_t) of_thread.size()) {
                const int64_t t = j/n_head, h = j % n_head;
                const float * x  = d_q.data() + (h*n_tokens + t)*n_embd;
                const int64_t at = h*n_head_kv/n_head*n_embd;
                const auto score = [&](const std::vector<float> & rows, int64_t i) {
                    double res = 0.0;
                    for (int64_t c = 0; c < n_embd; ++c) {
                        res += (double) x[c]*rows[i*n_row + at + c];
                    }
                    return res*scale + base[i];
                };
                double total = p.bias ? exp((double) d_sinks[h]) : 0.0;
                for (int64_t i = 0; i < n_kv; ++i) {
                    const int32_t b = d_bins[t*n_kv + i];
                    base[i] = ggml_fp16_to_fp32(d_mask[t*n_kv + i]) + (p.bias && b >= 0 && b < n_bins ? d_bias[(t*n_head + h)*n_bins + b] : 0.0f);
                    s[i]    = std::isinf(base[i]) ? base[i] : score(d4[0], i);
                    total  += exp(s[i]);
                }
                std::vector<double> res(n_embd, 0.0), res4(n_embd, 0.0);
                double total_new = p.bias ? exp((double) d_sinks[h]) : 0.0;
                for (int64_t i = 0; i < n_kv; ++i) {
                    const bool   read = exp(s[i])*p.share > total;
                    const double w4   = exp(s[i]);
                    const double w    = read ? exp(score(d[0], i)) : w4;
                    const std::vector<float> & from = read ? d[1] : d4[1];
                    for (int64_t c = 0; c < n_embd && w4 > 0.0; ++c) {
                        res [c] += w *from [i*n_row + at + c];
                        res4[c] += w4*d4[1][i*n_row + at + c];
                    }
                    total_new += w;
                    r.n_read  += read;
                }
                const float * y = got.data() + (t*n_head + h)*n_embd;
                for (int64_t c = 0; c < n_embd; ++c) {
                    const double z = res[c]/total_new;
                    r.err  += (y[c] - z)*(y[c] - z);
                    r.err4 += (y[c] - res4[c]/total)*(y[c] - res4[c]/total);
                    r.sum  += z*z;
                }
            }
        });
    }
    double err = 0.0, sum = 0.0, err4 = 0.0;
    int64_t n_read = 0;
    for (size_t i = 0; i < threads.size(); ++i) {
        threads[i].join();
        err    += of_thread[i].err;
        sum    += of_thread[i].sum;
        err4   += of_thread[i].err4;
        n_read += of_thread[i].n_read;
    }
    printf("%s: error %.1e, %.1f rows read again per query, without them %.1e\n", name.c_str(), err/sum, 1.0*n_read/(n_tokens*n_head), err4/sum);
    check(err/sum < 1e-8, "other results", name);
    check((p.share == 1) == (err4/sum < 1e-8), "rows were not read again as expected", name);
}

// K and V in host slots found through a map:
// store, load of picks, load of a range, pool fill
static void run_map(ggml_backend_t backend, int64_t n_kv, int64_t n_slots, int64_t n_tokens, int64_t n_top, int n_planes = 2) {
    const int64_t n_embd = n_planes == 1 ? 576 : 256, row = n_embd*(int64_t) sizeof(ggml_fp16_t), n_pool = 8192;
    const std::vector<bool> planes = n_planes == 1 ? std::vector<bool>{ false } : std::vector<bool>{ false, true };
    const std::string name = "map: n_kv=" + std::to_string(n_kv) + " n_slots=" + std::to_string(n_slots) + " n_tokens=" + std::to_string(n_tokens) + " n_top=" + std::to_string(n_top);
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)), 2*n_slots*row + n_kv*sizeof(int32_t)));
    uint8_t * slots = (uint8_t *) ggml_backend_buffer_get_base(host.get());
    int32_t * map   = (int32_t *) (slots + 2*n_slots*row);
    std::mt19937 rng((uint32_t) (n_kv + 7*n_slots + n_tokens));

    // part of the cells has a slot, rows depend on the cell
    std::vector<int32_t> cells(n_kv), perm(n_slots);
    for (int64_t i = 0; i < n_kv; ++i) cells[i] = (int32_t) i;
    for (int64_t i = 0; i < n_slots; ++i) perm[i] = (int32_t) i;
    std::shuffle(cells.begin(), cells.end(), rng);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::fill(map, map + n_kv, -1);
    auto value = [](int64_t cell, int64_t j, bool is_v) { return ggml_fp32_to_fp16((float) ((cell*7 + j*3) % 2048) + (is_v ? 0.5f : 0.0f)); };
    for (int64_t i = 0; i < n_slots - n_tokens; ++i) {
        const int32_t c = cells[i], s = perm[i];
        map[c] = s;
        for (int64_t j = 0; j < n_embd; ++j) {
            ((ggml_fp16_t *) (slots + s*row))[j]               = value(c, j, false);
            ((ggml_fp16_t *) (slots + (n_slots + s)*row))[j]   = value(c, j, true);
        }
    }
    // the new tokens get the last slots
    std::vector<int64_t> d_cell(n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        d_cell[t] = cells[n_slots - n_tokens + t];
        map[d_cell[t]] = perm[n_slots - n_tokens + t];
    }

    ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_ptr(ggml_init(ip));
    ggml_context * ctx = ctx_ptr.get();
    const int64_t first = n_kv/3, n_rng = n_kv - first;
    ggml_tensor * kc    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * vc    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * cell  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_tensor * picks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, n_tokens);
    ggml_tensor * pool  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_embd, n_pool, n_planes);
    ggml_tensor * pmap  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
    ggml_tensor * pslot = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2*n_pool + 1);
    const int64_t params[3]     = { (intptr_t) slots, (intptr_t) map, row | (n_slots << 32) };
    const int64_t params_rng[3] = { (intptr_t) slots, (intptr_t) (map + first), row | (n_slots << 32) };

    ggml_tensor * a_store[] = { kc, n_planes == 1 ? nullptr : vc, cell };
    ggml_tensor * stored = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, a_store, 3, nullptr, 1, const_cast<char *>("ggml_internal_kv_store"));
    memcpy(&stored->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    ggml_tensor * a_load[] = { stored, picks };
    ggml_tensor * loaded = ggml_custom_4d(ctx, GGML_TYPE_F16, n_embd, n_top*n_tokens, n_planes, 1, a_load, 2, nullptr, 1, const_cast<char *>("ggml_internal_kv_load"));
    memcpy(&loaded->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    ggml_tensor * ranged = ggml_custom_4d(ctx, GGML_TYPE_F16, n_embd, n_rng + 256, n_planes, 1, &loaded, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_load"));
    memcpy(&ranged->op_params[GGML_INTERNAL_OP_PARAMS], params_rng, sizeof(params_rng));
    memcpy(&ranged->op_params[GGML_INTERNAL_OP_PARAMS + 6], &n_rng, sizeof(n_rng));
    ggml_tensor * a_assign[] = { ranged, picks, pmap, pslot };
    ggml_tensor * assign = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, 3*n_tokens + 1, 1, 1, a_assign, 4, nullptr, 1, const_cast<char *>("ggml_internal_kv_assign"));
    ggml_tensor * fill = ggml_custom_inplace(ctx, assign, &pool, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_fill"));
    memcpy(&fill->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fill);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            check(false, "not supported", name);
            return;
        }
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    ggml_backend_tensor_memset(pmap,  0xff, 0, ggml_nbytes(pmap));
    ggml_backend_tensor_memset(pslot, 0xff, 0, n_pool*4);
    ggml_backend_tensor_memset(pslot, 0, n_pool*4, (n_pool + 1)*4);
    ggml_backend_tensor_memset(ranged, 0x7b, 0, ggml_nbytes(ranged)); // rows without a slot stay as they are

    // picks among cells with a slot, at most n_pool
    std::vector<int32_t> d_picks(n_top*n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> mine(cells.begin(), cells.begin() + n_slots);
        std::shuffle(mine.begin(), mine.end(), rng);
        std::sort(mine.begin(), mine.begin() + n_top);
        std::copy(mine.begin(), mine.begin() + n_top, d_picks.begin() + t*n_top);
    }
    d_picks[0] = -1; // an empty place of a list
    std::vector<float> d_kc(n_embd*n_tokens), d_vc(n_embd*n_tokens);
    for (int64_t i = 0; i < n_embd*n_tokens; ++i) {
        d_kc[i] = (float) (rng() % 4096)/64.0f;
        d_vc[i] = (float) (rng() % 4096)/64.0f;
    }
    ggml_backend_tensor_set(kc,    d_kc.data(),    0, ggml_nbytes(kc));
    ggml_backend_tensor_set(vc,    d_vc.data(),    0, ggml_nbytes(vc));
    ggml_backend_tensor_set(cell,  d_cell.data(),  0, ggml_nbytes(cell));
    ggml_backend_tensor_set(picks, d_picks.data(), 0, ggml_nbytes(picks));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        check(false, "compute failed", name);
        return;
    }

    // the expected row of a cell
    auto expect = [&](int64_t c, bool is_v, std::vector<ggml_fp16_t> & out) {
        out.resize(n_embd);
        for (int64_t t = 0; t < n_tokens; ++t) {
            if (d_cell[t] == c) {
                for (int64_t j = 0; j < n_embd; ++j) out[j] = ggml_fp32_to_fp16((is_v ? d_vc : d_kc)[t*n_embd + j]);
                return;
            }
        }
        for (int64_t j = 0; j < n_embd; ++j) out[j] = value(c, j, is_v);
    };
    std::vector<ggml_fp16_t> want;
    bool store_ok = true, load_ok = true, range_ok = true, fill_ok = true;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t s = map[d_cell[t]];
        for (bool is_v : planes) {
            expect(d_cell[t], is_v, want);
            store_ok &= memcmp(slots + ((is_v ? n_slots : 0) + s)*row, want.data(), row) == 0;
        }
    }
    std::vector<ggml_fp16_t> d_loaded(ggml_nelements(loaded)), d_ranged(ggml_nelements(ranged)), d_pool(ggml_nelements(pool));
    std::vector<int32_t> d_fill(ggml_nelements(fill));
    ggml_backend_tensor_get(loaded, d_loaded.data(), 0, ggml_nbytes(loaded));
    ggml_backend_tensor_get(ranged, d_ranged.data(), 0, ggml_nbytes(ranged));
    ggml_backend_tensor_get(pool,   d_pool.data(),   0, ggml_nbytes(pool));
    ggml_backend_tensor_get(fill,   d_fill.data(),   0, ggml_nbytes(fill));
    const int64_t n_picks = n_top*n_tokens;
    for (int64_t i = 0; i < n_picks; ++i) {
        for (bool is_v : planes) {
            const ggml_fp16_t * got = d_loaded.data() + ((is_v ? n_picks : 0) + i)*n_embd;
            if (d_picks[i] < 0) {
                for (int64_t j = 0; j < n_embd; ++j) load_ok &= got[j] == 0;
                continue;
            }
            expect(d_picks[i], is_v, want);
            load_ok &= memcmp(got, want.data(), row) == 0;
            const int32_t s = d_fill[i];
            fill_ok &= s >= 0 && s < n_pool && memcmp(d_pool.data() + ((is_v ? n_pool : 0) + s)*n_embd, want.data(), row) == 0;
        }
    }
    const int64_t n_alloc = n_rng + 256;
    for (int64_t i = 0; i < n_rng; ++i) {
        for (bool is_v : planes) {
            const ggml_fp16_t * got = d_ranged.data() + ((is_v ? n_alloc : 0) + i)*n_embd;
            if (map[first + i] < 0) {
                const uint8_t * b = (const uint8_t *) got;
                for (int64_t j = 0; j < row; ++j) range_ok &= b[j] == 0x7b;
                continue;
            }
            expect(first + i, is_v, want);
            range_ok &= memcmp(got, want.data(), row) == 0;
        }
    }
    check(store_ok, "a new row is not in its slot", name);
    check(load_ok,  "a pick got a wrong row", name);
    check(range_ok, "a row of the range is wrong", name);
    check(fill_ok,  "the pool got a wrong row", name);
}

// time of each part of both paths
static void bench(ggml_backend_t backend, int64_t n_kv, int64_t n_tokens) {
    const int64_t n_embd = 256, n_head = 16, dim = 128, heads = 4, n_top = std::min<int64_t>(2048, n_kv);
    const int n_layer = 8;
    const float scale = 1.0f/sqrtf(n_embd);
    ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)), 2*n_kv*n_embd*sizeof(ggml_fp16_t)));
    ggml_fp16_t * host_k = (ggml_fp16_t *) ggml_backend_buffer_get_base(host.get());
    memset(host_k, 0, ggml_backend_buffer_get_size(host.get()));
    printf("n_kv=%lld n_tokens=%lld:", (long long) n_kv, (long long) n_tokens);
    double last = 0;
    // 5 steps each: regular, paged, paged with a full pool
    for (int part = 0; part < 15; ++part) {
        const int  upto  = part % 5;
        const bool paged = part >= 5;
        const bool pooled = part >= 10;
        ggml_init_params ip = { 600*ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false), nullptr, true };
        ggml_context_ptr ctx_ptr(ggml_init(ip));
        ggml_context * ctx = ctx_ptr.get();
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
        std::vector<ggml_tensor *> rnd;
        auto input = [&](ggml_type type, int64_t a, int64_t b, int64_t c, int64_t d) {
            rnd.push_back(ggml_new_tensor_4d(ctx, type, a, b, c, d));
            return rnd.back();
        };
        ggml_tensor * q  = input(GGML_TYPE_F32, n_embd, 1, n_head, n_tokens);
        ggml_tensor * qp = input(GGML_TYPE_F32, n_embd, n_tokens, n_head, 1);
        ggml_tensor * k0 = input(GGML_TYPE_F16, n_embd, n_kv, 1, 1);
        ggml_tensor * v0 = input(GGML_TYPE_F16, n_embd, n_kv, 1, 1);
        ggml_tensor * kc = input(GGML_TYPE_F32, n_embd, n_tokens, 1, 1);
        ggml_tensor * vc = input(GGML_TYPE_F32, n_embd, n_tokens, 1, 1);
        ggml_tensor * iq = input(GGML_TYPE_F32, dim, heads, n_tokens, 1);
        ggml_tensor * ik = input(GGML_TYPE_F16, dim, 1, n_kv, 1);
        ggml_tensor * iw = input(GGML_TYPE_F32, heads, n_tokens, 1, 1);
        ggml_tensor * cell = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tokens);
        ggml_tensor * visible = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv + n_kv/32 + 2*n_tokens);
        ggml_tensor * pool  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_embd, 8192, 2);
        ggml_tensor * map   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
        ggml_tensor * slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2*8192 + 1);
        for (int il = 0; il < n_layer; ++il) {
            if (!paged) {
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, k0, kc, cell));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, v0, vc, cell));
                if (upto < 1) continue;
                ggml_tensor * cur = ggml_lightning_indexer(ctx, iq, ik, iw, mask);
                if (upto >= 2) cur = ggml_top_k(ctx, cur, n_top);
                if (upto >= 3) cur = ggml_top_k_mask(ctx, mask, cur, nullptr, nullptr, nullptr);
                if (upto >= 4) cur = ggml_flash_attn_ext(ctx, qp, k0, v0, cur, scale, 0.0f, 0.0f);
                ggml_build_forward_expand(gf, cur);
                continue;
            }
            const int64_t rows_params[3] = { (intptr_t) host_k, (intptr_t) (host_k + n_kv*n_embd), n_embd*(int64_t) sizeof(ggml_fp16_t) };
            ggml_tensor * a_store[] = { kc, vc, cell };
            ggml_tensor * stored = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, a_store, 3, nullptr, 1, const_cast<char *>("ggml_internal_kv_store"));
            memcpy(&stored->op_params[GGML_INTERNAL_OP_PARAMS], rows_params, sizeof(rows_params));
            ggml_build_forward_expand(gf, stored);
            if (upto < 1) continue;
            const int64_t size  = select_size(n_kv, n_tokens, n_top, n_tokens);
            ggml_tensor * a_select[] = { iq, ik, iw, visible };
            ggml_tensor * select = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, (size + n_top*4 - 1)/(n_top*4), 1, 1, a_select, 4, nullptr, 1, const_cast<char *>("ggml_internal_kv_select"));
            select->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) n_tokens;
            ggml_tensor * picks = ggml_view_2d(ctx, select, n_top, n_tokens, select->nb[1], 0);
            ggml_build_forward_expand(gf, picks);
            if (upto < 2) continue;
            ggml_tensor * pmask = ggml_custom_4d(ctx, GGML_TYPE_F16, n_top, 1, 1, n_tokens, &picks, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_mask"));
            ggml_build_forward_expand(gf, pmask);
            if (upto < 3) continue;
            if (pooled) {
                ggml_tensor * a_assign[] = { stored, picks, map, slots };
                ggml_tensor * assign = ggml_custom_4d(ctx, GGML_TYPE_I32, n_top, 3*n_tokens + 1, 1, 1, a_assign, 4, nullptr, 1, const_cast<char *>("ggml_internal_kv_assign"));
                assign = ggml_custom_inplace(ctx, assign, &pool, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_fill"));
                memcpy(&assign->op_params[GGML_INTERNAL_OP_PARAMS], rows_params, sizeof(rows_params));
                ggml_build_forward_expand(gf, assign);
                if (upto < 4) continue;
                const size_t nb = pool->nb[1];
                const int64_t n = pool->ne[1];
                ggml_build_forward_expand(gf, ggml_flash_attn_ext_rows(ctx, q, ggml_view_4d(ctx, pool, n_embd, n, 1, 1, nb, nb*n, nb*n, 0), ggml_view_4d(ctx, pool, n_embd, n, 1, 1, nb, nb*n, nb*n, pool->nb[2]), pmask,
                    ggml_view_2d(ctx, assign, n_top, n_tokens, assign->nb[1], 0), scale, 0.0f, 0.0f));
                continue;
            }
            ggml_tensor * a_load[] = { stored, picks };
            ggml_tensor * rows = ggml_custom_4d(ctx, GGML_TYPE_F16, n_embd, n_top*n_tokens, 2, 1, a_load, 2, nullptr, 1, const_cast<char *>("ggml_internal_kv_load"));
            memcpy(&rows->op_params[GGML_INTERNAL_OP_PARAMS], rows_params, sizeof(rows_params));
            ggml_build_forward_expand(gf, rows);
            if (upto < 4) continue;
            const size_t nb = rows->nb[1];
            ggml_build_forward_expand(gf, ggml_flash_attn_ext(ctx, q, ggml_view_4d(ctx, rows, n_embd, n_top, 1, n_tokens, nb, nb*n_top, nb*n_top, 0), ggml_view_4d(ctx, rows, n_embd, n_top, 1, n_tokens, nb, nb*n_top, nb*n_top, rows->nb[2]), pmask, scale, 0.0f, 0.0f));
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
        if (!buf) {
            printf(" out of memory\n");
            return;
        }
        std::mt19937 rng(1);
        std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
        for (ggml_tensor * t : rnd) {
            std::vector<float> f(ggml_nelements(t));
            for (float & x : f) {
                x = uni(rng);
            }
            std::vector<ggml_fp16_t> h(t->type == GGML_TYPE_F16 ? f.size() : 0);
            if (!h.empty()) {
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
            }
            ggml_backend_tensor_set(t, h.empty() ? (void *) f.data() : (void *) h.data(), 0, ggml_nbytes(t));
        }
        std::vector<int32_t> d_pos(n_kv), d_toks(2*n_tokens, 0), d_bits(n_kv/32, -1);
        std::vector<int64_t> d_cell(n_tokens);
        for (int64_t i = 0; i < n_kv; ++i) d_pos[i] = (int32_t) i;
        for (int64_t i = 0; i < n_tokens; ++i) { d_toks[2*i] = (int32_t) n_kv; d_cell[i] = n_kv - 1 - i; }
        std::vector<ggml_fp16_t> d_mask(n_kv*n_tokens, 0);
        ggml_backend_tensor_set(visible, d_pos.data(),  0, n_kv*4);
        ggml_backend_tensor_set(visible, d_bits.data(), n_kv*4, n_kv/8);
        ggml_backend_tensor_set(visible, d_toks.data(), (n_kv + n_kv/32)*4, 2*n_tokens*4);
        ggml_backend_tensor_set(cell, d_cell.data(), 0, ggml_nbytes(cell));
        ggml_backend_tensor_set(mask, d_mask.data(), 0, ggml_nbytes(mask));
        ggml_backend_tensor_memset(map,   0xff, 0, ggml_nbytes(map));
        ggml_backend_tensor_memset(slots, 0xff, 0, 8192*4);
        ggml_backend_tensor_memset(slots, 0, 8192*4, 8193*4);
        std::vector<double> times;
        for (int r = 0; r < 160; ++r) {
            const int64_t t0 = ggml_time_us();
            ggml_backend_graph_compute(backend, gf);
            times.push_back((ggml_time_us() - t0)/(double) n_layer);
        }
        std::nth_element(times.begin(), times.begin() + times.size()/2, times.end());
        const double us = times[times.size()/2];
        static const char * names[10] = { "store", "scores", "top-k", "mask", "attention", "store", "select", "mask", "load", "attention" };
        printf("%s%s %.0f", upto == 0 ? (pooled ? "\n    pool:    " : paged ? "\n    paged:   " : "\n    regular: ") : " | ", names[pooled ? part - 5 : part], upto == 0 ? us : us - last);
        if (upto == 4) printf(" | all %.0f us per layer", us);
        last = us;
    }
    printf("\n");
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0); // the ROCm runtime can crash at exit
    ggml_backend_load_all();
    int n_dev = 0;
    // arguments: bench, or PART/PARTS for a part of the cases
    int part = 1, n_part = 1, n_case = 0;
    if (argc > 1 && sscanf(argv[1], "%d/%d", &part, &n_part) == 2 && (part < 1 || part > n_part)) {
        return 1;
    }
    auto mine = [&]() { return n_case++ % n_part == part - 1; };
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_host_buffer_type(dev) == nullptr) {
            continue;
        }
        // the prompt chunks again with reveries,gemm
        {
            ggml_backend_ptr gemm(ggml_backend_dev_init(dev, "reveries,gemm"));
            printf("testing %s (%s) with reveries,gemm\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
            for (int64_t n_kv : { 2048, 12544, 65536, 100096 }) {
                for (int64_t n_tokens : { 33, 500 }) {
                    if (n_tokens*n_kv > 40000000 || !mine()) {
                        continue;
                    }
                    run(gemm.get(), { n_kv, n_tokens, n_tokens, 1, 1.0f, false, false, 0, true });
                    run(gemm.get(), { n_kv, n_tokens, 16,       3, 0.7f, false, false, 0, true });
                    run(gemm.get(), { n_kv, n_tokens, 8, 2, 0.9f, true, false, 0, true });
                    run(gemm.get(), { n_kv, n_tokens, 16, 1, 1.0f, false, false, n_kv/2/256*256, true });
                }
            }
            typedef bool    (*has_kernels_t)(ggml_backend_dev_t);
            typedef int64_t (*count_t)(ggml_backend_t, const char *);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto * has_kernels = (has_kernels_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_gemv");
            auto * count       = (count_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_tuned_count");
            if (has_kernels && count) {
                check((count(gemm.get(), "gemm") > 0) == has_kernels(dev), "gemm did not score as expected", "reveries,gemm");
            }
            for (int64_t n_kv : { 1024, 8192, 65536 }) {
                if (mine()) {
                    run_beside(gemm.get(), n_kv);
                }
            }
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        printf("testing %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        n_dev++;
        const auto recall = [&]() {
            for (int64_t n_kv : { 256, 2304, 16384 }) {
                for (int64_t n_tokens : { 1, 3, 32 }) {
                    if (!mine()) {
                        continue;
                    }
                    for (bool bias : { false, true }) {
                        run_recall(backend.get(), { 128, 24, 8, n_kv, n_tokens, 1024, bias });
                        run_recall(backend.get(), { 64,   8, 8, n_kv, n_tokens, 256,  bias });
                        run_recall(backend.get(), { 256,  8, 1, n_kv, n_tokens, 16,   bias });
                        run_recall(backend.get(), { 128,  6, 3, n_kv, n_tokens, 1,    bias });
                    }
                }
            }
        };
        if (argc > 1 && strcmp(argv[1], "recall") == 0) {
            recall();
            continue;
        }
        if (argc > 1 && strcmp(argv[1], "bench") == 0) {
            for (int64_t n_kv : { 2048, 16384, 65536, 262144 }) {
                for (int64_t n_tokens : { 1, 2 }) {
                    bench(backend.get(), n_kv, n_tokens);
                }
            }
            continue;
        }
        for (int64_t n_kv : { 256, 2048, 2304, 8192, 12288, 12544, 16384, 65536, 100096, 262144 }) {
            for (int64_t n_tokens : { 1, 2, 7, 8, 33, 500 }) {
                if (n_tokens > n_kv || n_tokens*n_kv > 40000000 || !mine()) {
                    continue;
                }
                for (bool gather : { true, false }) {
                    if (gather && n_tokens > 33) {
                        continue;
                    }
                    run(backend.get(), { n_kv, n_tokens, n_tokens, 1, 1.0f, false, gather });
                    run(backend.get(), { n_kv, n_tokens, 16,       3, 0.7f, false, gather });
                }
                run(backend.get(), { n_kv, n_tokens, 8, 2, 0.9f, true, false });
            }
        }
        for (int64_t n_tokens : { 1, 2 }) {
            if (!mine()) {
                continue;
            }
            run_pool(backend.get(), 65536, n_tokens, 2048, 8192, 60, 0.60f);
            run_pool(backend.get(), 65536, n_tokens, 2048, 4096, 60, 0.60f); // two tokens can need the whole pool
            run_pool(backend.get(),  9216, n_tokens, 2048, 4096, 60, 0.30f);
            run_pool(backend.get(),  2304, n_tokens, 2048, 4096, 60, 0.90f);
            run_pool(backend.get(),   512, n_tokens,  256,  512, 60, 0.50f);
            run_pool(backend.get(), 65536, n_tokens, 2048, 8192, 400, 0.95f); // ages beyond the limit of the statistics
            run_pool(backend.get(), 65536, n_tokens, 2048, 8192, 60, 0.60f, 1);
            run_pool(backend.get(),   512, n_tokens,  256,  512, 60, 0.50f, 1);
        }
        for (int64_t n_kv : { 1024, 8192, 65536 }) { // other chats in the first cells
            for (int64_t n_tokens : { 1, 2, 33, 500 }) {
                if (!mine()) {
                    continue;
                }
                for (int64_t first : { (int64_t) 256, n_kv/2, n_kv - 512 }) {
                    run(backend.get(), { n_kv, n_tokens, 16, 1, 1.0f, false, false, first });
                    run(backend.get(), { n_kv, n_tokens, 16, 3, 0.7f, false, false, first });
                    if (n_tokens <= 33) {
                        run(backend.get(), { n_kv, n_tokens, 16, 2, 0.9f, true, true, first });
                    }
                }
            }
        }
        for (int64_t n_tokens : { 1, 2 }) {
            if (!mine()) {
                continue;
            }
            run_map(backend.get(), 65536,  16384, n_tokens, 2048);
            run_map(backend.get(), 262144, 98304, n_tokens, 2048);
            run_map(backend.get(), 4096,   3072,  n_tokens, 1024);
            run_map(backend.get(), 65536,  16384, n_tokens, 2048, 1);
            run_map(backend.get(), 4096,   3072,  n_tokens, 1024, 1);
        }
        for (int64_t n_kv : { 256, 2304, 65536, 262144 }) {
            for (int64_t n_tokens : { 1, 2, 7, 32 }) {
                if (mine()) {
                    run_list(backend.get(), n_kv, n_tokens, std::min<int64_t>(n_kv, 2048));
                    run_list(backend.get(), n_kv, n_tokens, 8);
                }
            }
        }
        recall();
        run(backend.get(), { 8192,  33, 33, 4, 0.05f, false, true  }); // fewer visible cells than picks
        run(backend.get(), { 65536, 33, 33, 4, 0.02f, false, true  });
        run(backend.get(), { 65536, 33, 33, 4, 0.13f, false, false }); // about as many
    }
    printf("%d ok, %d failed, %d devices\n", n_ok, n_fail, n_dev);
    return n_fail == 0 ? 0 : 1;
}
