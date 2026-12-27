// Bit comparisons of the delta net op on one backend, with fixed random inputs.
//   gdn-check [ROCm0]
// GGML_GDN_N_STEP=0 checks today's kernel, GGML_GDN_JOINED=0 "skip", neither "joined".
//   1. Nano's native 128x64 state against columns 0-63 of the padded 128x128 state
//   2. replaying pending tokens and then running new ones, against running all of them directly
// Exit code 0: no bit differs.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

typedef std::vector<float> vec;
static ggml_backend_t be;
static int n_same = 0, n_diff = 0;

struct inputs { int H, Sk, Sv, T; vec q, k, v, g, b, s; }; // T: steps, 3 per token
struct outputs { vec y, s; };                              // the output of each token's last step, and the state

static inputs generate(int H, int Sk, int Sv, int live, int T, int seed) {
    inputs r{H, Sk, Sv, T, vec(Sk*H*T), vec(Sk*H*T), vec(Sv*H*T), vec(H*T), vec(H*T), vec(Sk*Sv*H)};
    std::mt19937 rng(seed);
    // not std::uniform_real_distribution: it differs between standard libraries
    auto p = [&] { return (rng() >> 8) / 16777216.0f; };
    auto u = [&] { return 2*p() - 1; };
    for (int t = 0; t < T; t++) for (int h = 0; h < H; h++) {
        for (vec * x : {&r.q, &r.k}) {
            float * d = x->data() + (size_t) (t*H + h)*Sk;
            float n = 0;
            for (int i = 0; i < Sk; i++) { d[i] = u(); n += d[i]*d[i]; }
            for (int i = 0; i < Sk; i++) d[i] = x == &r.q && t % 3 != 2 ? 0.0f : d[i]/sqrtf(n);
        }
        for (int i = 0; i < live; i++) r.v[(size_t) (t*H + h)*Sv + i] = 3*u();
        r.g[t*H + h] = t % 3 ? 0.0f : -0.2f*p();
        r.b[t*H + h] = p();
    }
    for (int h = 0; h < H; h++) for (int c = 0; c < live; c++) for (int i = 0; i < Sk; i++) r.s[(size_t) (h*Sv + c)*Sk + i] = u();
    return r;
}

// the first M steps of `in` are pending, in rows with room for `room` steps, the next T are new
static outputs run(const inputs & in, int M, int room, int T, bool keep) {
    const int H = in.H, Sk = in.Sk, Sv = in.Sv;
    ggml_context * c = ggml_init({ ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true });
    auto nt = [&](int a, int b, int d) { return ggml_new_tensor_4d(c, GGML_TYPE_F32, a, b, d, 1); };
    auto * q = nt(Sk, H, T); auto * k = nt(Sk, H, T); auto * v = nt(Sv, H, T); auto * g = nt(1, H, T); auto * b = nt(1, H, T);
    auto * s = nt(Sk, Sv, H);
    ggml_tensor * pk = nullptr, * pv = nullptr, * pgb = nullptr, * nr = nullptr;
    if (room) { pk = nt(Sk, H, room); pv = nt(Sv, H, room); pgb = nt(1, H, 2*room); nr = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1); }
    auto * o = ggml_gated_delta_net_ext(c, q, k, v, g, b, s, pk, pv, pgb, nr, keep);
    ggml_gated_delta_net_set_n_step(o, 3);
    if (!ggml_backend_supports_op(be, o)) { printf("NOT SUPPORTED by this backend: %d x %d. The model would run it on the CPU.\n", Sk, Sv); exit(2); }
    auto * gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, o);
    auto * buf = ggml_backend_alloc_ctx_tensors(c, be);
    auto set = [&](ggml_tensor * t, const vec & x, int row) { ggml_backend_tensor_set(t, x.data() + (size_t) M*row, 0, ggml_nbytes(t)); };
    set(q, in.q, Sk*H); set(k, in.k, Sk*H); set(v, in.v, Sv*H); set(g, in.g, H); set(b, in.b, H); set(s, in.s, 0);
    if (room) {
        // rejected rows hold 7, so that reading them would show
        auto pad = [&](const vec & x, int row) { vec r((size_t) room*row, 7.0f); std::copy(x.begin(), x.begin() + (size_t) M*row, r.begin()); return r; };
        const vec a = pad(in.k, Sk*H), d = pad(in.v, Sv*H), f = pad(in.b, H);
        vec e = pad(in.g, H);
        e.insert(e.end(), f.begin(), f.end());
        ggml_backend_tensor_set(pk, a.data(), 0, ggml_nbytes(pk));
        ggml_backend_tensor_set(pv, d.data(), 0, ggml_nbytes(pv));
        ggml_backend_tensor_set(pgb, e.data(), 0, ggml_nbytes(pgb));
        const int32_t m = M;
        ggml_backend_tensor_set(nr, &m, 0, sizeof(m));
    }
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); exit(2); }
    vec all(ggml_nelements(o));
    ggml_backend_tensor_get(o, all.data(), 0, ggml_nbytes(o));
    outputs r;
    for (int t = 2; t < T; t += 3) r.y.insert(r.y.end(), all.begin() + (size_t) t*Sv*H, all.begin() + (size_t) (t + 1)*Sv*H);
    r.s.assign(all.begin() + (size_t) T*Sv*H, all.end());
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    return r;
}

static void compare(const char * what, const vec & a, const vec & b) {
    size_t n = a.size() == b.size() ? 0 : 1;
    double e = 0, r = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); i++) {
        n += memcmp(&a[i], &b[i], 4) != 0;
        e += pow((double) a[i] - b[i], 2);
        r += pow((double) b[i], 2);
    }
    (n ? n_diff : n_same)++;
    // NaN must not pass as identical
    if (n || !(e/r >= 0)) printf("  DIFFERENT  %-52s %zu of %zu values, NMSE %.1e\n", what, n, a.size(), e/r);
}

// the first `live` of Sv columns, with n values per column
static vec columns(const vec & x, int n, int Sv, int live) {
    vec r;
    for (size_t i = 0; i < x.size(); i++) if ((int) ((i/n) % Sv) < live) r.push_back(x[i]);
    return r;
}

int main(int argc, char ** argv) {
    const char * name = argc > 1 ? argv[1] : "ROCm0";
    ggml_backend_load_all();
    be = ggml_backend_init_by_name(name, nullptr);
    if (!be) { printf("no backend %s\n", name); return 2; }
    char s[96];
    for (int N : {1, 2, 5, 64, 512}) {
        const outputs a = run(generate(24, 128, 128, 64, 3*N, 11), 0, 0, 3*N, false);
        const outputs b = run(generate(24, 128,  64, 64, 3*N, 11), 0, 0, 3*N, false);
        snprintf(s, sizeof(s), "native vs padded, output, %d tokens", N); compare(s, b.y, columns(a.y, 1, 128, 64));
        snprintf(s, sizeof(s), "native vs padded, state, %d tokens",  N); compare(s, b.s, columns(a.s, 128, 128, 64));
    }
    for (int room : {1, 2, 4}) for (int M = 0; M <= room; M++) for (int N : {1, 2, 5}) {
        const inputs in = generate(24, 128, 64, 64, 3*(M + N), 5 + M);
        const outputs d = run(in, 0, 0, 3*(M + N), false);
        const outputs r = run(in, 3*M, 3*room, 3*N, false); // the state after all tokens
        const outputs h = run(in, 3*M, 3*room, 3*N, true);  // the state after the replayed ones
        const vec y(d.y.end() - r.y.size(), d.y.end());
        const vec ref = M ? run(in, 0, 0, 3*M, false).s : in.s;
        snprintf(s, sizeof(s), "replay %d of %d, then %d, state",  M, room, N); compare(s, r.s, d.s);
        snprintf(s, sizeof(s), "replay %d of %d, then %d, output", M, room, N); compare(s, r.y, y);
        snprintf(s, sizeof(s), "replay %d of %d, then %d, output with keep", M, room, N); compare(s, h.y, y);
        snprintf(s, sizeof(s), "replay %d of %d, then %d, state with keep",  M, room, N); compare(s, h.s, ref);
    }
    printf("%s: %d comparisons identical, %d different\n", name, n_same, n_diff);
    ggml_backend_free(be);
    return n_diff ? 1 : 0;
}
