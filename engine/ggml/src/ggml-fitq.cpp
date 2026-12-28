#include "ggml-fitq.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

static int fitq_coarse_words(const ggml_fitq_code * c, int n_steps) {
    return (n_steps*c->ks + 31)/32;
}

const ggml_fitq_code * ggml_fitq_code_of(ggml_type type) {
    const int i = (int) type - (int) GGML_TYPE_FQ0P5;
    return i >= 0 && i < GGML_FITQ_N_CODES ? &ggml_fitq_codes[i] : nullptr;
}

void ggml_fitq_to_float(ggml_type type, const void * w, const float * scale, int64_t n_rows, int64_t n_per_row, float * dst) {
    const ggml_fitq_code * c = ggml_fitq_code_of(type);
    GGML_ASSERT(c && n_rows%16 == 0 && n_per_row%16 == 0);
    const uint32_t * tile = (const uint32_t *) w;
    uint8_t q[256];
    for (int64_t r0 = 0; r0 < n_rows; r0 += 16) {
        for (int64_t c0 = 0; c0 < n_per_row; c0 += 16, tile += c->words) {
            ggml_fitq_decode(c, tile, 256, q);
            for (int i = 0; i < 256; i++) {
                const int64_t r = r0 + i/16;
                dst[r*n_per_row + c0 + i%16] = ((float) q[i] - c->centre)*c->unit*scale[r];
            }
        }
    }
}

void ggml_fitq_decode(const ggml_fitq_code * c, const uint32_t * w, int n, uint8_t * q) {
    const int n_steps = n/c->v;
    const int n_bits  = n_steps*c->ks;
    const uint32_t * fine = w + fitq_coarse_words(c, n_steps);
    for (int t = 0; t < n_steps; t++) {
        const uint32_t s = ggml_fitq_state(w, t, c->ks, c->l, n_bits);
        const uint32_t f = ggml_fitq_fine(fine, t, c->f_bits);
        for (int i = 0; i < c->v/4; i++) {
            const uint32_t x = ggml_fitq_coarse(s, t & 3, c->mode, i, ggml_fitq_k0, ggml_fitq_k1);
            for (int e = 0; e < 4; e++) {
                *q++ = (uint8_t) (c->sc*((x >> 8*e) & 0xFF) + c->delta*((f >> 8*e) & 0xFF));
            }
        }
    }
}

namespace {

// one way through the steps. The state group: the bits that the
// next state takes over
struct fitq_search {
    struct cand { float cost; uint32_t state; int32_t from; };

    const ggml_fitq_code * c;
    const float * x;
    const float * weight;
    int n_steps;
    int n_keep;

    std::vector<std::vector<cand>> steps; // survivors of each step
    std::vector<uint32_t> path;           // state of each step

    // the error of each coarse value for a weight, with its best
    // fine value
    void errors(float v, float * err) const {
        for (int k = 0; k <= c->max_c; k++) {
            float best = std::numeric_limits<float>::max();
            for (int f = 0; f < 1 << c->f_bits; f++) {
                const float d = v - ((float) (c->sc*k + c->delta*f) - c->centre)*c->unit;
                best = std::min(best, d*d);
            }
            err[k] = best;
        }
    }

    // the steps begin at step roll of the tile. end: the group
    // after the last step must be start
    float run(int roll, uint32_t start, bool end) {
        const int      lg     = c->l - c->ks;
        const uint32_t mask_l = c->l == 32 ? 0xFFFFFFFFu : (1u << c->l) - 1;
        const uint32_t mask_g = (1u << lg) - 1;
        std::vector<cand> now = { { 0.0f, start & mask_g, -1 } };
        std::vector<cand> all;
        std::vector<float> err(c->v*(c->max_c + 1));
        steps.assign(n_steps, {});
        for (int i = 0; i < n_steps; i++) {
            const int t = (i + roll)%n_steps;
            for (int v = 0; v < c->v; v++) {
                float * e = err.data() + v*(c->max_c + 1);
                errors(x[t*c->v + v], e);
                for (int k = 0; weight && k <= c->max_c; k++) {
                    e[k] *= weight[(t*c->v + v) & 15];
                }
            }
            // the last steps have to write the bits of the start
            int      n_fixed = 0;
            uint32_t fixed   = 0;
            const int rest = (n_steps - 1 - i)*c->ks;
            if (end && rest < lg) {
                n_fixed = std::min(lg - rest, c->ks);
                fixed   = (start >> rest) & ((1u << n_fixed) - 1);
            }
            all.clear();
            for (size_t j = 0; j < now.size(); j++) {
                for (uint32_t k = 0; k < 1u << (c->ks - n_fixed); k++) {
                    const uint32_t s = ((now[j].state << c->ks) | (k << n_fixed) | fixed) & mask_l;
                    float cost = now[j].cost;
                    for (int q = 0; q < c->v/4; q++) {
                        const uint32_t cw = ggml_fitq_coarse(s, t & 3, c->mode, q, ggml_fitq_k0, ggml_fitq_k1);
                        for (int e = 0; e < 4; e++) {
                            cost += err[(4*q + e)*(c->max_c + 1) + ((cw >> 8*e) & 0xFF)];
                        }
                    }
                    all.push_back({ cost, s, (int32_t) j });
                }
            }
            const auto better = [](const cand & a, const cand & b) { return a.cost < b.cost || (a.cost == b.cost && a.state < b.state); };
            // of the ones with the same group only the best goes on
            std::sort(all.begin(), all.end(), [&](const cand & a, const cand & b) {
                const uint32_t ga = a.state & mask_g, gb = b.state & mask_g;
                return ga != gb ? ga < gb : better(a, b);
            });
            all.erase(std::unique(all.begin(), all.end(), [&](const cand & a, const cand & b) { return (a.state & mask_g) == (b.state & mask_g); }), all.end());
            if ((int) all.size() > n_keep) {
                std::nth_element(all.begin(), all.begin() + n_keep, all.end(), better);
                all.resize(n_keep);
            }
            steps[i] = all;
            now = all;
            for (auto & s : now) {
                s.state &= mask_g;
            }
        }
        int best = 0;
        for (size_t j = 1; j < now.size(); j++) {
            best = now[j].cost < now[best].cost ? (int) j : best;
        }
        const float res = now[best].cost;
        path.resize(n_steps);
        for (int i = n_steps - 1; i >= 0; i--) {
            path[(i + roll)%n_steps] = steps[i][best].state;
            best = steps[i][best].from;
        }
        return res;
    }
};

}

float ggml_fitq_encode(const ggml_fitq_code * c, const float * x, int n, int n_keep, const float * weight, uint32_t * w) {
    const int n_steps = n/c->v;
    fitq_search s = { c, x, weight, n_steps, n_keep, {}, {} };
    // first from the middle, to see with which bits the tile
    // begins best
    s.run(n_steps/2, 0, false);
    const uint32_t start = s.path[n_steps - 1] & ((1u << (c->l - c->ks)) - 1);
    const float res = s.run(0, start, true);

    const int n_words = fitq_coarse_words(c, n_steps);
    std::memset(w, 0, (n_words + n*c->f_bits/32)*sizeof(uint32_t));
    uint32_t * fine = w + n_words;
    for (int t = 0; t < n_steps; t++) {
        const uint32_t bits = s.path[t] & ((1u << c->ks) - 1);
        for (int b = 0; b < c->ks; b++) {
            const int at = t*c->ks + b;
            w[at >> 5] |= ((bits >> (c->ks - 1 - b)) & 1u) << (31 - (at & 31));
        }
        if (c->f_bits == 0) {
            continue;
        }
        const uint32_t cw = ggml_fitq_coarse(s.path[t], t & 3, c->mode, 0, ggml_fitq_k0, ggml_fitq_k1);
        for (int e = 0; e < 4; e++) {
            const float v = x[t*c->v + e];
            float best = std::numeric_limits<float>::max();
            uint32_t f_best = 0;
            for (int f = 0; f < 1 << c->f_bits; f++) {
                const float d = v - ((float) (c->sc*((cw >> 8*e) & 0xFF) + c->delta*f) - c->centre)*c->unit;
                if (d*d < best) {
                    best   = d*d;
                    f_best = f;
                }
            }
            if (c->f_bits == 1) {
                fine[t >> 3] |= f_best << (8*e + (t & 7));
            } else if (c->f_bits == 2) {
                fine[t >> 2] |= f_best << (8*e + 2*(t & 3));
            } else if (c->f_bits == 4) {
                fine[t >> 1] |= f_best << (8*e + 4*(t & 1));
            } else {
                uint32_t * u = fine + 3*(t >> 3);
                const int i = t & 7;
                if (i < 6) {
                    u[i >> 1] |= f_best << (8*e + 3*(i & 1));
                } else if (i == 6) {
                    u[0] |= (f_best & 3) << (8*e + 6);
                    u[1] |= (f_best >> 2) << (8*e + 6);
                } else {
                    u[1] |= (f_best & 1) << (8*e + 7);
                    u[2] |= (f_best >> 1) << (8*e + 6);
                }
            }
        }
    }
    return res;
}
