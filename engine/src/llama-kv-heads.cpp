#include "llama-kv-heads.h"

#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

//
// llama_kv_heads_profile
//

static constexpr uint32_t KV_HEADS_FIRST = 12288; // tokens, the first part
static constexpr uint32_t KV_HEADS_LONG  = 98304;
static constexpr uint32_t KV_HEADS_PAD   = 256; // rows, as the KV cache

uint32_t llama_kv_heads_params::n_rows(uint32_t window) const {
    const uint64_t n = GGML_PAD((uint64_t) window*n_seq_max + n_ubatch, KV_HEADS_PAD);
    return window == 0 || n >= kv_size ? kv_size : (uint32_t) n;
}

ggml_type llama_kv_heads_params::smaller(ggml_type type, ggml_type type_head, int64_t n_embd_head) {
    if (type_head == GGML_TYPE_COUNT || n_embd_head%ggml_blck_size(type_head) != 0) {
        return type;
    }
    return ggml_type_size(type_head)*ggml_blck_size(type) < ggml_type_size(type)*ggml_blck_size(type_head) ? type_head : type;
}

const std::vector<uint32_t> & llama_kv_heads_profile::windows() {
    static const std::vector<uint32_t> res = { 2048, 4096, 8192, 16384, 32768, 65536 };
    return res;
}

// all kernels for attention can read them
const std::vector<ggml_type> & llama_kv_heads_profile::types() {
    static const std::vector<ggml_type> res = { GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_Q4_0 };
    return res;
}

// the last quarter of a chat of 16K, 32K, 64K... tokens
uint32_t llama_kv_heads_profile::part_of(uint32_t n_past) {
    uint32_t res = 0;
    for (uint32_t n = KV_HEADS_FIRST; n <= n_past && n < (1u << 30); n *= 2) {
        res = n;
    }
    return res;
}

// the last quarter of the longest chats. What holds for 128K
// tokens is taken for more
uint32_t llama_kv_heads_profile::part_for(uint32_t kv_size) {
    return std::clamp(part_of((uint32_t) ((uint64_t) kv_size*3/4)), KV_HEADS_FIRST, KV_HEADS_LONG);
}

// the same for all quantizations of a model
std::string llama_kv_heads_profile::model_id(const llama_model & model) {
    return format("%s-%u-%u-%" PRIu64, llm_arch_name(model.arch), model.hparams.n_layer_all, model.hparams.n_embd, model.n_elements());
}

bool llama_kv_heads_profile::load(const std::string & path, bool & is_new, std::string & why) {
    std::ifstream f(path);
    std::error_code ec;
    if (!f && std::filesystem::exists(path, ec)) {
        why = "it cannot be read";
        return is_new = false;
    }
    is_new = !f || f.peek() == EOF; // or empty
    if (is_new) {
        return true;
    }
    const size_t n_vars = n_variants();
    scores * cur = nullptr;
    uint32_t i_head = 0;
    std::string line;
    bool known = false;
    bool has_types = false;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string word;
        if (!(is >> word) || word[0] == '#') {
            continue;
        }
        if (word == "kv-heads") {
            int version = 0;
            known = is >> version && version == 1;
        } else if (!known) {
            why = "not a profile of KV heads";
            return false;
        } else if (word == "model") {
            std::string name;
            is >> name;
            if (!id.empty() && name != id) {
                why = "it is for another model (" + name + ")";
                return false;
            }
        } else if (word == "windows") {
            for (uint32_t w : windows()) {
                uint32_t x = 0;
                if (!(is >> x) || x != w) {
                    why = "other windows";
                    return false;
                }
            }
        } else if (word == "types") {
            for (ggml_type t : types()) {
                std::string name;
                if (!(is >> name) || name != ggml_type_name(t)) {
                    why = "other types";
                    return false;
                }
            }
            has_types = true;
        } else if (word == "keep") {
            int32_t il = -1;
            is >> il;
            std::string rule;
            bool good = il >= 0;
            while (is >> rule) {
                llama_kv_head h;
                char * end = nullptr;
                const unsigned long long n = std::strtoull(rule.c_str(), &end, 10);
                h.window = (uint32_t) n;
                good = good && end != rule.c_str() && std::isdigit(rule[0]) && n <= std::numeric_limits<uint32_t>::max();
                if (*end == '/') {
                    for (ggml_type t : types()) {
                        h.type = strcmp(end + 1, ggml_type_name(t)) == 0 ? t : h.type;
                    }
                }
                good = good && (*end == 0 || h.type != GGML_TYPE_COUNT);
                keep[il].push_back(h);
            }
            if (!good || keep[il].empty()) {
                why = "a bad line: " + line;
                return false;
            }
        } else if (word == "part" && !has_types) {
            why = "no types";
            return false;
        } else if (word == "part") {
            uint32_t part = 0;
            int32_t  il   = -1;
            scores s;
            if (!(is >> part >> il >> s.n_head >> s.n_head_kv >> s.n_queries) || part == 0 || part != part_of(part) || il < 0 ||
                    s.n_head == 0 || s.n_head > 4096 || s.n_head_kv == 0 || s.n_head%s.n_head_kv != 0 ||
                    s.n_queries == 0 || (cur && i_head < cur->n_head)) {
                why = "a bad line: " + line;
                return false;
            }
            s.sums.assign(n_vars*s.n_head, 0.0);
            s.low .assign(n_vars*s.n_head, 0);
            cur = &(parts[part][il] = std::move(s));
            i_head = 0;
        } else if (word == "head") {
            uint32_t h = 0;
            if (!cur || !(is >> h) || h != i_head || h >= cur->n_head) {
                why = "a bad line: " + line;
                return false;
            }
            for (size_t w = 0; w < n_vars; w++) {
                double   mean = 0.0;
                uint64_t low  = 0;
                if (!(is >> mean >> low) || !(std::fabs(mean) < 1.00001)) {
                    why = "a bad line: " + line;
                    return false;
                }
                cur->sums[h*n_vars + w] = mean*cur->n_queries;
                cur->low [h*n_vars + w] = low;
            }
            i_head++;
        }
    }
    if (!known) {
        why = "not a profile of KV heads";
    } else if (cur && i_head < cur->n_head) {
        why = "its end is missing";
        return false;
    }
    return known;
}

bool llama_kv_heads_profile::save(const std::string & path) const {
    const size_t n_vars = n_variants();
    const std::string path_new = path + ".new";
    bool ok = false;
    {
        std::ofstream f(path_new);
        if (!f) {
            return false;
        }
        f << "kv-heads 1\n";
        f << "model " << id << "\n";
        f << "windows";
        for (uint32_t w : windows()) {
            f << " " << w;
        }
        f << "\ntypes";
        for (ggml_type t : types()) {
            f << " " << ggml_type_name(t);
        }
        f << "\n# by hand: keep LAYER TOKENS[/TYPE]..., for each KV head or\n";
        f << "# one for all of them, 0 = all tokens\n";
        for (const auto & [il, heads] : keep) {
            f << "keep " << il;
            for (const auto & h : heads) {
                f << " " << h.window << (h.type == GGML_TYPE_COUNT ? "" : "/") << (h.type == GGML_TYPE_COUNT ? "" : ggml_type_name(h.type));
            }
            f << "\n";
        }
        f << "# part TOKENS LAYER HEADS KV-HEADS QUERIES, then for each\n";
        f << "# head, window and type: mean cosine, queries below 0.9\n";
        for (const auto & [part, layers] : parts) {
            for (const auto & [il, s] : layers) {
                f << "part " << part << " " << il << " " << s.n_head << " " << s.n_head_kv << " " << s.n_queries << "\n";
                for (uint32_t h = 0; h < s.n_head; h++) {
                    f << "head " << h;
                    for (size_t w = 0; w < n_vars; w++) {
                        f << format(" %.6f %" PRIu64, s.sums[h*n_vars + w]/s.n_queries, s.low[h*n_vars + w]);
                    }
                    f << "\n";
                }
            }
        }
        f.flush();
        ok = f.good();
    }
    if (!ok || std::rename(path_new.c_str(), path.c_str()) != 0) {
        std::remove(path_new.c_str());
        return false;
    }
    return true;
}

bool llama_kv_heads_profile::check(const llama_hparams & hparams, std::string & why) const {
    const auto n_head_kv = [&](int32_t il) {
        return il >= 0 && (uint32_t) il < hparams.n_layer_all ? hparams.n_head_kv(il) : 0;
    };
    for (const auto & [il, heads] : keep) {
        const uint32_t n = n_head_kv(il);
        if (n == 0 || (heads.size() != 1 && heads.size() != n)) {
            why = n == 0 ? format("the model has no KV heads in layer %d", il) : format("layer %d has %u KV heads, not %zu", il, n, heads.size());
            return false;
        }
    }
    for (const auto & [part, layers] : parts) {
        for (const auto & [il, s] : layers) {
            if (n_head_kv(il) != s.n_head_kv) {
                why = format("the model has no layer %d with %u KV heads", il, s.n_head_kv);
                return false;
            }
        }
    }
    return true;
}

void llama_kv_heads_profile::add(int32_t il, const float * stats, int64_t n_head, int64_t n_head_kv, const std::vector<uint32_t> & n_past) {
    const int64_t n_vars = (int64_t) n_variants();
    const int64_t n_all  = (int64_t) n_past.size();
    for (int64_t q = 0; q < n_all; q++) {
        const uint32_t part = part_of(n_past[q]);
        if (part == 0) {
            continue;
        }
        scores & s = parts[part][il];
        if (s.n_head != n_head || s.n_head_kv != n_head_kv) {
            s = {};
            s.n_head    = (uint32_t) n_head;
            s.n_head_kv = (uint32_t) n_head_kv;
            s.sums.assign(n_vars*n_head, 0.0);
            s.low .assign(n_vars*n_head, 0);
        }
        s.n_queries++;
        for (int64_t h = 0; h < n_head; h++) {
            for (int64_t w = 0; w < n_vars; w++) {
                const float * x = stats + 3*(h + n_head*(q + n_all*w));
                const double aa = x[0];
                const double ab = x[1];
                const double bb = x[2];
                double c = aa > 0.0 && bb > 0.0 ? ab/std::sqrt(aa*bb) : aa == bb ? 1.0 : 0.0;
                c = std::isfinite(c) ? std::min(c, 1.0) : 0.0;
                s.sums[h*n_vars + w] += c;
                s.low [h*n_vars + w] += c < 0.9;
            }
        }
    }
}

uint64_t llama_kv_heads_profile::n_queries(uint32_t part) const {
    const auto it = parts.find(part);
    uint64_t res = std::numeric_limits<uint64_t>::max();
    if (it == parts.end() || it->second.empty()) {
        return 0;
    }
    for (const auto & [il, s] : it->second) {
        res = std::min(res, s.n_queries);
    }
    return res;
}

uint64_t llama_kv_heads_profile::n_queries_from(uint32_t part) const {
    uint64_t res = 0;
    for (const auto & p : parts) {
        res = p.first >= part ? std::max(res, n_queries(p.first)) : res;
    }
    return res;
}

llama_kv_heads_map llama_kv_heads_profile::choose(const llama_kv_heads_params & params, const n_embd_head_t & n_embd_head, float score, uint32_t & from) const {
    from = 0;
    if (!keep.empty()) {
        return keep;
    }
    // the last quarter of the longest chats, or the nearest part.
    // What holds for 128K tokens is taken for more
    const uint32_t want = part_of((uint32_t) ((uint64_t) params.kv_size*3/4));
    for (const auto & [part, layers] : parts) {
        if (n_queries(part) >= min_queries && part >= part_for(params.kv_size) && (from == 0 || part <= want)) {
            from = part;
        }
    }
    if (from == 0) {
        return {};
    }
    // what a KV head can have. -1 = all tokens, or all bits
    struct rule {
        int64_t window;
        int64_t type;
        double  size;
    };
    struct layer_rules {
        int32_t             il;
        std::vector<rule>   rules;
        std::vector<double> loss; // [rule][KV head], of its queries
    };
    const int64_t n_windows = (int64_t) windows().size();
    const int64_t n_vars    = (int64_t) n_variants();
    std::vector<layer_rules> layers;
    double n_heads = 0.0;
    for (const auto & layer : parts.at(from)) {
        const auto & s = layer.second;
        const auto [n_embd_k, n_embd_v] = n_embd_head(layer.first);
        const uint32_t n_group = s.n_head/s.n_head_kv;
        layer_rules l = { layer.first, {}, {} };
        for (int64_t it = -1; it < (int64_t) types().size(); it++) {
            const ggml_type type   = it < 0 ? GGML_TYPE_COUNT : types()[it];
            const ggml_type type_k = llama_kv_heads_params::smaller(params.type_k, type, n_embd_k);
            const ggml_type type_v = llama_kv_heads_params::smaller(params.type_v, type, n_embd_v);
            if (it >= 0 && type_k == params.type_k && type_v == params.type_v) {
                continue;
            }
            const double size_row = (double) (ggml_row_size(type_k, n_embd_k) + ggml_row_size(type_v, n_embd_v));
            for (int64_t iw = -1; iw < n_windows; iw++) {
                const uint32_t n_rows = params.n_rows(iw < 0 ? 0 : windows()[iw]);
                if (iw < 0 || n_rows < params.kv_size) {
                    l.rules.push_back({ iw, it, size_row*n_rows });
                }
            }
        }
        for (uint32_t h = 0; h < s.n_head_kv; h++) {
            for (const rule & r : l.rules) {
                double loss = 0.0;
                for (uint32_t i = 0; i < n_group; i++) {
                    const double * sums = s.sums.data() + (h*n_group + i)*n_vars;
                    loss += r.window < 0 ? 0.0 : window_loss*(1.0 - sums[r.window]/s.n_queries);
                    loss += r.type   < 0 ? 0.0 : 1.0 - sums[n_windows + r.type]/s.n_queries;
                }
                l.loss.push_back(loss);
            }
        }
        n_heads += s.n_head;
        layers.push_back(std::move(l));
    }
    // the least size + price*loss, returns the mean loss
    const auto pick = [&](double price, llama_kv_heads_map & res) {
        res.clear();
        double sum = 0.0;
        for (const layer_rules & l : layers) {
            const size_t n  = l.rules.size();
            const size_t nh = l.loss.size()/n;
            std::vector<double> cost(n); // up to this head
            std::vector<size_t> prev(n*nh);
            for (size_t h = 0; h < nh; h++) {
                const size_t best = std::min_element(cost.begin(), cost.end()) - cost.begin();
                const double other = cost[best] + (h > 0 ? run_size : 0.0);
                for (size_t r = 0; r < n; r++) {
                    const bool same = cost[r] <= other;
                    prev[h*n + r] = same ? r : best;
                    cost[r] = (same ? cost[r] : other) + l.rules[r].size + price*l.loss[h*n + r];
                }
            }
            std::vector<llama_kv_head> heads(nh);
            bool any = false;
            size_t r = std::min_element(cost.begin(), cost.end()) - cost.begin();
            for (size_t h = nh; h-- > 0; r = prev[h*n + r]) {
                heads[h].window = l.rules[r].window < 0 ? 0 : windows()[l.rules[r].window];
                heads[h].type   = l.rules[r].type   < 0 ? GGML_TYPE_COUNT : types()[l.rules[r].type];
                any = any || l.rules[r].window >= 0 || l.rules[r].type >= 0;
                sum += l.loss[h*n + r];
            }
            if (any) {
                res.emplace(l.il, std::move(heads));
            }
        }
        return sum/n_heads;
    };
    // the lowest price, in bytes, that keeps the score
    const double max_loss = 1.0 - (double) score;
    double low  = 1.0;
    double high = 1e18;
    llama_kv_heads_map res;
    if (pick(high, res) > max_loss) {
        return {};
    }
    for (int i = 0; i < 64; i++) {
        const double mid = std::sqrt(low*high);
        llama_kv_heads_map cur;
        if (pick(mid, cur) <= max_loss) {
            high = mid;
            res  = std::move(cur);
        } else {
            low = mid;
        }
    }
    return res;
}

//
// llama_kv_heads
//

static constexpr size_t KV_HEADS_COPY = 32u << 20;

size_t llama_kv_heads_params::ram(const std::vector<llama_kv_head> & heads, int64_t n_embd_k, int64_t n_embd_v) const {
    size_t res = 0;
    for (const auto & h : heads) {
        res += !cuts(h) ? 0 : ggml_row_size(smaller(type_k, h.type, n_embd_k), n_embd_k) + ggml_row_size(smaller(type_v, h.type, n_embd_v), n_embd_v);
    }
    return res*kv_size;
}

const char * llama_kv_heads::missing(const llama_hparams & hparams, ggml_type type_k, ggml_type type_v, bool v_trans, uint32_t n_stream) {
    return
        ggml_needs_scale(type_k) ||
        ggml_needs_scale(type_v) ? "it needs K and V without scales (--cache-type-k, --cache-type-v)" :
        v_trans                  ? "it needs Flash Attention" :
        n_stream != 1            ? "it needs one KV cache for all chats (--kv-unified)" :
        hparams.is_mla()         ? "the heads of this model share their keys and values" :
        hparams.use_alibi || hparams.n_rel_attn_bkts > 0 ? "the heads of this model weigh distances by their number" : nullptr;
}

llama_kv_heads::llama_kv_heads(const llama_model & model, const llama_hparams & hparams, const llama_kv_heads_map & keep,
        const llama_kv_heads_params & params, bool offload, bool no_alloc) : params(params), bufs(no_alloc) {
    const uint32_t kv_size = params.kv_size;

    std::map<uint32_t, int32_t> group_of; // [window]
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;

    size_t n_tensors = 0;
    for (const auto & [il, heads] : keep) {
        n_tensors += 2*heads.size();
    }

    for (const auto & [il, heads] : keep) {
        const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
        const int64_t n_embd_head_v = hparams.n_embd_head_v(il);
        GGML_ASSERT(heads.size() == hparams.n_head_kv(il));

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        if (offload) {
            auto * dev_layer = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev_layer);
            dev  = dev ? dev : dev_layer;
        }
        auto & ctx = ctx_map[buft];
        if (!ctx) {
            ggml_init_params ip = { n_tensors*ggml_tensor_overhead(), nullptr, true };
            ctx.reset(ggml_init(ip));
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for the KV heads");
            }
        }

        auto & rs = runs[il];
        for (size_t h = 0; h < heads.size(); h++) {
            const uint32_t window = params.cuts(heads[h]) ? heads[h].window : 0;
            const bool     small  = params.shrinks(heads[h], n_embd_head_k, n_embd_head_v);
            const ggml_type type  = small ? heads[h].type : GGML_TYPE_COUNT;
            const auto [it, is_new] = group_of.emplace(window, (int32_t) groups.size());
            if (is_new) {
                groups.emplace_back();
                groups.back().window = window;
                groups.back().n_rows = params.n_rows(window);
            }
            if (rs.empty() || rs.back().group != it->second || rs.back().type != type) {
                rs.push_back({ il, (int32_t) h, 0, it->second, type, nullptr, nullptr, 0 });
            }
            rs.back().n++;
            st.n_heads++;
            st.n_heads_cut   += window > 0;
            st.n_heads_small += small;
        }
        for (auto & r : rs) {
            auto & g = groups[r.group];
            r.k = ggml_new_tensor_2d(ctx.get(), llama_kv_heads_params::smaller(params.type_k, r.type, n_embd_head_k), n_embd_head_k*r.n, g.n_rows);
            r.v = ggml_new_tensor_2d(ctx.get(), llama_kv_heads_params::smaller(params.type_v, r.type, n_embd_head_v), n_embd_head_v*r.n, g.n_rows);
            ggml_format_name(r.k, "cache_k_l%d_h%d", il, r.first);
            ggml_format_name(r.v, "cache_v_l%d_h%d", il, r.first);
            if (g.window > 0) {
                r.at = g.row_ram;
                g.row_ram += r.k->nb[1] + r.v->nb[1];
            }
            st.size_gpu  += ggml_nbytes(r.k) + ggml_nbytes(r.v);
            st.size_full += (ggml_row_size(params.type_k, r.k->ne[0]) + ggml_row_size(params.type_v, r.v->ne[0]))*kv_size;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = bufs.emplace(std::move(ctx), buft, "kv heads");
        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf),
                (no_alloc ? st.size_gpu : ggml_backend_buffer_get_size(buf))/1024.0/1024.0);
    }

    ggml_init_params ip = { 2*runs.size()*ggml_tensor_overhead(), nullptr, true };
    ctx_likes.reset(ggml_init(ip));
    for (const auto & [il, rs] : runs) {
        for (bool is_v : { false, true }) {
            const ggml_tensor * t = is_v ? rs[0].v : rs[0].k;
            ggml_tensor * like = ggml_new_tensor_2d(ctx_likes.get(), is_v ? params.type_v : params.type_k,
                    is_v ? hparams.n_embd_v_gqa(il) : hparams.n_embd_k_gqa(il), kv_size);
            like->buffer = t->buffer;
            like->data   = t->data;
            likes[il][is_v] = like;
        }
    }

    of_group.resize(groups.size());
    for (const auto & [il, rs] : runs) {
        for (const auto & r : rs) {
            of_group[r.group].push_back(&r);
        }
    }

    same_pos.resize(LLAMA_MAX_SEQ);
    size_t row_max = 0;
    for (auto & g : groups) {
        if (g.window == 0) {
            continue;
        }
        g.cell .assign(g.n_rows, -1);
        g.fresh.assign(g.n_rows, 0);
        g.row  .assign(kv_size, -1);
        g.saved.assign(kv_size, 0);
        g.low  .assign(LLAMA_MAX_SEQ, 0);
        if (!no_alloc) {
            // Linux gives the pages when they are written
            g.ram.reset(new uint8_t[g.row_ram*kv_size]);
        }
        st.size_ram += g.row_ram*kv_size;
        row_max = std::max(row_max, g.row_ram);

        LLAMA_LOG_INFO("%s: the last %6u tokens of a chat: %5.2f KiB per token, %u rows\n", __func__, g.window, g.row_ram/1024.0, g.n_rows);
    }

    if (row_max > 0 && !no_alloc) {
        size_copy = std::max(row_max, std::min(row_max*std::max(params.n_ubatch, 1u), KV_HEADS_COPY));
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        buf_copy.reset(ggml_backend_buft_alloc_buffer(buft ? buft : ggml_backend_cpu_buffer_type(), size_copy));
        if (!buf_copy) {
            throw std::runtime_error("failed to allocate the buffer for the copies of the KV heads");
        }
    }

    LLAMA_LOG_INFO("%s: %u of %u KV heads keep a window on the GPU, %u have fewer bits: %.2f instead of %.2f MiB, up to %.2f MiB in RAM\n", __func__,
            st.n_heads_cut, st.n_heads, st.n_heads_small, st.size_gpu/1024.0/1024.0, st.size_full/1024.0/1024.0, st.size_ram/1024.0/1024.0);
}

uint32_t llama_kv_heads::get_n_rows(int32_t g) const {
    return std::min(groups[g].n_rows, std::max(KV_HEADS_PAD, GGML_PAD(groups[g].n_used, KV_HEADS_PAD)));
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_heads::memory_breakdown() const {
    auto res = bufs.memory_breakdown();
    if (st.size_ram > 0) {
        res[ggml_backend_cpu_buffer_type()] += st.size_ram;
    }
    return res;
}

void llama_kv_heads::clear() {
    for (auto & g : groups) {
        std::fill(g.cell .begin(), g.cell .end(), -1);
        std::fill(g.row  .begin(), g.row  .end(), -1);
        std::fill(g.saved.begin(), g.saved.end(), 0);
        std::fill(g.fresh.begin(), g.fresh.end(), 0);
        std::fill(g.low  .begin(), g.low  .end(), 0);
        g.idxs.clear();
        g.n_used = 0;
        g.hand   = 0;
    }
    std::fill(same_pos.begin(), same_pos.end(), shared());
}

void llama_kv_heads::changed(llama_seq_id seq_id) {
    for (auto & g : groups) {
        if (g.window > 0) {
            g.low[seq_id] = std::numeric_limits<llama_pos>::max();
        }
    }
    same_pos[seq_id].n = -1;
}

std::vector<llama_kv_heads::chat> llama_kv_heads::get_chats(const llama_ubatch & ubatch, const llama_kv_cells & cells) {
    std::vector<chat> res(ubatch.n_seqs_unq);
    for (uint32_t s = 0; s < ubatch.n_seqs_unq; s++) {
        res[s] = { ubatch.seq_id_unq[s], std::numeric_limits<llama_pos>::max(), 0, 0 };
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; j++) {
            chat & c = res[ubatch.seq_idx[ubatch.seq_id[i][j]]];
            c.first = std::min(c.first, ubatch.pos[i]);
            c.n_new++;
        }
    }
    for (const auto & c : res) {
        shared & same = same_pos[c.id];
        const auto & sp = cells.seq_pos_get(c.id);
        const bool all = same.n < 0 || sp.size() <= c.n_new;
        same = all ? shared() : same;
        // only from the first new position on, it can have older
        // tokens: an image can need several passes
        int64_t n = 0;
        for (auto it = sp.rbegin(); it != sp.rend() && (all || it->first >= c.first); ) {
            const llama_pos pos = it->first;
            if (++it != sp.rend() && it->first == pos) {
                same.last = std::max(same.last, pos);
                n++;
            }
        }
        same.n += all ? n : std::min<int64_t>(n, c.n_new);
    }
    return res;
}

void llama_kv_heads::set_low(std::vector<chat> & chats, const llama_ubatch & ubatch, const llama_kv_cells & cells, const group & g) const {
    // rows for the older tokens of each chat
    const size_t n_old = (g.n_rows - std::min(g.n_rows, ubatch.n_tokens))/chats.size();
    for (auto & c : chats) {
        c.low = std::max<llama_pos>(0, c.first - (llama_pos) g.window + 1);
        // the tokens of an image share positions: the window has
        // more tokens than rows, the oldest ones have to go
        const auto & sp   = cells.seq_pos_get(c.id);
        const auto & same = same_pos[c.id];
        size_t n = n_old + c.n_new;
        if (same.last < c.low || sp.size() <= n || sp.rbegin()->first - c.low + 1 + same.n <= (int64_t) n) {
            continue;
        }
        // more tokens than rows, the oldest ones have to go
        for (auto it = sp.rbegin(); it != sp.rend() && it->first >= c.low; ++it) {
            if (n-- == 0) {
                c.low = it->first + 1;
                break;
            }
        }
    }
}

bool llama_kv_heads::is_needed(const std::vector<chat> & chats, const llama_kv_cells & cells, uint32_t c) const {
    const llama_pos pos = cells.pos_get(c);
    for (const auto & s : chats) {
        if (pos >= s.low && cells.seq_has(c, s.id)) {
            return true;
        }
    }
    return false;
}

// in the window of any chat, also of the ones that wait
bool llama_kv_heads::is_wanted(const group & g, const llama_kv_cells & cells, uint32_t c) const {
    const llama_pos pos = cells.pos_get(c);
    const auto in_window = [&](llama_seq_id s) {
        return pos > cells.seq_pos_max(s) - (llama_pos) g.window;
    };
    if (cells.seq_count(c) == 1) {
        return in_window(cells.seq_get(c));
    }
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; s++) {
        if (cells.seq_has(c, s) && in_window(s)) {
            return true;
        }
    }
    return false;
}

int32_t llama_kv_heads::take_row(int32_t ig, const std::vector<chat> & chats, const llama_kv_cells & cells) {
    auto & g = groups[ig];
    for (int round = 0; round < 2; round++) {
        for (uint32_t i = 0; i < g.n_rows; i++) {
            const uint32_t r = g.hand;
            g.hand = r + 1 < g.n_rows ? r + 1 : 0;

            const int32_t c = g.cell[r];
            if (c >= 0 && !cells.is_empty(c)) {
                if (g.fresh[r] || is_needed(chats, cells, c) || (round == 0 && is_wanted(g, cells, c))) {
                    continue;
                }
                if (!g.saved[c]) {
                    // and the next ones, they follow soon
                    save_rows(ig, r, std::min(std::max(KV_HEADS_PAD, params.n_ubatch), g.n_rows - r), cells);
                }
                const llama_pos pos = cells.pos_get(c);
                for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; s++) {
                    if (cells.seq_has(c, s)) {
                        g.low[s] = std::max(g.low[s], pos + 1);
                    }
                }
            }
            if (c >= 0) {
                g.row[c] = -1;
            }
            g.cell[r] = -1;
            g.n_used  = std::max(g.n_used, r + 1);
            return (int32_t) r;
        }
    }
    GGML_ABORT("the windows of the KV heads have no free row");
}

void llama_kv_heads::load_rows(int32_t ig, const chat & s, const std::vector<chat> & chats, const llama_kv_cells & cells) {
    auto & g = groups[ig];
    if (g.low[s.id] <= s.low) {
        return;
    }
    std::vector<uint32_t> todo;
    const auto & sp = cells.seq_pos_get(s.id);
    for (auto it = sp.lower_bound({ s.low, 0 }); it != sp.end() && it->first <= s.first; ++it) {
        if (it->first == s.first && !g.saved[it->second]) {
            continue; // a new token, or an older one of its image
        }
        if (g.row[it->second] < 0) {
            GGML_ASSERT(g.saved[it->second] && "a row of the KV heads is lost");
            todo.push_back(it->second);
        }
    }
    std::vector<uint32_t> rows;
    rows.reserve(todo.size());
    for (uint32_t c : todo) {
        const int32_t r = take_row(ig, chats, cells);
        g.cell[r] = c;
        g.row [c] = r;
        rows.push_back(r);
    }
    if (!rows.empty()) {
        sync();
        std::sort(rows.begin(), rows.end());
        for (size_t i = 0; i < rows.size(); ) {
            size_t n = 1;
            while (i + n < rows.size() && rows[i + n] == rows[i] + n) {
                n++;
            }
            copy_rows(ig, rows[i], n, true);
            i += n;
        }
        st.n_loaded += rows.size();
    }
    g.low[s.id] = s.low;
}

void llama_kv_heads::save_rows(int32_t ig, uint32_t first, uint32_t n, const llama_kv_cells & cells) {
    auto & g = groups[ig];
    const auto todo = [&](uint32_t r) {
        const int32_t c = g.cell[r];
        return c >= 0 && !g.fresh[r] && !g.saved[c] && !cells.is_empty(c);
    };
    // only from the first one to the last one
    while (n > 0 && !todo(first)) {
        first++;
        n--;
    }
    while (n > 0 && !todo(first + n - 1)) {
        n--;
    }
    if (n == 0) {
        return;
    }
    sync();
    copy_rows(ig, first, n, false);
    for (uint32_t r = first; r < first + n; r++) {
        if (todo(r)) {
            g.saved[g.cell[r]] = 1;
            st.n_saved++;
        }
    }
}

void llama_kv_heads::copy_rows(int32_t ig, uint32_t first, uint32_t n, bool to_gpu) {
    auto & g = groups[ig];
    uint8_t * data = (uint8_t *) ggml_backend_buffer_get_base(buf_copy.get());
    const uint32_t n_max = (uint32_t) std::max<size_t>(1, size_copy/g.row_ram);

    // a row in RAM: K and V of each run, one after the other
    const auto host = [&](uint32_t i0, uint32_t m) {
        for (uint32_t i = 0; i < m; i++) {
            const int32_t c = g.cell[i0 + i];
            if (c < 0 || (!to_gpu && (g.fresh[i0 + i] || g.saved[c]))) {
                continue;
            }
            uint8_t * row = g.ram.get() + (size_t) c*g.row_ram;
            for (const run * r : of_group[ig]) {
                uint8_t * p = row + r->at;
                uint8_t * k = data + r->at*m + i*r->k->nb[1];
                uint8_t * v = data + (r->at + r->k->nb[1])*m + i*r->v->nb[1];
                memcpy(to_gpu ? k : p, to_gpu ? p : k, r->k->nb[1]);
                p += r->k->nb[1];
                memcpy(to_gpu ? v : p, to_gpu ? p : v, r->v->nb[1]);
            }
        }
    };

    for (uint32_t i0 = first; i0 < first + n; i0 += n_max) {
        const uint32_t m = std::min(n_max, first + n - i0);
        if (to_gpu) {
            host(i0, m);
        }
        std::vector<ggml_backend_t> used;
        for (const run * r : of_group[ig]) {
            uint8_t * p = data + r->at*m;
            for (ggml_tensor * t : { r->k, r->v }) {
                const size_t size = t->nb[1]*m;
                ggml_backend_t backend = backend_of(t);
                if (backend) {
                    if (to_gpu) {
                        ggml_backend_tensor_set_async(backend, t, p, t->nb[1]*i0, size);
                    } else {
                        ggml_backend_tensor_get_async(backend, t, p, t->nb[1]*i0, size);
                    }
                    if (std::find(used.begin(), used.end(), backend) == used.end()) {
                        used.push_back(backend);
                    }
                } else if (to_gpu) {
                    ggml_backend_tensor_set(t, p, t->nb[1]*i0, size);
                } else {
                    ggml_backend_tensor_get(t, p, t->nb[1]*i0, size);
                }
                p += size;
            }
        }
        for (ggml_backend_t backend : used) {
            ggml_backend_synchronize(backend);
        }
        if (!to_gpu) {
            host(i0, m);
        }
    }
}

ggml_backend_t llama_kv_heads::backend_of(const ggml_tensor * t) const {
    if (!sched || ggml_backend_buffer_is_host(t->buffer)) {
        return nullptr;
    }
    ggml_backend_dev_t dev_t = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); i++) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == dev_t) {
            return backend;
        }
    }
    return nullptr;
}

void llama_kv_heads::sync() const {
    if (sched) {
        ggml_backend_sched_synchronize(sched);
    }
}

void llama_kv_heads::apply(const std::vector<uint32_t> & idxs, const llama_ubatch & ubatch, const llama_kv_cells & cells, bool restore) {
    std::vector<chat> chats;
    if (!restore) {
        chats = get_chats(ubatch, cells);
    }
    for (int32_t ig = 0; ig < n_groups(); ig++) {
        auto & g = groups[ig];
        if (g.window == 0) {
            continue;
        }
        for (int32_t r : g.idxs) {
            g.fresh[r] = 0;
        }
        g.idxs.clear();

        if (restore) {
            for (uint32_t c : idxs) {
                if (g.row[c] >= 0) {
                    g.cell[g.row[c]] = -1;
                    g.row[c] = -1;
                }
                g.saved[c] = 0;
            }
            for (uint32_t s = 0; s < ubatch.n_seqs_unq; s++) {
                g.low[ubatch.seq_id_unq[s]] = std::numeric_limits<llama_pos>::max();
            }
            continue;
        }

        // the row of a cell that is used again stays
        for (uint32_t c : idxs) {
            g.saved[c] = 0;
            if (g.row[c] >= 0) {
                g.fresh[g.row[c]] = 1;
            }
        }
        set_low(chats, ubatch, cells, g);
        for (const auto & s : chats) {
            load_rows(ig, s, chats, cells);
        }
        g.idxs.reserve(idxs.size());
        for (uint32_t c : idxs) {
            int32_t r = g.row[c];
            if (r < 0) {
                r = take_row(ig, chats, cells);
                g.cell [r] = c;
                g.row  [c] = r;
                g.fresh[r] = 1;
            }
            g.idxs.push_back(r);
        }
    }
}

void llama_kv_heads::sync_rows(const llama_kv_cells & cells) {
    for (int32_t ig = 0; ig < n_groups(); ig++) {
        auto & g = groups[ig];
        if (g.window == 0) {
            continue;
        }
        for (int32_t r : g.idxs) {
            g.fresh[r] = 0;
        }
        g.idxs.clear();
        save_rows(ig, 0, g.n_used, cells);
    }
}

// a row in another number type
static void convert_row(ggml_type from, const uint8_t * src, ggml_type to, uint8_t * dst, int64_t n, std::vector<float> & tmp) {
    if (from == to) {
        memcpy(dst, src, ggml_row_size(from, n));
        return;
    }
    tmp.resize(n);
    if (from == GGML_TYPE_F32) {
        memcpy(tmp.data(), src, n*sizeof(float));
    } else {
        ggml_get_type_traits(from)->to_float(src, tmp.data(), n);
    }
    ggml_quantize_chunk(to, tmp.data(), dst, 0, 1, n, nullptr);
}

void llama_kv_heads::get_rows(int32_t il, uint32_t cell, uint32_t n, bool is_v, uint8_t * dst) const {
    const ggml_tensor * like = get_like(il, is_v);
    std::vector<uint8_t> tmp;
    std::vector<float>   val;
    for (const auto & r : runs.at(il)) {
        const auto & g = groups[r.group];
        const ggml_tensor * t = is_v ? r.v : r.k;
        const size_t nb = t->nb[1];
        const uint8_t * src = nullptr;
        size_t stride = nb;
        if (g.window == 0) {
            tmp.resize(nb*n);
            ggml_backend_tensor_get(t, tmp.data(), nb*cell, nb*n);
            src = tmp.data();
        } else {
            stride = g.row_ram;
            src    = g.ram.get() + cell*g.row_ram + r.at + (is_v ? r.k->nb[1] : 0);
        }
        for (uint32_t i = 0; i < n; i++) {
            convert_row(t->type, src + i*stride, like->type, dst + i*like->nb[1], t->ne[0], val);
        }
        dst += ggml_row_size(like->type, t->ne[0]);
    }
}

void llama_kv_heads::set_rows(int32_t il, uint32_t cell, uint32_t n, bool is_v, const uint8_t * src) {
    const ggml_tensor * like = get_like(il, is_v);
    std::vector<uint8_t> tmp;
    std::vector<float>   val;
    for (const auto & r : runs.at(il)) {
        auto & g = groups[r.group];
        ggml_tensor * t = is_v ? r.v : r.k;
        const size_t nb = t->nb[1];
        if (g.window == 0) {
            tmp.resize(nb*n);
            for (uint32_t i = 0; i < n; i++) {
                convert_row(like->type, src + i*like->nb[1], t->type, tmp.data() + i*nb, t->ne[0], val);
            }
            ggml_backend_tensor_set(t, tmp.data(), nb*cell, nb*n);
        } else {
            uint8_t * dst = g.ram.get() + cell*g.row_ram + r.at + (is_v ? r.k->nb[1] : 0);
            for (uint32_t i = 0; i < n; i++) {
                convert_row(like->type, src + i*like->nb[1], t->type, dst + i*g.row_ram, t->ne[0], val);
                g.saved[cell + i] = 1;
            }
            // no chat is known to have its rows on the GPU
            std::fill(g.low.begin(), g.low.end(), std::numeric_limits<llama_pos>::max());
            std::fill(same_pos.begin(), same_pos.end(), shared{ -1, -1 });
        }
        src += ggml_row_size(like->type, t->ne[0]);
    }
}
