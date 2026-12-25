#include "draft-control.h"

#include <algorithm>
#include <cmath>
#include <cstring>

static const int     N_HASH   = 18; // bits
static const int     N_PLACES = 32; // to look at
static const int32_t N_LENGTH = 64; // longer is no better

uint32_t common_draft_chat::hash(llama_token a, llama_token b, llama_token c) const {
    const uint32_t h = ((uint32_t) a*2654435761u ^ (uint32_t) b)*2654435761u ^ (uint32_t) c;
    return h*2654435761u >> (32 - N_HASH);
}

void common_draft_chat::push(llama_token id) {
    const size_t i = tokens.size();
    tokens.push_back(id);
    older.push_back(-1);
    if (i >= 2) {
        int32_t & n = newest[hash(tokens[i - 2], tokens[i - 1], id)];
        older[i] = n;
        n = (int32_t) i;
    }
}

void common_draft_chat::pop() {
    const size_t i = tokens.size() - 1;
    if (i >= 2) {
        newest[hash(tokens[i - 2], tokens[i - 1], tokens[i])] = older[i];
    }
    tokens.pop_back();
    older.pop_back();
}

size_t common_draft_chat::set(const std::vector<llama_token> & prompt, llama_token last) {
    if (newest.empty()) {
        newest.assign((size_t) 1 << N_HASH, -1);
    }
    size_t same = std::min(tokens.size(), prompt.size());
    if (same > 0 && std::memcmp(tokens.data(), prompt.data(), same*sizeof(llama_token)) != 0) {
        same = std::mismatch(tokens.begin(), tokens.begin() + same, prompt.begin()).first - tokens.begin();
    }
    while (tokens.size() > same) {
        pop();
    }
    for (size_t i = same; i < prompt.size(); i++) {
        push(prompt[i]);
    }
    push(last);
    return same;
}

void common_draft_chat::find(const llama_token * after, int32_t n_after, std::vector<place> & res) const {
    res.clear();
    const int32_t n = (int32_t) tokens.size();
    if (n + n_after < 3) {
        return;
    }
    const auto tail = [&](int32_t i) { return i < n_after ? after[n_after - 1 - i] : tokens[n - 1 - (i - n_after)]; };
    int32_t at = newest[hash(tail(2), tail(1), tail(0))];
    for (int i = 0; i < N_PLACES && at >= 0; i++, at = older[at]) {
        int32_t length = 0;
        while (length < N_LENGTH && length <= at && length < n + n_after && tokens[at - length] == tail(length)) {
            length++;
        }
        if (length >= 3 && at + 1 < n) {
            res.push_back({ at + 1, length });
        }
    }
}

static int level(float x, const float (&limits)[6]) {
    int res = 0;
    while (res < 6 && x >= limits[res]) {
        res++;
    }
    return res;
}

static const float LEVELS_P[6]      = { 0.3f, 0.5f, 0.7f, 0.85f, 0.95f, 0.99f };
static const float LEVELS_LENGTH[6] = { 4, 6, 9, 13, 21, 33 };

void common_draft_control::init(int32_t n_seq, int32_t n_head, int32_t n_draft, bool choose) {
    *this = {};
    this->n_head  = choose ? std::min(n_head, 3) : n_head;
    this->n_draft = n_draft;
    this->choose  = choose;
    seqs.resize(n_seq);

    // chances to start from, measured with Mistral 5 Nano
    static const float HEAD[7] = { 0.12f, 0.28f, 0.42f, 0.60f, 0.74f, 0.90f, 0.99f };
    static const float COPY[4][7] = {
        { 0.60f, 0.74f, 0.84f, 0.89f, 0.92f, 0.96f, 0.98f }, // no other place
        { 0.50f, 0.60f, 0.70f, 0.75f, 0.80f, 0.85f, 0.95f }, // at most half as long
        { 0.40f, 0.45f, 0.50f, 0.45f, 0.40f, 0.45f, 0.60f }, // shorter
        { 0.15f, 0.17f, 0.20f, 0.20f, 0.15f, 0.12f, 0.10f }, // as long
    };
    const float w = 20;
    for (int i = 0; i < 7; i++) {
        for (auto & h : head) { h[i] = { HEAD[i]*w, w }; }
        for (int k = 0; k < 4; k++) { copy[k][i] = { COPY[k][i]*w, w }; }
    }
    deep[0] = { 0.7f*w, w };
}

int common_draft_control::head_rows() const {
    return !ask_head() ? 0 : choose ? 1 : n_head;
}

int common_draft_control::usual() const {
    return n_drafting*(1 + head_rows());
}

// ms of a draft of this size, more than of the usual one
double common_draft_control::cost(int n_guesses) const {
    const int n = usual() + n_guesses - head_rows();
    double res = ms_row()*(n - usual());
    if (n != usual() && n != n_last) {
        // and once more to come back
        res += ms_change()*(n_last == usual() ? 2 : 1);
    }
    return res;
}

void common_draft_control::learn_round(double ms) {
    const bool same = n_planned == n_last;
    const int  more = n_planned - usual();
    if (n_base > 0) {
        ms = std::min(ms, 3*(base + ms_change() + std::max(0, more)*ms_row()));
    }
    if (all_n == 0) {
        all_n  = 32;
        all_ms = all_n*ms/1.6;
    }
    // old ones fade: the cache was cold, or the PC was busy
    for (double * x : { &row_n, &row_ms, &change_n, &change_ms }) {
        *x *= 0.995;
    }
    const double keep = 0.95;
    if (more == 0 && same) {
        n_base = std::min(n_base + 1, 20);
        base  += (ms - base)/n_base;
    } else if (n_base > 0 && more == 0) {
        change_n  = keep*change_n  + 1;
        change_ms = keep*change_ms + std::min(ms - base, base);
    } else if (n_base > 0) {
        const double extra = ms - base - (same ? 0 : ms_change());
        row_n  = keep*row_n  + std::abs(more);
        row_ms = keep*row_ms + (more > 0 ? extra : -extra);
    }
    all_ms = 0.98*all_ms + ms + ms_steps;
    all_n  = 0.98*all_n;
}

void common_draft_control::round(int64_t t_us, int32_t n) {
    timed = t_round >= 0 && n_planned > 0 && n_seen == n_planned;
    if (timed) {
        learn_round((t_us - t_round)/1000.0 - ms_steps);
    }
    if (n != n_drafting) {
        // measured again with these chats
        n_base = n_try = n_pause = n_asked = 0;
        slow   = {};
    }
    n_last     = n_planned;
    t_round    = t_us;
    n_drafting = n;
    n_planned  = 0;
    n_seen     = 0;
    ms_steps   = 0;
    if (n_head > 0 && choose && n_base >= 8) {
        plan_round();
    }
}

// the first token of the head is worth its row and the step
bool common_draft_control::head_pays() const {
    if (slow.n < 32) {
        return true;
    }
    // only if it is clear
    const double p    = slow.get();
    const double more = std::sqrt(p*(1 - p)/slow.n);
    return n_drafting*((p + more)*ms_token() - 0.8*ms_row()) >= step;
}

void common_draft_control::plan_round() {
    // some rounds without a draft: what does its row cost?
    n_try = std::max(0, n_try - 1);
    if (++n_round >= n_next) {
        n_try  = 4;
        n_next = n_round + std::min(3*n_round, 2048);
    }
    if (n_pause > 0) {
        n_pause--;
        if (n_paused - n_pause == 24) {
            // now both are known
            row_n  = 10;
            row_ms = row_n*std::max(0.02*base, (base_asked - base)/n_drafting);
            if (head_pays()) {
                n_pause = 0;
            }
        }
        if (n_pause == 0) {
            n_base  = 0;
            n_asked = 0;
            slow    = {};
        }
    } else if (++n_asked >= 64) {
        if (!head_pays()) {
            n_paused   = std::clamp(2*n_paused, 128, 1024);
            n_pause    = n_paused;
            base_asked = base;
            n_base     = 0;
        } else if (n_asked > 512) {
            n_paused = 0;
        }
    }
}

void common_draft_control::steps(int32_t n, int64_t t_us) {
    if (n > 0) {
        ms_steps = t_us/1000.0;
        n_step   = std::min(n_step + 1, 20);
        step    += (ms_steps/n - step)/n_step;
    }
}

void common_draft_control::pass(int32_t n_rows) {
    n_seen += n_rows;
}

// the chat went on: which guesses were right?
void common_draft_control::learn(seq & s) {
    const auto & t = s.chat.tokens;
    for (size_t i = 0; i < s.guesses.size() && s.n_chat + i < t.size(); i++) {
        const guess & g = s.guesses[i];
        const bool right = g.id == t[s.n_chat + i];
        g.chance->add(right);
        if (g.depth >= 0) {
            deep[g.depth].add(right);
        }
        if (g.depth == 0) {
            slow.add(right, 0.995f);
        }
        if (!right) {
            break;
        }
    }
}

void common_draft_control::begin(llama_seq_id seq_id, const std::vector<llama_token> & prompt, llama_token last, int32_t n_max) {
    seq & s = seqs[seq_id];
    const size_t same = s.chat.set(prompt, last);
    if (s.n_chat > 0 && same >= s.n_chat) {
        all_n += timed ? s.chat.tokens.size() - s.n_chat : 0;
        learn(s);
    }
    s.n_chat  = s.chat.tokens.size();
    s.n_max   = n_max;
    s.n_steps = 0;
    s.gain    = 0;
    s.chance  = 1;
    s.tokens  = 0;
    s.copied  = false;
    s.best.clear();
    s.guesses.clear();
    if (!ask_head()) {
        try_copy(s);
    }
}

void common_draft_control::try_best(seq & s, size_t n) {
    const double gain = s.tokens*ms_token() - (cost((int) n) - cost(0));
    const bool must = n_base == 0 || (!choose && (int) n <= n_head);
    if ((int) n <= s.n_max && (must || (n_try == 0 && gain > s.gain))) {
        s.gain = gain;
        s.best.clear();
        for (size_t i = 0; i < n; i++) {
            s.best.push_back(s.guesses[i].id);
        }
        s.copied = s.guesses[n - 1].depth < 0;
    }
}

void common_draft_control::try_copy(seq & s) {
    const auto & t = s.chat.tokens;
    const int n_most = n_drafting > 0 ? n_draft/n_drafting : 0;
    if (n_base == 0 || (int) s.guesses.size() >= n_most) {
        return;
    }
    std::vector<llama_token> after;
    for (const guess & g : s.guesses) {
        after.push_back(g.id);
    }
    s.chat.find(after.data(), (int32_t) after.size(), places);
    for (int k = 0; (int) s.guesses.size() < n_most; k++) {
        // the longest, and the longest that goes on differently
        const common_draft_chat::place * first = nullptr;
        int32_t other = 0;
        for (const auto & p : places) {
            if (p.next + k < (int32_t) t.size() && (!first || p.length > first->length)) {
                first = &p;
            }
        }
        if (!first) {
            break;
        }
        const llama_token id = t[first->next + k];
        const int32_t length = first->length + k;
        for (const auto & p : places) {
            if (p.next + k < (int32_t) t.size() && t[p.next + k] != id) {
                other = std::max(other, p.length + k);
            }
        }
        rate & r = copy[other == 0 ? 0 : 2*other <= length ? 1 : other < length ? 2 : 3][level((float) length, LEVELS_LENGTH)];
        s.guesses.push_back({ id, &r, -1 });
        s.chance *= r.get();
        s.tokens += s.chance;
        try_best(s, s.guesses.size());
        places.erase(std::remove_if(places.begin(), places.end(), [&](const auto & p) {
            return p.next + k >= (int32_t) t.size() || t[p.next + k] != id;
        }), places.end());
    }
}

bool common_draft_control::add(llama_seq_id seq_id, llama_token id, float p) {
    seq & s = seqs[seq_id];
    const int i = std::min(s.n_steps++, 2);
    rate & r = head[i][level(p, LEVELS_P)];
    s.guesses.push_back({ id, &r, i });
    s.chance *= r.get();
    s.tokens += s.chance;
    try_best(s, s.guesses.size());
    const bool last = s.n_steps >= std::min(n_head, s.n_max);
    if (!choose && !last) {
        return true;
    }
    const double chance = s.chance, tokens = s.tokens;
    try_copy(s);
    if (s.copied || last || n_base == 0) {
        return false;
    }
    // of the next step: how often the first one is right, and
    // what this step showed
    const float w = 20;
    const double next = (deep[i + 1].ok + w*deep[0].get())/(deep[i + 1].n + w);
    if (p < 0.99f || chance*next*ms_token() < step + cost(i + 2) - cost(i + 1)) {
        return false;
    }
    s.guesses.resize(i + 1);
    s.chance = chance;
    s.tokens = tokens;
    return true;
}

const std::vector<llama_token> & common_draft_control::end(llama_seq_id seq_id) {
    seq & s = seqs[seq_id];
    n_planned += 1 + (int) s.best.size();
    return s.best;
}
