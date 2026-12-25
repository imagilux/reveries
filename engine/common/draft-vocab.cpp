#include "draft-vocab.h"

void common_draft_vocab::init(int32_t n_vocab, int32_t n_first, int32_t n_others) {
    *this = {};
    if (n_first <= 0 || n_others < 0 || (int64_t) n_first + n_others >= n_vocab) {
        return;
    }
    this->n_first = n_first;
    ids.assign(n_others, 0);
    used.assign(n_others, 0);
    place.assign(n_vocab - n_first, -1);
}

bool common_draft_vocab::has(llama_token id) const {
    if (n_first == 0 || (id >= 0 && id < n_first)) {
        return true;
    }
    return id >= 0 && (size_t) (id - n_first) < place.size() && place[id - n_first] >= 0;
}

void common_draft_vocab::add(llama_token id) {
    if (id < n_first || (size_t) (id - n_first) >= place.size() || ids.empty()) {
        return;
    }
    if (place[id - n_first] >= 0) {
        used[place[id - n_first]] = 1;
        return;
    }
    // the next one that was not used again has to go
    while (used[next]) {
        used[next] = 0;
        next = (next + 1) % ids.size();
    }
    if (ids[next] >= n_first) {
        place[ids[next] - n_first] = -1;
    }
    ids[next] = id;
    place[id - n_first] = (int32_t) next;
    next = (next + 1) % ids.size();
}

bool common_draft_vocab::enough(llama_token id) {
    missing += 0.01f*((has(id) ? 0.0f : 1.0f) - missing);
    ok = missing < (ok ? 0.05f : 0.03f);
    return ok;
}
