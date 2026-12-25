#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

// the tokens that a draft can be: the first ids of the
// vocabulary, and others of the chats by last use
struct common_draft_vocab {
    int32_t n_first = 0; // 0 = all tokens

    std::vector<llama_token> ids; // the others, 0 = free

    void init(int32_t n_vocab, int32_t n_first, int32_t n_others);

    void add(llama_token id);
    bool has(llama_token id) const;

    // for each token that the main model chose, before add():
    // false while too many of them are missing here
    bool enough(llama_token id);

private:
    std::vector<int32_t> place;     // of a token in ids, or -1
    std::vector<uint8_t> used;      // again, since the last turn
    size_t next    = 0;             // the place to look at
    float  missing = 0.0f;          // share, of about the last 100
    bool   ok      = true;
};
