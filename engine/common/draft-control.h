#pragma once

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <vector>

// the tokens of a chat, and where their endings were before
struct common_draft_chat {
    struct place {
        int32_t next;   // the token that followed there
        int32_t length; // tokens before it that are the same
    };

    std::vector<llama_token> tokens;

    // the chat is now this, returns how many tokens stay
    size_t set(const std::vector<llama_token> & prompt, llama_token last);

    // where the chat, followed by these tokens, was before
    void find(const llama_token * after, int32_t n_after, std::vector<place> & res) const;

private:
    std::vector<int32_t> newest; // position by hash of 3 tokens
    std::vector<int32_t> older;  // the one before, by position

    uint32_t hash(llama_token a, llama_token b, llama_token c) const;
    void push(llama_token id);
    void pop();
};

// how many tokens to draft, and which: each has to be worth
// the time of its row. learns the times and the chances
struct common_draft_control {
    // n_head: most tokens of the draft head, 0 = there is none
    // n_draft: most tokens with a copy, 0 = never copy
    // choose: only the tokens of the head that pay, not all
    void init(int32_t n_seq, int32_t n_head, int32_t n_draft, bool choose);

    bool active() const { return !seqs.empty(); }

    // a round: every sequence drafts, then one pass checks all
    void round(int64_t t_us, int32_t n_drafting);
    void begin(llama_seq_id seq_id, const std::vector<llama_token> & prompt, llama_token last, int32_t n_max);

    // false: the draft head costs more than it brings, for now
    bool ask_head() const { return n_head > 0 && n_pause == 0; }

    // the next token of the draft head, with its probability
    // returns true if another step is worth its time
    bool add(llama_seq_id seq_id, llama_token id, float p);

    // the tokens to check
    const std::vector<llama_token> & end(llama_seq_id seq_id);

    // the round took n steps of the head, and ran this pass
    void steps(int32_t n, int64_t t_us);
    void pass(int32_t n_rows);

    // the time until the next round is no round
    void stop() { t_round = -1; }

    // cheap until measured: a try shows what they cost
    double ms_row()    const { return std::max(0.02*base, (row_ms + 0.2*base)/(row_n + 1)); }
    double ms_change() const { return std::max(0.0, (change_ms + 0.1*base)/(change_n + 1)); }
    double ms_token()  const { return all_n > 0 ? all_ms/all_n : 0; }

    int32_t most_head() const { return n_head; }

private:
    struct rate {
        float ok = 0;
        float n  = 0;
        float get() const { return n > 0 ? ok/n : 0; }
        void  add(bool right, float keep = 0.98f) { ok = keep*ok + (right ? 1 : 0); n = keep*n + 1; }
    };
    struct guess {
        llama_token id;
        rate * chance;
        int    depth; // of the head, -1 = copied
    };
    struct seq {
        common_draft_chat chat;
        std::vector<guess>       guesses; // the longest draft
        std::vector<llama_token> best;
        double gain    = 0; // of the best, in ms
        double chance  = 1; // that all guesses so far are right
        double tokens  = 0; // to expect from them
        size_t n_chat  = 0; // when they were made
        int    n_steps = 0;
        int    n_max   = 0;
        bool   copied  = false;
    };

    std::vector<seq> seqs;
    int  n_head  = 0;
    int  n_draft = 0;
    bool choose  = true;

    rate head[3][7]; // by depth and probability
    rate deep[3];    // by depth
    rate copy[4][7]; // by other places and length
    rate slow;       // the first token of the head, for longer

    // ms, learned from the rounds
    double base = 0; // with the usual rows
    double step = 0; // of the draft head
    double row_ms    = 0, row_n    = 0; // each more row
    double change_ms = 0, change_n = 0; // other rows than before
    double all_ms    = 0, all_n    = 0; // tokens

    int64_t t_round  = -1;
    bool    timed    = false;
    double  ms_steps = 0;
    int n_drafting = 0;
    int n_planned  = 0; // rows
    int n_seen     = 0;
    int n_last     = 0; // rows of the round before
    int n_base     = 0; // rounds in base
    int n_step     = 0; // rounds in step
    int n_round    = 0;
    int n_try      = 0;  // rounds left without a draft
    int n_next     = 24; // the round of the next try
    int n_pause    = 0;  // rounds left without the head
    int n_paused   = 0;  // rounds of the last pause
    int n_asked    = 0;  // rounds with the head since a pause
    double base_asked = 0; // base before a pause

    std::vector<common_draft_chat::place> places;

    int    head_rows() const;
    int    usual() const;
    void   plan_round();
    bool   head_pays() const;
    double cost(int n_guesses) const;
    void   learn(seq & s);
    void   learn_round(double ms);
    void   try_best(seq & s, size_t n);
    void   try_copy(seq & s);
};
