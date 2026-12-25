// how many tokens to draft, and which (draft-depth, draft-copy)

#include "draft-control.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

static int n_ok   = 0;
static int n_fail = 0;

static void check(bool ok, const char * what, double a = 0, double b = 0) {
    (ok ? n_ok : n_fail)++;
    if (!ok) {
        printf("FAIL %s (%g, %g)\n", what, a, b);
    }
}

using tokens = std::vector<llama_token>;

// each place that the search finds is one, against a slow search
static void test_chat() {
    std::mt19937 rng(1);
    for (int n_vocab : { 2, 5, 50, 1000 }) {
        common_draft_chat chat;
        tokens text;
        std::vector<common_draft_chat::place> places;
        for (int round = 0; round < 200; round++) {
            // sometimes the end goes, sometimes more comes
            if (rng() % 4 == 0) {
                text.resize(text.size() - std::min<size_t>(text.size(), rng() % 9));
            }
            for (int n = rng() % 12; n > 0; n--) {
                text.push_back((llama_token) (rng() % n_vocab));
            }
            const llama_token last = (llama_token) (rng() % n_vocab);
            chat.set(text, last);
            tokens all = text;
            all.push_back(last);
            check(chat.tokens == all, "the chat is the text");

            tokens after;
            for (int n = rng() % 3; n > 0; n--) {
                after.push_back((llama_token) (rng() % n_vocab));
            }
            chat.find(after.data(), (int32_t) after.size(), places);
            tokens end = all;
            end.insert(end.end(), after.begin(), after.end());

            size_t n_slow = 0;
            for (size_t at = 2; at + 1 < all.size() && end.size() >= 3; at++) {
                n_slow += std::equal(all.begin() + at - 2, all.begin() + at + 1, end.end() - 3);
            }
            check(places.size() <= n_slow && places.size() >= std::min<size_t>(n_slow, 31), "all places are found", places.size(), n_slow);
            for (const auto & p : places) {
                bool same = p.next < (int32_t) all.size() && p.length >= 3 && p.length <= 64;
                for (int32_t i = 0; same && i < p.length; i++) {
                    same = p.next - 1 - i >= 0 && all[p.next - 1 - i] == end[end.size() - 1 - i];
                }
                check(same, "the text before a place is the same");
            }
        }
    }
}

struct pc {
    double base   = 16;
    double row    = 4;
    double change = 2;
    double step   = 2;
    // the PC is busy: these rounds take longer
    int    busy_at   = 0;
    int    busy_rows = 0; // only with so many rows
    int    n_busy    = 0;
    double busy      = 0;
};

struct result {
    double ms     = 0; // per token
    double ms_end = 0; // of the last 700 tokens of the first chat
    int    n_most = 0; // rows
    double n_head = 0; // steps of the head per round
};

// writes these answers at once; the head knows how sure it is
static result play(const pc & p, const std::vector<tokens> & answers, size_t n_prompt, int n_head, int n_draft, bool choose, std::function<float(std::mt19937 &)> sure, int n_max = 1000) {
    const int n_seq = (int) answers.size();
    common_draft_control c;
    c.init(n_seq, n_head, n_draft, choose);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(0, 1);
    std::vector<size_t> at(n_seq, n_prompt);
    result res;
    int64_t t = 1000, t0 = t, t_end = t;
    int n_end = 0, n_busy = 0;
    int n_rounds = 0, n_steps = 0, n_tokens = 0, rows_before = 0;
    while (true) {
        std::vector<int> ids;
        for (int s = 0; s < n_seq; s++) {
            if (at[s] + 40 < answers[s].size()) {
                ids.push_back(s);
            }
        }
        if (ids.empty()) {
            break;
        }
        if (at[0] + 740 < answers[0].size()) {
            t_end = t;
            n_end = n_tokens;
        }
        c.round(t, (int32_t) ids.size());
        int most = 0, rows = 0;
        std::vector<tokens> drafts(n_seq);
        for (int s : ids) {
            const tokens & a = answers[s];
            c.begin(s, tokens(a.begin(), a.begin() + at[s] - 1), a[at[s] - 1], n_max);
            int i = 0;
            for (bool more = c.ask_head(), right = true; more; i++) {
                const float prob = sure(rng);
                right = right && dist(rng) < prob;
                more = c.add(s, right ? a[at[s] + i] : 1000000, prob);
            }
            most = std::max(most, i);
            drafts[s] = c.end(s);
            rows += 1 + (int) drafts[s].size();
        }
        c.steps(most, (int64_t) (most*p.step*1000));
        c.pass(rows);
        t += (int64_t) (1000*(most*p.step + p.base + p.row*(rows - 1) + (rows != rows_before ? p.change : 0)));
        if (n_rounds >= p.busy_at && rows >= p.busy_rows && n_busy < p.n_busy) {
            t  += (int64_t) (1000*p.busy);
            t0 += (int64_t) (1000*p.busy);
            n_busy++;
        }
        for (int s : ids) {
            check((int) drafts[s].size() <= n_max, "never more tokens than allowed", drafts[s].size(), n_max);
            size_t n = 0;
            while (n < drafts[s].size() && drafts[s][n] == answers[s][at[s] + n]) {
                n++;
            }
            at[s]    += n + 1;
            n_tokens += (int) n + 1;
        }
        rows_before = rows;
        res.n_most  = std::max(res.n_most, rows);
        n_steps    += most;
        n_rounds++;
    }
    res.ms     = (t - t0)/1000.0/n_tokens;
    res.ms_end = (t - t_end)/1000.0/(n_tokens - n_end);
    res.n_head = (double) n_steps/n_rounds;
    return res;
}

static tokens random_text(int n, int n_vocab, int seed) {
    std::mt19937 rng(seed);
    tokens res(n);
    for (auto & x : res) {
        x = (llama_token) (rng() % n_vocab);
    }
    return res;
}

// a file, then the same file with some other words
static tokens edited_text(int n, int seed) {
    tokens res = random_text(n, 50000, seed);
    for (int i = 0; i < n; i++) {
        res.push_back(i % 97 == 50 ? 60000 + i : res[i]);
    }
    return res;
}

static void test_control() {
    const auto maybe  = [](std::mt19937 & rng) { return 0.3f + 0.7f*(rng() % 100)/100; };
    const auto seldom = [](std::mt19937 &) { return 0.05f; };
    const auto surely = [](std::mt19937 &) { return 0.995f; };
    const pc p;

    const tokens free_text = random_text(4000, 50000, 1);
    const tokens edit      = edited_text(2000, 2);
    const double plain     = p.base; // a pass for each token

    // no draft head
    const result free0 = play(p, { free_text }, 100, 0, 15, true, maybe);
    check(free0.ms < plain*1.005 && free0.n_most == 1, "nothing to copy: a pass for each token", free0.ms, plain);
    const result edit0 = play(p, { edit }, 2000, 0, 15, true, maybe);
    check(edit0.ms < plain*0.45 && edit0.n_most == 16, "a file again: long copies", edit0.ms, plain);

    // a few words that come back with other words after them
    const tokens few = random_text(4000, 6, 3);
    const result few0 = play(p, { few }, 1000, 0, 15, true, maybe);
    check(few0.ms < plain*1.03, "bad copies stop", few0.ms, plain);

    // rows that cost as much as a pass
    pc dear;
    dear.row = 16;
    const result dear0 = play(dear, { free_text }, 100, 0, 15, true, maybe);
    check(dear0.ms < dear.base*1.005, "dear rows: nothing changes", dear0.ms, dear.base);
    const result dear1 = play(dear, { free_text }, 100, 3, 15, true, seldom);
    check(dear1.ms < (dear.base + dear.step)*1.1, "dear rows: a bad head drafts nothing", dear1.ms, dear.base + dear.step);

    // a draft head
    const result head1 = play(p, { free_text }, 100, 1, 0, false, maybe);
    const result head3 = play(p, { free_text }, 100, 3, 0, false, maybe);
    const result best3 = play(p, { free_text }, 100, 3, 0, true, maybe);
    check(head1.n_head == 1 && head1.n_most == 2, "off: always one token", head1.n_head, head1.n_most);
    check(head3.n_head == 3 && head3.n_most == 4, "off: always three tokens", head3.n_head, head3.n_most);
    check(best3.ms < std::min(head1.ms, head3.ms)*1.02, "as fast as the best fixed depth", best3.ms, std::min(head1.ms, head3.ms));
    const result sure3 = play(p, { free_text }, 100, 3, 0, true, surely);
    check(sure3.n_head > 2.5, "a sure head goes deep", sure3.n_head);

    // both
    const result edit1 = play(p, { edit }, 2000, 1, 15, true, maybe);
    check(edit1.ms < edit0.ms*1.25 && edit1.ms < head1.ms*0.6, "copies after the draft head", edit1.ms, edit0.ms);

    // several chats share the rows
    const result two = play(p, { edit, edited_text(2000, 4), free_text }, 2000, 1, 15, true, maybe);
    check(two.n_most <= 15 + 3, "the chats share the rows", two.n_most);
    const result shorter = play(p, { edit }, 2000, 0, 15, true, maybe, 2);
    check(shorter.n_most == 3, "the end of the answer is near", shorter.n_most);
}

// whatever happened before, the end is as fast as ever
static void test_later() {
    const auto maybe  = [](std::mt19937 & rng) { return 0.3f + 0.7f*(rng() % 100)/100; };
    const auto seldom = [](std::mt19937 &) { return 0.05f; };
    const auto rarely = [](std::mt19937 & rng) { return rng() % 100 == 0 ? 0.995f : 0.6f; }; // a long draft
    const pc p;
    const tokens one = random_text(3000, 50000, 5);

    const std::function<float(std::mt19937 &)> heads[] = { maybe, seldom, rarely };
    for (int n_head : { 1, 3 }) {
        for (const auto & sure : heads) {
            const double alone = play(p, { one }, 100, n_head, 15, true, sure).ms_end;

            // other chats end at any time
            double worst = 0;
            for (int n = 160; n < 1600; n += 5) {
                std::vector<tokens> chats = { one };
                for (int i = 0; i < 1 + n % 3; i++) {
                    chats.push_back(random_text(n, 50000, 6 + i));
                }
                worst = std::max(worst, play(p, chats, 100, n_head, 15, true, sure).ms_end);
            }
            check(worst < 1.1*alone, "other chats end", worst, alone);

            // the PC is busy at any time
            worst = 0;
            for (int at = 0; at < 1000; at += 9) {
                pc slow = p;
                slow.busy_at   = at;
                slow.busy_rows = at % 4;
                slow.n_busy    = 1;
                slow.busy      = 600;
                worst = std::max(worst, play(slow, { one }, 100, n_head, 15, true, sure).ms_end);
            }
            check(worst < 1.1*alone, "a slow round", worst, alone);
        }
    }

    // copies without a draft head, after a slow start: a file,
    // something new, and the file again
    tokens again = random_text(2000, 50000, 2);
    for (llama_token id : random_text(300, 50000, 3)) {
        again.push_back(id);
    }
    again.insert(again.end(), again.begin(), again.begin() + 2000);
    const double usual = play(p, { again }, 2000, 0, 11, true, maybe).ms_end;
    for (int n_busy : { 1, 3, 10 }) {
        pc slow = p;
        slow.n_busy = n_busy;
        slow.busy   = 80;
        const double ms = play(slow, { again }, 2000, 0, 11, true, maybe).ms_end;
        check(ms < 1.05*usual, "a slow start", ms, usual);
    }
}

int main() {
    test_chat();
    test_control();
    test_later();
    printf("%d checks passed, %d failed\n", n_ok, n_fail);
    return n_fail == 0 ? 0 : 1;
}
