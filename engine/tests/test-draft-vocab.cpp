// the tokens that a draft can be (draft-vocab)

#include "draft-vocab.h"

#include <array>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

static int n_ok   = 0;
static int n_fail = 0;

static void check(bool ok, const char * what) {
    (ok ? n_ok : n_fail)++;
    if (!ok) {
        printf("FAIL %s\n", what);
    }
}

static void test_off() {
    common_draft_vocab v;
    check(v.n_first == 0 && v.has(0) && v.has(1 << 20), "without a list each token is there");
    v.add(5);
    check(v.enough(1 << 20), "without a list nothing is missing");
    for (auto [n_vocab, n_first, n_others] : { std::array<int, 3>{ 100, 0, 10 }, { 100, 90, 10 }, { 100, 50, -1 } }) {
        v.init(n_vocab, n_first, n_others);
        check(v.n_first == 0 && v.ids.empty() && v.has(99), "a size that is not possible gives no list");
    }
}

static void test_order() {
    common_draft_vocab v;
    v.init(1000, 100, 4);
    check(v.n_first == 100 && v.ids == std::vector<llama_token>(4, 0), "free places hold token 0");
    check(v.has(0) && v.has(99) && !v.has(100) && !v.has(999) && !v.has(1000) && !v.has(-1), "only the first ids at the start");
    v.add(-1);
    v.add(1000);
    v.add(50);
    check(v.ids == std::vector<llama_token>(4, 0), "only others take a place");
    for (llama_token id : { 101, 102, 103, 104 }) {
        v.add(id);
    }
    v.add(101); // used again
    v.add(105);
    check(v.has(101) && !v.has(102) && v.has(103) && v.has(104) && v.has(105), "a token that was used again stays");
    v.add(106);
    v.add(107);
    v.add(108);
    check(v.has(105) && v.has(106) && v.has(107) && v.has(108) && !v.has(101), "the last ones are there");
}

static void test_random() {
    std::mt19937 rng(1);
    for (int n_others : { 0, 1, 7, 256 }) {
        common_draft_vocab v;
        v.init(4000, 1000, n_others);
        std::uniform_int_distribution<int> any(0, 3999), often(1000, 1040);
        bool ok = true;
        for (int i = 0; i < 20000; i++) {
            const llama_token id = i % 3 ? any(rng) : often(rng);
            v.add(id);
            ok = ok && (n_others == 0 || v.has(id));
            if (i % 500 == 0) {
                std::set<llama_token> others;
                size_t n = 0;
                for (llama_token t : v.ids) {
                    n += t != 0;
                    if (t != 0) {
                        others.insert(t);
                    }
                }
                ok = ok && (int) v.ids.size() == n_others && others.size() == n;
                for (llama_token t = 0; t < 4000; t++) {
                    ok = ok && v.has(t) == (t < 1000 || others.count(t) > 0);
                }
            }
        }
        check(ok, "the list holds each token once, and has() knows it");
    }
}

static void test_enough() {
    common_draft_vocab v;
    v.init(1000, 100, 0);
    bool ok = true;
    for (int i = 0; i < 1000; i++) {
        ok = ok && v.enough(i % 50 ? 1 : 500);
    }
    check(ok, "2% missing is enough");
    int n = 0;
    while (v.enough(n % 5 ? 1 : 500) && n < 1000) {
        n++;
    }
    check(n > 0 && n < 100, "20% missing is not enough");
    int m = 0;
    while (!v.enough(1) && m < 1000) {
        m++;
    }
    check(m > 10 && m < 300, "enough again when none is missing");
}

int main() {
    test_off();
    test_order();
    test_random();
    test_enough();
    printf("%d checks passed, %d failed\n", n_ok, n_fail);
    return n_fail ? 1 : 0;
}
