// options and plan of --io-engine, without a model or a GPU

#include "common.h"
#include "io-engine.h"
#include "short-list.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

static int n_failed = 0;

#define CHECK(cond, ...) do { if (!(cond)) { n_failed++; printf("FAIL %s:%d: %s | ", __FILE__, __LINE__, #cond); printf(__VA_ARGS__); printf("\n"); } } while (0)

static constexpr int64_t MiB = 1024ll*1024;
static constexpr int64_t GiB = 1024ll*MiB;

static bool mentions(const std::vector<std::string> & texts, const std::string & what) {
    return std::any_of(texts.begin(), texts.end(), [&](const std::string & t) { return t.find(what) != std::string::npos; });
}

static std::string join(const std::vector<std::string> & texts) {
    std::string res;
    for (const auto & t : texts) {
        res += "[" + t + "] ";
    }
    return res;
}

static void test_options() {
    {
        const auto io = common_io_engine_parse("genesis");
        CHECK(!io.reveries && io.warnings.empty(), "genesis");
        CHECK(common_io_engine_str(io) == "genesis", "%s", common_io_engine_str(io).c_str());
        const auto p = common_io_engine_to_llama(io);
        CHECK(!p.reveries && p.kv_paging == 0 && !p.prefetch_token && !p.prefetch_guess && !p.prefetch_prompt && !p.lookup_device && p.cache_routing == 0.0f && p.expert_ram == 0 && !p.gemv && !p.gemm && !p.fuse && !p.replay, "genesis switches nothing on");
    }
    {
        const auto io = common_io_engine_parse("reveries");
        CHECK(io.reveries && io.warnings.empty() && io.kv_paging == COMMON_IO_AUTO && io.expert_ram == -1 && io.kv_pool == 8192 && io.gemv == COMMON_IO_AUTO, "reveries");
        CHECK(common_io_engine_to_llama(io).gemv, "gemv=auto asks the GPU for its kernels");
        CHECK(io.gemm == COMMON_IO_AUTO && common_io_engine_to_llama(io).gemm, "gemm=auto asks the GPU for its kernels");
        CHECK(io.cpu_share == COMMON_IO_AUTO, "cpu-share=auto");
        CHECK(io.ram_lock == COMMON_IO_AUTO && !common_io_engine_to_llama(io).ram_lock, "ram-lock=auto waits for the plan");
        CHECK(io.fuse == COMMON_IO_AUTO && common_io_engine_to_llama(io).fuse, "fuse=auto fuses");
        CHECK(io.replay == COMMON_IO_AUTO && common_io_engine_to_llama(io).replay, "replay=auto asks the GPU");
        CHECK(io.short_list == COMMON_IO_AUTO, "short-list=auto");
        CHECK(io.fixed_bits == 0, "fixed-weights=file");
        CHECK(common_io_engine_str(io) == "reveries", "%s", common_io_engine_str(io).c_str());
    }
    {
        const auto copy = common_io_engine_parse("reveries,prefetch-token=copy");
        const auto on   = common_io_engine_parse("reveries,prefetch-token=copy,prefetch-token=on");
        CHECK(copy.warnings.empty() && copy.prefetch_token == COMMON_IO_AUTO && common_io_engine_to_llama(copy).prefetch_copy && common_io_engine_to_llama(copy).prefetch_token, "prefetch-token=copy");
        CHECK(on.prefetch_token == COMMON_IO_ON && !common_io_engine_to_llama(on).prefetch_copy, "prefetch-token=on after copy");
    }
    {
        // spaces and line breaks, e.g. from a folded yaml text
        const auto io = common_io_engine_parse(" Reveries ,\n  kv-paging=on, prefetch_token=off ,prefetch-prompt=true,kv-pool=4096, expert-ram=32G,expert-heat=/state/uses,lookup=cpu, gemv=off, gemm=off, ram-lock=off, fuse=off, replay=off, short-list=off, cpu-share=on,");
        CHECK(io.reveries && io.warnings.empty(), "%s", join(io.warnings).c_str());
        CHECK(io.kv_paging == COMMON_IO_ON && io.prefetch_token == COMMON_IO_OFF && io.prefetch_prompt == COMMON_IO_ON && io.lookup_gpu == COMMON_IO_OFF && io.gemv == COMMON_IO_OFF, "switches");
        CHECK(io.kv_pool == 4096 && io.expert_ram == 32*GiB && io.expert_heat == "/state/uses", "values");
        const auto again = common_io_engine_parse(common_io_engine_str(io));
        CHECK(common_io_engine_str(again) == common_io_engine_str(io), "%s", common_io_engine_str(io).c_str());
        const auto p = common_io_engine_to_llama(io);
        CHECK(p.reveries && p.kv_paging == 1 && !p.prefetch_token && p.prefetch_prompt && p.kv_pool == 4096 && p.expert_ram == (size_t) (32*GiB) && std::string(p.expert_heat) == "/state/uses", "params");
        CHECK(p.kv_ram == 0.0f && p.kv_dir == nullptr, "no KV file");
        CHECK(!p.gemv, "gemv=off");
        CHECK(!p.gemm, "gemm=off");
        CHECK(io.cpu_share == COMMON_IO_ON, "cpu-share=on");
        CHECK(io.ram_lock == COMMON_IO_OFF && !p.ram_lock, "ram-lock=off");
        CHECK(io.fuse == COMMON_IO_OFF && !p.fuse, "fuse=off");
        CHECK(io.replay == COMMON_IO_OFF && !p.replay, "replay=off");
        CHECK(io.short_list == COMMON_IO_OFF, "short-list=off");
    }
    {
        auto io = common_io_engine_parse("reveries,kv-ram=4G,kv-dir=/data/kv");
        CHECK(io.warnings.empty() && io.kv_ram == 4*GiB && io.kv_dir == "/data/kv", "%s", join(io.warnings).c_str());
        CHECK(common_io_engine_str(io) == "reveries,kv-ram=4096M,kv-dir=/data/kv", "%s", common_io_engine_str(io).c_str());
        io.kv_share = 0.25;
        const auto p = common_io_engine_to_llama(io);
        CHECK(p.kv_ram == 0.25f && std::string(p.kv_dir) == "/data/kv", "KV file params");
        CHECK(!common_io_engine_parse("reveries,kv-ram=lots").warnings.empty(), "a wrong kv-ram");
    }
    const std::pair<const char *, int64_t> sizes[] = {
        { "auto", -1 }, { "all", 0 }, { "32G", 32*GiB }, { "32GiB", 32*GiB }, { "32 gb", 32*GiB }, { "1.5g", 3*GiB/2 }, { "32768", 32*GiB }, { "512M", 512*MiB }, { "1T", 1024*GiB },
    };
    for (const auto & [text, bytes] : sizes) {
        const auto io = common_io_engine_parse(std::string("reveries,expert-ram=") + text);
        CHECK(io.warnings.empty() && io.expert_ram == bytes, "expert-ram=%s gives %" PRId64 " %s", text, io.expert_ram, join(io.warnings).c_str());
    }
    // the weights that every token needs
    const std::pair<const char *, int> weights[] = { { "file", 0 }, { "auto", -1 }, { "q8", 8 }, { "Q6", 6 }, { "q5", 5 } };
    for (const auto & [text, bits] : weights) {
        const auto io = common_io_engine_parse(std::string("reveries,fixed-weights=") + text);
        CHECK(io.warnings.empty() && io.fixed_bits == bits, "fixed-weights=%s gives %d %s", text, io.fixed_bits, join(io.warnings).c_str());
        CHECK(common_io_engine_parse(common_io_engine_str(io)).fixed_bits == bits, "%s", common_io_engine_str(io).c_str());
        CHECK((common_io_engine_fixed_type(io.fixed_bits) == GGML_TYPE_COUNT) == (bits <= 0), "type of %s", text);
    }
    CHECK(common_io_engine_help().find("fixed-weights=file|auto|q8|q6|q5") != std::string::npos, "help of fixed-weights");
    // a switch without a value is on
    {
        // ram-max: auto, off or a size; the plan's limit goes to llama
        auto io = common_io_engine_parse("reveries");
        CHECK(io.ram_max == -1 && common_io_engine_to_llama(io).ram_max == 0, "ram-max=auto waits for the plan");
        io = common_io_engine_parse("reveries,ram-max=40G");
        CHECK(io.warnings.empty() && io.ram_max == 40*GiB && common_io_engine_str(io) == "reveries,ram-max=40960M", "%s %s", join(io.warnings).c_str(), common_io_engine_str(io).c_str());
        io = common_io_engine_parse("reveries,ram-max=off");
        CHECK(io.warnings.empty() && io.ram_max == 0 && common_io_engine_str(io) == "reveries,ram-max=off", "%s", common_io_engine_str(io).c_str());
        io.ram_cap = 30*GiB;
        CHECK(common_io_engine_to_llama(io).ram_max == (size_t) (30*GiB), "the plan's limit in the params");
        CHECK(common_io_engine_help().find("ram-max=auto|off|SIZE") != std::string::npos, "help of ram-max");
    }
    CHECK(common_io_engine_parse("reveries,kv-paging").kv_paging == COMMON_IO_ON, "kv-paging");
    {
        // hkv: off unless asked, the answers change
        auto io = common_io_engine_parse("reveries");
        CHECK(!io.hkv && common_io_engine_to_llama(io).kv_recall == 0, "hkv is off");
        io = common_io_engine_parse("reveries,hkv=on");
        CHECK(io.warnings.empty() && io.hkv && common_io_engine_to_llama(io).kv_recall == 1024 && common_io_engine_str(io) == "reveries,hkv=on", "%s %s", join(io.warnings).c_str(), common_io_engine_str(io).c_str());
        io = common_io_engine_parse("reveries,hkv=on,hkv-recall=256");
        CHECK(io.warnings.empty() && common_io_engine_to_llama(io).kv_recall == 256 && common_io_engine_str(io) == "reveries,hkv=on,hkv-recall=256", "%s %s", join(io.warnings).c_str(), common_io_engine_str(io).c_str());
        CHECK(common_io_engine_to_llama(common_io_engine_parse("reveries,hkv=on,hkv=off")).kv_recall == 0, "hkv=off after on");
        CHECK(common_io_engine_help().find("hkv=on|off") != std::string::npos && common_io_engine_help().find("hkv-recall=N") != std::string::npos, "help of hkv");
    }

    CHECK(common_io_engine_parse("reveries").cache_routing == 0.0f && common_io_engine_to_llama(common_io_engine_parse("reveries")).cache_routing == 0.0f, "cache-routing is off");
    const std::pair<const char *, float> routings[] = { { "10%", 0.10f }, { "25", 0.25f }, { "2.5%", 0.025f }, { "100%", 1.0f }, { "off", 0.0f }, { "0%", 0.0f } };
    for (const auto & [text, value] : routings) {
        const auto io = common_io_engine_parse(std::string("reveries,cache-routing=") + text);
        CHECK(io.warnings.empty() && std::fabs(io.cache_routing - value) < 1e-6f && std::fabs(common_io_engine_to_llama(io).cache_routing - value) < 1e-6f, "cache-routing=%s gives %g", text, io.cache_routing);
        CHECK(common_io_engine_parse(common_io_engine_str(io)).cache_routing == io.cache_routing, "%s", common_io_engine_str(io).c_str());
    }
    CHECK(common_io_engine_str(common_io_engine_parse("reveries,cache-routing=10%")) == "reveries,cache-routing=10%", "cache-routing in the value");
    {
        // with permission: still off until the trial
        const auto io = common_io_engine_parse("reveries,cache-routing=auto:25%");
        CHECK(io.warnings.empty() && io.cache_routing == 0.0f && io.cache_routing_max == 0.25f && common_io_engine_to_llama(io).cache_routing == 0.0f, "cache-routing=auto:25%%");
        CHECK(common_io_engine_str(io) == "reveries,cache-routing=auto:25%", "%s", common_io_engine_str(io).c_str());
        CHECK(common_io_engine_parse("reveries,cache-routing=auto:25%,cache-routing=off").cache_routing_max == 0.0f, "off after auto");
        CHECK(common_io_engine_parse("reveries,cache-routing=auto:25%,cache-routing=10%").cache_routing_max == 0.0f, "10%% after auto");
    }
    // drafts: the tokens with a copy from the chat
    const std::pair<const char *, int> copies[] = { { "auto", -1 }, { "on", 11 }, { "off", 0 }, { "0", 0 }, { "1", 1 }, { "11", 11 }, { "30", 30 } };
    for (const auto & [text, value] : copies) {
        const auto io = common_io_engine_parse(std::string("reveries,draft-copy=") + text);
        CHECK(io.warnings.empty() && io.draft_copy == value, "draft-copy=%s gives %d", text, io.draft_copy);
        CHECK(common_io_engine_parse(common_io_engine_str(io)).draft_copy == value, "%s", common_io_engine_str(io).c_str());
    }
    for (const char * off : { "draft-vocab=off", "draft-pass=off", "draft-depth=off", "draft-copy=off" }) {
        const auto io = common_io_engine_parse(std::string("reveries,") + off);
        CHECK(io.warnings.empty() && common_io_engine_str(io) == std::string("reveries,") + off, "%s: %s", off, common_io_engine_str(io).c_str());
        CHECK(common_io_engine_help().find(std::string(off).substr(0, std::string(off).find('=')) + "=auto|on|off") != std::string::npos, "help of %s", off);
    }
    // taking tokens back needs at most 2% of the GPU memory
    CHECK(common_io_engine_draft_copy(-1, 0, 16*GiB) == 11, "nothing kept for a token");
    CHECK(common_io_engine_draft_copy(-1, 17*MiB, 16*GiB) == 11, "17 MiB for a token");
    CHECK(common_io_engine_draft_copy(-1, 40*MiB, 16*GiB) == 8, "40 MiB for a token");
    CHECK(common_io_engine_draft_copy(-1, 17*MiB, 8*GiB) == 9, "a smaller GPU");
    CHECK(common_io_engine_draft_copy(-1, 109*MiB, 16*GiB) == 3, "109 MiB for a token");
    CHECK(common_io_engine_draft_copy(-1, 1*GiB, 16*GiB) == 0, "less than 3 are not worth it");
    CHECK(common_io_engine_fit_copy(11, 32) == 11 && common_io_engine_fit_copy(11, 12) == 11 && common_io_engine_fit_copy(11, 8) == 7 &&
            common_io_engine_fit_copy(11, 4) == 3 && common_io_engine_fit_copy(11, 3) == 0 && common_io_engine_fit_copy(0, 32) == 0, "as many as the cache holds");
    CHECK(common_io_engine_draft_copy(20, 1*GiB, 16*GiB) == 20 && common_io_engine_draft_copy(0, 0, 16*GiB) == 0, "as asked");
    // cpu-share: the batches that leave their experts to the CPU
    CHECK(common_io_engine_cpu_batch(128, 1300.0, 3000.0, 512) == 512, "much faster on the CPU");
    CHECK(common_io_engine_cpu_batch(128, 1300.0, 3000.0, 256) == 256, "at most as many as asked");
    CHECK(common_io_engine_cpu_batch(128, 1300.0, 1900.0, 512) == 256, "a bit faster on the CPU");
    CHECK(common_io_engine_cpu_batch(128, 1300.0, 1300.0, 512) == 128, "the same");
    CHECK(common_io_engine_cpu_batch(128, 1300.0, 500.0, 512) == 0, "copies are faster");
    CHECK(common_io_engine_cpu_batch(128, 0.0, 500.0, 512) == 0 && common_io_engine_cpu_batch(0, 1.0, 1.0, 512) == 0, "not measured");
    CHECK(common_io_engine_cpu_batch(128, 1300.0, 3000.0, 0) == 0, "switched off");
    // ms per token of off, 1/4, 1/2 and all: the smallest value
    // that is clearly faster
    const std::pair<std::vector<double>, size_t> trials[] = {
        { { 20.0, 20.1, 19.9, 19.8 }, 0 }, { { 20.0, 19.9, 19.5, 19.3 }, 3 }, { { 20.0, 18.0, 17.9, 18.2 }, 1 },
        { { 20.0, 19.0, 18.0, 17.0 }, 3 }, { { 20.0, 21.0, 22.0, 23.0 }, 0 }, { { 20.0, 19.5, 17.1, 17.0 }, 2 }, { {}, 0 }, { { 20.0 }, 0 },
    };
    for (const auto & [ms, want] : trials) {
        CHECK(common_io_engine_routing(ms) == want, "cache-routing trial with %zu values: entry %zu, not %zu", ms.size(), common_io_engine_routing(ms), want);
    }

    // mistakes give a warning, the default stays
    for (const char * bad : { "kv-paging=maybe", "kv-paging=2", "kv-paging=", "kv-pool=-1", "kv-pool=many", "kv-pool=99999", "kv-pool=", "expert-ram=0", "expert-ram=lots", "expert-ram=-5G", "expert-ram=32X", "expert-ram=", "expert-ram=nan",
            "expert-heat=", "lookup=tpu", "prefetch-token=ja", "kv-pageing=on", "expert-ram", "expert-heat", "=on", "=",
            "gemv=fast", "gemv=", "gemm=fast", "gemm=", "cpu-share=half", "cpu-share=", "ram-lock=sometimes", "ram-lock=", "fuse=more", "fuse=", "replay=fast", "replay=", "short-list=2", "short-list=", "cache-routing", "cache-routing=", "cache-routing=-5%", "cache-routing=150%", "cache-routing=auto", "cache-routing=auto:", "cache-routing=auto:0%", "cache-routing=auto:-5%", "cache-routing=auto:lots", "cache-routing=auto:200%", "cache-routing=lots", "cache-routing=10x", "cache-routing=on",
            "draft-vocab=some", "draft-vocab=", "draft-pass=two", "draft-depth=3", "draft-depth=", "draft-copy=31", "draft-copy=100", "draft-copy=-2", "draft-copy=lots", "draft-copy=",
            "ram-max=lots", "ram-max=0", "ram-max=-1G", "ram-max=", "ram-max",
            "hkv=auto", "hkv=", "hkv-recall=0", "hkv-recall=1025", "hkv-recall=-1", "hkv-recall=many", "hkv-recall=", "hkv-recall",
            "fixed-weights=q4", "fixed-weights=6", "fixed-weights=on", "fixed-weights=", "fixed-weights" }) {
        const auto io = common_io_engine_parse(std::string("reveries,") + bad);
        std::string name = bad;
        name = name.substr(0, name.find('='));
        CHECK(io.reveries && io.warnings.size() == 1 && mentions(io.warnings, name), "%s: %s", bad, join(io.warnings).c_str());
        CHECK(common_io_engine_str(io) == "reveries", "%s: %s", bad, common_io_engine_str(io).c_str());
    }
    {
        const auto io = common_io_engine_parse("genesis,kv-paging=on");
        CHECK(!io.reveries && mentions(io.warnings, "kv-paging=on"), "%s", join(io.warnings).c_str());
    }
    for (const char * bad : { "", ",", "revery", "on", "kv-paging=on", "reveries kv-paging=on" }) {
        bool thrown = false;
        try {
            common_io_engine_parse(bad);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        CHECK(thrown, "'%s' is no engine", bad);
    }
    CHECK(common_io_engine_help().find("kv-paging=auto|on|off") != std::string::npos, "help");
    CHECK(common_io_engine_help().find("cache-routing=off|N%|auto:N%") != std::string::npos, "help of cache-routing");
}

// the short list and the whole one give a sampler the same words
static void test_short_list() {
    common_params_sampling standard;
    CHECK(common_short_list_init(standard, false).top_k == 0, "off without the option");
    standard.short_list = true;
    CHECK(common_short_list_init(standard, false).top_k == standard.top_k, "top-k is the first one that acts");
    CHECK(common_short_list_init(standard, true).top_k == 0, "a bias needs all words");
    common_params_sampling p = standard;
    p.penalty_repeat = 1.1f;
    CHECK(common_short_list_init(p, false).top_k == 0, "a penalty needs all words");
    p = standard;
    p.mirostat = 2;
    CHECK(common_short_list_init(p, false).top_k == 0, "mirostat needs all words");
    p = standard;
    p.top_k = 0;
    CHECK(common_short_list_init(p, false).min_p == 0.0f, "top-p before min-p needs all words");
    p.top_p = 1.0f;
    CHECK(common_short_list_init(p, false).min_p == p.min_p && common_short_list_init(p, false).top_k == 0, "min-p is the first one that acts");
    p.min_keep = 2;
    CHECK(common_short_list_init(p, false).min_p == 0.0f, "min-keep needs all words");

    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    int n_short = 0;
    int n_whole = 0;
    for (int i = 0; i < 1200; ++i) {
        const int n_vocab = std::array<int, 7> { 1, 31, 45, 1000, 1024, 32771, 131072 }[i % 7];
        std::vector<float> logits(n_vocab);
        const float scale = i % 3 == 0 ? 0.5f : 4.0f;
        for (float & x : logits) {
            x = scale*normal(rng);
            if (i % 5 == 1) {
                x = std::round(x*64.0f)/64.0f; // some are equal
            }
            if (i % 5 == 2 && rng() % 3 != 0) {
                x = -INFINITY;
            }
        }
        common_short_list cut;
        if (i % 2 == 0) {
            cut.top_k = std::array<int, 6> { 1, 2, 20, 40, 64, 1000 }[rng() % 6];
        } else {
            cut.min_p = std::array<float, 4> { 0.005f, 0.05f, 0.5f, 0.99f }[rng() % 4];
        }
        std::vector<llama_token_data> a, b;
        for (int id = 0; id < n_vocab; ++id) {
            a.push_back({ id, logits[id], 0.0f });
        }
        llama_sampler * sampler = cut.top_k > 0 ? llama_sampler_init_top_k(cut.top_k) : llama_sampler_init_min_p(cut.min_p, 1);
        llama_token_data_array whole = { a.data(), a.size(), -1, false };
        llama_sampler_apply(sampler, &whole);
        if (common_short_list_fill(cut, logits.data(), n_vocab, b)) {
            llama_token_data_array list = { b.data(), b.size(), -1, cut.top_k > 0 };
            llama_sampler_apply(sampler, &list);
            bool same = list.size == whole.size && list.sorted == whole.sorted;
            for (size_t j = 0; same && j < list.size; ++j) {
                same = list.data[j].id == whole.data[j].id && list.data[j].logit == whole.data[j].logit;
            }
            CHECK(same, "list %d: %d words, top-k %d, min-p %g: %d and %d words left", i, n_vocab, cut.top_k, cut.min_p, (int) list.size, (int) whole.size);
            n_short++;
        } else {
            n_whole++;
        }
        llama_sampler_free(sampler);
    }
    CHECK(n_short > 800 && n_whole > 50, "%d short lists, %d whole ones", n_short, n_whole);
}

// the speed that counts is the one that lasts
static void test_link() {
    const std::pair<std::vector<double>, double> cases[] = {
        { { 52.1, 52.6, 52.4, 52.5, 52.6 }, 52.5 }, // fast
        { {  6.7,  6.6,  6.7,  6.8,  6.7 },  6.7 }, // slow
        { {  6.7, 31.0,  6.6,  6.7, 28.0 },  6.7 }, // slow, some copies look fast
        { { 52.6,  3.1, 52.4, 52.5,  9.0 }, 52.4 }, // fast, some copies wait
        { {  6.7, 30.0 }, 6.7 },                    // the lower one of two
        { {}, 0.0 },                                // not measured
        { { 0.0, 0.0, 0.0 }, 0.0 },
    };
    common_params_io_engine io = common_io_engine_parse("reveries");
    for (const auto & [samples, want] : cases) {
        common_io_pc pc;
        std::string why;
        pc.link_gbps = common_io_link_gbps(samples);
        CHECK(std::fabs(pc.link_gbps - want) < 1e-9, "%.1f instead of %.1f GB/s", pc.link_gbps, want);
        const bool slow = want > 0.0 && want < 12.0;
        CHECK(common_io_engine_cpu_share(io, pc, why) == (slow ? 1.0f : 0.0f) && why.find(want == 0.0 ? "not measured" : slow ? "slow" : "fast") != std::string::npos, "%.1f GB/s: %s", want, why.c_str());
    }
}

// without Resizable BAR the engine says so and stops
static void test_rebar() {
    const std::vector<std::string> gpus = { "ROCm0 (a card)", "ROCm1 (another card)" };
    const std::pair<const char *, bool> cases[] = {
        { "reveries",            true  },
        { "reveries,replay=on",  true  },
        { "reveries,replay=off", false },
        { "genesis",             false },
    };
    for (const auto & [value, stops] : cases) {
        const common_params_io_engine io = common_io_engine_parse(value);
        CHECK(common_io_engine_rebar(io, {}).empty(), "%s stops with Resizable BAR", value);
        const std::vector<std::string> text = common_io_engine_rebar(io, gpus);
        CHECK(text.empty() == !stops, "%s: %s", value, join(text).c_str());
        for (const std::string & what : { gpus[0], gpus[1], std::string("WARNING"), std::string("does not work"), std::string("stops"),
                std::string("Resizable BAR is off"), std::string("Above 4G Decoding"), std::string("genesis"), std::string("replay=off") }) {
            CHECK(!stops || mentions(text, what), "%s does not mention: %s", value, what.c_str());
        }
    }
}

// a model and what it takes
struct fake_model {
    const char * name;
    common_io_model facts;
    int64_t base;        // GPU memory for the other weights
    int64_t experts;
    int64_t layer;       // the experts of a layer
    double  kv_gpu;      // bytes per token of context on the GPU without paging
    double  kv_index;    // and with paging
    double  kv_ram;
    bool    paging;      // has an index
    bool    early;       // selects its experts early
    int64_t step_min;    // RAM for the experts of one step
    int     tensors;     // expert tensors of a layer
    int64_t draft = 1200*MiB; // a draft model with its context
};

static const fake_model models[] = {
    { "nano",  { 512, 1048576, 4096 },  5300*MiB, 45696*MiB, 1632*MiB, 11.7*1024, 2.3*1024, 9.0*1024, true,  true,  1150*MiB, 2 },
    { "qwen",  { 256, 262144,  4096 },  5600*MiB, 17300*MiB,  440*MiB, 21.0*1024, 3.0*1024, 18.*1024, true,  false,  500*MiB, 3 },
    { "other", { 64,  131072,  4096 },  3500*MiB, 12000*MiB,  300*MiB, 30.0*1024, 0,        0,        false, false,  600*MiB, 3 },
    { "huge",  { 384, 163840,  4096 }, 24000*MiB, 380*GiB,   6400*MiB, 60.0*1024, 0,        0,        false, false, 4000*MiB, 3 },
    { "dense", { 0,   131072,  4096 },  8000*MiB, 0,          0,       50.0*1024, 0,        0,        false, false,  0,       0 },
};

struct fake {
    const fake_model   & m;
    const common_io_pc & pc;
    bool can_prefetch = true; // the GPU backend has the operations
    bool has_draft    = false;
    int  n_measured   = 0;
    double kv_heads   = 0.0;  // bytes per token, heads move older ones to RAM
    uint32_t window   = 8192; // of these heads: smaller contexts stay whole
    bool     hkv      = false; // all tokens in RAM too, 10/17 of their bytes on the GPU
    int64_t  work     = 0;    // of 4096 tokens, for large products

    bool measure(const common_io_sizes & s, common_io_need & need) {
        n_measured++;
        need = {};
        const bool paged = s.kv_paging && m.paging && can_prefetch;
        need.why_kv_paging       = s.kv_paging && !paged ? "no index" : "";
        need.why_prefetch_token  = s.prefetch_token  && !(m.early && can_prefetch) ? "late" : "";
        need.why_prefetch_prompt = s.prefetch_prompt && (!can_prefetch || (!s.two_layers && !s.one_tensor && !m.early)) ? "no operation" : "";
        need.why_lookup_gpu      = s.lookup_gpu && !pc.gpu_lookup ? "only NVIDIA" : "";
        const size_t n = pc.gpus.size();
        need.gpus.resize(n);
        const bool ram = s.experts_ram || n == 0;
        int64_t sum = 0;
        for (const int64_t g : pc.gpus) {
            sum += g;
        }
        // a large batch copies one or two layers, or one tensor
        const bool    tensor  = s.prefetch_prompt && s.one_tensor && need.why_prefetch_prompt.empty() && m.tensors > 0;
        const int64_t layers  = !ram ? 0 : tensor ? m.layer/m.tensors : m.layer*(s.prefetch_prompt && s.two_layers && need.why_prefetch_prompt.empty() && s.cache > 0 && s.n_ubatch >= 2048 ? 2 : 1);
        const int64_t compute = layers + (int64_t) s.n_ubatch*300*1024 + (paged ? 0 : (int64_t) s.n_ubatch*s.n_ctx*2);
        const double heads = paged || !s.kv_windows || kv_heads <= 0.0 ? 0.0 : hkv ? m.kv_gpu : window + s.n_ubatch < s.n_ctx ? std::min(kv_heads, 0.8*m.kv_gpu) : 0.0; // in RAM
        const double saved = hkv ? heads*7/17 : heads;
        // the layers are split by the free memory
        double rest = 0.0;
        for (size_t i = 0; i < n; i++) {
            auto & g = need.gpus[i];
            const double part = (double) pc.gpus[i]/sum;
            const int64_t base = s.fixed_bits > 0 && s.fixed_bits < 8 ? m.base*(2*s.fixed_bits + 1)/17 : m.base; // the file has 8 bits
            g.model   = (int64_t) (part*(base + (ram ? 0 : m.experts) + (has_draft && s.draft ? m.draft : 0)));
            g.context = (int64_t) (part*(paged ? m.kv_index : m.kv_gpu - saved)*s.n_ctx) + 100*MiB;
            g.compute = compute;
            g.lent    = ram && s.cache > 0 && pc.two_queues && s.n_ubatch > 32 ? compute*9/10 : 0;
            g.work    = work*s.n_ubatch/4096;
            rest += (double) std::max<int64_t>(pc.gpus[i] - g.model - g.context, 1);
        }
        for (size_t i = 0; i < n; i++) {
            auto & g = need.gpus[i];
            g.cache = (int64_t) ((double) s.cache*std::max<int64_t>(pc.gpus[i] - g.model - g.context, 1)/rest);
        }
        need.experts        = ram ? m.experts : 0;
        // rows in a file: one step's rows and the maps stay in RAM
        need.ram_context    = !paged ? 0 : s.kv_share <= 0.0 ? (int64_t) (m.kv_ram*s.n_ctx) : (int64_t) (m.kv_ram*s.n_ctx*std::max(s.kv_share, 0.1)) + 64*MiB;
        need.ram_heads      = (int64_t) (heads*s.n_ctx);
        need.hkv            = hkv && heads > 0.0;
        need.ram_context   += need.ram_heads;
        need.ram_compute    = 150*MiB;
        need.expert_ram_min = m.step_min;
        return true;
    }
};

static common_io_plan decide(const common_io_wish & wish, const common_io_pc & pc, fake & f) {
    return common_io_engine_decide(wish, pc, f.m.facts, [&](const common_io_sizes & s, common_io_need & n) { return f.measure(s, n); });
}

// the older tokens of single heads fit in RAM beside the experts
static bool heads_fit(const common_io_wish & wish, const common_io_pc & pc, const common_io_need & need) {
    const int64_t experts = wish.io.expert_ram > 0 ? std::min(std::max(wish.io.expert_ram, need.expert_ram_min), need.experts) : need.experts;
    const int64_t prompts = wish.prompt_ram_given ? wish.prompt_ram : std::min<int64_t>(wish.prompt_ram, 512*MiB);
    const int64_t rest    = need.ram_weights + need.ram_compute;
    const int64_t room    = wish.io.ram_max > 0 ? wish.io.ram_max : pc.ram == 0 || (wish.io.ram_max == 0 && wish.no_lowering) ? INT64_MAX/2 :
        wish.io.ram_max < 0 ? pc.ram - 4*GiB - rest - prompts : pc.ram - 2*GiB - rest;
    return need.ram_heads == 0 || experts + need.ram_context <= room;
}

// kv-heads: never less than without it
static void check_heads(const common_io_wish & wish, const common_io_pc & pc, const fake & f, const common_io_plan & plan, const std::string & info) {
    fake other = f;
    other.kv_heads = 0.0;
    const common_io_plan without = decide(wish, pc, other);
    const auto & s = plan.sizes;
    const auto & w = without.sizes;
    if (plan.idle != without.idle) {
        // it can make the model fit, whole or beside its experts
        CHECK(s.kv_windows && (plan.whole || (plan.idle.empty() && without.reset)), "idle '%s' without the option, %s", without.idle.c_str(), info.c_str());
        return;
    }
    if (!plan.idle.empty()) {
        return;
    }
    // with more room on the GPU fewer weights lose bits, or none
    CHECK(s.fixed_bits == w.fixed_bits || without.forced || (w.fixed_bits > 0 && (s.fixed_bits == 0 || s.fixed_bits > w.fixed_bits)), "weights in %d bits, without the option %d, %s", s.fixed_bits, w.fixed_bits, info.c_str());
    if (s.fixed_bits != w.fixed_bits) {
        return;
    }
    const auto experts = [&](const common_io_sizes & x) { return !x.mapped ? f.m.experts : std::min(x.expert_ram + x.expert_cached, f.m.experts); };
    CHECK((s.draft > w.draft || (s.draft == w.draft && s.n_ctx >= w.n_ctx)) && s.mapped == w.mapped && experts(s) >= experts(w),
        "less than without kv-heads: ctx %u, experts in RAM %" PRId64 " MiB, mapped %d, %s", w.n_ctx, experts(w)/MiB, w.mapped, info.c_str());
    CHECK(s.kv_windows || (s.n_ctx == w.n_ctx && s.n_ubatch == w.n_ubatch && s.cache == w.cache && s.prefetch_prompt == w.prefetch_prompt && s.two_layers == w.two_layers && s.one_tensor == w.one_tensor && s.prompt_ram == w.prompt_ram),
        "not as without kv-heads: ctx %u, ubatch %u, cache %" PRId64 " MiB, %s", w.n_ctx, w.n_ubatch, w.cache/MiB, info.c_str());
}

// the plan fits, and each change has a warning
static void test_second_gpu() {
    typedef std::vector<common_io_gpu> gpus;
    const auto check = [](const char * what, common_io_switch wish, const gpus & list, int64_t model, int first, int second, const char * why) {
        const common_io_two_gpus res = common_io_engine_second_gpu(wish, list, model);
        CHECK(res.second == second && (second < 0 || res.first == first) && res.why.find(why) != std::string::npos,
            "second-gpu, %s: %d and %d (%s)", what, res.first, res.second, res.why.c_str());
    };
    const common_io_gpu fast = { 25.0, 15*GiB, true };
    const common_io_gpu slow = {  3.2,  7*GiB, true };
    const int64_t model = 48*GiB;
    check("a slow link",          COMMON_IO_AUTO, { fast, slow },                      model,  0,  1, "slow");
    check("the other order",      COMMON_IO_AUTO, { slow, fast },                      model,  1,  0, "slow");
    check("three GPUs",           COMMON_IO_AUTO, { fast, slow, fast },                model,  0,  1, "slow");
    check("one GPU",              COMMON_IO_AUTO, { fast },                            model,  0, -1, "no second GPU");
    check("one GPU, =on",         COMMON_IO_ON,   { fast },                            model,  0, -1, "no second GPU");
    check("no GPU",               COMMON_IO_ON,   {},                                  model, -1, -1, "no second GPU");
    check("switched off",         COMMON_IO_OFF,  { fast, slow },                      model,  0, -1, "switched off");
    check("the same link",        COMMON_IO_AUTO, { fast, fast },                      model,  0, -1, "similar");
    check("the same link, =on",   COMMON_IO_ON,   { fast, fast },                      model,  0,  1, "similar");
    check("a small model",        COMMON_IO_AUTO, { fast, slow },                      20*GiB, 0, -1, "fits");
    check("a small model, =on",   COMMON_IO_ON,   { fast, slow },                      20*GiB, 0,  1, "slow");
    check("not in --device",      COMMON_IO_AUTO, { fast, { 3.2, 7*GiB, false } },     model,  0, -1, "no second GPU");
    check("not in --device, =on", COMMON_IO_ON,   { fast, { 3.2, 7*GiB, false } },     model,  0,  1, "slow");
    check("a full GPU",           COMMON_IO_ON,   { fast, { 3.2, 100*MiB, true } },    model,  0, -1, "too little");
    check("an unknown link",      COMMON_IO_ON,   { fast, { 0.0, 7*GiB, true } },      model,  0, -1, "no second GPU");
}

// the plan fits, and each change has a warning
static void check_plan(const common_io_wish & wish, const common_io_pc & pc, fake & f, const std::string & what) {
    const common_io_plan plan = decide(wish, pc, f);
    const auto & s = plan.sizes;
    const std::string info = what + ": ctx " + std::to_string(s.n_ctx) + ", ubatch " + std::to_string(s.n_ubatch) + ", cache " + std::to_string(s.cache/MiB) + " MiB, expert RAM " + std::to_string(s.expert_ram/MiB) +
        ", paging " + std::to_string(s.kv_paging) + ", KV in RAM " + std::to_string(s.kv_share) + ", prompt " + std::to_string(s.prefetch_prompt) + ", idle '" + plan.idle + "' " + join(plan.warnings);

    // up to three more plans, with fewer bits for some weights
    CHECK(f.n_measured <= (plan.reset || plan.forced || s.fixed_bits > 0 ? 240 : f.kv_heads > 0.0 ? 120 : 60), "%d measurements, %s", f.n_measured, info.c_str());
    const int32_t bits = wish.io.fixed_bits;
    CHECK(s.fixed_bits == (!plan.idle.empty() ? 0 : bits >= 0 ? bits : s.fixed_bits), "%d bits, %s", s.fixed_bits, info.c_str());
    CHECK(bits >= 0 || s.fixed_bits == 0 || mentions(plan.warnings, "the answers change"), "%d bits, %s", s.fixed_bits, info.c_str());
    CHECK(bits <= 0 || s.fixed_bits > 0 || mentions(plan.warnings, "fixed-weights"), "%s", info.c_str());
    if (f.kv_heads > 0.0) {
        check_heads(wish, pc, f, plan, info);
    }
    CHECK(plan.whole == mentions({ plan.idle }, "the whole model fits"), "%s", info.c_str());
    if (plan.whole) {
        common_io_sizes all;
        all.n_ctx      = wish.n_ctx    > 0 ? wish.n_ctx    : wish.no_lowering ? f.m.facts.n_ctx_train : std::min(f.m.facts.n_ctx_train, 32768u);
        all.n_ubatch   = wish.n_ubatch > 0 ? wish.n_ubatch : 512;
        all.kv_windows = s.kv_windows;
        common_io_need need;
        f.measure(all, need);
        for (size_t i = 0; i < pc.gpus.size(); i++) {
            CHECK(need.gpus[i].total() <= pc.gpus[i], "GPU %zu: %" PRId64 " of %" PRId64 " MiB, %s", i, need.gpus[i].total()/MiB, pc.gpus[i]/MiB, info.c_str());
        }
        CHECK(heads_fit(wish, pc, need), "%" PRId64 " MiB for the heads, %s", need.ram_heads/MiB, info.c_str());
        CHECK(s.kv_windows || mentions(plan.warnings, f.hkv ? "hkv is off" : "kv-heads"), "%s", info.c_str());
    }
    if (!plan.idle.empty()) {
        CHECK(!s.kv_paging && !s.prefetch_token && !s.prefetch_prompt && !s.lookup_gpu && s.expert_ram == 0, "%s", info.c_str());
        CHECK(wish.cache == 0 || s.cache == wish.cache || mentions(plan.warnings, "--moe-cache-mib") || plan.reset, "%s", info.c_str());
        CHECK(!plan.reset || !plan.warnings.empty(), "%s", info.c_str());
        return;
    }

    common_io_need need;
    f.measure(s, need);
    CHECK(need.why_kv_paging.empty() && need.why_prefetch_token.empty() && need.why_prefetch_prompt.empty() && need.why_lookup_gpu.empty(), "%s", info.c_str());
    if (!wish.no_lowering) {
        for (size_t i = 0; i < pc.gpus.size(); i++) {
            CHECK(need.gpus[i].total() + need.gpus[i].work <= pc.gpus[i] - 600*MiB, "GPU %zu: %" PRId64 " of %" PRId64 " MiB, %s", i, need.gpus[i].total()/MiB, pc.gpus[i]/MiB, info.c_str());
        }
        if (pc.ram > 0 && wish.io.ram_max <= 0) {
            // what cannot be given back
            const int64_t pinned = s.expert_ram > 0 ? std::min(s.expert_ram, need.experts*51/50) : s.mapped ? 0 : need.experts;
            CHECK(pc.pinned_max == 0 || pinned == 0 || pinned + need.ram_context - need.ram_heads + need.ram_compute <= pc.pinned_max + need.experts/50, "pinned: %" PRId64 " of %" PRId64 " MiB, %s", pinned/MiB, pc.pinned_max/MiB, info.c_str());
            CHECK(pinned + need.ram_context + need.ram_compute + (s.prompt_ram > 512*MiB ? s.prompt_ram : 0) <= pc.ram || (pinned == 0 && pc.ram < 4*GiB), "RAM: %" PRId64 " of %" PRId64 " MiB, %s",
                (pinned + need.ram_context + need.ram_compute + s.prompt_ram)/MiB, pc.ram/MiB, info.c_str());
        }
    }
    // ram-max: also with --fit off
    if (wish.io.ram_max > 0 || (wish.io.ram_max < 0 && pc.ram > 0)) {
        const int64_t prompts = wish.prompt_ram_given ? wish.prompt_ram : std::min<int64_t>(wish.prompt_ram, 512*MiB);
        const int64_t cap     = wish.io.ram_max > 0 ? wish.io.ram_max : pc.ram - 4*GiB - need.ram_weights - need.ram_compute - prompts;
        const int64_t pinned  = s.expert_ram > 0 ? s.expert_ram : s.mapped ? 0 : need.experts;
        CHECK(pinned + s.expert_cached + need.ram_context <= std::max<int64_t>(cap, 0), "RAM limit: %" PRId64 " + %" PRId64 " + %" PRId64 " of %" PRId64 " MiB, %s", pinned/MiB, s.expert_cached/MiB, need.ram_context/MiB, cap/MiB, info.c_str());
        CHECK(plan.ram_cap == std::max<int64_t>(cap, 1), "the limit is %" PRId64 " of %" PRId64 " MiB, %s", plan.ram_cap/MiB, cap/MiB, info.c_str());
    } else {
        CHECK(plan.ram_cap == 0, "no limit, %s", info.c_str());
    }
    CHECK(s.kv_windows || (f.kv_heads > 0.0 && mentions(plan.warnings, f.hkv ? "hkv is off" : "kv-heads")), "%s", info.c_str());
    CHECK(heads_fit(wish, pc, need), "%" PRId64 " MiB for the heads, %s", need.ram_heads/MiB, info.c_str());
    CHECK(s.cache >= std::min(wish.cache > 0 ? wish.cache : GiB, 200*MiB) && s.n_ctx > 0 && s.n_ubatch > 0, "%s", info.c_str());
    CHECK(s.expert_ram == 0 || s.mapped, "%s", info.c_str());
    CHECK(s.expert_cached == 0 || (pc.pinned_max > 0 && s.expert_ram > 0 && s.expert_ram <= pc.pinned_max && s.expert_ram + s.expert_cached <= need.experts), "page cache %" PRId64 " MiB, %s", s.expert_cached/MiB, info.c_str());
    CHECK(s.expert_ram == 0 || s.expert_ram >= need.expert_ram_min, "%s", info.c_str());
    CHECK(!s.prefetch_prompt || !s.mapped || s.expert_ram > 0, "%s", info.c_str());
    CHECK(pc.pinned || wish.load_mode || wish.io.expert_ram >= 0 || (s.mapped && s.expert_ram == 0), "%s", info.c_str());

    CHECK(wish.n_ctx    == 0 || s.n_ctx    == wish.n_ctx    || mentions(plan.warnings, "--ctx-size"),      "%s", info.c_str());
    CHECK(wish.n_ubatch == 0 || s.n_ubatch == wish.n_ubatch || mentions(plan.warnings, "--ubatch-size"),   "%s", info.c_str());
    CHECK(wish.cache    == 0 || s.cache    == wish.cache    || mentions(plan.warnings, "--moe-cache-mib"), "%s", info.c_str());
    CHECK(wish.n_ctx    == 0 || s.n_ctx    <= wish.n_ctx,    "%s", info.c_str());
    CHECK(wish.cache    == 0 || s.cache    <= wish.cache,    "%s", info.c_str());
    CHECK(!wish.load_mode || s.mapped == wish.mapped || mentions(plan.warnings, "--load-mode"), "%s", info.c_str());
    CHECK(!wish.prompt_ram_given || s.prompt_ram == wish.prompt_ram || mentions(plan.warnings, "--cache-ram"), "%s", info.c_str());
    const std::tuple<common_io_switch, bool, const char *> switches[] = {
        { wish.io.kv_paging, s.kv_paging, "kv-paging" }, { wish.io.prefetch_token, s.prefetch_token, "prefetch-token" }, { wish.io.prefetch_prompt, s.prefetch_prompt, "prefetch-prompt" }, { wish.io.lookup_gpu, s.lookup_gpu, "lookup" },
    };
    for (const auto & [asked, on, name] : switches) {
        CHECK(asked != COMMON_IO_OFF || !on, "%s is on, %s", name, info.c_str());
        CHECK(asked != COMMON_IO_ON  ||  on || mentions(plan.warnings, name), "%s, %s", name, info.c_str());
    }
    CHECK(!wish.draft || s.draft || mentions(plan.warnings, "draft model"), "%s", info.c_str());
    CHECK(!s.one_tensor || (s.prefetch_prompt && !s.two_layers), "%s", info.c_str());
    // cpu-share: on a slow link the CPU computes the misses
    {
        common_params_io_engine io = common_io_engine_parse("reveries");
        common_io_pc pc;
        std::string why;
        pc.link_gbps = 6.7;
        CHECK(common_io_engine_cpu_share(io, pc, why) == 1.0f && why.find("slow") != std::string::npos, "cpu-share=auto on a slow link");
        pc.link_gbps = 52.6;
        CHECK(common_io_engine_cpu_share(io, pc, why) == 0.0f && why.find("fast") != std::string::npos, "cpu-share=auto on a fast link");
        pc.link_gbps = 0.0;
        CHECK(common_io_engine_cpu_share(io, pc, why) == 0.0f && why.find("not measured") != std::string::npos, "cpu-share=auto without a measurement");
        io.cpu_share = COMMON_IO_ON;
        pc.link_gbps = 52.6;
        CHECK(common_io_engine_cpu_share(io, pc, why) == 1.0f, "cpu-share=on on a fast link");
        pc.gpu_shares_ram = true;
        CHECK(common_io_engine_cpu_share(io, pc, why) == 0.0f && why.find("shares the RAM") != std::string::npos, "cpu-share=on with an integrated GPU");
        pc.gpu_shares_ram = false;
        pc.pinned = false;
        CHECK(common_io_engine_cpu_share(io, pc, why) == 0.0f, "cpu-share=on without pinned RAM");
        pc.pinned = true;
        pc.link_gbps = 6.7;
        io.cpu_share = COMMON_IO_OFF;
        CHECK(common_io_engine_cpu_share(io, pc, why) == 0.0f && why == "switched off", "cpu-share=off on a slow link");
    }

    // a KV file: on a drive, with paging, and with a warning
    CHECK(s.kv_share == 0.0 || (s.kv_share > 0.0 && s.kv_share < 1.0 && s.kv_paging && pc.kv_drive >= 0), "%s", info.c_str());
    CHECK(s.kv_share == 0.0 || wish.io.kv_ram > 0 || (wish.n_ctx > 0 && mentions(plan.warnings, "the KV cache does not fit in the RAM")), "%s", info.c_str());
    CHECK(wish.io.kv_ram != 0 || s.kv_share == 0.0, "%s", info.c_str());
    // a given kv-ram is kept, or a warning says why not
    CHECK(wish.io.kv_ram <= 0 || !s.kv_paging || need.ram_context <= wish.io.kv_ram || mentions(plan.warnings, "kv-ram="), "KV in RAM: %" PRId64 " of %" PRId64 " MiB, %s", need.ram_context/MiB, wish.io.kv_ram/MiB, info.c_str());
    // nothing given: no warning, except what makes it slower
    if (s.draft && wish.n_ctx == 0 && wish.n_ubatch == 0 && wish.cache == 0 && !wish.load_mode && !wish.prompt_ram_given && wish.io.kv_paging != COMMON_IO_ON && wish.io.prefetch_token != COMMON_IO_ON &&
            wish.io.prefetch_prompt != COMMON_IO_ON && wish.io.lookup_gpu != COMMON_IO_ON && wish.io.expert_ram < 0 && wish.io.kv_ram < 0 && wish.io.ram_max < 0 && bits >= 0 && s.kv_windows) {
        CHECK(plan.warnings.empty() || (s.one_tensor && plan.warnings.size() == 1 && mentions(plan.warnings, "a layer of experts does not fit")), "%s", info.c_str());
    }
}

// fewer bits for the weights that every token needs, only if
// they do not fit otherwise, or if the user wants it
static void test_fixed_weights() {
    fake_model flash = models[0];
    flash.name    = "flash";
    flash.base    = 15*GiB;
    flash.experts = 200*GiB;
    flash.layer   = 5700*MiB;
    flash.tensors = 4;
    const auto check = [&](const char * what, const fake_model & m, int64_t gpu, const char * wish, bool runs, int32_t bits, const char * warning) {
        common_io_pc pc;
        pc.gpus = { gpu };
        pc.ram  = 58*GiB;
        fake f { m, pc };
        common_io_wish w;
        w.prompt_ram = 8*GiB;
        w.io = common_io_engine_parse(std::string("reveries,fixed-weights=") + wish);
        const auto plan = decide(w, pc, f);
        CHECK(plan.idle.empty() == runs && plan.sizes.fixed_bits == bits, "%s: %d bits, idle '%s' %s", what, plan.sizes.fixed_bits, plan.idle.c_str(), join(plan.warnings).c_str());
        CHECK(*warning ? mentions(plan.warnings, warning) : !mentions(plan.warnings, "bits") && !mentions(plan.warnings, "fixed-weights"), "%s: %s", what, join(plan.warnings).c_str());
    };
    const fake_model & nano = models[0];
    check("fits as it is",      nano,  16*GiB,  "auto", true,  0, "");
    check("asked for",          nano,  16*GiB,  "q6",   true,  6, "");
    check("8 bits of 8",        nano,  16*GiB,  "q8",   true,  8, "");
    check("all on the GPU",     nano,  80*GiB,  "q6",   false, 0, "fixed-weights is not used");
    check("too large",          flash, 16*GiB,  "file", false, 0, "fixed-weights=auto");
    check("too large, auto",    flash, 16*GiB,  "auto", true,  6, "they get 6 bits");
    check("smaller GPU, auto",  flash, 14*GiB,  "auto", true,  5, "they get 5 bits");
    check("far too large",      flash,  8*GiB,  "auto", false, 0, "");
    check("6 bits too large",   flash,  8*GiB,  "q6",   false, 0, "fixed-weights is not used");
    // --fit off keeps the sizes: only fewer bits can help
    for (const int64_t gpu : { 16*GiB, 8*GiB }) {
        common_io_pc pc;
        pc.gpus = { gpu };
        pc.ram  = 58*GiB;
        fake f { flash, pc };
        common_io_wish w;
        w.prompt_ram  = 8*GiB;
        w.n_ctx       = 32768;
        w.no_lowering = true;
        const auto in_file = decide(w, pc, f);
        CHECK(in_file.forced && in_file.sizes.fixed_bits == 0, "%s", join(in_file.warnings).c_str());
        w.io = common_io_engine_parse("reveries,fixed-weights=auto");
        const auto plan = decide(w, pc, f);
        CHECK(plan.sizes.n_ctx == 32768 && plan.forced == (gpu < 16*GiB) && (plan.sizes.fixed_bits > 0) == !plan.forced, "%d bits, %s", plan.sizes.fixed_bits, join(plan.warnings).c_str());
    }
}

static void test_known() {
    common_io_wish open;
    open.prompt_ram = 8*GiB;
    const fake_model & nano = models[0];
    {
        // a PC like the one it was made on
        common_io_pc pc;
        pc.gpus = { 16092*MiB };
        pc.ram  = 58*GiB;
        fake f { nano, pc };
        const auto plan = decide(open, pc, f);
        CHECK(plan.idle.empty() && plan.sizes.kv_paging && plan.sizes.prefetch_token && plan.sizes.prefetch_prompt && plan.sizes.two_layers && !plan.sizes.mapped && plan.sizes.expert_ram == 0, "%s", join(plan.warnings).c_str());
        CHECK(plan.sizes.n_ctx >= 262144 && plan.sizes.n_ubatch == 4096 && plan.sizes.cache > GiB, "ctx %u, ubatch %u, cache %" PRId64, plan.sizes.n_ctx, plan.sizes.n_ubatch, plan.sizes.cache/MiB);
        CHECK(plan.sizes.prompt_ram < 8*GiB, "%" PRId64, plan.sizes.prompt_ram/MiB);
        CHECK(plan.sizes.ram_lock && plan.why_ram_lock.empty(), "no lock limit: the experts in RAM are locked, %s", plan.why_ram_lock.c_str());
        {
            // a lock limit below the experts: not locked, and =on warns
            common_io_pc limited = pc;
            limited.memlock = 8*GiB;
            fake fl { nano, limited };
            const auto lim = decide(open, limited, fl);
            CHECK(!lim.sizes.ram_lock && lim.why_ram_lock.find("ulimit -l") != std::string::npos && lim.warnings.empty(), "%s | %s", lim.why_ram_lock.c_str(), join(lim.warnings).c_str());
            common_io_wish w = open;
            w.io.ram_lock = COMMON_IO_ON;
            const auto forced = decide(w, limited, fl);
            CHECK(!forced.sizes.ram_lock && mentions(forced.warnings, "ram-lock=on is not possible"), "%s", join(forced.warnings).c_str());
            w.io.ram_lock = COMMON_IO_OFF;
            const auto off = decide(w, pc, f);
            CHECK(!off.sizes.ram_lock && off.why_ram_lock == "switched off" && off.warnings.empty(), "%s", join(off.warnings).c_str());
        }
        {
            // the free RAM is in small pieces: no huge pages
            common_io_pc pieces = pc;
            pieces.ram_huge = 40*GiB;
            fake fp { nano, pieces };
            CHECK(!plan.sizes.small_pages && decide(open, pieces, fp).sizes.small_pages, "40 GiB in large blocks");
            pieces.ram_huge = 56*GiB;
            fake fq { nano, pieces };
            CHECK(!decide(open, pieces, fq).sizes.small_pages, "56 GiB in large blocks");
        }

        // a size that is given comes before one that is not
        common_io_wish w = open;
        w.cache = 7500*MiB;
        w.n_ctx = 262144;
        const auto small_batch = decide(w, pc, f);
        CHECK(small_batch.sizes.cache == 7500*MiB && small_batch.sizes.n_ubatch < 4096 && small_batch.warnings.empty(), "ubatch %u, %s", small_batch.sizes.n_ubatch, join(small_batch.warnings).c_str());
        w.cache    = 8000*MiB;
        w.n_ubatch = 4096;
        const auto large = decide(w, pc, f);
        CHECK(large.sizes.cache < 8000*MiB && large.sizes.n_ctx == 262144 && large.warnings.size() == 1 && mentions(large.warnings, "--moe-cache-mib 8000"), "%s", join(large.warnings).c_str());

        // the given context comes first
        w = open;
        w.n_ctx = 262144;
        w.io.kv_paging = COMMON_IO_OFF;
        const auto unpaged = decide(w, pc, f);
        CHECK(!unpaged.sizes.kv_paging && unpaged.sizes.n_ctx == 262144 && unpaged.sizes.n_ubatch < 4096, "ctx %u, ubatch %u, %s", unpaged.sizes.n_ctx, unpaged.sizes.n_ubatch, join(unpaged.warnings).c_str());

        w.no_lowering = true;
        w.cache = 8000*MiB;
        const auto fixed = decide(w, pc, f);
        CHECK(fixed.sizes.cache == 8000*MiB && fixed.sizes.n_ctx == 262144 && mentions(fixed.warnings, "--fit off"), "%s", join(fixed.warnings).c_str());
    }
    {
        // 8 GB: a layer of experts does not fit, one tensor does
        common_io_pc pc;
        pc.gpus = { 7900*MiB };
        pc.ram  = 58*GiB;
        fake f { nano, pc };
        const auto plan = decide(open, pc, f);
        CHECK(plan.idle.empty() && plan.sizes.prefetch_prompt && plan.sizes.one_tensor && !plan.sizes.two_layers && plan.sizes.cache >= 256*MiB && mentions(plan.warnings, "one expert tensor at a time"),
            "ubatch %u, cache %" PRId64 ", idle '%s' %s", plan.sizes.n_ubatch, plan.sizes.cache/MiB, plan.idle.c_str(), join(plan.warnings).c_str());
        // where a layer needs a smaller context or batch, it wins
        for (const int64_t mib : { 9000, 9300 }) {
            pc.gpus = { mib*MiB };
            fake g { nano, pc };
            const auto tensor = decide(open, pc, g);
            CHECK(tensor.idle.empty() && tensor.sizes.one_tensor && tensor.sizes.n_ctx == 262144 && tensor.sizes.n_ubatch >= (mib == 9300 ? 4096u : 2048u) && tensor.warnings.empty(),
                "%" PRId64 " MiB: ctx %u, ubatch %u %s", mib, tensor.sizes.n_ctx, tensor.sizes.n_ubatch, join(tensor.warnings).c_str());
        }
        // not over a layer with the largest batches, or two layers
        for (const int64_t mib : { 11000, 12500 }) {
            pc.gpus = { mib*MiB };
            fake g { nano, pc };
            const auto layer = decide(open, pc, g);
            CHECK(layer.idle.empty() && layer.sizes.prefetch_prompt && !layer.sizes.one_tensor && layer.sizes.two_layers == (mib == 12500) && layer.warnings.empty(), "%" PRId64 " MiB: %s", mib, join(layer.warnings).c_str());
        }
        // not without prefetch-prompt, nor if a tensor does not fit
        pc.gpus = { 7900*MiB };
        common_io_wish w = open;
        w.io.prefetch_prompt = COMMON_IO_OFF;
        fake h { nano, pc };
        const auto off = decide(w, pc, h);
        CHECK(!off.idle.empty() && !off.sizes.one_tensor, "%s", join(off.warnings).c_str());
        pc.gpus = { 6600*MiB };
        fake k { nano, pc };
        const auto small = decide(open, pc, k);
        CHECK(!small.idle.empty() && !small.sizes.one_tensor, "%s", join(small.warnings).c_str());
    }
    for (const fake_model & m : { models[0], models[1] }) {
        for (const bool draft : { false, true }) {
            // more GPU memory never gives less draft, context, batch
            common_io_pc pc;
            pc.ram = 58*GiB;
            common_io_wish w = open;
            w.draft = draft;
            common_io_sizes last;
            bool any = false;
            for (int64_t mib = 4000; mib <= 16000; mib += 50) {
                pc.gpus = { mib*MiB };
                fake f { m, pc };
                f.has_draft = draft;
                const auto plan = decide(w, pc, f);
                const auto & s = plan.sizes;
                const std::string info = std::string(m.name) + (draft ? " with a draft model, " : ", ") + std::to_string(mib) + " MiB: ctx " + std::to_string(s.n_ctx) + ", ubatch " + std::to_string(s.n_ubatch) +
                    ", draft " + std::to_string(s.draft) + " after ctx " + std::to_string(last.n_ctx) + ", ubatch " + std::to_string(last.n_ubatch) + ", draft " + std::to_string(last.draft) + " " + join(plan.warnings);
                if (!plan.idle.empty()) {
                    CHECK(!any, "%s", info.c_str());
                    continue;
                }
                if (any) {
                    CHECK(s.draft || !last.draft, "%s", info.c_str());
                    CHECK(s.draft != last.draft || s.n_ctx >= last.n_ctx, "%s", info.c_str());
                    CHECK(s.draft != last.draft || s.n_ctx != last.n_ctx || s.two_layers || s.n_ubatch >= last.n_ubatch, "%s", info.c_str());
                }
                last = s;
                any  = true;
            }
        }
    }
    {
        // not enough RAM for all the experts
        common_io_pc pc;
        pc.gpus = { 16092*MiB };
        pc.ram  = 30*GiB;
        fake f { nano, pc };
        const auto plan = decide(open, pc, f);
        CHECK(plan.sizes.mapped && plan.sizes.expert_ram > 20*GiB && plan.sizes.expert_ram < 27*GiB && plan.sizes.prefetch_prompt && plan.warnings.empty(), "%" PRId64 " %s", plan.sizes.expert_ram/MiB, join(plan.warnings).c_str());
        // a mapped model file keeps the pages that it reads
        fake_model with_files = nano;
        with_files.facts.file_bytes = nano.experts + 6*GiB;
        fake g { with_files, pc };
        const auto files = decide(open, pc, g);
        CHECK(files.sizes.mapped && files.sizes.expert_ram <= plan.sizes.expert_ram - 5*GiB && files.sizes.expert_ram > 14*GiB, "%" PRId64 " against %" PRId64, files.sizes.expert_ram/MiB, plan.sizes.expert_ram/MiB);
        pc.drive = false;
        const auto no_drive = decide(open, pc, f);
        CHECK(no_drive.sizes.mapped && no_drive.sizes.expert_ram == 0 && !no_drive.sizes.prefetch_prompt, "%s", join(no_drive.warnings).c_str());

        common_io_wish w = open;
        w.io.expert_ram = 512*MiB;
        pc.drive = true;
        const auto small = decide(w, pc, f);
        CHECK(small.sizes.expert_ram == nano.step_min && mentions(small.warnings, "expert-ram=512 MiB is too small"), "%" PRId64 " %s", small.sizes.expert_ram/MiB, join(small.warnings).c_str());
    }
    {
        // everything fits on the GPU
        common_io_pc pc;
        pc.gpus = { 80*GiB };
        pc.ram  = 58*GiB;
        fake f { nano, pc };
        CHECK(mentions({ decide(open, pc, f).idle }, "whole model"), "idle");
    }
    {
        common_io_pc pc;
        pc.ram = 58*GiB;
        fake f { nano, pc };
        common_io_wish w = open;
        w.cache = GiB;
        const auto plan = decide(w, pc, f);
        CHECK(mentions({ plan.idle }, "no GPU") && plan.sizes.cache == 0 && mentions(plan.warnings, "--moe-cache-mib"), "%s", join(plan.warnings).c_str());
    }
}

static void test_pseudo_moe() {
    const fake_model mixtral = { "mixtral", { 8, 32768, 4096, 2 }, 2000*MiB, 86000*MiB, 10750*MiB, 128.0, 0, 0, false, false, 22000*MiB, 3 };
    common_io_pc pc;
    pc.gpus = { 16092*MiB };
    pc.ram  = 58*GiB;
    fake f { mixtral, pc };
    common_io_wish open;
    const auto plan = decide(open, pc, f);
    CHECK(plan.idle.find("2 of the 8 experts") != std::string::npos, "%s", plan.idle.c_str());

    // 8 of 64 is a real MoE
    fake_model olmoe = mixtral;
    olmoe.facts.n_expert = 64;
    olmoe.facts.n_expert_used = 8;
    fake g { olmoe, pc };
    CHECK(decide(open, pc, g).idle.find("experts of a layer") == std::string::npos, "8 of 64");
}

// a part of the KV cache in a file
static void test_kv_file() {
    const fake_model & nano = models[0];
    common_io_pc pc;
    pc.gpus     = { 16092*MiB };
    pc.ram      = 10*GiB;
    pc.kv_drive = 100*GiB;
    common_io_wish wish;
    wish.prompt_ram  = 8*GiB;
    wish.io.reveries = true;
    wish.n_ctx       = 1048576;
    {
        // a given context stays, part of its KV cache to the drive
        fake f { nano, pc };
        check_plan(wish, pc, f, "nano, 10 GiB of RAM, 1M tokens");
        const auto plan = decide(wish, pc, f);
        CHECK(plan.sizes.n_ctx == 1048576 && plan.sizes.kv_share > 0.0 && plan.sizes.kv_share < 1.0 && mentions(plan.warnings, "goes to a file in /var/tmp"),
            "share %.3f, ctx %u: %s", plan.sizes.kv_share, plan.sizes.n_ctx, join(plan.warnings).c_str());
    }
    {
        // no drive, or kv-ram=all: a smaller context
        for (int i = 0; i < 2; i++) {
            common_io_pc no = pc;
            common_io_wish w = wish;
            if (i == 0) {
                no.kv_drive = -1;
                no.kv_why   = "/var/tmp is in RAM (kv-dir)";
            } else {
                w.io.kv_ram = 0;
            }
            fake f { nano, no };
            check_plan(w, no, f, i == 0 ? "nano, no drive" : "nano, kv-ram=all");
            const auto plan = decide(w, no, f);
            CHECK(plan.sizes.kv_share == 0.0 && plan.sizes.n_ctx < 1048576 && mentions(plan.warnings, "--ctx-size"), "share %.3f, ctx %u", plan.sizes.kv_share, plan.sizes.n_ctx);
        }
    }
    {
        // kv-ram given on a large PC, and with no drive
        common_io_pc big = pc;
        big.ram = 58*GiB;
        common_io_wish w = wish;
        w.n_ctx     = 262144;
        w.io.kv_ram = GiB;
        fake f { nano, big };
        check_plan(w, big, f, "nano, kv-ram=1G");
        const auto plan = decide(w, big, f);
        CHECK(plan.sizes.n_ctx == 262144 && plan.sizes.kv_share > 0.3 && plan.sizes.kv_share < 0.6 && plan.warnings.empty(), "share %.3f: %s", plan.sizes.kv_share, join(plan.warnings).c_str());
        big.kv_drive = -1;
        big.kv_why   = "it needs one GPU";
        fake g { nano, big };
        const auto none = decide(w, big, g);
        CHECK(none.sizes.kv_share == 0.0 && mentions(none.warnings, "kv-ram=1.0 GiB is not possible: it needs one GPU"), "%s", join(none.warnings).c_str());
        // less than one step needs: more is used, and both are said
        w.io.kv_ram = 10*MiB;
        big.kv_drive = 100*GiB;
        fake k { nano, big };
        check_plan(w, big, k, "nano, kv-ram=10M");
        const auto tiny = decide(w, big, k);
        common_io_need least;
        k.measure(tiny.sizes, least);
        CHECK(tiny.sizes.kv_share > 0.0 && tiny.warnings.size() == 1 && mentions(tiny.warnings, "kv-ram=10 MiB is too small, " + std::to_string(least.ram_context/MiB) + " MiB is used"), "share %.6f, %" PRId64 " MiB: %s",
            tiny.sizes.kv_share, least.ram_context/MiB, join(tiny.warnings).c_str());
        big.kv_drive = -1;
        // more than the KV cache needs: all of it in RAM
        w.io.kv_ram = 16*GiB;
        fake h { nano, big };
        const auto all = decide(w, big, h);
        CHECK(all.sizes.kv_share == 0.0 && all.warnings.empty(), "%s", join(all.warnings).c_str());
    }
    {
        // the context is open: it is chosen to fit, no file
        common_io_wish w = wish;
        w.n_ctx = 0;
        fake f { nano, pc };
        const auto plan = decide(w, pc, f);
        CHECK(plan.sizes.kv_share == 0.0, "share %.3f", plan.sizes.kv_share);
    }
}

// ram-max: given sizes stay below it, unless ram-max allows
static void test_ram_max() {
    const fake_model & nano = models[0];
    common_io_pc pc;
    pc.gpus     = { 16092*MiB };
    pc.ram      = 58*GiB;
    pc.kv_drive = 100*GiB;
    common_io_wish open;
    open.prompt_ram  = 8*GiB;
    open.io.reveries = true;
    const int64_t reserve = 4*GiB + 150*MiB + 512*MiB; // the system, compute, prompts
    {
        // the daily setup: all the experts, below the limit
        fake f { nano, pc };
        check_plan(open, pc, f, "nano, 58 GiB, auto");
        const auto plan = decide(open, pc, f);
        CHECK(!plan.sizes.mapped && plan.ram_cap == 58*GiB - reserve && plan.warnings.empty(), "limit %" PRId64 " MiB, %s", plan.ram_cap/MiB, join(plan.warnings).c_str());
    }
    {
        // 40 GiB, expert-ram=all, --fit off: lowered
        common_io_pc small = pc;
        small.ram = 40*GiB;
        common_io_wish w = open;
        w.n_ctx         = 262144;
        w.load_mode     = true;
        w.no_lowering   = true;
        w.io.expert_ram = 0;
        fake f { nano, small };
        check_plan(w, small, f, "nano, 40 GiB, expert-ram=all, --fit off");
        const auto low = decide(w, small, f);
        const int64_t kv = (int64_t) (nano.kv_ram*262144);
        CHECK(low.sizes.mapped && low.sizes.expert_ram > 0 && low.sizes.expert_ram + kv <= 40*GiB - reserve && mentions(low.warnings, "expert-ram=all does not fit") && mentions(low.warnings, "ram-max"),
            "expert RAM %" PRId64 " MiB, %s", low.sizes.expert_ram/MiB, join(low.warnings).c_str());
        w.io.ram_max = 0;
        fake g { nano, small };
        check_plan(w, small, g, "nano, 40 GiB, expert-ram=all, --fit off, ram-max=off");
        const auto off = decide(w, small, g);
        CHECK(!off.sizes.mapped && off.ram_cap == 0 && mentions(off.warnings, "the system can swap"), "%s", join(off.warnings).c_str());
        w.io.ram_max = 60*GiB;
        fake h { nano, small };
        check_plan(w, small, h, "nano, 40 GiB, expert-ram=all, --fit off, ram-max=60G");
        const auto high = decide(w, small, h);
        CHECK(!high.sizes.mapped && high.ram_cap == 60*GiB && mentions(high.warnings, "ram-max=60.0 GiB"), "%s", join(high.warnings).c_str());
    }
    {
        // a smaller limit on a large PC: part of the experts in RAM
        common_io_wish w = open;
        w.io.ram_max = 20*GiB;
        fake f { nano, pc };
        check_plan(w, pc, f, "nano, 58 GiB, ram-max=20G");
        const auto plan = decide(w, pc, f);
        common_io_need need;
        f.measure(plan.sizes, need);
        CHECK(plan.sizes.mapped && plan.sizes.expert_ram > 0 && plan.sizes.expert_ram + need.ram_context <= 20*GiB && plan.ram_cap == 20*GiB && plan.warnings.empty(),
            "expert RAM %" PRId64 ", KV %" PRId64 " MiB, %s", plan.sizes.expert_ram/MiB, need.ram_context/MiB, join(plan.warnings).c_str());
    }
    {
        // heads move up to 512 MiB of older tokens to RAM, only if
        // it has room beside 12000 MiB of experts
        const fake_model & other = models[2];
        const struct { int64_t ram; bool fit_off; int64_t ram_max; bool windows; int64_t experts = -1; } cases[] = {
            { 58*GiB,    false, -1,         true  },
            { 17*GiB,    false, -1,         true  },
            { 16896*MiB, false, -1,         false },
            { 16896*MiB, true,  -1,         false },
            { 16896*MiB, false, 0,          true  },
            { 2300*MiB,  false, 0,          false },
            { 2300*MiB,  true,  0,          true  },
            { 58*GiB,    false, 12400*MiB,  false },
            { 58*GiB,    false, 12600*MiB,  true  },
            { 58*GiB,    false, 12400*MiB,  true,  8*GiB },
            { 58*GiB,    false, 8*GiB,      false, 8*GiB },
        };
        for (const auto & c : cases) {
            common_io_pc some = pc;
            some.ram = c.ram;
            common_io_wish w = open;
            w.n_ctx       = 131072;
            w.no_lowering = c.fit_off;
            w.io.ram_max    = c.ram_max;
            w.io.expert_ram = c.experts;
            fake f { other, some };
            f.kv_heads = 4096.0;
            const std::string what = "heads, " + std::to_string(c.ram/MiB) + " MiB of RAM, ram-max " + std::to_string(c.ram_max/MiB);
            check_plan(w, some, f, what);
            const auto plan = decide(w, some, f);
            CHECK(plan.idle.empty() && plan.sizes.n_ctx == 131072 && plan.sizes.kv_windows == c.windows, "%s: %s", what.c_str(), join(plan.warnings).c_str());
            CHECK(c.ram < 12*GiB || (c.experts > 0 ? plan.sizes.expert_ram >= c.experts - 256*MiB : !plan.sizes.mapped), "%s: only %" PRId64 " MiB of experts in RAM", what.c_str(), plan.sizes.expert_ram/MiB);
        }
    }
    {
        // the same with large sizes: which of them give way
        fake_model m = models[2];
        m.kv_gpu = 60.0*1024;
        const auto check = [&](const char * what, int64_t gpu, int64_t ram, double heads, const common_io_wish & w, int64_t pinned_max, uint32_t window, const std::function<bool(const common_io_plan &)> & ok) {
            common_io_pc some = pc;
            some.gpus       = { gpu };
            some.ram        = ram;
            some.pinned_max = pinned_max;
            fake f { m, some };
            f.kv_heads = heads*1024;
            f.window   = window;
            check_plan(w, some, f, what);
            const auto plan = decide(w, some, f);
            CHECK(ok(plan), "%s: ctx %u, ubatch %u, windows %d, mapped %d, idle '%s' %s", what, plan.sizes.n_ctx, plan.sizes.n_ubatch, plan.sizes.kv_windows, plan.sizes.mapped, plan.idle.c_str(), join(plan.warnings).c_str());
        };
        common_io_wish w = open;
        w.n_ctx = 131072;
        const auto all_heads = [](const common_io_plan & p) { return p.idle.empty() && !p.sizes.kv_windows && p.sizes.n_ctx == 131072; };
        check("whole model only with windows, no RAM for them", 22*GiB, 8*GiB, 48, w, 0, 8192, all_heads);
        check("whole model only with windows", 22*GiB, 14*GiB, 48, w, 0, 8192, [](const common_io_plan & p) { return p.whole && p.sizes.kv_windows; });
        check("whole model without windows", 26*GiB, 8*GiB, 48, w, 0, 8192, [](const common_io_plan & p) { return p.whole && !p.sizes.kv_windows; });
        check("the driver pins 12700 MiB", 16*GiB, 58*GiB, 48, w, 12700*MiB, 8192, [](const common_io_plan & p) { return p.sizes.kv_windows && !p.sizes.mapped; });
        w.no_lowering = true;
        check("whole model only with windows, --fit off", 22*GiB, 8*GiB, 48, w, 0, 8192, all_heads);
        w = open;
        w.no_lowering = true;
        check("whole model only with 32768 tokens, --fit off", 19*GiB, 58*GiB, 0, w, 0, 8192, [](const common_io_plan & p) { return p.idle.empty(); });
        w = open;
        w.n_ctx      = 131072;
        w.io.ram_max = 0;
        check("ram-max=off, 17 GiB", 16*GiB, 17*GiB, 48, w, 0, 8192, all_heads);
        check("ram-max=off, 21 GiB", 16*GiB, 21*GiB, 48, w, 0, 8192, [](const common_io_plan & p) { return p.sizes.kv_windows && !p.sizes.mapped; });
        check("no --ctx-size: smaller, with windows", 16*GiB, 20*GiB, 48, open, 0, 8192, [](const common_io_plan & p) { return p.sizes.kv_windows && p.sizes.n_ctx == 65536 && !p.sizes.mapped; });
        check("no --ctx-size, 58 GiB", 16*GiB, 58*GiB, 48, open, 0, 8192, [](const common_io_plan & p) { return p.sizes.kv_windows && p.sizes.n_ctx == 131072; });
        check("no --ctx-size, no RAM for windows", 16*GiB, 17*GiB, 48, open, 0, 8192, [](const common_io_plan & p) { return !p.sizes.kv_windows && p.sizes.n_ctx == 32768 && !p.sizes.mapped; });
        // cut only with small batches: the RAM is looked at again
        w = open;
        w.n_ctx = 100000;
        check("smaller batches cut more", 11*GiB, 18*GiB, 48, w, 0, 100000 - 2048, [](const common_io_plan & p) { return p.idle.empty() && !p.sizes.kv_windows; });
    }
    {
        // hkv: all tokens in RAM, or it is off
        fake_model m = models[2];
        m.kv_gpu = 34.0*1024;
        for (const auto & [ram, ram_max, on] : std::initializer_list<std::tuple<int64_t, int64_t, bool>> {
                { 58*GiB, -1, true }, { 20*GiB, -1, false }, { 24*GiB, -1, true }, { 58*GiB, 15*GiB, false }, { 58*GiB, 16*GiB, true }, { 58*GiB, 0, true } }) {
            common_io_pc some = pc;
            some.ram = ram;
            common_io_wish w = open;
            w.n_ctx      = 131072;
            w.io.ram_max = ram_max;
            fake f { m, some };
            f.kv_heads = 1.0;
            f.hkv      = true;
            const std::string what = "hkv, " + std::to_string(ram/GiB) + " GiB of RAM, ram-max " + std::to_string(ram_max/MiB);
            check_plan(w, some, f, what);
            const auto plan = decide(w, some, f);
            CHECK(plan.idle.empty() && plan.sizes.n_ctx == 131072 && plan.sizes.kv_windows == on && mentions(plan.warnings, "hkv is off") == !on, "%s: windows %d, idle '%s' %s", what.c_str(), plan.sizes.kv_windows, plan.idle.c_str(), join(plan.warnings).c_str());
        }
    }
    {
        // kv-ram above the limit: lowered, the rest in a file
        common_io_wish w = open;
        w.n_ctx      = 262144;
        w.io.kv_ram  = 16*GiB;
        w.io.ram_max = GiB;
        fake f { nano, pc };
        check_plan(w, pc, f, "nano, kv-ram=16G, ram-max=1G");
        const auto plan = decide(w, pc, f);
        CHECK(plan.sizes.kv_share > 0.0 && plan.sizes.kv_share < 0.5 && plan.sizes.n_ctx == 262144 && mentions(plan.warnings, "kv-ram=16.0 GiB crosses the RAM limit"),
            "share %.3f, ctx %u, %s", plan.sizes.kv_share, plan.sizes.n_ctx, join(plan.warnings).c_str());
    }
    {
        // a given context, no drive: smaller, also --fit off
        common_io_pc no = pc;
        no.ram      = 10*GiB;
        no.kv_drive = -1;
        no.kv_why   = "it needs one GPU";
        for (const bool fit_off : { false, true }) {
            common_io_wish w = open;
            w.n_ctx       = 1048576;
            w.no_lowering = fit_off;
            fake f { nano, no };
            check_plan(w, no, f, fit_off ? "nano, 10 GiB, 1M tokens, --fit off" : "nano, 10 GiB, 1M tokens");
            const auto plan = decide(w, no, f);
            CHECK(plan.sizes.n_ctx == 524288 && mentions(plan.warnings, "--ctx-size 1048576") && mentions(plan.warnings, "ram-max"), "ctx %u, %s", plan.sizes.n_ctx, join(plan.warnings).c_str());
        }
    }
}

// may heads move older tokens to RAM? The plan decides. Without
// one, the library does, by the size given or what is free
static void test_heads_ram() {
    const int64_t size = 12*GiB;
    for (const auto & [windows, ram_max, expected] : std::initializer_list<std::tuple<int32_t, int64_t, int64_t>> {
            { 0, -1, 0 }, { 0, 0, 0 }, { 0, size, 0 }, { 1, -1, INT64_MAX }, { 1, 0, INT64_MAX }, { 1, size, INT64_MAX }, { -1, -1, -1 }, { -1, 0, -1 }, { -1, size, size } }) {
        common_params_io_engine io;
        io.reveries   = true;
        io.kv_heads   = "heads.txt";
        io.kv_windows = windows;
        io.ram_max    = ram_max;
        const auto    p   = common_io_engine_to_llama(io);
        const int64_t got = p.kv_heads_ram;
        CHECK(got == expected && p.kv_recall_ram == expected, "windows %d, ram-max %lld: %lld and %lld instead of %lld", windows, (long long) ram_max, (long long) got, (long long) p.kv_recall_ram, (long long) expected);
    }
}

static void test_random(size_t n) {
    std::mt19937 rng(1234);
    std::mt19937 rng_cap(99);
    std::mt19937 rng_bits(5);
    std::mt19937 rng_heads(7);
    std::mt19937 rng_hkv(11);
    std::mt19937 rng_work(3);
    const int32_t weights[] = { 0, 0, 0, -1, -1, 8, 6, 5 };
    const int64_t caps[] = { 0, 2*GiB, 8*GiB, 24*GiB, 50*GiB, 300*GiB };
    auto pick = [&](const auto & values) { return values[rng() % (sizeof(values)/sizeof(values[0]))]; };
    const int64_t  gpus[]    = { 0, 2, 4, 6, 8, 11, 12, 16, 20, 24, 32, 48, 96 };
    const int64_t  rams[]    = { 0, 2, 7, 14, 30, 45, 52, 60, 90, 124, 250, 500 };
    const uint32_t ctxs[]    = { 0, 0, 0, 512, 4096, 16384, 65536, 131072, 262144, 1048576 };
    const uint32_t ubs[]     = { 0, 0, 0, 32, 512, 1024, 2048, 4096, 8192 };
    const int64_t  caches[]  = { 0, 0, 0, 100, 512, 1500, 3000, 8000, 30000 };
    const int64_t  experts[] = { -1, -1, -1, 0, 100*MiB, 2*GiB, 16*GiB, 32*GiB, 900*GiB };
    const common_io_switch switches[] = { COMMON_IO_AUTO, COMMON_IO_AUTO, COMMON_IO_ON, COMMON_IO_OFF };
    for (size_t i = 0; i < n; i++) {
        common_io_pc pc;
        const int n_gpu = rng() % 8 == 0 ? 2 : 1;
        for (int g = 0; g < n_gpu; g++) {
            if (const int64_t size = pick(gpus); size > 0) {
                pc.gpus.push_back(size*GiB - rng() % GiB);
                pc.margins.push_back(rng_work() % 4 == 0 ? 640*MiB : GiB); // --fit-target
            }
        }
        pc.ram            = pick(rams)*GiB;
        pc.gpu_shares_ram = rng() % 16 == 0;
        pc.gpu_lookup     = rng() % 4 == 0;
        pc.pinned         = rng() % 8 != 0;
        pc.two_queues     = rng() % 8 != 0;
        pc.pinned_max     = pc.pinned && rng() % 2 ? 0 : std::max<int64_t>(pc.ram/2 - 2*GiB, 1); // Vulkan has a limit
        pc.drive          = pc.gpus.size() == 1 && rng() % 8 != 0;
        pc.kv_drive       = rng() % 4 == 0 ? -1 : (int64_t) (rng() % 200)*GiB;

        common_io_wish w;
        w.n_ctx       = pick(ctxs);
        w.n_ubatch    = pick(ubs);
        w.n_batch     = rng() % 8 == 0 ? std::max(w.n_ubatch, 2048u) : 0;
        w.cache       = pick(caches)*MiB;
        w.placement   = rng() % 2 == 0;
        w.load_mode   = rng() % 2 == 0;
        w.mapped      = w.load_mode && rng() % 2 == 0;
        w.no_lowering = rng() % 10 == 0;
        w.prompt_ram_given = rng() % 4 == 0;
        w.prompt_ram  = w.prompt_ram_given ? (int64_t) (rng() % 40)*512*MiB : 8*GiB;
        w.io.reveries        = true;
        w.io.kv_paging       = pick(switches);
        w.io.prefetch_token  = pick(switches);
        w.io.prefetch_prompt = pick(switches);
        w.io.lookup_gpu      = pick(switches);
        w.io.expert_ram      = pick(experts);
        w.io.kv_ram          = rng() % 4 != 0 ? -1 : pick(experts);
        w.io.ram_max         = rng_cap() % 3 != 0 ? -1 : caps[rng_cap() % 6];
        w.io.fixed_bits      = weights[rng_bits() % 8];

        fake_model m = pick(models);
        fake f { m, pc };
        f.can_prefetch = rng() % 8 != 0;
        f.has_draft    = rng() % 2 == 0;
        f.kv_heads     = rng_heads() % 3 != 0 ? 0.0 : 1024.0*(1 + rng_heads() % 48);
        f.window       = 1024*(8 + rng_heads() % 120);
        f.hkv          = rng_hkv() % 2 == 0;
        f.work         = rng_work() % 2 == 0 ? 0 : (int64_t) (rng_work() % 900)*MiB;
        w.draft        = f.has_draft;
        std::string what = std::string(m.name) + " #" + std::to_string(i) + ", GPUs";
        for (const int64_t g : pc.gpus) {
            what += " " + std::to_string(g/MiB);
        }
        what += ", RAM " + std::to_string(pc.ram/MiB) + ", asked: ctx " + std::to_string(w.n_ctx) + " ubatch " + std::to_string(w.n_ubatch) + " cache " + std::to_string(w.cache/MiB) + " " + common_io_engine_str(w.io);
        check_plan(w, pc, f, what);
        if (n_failed > 20) {
            return;
        }
    }
}

#if defined(__linux__)
// is the memory at this address locked?
static bool is_locked(const void * p) {
    bool here = false;
    std::ifstream areas("/proc/self/smaps");
    for (std::string line; std::getline(areas, line);) {
        uintptr_t first, last;
        if (sscanf(line.c_str(), "%" SCNxPTR "-%" SCNxPTR " ", &first, &last) == 2) {
            here = first <= (uintptr_t) p && (uintptr_t) p < last;
        } else if (here && line.rfind("VmFlags:", 0) == 0) {
            return line.find(" lo") != std::string::npos;
        }
    }
    return false;
}
#endif

// the end of loading locks what is in use, but no files
static void test_settle() {
#if defined(__linux__) && defined(MLOCK_ONFAULT)
    rlimit limit;
    if (getrlimit(RLIMIT_MEMLOCK, &limit) != 0 || limit.rlim_cur != RLIM_INFINITY) {
        printf("settle: skipped, it needs ulimit -l unlimited\n");
        return;
    }
    const int fd = open("/proc/self/exe", O_RDONLY);
    const auto map = [](int file) {
        return mmap(nullptr, MiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | (file < 0 ? MAP_ANONYMOUS : 0), file, 0);
    };
    for (const char * lock : { "off", "on" }) {
        common_params params;
        params.io_engine = common_io_engine_parse(std::string("reveries,ram-lock=") + lock);
        const bool on = params.io_engine.ram_lock == COMMON_IO_ON;
        void * mine = map(-1);
        void * file = map(fd);
        common_io_engine_settle(params, {});
        void * late = map(-1);
        CHECK(mine != MAP_FAILED && file != MAP_FAILED && late != MAP_FAILED, "mmap");
        CHECK(is_locked(mine) == on, "ram-lock=%s, memory in use", lock);
        CHECK(!is_locked(file),      "ram-lock=%s, a mapped file", lock);
        CHECK(!is_locked(late),      "ram-lock=%s, later memory", lock);
        for (void * p : { mine, file, late }) {
            munmap(p, MiB);
        }
    }
    munlockall();
    close(fd);
#endif
}

int main() {
    test_options();
    test_short_list();
    test_second_gpu();
    test_link();
    test_rebar();
    test_known();
    test_fixed_weights();
    test_pseudo_moe();
    test_kv_file();
    test_ram_max();
    test_heads_ram();
    test_settle();
    test_random(200000);
    if (n_failed > 0) {
        printf("%d checks failed\n", n_failed);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
