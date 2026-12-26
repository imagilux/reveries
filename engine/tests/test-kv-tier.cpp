// the KV cache file (kv-ram): memory, rows, threads, errors
// test-kv-tier [DIR]      a folder on a drive, or /var/tmp

#include "../src/llama-kv-tier.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef __linux__

int main() {
    printf("skipped: a KV cache file needs Linux\n");
    return 0;
}

#else

#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <malloc.h>
#include <sys/resource.h>
#include <unistd.h>

static int n_failed = 0;

#define CHECK(cond, ...)                                          \
    do {                                                          \
        if (!(cond) && n_failed++ < 40) {                         \
            printf("FAIL %s:%d: %s | ", __FILE__, __LINE__, #cond); \
            printf(__VA_ARGS__);                                  \
            printf("\n");                                         \
        }                                                         \
    } while (0)

static constexpr size_t MiB = 1024*1024;

struct shape {
    const char * name;
    uint32_t kv_size;
    uint32_t n_slots;
    uint32_t n_layer;
    int64_t  row_size;
    int      n_planes = 2; // 1: V is a part of K
    std::vector<bool> planes() const { return n_planes == 1 ? std::vector<bool>{ false } : std::vector<bool>{ false, true }; }
};

static std::string log_text;
static char node_name[] = "test"; // the nodes do not run

static size_t heap() {
#if defined(__GLIBC__) && __GLIBC_PREREQ(2, 33)
    const auto m = mallinfo2();
    return m.uordblks + m.hblkhd;
#else
    return 0;
#endif
}

static size_t n_files() {
    size_t n = 0;
    for (const auto & e : std::filesystem::directory_iterator("/proc/self/fd")) {
        GGML_UNUSED(e);
        n++;
    }
    return n;
}

static bool has_direct(const std::string & dir) {
    const int fd = open(dir.c_str(), O_TMPFILE | O_RDWR | O_DIRECT, 0600);
    if (fd >= 0) {
        close(fd);
    }
    return fd >= 0;
}

struct runner {
    const shape s;
    ggml_backend_t backend;
    std::vector<uint32_t> version; // of each cell, 0 = empty
    uint32_t clock  = 0;
    uint32_t n_used = 0;
    std::mt19937 rng { 42 };
    std::unique_ptr<llama_kv_tier> tier;

    runner(const shape & s, ggml_backend_t backend, ggml_backend_buffer_type_t buft, const std::string & dir) : s(s), backend(backend), version(s.kv_size, 0) {
        tier = std::make_unique<llama_kv_tier>(s.kv_size, s.n_slots, s.row_size, s.n_planes, s.n_layer, buft, dir, false, [this](uint32_t c) { return version[c] != 0; });
    }

    // what the row has to be
    void row(uint32_t il, uint32_t cell, bool is_v, uint8_t * out) const {
        uint64_t x = ((uint64_t) version[cell] << 32) ^ ((uint64_t) cell << 8) ^ (2*il + is_v);
        for (int64_t i = 0; i < s.row_size; i += 8) {
            x = x*6364136223846793005ull + 1442695040888963407ull;
            const uint64_t y = x ^ (x >> 29);
            memcpy(out + i, &y, std::min<int64_t>(8, s.row_size - i));
        }
    }

    bool same(uint32_t il, uint32_t cell, bool is_v, const uint8_t * got) const {
        std::vector<uint8_t> want(s.row_size);
        row(il, cell, is_v, want.data());
        return memcmp(got, want.data(), s.row_size) == 0;
    }

    const uint8_t * in_slot(uint32_t il, uint32_t cell, bool is_v) const {
        const int32_t slot = tier->map(il)[cell];
        return slot < 0 ? nullptr : (const uint8_t *) tier->slots(il) + ((is_v ? (int64_t) s.n_slots : 0) + slot)*s.row_size;
    }

    void hold(const std::vector<uint32_t> & cells) {
        for (const uint32_t c : cells) {
            n_used += version[c] == 0;
            version[c] = ++clock;
        }
    }

    // a pass: the device writes the rows of the new cells
    void write(const std::vector<uint32_t> & cells) {
        hold(cells);
        tier->apply(cells, n_used);
        for (uint32_t il = 0; il < s.n_layer; ++il) {
            for (const uint32_t c : cells) {
                for (const bool is_v : s.planes()) {
                    uint8_t * p = const_cast<uint8_t *>(in_slot(il, c, is_v));
                    CHECK(p != nullptr, "%s: new cell %u has no slot", s.name, c);
                    if (p) {
                        row(il, c, is_v, p);
                    }
                }
            }
        }
    }

    // cells that hold a token, n different ones at most
    std::vector<int32_t> some(uint32_t n) {
        std::vector<int32_t> res;
        for (uint32_t i = 0; i < 4*n && res.size() < n; ++i) {
            const uint32_t c = rng() % s.kv_size;
            if (version[c] != 0) {
                res.push_back((int32_t) c);
            }
        }
        std::sort(res.begin(), res.end());
        res.erase(std::unique(res.begin(), res.end()), res.end());
        return res;
    }

    // a node that reads cells: they have slots before it runs
    void pick(uint32_t il, std::vector<int32_t> cells, bool pool) {
        if (cells.empty()) {
            return;
        }
        const int64_t n = (int64_t) cells.size();
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx_ptr(ggml_init(ip));
        ggml_context * ctx = ctx_ptr.get();
        ggml_tensor * dst = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * in  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, pool ? 4 : 1);
        ggml_tensor * node;
        std::vector<int32_t> data = cells;
        if (pool) {
            // the pool misses all of them: cell, place in the pool
            data.assign(4*n, 0);
            for (int64_t i = 0; i < n; ++i) {
                data[n + 2*i]     = cells[i];
                data[n + 2*i + 1] = (int32_t) i;
            }
            data[3*n] = (int32_t) n;
            ggml_tensor * args[] = { dst, dst };
            node = ggml_custom_inplace(ctx, in, args, 2, nullptr, 1, node_name);
        } else {
            data[rng() % n] = -1; // an empty place of a list
            ggml_tensor * args[] = { dst, in, dst };
            node = ggml_custom_4d(ctx, GGML_TYPE_F16, s.row_size/2, n, s.n_planes, 1, args, 3, nullptr, 1, node_name);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, node);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
        ggml_backend_tensor_set(in, data.data(), 0, data.size()*sizeof(int32_t));
        CHECK(tier->sched_copy(backend, tier->trigger(il), dst, gf), "%s: not our trigger", s.name);
        for (int64_t i = 0; i < n; ++i) {
            if (!pool && data[i] < 0) {
                continue;
            }
            for (const bool is_v : s.planes()) {
                const uint8_t * p = in_slot(il, (uint32_t) cells[i], is_v);
                CHECK(p != nullptr && same(il, (uint32_t) cells[i], is_v, p), "%s: layer %u, picked cell %d, %s: %s", s.name, il, cells[i], is_v ? "V" : "K", p ? "wrong row" : "no slot");
            }
        }
    }

    // a node that reads a range: rows without a slot go to it
    void range(uint32_t il, uint32_t first, uint32_t n) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx_ptr(ggml_init(ip));
        ggml_context * ctx = ctx_ptr.get();
        ggml_tensor * dst    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * args[] = { dst, nullptr, dst };
        ggml_tensor * node   = ggml_custom_4d(ctx, GGML_TYPE_F16, s.row_size/2, n + 3, s.n_planes, 1, args, 3, nullptr, 1, node_name);
        const int64_t p[3]   = { (intptr_t) tier->slots(il), (intptr_t) (tier->map(il) + first), s.row_size | ((int64_t) s.n_slots << 32) };
        const int64_t n_rows = n;
        memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS],     p,       sizeof(p));
        memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 6], &n_rows, sizeof(n_rows));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, node);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
        ggml_backend_tensor_memset(node, 0x7b, 0, ggml_nbytes(node));
        CHECK(tier->sched_copy(backend, tier->trigger(il), dst, gf), "%s: not our trigger", s.name);
        ggml_backend_synchronize(backend);
        std::vector<uint8_t> got(ggml_nbytes(node));
        ggml_backend_tensor_get(node, got.data(), 0, got.size());
        for (uint32_t i = 0; i < n + 3; ++i) {
            const uint32_t c     = first + i;
            const bool     ours  = i < n && tier->map(il)[c] < 0;
            const uint8_t  plain = ours ? 0 : 0x7b; // no token, or not our row
            for (const bool is_v : s.planes()) {
                const uint8_t * r = got.data() + (is_v ? node->nb[2] : 0) + i*s.row_size;
                const bool ok = ours && version[c] != 0 ? same(il, c, is_v, r) : std::all_of(r, r + s.row_size, [&](uint8_t b) { return b == plain; });
                CHECK(ok, "%s: layer %u, cell %u of a range, %s", s.name, il, c, is_v ? "V" : "K");
            }
        }
    }

    // rows as a saved chat reads them, after a sync
    void check_rows(uint32_t first, uint32_t n) {
        std::vector<uint8_t> got(n*s.row_size);
        for (uint32_t il = 0; il < s.n_layer; ++il) {
            for (const bool is_v : s.planes()) {
                tier->get_rows(il, first, n, is_v, got.data());
                for (uint32_t i = 0; i < n; ++i) {
                    CHECK(version[first + i] == 0 || same(il, first + i, is_v, got.data() + i*s.row_size), "%s: layer %u, saved cell %u, %s", s.name, il, first + i, is_v ? "V" : "K");
                }
            }
        }
    }

    // a saved chat comes back: all K, then all V
    void restore(uint32_t first, uint32_t n) {
        std::vector<uint32_t> cells(n);
        for (uint32_t i = 0; i < n; ++i) {
            cells[i] = first + i;
        }
        hold(cells);
        tier->apply(cells, n_used, true);
        std::vector<uint8_t> data(n*s.row_size);
        for (const bool is_v : s.planes()) {
            for (uint32_t il = 0; il < s.n_layer; ++il) {
                for (uint32_t i = 0; i < n; ++i) {
                    row(il, first + i, is_v, data.data() + i*s.row_size);
                }
                tier->set_rows(il, first, n, is_v, data.data());
            }
        }
    }

    void drop(uint32_t first, uint32_t n) {
        for (uint32_t c = first; c < first + n; ++c) {
            n_used -= version[c] != 0;
            version[c] = 0;
        }
    }

    // a prompt in batches, each layer picks after each batch
    void prompt(uint32_t first, uint32_t n, uint32_t n_batch) {
        for (uint32_t i = 0; i < n; ) {
            std::vector<uint32_t> cells(std::min(n - i, 1 + (uint32_t) (rng() % n_batch)));
            for (auto & c : cells) {
                c = first + i++;
            }
            write(cells);
            for (uint32_t il = 0; il < s.n_layer; ++il) {
                pick(il, some(s.n_slots/4), rng() % 2);
            }
        }
    }
};

static void test_rows(const shape & s, ggml_backend_t backend, ggml_backend_buffer_type_t buft, const std::string & dir) {
    log_text.clear();
    runner r(s, backend, buft, dir);
    const bool direct = s.row_size % 512 == 0 && has_direct(dir);
    CHECK(log_text.find(direct ? "direct I/O" : "through the page cache") != std::string::npos, "%s: %s", s.name, log_text.c_str());

    const uint32_t n_long = s.kv_size/4*3;
    r.prompt(0, n_long, s.n_slots/4);
    r.check_rows(0, s.kv_size);
    r.range(0, n_long/3, s.kv_size - n_long/3 - 3);
    r.range(s.n_layer - 1, 0, 1);

    // two nodes of one pass, as of two layers with one KV cache:
    // the rows of each fit into the slots, but not of both
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> cells(s.n_slots/4*3);
        for (uint32_t k = 0; k < cells.size(); ++k) {
            cells[k] = (int32_t) (i%2*s.n_slots + k);
        }
        r.pick(0, cells, i >= 2);
    }

    // batches as large as they can be: the slots wait for the file
    for (int i = 0; i < 12; ++i) {
        std::vector<uint32_t> cells(s.n_slots/2);
        const uint32_t first = r.rng() % (s.kv_size - s.n_slots/2);
        for (uint32_t k = 0; k < cells.size(); ++k) {
            cells[k] = first + k;
        }
        r.write(cells);
    }
    r.check_rows(0, s.kv_size);

    // a saved chat over old cells, some with writes that wait
    r.write({ 5, 6, 7 });
    r.restore(2, s.n_slots + 77);
    r.check_rows(0, s.kv_size);
    for (uint32_t il = 0; il < s.n_layer; ++il) {
        r.pick(il, r.some(s.n_slots/2), false);
    }
    r.restore(0, 9); // some of them in slots
    r.write({ 3 });
    r.check_rows(0, s.kv_size);

    // a short rest of a long chat: all its rows get slots again
    r.drop(s.n_slots/2, s.kv_size - s.n_slots/2);
    r.write({ s.n_slots/2 });
    for (uint32_t i = 0; i < 70; ++i) {
        r.write({ s.n_slots/2 + 1 + i % 8 });
    }
    for (uint32_t il = 0; il < s.n_layer; ++il) {
        uint32_t n_off = 0;
        for (uint32_t c = 0; c < s.kv_size; ++c) {
            n_off += r.version[c] != 0 && r.tier->map(il)[c] < 0;
        }
        CHECK(n_off == 0, "%s: %u cells of a short chat are not in RAM", s.name, n_off);
    }
    r.check_rows(0, s.kv_size);

    // cleared with writes that wait: nothing old comes back
    for (int i = 0; i < 20; ++i) {
        r.prompt(0, s.n_slots + 50, s.n_slots/2);
        r.tier->clear();
        r.drop(0, s.kv_size);
    }
    r.prompt(0, n_long, s.n_slots/3);
    r.check_rows(0, s.kv_size);
    CHECK(r.tier->n_loaded > 0, "%s: nothing was read from the file", s.name);
    printf("%s: %s, %llu rows read in %llu steps\n", s.name, direct ? "direct I/O" : "page cache", (unsigned long long) r.tier->n_loaded, (unsigned long long) r.tier->n_loads);
}

// the plan counts what the tier takes
static void test_memory(const shape & s, ggml_backend_buffer_type_t buft, const std::string & dir) {
    const auto used = [](uint32_t) { return false; };
    size_t planned;
    {
        llama_kv_tier plan(s.kv_size, s.n_slots, s.row_size, s.n_planes, s.n_layer, buft, dir, true, used);
        planned = plan.get_host_size();
        CHECK(plan.get_buffer() == nullptr, "%s: a plan takes memory", s.name);
    }
    const size_t before = heap();
    llama_kv_tier tier(s.kv_size, s.n_slots, s.row_size, s.n_planes, s.n_layer, buft, dir, false, used);
    const size_t grown = heap() - before;
    // slot lists, 21 bytes per slot
    const size_t lists = 32ull*s.n_layer*s.n_slots + MiB;
    const size_t limit = (buft == ggml_backend_cpu_buffer_type() ? planned : 0) + lists;
    CHECK(tier.get_host_size() == planned, "%s: %zu bytes, %zu planned", s.name, tier.get_host_size(), planned);
    CHECK(ggml_backend_buffer_get_size(tier.get_buffer()) == planned, "%s: a buffer of %zu bytes, %zu planned", s.name, ggml_backend_buffer_get_size(tier.get_buffer()), planned);
    CHECK(grown <= limit, "%s: %.1f MiB allocated beside %.1f MiB planned", s.name, (double) (grown - (limit - lists))/MiB, (double) planned/MiB);
}

// no file: an error that says why, and nothing is kept
static void test_error(const shape & s, ggml_backend_buffer_type_t buft, const std::string & dir, const char * want) {
    const size_t before  = heap();
    const size_t n_open  = n_files();
    std::string  what    = "no error";
    try {
        llama_kv_tier tier(s.kv_size, s.n_slots, s.row_size, s.n_planes, s.n_layer, buft, dir, false, [](uint32_t) { return false; });
    } catch (const std::exception & e) {
        what = e.what();
    }
    const size_t after = heap();
    CHECK(what.find(want) != std::string::npos, "%s: \"%s\" instead of \"%s\"", s.name, what.c_str(), want);
    CHECK(after <= before + MiB, "%s: %.1f MiB are lost after \"%s\"", s.name, (double) (after - before)/MiB, what.c_str());
    CHECK(n_files() == n_open, "%s: %zu open files, %zu before \"%s\"", s.name, n_files(), n_open, what.c_str());
}

static void test_errors(ggml_backend_buffer_type_t buft, const std::string & dir) {
    const shape small = { "errors", 1024, 128, 2, 4096 };
    test_error(small, buft, "/no/such/folder", "No such file");
    if (geteuid() != 0) {
        test_error(small, buft, "/", "could not create");
    }
    if (std::filesystem::exists("/dev/shm")) {
        test_error(small, buft, "/dev/shm", "is in RAM");
    }
    // 4 TiB
    test_error({ "no space", 32u << 20, 8, 1, 65536 }, buft, dir, "free, the KV cache file needs");

    // the file cannot grow, as with a quota
    rlimit old;
    getrlimit(RLIMIT_FSIZE, &old);
    const rlimit low = { MiB, old.rlim_max };
    signal(SIGXFSZ, SIG_IGN);
    setrlimit(RLIMIT_FSIZE, &low);
    test_error(small, buft, dir, "could not size");
    setrlimit(RLIMIT_FSIZE, &old);
    signal(SIGXFSZ, SIG_DFL);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir = argc > 1 ? argv[1] : "/var/tmp";
    llama_log_set([](ggml_log_level, const char * text, void *) { log_text += text; }, nullptr);
    ggml_backend_load_all();

    const shape shapes[] = {
        { "8 KiB rows",       6000,  640, 3, 8192 },
        { "512-byte rows",   20000, 1500, 2,  512 },
        { "1000-byte rows",   9000,  700, 2, 1000 },
        { "few slots",        3000,  260, 1, 2048 },
        { "K only",           9000,  700, 2, 1152, 1 },
        { "K only, 1 KiB",    6000,  640, 3, 1024, 1 },
    };
    const auto all = [&](ggml_backend_t backend, ggml_backend_buffer_type_t buft, const char * name) {
        printf("testing %s, files in %s\n", name, dir.c_str());
        for (const auto & s : shapes) {
            test_memory(s, buft, dir);
            test_rows(s, backend, buft, dir);
        }
        test_errors(buft, dir);
    };
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    all(cpu.get(), ggml_backend_cpu_buffer_type(), "CPU");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && ggml_backend_dev_host_buffer_type(dev) != nullptr) {
            ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
            all(backend.get(), ggml_backend_dev_host_buffer_type(dev), ggml_backend_dev_name(dev));
        }
    }
    if (n_failed > 0) {
        printf("%d checks failed\n", n_failed);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}

#endif
