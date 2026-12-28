#include "llama-kv-tier.h"

#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

#ifdef __linux__
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/statfs.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

static constexpr size_t  tier_align   = 4096;
static constexpr int64_t tier_staging = 32ll << 20; // bytes for K, as much for V
static constexpr int     tier_threads = 32;
static constexpr int64_t tier_run     = 512;        // cells per read or write, two vectors each

static size_t tier_pad(size_t n) {
    return (n + tier_align - 1)/tier_align*tier_align;
}

#ifdef __linux__
static_assert(sizeof(struct iovec) == 2*sizeof(void *), "io_vec has the layout of iovec");
#endif

llama_kv_tier::llama_kv_tier(uint32_t kv_size, uint32_t n_slots, int64_t row_size, int n_planes, uint32_t n_layer, ggml_backend_buffer_type_t buft,
        const std::string & dir, bool no_alloc, std::function<bool(uint32_t)> used) :
    kv_size(kv_size), n_slots(n_slots), row_size(row_size), n_planes(n_planes), buft(buft), dir(dir.empty() ? "/var/tmp" : dir), used(std::move(used)) {
    GGML_ASSERT(n_slots > 0 && n_slots <= kv_size && row_size > 0 && (n_planes == 1 || n_planes == 2));
    n_staging = std::max<int64_t>(tier_run, tier_staging/row_size);
    const size_t size_slots   = tier_pad((size_t) n_planes*n_slots*row_size);
    const size_t size_map     = tier_pad((size_t) kv_size*sizeof(int32_t));
    const size_t size_staging = tier_pad((size_t) n_planes*n_staging*row_size);
    const size_t size_raw_w   = tier_pad((size_t) n_planes*tier_run*row_size);
    host_size = n_layer*(size_slots + size_map) + 2*size_staging + size_raw_w + tier_align;

    layers.resize(n_layer);

    // triggers: host weights, sched_copy runs before readers
    ggml_init_params ip = { n_layer*ggml_tensor_overhead(), nullptr, true };
    ctx.reset(ggml_init(ip));
    for (uint32_t i = 0; i < n_layer; ++i) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
        ggml_format_name(t, "kv_tier.trigger-%u", i);
        layers[i].trigger = t;
        of_trigger[t] = i;
    }
    buf_cpu.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    if (!buf_cpu) {
        throw std::runtime_error("failed to allocate the triggers of the KV cache file");
    }
    ggml_backend_buffer_set_usage(buf_cpu.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (no_alloc) {
        return;
    }

    buf.reset(ggml_backend_buft_alloc_buffer(buft, host_size));
    if (!buf || ggml_backend_buffer_get_type(buf.get()) != buft) {
        throw std::runtime_error(format("failed to allocate %.0f MiB of pinned memory for the KV cache", host_size/1048576.0));
    }
    // whole blocks, for direct I/O
    uint8_t * base = (uint8_t *) tier_pad((uintptr_t) ggml_backend_buffer_get_base(buf.get()));
    for (uint32_t i = 0; i < n_layer; ++i) {
        layer & l = layers[i];
        l.slots = base;
        base += size_slots;
        l.map = (int32_t *) base;
        base += size_map;
        std::fill(l.map, l.map + kv_size, -1);
        l.owner.assign(n_slots, -1);
        l.ref.assign(n_slots, 0);
        l.pinned.assign(n_slots, 0);
        l.gen.assign(n_slots, 0);
        l.saved.reset(new std::atomic<uint32_t>[n_slots]);
        l.free.resize(n_slots);
        for (uint32_t s = 0; s < n_slots; ++s) {
            l.saved[s] = 0;
            l.free[s]  = (int32_t) (n_slots - 1 - s);
        }
        l.base = (int64_t) i*kv_size*n_planes*row_size;
    }
    staging = base;
    raw     = staging + size_staging;
    raw_w   = raw     + size_staging;
    GGML_ASSERT(raw_w + size_raw_w <= (uint8_t *) ggml_backend_buffer_get_base(buf.get()) + host_size);

    open_file((int64_t) n_layer*kv_size*n_planes*row_size);

    for (int i = 0; i < tier_threads; ++i) {
        threads.emplace_back([this] { reader(); });
    }
    thread_w = std::thread([this] { writer(); });
}

llama_kv_tier::~llama_kv_tier() {
    if (n_loads > 0) {
        LLAMA_LOG_INFO("%s: KV cache file: %llu rows read in %llu steps\n", __func__, (unsigned long long) n_loaded, (unsigned long long) n_loads);
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        quit = true;
    }
    cv_start.notify_all();
    for (auto & t : threads) {
        t.join();
    }
    {
        std::lock_guard<std::mutex> lock(mutex_w);
        quit = true;
    }
    cv_w.notify_all();
    if (thread_w.joinable()) {
        thread_w.join();
    }
}

llama_kv_tier::file_handle::~file_handle() {
#ifdef __linux__
    if (fd >= 0) {
        close(fd);
    }
#endif
}

void llama_kv_tier::open_file(int64_t size) {
#ifdef __linux__
    struct statfs st;
    if (statfs(dir.c_str(), &st) != 0) {
        throw std::runtime_error(format("the folder %s for the KV cache file: %s", dir.c_str(), strerror(errno)));
    }
    if (st.f_type == TMPFS_MAGIC || st.f_type == RAMFS_MAGIC) {
        throw std::runtime_error(format("%s is in RAM, the KV cache file needs a drive", dir.c_str()));
    }
    if ((int64_t) st.f_bavail*(int64_t) st.f_bsize < size) {
        throw std::runtime_error(format("%s has %.1f GiB free, the KV cache file needs %.1f GiB", dir.c_str(),
            (double) st.f_bavail*st.f_bsize/(1ll << 30), (double) size/(1ll << 30)));
    }
    int & fd = file.fd;
    // direct I/O skips the page cache, for rows of whole blocks
    const bool aligned = row_size % 512 == 0 && (uintptr_t) layers[0].slots % 512 == 0;
    for (int attempt = aligned ? 0 : 1; attempt < 2 && fd < 0; ++attempt) {
        const int flags = O_CLOEXEC | (attempt == 0 ? O_DIRECT : 0);
        fd = open(dir.c_str(), O_TMPFILE | O_RDWR | flags, 0600);
        if (fd < 0) {
            std::string name = dir + "/llama-kv-XXXXXX";
            fd = mkostemp(name.data(), flags);
            if (fd >= 0) {
                unlink(name.c_str());
            }
        }
        if (fd >= 0 && attempt == 0) {
            // some drives need blocks of 4096 bytes
            if (pwrite(fd, layers[0].slots, row_size, 0) != row_size || pread(fd, layers[0].slots, row_size, 0) != row_size) {
                close(fd);
                fd = -1;
            }
        }
        direct = fd >= 0 && attempt == 0;
    }
    if (fd < 0) {
        throw std::runtime_error(format("could not create the KV cache file in %s: %s", dir.c_str(), strerror(errno)));
    }
    const int err = posix_fallocate(fd, 0, size);
    if (err == ENOSPC) {
        throw std::runtime_error(format("%s has too little space for the KV cache file of %.1f GiB", dir.c_str(), (double) size/(1ll << 30)));
    }
    if (err != 0 && ftruncate(fd, size) != 0) {
        throw std::runtime_error(format("could not size the KV cache file in %s: %s", dir.c_str(), strerror(errno)));
    }
    LLAMA_LOG_INFO("%s: KV cache file in %s, %.1f GiB, %s\n", __func__, dir.c_str(), (double) size/(1ll << 30), direct ? "direct I/O" : "through the page cache");
#else
    GGML_UNUSED(size);
    throw std::runtime_error("a KV cache file needs Linux");
#endif
}

void * llama_kv_tier::slots(uint32_t ikv) const {
    return layers[ikv].slots;
}

int32_t * llama_kv_tier::map(uint32_t ikv) const {
    return layers[ikv].map;
}

ggml_tensor * llama_kv_tier::trigger(uint32_t ikv) const {
    return layers[ikv].trigger;
}

void llama_kv_tier::run(std::vector<io_job> & todo, bool write) {
    if (todo.empty()) {
        return;
    }
    auto r = std::make_shared<io_round>();
    r->jobs  = &todo;
    r->iovs  = iovs.data();
    r->write = write;
    r->n     = (int64_t) todo.size();
    r->left  = r->n;
    {
        std::lock_guard<std::mutex> lock(mutex);
        round_cur = r;
        round_id++;
    }
    cv_start.notify_all();
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv_done.wait(lock, [&] { return r->left.load() == 0; });
        round_cur.reset();
    }
    if (r->error != 0) {
        GGML_ABORT("the KV cache file: %s", strerror(r->error));
    }
}

void llama_kv_tier::reader() {
#ifdef __linux__
    uint64_t seen = 0;
    for (;;) {
        std::shared_ptr<io_round> r;
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv_start.wait(lock, [&] { return quit || (round_cur && round_id != seen); });
            if (quit) {
                return;
            }
            seen = round_id;
            r    = round_cur;
        }
        int64_t mine = 0;
        for (int64_t i; (i = r->next.fetch_add(1)) < r->n; ) {
            const io_job & j = (*r->jobs)[i];
            const struct iovec * v = (const struct iovec *) (r->iovs + j.iov);
            ssize_t want = 0;
            for (int k = 0; k < j.n_iov; ++k) {
                want += (ssize_t) v[k].iov_len;
            }
            const ssize_t got = r->write ? pwritev(file.fd, v, j.n_iov, j.offset) : preadv(file.fd, v, j.n_iov, j.offset);
            if (got != want) {
                r->error = got < 0 ? errno : EIO;
            }
            mine++;
        }
        if (mine > 0 && r->left.fetch_sub(mine) == mine) {
            std::lock_guard<std::mutex> lock(mutex);
            cv_done.notify_all();
        }
    }
#endif
}

void llama_kv_tier::writer() {
#ifdef __linux__
    std::vector<write_job> batch;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_w);
            busy_w = false;
            cv_w_idle.notify_all();
            cv_w.wait(lock, [&] { return quit || !queue_w.empty(); });
            if (quit) {
                return;
            }
            batch.assign(queue_w.begin(), queue_w.end());
            queue_w.clear();
            busy_w = true;
        }
        // runs of cells, K and V of a cell are side by side
        std::sort(batch.begin(), batch.end(), [](const write_job & a, const write_job & b) {
            return a.ikv != b.ikv ? a.ikv < b.ikv : a.cell < b.cell;
        });
        for (size_t i = 0; i < batch.size(); ) {
            size_t j = i + 1;
            while (j < batch.size() && batch[j].ikv == batch[i].ikv && batch[j].cell == batch[j - 1].cell + 1 && (int64_t) (j - i) < tier_run) {
                j++;
            }
            const layer & l = layers[batch[i].ikv];
            for (size_t k = i; k < j; ++k) {
                for (int p = 0; p < n_planes; ++p) {
                    memcpy(raw_w + (n_planes*(k - i) + p)*row_size, l.slots + ((int64_t) p*n_slots + batch[k].slot)*row_size, row_size);
                }
            }
            const ssize_t want = (ssize_t) (n_planes*(j - i)*row_size);
            if (pwrite(file.fd, raw_w, want, l.base + (int64_t) batch[i].cell*n_planes*row_size) != want) {
                GGML_ABORT("the KV cache file: %s", strerror(errno));
            }
            for (size_t k = i; k < j; ++k) {
                l.saved[batch[k].slot].store(batch[k].gen, std::memory_order_release);
            }
            i = j;
        }
    }
#endif
}

void llama_kv_tier::write_pending() {
    if (pending.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_w);
        for (uint32_t i = 0; i < layers.size(); ++i) {
            const layer & l = layers[i];
            for (const uint32_t c : pending) {
                const int32_t s = l.map[c];
                if (s >= 0 && l.saved[s].load(std::memory_order_acquire) != l.gen[s]) {
                    queue_w.push_back({ i, c, s, l.gen[s] });
                }
            }
        }
    }
    pending.clear();
    cv_w.notify_one();
}

int32_t llama_kv_tier::take_slot(layer & l, bool wait) {
    if (!l.free.empty()) {
        const int32_t s = l.free.back();
        l.free.pop_back();
        return s;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        // a clock: slots used since the hand passed get a 2nd round
        for (uint64_t step = 0; step < 2ull*n_slots + 1; ++step) {
            const uint32_t s = l.hand;
            l.hand = l.hand + 1 == n_slots ? 0 : l.hand + 1;
            const int32_t cell = l.owner[s];
            if (cell < 0) {
                return (int32_t) s;
            }
            if (l.pinned[s] == pass || l.saved[s].load(std::memory_order_acquire) != l.gen[s]) {
                continue;
            }
            const bool live = used((uint32_t) cell);
            if (live && l.ref[s]) {
                l.ref[s] = 0;
                continue;
            }
            l.map[cell] = -1;
            l.owner[s]  = -1;
            l.n_off    += live;
            return (int32_t) s;
        }
        if (!wait) {
            break;
        }
        // the other slots wait for the file
        std::unique_lock<std::mutex> lock(mutex_w);
        cv_w_idle.wait(lock, [&] { return queue_w.empty() && !busy_w; });
    }
    GGML_ABORT("the KV cache has too few slots in host memory");
}

void llama_kv_tier::load(layer & l, const std::vector<int32_t> & todo) {
    jobs.clear();
    iovs.clear();
    for (size_t i = 0; i < todo.size(); ) {
        // a few neighbours in one call, straight into their slots
        size_t j = i + 1;
        while (j < todo.size() && todo[j] == todo[j - 1] + 1 && j - i < 4) {
            j++;
        }
        jobs.push_back({ l.base + (int64_t) todo[i]*n_planes*row_size, (int32_t) iovs.size(), (int32_t) (n_planes*(j - i)) });
        for (size_t k = i; k < j; ++k) {
            const int32_t c = todo[k];
            const int32_t s = take_slot(l, true);
            l.owner[s]  = c;
            l.map[c]    = s;
            l.gen[s]++;
            l.saved[s].store(l.gen[s], std::memory_order_release); // the rows are the ones in the file
            l.pinned[s] = pass;
            l.ref[s]    = 1;
            for (int p = 0; p < n_planes; ++p) {
                iovs.push_back({ l.slots + ((int64_t) p*n_slots + s)*row_size, (size_t) row_size });
            }
            if (l.n_off > 0) {
                l.n_off--;
            }
        }
        i = j;
    }
    run(jobs, false);
    n_loaded += todo.size();
    n_loads++;
}

void llama_kv_tier::wait_written() {
    std::unique_lock<std::mutex> lock(mutex_w);
    cv_w_idle.wait(lock, [&] { return queue_w.empty() && !busy_w; });
}

void llama_kv_tier::apply(const std::vector<uint32_t> & new_cells, uint32_t n_used, bool restore) {
    pass++;
    write_pending();

    if (restore) {
        // no older write may land on the rows that come now
        wait_written();
        for (auto & l : layers) {
            for (const uint32_t c : new_cells) {
                const int32_t s = l.map[c];
                if (s >= 0) {
                    l.map[c]   = -1;
                    l.owner[s] = -1;
                    l.free.push_back(s);
                }
            }
            l.n_off += (int64_t) new_cells.size();
        }
        return;
    }

    // only the new cells hold tokens: none is without a slot
    if (n_used == new_cells.size()) {
        for (auto & l : layers) {
            l.n_off = 0;
        }
    }
    bool off = false;
    for (const auto & l : layers) {
        off |= l.n_off > 0;
    }
    if (off && n_used <= n_slots && ++n_since_reload >= 64) {
        reload(n_used);
    }

    for (auto & l : layers) {
        for (const uint32_t c : new_cells) {
            int32_t s = l.map[c];
            if (s < 0) {
                s = take_slot(l, true);
                l.owner[s] = (int32_t) c;
                l.map[c]   = s;
            }
            l.gen[s]++; // the device writes the rows, the file gets them later
            l.pinned[s] = pass;
            l.ref[s]    = 1;
        }
    }
    pending = new_cells;
}

void llama_kv_tier::reload(uint32_t n_used) {
    GGML_UNUSED(n_used);
    n_since_reload = 0;
    for (auto & l : layers) {
        // the slots of cells without a token are free
        for (uint32_t s = 0; s < n_slots; ++s) {
            const int32_t c = l.owner[s];
            if (c >= 0 && !used((uint32_t) c) && l.pinned[s] != pass && l.saved[s].load(std::memory_order_acquire) == l.gen[s]) {
                l.map[c]   = -1;
                l.owner[s] = -1;
                l.free.push_back((int32_t) s);
            }
        }
        cells.clear();
        for (uint32_t c = 0; c < kv_size; ++c) {
            if (l.map[c] < 0 && used(c)) {
                cells.push_back((int32_t) c);
            }
        }
        l.n_off = (int64_t) cells.size();
        if (!cells.empty() && cells.size() <= l.free.size()) {
            load(l, cells);
            l.n_off = 0;
        }
    }
}

void llama_kv_tier::clear() {
    if (layers.empty() || layers[0].map == nullptr) {
        return;
    }
    {
        std::unique_lock<std::mutex> lock(mutex_w);
        cv_w_idle.wait(lock, [&] { return queue_w.empty() && !busy_w; });
    }
    pending.clear();
    for (auto & l : layers) {
        std::fill(l.map, l.map + kv_size, -1);
        std::fill(l.owner.begin(), l.owner.end(), -1);
        std::fill(l.ref.begin(), l.ref.end(), 0);
        l.free.resize(n_slots);
        for (uint32_t s = 0; s < n_slots; ++s) {
            l.saved[s].store(l.gen[s]);
            l.free[s] = (int32_t) (n_slots - 1 - s);
        }
        l.hand  = 0;
        l.n_off = 0;
    }
}

bool llama_kv_tier::sched_copy(ggml_backend_t backend, const ggml_tensor * src, const ggml_tensor * dst, ggml_cgraph * graph) {
    const auto it = of_trigger.find(src);
    if (it == of_trigger.end()) {
        return false;
    }
    layer & l = layers[it->second];

    // the node that reads the copy of the trigger
    const ggml_tensor * node = nullptr;
    for (int i = 0; i < ggml_graph_n_nodes(graph) && node == nullptr; ++i) {
        const ggml_tensor * t = ggml_graph_node(graph, i);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (t->src[j] == dst) {
                node = t;
                break;
            }
        }
    }
    GGML_ASSERT(node != nullptr);

    // a range: also empty cells, a mask may read them
    const bool range = node->type == GGML_TYPE_F16 && node->src[1] == nullptr;
    if (!range && l.n_off <= 0) {
        return true;
    }

    ggml_backend_synchronize(backend);
    // what read the slots before is done: they can go, if saved
    pass++;

    if (range) {
        stream(backend, l, node);
        return true;
    }

    // cells the node reads: misses of the pool, or the picks
    std::vector<int32_t> & todo = cells;
    todo.clear();
    if (node->type == GGML_TYPE_I32) {
        const ggml_tensor * assign = node->src[0];
        const int64_t n_picks = assign->ne[0]*((assign->ne[1] - 1)/3);
        int32_t n_miss = 0;
        ggml_backend_tensor_get(assign, &n_miss, 3*n_picks*sizeof(int32_t), sizeof(int32_t));
        GGML_ASSERT(n_miss >= 0 && n_miss <= n_picks);
        std::vector<int32_t> fills(2*(size_t) n_miss);
        if (n_miss > 0) {
            ggml_backend_tensor_get(assign, fills.data(), n_picks*sizeof(int32_t), fills.size()*sizeof(int32_t));
        }
        for (int32_t m = 0; m < n_miss; ++m) {
            todo.push_back(fills[2*m]);
        }
    } else {
        const ggml_tensor * picks = node->src[1];
        todo.resize(ggml_nelements(picks));
        ggml_backend_tensor_get(picks, todo.data(), 0, ggml_nbytes(picks));
    }

    // the cells in slots stay, the others are loaded
    std::vector<int32_t> need;
    for (const int32_t c : todo) {
        if (c < 0 || (uint32_t) c >= kv_size) {
            continue;
        }
        const int32_t s = l.map[c];
        if (s >= 0) {
            l.pinned[s] = pass;
            l.ref[s]    = 1;
        } else {
            need.push_back(c);
        }
    }
    if (!need.empty()) {
        std::sort(need.begin(), need.end());
        need.erase(std::unique(need.begin(), need.end()), need.end());
        load(l, need);
    }
    return true;
}

// a range: rows without a slot go from the file to dst
void llama_kv_tier::stream(ggml_backend_t backend, layer & l, const ggml_tensor * node) {
    int64_t p[3];
    int64_t n;
    memcpy(p, &node->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));
    memcpy(&n, &node->op_params[GGML_INTERNAL_OP_PARAMS + 6], sizeof(n));
    const int64_t first = ((intptr_t) p[1] - (intptr_t) l.map)/(int64_t) sizeof(int32_t);
    GGML_ASSERT(first >= 0 && first + n <= kv_size);

    std::vector<part> parts;
    int64_t n_rows = 0;
    int64_t n_all  = 0;
    ggml_tensor * dst = const_cast<ggml_tensor *>(node);
    auto copy = [&]() {
        read_parts(l, first, parts);
        // K and V of the parts each in one piece, for the device
        for (const part & q : parts) {
            for (int p = 0; p < n_planes; ++p) {
                uint8_t * plane = staging + (p*n_staging + q.at)*row_size;
                for (int64_t k = 0; k < q.n; ++k) {
                    memcpy(plane + k*row_size, raw + (n_planes*(q.at + k) + p)*row_size, row_size);
                }
                ggml_backend_tensor_set_async(backend, dst, plane, p*node->nb[2] + q.i*row_size, q.n*row_size);
            }
        }
        // the staging memory is used again
        ggml_backend_synchronize(backend);
        parts.clear();
        n_rows = 0;
    };
    for (int64_t i = 0; i < n; ) {
        if (l.map[first + i] >= 0) {
            i++;
            continue;
        }
        // empty cells without a slot get zeros, as without a file
        if (!used((uint32_t) (first + i))) {
            int64_t j = i + 1;
            while (j < n && l.map[first + j] < 0 && !used((uint32_t) (first + j))) {
                j++;
            }
            for (int p = 0; p < n_planes; ++p) {
                ggml_backend_tensor_memset(dst, 0, p*node->nb[2] + i*row_size, (j - i)*row_size);
            }
            i = j;
            continue;
        }
        int64_t j = i + 1;
        while (j < n && l.map[first + j] < 0 && used((uint32_t) (first + j)) && j - i < tier_run) {
            j++;
        }
        if (n_rows + (j - i) > n_staging) {
            copy();
        }
        parts.push_back({ i, j - i, n_rows });
        n_rows += j - i;
        n_all  += j - i;
        i = j;
    }
    if (!parts.empty()) {
        copy();
    }
    n_loaded += n_all;
    n_loads++;
}

// parts of cells from first on, file layout, into raw
void llama_kv_tier::read_parts(const layer & l, int64_t first, const std::vector<part> & parts) {
    jobs.clear();
    iovs.clear();
    for (const part & q : parts) {
        jobs.push_back({ l.base + (first + q.i)*n_planes*row_size, (int32_t) iovs.size(), 1 });
        iovs.push_back({ raw + n_planes*q.at*row_size, (size_t) (n_planes*q.n*row_size) });
    }
    run(jobs, false);
}

void llama_kv_tier::write_parts(const layer & l, int64_t first, const std::vector<part> & parts) {
    jobs.clear();
    iovs.clear();
    for (const part & q : parts) {
        jobs.push_back({ l.base + (first + q.i)*n_planes*row_size, (int32_t) iovs.size(), 1 });
        iovs.push_back({ raw + n_planes*q.at*row_size, (size_t) (n_planes*q.n*row_size) });
    }
    run(jobs, true);
}

void llama_kv_tier::get_rows(uint32_t ikv, uint32_t cell, uint32_t n, bool is_v, uint8_t * dst) {
    layer & l = layers[ikv];
    std::vector<part> parts;
    int64_t n_rows = 0;
    auto copy = [&]() {
        read_parts(l, cell, parts);
        for (const part & q : parts) {
            for (int64_t k = 0; k < q.n; ++k) {
                memcpy(dst + (q.i + k)*row_size, raw + (n_planes*(q.at + k) + (is_v ? 1 : 0))*row_size, row_size);
            }
        }
        parts.clear();
        n_rows = 0;
    };
    for (uint32_t i = 0; i < n; ) {
        const int32_t s = l.map[cell + i];
        if (s >= 0) {
            memcpy(dst + (int64_t) i*row_size, l.slots + ((is_v ? (int64_t) n_slots : 0) + s)*row_size, row_size);
            i++;
            continue;
        }
        uint32_t j = i + 1;
        while (j < n && l.map[cell + j] < 0 && (int64_t) (j - i) < tier_run) {
            j++;
        }
        if (n_rows + (j - i) > n_staging) {
            copy();
        }
        parts.push_back({ i, j - i, n_rows });
        n_rows += j - i;
        i = j;
    }
    if (!parts.empty()) {
        copy();
    }
}

void llama_kv_tier::set_rows(uint32_t ikv, uint32_t cell, uint32_t n, bool is_v, const uint8_t * src) {
    layer & l = layers[ikv];
    // cells without slots go to the file, K and V together:
    // K with whatever V, then V with the K that is in the file
    std::vector<part> parts;
    int64_t n_rows = 0;
    auto write = [&]() {
        if (is_v) {
            read_parts(l, cell, parts);
        }
        for (const part & q : parts) {
            for (int64_t k = 0; k < q.n; ++k) {
                memcpy(raw + (n_planes*(q.at + k) + (is_v ? 1 : 0))*row_size, src + (q.i + k)*row_size, row_size);
            }
            l.n_off += is_v ? 0 : q.n;
        }
        write_parts(l, cell, parts);
        parts.clear();
        n_rows = 0;
    };
    for (uint32_t i = 0; i < n; ) {
        const uint32_t c = cell + i;
        const int32_t  s = l.map[c];
        if (s >= 0) {
            if (!is_v) {
                // to the file after the next sync, twice does no harm
                l.gen[s]++;
                l.pinned[s] = pass;
                pending.push_back(c);
            }
            memcpy(l.slots + ((is_v ? (int64_t) n_slots : 0) + s)*row_size, src + (int64_t) i*row_size, row_size);
            i++;
            continue;
        }
        uint32_t j = i + 1;
        while (j < n && l.map[cell + j] < 0 && (int64_t) (j - i) < tier_run) {
            j++;
        }
        if (n_rows + (j - i) > n_staging) {
            write();
        }
        parts.push_back({ i, j - i, n_rows });
        n_rows += j - i;
        i = j;
    }
    if (!parts.empty()) {
        write();
    }
}
