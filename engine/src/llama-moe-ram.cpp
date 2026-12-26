#include "llama-moe-ram.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-mmap.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>

#if defined(__linux__)
#include <linux/aio_abi.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define moe_ram_pause() _mm_pause()
#else
#define moe_ram_pause() ((void) 0)
#endif

struct llama_moe_ram::impl {
    bool   lock   = false; // mlock the places, see llama_moe_ram()
    size_t locked = 0;
    static constexpr float   half_life   = 128.0f;  // tokens, as in the device cache
    static constexpr double  half_heat   = 8192.0;  // tokens, for the next start
    static constexpr int     n_tries     = 48;      // places that are compared to find a victim
    static constexpr int     n_events    = 16;      // uploads whose copies may still run
    static constexpr int     n_io        = 64;      // reads at a time
    static constexpr size_t  chunk       = 512*1024; // per read, so that the reads of one expert run in parallel
    // pieces of large batches on their way
    static constexpr size_t  min_stages  = 32;
    static constexpr size_t  stage_share = 40;      // of the budget
    static constexpr size_t  buf_max     = 2ull*1024*1024*1024;
    static constexpr size_t  spare_min   = 4ull*1024*1024*1024; // stays free beside the page cache

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        std::unique_ptr<llama_file> cached; // through the page cache
    };

    struct expert {
        std::vector<const uint8_t *> src;
        std::vector<size_t> sizes;
        int32_t place = -1;
        float   uses  = 0;
        double  last  = 0;
        double  heat  = 0;
        bool    cached = false; // read through the page cache
    };

    struct place {
        uint8_t * data;
        int32_t   key  = -1;
        int64_t   call = -n_events; // the last upload that copied from it
        bool      busy = false;     // being read
    };

    struct stage {
        uint8_t * data = nullptr;
        ggml_backend_event_t event = nullptr;
        bool      copying = false;
    };

    struct io {
        const file * f;
        size_t    offs;   // aligned
        size_t    size;   // aligned
        size_t    need;   // less at the end of the file
        uint8_t * buf;
        int32_t   want;   // what it belongs to
        bool      cached; // through the page cache, buf may be null
    };

    ggml_backend_dev_t dev;
    size_t      budget;
    size_t      cached_max = 0; // for the page cache, if direct reads are not possible
    size_t      cached     = 0; // what it got
    std::string path_heat;

    std::vector<file>   files;
    std::vector<expert> experts;
    std::vector<size_t> part_offs; // of each tensor in a place
    size_t              place_size = 0;
    size_t              align      = 1;

    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<place> places;
    size_t             n_filled = 0;
    std::vector<stage> stages;
    size_t             stage_size = 0;
    std::vector<ggml_backend_event_t> events;
    int64_t            n_call = 0;
    std::mt19937       rng{1};
    double             heat_inc = 1.0;

    struct {
        size_t found = 0, read = 0, read_large = 0, found_large = 0;
        size_t bytes = 0;
        int64_t wait_us = 0;
        size_t n_failed = 0;
    } st;

    std::vector<size_t> failed; // reads that could not be started, done through the mapping

#if defined(__linux__)
    aio_context_t ctx = 0;
    std::vector<iocb> cbs;
    std::vector<int>  cbs_free;
#endif

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    size_t skew(const uint8_t * src, size_t size) const {
        const file * f = find(src, size);
        GGML_ASSERT(f != nullptr);
        return (size_t) (src - f->addr) & (align - 1);
    }

    // the reads of size bytes from src into buf
    void add_io(std::vector<io> & ios, const uint8_t * src, size_t size, uint8_t * buf, int32_t want, size_t max, bool cached) const {
        const file * f = find(src, size);
        GGML_ASSERT(f != nullptr);
        const size_t offs  = src - f->addr;
        const size_t start = offs & ~(align - 1);
        const size_t n     = GGML_PAD(offs - start + size, align);
        for (size_t i = 0; i < n; i += max) {
            const size_t m = std::min(max, n - i);
            ios.push_back({ f, start + i, m, std::min(m, f->size - start - i), buf == nullptr ? nullptr : buf + i, want, cached });
        }
    }

    // no direct reads into it (Vulkan): threads read and copy
    struct job {
        io     r;
        size_t i;
    };
    std::vector<std::thread> readers;
    std::mutex               mutex;
    std::condition_variable  cv;
    std::deque<job>          jobs;
    std::vector<std::pair<size_t, bool>> done; // which read, did it work
    std::atomic<size_t>      n_done{0};
    size_t                   n_open = 0;       // submitted, not waited for
    bool                     stop   = false;

    // a refused direct read goes through the page cache
    void read_mapped(const io & r, const char * why) {
        if (st.n_failed++ == 0) {
            LLAMA_LOG_WARN("%s: direct reads of the experts fail (%s), reading them through the mapped file, which is slower\n", __func__, why);
        }
        memcpy(r.buf, r.f->addr + r.offs, r.need);
    }

#if defined(__linux__)
    static bool read_all(int fd, uint8_t * buf, size_t size, size_t need, size_t offs) {
        for (size_t n = 0; n < need; ) {
            const ssize_t res = pread(fd, buf + n, size - n, (off_t) (offs + n));
            if (res <= 0 && !(res < 0 && errno == EINTR)) {
                return false;
            }
            n += std::max<ssize_t>(res, 0);
        }
        return true;
    }

    // one large copy into pages that are new is 13 times slower
    static void copy_pages(uint8_t * dst, const uint8_t * src, size_t size) {
        for (size_t n = 0, m; n < size; n += m) {
            m = std::min<size_t>(size - n, 4096 - ((uintptr_t) (dst + n) & 4095));
            memcpy(dst + n, src + n, m);
        }
    }

    void read_jobs() {
        std::unique_ptr<uint8_t, void (*)(void *)> own((uint8_t *) aligned_alloc(std::max<size_t>(align, 4096), 4*chunk), free);
        std::unique_lock<std::mutex> lk(mutex);
        for (;;) {
            cv.wait(lk, [this] { return stop || !jobs.empty(); });
            if (stop) {
                return;
            }
            const job j = jobs.front();
            jobs.pop_front();
            lk.unlock();
            const io & r = j.r;
            bool ok = true;
            if (r.cached && r.buf != nullptr) {
                ok = read_all(r.f->cached->file_id(), r.buf, r.need, r.need, r.offs);
            } else {
                const int fd = (r.cached ? r.f->cached : r.f->f)->file_id();
                for (size_t n = 0; ok && n < r.need; n += 4*chunk) {
                    const size_t need = std::min(r.need - n, 4*chunk);
                    ok = own != nullptr && read_all(fd, own.get(), std::min(r.size - n, 4*chunk), need, r.offs + n);
                    if (ok && r.buf != nullptr) {
                        copy_pages(r.buf + n, own.get(), need);
                    }
                }
            }
            lk.lock();
            done.emplace_back(j.i, ok);
            n_done++;
        }
    }

    // buf: pinned memory
    void start_readers(uint8_t * buf) {
        if (files.empty() || pread(files[0].f->file_id(), buf, align, 0) >= 0 || errno != EFAULT) {
            return;
        }
        const int n = std::clamp((int) std::thread::hardware_concurrency()/2, 2, 8);
        for (int i = 0; i < n; ++i) {
            readers.emplace_back([this] { read_jobs(); });
        }
        LLAMA_LOG_INFO("%s: the drive cannot write to this pinned memory, %d threads copy the experts\n", __func__, n);
    }

    void stop_readers() {
        {
            std::lock_guard<std::mutex> lk(mutex);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : readers) {
            t.join();
        }
        readers.clear();
    }

    bool io_init() {
        cbs.resize(n_io);
        for (int i = n_io - 1; i >= 0; --i) {
            cbs_free.push_back(i);
        }
        return syscall(SYS_io_setup, n_io, &ctx) == 0;
    }

    void io_exit() {
        stop_readers();
        if (ctx != 0) {
            syscall(SYS_io_destroy, ctx);
            ctx = 0;
        }
    }

    // false if too many reads are in flight
    bool io_submit(const std::vector<io> & ios, size_t i) {
        if (!readers.empty()) {
            if (n_open >= (size_t) n_io) {
                return false;
            }
            n_open++;
            {
                std::lock_guard<std::mutex> lk(mutex);
                jobs.push_back({ ios[i], i });
            }
            cv.notify_one();
            return true;
        }
        if (cbs_free.empty()) {
            return false;
        }
        const int c = cbs_free.back();
        iocb & cb = cbs[c];
        memset(&cb, 0, sizeof(cb));
        cb.aio_data       = (uint64_t) i << 8 | (uint64_t) c;
        cb.aio_lio_opcode = IOCB_CMD_PREAD;
        cb.aio_fildes     = ios[i].f->f->file_id();
        cb.aio_buf        = (uint64_t) ios[i].buf;
        cb.aio_nbytes     = ios[i].size;
        cb.aio_offset     = (int64_t) ios[i].offs;
        iocb * p = &cb;
        const long n = syscall(SYS_io_submit, ctx, 1, &p);
        if (n == 1) {
            cbs_free.pop_back();
            return true;
        }
        if (n < 0 && errno != EAGAIN && errno != EINTR) {
            read_mapped(ios[i], strerror(errno));
            failed.push_back(i);
            return true;
        }
        return false;
    }

    // the index of a finished read, waits awake
    size_t io_wait(const std::vector<io> & ios) {
        static_assert(n_io <= 256, "the index of the control block has 8 bits");
        if (!failed.empty()) {
            const size_t i = failed.back();
            failed.pop_back();
            return i;
        }
        const int64_t t0 = ggml_time_us();
        if (!readers.empty()) {
            while (n_done == 0) {
                moe_ram_pause();
            }
            std::unique_lock<std::mutex> lk(mutex);
            const auto [i, ok] = done.back();
            done.pop_back();
            n_done--;
            lk.unlock();
            n_open--;
            st.wait_us += ggml_time_us() - t0;
            st.bytes   += ios[i].size;
            if (!ok) {
                read_mapped(ios[i], "a failed read");
            }
            return i;
        }
        for (;;) {
            io_event ev;
            timespec ts = { 0, 0 };
            const long n = syscall(SYS_io_getevents, ctx, 1, 1, &ev, &ts);
            if (n == 1) {
                st.wait_us += ggml_time_us() - t0;
                const size_t i = (size_t) (ev.data >> 8);
                cbs_free.push_back((int) (ev.data & 0xff));
                if (ev.res < (int64_t) ios[i].need) {
                    read_mapped(ios[i], ev.res < 0 ? strerror((int) -ev.res) : "a short read");
                }
                st.bytes += ios[i].size;
                return i;
            }
            GGML_ASSERT((n >= 0 || errno == EINTR) && "the reads of the experts are lost");
            moe_ram_pause();
        }
    }
#else
    bool   io_init() { return false; }
    void   io_exit() {}
    void   start_readers(uint8_t *) {}
    bool   io_submit(const std::vector<io> &, size_t) { return false; }
    size_t io_wait(const std::vector<io> &) { return 0; }
#endif

    double value(const expert & e) const {
        return e.uses > 0 ? std::log2(e.uses) + e.last/half_life : -1e300;
    }

    // a place for an expert, a less used one moves out
    int32_t take(int32_t key) {
        int32_t best = -1;
        if (n_filled < places.size()) {
            best = (int32_t) n_filled++;
        } else {
            double v_best = 0;
            auto look = [&](int32_t i) {
                const place & p = places[i];
                if (p.busy || p.call == n_call) {
                    return;
                }
                const double v = value(experts[p.key]);
                if (best < 0 || v < v_best) {
                    best   = i;
                    v_best = v;
                }
            };
            for (int i = 0; i < n_tries; ++i) {
                look((int32_t) (rng() % places.size()));
            }
            for (size_t i = 0; best < 0 && i < places.size(); ++i) {
                look((int32_t) i);
            }
            if (best < 0) {
                return -1;
            }
            // a copy from this place may still run
            if (places[best].call > n_call - n_events) {
                ggml_backend_event_synchronize(events[places[best].call % n_events]);
            }
            experts[places[best].key].place = -1;
        }
        places[best].key   = key;
        experts[key].place = best;
        return best;
    }

    void load_heat() {
        FILE * f = path_heat.empty() ? nullptr : fopen(path_heat.c_str(), "rb");
        if (f == nullptr) {
            return;
        }
        uint32_t n = 0;
        std::vector<float> h(experts.size());
        if (fread(&n, sizeof(n), 1, f) == 1 && n == h.size() && fread(h.data(), sizeof(float), n, f) == n) {
            for (size_t i = 0; i < n; ++i) {
                experts[i].heat = std::isfinite(h[i]) && h[i] > 0 ? h[i] : 0;
            }
        }
        fclose(f);
    }

    void save_heat() const {
        FILE * f = path_heat.empty() ? nullptr : fopen((path_heat + ".new").c_str(), "wb");
        if (f == nullptr) {
            return;
        }
        const uint32_t n = (uint32_t) experts.size();
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) {
            h[i] = (float) (experts[i].heat/heat_inc);
        }
        const bool ok = fwrite(&n, sizeof(n), 1, f) == 1 && fwrite(h.data(), sizeof(float), n, f) == n;
        if (fclose(f) == 0 && ok) {
            rename((path_heat + ".new").c_str(), path_heat.c_str());
        }
    }
};

bool llama_moe_ram_lock(void * base, size_t size) {
#if defined(__linux__)
    if (mlock(base, size) == 0) {
        return true;
    }
    LLAMA_LOG_WARN("%s: the experts cannot be locked in RAM: %s\n", __func__, strerror(errno));
#else
    GGML_UNUSED_VARS(base, size);
    LLAMA_LOG_WARN("%s: the experts are locked in RAM only on Linux\n", __func__);
#endif
    return false;
}

llama_moe_ram::llama_moe_ram(ggml_backend_dev_t dev, size_t budget, std::string path_heat, bool lock, size_t cached) : pimpl(new impl()) {
    pimpl->dev       = dev;
    pimpl->lock      = lock;
    pimpl->budget    = budget;
    pimpl->cached_max = cached;
    pimpl->path_heat = std::move(path_heat);
}

llama_moe_ram::~llama_moe_ram() {
    pimpl->save_heat();
    // the copies may still read the places
    for (ggml_backend_event_t e : pimpl->events) {
        ggml_backend_event_synchronize(e);
        ggml_backend_event_free(e);
    }
    for (auto & s : pimpl->stages) {
        if (s.event) {
            ggml_backend_event_synchronize(s.event);
            ggml_backend_event_free(s.event);
        }
    }
    pimpl->io_exit();
}

bool llama_moe_ram::add_file(const char * path, const uint8_t * addr, size_t size) {
    auto f = std::make_unique<llama_file>(path, "rb", true);
    const size_t align = f->read_alignment();
    if (!f->has_direct_io() || f->size() != size || align == 0 || (align & (align - 1)) != 0 || impl::chunk % align != 0) {
        LLAMA_LOG_WARN("%s: no direct I/O for %s\n", __func__, path);
        return false;
    }
    pimpl->align = std::max(pimpl->align, align);
    pimpl->files.push_back({ addr, size, align, std::move(f), std::make_unique<llama_file>(path, "rb", false) });
    return true;
}

void llama_moe_ram::add(int32_t key, const std::vector<const uint8_t *> & src, const std::vector<size_t> & sizes) {
    auto & p = *pimpl;
    if ((size_t) key >= p.experts.size()) {
        p.experts.resize(key + 1);
    }
    p.experts[key].src   = src;
    p.experts[key].sizes = sizes;
}

bool llama_moe_ram::init() {
    auto & p = *pimpl;
    // room for the largest expert
    std::vector<size_t> sizes;
    size_t n_experts = 0;
    for (const auto & e : p.experts) {
        sizes.resize(std::max(sizes.size(), e.sizes.size()), 0);
        for (size_t i = 0; i < e.sizes.size(); ++i) {
            sizes[i] = std::max(sizes[i], e.sizes[i]);
            if (p.find(e.src[i], e.sizes[i]) == nullptr) {
                LLAMA_LOG_WARN("%s: some experts are not in a file with direct I/O\n", __func__);
                return false;
            }
        }
        n_experts += !e.sizes.empty();
    }
    for (size_t size : sizes) {
        p.part_offs.push_back(p.place_size);
        p.place_size += GGML_PAD(size + p.align, p.align);
        p.stage_size  = std::max(p.stage_size, GGML_PAD(size + p.align, p.align));
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(p.dev, &props);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(p.dev);
    if (n_experts == 0 || buft == nullptr || !props.caps.async || !props.caps.events || !p.io_init()) {
        LLAMA_LOG_WARN("%s: the device or the system cannot do this\n", __func__);
        return false;
    }
    for (int i = 0; i < impl::n_events; ++i) {
        p.events.push_back(ggml_backend_event_new(p.dev));
    }

    auto alloc = [&](size_t size) {
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, size + p.align));
        if (!buf) {
            return (uint8_t *) nullptr;
        }
        p.bufs.push_back(std::move(buf));
#if defined(__linux__)
        // locked: not swapped or moved while the GPU reads
        if (p.lock) {
            const size_t n = ggml_backend_buffer_get_size(p.bufs.back().get());
            p.lock = llama_moe_ram_lock(ggml_backend_buffer_get_base(p.bufs.back().get()), n);
            p.locked += p.lock ? n : 0;
        }
#endif
        return (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(p.bufs.back().get()), p.align);
    };
    const bool   all      = n_experts*p.place_size <= p.budget;
    const size_t n_stages = std::max<size_t>(impl::min_stages, all ? 0 : p.budget/impl::stage_share/p.stage_size);
    uint8_t * data = alloc(n_stages*p.stage_size);
    if (data == nullptr) {
        return false;
    }
    p.start_readers(data);
    for (size_t i = 0; i < n_stages; ++i) {
        p.stages.push_back({ data + i*p.stage_size, ggml_backend_event_new(p.dev), false });
    }
    const size_t n_places = all ? n_experts : (p.budget - std::min(p.budget, n_stages*p.stage_size))/p.place_size;
    const size_t n_buf    = impl::buf_max/p.place_size;
    while (p.places.size() < n_places) {
        const size_t n = std::min(n_buf, n_places - p.places.size());
        data = alloc(n*p.place_size);
        if (data == nullptr) {
            LLAMA_LOG_WARN("%s: only %zu of %zu places for experts in RAM\n", __func__, p.places.size(), n_places);
            break;
        }
        for (size_t i = 0; i < n; ++i) {
            impl::place pl;
            pl.data = data + i*p.place_size;
            p.places.push_back(pl);
        }
    }
    if (p.places.empty()) {
        return false;
    }

    // the experts that were used most before
    p.load_heat();
    std::vector<int32_t> order;
    for (size_t i = 0; i < p.experts.size(); ++i) {
        if (!p.experts[i].sizes.empty()) {
            order.push_back((int32_t) i);
        }
    }
    std::mt19937 rng(1);
    std::shuffle(order.begin(), order.end(), rng);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return p.experts[a].heat > p.experts[b].heat; });
    const int64_t t0 = ggml_time_us();
    const size_t  n  = std::min(order.size(), p.places.size());
    std::vector<impl::io> ios;
    for (size_t i = 0; i < n; ++i) {
        auto & e = p.experts[order[i]];
        e.uses  = (float) std::max(e.heat/std::max(p.experts[order[0]].heat, 1.0), 1e-6); // until they are used, the most used ones before stay longest
        e.place = (int32_t) p.n_filled++;
        p.places[e.place].key = order[i];
        for (size_t k = 0; k < e.sizes.size(); ++k) {
            p.add_io(ios, e.src[k], e.sizes[k], p.places[e.place].data + p.part_offs[k], 0, 4*impl::chunk, false);
        }
    }
    // pinned memory is short: the page cache keeps the next ones
    const size_t spare = llama_get_memory_available();
    const size_t room  = p.readers.empty() || spare < impl::spare_min ? 0 : std::min(p.cached_max, spare - impl::spare_min);
    for (size_t i = n; i < order.size(); ++i) {
        auto & e = p.experts[order[i]];
        const size_t size = std::accumulate(e.sizes.begin(), e.sizes.end(), (size_t) 0);
        if (p.cached + size > room) {
            break;
        }
        p.cached += size;
        e.cached = true;
        for (size_t k = 0; k < e.sizes.size(); ++k) {
            p.add_io(ios, e.src[k], e.sizes[k], nullptr, 0, 4*impl::chunk, true);
        }
    }
    for (size_t i = 0, n_done = 0; n_done < ios.size(); ) {
        while (i < ios.size() && p.io_submit(ios, i)) {
            i++;
        }
        p.io_wait(ios);
        n_done++;
    }
    const double s = (ggml_time_us() - t0)/1e6;
    LLAMA_LOG_INFO("%s: %zu of %zu experts in RAM, %.2f GiB, read in %.1f s (%.1f GB/s)%s, the others are read from the file when they are needed\n", __func__,
        p.places.size(), n_experts, p.places.size()*p.place_size/1024.0/1024.0/1024.0, s, p.st.bytes/s/1e9, p.experts[order[0]].heat > 0 ? ", the ones used most before" : "");
    if (p.cached_max > 0) {
        LLAMA_LOG_INFO("%s: %.2f GiB more in the page cache, %.2f GiB were available\n", __func__, p.cached/1024.0/1024.0/1024.0, spare/1024.0/1024.0/1024.0);
    }
    if (p.locked > 0) {
        LLAMA_LOG_INFO("%s: %.2f GiB locked in RAM\n", __func__, p.locked/1024.0/1024.0/1024.0);
    }
    p.st = {};
    return true;
}

size_t llama_moe_ram::locked() const {
    return pimpl->locked;
}

size_t llama_moe_ram::cached() const {
    return pimpl->cached;
}

size_t llama_moe_ram::size() const {
    return pimpl->places.size()*pimpl->place_size + pimpl->stages.size()*pimpl->stage_size;
}

size_t llama_moe_ram::size_for(size_t n, size_t size, size_t n_parts) {
    const size_t places = n*size;
    return places + std::max(impl::min_stages*size/n_parts, places/(impl::stage_share - 1)) + size;
}

void llama_moe_ram::count(int32_t key) {
    pimpl->experts[key].heat += pimpl->heat_inc;
}

void llama_moe_ram::upload(ggml_backend_t queue, const std::vector<range> & ranges, bool keep) {
    auto & p = *pimpl;
    p.n_call++;
    p.heat_inc = std::exp2(clock/impl::half_heat);
    if (p.heat_inc > 1e100) {
        for (auto & e : p.experts) {
            e.heat /= p.heat_inc;
        }
        clock -= impl::half_heat*std::log2(p.heat_inc);
        p.heat_inc = 1.0;
    }

    // these copies are done long since
    ggml_backend_event_t event = p.events[p.n_call % impl::n_events];
    ggml_backend_event_synchronize(event);

    // a step with too many experts keeps none of them
    if (keep) {
        keep = (size_t) std::count_if(ranges.begin(), ranges.end(), [](const range & r) { return r.part == 0; }) <= p.places.size();
    }

    // the reads first, they take longer
    std::vector<impl::io> ios;
    std::vector<size_t> rest;  // ranges to read
    std::vector<int>    left;  // their reads
    size_t n_sent = 0;
    if (keep) {
        // the ones that are needed now do not move out
        for (const range & r : ranges) {
            const int32_t i_pl = p.experts[r.key].place;
            if (i_pl >= 0) {
                p.places[i_pl].call = p.n_call;
            }
        }
        for (size_t i = 0; i < ranges.size(); ++i) {
            const range & r = ranges[i];
            auto & e = p.experts[r.key];
            if (r.part == 0) {
                e.uses = e.uses*std::exp2((float) ((e.last - clock)/impl::half_life)) + 1.0f;
                e.last = clock;
                if (e.place < 0) {
                    const int32_t pl = p.take(r.key);
                    GGML_ASSERT(pl >= 0); // the experts of this step fit in the places
                    p.places[pl].busy = true;
                    p.places[pl].call = p.n_call;
                }
            }
        }
        for (size_t i = 0; i < ranges.size(); ++i) {
            const range & r = ranges[i];
            auto & pl = p.places[p.experts[r.key].place];
            if (pl.busy) {
                const size_t n0 = ios.size();
                p.add_io(ios, r.src, r.size, pl.data + p.part_offs[r.part], (int32_t) rest.size(), impl::chunk, p.experts[r.key].cached);
                left.push_back((int) (ios.size() - n0));
                rest.push_back(i);
                p.st.read += r.part == 0;
            }
        }
        while (n_sent < ios.size() && p.io_submit(ios, n_sent)) {
            n_sent++;
        }
    }

    auto copy = [&](const range & r, const uint8_t * data) {
        ggml_backend_tensor_set_async(queue, r.dst, data + p.skew(r.src, r.size), r.offs, r.size);
    };

    // what is in RAM
    for (size_t i = 0; i < ranges.size(); ++i) {
        const range & r = ranges[i];
        const int32_t i_pl = p.experts[r.key].place;
        if (i_pl >= 0 && !p.places[i_pl].busy) {
            copy(r, p.places[i_pl].data + p.part_offs[r.part]);
            p.places[i_pl].call = p.n_call;
            (keep ? p.st.found : p.st.found_large) += r.part == 0;
        } else if (!keep) {
            rest.push_back(i);
            p.st.read_large += r.part == 0;
        }
    }

    if (keep) {
        for (size_t n_done = 0; n_done < ios.size(); ++n_done) {
            const size_t i = p.io_wait(ios);
            while (n_sent < ios.size() && p.io_submit(ios, n_sent)) {
                n_sent++;
            }
            if (--left[ios[i].want] == 0) {
                const range & r = ranges[rest[ios[i].want]];
                copy(r, p.places[p.experts[r.key].place].data + p.part_offs[r.part]);
            }
        }
        for (size_t i : rest) {
            p.places[p.experts[ranges[i].key].place].busy = false;
        }
    } else if (!rest.empty()) {
        // a large batch uses a few places of its own
        std::vector<int> free;
        std::vector<int> copying;
        for (int i = 0; i < (int) p.stages.size(); ++i) {
            (p.stages[i].copying ? copying : free).push_back(i);
        }
        std::vector<int> stage_of;
        size_t n_next = 0, n_flight = 0;
        while (n_next < rest.size() || n_flight > 0) {
            while (n_next < rest.size()) {
                if (free.empty() && !copying.empty() && n_flight < p.stages.size()/2) {
                    const int s = copying.front();
                    copying.erase(copying.begin());
                    ggml_backend_event_synchronize(p.stages[s].event);
                    p.stages[s].copying = false;
                    free.push_back(s);
                }
                if (free.empty()) {
                    break;
                }
                const range & r = ranges[rest[n_next]];
                p.add_io(ios, r.src, r.size, p.stages[free.back()].data, (int32_t) n_next, p.stage_size, p.experts[r.key].cached);
                GGML_ASSERT(ios.size() == n_next + 1);
                if (!p.io_submit(ios, n_next)) {
                    ios.pop_back();
                    break;
                }
                stage_of.push_back(free.back());
                free.pop_back();
                n_next++;
                n_flight++;
            }
            const size_t i = p.io_wait(ios);
            n_flight--;
            const int s = stage_of[i];
            copy(ranges[rest[i]], p.stages[s].data);
            ggml_backend_event_record(p.stages[s].event, queue);
            p.stages[s].copying = true;
            copying.push_back(s);
        }
    }
    ggml_backend_event_record(event, queue);
}

void llama_moe_ram::log_stats() const {
    const auto & s = pimpl->st;
    LLAMA_LOG_INFO("llama_moe_ram: writing: %zu experts found in RAM, %zu read from the file | large batches: %zu and %zu | %.2f GiB read, %.1f s waited for, %zu reads failed\n",
        s.found, s.read, s.found_large, s.read_large, s.bytes/1024.0/1024.0/1024.0, s.wait_us/1e6, s.n_failed);
}
