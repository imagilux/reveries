#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// K and V of all cells in a file, the most used in slots
// of pinned memory. A map gives the slot of each cell,
// -1: the host loads the rows first (sched_copy)
class llama_kv_tier {
public:
    // used: true if the cell holds a token
    // n_planes: K and V, or 1 where V is a part of K
    llama_kv_tier(uint32_t kv_size, uint32_t n_slots, int64_t row_size, int n_planes, uint32_t n_layer, ggml_backend_buffer_type_t buft,
                  const std::string & dir, bool no_alloc, std::function<bool(uint32_t)> used);
    ~llama_kv_tier();

    uint32_t get_n_slots() const { return n_slots; }
    size_t   get_host_size() const { return host_size; }
    ggml_backend_buffer_type_t get_buft() const { return buft; }
    ggml_backend_buffer_t      get_buffer() const { return buf.get(); }
    const std::string & get_dir() const { return dir; }

    // layer ikv: K of the slots then V, map cell -> slot
    void    * slots  (uint32_t ikv) const;
    int32_t * map    (uint32_t ikv) const;
    // host weight: sched_copy runs before the node reading it
    ggml_tensor * trigger(uint32_t ikv) const;

    // after a sync: slots for the rows of the new cells
    // restore: saved rows go to the file, no slots (set_rows)
    void apply(const std::vector<uint32_t> & cells, uint32_t n_used, bool restore = false);
    void clear();

    // copy callback of the scheduler, false if src is not ours
    bool sched_copy(ggml_backend_t backend, const ggml_tensor * src, const ggml_tensor * dst, ggml_cgraph * graph);

    // rows of n cells from slots or file, after a sync
    void get_rows(uint32_t ikv, uint32_t cell, uint32_t n, bool is_v, uint8_t * dst);
    // rows of a saved state, into slots or the file
    void set_rows(uint32_t ikv, uint32_t cell, uint32_t n, bool is_v, const uint8_t * src);

    // statistics
    uint64_t n_loaded = 0; // rows read from the file
    uint64_t n_loads  = 0; // nodes that needed some

private:
    struct layer {
        uint8_t * slots = nullptr; // K of n_slots rows, then V
        int32_t * map   = nullptr; // [kv_size]
        ggml_tensor * trigger = nullptr;

        std::vector<int32_t>  owner;  // slot -> cell, -1: free
        std::vector<uint8_t>  ref;    // used since the clock hand passed
        std::vector<uint32_t> pinned; // the pass that needs the slot
        std::vector<uint32_t> gen;    // changes of the rows
        std::unique_ptr<std::atomic<uint32_t>[]> saved; // the change that is in the file
        std::vector<int32_t>  free;
        uint32_t hand  = 0;
        int64_t  n_off = 0; // cells with a token and without a slot, at most
        int64_t  base  = 0; // in the file
    };

    struct io_vec {
        void * base;
        size_t len;
    };

    // a run of cells: first row in the call, place in staging
    struct part {
        int64_t i;
        int64_t n;
        int64_t at;
    };

    struct io_job {
        int64_t offset;
        int32_t iov;   // first io_vec
        int32_t n_iov;
    };

    struct io_round {
        std::vector<io_job> * jobs = nullptr;
        const io_vec * iovs  = nullptr;
        int64_t n     = 0;
        bool    write = false;
        std::atomic<int64_t> next{0};
        std::atomic<int64_t> left{0};
        std::atomic<int>     error{0};
    };

    // a slot for a cell, maybe from a row that is in the file
    int32_t take_slot(layer & l, bool wait);
    void    load(layer & l, const std::vector<int32_t> & cells);
    void    reload(uint32_t n_used);
    void    stream(ggml_backend_t backend, layer & l, const ggml_tensor * node);
    void    read_parts (const layer & l, int64_t first, const std::vector<part> & parts);
    void    write_parts(const layer & l, int64_t first, const std::vector<part> & parts);

    // reads or writes with the threads, returns when done
    void run(std::vector<io_job> & jobs, bool write);
    void reader();
    void writer();
    void open_file(int64_t size);
    void write_pending();
    void wait_written();

    const uint32_t kv_size;
    const uint32_t n_slots;
    const int64_t  row_size;
    const int      n_planes;
    ggml_backend_buffer_type_t buft;
    const std::string dir;
    const std::function<bool(uint32_t)> used;

    std::vector<layer> layers;
    std::map<const ggml_tensor *, uint32_t> of_trigger;

    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;     // pinned: slots, maps, staging, raw, raw_w
    ggml_backend_buffer_ptr buf_cpu; // triggers
    size_t    host_size = 0;
    uint8_t * staging   = nullptr; // K, then V
    int64_t   n_staging = 0;       // rows
    // runs in file layout: direct I/O is slow in many pieces
    uint8_t * raw   = nullptr; // 2*n_staging rows
    uint8_t * raw_w = nullptr; // of the writer

    struct file_handle {
        int fd = -1;
        ~file_handle();
    };
    file_handle file;
    bool direct = false;
    uint32_t pass = 1;
    uint32_t n_since_reload = 0;

    // new cells of the last pass, to the file after next sync
    std::vector<uint32_t> pending;

    // readers
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable cv_start, cv_done;
    std::shared_ptr<io_round> round_cur;
    uint64_t round_id = 0;
    bool     quit     = false;
    std::vector<io_vec> iovs;
    std::vector<io_job> jobs;
    std::vector<int32_t> cells;

    // writer
    std::thread thread_w;
    std::mutex mutex_w;
    std::condition_variable cv_w, cv_w_idle;
    struct write_job {
        uint32_t ikv;
        uint32_t cell;
        int32_t  slot;
        uint32_t gen;
    };
    std::deque<write_job> queue_w;
    bool busy_w = false;
};
