#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_file;

// pinned RAM for a part of the experts of a MoE model
// mlock [base, base + size), false with a warning
bool llama_moe_ram_lock(void * base, size_t size);

class llama_moe_ram {
public:
    // an expert tensor to copy to the device
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping of a model file
        size_t          size;
        int32_t         key;  // the expert, see add()
        int32_t         part; // which of its tensors
    };

    // bytes: budget, cached (page cache); path_heat may be empty
    llama_moe_ram(ggml_backend_dev_t dev, size_t budget, std::string path_heat, bool lock = false, size_t cached = 0);
    ~llama_moe_ram();

    // a mapped model file, false without direct I/O
    bool add_file(const char * path, const uint8_t * addr, size_t size);

    // before init: expert `key` (below n_keys) has these tensors
    void add(int32_t key, const std::vector<const uint8_t *> & src, const std::vector<size_t> & sizes);

    // takes the memory and fills it, false if that is not possible
    bool init();

    // the memory that was taken for the experts
    size_t size() const;

    // the part of it that is locked in RAM
    size_t locked() const;

    // other experts that the page cache got
    size_t cached() const;

    // the budget for n experts of up to this size
    static size_t size_for(size_t n, size_t size, size_t n_parts);

    // the next uses are of this many tokens
    void tick(int64_t n_tokens) { clock += n_tokens; }

    // every use of an expert, for the next start
    void count(int32_t key);

    // copies the experts to the device on this queue
    void upload(ggml_backend_t queue, const std::vector<range> & ranges, bool keep);

    void log_stats() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
    double clock = 0;
};
