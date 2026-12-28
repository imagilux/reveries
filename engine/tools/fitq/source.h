#pragma once

// reads single matrices of a GGUF model as 32-bit numbers

#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

// FNV-1a
uint64_t fitq_hash(const void * data, size_t size, uint64_t h = 0xcbf29ce484222325ull);

// for files over 2 GB on all systems
bool    fitq_seek(FILE * f, int64_t offset);
int64_t fitq_tell(FILE * f);

class fitq_source {
public:
    ~fitq_source();
    // the first of several files is enough
    bool open(const std::string & path);
    const ggml_tensor * find(const std::string & name) const;
    bool any(const std::regex & name) const;
    int64_t most_columns() const; // of its matrices
    bool read(const std::string & name, std::vector<float> & w) const;
    // some rows. FITQ types: 16*k rows, with their scales
    bool read_rows(const std::string & name, int64_t first, int64_t n_rows, std::vector<float> & w) const;
    // up to n_rows rows, in strips of 16 from all over the matrix
    bool read_sample(const std::string & name, int64_t n_rows, std::vector<float> & w) const;
    bool read_raw(const std::string & name, std::vector<uint8_t> & data) const; // as in the file
    std::string text(const char * key) const; // "" if the key is missing
    bool     has(const char * key) const;
    uint64_t number(const char * key) const; // 64 bits, or 0
    uint64_t id() const; // differs between models, also with the same matrices
    // of a file with FITQ types: the errors of its matrices, and
    // which ones have mixed inputs
    bool errors(std::map<std::string, float> & res) const;
    std::set<std::string> mixed() const;

private:
    struct place { FILE * file; const ggml_tensor * tensor; size_t offset; };
    bool open_one(const std::string & path, int & n_files);
    std::vector<FILE *>          files;
    std::vector<ggml_context_ptr> contexts;
    std::map<std::string, place> tensors;
    gguf_context_ptr             first;
};
