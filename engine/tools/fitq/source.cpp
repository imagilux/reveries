#include "source.h"

#include "llama.h"
#include "moments.h"
#include "../../ggml/src/ggml-fitq.h"

#include <algorithm>
#include <cstring>

static constexpr size_t ID_PART = 65536;

fitq_source::~fitq_source() {
    for (FILE * f : files) {
        fclose(f);
    }
}

bool fitq_source::open_one(const std::string & path, int & n_files) {
    ggml_context * ctx = nullptr;
    gguf_context_ptr gguf(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ &ctx }));
    if (!gguf) {
        return false;
    }
    contexts.emplace_back(ctx);
    FILE * f = ggml_fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    files.push_back(f);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const int64_t id = gguf_find_tensor(gguf.get(), t->name);
        tensors[t->name] = { f, t, gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id) };
    }
    const int64_t key = gguf_find_key(gguf.get(), "split.count");
    n_files = key >= 0 && gguf_get_kv_type(gguf.get(), key) == GGUF_TYPE_UINT16 ? gguf_get_val_u16(gguf.get(), key) : 1;
    if (!first) {
        first = std::move(gguf);
    }
    return true;
}

std::string fitq_source::text(const char * key) const {
    const int64_t id = gguf_find_key(first.get(), key);
    return id >= 0 && gguf_get_kv_type(first.get(), id) == GGUF_TYPE_STRING ? gguf_get_val_str(first.get(), id) : "";
}

uint64_t fitq_hash(const void * data, size_t size, uint64_t h) {
    for (size_t i = 0; i < size; i++) {
        h = (h ^ ((const uint8_t *) data)[i])*0x100000001b3ull;
    }
    return h;
}

bool fitq_seek(FILE * f, int64_t offset) {
#ifdef _WIN32
    return _fseeki64(f, offset, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t) offset, SEEK_SET) == 0;
#endif
}

int64_t fitq_tell(FILE * f) {
#ifdef _WIN32
    return _ftelli64(f);
#else
    return (int64_t) ftello(f);
#endif
}

static bool read_at(FILE * f, size_t offset, void * data, size_t size) {
    return fitq_seek(f, (int64_t) offset) && fread(data, 1, size, f) == size;
}

bool fitq_source::any(const std::regex & name) const {
    return std::any_of(tensors.begin(), tensors.end(), [&](const auto & t) { return std::regex_search(t.first, name); });
}

bool fitq_source::has(const char * key) const {
    return gguf_find_key(first.get(), key) >= 0;
}

uint64_t fitq_source::number(const char * key) const {
    const int64_t id = gguf_find_key(first.get(), key);
    return id >= 0 && gguf_get_kv_type(first.get(), id) == GGUF_TYPE_UINT64 ? gguf_get_val_u64(first.get(), id) : 0;
}

uint64_t fitq_source::id() const {
    const std::string model = text("general.name");
    uint64_t h = fitq_hash(model.data(), model.size());
    std::vector<uint8_t> data;
    for (const auto & [name, p] : tensors) {
        h = fitq_hash(name.data(), name.size(), h);
        h = fitq_hash(p.tensor->ne, sizeof(p.tensor->ne), h);
        h = fitq_hash(&p.tensor->type, sizeof(p.tensor->type), h);
        // small ones with all values, others with their start,
        // middle and end
        const size_t size = ggml_nbytes(p.tensor);
        const size_t part = ID_PART;
        data.resize(std::min(size, 3*part));
        const bool ok = size <= 3*part ? read_at(p.file, p.offset, data.data(), size) :
            read_at(p.file, p.offset, data.data(), part) && read_at(p.file, p.offset + size/2, data.data() + part, part) &&
            read_at(p.file, p.offset + size - part, data.data() + 2*part, part);
        if (ok) {
            h = fitq_hash(data.data(), data.size(), h);
        }
    }
    return h;
}

bool fitq_source::open(const std::string & path) {
    int n = 1;
    if (!open_one(path, n)) {
        return false;
    }
    if (n > 1) {
        char prefix[4096];
        char next  [4096];
        if (!llama_split_prefix(prefix, sizeof(prefix), path.c_str(), 0, n)) {
            return false;
        }
        for (int i = 1; i < n; i++) {
            int other = 0;
            llama_split_path(next, sizeof(next), prefix, i, n);
            if (!open_one(next, other)) {
                return false;
            }
        }
    }
    return true;
}

const ggml_tensor * fitq_source::find(const std::string & name) const {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : it->second.tensor;
}

int64_t fitq_source::most_columns() const {
    int64_t res = 0;
    for (const auto & [name, p] : tensors) {
        if (ggml_n_dims(p.tensor) == 2 && p.tensor->ne[1] >= 256) {
            res = std::max(res, p.tensor->ne[0]);
        }
    }
    return res;
}

bool fitq_source::errors(std::map<std::string, float> & res) const {
    const int64_t id = gguf_find_key(first.get(), "fitq.errors");
    if (id < 0 || gguf_get_arr_type(first.get(), id) != GGUF_TYPE_FLOAT32) {
        return false;
    }
    const float * x = (const float *) gguf_get_arr_data(first.get(), id);
    const size_t  n = gguf_get_arr_n(first.get(), id);
    size_t i = 0;
    for (int64_t k = 0; k < gguf_get_n_tensors(first.get()); k++) {
        if (ggml_fitq_code_of(gguf_get_tensor_type(first.get(), k)) && i < n) {
            res[gguf_get_tensor_name(first.get(), k)] = x[i++];
        }
    }
    return i == n;
}

std::set<std::string> fitq_source::mixed() const {
    std::set<std::string> res;
    const int64_t id = gguf_find_key(first.get(), "prism.hadamard.weight_names");
    for (size_t i = 0; id >= 0 && i < gguf_get_arr_n(first.get(), id); i++) {
        res.insert(gguf_get_arr_str(first.get(), id, i));
    }
    return res;
}

bool fitq_source::read_raw(const std::string & name, std::vector<uint8_t> & data) const {
    const auto it = tensors.find(name);
    if (it == tensors.end()) {
        return false;
    }
    data.resize(ggml_nbytes(it->second.tensor));
    return read_at(it->second.file, it->second.offset, data.data(), data.size());
}

bool fitq_source::read(const std::string & name, std::vector<float> & w) const {
    const ggml_tensor * t = find(name);
    return t && read_rows(name, 0, ggml_nrows(t), w);
}

bool fitq_source::read_sample(const std::string & name, int64_t n_rows, std::vector<float> & w) const {
    const ggml_tensor * t = find(name);
    if (!t) {
        return false;
    }
    const int64_t n_all = ggml_nrows(t)/16;
    const int64_t n     = std::min(n_all, std::max<int64_t>(1, n_rows/16));
    std::vector<float> strip;
    w.clear();
    for (int64_t i = 0; i < n; i++) {
        if (!read_rows(name, n_all*i/n*16, 16, strip)) {
            return false;
        }
        w.insert(w.end(), strip.begin(), strip.end());
    }
    return true;
}

bool fitq_source::read_rows(const std::string & name, int64_t first, int64_t n_rows, std::vector<float> & w) const {
    const auto it = tensors.find(name);
    if (it == tensors.end()) {
        return false;
    }
    const ggml_tensor * t    = it->second.tensor;
    const size_t        size = ggml_row_size(t->type, t->ne[0]);
    const int64_t       n    = t->ne[0];
    const auto to_float = ggml_get_type_traits(t->type)->to_float;
    const bool fitq     = ggml_fitq_code_of(t->type) != nullptr;
    if (t->type != GGML_TYPE_F32 && !to_float && !fitq) {
        return false;
    }
    std::vector<uint8_t> raw(n_rows*size);
    std::vector<float>   scale;
    if (!read_at(it->second.file, it->second.offset + first*size, raw.data(), raw.size())) {
        return false;
    }
    w.resize(n_rows*n);
    if (fitq) {
        GGML_ASSERT(first%16 == 0 && n_rows%16 == 0);
        const auto s = tensors.find(name.substr(0, name.rfind(".weight")) + ".scale");
        scale.resize(n_rows);
        if (s == tensors.end() || !read_at(s->second.file, s->second.offset + first*sizeof(float), scale.data(), n_rows*sizeof(float))) {
            return false;
        }
        fitq_parallel(n_rows/16, [&](int64_t a, int64_t b) {
            ggml_fitq_to_float(t->type, raw.data() + 16*a*size, scale.data() + 16*a, 16*(b - a), n, w.data() + 16*a*n);
        });
        return true;
    }
    fitq_parallel(n_rows, [&](int64_t a, int64_t b) {
        if (t->type == GGML_TYPE_F32) {
            memcpy(w.data() + a*n, raw.data() + a*size, (b - a)*n*sizeof(float));
        } else {
            to_float(raw.data() + a*size, w.data() + a*n, (b - a)*n);
        }
    });
    return true;
}
