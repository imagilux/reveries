// llama-fitq: gives the fixed matrices of a model FITQ types
//
//  1. a text shows how the inputs of each matrix vary together
//  2. one group of matrices after the other gets random errors
//     like those of a code: how much does the model change?
//  3. from that, the bits of each matrix for a size in all
//  4. encode them, write a file for fixed-weights=FILE or
//     --shard, and compare

#include "allocate.h"
#include "encode.h"
#include "measure.h"
#include "moments.h"
#include "source.h"
#include "temperature.h"

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "../../src/llama-ext.h"
#include "../../ggml/src/ggml-fitq.h"

#include <algorithm>
#include <cfloat>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct fitq_options {
    std::string work = "fitq-work";    // folder for what takes long
    std::string only;                  // names of matrices, a regex
    std::string stage;                 // stop after this one
    std::vector<int> codes;            // to choose from
    std::vector<std::string> reuse;    // files with matrices that are done
    std::string mix = "auto";          // which matrices get mixed inputs: auto, on, off
    int   n_keep  = 256;
    int   n_text  = 65536;             // tokens to collect with
    int   n_probe = 16384;             // tokens to measure with
    int   n_bands = 6;                 // parts of the model along its depth
    float bits    = 5.0f;              // per weight, on average
    int   hottest = -1;                // degrees C, see fitq_temperature
    float damping = 0.01f;
    std::function<void()> pause;       // until the GPU is cool enough
};

// next to the size that is wanted
static int near_code(const fitq_options & opt) {
    std::vector<int> codes = opt.codes;
    for (int c = 0; opt.codes.empty() && c < GGML_FITQ_N_CODES; c++) {
        codes.push_back(c);
    }
    const auto far = [&](int c) { return std::fabs(ggml_fitq_codes[c].words/8.0 - opt.bits); };
    return *std::min_element(codes.begin(), codes.end(), [&](int a, int b) { return far(a) < far(b); });
}

// to choose from
static std::vector<int> codes_of(const fitq_options & opt) {
    // below 3 bits the GPU doesn't get faster, only the file smaller
    const int n_words = opt.bits < 3.5f ? 16 : 24;
    std::vector<int> codes = opt.codes;
    for (int c = 0; opt.codes.empty() && c < GGML_FITQ_N_CODES; c++) {
        if (ggml_fitq_codes[c].words >= n_words) {
            codes.push_back(c);
        }
    }
    return codes;
}

static void usage(int, char ** argv) {
    printf("\nexample usage:\n\n"
        "  %s -m model.gguf --in-file a.txt,b.txt -o fixed.gguf --fitq-bits 5\n\n"
        "Gives the matrices that every token needs half-bit steps. The model stays\n"
        "as it is, fixed.gguf goes with it: --io-engine reveries,fixed-weights=fixed.gguf\n"
        "An interrupted run goes on when you start it again with the same options.\n\n"
        "  --in-file A,B        texts like the ones that the model is for, one per file,\n"
        "                       about 80000 tokens in all\n"
        "  -f FILE              or all in one file, each text begins with the BOS token\n"
        "  --fitq-bits N        bits per weight on average (default: 5)\n"
        "  --fitq-codes A,B     only these codes, fq0p5 to fq6. A single one: for all\n"
        "  --fitq-only REGEX    only matrices with these names\n"
        "  --fitq-work DIR      keeps what takes long, for other sizes (default: fitq-work)\n"
        "  --fitq-text N        tokens to find out how the inputs vary (default: 65536)\n"
        "  --fitq-probe N       tokens to measure with, the last texts (default: 16384)\n"
        "  --fitq-bands N       parts of the model along its depth, measured one by one (default: 6)\n"
        "  --fitq-states N      of the search: 128, 256, 512 or 1024 (default: 256)\n"
        "  --fitq-temp N        pauses while the GPU has more than N degrees C (default: 20 below the\n"
        "                       limit of the card, 0: never)\n"
        "  --fitq-mix on|off    Hadamard transform of the inputs (default: auto, where it pays)\n"
        "  --fitq-damping N     for the diagonal of the moments, relative (default: 0.01)\n"
        "  --fitq-reuse A,B     files with matrices that are done\n"
        "  --fitq-stage S       stop after collect, probe, choose or write\n\n", argv[0]);
}

static double seconds() {
    return ggml_time_us()/1e6;
}

// takes our own options out of the list
static bool parse(int & argc, char ** argv, fitq_options & opt) try {
    int n = 1;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a.rfind("--fitq-", 0) != 0) {
            argv[n++] = argv[i];
            continue;
        }
        if (++i >= argc) {
            fprintf(stderr, "%s needs a value\n", a.c_str());
            return false;
        }
        const std::string v = argv[i];
        if (a == "--fitq-work") {
            opt.work = v;
        } else if (a == "--fitq-only") {
            opt.only = v;
        } else if (a == "--fitq-stage") {
            opt.stage = v;
            if (v != "collect" && v != "probe" && v != "choose" && v != "write") {
                fprintf(stderr, "%s is collect, probe, choose or write\n", a.c_str());
                return false;
            }
        } else if (a == "--fitq-states") {
            opt.n_keep = std::stoi(v);
        } else if (a == "--fitq-text") {
            opt.n_text = std::stoi(v);
        } else if (a == "--fitq-temp") {
            opt.hottest = std::stoi(v);
        } else if (a == "--fitq-damping") {
            opt.damping = std::stof(v);
        } else if (a == "--fitq-probe") {
            opt.n_probe = std::stoi(v);
        } else if (a == "--fitq-bands") {
            opt.n_bands = std::stoi(v);
        } else if (a == "--fitq-bits") {
            opt.bits = std::stof(v);
        } else if (a == "--fitq-mix") {
            opt.mix = v;
            if (v != "auto" && v != "on" && v != "off") {
                fprintf(stderr, "%s is auto, on or off\n", a.c_str());
                return false;
            }
        } else if (a == "--fitq-reuse") {
            opt.reuse = string_split<std::string>(v, ',');
        } else if (a == "--fitq-codes") {
            for (const auto & name : string_split<std::string>(v, ',')) {
                const size_t n_codes = opt.codes.size();
                for (int c = 0; c < GGML_FITQ_N_CODES; c++) {
                    if (name == ggml_fitq_codes[c].name) {
                        opt.codes.push_back(c);
                    }
                }
                if (opt.codes.size() == n_codes) {
                    fprintf(stderr, "there is no code %s\n", name.c_str());
                    return false;
                }
            }
        } else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return false;
        }
    }
    argc = n;
    if (opt.n_keep != 128 && opt.n_keep != 256 && opt.n_keep != 512 && opt.n_keep != 1024) {
        fprintf(stderr, "--fitq-states is 128, 256, 512 or 1024\n");
        return false;
    }
    if (opt.n_text < 1 || opt.n_probe < 16 || opt.n_bands < 1 || !(opt.bits > 0.0f) || !(opt.damping >= 0.0f)) {
        fprintf(stderr, "a number is too small\n");
        return false;
    }
    int least = 64;
    for (int c : codes_of(opt)) {
        least = std::min(least, ggml_fitq_codes[c].words);
    }
    if (opt.codes.size() != 1 && opt.bits < least/8.0f) {
        fprintf(stderr, "--fitq-bits %g is less than the smallest code has, %g. Fewer: --fitq-codes\n", opt.bits, least/8.0);
        return false;
    }
    return true;
} catch (const std::exception &) {
    fprintf(stderr, "an option needs a number\n");
    return false;
}

// what a step leaves in the work folder. The name tells what it
// was made from: model, text and options
static std::string work_file(const fitq_options & opt, const char * what, uint64_t from, const char * ending) {
    char res[64];
    snprintf(res, sizeof(res), "/%s-%016" PRIx64 ".%s", what, from, ending);
    return opt.work + res;
}

// the output matrix sees each second token of a text
static constexpr int OUTPUT_STEP = 2;

// the longest text, in tokens
static constexpr int32_t TEXT_PIECE = 4096;

using text_list = std::vector<std::vector<llama_token>>;

static size_t n_tokens(const text_list & texts) {
    size_t n = 0;
    for (const auto & t : texts) {
        n += t.size();
    }
    return n;
}

// a text begins at each BOS token of a file. Without them the
// file is cut into pieces: a change of subject within a text
// confuses the model, then any small error changes a lot
static void add_texts(text_list & all, const llama_vocab * vocab, const std::string & file, size_t most) {
    const llama_token bos   = llama_vocab_bos(vocab);
    const auto        ids   = common_tokenize(vocab, file, false, true);
    const bool        whole = bos != LLAMA_TOKEN_NULL && std::count(ids.begin(), ids.end(), bos) > 1;
    bool first = true;
    for (llama_token id : ids) {
        if (first || (whole ? id == bos : all.back().size() == most)) {
            first = false;
            all.emplace_back();
            if (id != bos && llama_vocab_get_add_bos(vocab)) {
                all.back().push_back(bos);
            }
        }
        if (all.back().size() < most) {
            all.back().push_back(id);
        }
    }
}

// -f and each --in-file
static std::vector<std::string> read_files(const common_params & params) {
    std::vector<std::string> files;
    if (!params.prompt.empty()) {
        files.push_back(params.prompt);
    }
    for (const std::string & name : params.in_files) {
        std::ifstream in(name, std::ios::binary);
        files.emplace_back(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    return files;
}

static void find_texts(llama_context * ctx, const common_params & params, const fitq_options & opt, text_list & moments, text_list & probe) {
    text_list all;
    for (const std::string & file : read_files(params)) {
        add_texts(all, llama_model_get_vocab(llama_get_model(ctx)), file, std::min<size_t>(TEXT_PIECE, llama_n_ctx(ctx)));
    }
    // the last texts are for the effects, the first for the moments
    moments.clear();
    probe.clear();
    while (!all.empty() && (int) n_tokens(probe) < opt.n_probe) {
        if (all.back().size() >= 2*OUTPUT_STEP) {
            probe.push_back(std::move(all.back()));
        }
        all.pop_back();
    }
    for (const auto & t : all.empty() ? probe : all) {
        if ((int) n_tokens(moments) < opt.n_text) {
            moments.push_back(t);
        }
    }
}

static bool read_text(llama_context * ctx, const fitq_options & opt, const std::vector<llama_token> & ids) {
    const size_t n_batch = llama_n_batch(ctx); // the plan can lower it
    llama_memory_clear(llama_get_memory(ctx), true);
    for (size_t i = 0; i < ids.size(); i += n_batch) {
        common_batch batch(ctx);
        const size_t end = std::min<size_t>(ids.size(), i + n_batch);
        for (size_t j = i; j < end; j++) {
            batch.add(ids[j], (llama_pos) j, 0, j%OUTPUT_STEP == OUTPUT_STEP - 1);
        }
        opt.pause();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            return false;
        }
    }
    return true;
}

// the moments in a file: matrices of an input, then its numbers
struct moments_file {
    static constexpr uint32_t magic = 0x32514946;
    struct entry {
        int64_t n        = 0;
        int64_t n_tokens = 0;
        int64_t offset   = 0;
        int64_t bytes() const { return n*(n + 1)/2*(int64_t) sizeof(float); }
    };
    std::string                        path;
    std::map<std::string, std::string> input_of; // matrix -> input
    std::map<std::string, entry>       inputs;

    bool load() {
        FILE * f = ggml_fopen(path.c_str(), "rb");
        if (!f) {
            return false;
        }
        uint32_t head[2];
        std::error_code ec;
        const int64_t size = (int64_t) std::filesystem::file_size(path, ec);
        bool ok = !ec && fread(head, sizeof(head), 1, f) == 1 && head[0] == magic;
        for (uint32_t i = 0; ok && i < head[1]; i++) {
            entry   e;
            int32_t n_names = 0;
            char    name[128];
            ok = fread(&e.n, 8, 1, f) == 1 && fread(&e.n_tokens, 8, 1, f) == 1 && fread(&n_names, 4, 1, f) == 1;
            std::string first;
            for (int k = 0; ok && k < n_names; k++) {
                ok = fread(name, sizeof(name), 1, f) == 1 && memchr(name, 0, sizeof(name));
                if (ok) {
                    first = k == 0 ? name : first;
                    input_of[name] = first;
                }
            }
            e.offset = fitq_tell(f);
            // not cut off
            ok = ok && e.n > 0 && e.n < (1 << 24) && e.offset + e.bytes() <= size && fitq_seek(f, e.offset + e.bytes());
            inputs[first] = e;
        }
        fclose(f);
        return ok;
    }
    int n_layer() const {
        int res = 0;
        for (const auto & [name, input] : input_of) {
            int il = 0;
            if (sscanf(name.c_str(), "blk.%d.", &il) == 1) {
                res = std::max(res, il + 1);
            }
        }
        return res;
    }
    bool read(const std::string & name, fitq_input & input) const {
        const entry & e = inputs.at(name);
        FILE * f = ggml_fopen(path.c_str(), "rb");
        if (!f) {
            return false;
        }
        input.name     = name;
        input.n        = e.n;
        input.n_tokens = e.n_tokens;
        input.sum.resize(e.n*(e.n + 1)/2);
        const bool ok = fitq_seek(f, e.offset) && fread(input.sum.data(), sizeof(float), input.sum.size(), f) == input.sum.size();
        fclose(f);
        return ok;
    }
};

static bool collect(llama_context * ctx, fitq_moments & moments, const common_params & params, const fitq_options & opt, const std::string & path) {
    text_list texts;
    text_list probe;
    find_texts(ctx, params, opt, texts, probe);
    moments.find();
    if (texts.empty() || !read_text(ctx, opt, { texts[0].begin(), texts[0].begin() + std::min<size_t>(texts[0].size(), 256) })) {
        return false;
    }
    int64_t n_weights = 0;
    int64_t n_values  = 0;
    for (const auto & m : moments.matrices) {
        n_weights += ggml_nelements(m.tensor);
    }
    for (const auto & i : moments.inputs) {
        n_values += i.n*(i.n + 1)/2;
    }
    printf("%zu matrices with %.0f M weights, %zu inputs, %.0f MiB of moments, %zu texts with %zu tokens\n", moments.matrices.size(), n_weights/1e6,
        moments.inputs.size(), n_values*4/1048576.0, texts.size(), n_tokens(texts));
    fflush(stdout);

    const std::string part = path + ".part";
    FILE * f = ggml_fopen(part.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", part.c_str());
        return false;
    }
    const uint32_t head[2] = { moments_file::magic, (uint32_t) moments.inputs.size() };
    bool ok = fwrite(head, sizeof(head), 1, f) == 1;
    // as many inputs at a time as fit into 2 GiB
    for (size_t next = 0; ok && next < moments.inputs.size(); ) {
        std::vector<int> which;
        int64_t size = 0;
        while (next < moments.inputs.size() && (which.empty() || size + moments.inputs[next].n*moments.inputs[next].n*2 <= (int64_t) 2 << 30)) {
            size += moments.inputs[next].n*moments.inputs[next].n*2;
            which.push_back((int) next++);
        }
        moments.collect(which);
        const double t0 = seconds();
        for (const auto & text : texts) {
            if (!read_text(ctx, opt, text)) {
                fclose(f);
                return false;
            }
        }
        printf("  %zu inputs in %.1f s\n", which.size(), seconds() - t0);
        fflush(stdout);
        for (int i : which) {
            fitq_input & input = moments.inputs[i];
            std::vector<std::string> names = { input.name };
            for (const auto & m : moments.matrices) {
                if (m.input == i && m.name != input.name) {
                    names.push_back(m.name);
                }
            }
            const int32_t n_names = (int32_t) names.size();
            ok = ok && fwrite(&input.n, 8, 1, f) == 1 && fwrite(&input.n_tokens, 8, 1, f) == 1 && fwrite(&n_names, 4, 1, f) == 1;
            for (const auto & s : names) {
                char name[128] = {};
                strncpy(name, s.c_str(), sizeof(name) - 1);
                ok = ok && fwrite(name, sizeof(name), 1, f) == 1;
            }
            ok = ok && fwrite(input.sum.data(), sizeof(float), input.sum.size(), f) == input.sum.size();
            input.sum.clear();
            input.sum.shrink_to_fit();
        }
    }
    moments.stop();
    ok = fclose(f) == 0 && ok;
    if (ok) {
        std::filesystem::rename(part, path);
    }
    return ok;
}

static ggml_backend_dev_t find_device(const common_params & params) {
    ggml_backend_dev_t dev = params.devices.empty() ? nullptr : params.devices[0]; // -dev
    dev = dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

// for the search
static ggml_backend_ptr open_device(const common_params & params) {
    ggml_backend_dev_t dev = find_device(params);
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && !fitq_can_encode(dev)) {
        printf("%s cannot search in this build, the CPU does it\n", ggml_backend_dev_name(dev));
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        printf("on the CPU, the search takes days for a large model\n");
        fflush(stdout);
    }
    return ggml_backend_ptr(fitq_open(dev));
}

struct choice {
    int code = 0;
};
using choices = std::map<std::string, choice>; // by matrix

// matrices with the same input, one input after the other
static std::vector<std::pair<std::string, std::vector<std::string>>> by_input(const moments_file & file, const choices & plan) {
    std::map<std::string, std::vector<std::string>> groups;
    for (const auto & [name, input] : file.input_of) {
        if (plan.count(name)) {
            groups[input].push_back(name);
        }
    }
    return { groups.begin(), groups.end() };
}

static std::string scale_name(const std::string & name) {
    return name.substr(0, name.rfind(".weight")) + ".scale";
}

static bool write_padded(FILE * f, const void * data, size_t size) {
    static const char zeros[GGUF_DEFAULT_ALIGNMENT] = {};
    const size_t pad = GGML_PAD(size, GGUF_DEFAULT_ALIGNMENT) - size;
    return fwrite(data, 1, size, f) == size && fwrite(zeros, 1, pad, f) == pad;
}

// A pass needs two more launches for mixed inputs. They have to
// save the time for so many bytes, or a bit per weight: a few
// matrices are far off without
static constexpr double MIX_BYTES = 3 << 20;
static constexpr double MIX_BITS  = 1.0;

// how many bytes less give the same error with mixed inputs, for
// all matrices of one input: a bit less is 4 times the error
struct mix_gain {
    double bytes = 0.0;
    double bits  = 0.0; // per weight
};
static mix_gain mixed_saves(const fitq_source & source, const fitq_factor & factor, const choices & plan, const std::vector<std::string> & names) {
    const std::vector<float> cost = fitq_mixed_cost(factor);
    mix_gain res;
    double n_weights = 0.0;
    std::vector<float> w;
    for (const auto & name : names) {
        if (cost.empty() || !source.read_sample(name, 1024, w)) {
            continue;
        }
        const int64_t n_rows = (int64_t) w.size()/factor.n;
        const double  before = fitq_expected_error(w.data(), n_rows, factor.cost, plan.at(name).code);
        fitq_mix(w.data(), n_rows, fitq_signs(factor.n));
        const double  after  = fitq_expected_error(w.data(), n_rows, cost, plan.at(name).code);
        if (before > 0.0 && after > 0.0) {
            const double n = (double) ggml_nelements(source.find(name));
            res.bytes += n/8.0*std::log(before/after)/std::log(4.0);
            n_weights += n;
        }
    }
    res.bits = n_weights > 0.0 ? 8.0*res.bytes/n_weights : 0.0;
    return res;
}
static bool worth_mixing(const fitq_options & opt, const mix_gain & saved) {
    return opt.mix == "on" ? saved.bytes > 0.0 : opt.mix == "auto" && (saved.bytes > MIX_BYTES || saved.bits > MIX_BITS);
}

static bool starts_with(const std::string & path, const std::vector<uint8_t> & head) {
    std::vector<uint8_t> data(head.size());
    FILE * f = ggml_fopen(path.c_str(), "rb");
    const bool ok = f && fread(data.data(), 1, data.size(), f) == data.size() && data == head;
    if (f) {
        fclose(f);
    }
    return ok;
}

// earlier files, whose matrices can be taken over
struct reused {
    std::vector<std::unique_ptr<fitq_source>> files;
    std::vector<std::map<std::string, float>> errors;
    std::vector<std::set<std::string>>        mixed;

    // "" or what is wrong
    std::string open(const std::vector<std::string> & paths, const fitq_source & model) {
        const uint64_t id = model.id();
        for (const auto & path : paths) {
            auto s = std::make_unique<fitq_source>();
            std::map<std::string, float> e;
            if (!s->open(path) || !s->errors(e)) {
                return path + " is not a file of llama-fitq";
            }
            if (s->text("general.architecture") != model.text("general.architecture") || s->text("general.name") != model.text("general.name") ||
                    (s->has("fitq.model") && s->number("fitq.model") != id)) {
                return path + " was made for another model";
            }
            mixed.push_back(s->mixed());
            errors.push_back(std::move(e));
            files.push_back(std::move(s));
        }
        return "";
    }
    // the file that has this matrix with this code, or -1
    int find(const ggml_tensor * matrix, int code) const {
        for (size_t i = 0; i < files.size(); i++) {
            const ggml_tensor * t = files[i]->find(matrix->name);
            const auto e = errors[i].find(matrix->name);
            // an unfinished file has 0 for what is still missing
            if (t && t->type == GGML_TYPE_FQ0P5 + code && ggml_are_same_shape(t, matrix) && e != errors[i].end() && e->second > 0.0f) {
                return (int) i;
            }
        }
        return -1;
    }
};

// What is wrong with the place for the new file, or "". It must
// not replace anything else, like the model itself
static std::string check_output(const std::string & path, const std::vector<std::string> & reuse) {
    const std::string part = path + ".part";
    std::error_code ec;
    if (std::filesystem::exists(path, ec) && (!std::filesystem::is_regular_file(path, ec) || std::filesystem::file_size(path, ec) > 0)) {
        fitq_source old;
        if (!old.open(path) || !old.has("fitq.version")) {
            return path + " exists, and llama-fitq did not make it";
        }
    }
    if (std::filesystem::exists(part, ec)) {
        // it can be cut in its first bytes, but not another model
        fitq_source old;
        if (!std::filesystem::is_regular_file(part, ec) || (old.open(part) && !old.has("fitq.version"))) {
            return part + " exists, and llama-fitq did not make it";
        }
        for (const auto & r : reuse) {
            if (std::filesystem::equivalent(r, part, ec)) {
                return "the run goes on with " + part + " by itself, without --fitq-reuse";
            }
        }
    }
    FILE * f = ggml_fopen(part.c_str(), "ab");
    if (!f) {
        return "cannot write " + path;
    }
    fclose(f);
    if (std::filesystem::file_size(part, ec) == 0) {
        std::filesystem::remove(part, ec);
    }
    return "";
}

// encodes the matrices of a plan, writes them with their scales.
// from: what the moments were made from
static bool write_file(ggml_backend_t backend, const moments_file & file, const fitq_source & source, const fitq_options & opt, const reused & done, const choices & plan,
        uint64_t from, const std::string & path) {
    from = fitq_hash(&opt.n_keep,  sizeof(opt.n_keep),  from);
    from = fitq_hash(&opt.damping, sizeof(opt.damping), from);
    from = fitq_hash(opt.mix.data(), opt.mix.size(),    from);
    for (const auto & [name, c] : plan) {
        from = fitq_hash(name.data(), name.size(), from);
        from = fitq_hash(&c.code, sizeof(c.code),  from);
    }
    const uint64_t id = source.id();
    const auto groups = by_input(file, plan);
    ggml_init_params ip = { 2*plan.size()*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    std::vector<ggml_tensor *> tensors;
    size_t n_bytes = 0;
    for (const auto & [input, names] : groups) {
        for (const auto & name : names) {
            const ggml_tensor * t = source.find(name);
            if (!t) {
                fprintf(stderr, "%s is not in the model file\n", name.c_str());
                return false;
            }
            tensors.push_back(ggml_new_tensor_2d(ctx.get(), (ggml_type) (GGML_TYPE_FQ0P5 + plan.at(name).code), t->ne[0], t->ne[1]));
            ggml_set_name(tensors.back(), name.c_str());
            tensors.push_back(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, t->ne[1]));
            ggml_set_name(tensors.back(), scale_name(name).c_str());
            n_bytes += ggml_nbytes(tensors[tensors.size() - 2]) + ggml_nbytes(tensors.back());
        }
    }

    // the start of the file: written again after each matrix, with
    // the same size. It tells what is done
    std::vector<float>       errors(plan.size()); // of the products, relative
    std::vector<std::string> mixed;               // matrices with mixed inputs
    const auto start = [&](size_t n_pad) {
        gguf_context_ptr gguf(gguf_init_empty());
        for (const char * key : { "general.architecture", "general.name" }) {
            const std::string val = source.text(key);
            if (!val.empty()) {
                gguf_set_val_str(gguf.get(), key, val.c_str());
            }
        }
        gguf_set_val_u32 (gguf.get(), "fitq.version", 1);
        gguf_set_val_u64 (gguf.get(), "fitq.made_from", from);
        gguf_set_val_u64 (gguf.get(), "fitq.model", id);
        gguf_set_arr_data(gguf.get(), "fitq.errors", GGUF_TYPE_FLOAT32, errors.data(), errors.size());
        gguf_set_val_str (gguf.get(), "fitq.padding", std::string(n_pad, ' ').c_str());
        if (!mixed.empty()) {
            std::set<int64_t>         sizes;
            std::vector<int32_t>      widths;
            std::vector<int32_t>      values;
            std::vector<const char *> names;
            for (const auto & name : mixed) {
                names.push_back(name.c_str());
                sizes.insert(source.find(name)->ne[0]);
            }
            for (int64_t n : sizes) {
                const std::vector<float> s = fitq_signs(n);
                widths.push_back((int32_t) n);
                values.insert(values.end(), s.begin(), s.end());
            }
            gguf_set_val_u32 (gguf.get(), "prism.hadamard.version", 1);
            gguf_set_val_u32 (gguf.get(), "prism.hadamard.block_size", FITQ_BLOCK);
            gguf_set_val_str (gguf.get(), "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
            gguf_set_val_str (gguf.get(), "prism.hadamard.axis", "input-last-dimension");
            gguf_set_val_str (gguf.get(), "prism.hadamard.sign_mode", "explicit");
            gguf_set_arr_data(gguf.get(), "prism.hadamard.sign_widths", GGUF_TYPE_INT32, widths.data(), widths.size());
            gguf_set_arr_data(gguf.get(), "prism.hadamard.sign_values", GGUF_TYPE_INT32, values.data(), values.size());
            gguf_set_arr_str (gguf.get(), "prism.hadamard.weight_names", names.data(), names.size());
        }
        for (ggml_tensor * t : tensors) {
            gguf_add_tensor(gguf.get(), t);
        }
        std::vector<uint8_t> meta(gguf_get_meta_size(gguf.get()));
        gguf_get_meta_data(gguf.get(), meta.data());
        return meta;
    };
    for (const auto & [name, c] : plan) {
        if (source.find(name)->ne[0]%FITQ_BLOCK == 0) {
            mixed.push_back(name);
        }
    }
    const size_t n_start = start(0).size();
    const auto   padded  = [&] { return start(n_start - start(0).size()); };
    mixed.clear();
    printf("%zu matrices, %.0f MiB\n", plan.size(), n_bytes/1048576.0);
    size_t n_reused = 0;
    for (size_t i = 0; i < tensors.size(); i += 2) {
        n_reused += done.find(source.find(tensors[i]->name), plan.at(tensors[i]->name).code) >= 0;
    }
    if (n_reused > 0) {
        printf("%zu of them come from --fitq-reuse\n", n_reused);
    }

    // where each matrix with its scales ends
    std::vector<size_t> ends;
    for (size_t i = 0, end = n_start; i < tensors.size(); i += 2) {
        end += GGML_PAD(ggml_nbytes(tensors[i]), GGUF_DEFAULT_ALIGNMENT) + GGML_PAD(ggml_nbytes(tensors[i + 1]), GGUF_DEFAULT_ALIGNMENT);
        ends.push_back(end);
    }
    // an interrupted run goes on, if the start of its file is ours
    const std::string part = path + ".part";
    size_t n_before = 0;
    if (std::filesystem::exists(part)) {
        fitq_source old;
        std::map<std::string, float> old_errors;
        std::set<std::string>        old_mixed;
        if (old.open(part) && old.errors(old_errors)) {
            old_mixed = old.mixed();
        }
        const auto take = [&](size_t n) { // the first n matrices
            mixed.clear();
            for (size_t i = 0; i < errors.size(); i++) {
                const std::string name = tensors[2*i]->name;
                errors[i] = i < n ? old_errors[name] : 0.0f;
                if (i < n && old_mixed.count(name)) {
                    mixed.push_back(name);
                }
            }
        };
        take(errors.size());
        if (starts_with(part, padded())) {
            const size_t size = std::filesystem::file_size(part);
            while (n_before < errors.size() && errors[n_before] > 0.0f && ends[n_before] <= size) {
                n_before++;
            }
        }
        take(n_before);
    }
    FILE * f = ggml_fopen(part.c_str(), n_before > 0 ? "r+b" : "wb");
    const auto write_start = [&](size_t end) {
        const std::vector<uint8_t> head = padded();
        return f && head.size() == n_start && fflush(f) == 0 && fitq_seek(f, 0) && fwrite(head.data(), 1, head.size(), f) == head.size() &&
            fflush(f) == 0 && fitq_seek(f, (int64_t) end);
    };
    if (!write_start(n_before > 0 ? ends[n_before - 1] : n_start)) {
        fprintf(stderr, "cannot write %s\n", part.c_str());
        return false;
    }
    if (n_before > 0) {
        printf("goes on after %zu of them\n", n_before);
    }
    const double t0 = seconds();
    double n_done = 0.0;
    size_t i_done = 0;
    bool   ok     = true;
    for (const auto & [input_name, names] : groups) {
        fitq_input  input;
        fitq_factor factor;
        const std::vector<float> * sign = nullptr;
        std::vector<float>         signs;
        for (const auto & name : names) {
            const ggml_fitq_code & c = ggml_fitq_codes[plan.at(name).code];
            if (i_done < n_before) {
                i_done++;
                continue;
            }
            if (const int r = done.find(source.find(name), plan.at(name).code); ok && r >= 0) {
                std::vector<uint8_t> words;
                std::vector<uint8_t> scale;
                ok = done.files[r]->read_raw(name, words) && done.files[r]->read_raw(scale_name(name), scale) &&
                    write_padded(f, words.data(), words.size()) && write_padded(f, scale.data(), scale.size());
                if (done.mixed[r].count(name)) {
                    mixed.push_back(name);
                }
                errors[i_done] = done.errors[r].at(name);
                ok = ok && write_start(ends[i_done++]);
                continue;
            }
            if (ok && factor.n == 0) {
                ok = file.read(input_name, input);
                if (!ok) {
                    break;
                }
                factor = fitq_make_factor(input, opt.damping);
                const mix_gain saved = mixed_saves(source, factor, plan, names);
                if (worth_mixing(opt, saved)) {
                    signs  = fitq_signs(input.n);
                    sign   = &signs;
                    factor = fitq_make_factor(input, opt.damping, signs);
                    printf("%-34s mixed inputs are worth %.2f bits per weight, %.1f MiB\n", input_name.c_str(), saved.bits, saved.bytes/1048576.0);
                }
            }
            std::vector<float> w;
            fitq_encoded       res;
            fitq_encode_params p;
            p.code   = plan.at(name).code;
            p.n_keep = opt.n_keep;
            p.pause  = opt.pause;
            ok = ok && source.read(name, w);
            const int64_t n_rows = (int64_t) w.size()/std::max<int64_t>(1, factor.n);
            if (ok && sign) {
                fitq_mix(w.data(), n_rows, *sign);
                mixed.push_back(name);
            }
            ok = ok && fitq_encode(backend, factor, w.data(), n_rows, p, res) &&
                write_padded(f, res.words.data(), res.words.size()*sizeof(uint32_t)) && write_padded(f, res.scale.data(), res.scale.size()*sizeof(float));
            if (!ok) {
                fprintf(stderr, "%s could not be written\n", name.c_str());
                break;
            }
            n_done += (double) w.size();
            // never 0, that means it is not done
            errors[i_done] = std::max(FLT_MIN, (float) (res.energy > 0.0 ? res.error/res.energy : 0.0));
            ok = write_start(ends[i_done]);
            printf("%-34s %-7s%s error %.6f  (%.0f M weights in %.0f s)\n", name.c_str(), c.name, sign ? " mixed" : "      ", errors[i_done], n_done/1e6, seconds() - t0);
            i_done++;
            fflush(stdout);
        }
        if (!ok) {
            break;
        }
    }
    ok = fclose(f) == 0 && ok;
    if (ok) {
        std::filesystem::rename(part, path);
    }
    return ok;
}

// The errors to measure with, about those of 2.4 bits. The
// effect of smaller ones is lost in what any change does, by
// rounding. That part comes from errors a hundred times smaller
static constexpr double PROBE_ERROR = 0.045;

// what the errors of a group of matrices do to the model
struct effect {
    double kl    = 0.0; // KL divergence, without that of any change
    double error = 0.0; // relative errors of the products, their sum
};
struct effects {
    std::map<std::string, effect> groups;
    // the relative error to expect, by matrix [code]
    std::map<std::string, std::vector<double>> errors;
};

// a matrix with its factor, for random errors
struct probe {
    fitq_factor         factor;
    std::vector<float>  signs;       // of mixed inputs, else empty
    std::vector<double> errors;      // see effects
    double              error = 0.0; // relative, with PROBE_ERROR
};

static bool make_probe(ggml_backend_t cpu, const moments_file & file, const fitq_source & source, const fitq_options & opt, const std::string & name, probe & res) {
    const std::string & from = file.input_of.at(name);
    fitq_input input;
    if (!file.read(from, input)) {
        return false;
    }
    choices plan;
    std::vector<std::string> names;
    for (const auto & [other, i] : file.input_of) {
        if (i == from) {
            plan[other].code = near_code(opt);
            names.push_back(other);
        }
    }
    res.factor = fitq_make_factor(input, opt.damping);
    res.signs.clear();
    if (worth_mixing(opt, mixed_saves(source, res.factor, plan, names))) {
        res.signs  = fitq_signs(input.n);
        res.factor = fitq_make_factor(input, opt.damping, res.signs);
    }
    std::vector<float> w;
    if (!source.read_sample(name, 512, w)) {
        return false;
    }
    const int64_t n_rows = (int64_t) w.size()/res.factor.n;
    if (!res.signs.empty()) {
        fitq_mix(w.data(), n_rows, res.signs);
    }
    std::vector<float> q = w;
    fitq_add_errors(res.factor, q.data(), n_rows, PROBE_ERROR, 1);
    if (!fitq_product_error(cpu, res.factor, w.data(), q.data(), n_rows, res.error)) {
        return false;
    }
    // of all rows without the few that a code cannot reach
    double size = 0.0;
    for (float x : w) {
        size += (double) x*x/res.factor.n;
    }
    size *= PROBE_ERROR*std::accumulate(res.factor.cost.begin(), res.factor.cost.end(), 0.0);
    res.errors.clear();
    for (int c = 0; c < GGML_FITQ_N_CODES; c++) {
        res.errors.push_back(size > 0.0 ? res.error*fitq_expected_error(w.data(), n_rows, res.factor.cost, c)/size : 0.0);
    }
    return true;
}

// a matrix of the loaded model with random errors
static bool set_weights(ggml_tensor * t, const fitq_source & source, const probe & p, double error) {
    const int64_t n      = t->ne[0];
    const int64_t n_step = std::max<int64_t>(64, ((int64_t) 1 << 26)/n/64*64);
    const uint32_t seed  = (uint32_t) fitq_hash(t->name, strlen(t->name));
    std::vector<float>   w;
    std::vector<uint8_t> raw;
    ggml_quantize_init(t->type);
    for (int64_t r = 0; r < t->ne[1]; r += n_step) {
        const int64_t n_rows = std::min(n_step, t->ne[1] - r);
        if (!source.read_rows(t->name, r, n_rows, w)) {
            return false;
        }
        if (!p.signs.empty()) {
            fitq_mix(w.data(), n_rows, p.signs);
        }
        fitq_add_errors(p.factor, w.data(), n_rows, error, seed + (uint32_t) r);
        if (!p.signs.empty()) {
            fitq_unmix(w.data(), n_rows, p.signs);
        }
        raw.resize(n_rows*ggml_row_size(t->type, n));
        fitq_parallel(n_rows, [&](int64_t a, int64_t b) {
            ggml_quantize_chunk(t->type, w.data(), raw.data(), a*n, b - a, n, nullptr);
        });
        ggml_backend_tensor_set(t, raw.data(), r*t->nb[1], raw.size());
    }
    return true;
}

static text_list probe_texts(llama_context * ctx, const common_params & params, const fitq_options & opt) {
    text_list moments;
    text_list probe;
    find_texts(ctx, params, opt, moments, probe);
    return probe;
}

// matrices of one kind in neighbouring layers
static std::string group_of(const std::string & name, int n_layer, int n_bands) {
    int il = 0;
    if (sscanf(name.c_str(), "blk.%d.", &il) != 1) {
        return name;
    }
    const std::string kind = name.substr(name.find('.', 4) + 1);
    char band[16];
    snprintf(band, sizeof(band), "%02d ", il*n_bands/std::max(1, n_layer));
    return band + kind;
}

static bool save_effects(const std::string & path, const effects & found) {
    const std::string fresh = path + ".new";
    FILE * f = ggml_fopen(fresh.c_str(), "wb");
    if (!f) {
        return false;
    }
    for (const auto & [group, e] : found.groups) {
        fprintf(f, "group %.9g %.9g %s\n", e.kl, e.error, group.c_str());
    }
    for (const auto & [name, errors] : found.errors) {
        fprintf(f, "errors %s", name.c_str());
        for (double e : errors) {
            fprintf(f, " %.6g", e);
        }
        fprintf(f, "\n");
    }
    if (fclose(f) != 0) {
        return false;
    }
    std::filesystem::rename(fresh, path);
    return true;
}

static bool load_effects(const std::string & path, effects & found) {
    found = {};
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string what;
        is >> what;
        if (what == "group") {
            effect e;
            std::string name;
            is >> e.kl >> e.error >> std::ws;
            std::getline(is, name);
            found.groups[name] = e;
        } else if (what == "errors") {
            std::string name;
            is >> name;
            auto & errors = found.errors[name];
            for (double x; is >> x; ) {
                errors.push_back(x);
            }
            if (errors.size() != GGML_FITQ_N_CODES) {
                return false;
            }
        }
    }
    return !found.groups.empty() && !found.errors.empty();
}

// part: a file with what is done, for interrupted runs
static bool find_effects(llama_context * ctx, fitq_measure & measure, const moments_file & file, const fitq_source & source, const fitq_options & opt,
        const std::string & part, effects & res) {
    if (!load_effects(part, res)) {
        res = {};
    }
    const llama_model * model   = llama_get_model(ctx);
    const int           n_layer = file.n_layer();
    std::map<std::string, std::vector<std::string>> groups;
    for (const auto & [name, input] : file.input_of) {
        groups[group_of(name, n_layer, opt.n_bands)].push_back(name);
    }
    fitq_distance d;
    if (!measure.reference() || !measure.compare(d)) {
        return false;
    }
    printf("%zu groups, %zu positions, twice the same: %.6f\n", groups.size(), measure.n_positions(), d.kl);
    if (!res.groups.empty()) {
        printf("goes on after %zu of them\n", res.groups.size());
    }
    ggml_backend_ptr cpu(fitq_open(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)));
    const double t0 = seconds();
    std::string band;       // the layers of the last group
    double      any  = 0.0; // what any change does there
    for (const auto & entry : groups) {
        const std::string &              group = entry.first;
        const std::vector<std::string> & names = entry.second;
        if (res.groups.count(group)) {
            continue;
        }
        std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> saved;
        for (const auto & name : names) {
            for (ggml_tensor * t : llama_quant_get_tensors(model, name.c_str())) {
                if (strcmp(ggml_backend_buffer_name(t->buffer), "CPU_Mapped") == 0) {
                    fprintf(stderr, "%s is mapped from the file and cannot change, please add --load-mode none\n", name.c_str());
                    return false;
                }
                saved.emplace_back(t, std::vector<uint8_t>(ggml_nbytes(t)));
                ggml_backend_tensor_get(t, saved.back().second.data(), 0, ggml_nbytes(t));
            }
        }
        double error = 0.0;
        const auto run = [&](double size) {
            error = 0.0;
            for (const auto & name : names) {
                probe p;
                if (!make_probe(cpu.get(), file, source, opt, name, p)) {
                    return false;
                }
                for (ggml_tensor * t : llama_quant_get_tensors(model, name.c_str())) {
                    if (!set_weights(t, source, p, size)) {
                        return false;
                    }
                }
                error += p.error;
                res.errors[name] = p.errors;
            }
            return measure.compare(d);
        };
        bool ok = true;
        const std::string layers = group.substr(0, group.find(' '));
        if (layers != band) {
            ok   = run(0.01*PROBE_ERROR);
            any  = d.kl;
            band = layers;
        }
        ok = ok && run(PROBE_ERROR);
        for (const auto & [t, raw] : saved) {
            ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
        }
        if (!ok) {
            return false;
        }
        res.groups[group] = { std::max(0.0, d.kl - any), error };
        printf("%-28s %2zu matrices, error %.5f: KL %.6f +- %.6f, any change %.6f, same word %.2f%%  (%.0f s)\n", group.c_str(), names.size(), error/names.size(),
            d.kl, d.error, any, 100.0*d.same, seconds() - t0);
        fflush(stdout);
        if (!save_effects(part, res)) {
            return false;
        }
    }
    return true;
}

// the least expected damage for a size
static bool choose_codes(const moments_file & file, const fitq_source & source, const fitq_options & opt, const effects & found, choices & plan) {
    const std::vector<int> codes = codes_of(opt);
    // no group is free of damage, its measurement can be too low
    double least = 0.0;
    for (const auto & [group, e] : found.groups) {
        least += 0.05*e.kl/found.groups.size();
    }
    const int n_layer = file.n_layer();
    std::vector<std::string>              names;
    std::vector<std::vector<fitq_option>> options;
    double n_weights = 0.0;
    for (const auto & [name, c] : plan) {
        const auto e      = found.groups.find(group_of(name, n_layer, opt.n_bands));
        const auto errors = found.errors.find(name);
        const ggml_tensor * t = source.find(name);
        if (e == found.groups.end() || errors == found.errors.end() || !t || !(e->second.error > 0.0)) {
            fprintf(stderr, "the effect of %s is not known, please delete %s/effects-*\n", name.c_str(), opt.work.c_str());
            return false;
        }
        const double damage = std::max(e->second.kl, least)/e->second.error;
        names.push_back(name);
        options.emplace_back();
        for (int code : codes) {
            options.back().push_back({ ggml_nelements(t)*ggml_fitq_codes[code].words/64, damage*errors->second.at(code) });
        }
        n_weights += (double) ggml_nelements(t);
    }
    const std::vector<int> best = fitq_allocate(options, (int64_t) (n_weights*opt.bits/8.0));
    if (best.empty()) {
        fprintf(stderr, "no choice of codes gives this size\n");
        return false;
    }
    std::map<std::string, double> used;
    double damage = 0.0;
    double same   = 0.0;
    double size   = 0.0;
    const size_t near = std::find(codes.begin(), codes.end(), near_code(opt)) - codes.begin();
    for (size_t i = 0; i < names.size(); i++) {
        plan[names[i]].code = codes[best[i]];
        damage += options[i][best[i]].damage;
        same   += near < codes.size() ? options[i][near].damage : 0.0;
        size   += (double) options[i][best[i]].cost;
        used[ggml_fitq_codes[codes[best[i]]].name] += (double) ggml_nelements(source.find(names[i]));
        printf("%-34s %s\n", names[i].c_str(), ggml_fitq_codes[codes[best[i]]].name);
    }
    printf("%.3f bits on average, expected KL %.6f, with %s for all %.6f\n", 8.0*size/n_weights, damage, ggml_fitq_codes[near_code(opt)].name, same);
    for (const auto & [code, n] : used) {
        printf("  %-7s %.0f M weights\n", code.c_str(), n/1e6);
    }
    return true;
}

static int run(int argc, char ** argv) {
    fitq_options opt;
    if (!parse(argc, argv, opt)) {
        return 1;
    }
    common_params params;
    params.out_file = "fitq.gguf";
    params.escape   = false;
    params.n_ctx    = 4096;
    params.io_engine.reveries = true;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_IMATRIX, usage)) {
        return 1;
    }
    std::filesystem::create_directories(opt.work);
    llama_backend_init();
    llama_numa_init(params.numa);
    params.warmup        = false;
    params.n_outputs_max = params.n_outputs_max_per_seq = params.n_batch/OUTPUT_STEP + 1;
    params.moe_cache_fit_keep.n_batch = true; // the outputs are for this size
    const auto fail = [](const std::string & text) {
        fprintf(stderr, "%s\n", text.c_str());
        return 1;
    };

    ggml_backend_dev_t dev = find_device(params);
    fitq_temperature   temperature(fitq_temperature::folder_of(dev), opt.hottest);
    if (temperature.known()) {
        printf("%s has %d degrees C, pauses from %d on\n", ggml_backend_dev_name(dev), temperature.read(), temperature.limit());
    } else if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        printf("cannot read the temperature of %s, please watch it: this is a heavy load\n", ggml_backend_dev_name(dev));
    }
    opt.pause = [&] { temperature.wait(); };

    const auto files = read_files(params);
    if (files.empty()) {
        return fail("-f FILE or --in-file FILE,FILE is missing: texts for the model");
    }
    fitq_source source;
    if (!source.open(params.model.path)) {
        return fail("cannot read " + params.model.path);
    }

    if (source.has("prism.hadamard.version")) {
        if (opt.mix == "on") {
            return fail("--fitq-mix on: the model has rotated weights of its own");
        }
        opt.mix = "off";
    }

    // what is wrong should not wait for the measurements
    const std::regex only(opt.only.empty() ? ".*" : opt.only);
    if (!source.any(only)) {
        return fail("--fitq-only: there is no such matrix");
    }
    reused done;
    const std::string wrong = done.open(opt.reuse, source);
    if (!wrong.empty()) {
        return fail("--fitq-reuse: " + wrong);
    }
    if (opt.stage.empty() || opt.stage == "write") {
        const std::string wrong_out = check_output(params.out_file, opt.reuse);
        if (!wrong_out.empty()) {
            return fail(wrong_out);
        }
    }

    // 1. the moments
    uint64_t from = source.id();
    for (const std::string & file : files) {
        from = fitq_hash(file.data(), file.size(), from);
        if (files.size() > 1) {
            // each one is a text of its own
            const uint64_t size = file.size();
            from = fitq_hash(&size, sizeof(size), from);
        }
    }
    from = fitq_hash(&opt.n_text,  sizeof(opt.n_text),  from);
    from = fitq_hash(&opt.n_probe, sizeof(opt.n_probe), from);
    const int32_t n_piece = params.n_ctx > 0 ? std::min(params.n_ctx, TEXT_PIECE) : TEXT_PIECE;
    from = fitq_hash(&n_piece, sizeof(n_piece), from);
    for (const auto & lora : params.lora_adapters) {
        from = fitq_hash(lora.path.data(), lora.path.size(), from);
        from = fitq_hash(&lora.scale, sizeof(lora.scale), from);
    }
    moments_file file;
    file.path = work_file(opt, "moments", from, "bin");
    if (!file.load()) {
        fitq_moments moments;
        moments.pause = opt.pause;
        common_params p = params;
        p.cb_eval           = fitq_moments::on_eval;
        p.cb_eval_user_data = &moments;
        // the products of the inputs need memory as well
        const size_t n = source.most_columns();
        for (size_t & margin : p.fit_params_target) {
            margin += n*(n + p.n_ubatch)*sizeof(float);
        }
        auto init = common_init_from_params(p);
        if (!init->context() || !collect(init->context(), moments, p, opt, file.path) || !file.load()) {
            return fail("cannot collect the moments");
        }
    }
    printf("%zu matrices, %zu inputs in %s\n", file.input_of.size(), file.inputs.size(), file.path.c_str());
    if (opt.stage == "collect") {
        return 0;
    }

    choices plan;
    for (const auto & [name, input] : file.input_of) {
        if (std::regex_search(name, only)) {
            plan[name] = { near_code(opt) };
        }
    }

    if (plan.empty()) {
        return fail(opt.only.empty() ? "no matrix of this model can have a FITQ type" : "--fitq-only: no such matrix can have a FITQ type");
    }

    if (opt.codes.size() != 1) {
        // 2. what errors of a group do
        from = fitq_hash(&opt.n_bands, sizeof(opt.n_bands), from);
        from = fitq_hash(&opt.damping, sizeof(opt.damping), from);
        from = fitq_hash(opt.mix.data(), opt.mix.size(), from);
        const std::string found_path = work_file(opt, "effects", from, "txt");
        effects found;
        if (!load_effects(found_path, found)) {
            common_params p = params;
            p.load_mode      = LLAMA_LOAD_MODE_NONE; // the weights change
            p.no_extra_bufts = true;
            auto init = common_init_from_params(p);
            llama_context * ctx = init->context();
            if (!ctx) {
                return fail("cannot load the model");
            }
            fitq_measure measure(ctx, probe_texts(ctx, params, opt), OUTPUT_STEP);
            measure.pause = opt.pause;
            if (!find_effects(ctx, measure, file, source, opt, found_path + ".part", found)) {
                return fail("cannot measure the effects");
            }
            std::filesystem::rename(found_path + ".part", found_path);
        }
        if (opt.stage == "probe") {
            return 0;
        }
        // 3. the bits of each matrix
        if (!choose_codes(file, source, opt, found, plan)) {
            return 1;
        }
        if (opt.stage == "choose") {
            return 0;
        }
    }
    // 4. the file
    if (!write_file(open_device(params).get(), file, source, opt, done, plan, from, params.out_file)) {
        return fail("cannot write " + params.out_file);
    }
    printf("wrote %s, with %.0f s of pauses\n", params.out_file.c_str(), temperature.paused());
    if (opt.stage == "write") {
        return 0;
    }

    // how far are the predictions from those of the model?
    std::unique_ptr<fitq_measure> measure;
    for (int i = 0; i < 2; i++) {
        common_params p = params;
        if (i == 1) {
            p.model.shards.push_back(params.out_file);
        }
        auto init = common_init_from_params(p);
        llama_context * ctx = init->context();
        if (!ctx) {
            return fail("cannot load the model");
        }
        if (i == 0) {
            measure = std::make_unique<fitq_measure>(ctx, probe_texts(ctx, params, opt), OUTPUT_STEP);
            measure->pause = opt.pause;
            if (!measure->reference()) {
                return fail("cannot read the text");
            }
            continue;
        }
        measure->use(ctx);
        fitq_distance d;
        if (!measure->compare(d)) {
            return fail("cannot read the text");
        }
        printf("%zu positions: KL %.6f +- %.6f, same best word %.2f%%\n", measure->n_positions(), d.kl, d.error, 100.0*d.same);
    }
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
