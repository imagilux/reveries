#include "io-engine.h"

#include "arg.h"
#include "common.h"
#include "fit.h"
#include "log.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "speculative.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#endif

static constexpr int64_t MiB = 1024ll*1024;
static constexpr int64_t GiB = 1024ll*MiB;

#define IO_INF(fmt, ...) LOG_INF("io-engine: " fmt "\n", __VA_ARGS__)
#define IO_WRN(fmt, ...) LOG_WRN("io-engine: " fmt "\n", __VA_ARGS__)
#define IO_ERR(fmt, ...) LOG_ERR("io-engine: " fmt "\n", __VA_ARGS__)


static std::string size_str(int64_t bytes) {
    return bytes >= 10*GiB || (bytes >= GiB && bytes % GiB == 0) ? string_format("%.1f GiB", (double) bytes/GiB) : string_format("%" PRId64 " MiB", bytes/MiB);
}

static std::string trim(const std::string & s) {
    const auto first = std::find_if_not(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
    const auto last  = std::find_if_not(s.rbegin(), s.rend(), [](unsigned char c) { return std::isspace(c); }).base();
    return first < last ? std::string(first, last) : "";
}

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

// 32G, 1.5GiB, 32768M or 32768 (MiB), -1 if it is not a size
static int64_t parse_size(const std::string & value) {
    size_t n = 0;
    double x = 0.0;
    try {
        x = std::stod(value, &n);
    } catch (const std::exception &) {
        return -1;
    }
    const std::string unit = lower(trim(value.substr(n)));
    const double scale =
        unit.empty() || unit == "m" || unit == "mb" || unit == "mib" ? (double) MiB :
        unit == "g" || unit == "gb" || unit == "gib"                 ? (double) GiB :
        unit == "t" || unit == "tb" || unit == "tib"                 ? (double) GiB*1024 : 0.0;
    const double bytes = x*scale;
    return bytes >= 1.0 && bytes < 1e18 ? (int64_t) bytes : -1;
}

struct io_option {
    const char * name;
    const char * values;
    const char * help;
    bool (*set)(common_params_io_engine & io, const std::string & value); // false if the value is not possible
    std::string (*get)(const common_params_io_engine & io);
};

static bool parse_switch(common_io_switch & res, const std::string & value) {
    const std::string v = lower(value);
    if (common_arg_utils::is_autoy(v)) {
        res = COMMON_IO_AUTO;
    } else if (common_arg_utils::is_truthy(v)) {
        res = COMMON_IO_ON;
    } else if (common_arg_utils::is_falsey(v)) {
        res = COMMON_IO_OFF;
    } else {
        return false;
    }
    return true;
}

static const char * switch_str(common_io_switch s) {
    return s == COMMON_IO_ON ? "on" : s == COMMON_IO_OFF ? "off" : "auto";
}

// longer copies bring little more, and dearer passes
static const int32_t IO_DRAFT_COPY = 11;

static const io_option io_options[] = {
    {
        "kv-paging", "auto|on|off",
        "the KV cache stays in RAM: the GPU keeps its index and loads only the entries that a token picks. for models with a trained index (sparse attention)",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.kv_paging, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.kv_paging)); },
    },
    {
        "kv-pool", "N",
        "entries per layer that stay on the GPU with kv-paging (default: 8192)",
        [](common_params_io_engine & io, const std::string & v) {
            char * end = nullptr;
            const unsigned long n = std::strtoul(v.c_str(), &end, 10);
            if (v.empty() || !std::isdigit((unsigned char) v[0]) || *end != '\0' || n > 65536) {
                return false;
            }
            io.kv_pool = (uint32_t) n;
            return true;
        },
        [](const common_params_io_engine & io) { return std::to_string(io.kv_pool); },
    },
    {
        "kv-ram", "auto|all|SIZE",
        "RAM for the entries of the KV cache with kv-paging, e.g. 4G. the others are in a file on the drive (kv-dir), long chats write slower. at least the entries of one step stay in RAM (what its tokens pick, and two batches): a smaller SIZE is raised to that with a warning. auto: all, or what fits if a given --ctx-size does not",
        [](common_params_io_engine & io, const std::string & v) {
            const std::string l = lower(v);
            const int64_t size = l == "auto" ? -1 : l == "all" ? 0 : parse_size(v);
            if (size < 0 && l != "auto") {
                return false;
            }
            io.kv_ram = size;
            return true;
        },
        [](const common_params_io_engine & io) {
            return io.kv_ram < 0 ? std::string("auto") : io.kv_ram == 0 ? std::string("all") : std::to_string(io.kv_ram/MiB) + "M";
        },
    },
    {
        "kv-dir", "PATH",
        "the folder of that file, on a drive (default: /var/tmp)",
        [](common_params_io_engine & io, const std::string & v) { io.kv_dir = v; return !v.empty(); },
        [](const common_params_io_engine & io) { return io.kv_dir; },
    },
    {
        "kv-heads", "off|FILE",
        "each attention head keeps only what it needs of a chat: K and V in fewer bits, or only its last tokens on the GPU, the older ones move to RAM. long chats take less GPU memory and time, but the answers change a little (default: off). "
        "What a head needs is measured while long prompts are read, FILE keeps it for the next start. Delete it to measure again",
        [](common_params_io_engine & io, const std::string & v) { io.kv_heads = lower(v) == "off" ? "" : v; return !v.empty(); },
        [](const common_params_io_engine & io) { return io.kv_heads.empty() ? std::string("off") : io.kv_heads; },
    },
    {
        "kv-heads-score", "N",
        "how close the outputs of all heads stay to those from everything, as a mean cosine (default: 0.9995). With a higher one the heads keep more",
        [](common_params_io_engine & io, const std::string & v) {
            char * end = nullptr;
            const double n = std::strtod(v.c_str(), &end);
            if (v.empty() || !std::isdigit((unsigned char) v[0]) || *end != '\0' || !(n > 0.0 && n <= 1.0)) {
                return false;
            }
            io.kv_heads_score = (float) n;
            return true;
        },
        [](const common_params_io_engine & io) { return string_format("%g", (double) io.kv_heads_score); },
    },
    {
        "hkv", "on|off",
        "for models that read the whole chat in each step (no sparse attention): the KV cache is in RAM in 8 bits, and the GPU has a copy with keys in 5 and values in 4 bits. while writing, each head finds the tokens that matter with "
        "the copy, and reads the most important ones again from RAM. prompts are read with 8 bits. long chats take less GPU memory and time, but the answers change a little (default: off)",
        [](common_params_io_engine & io, const std::string & v) {
            const std::string l = lower(v);
            io.hkv = l == "on";
            return l == "on" || l == "off";
        },
        [](const common_params_io_engine & io) { return std::string(io.hkv ? "on" : "off"); },
    },
    {
        "hkv-recall", "N",
        "a token with more than 1/N of the attention of a head is read from RAM (default: 1024). a higher N reads more of them: closer answers, but slower",
        [](common_params_io_engine & io, const std::string & v) {
            char * end = nullptr;
            const unsigned long n = std::strtoul(v.c_str(), &end, 10);
            if (v.empty() || !std::isdigit((unsigned char) v[0]) || *end != '\0' || n < 1 || n > 1024) {
                return false;
            }
            io.hkv_recall = (uint32_t) n;
            return true;
        },
        [](const common_params_io_engine & io) { return std::to_string(io.hkv_recall); },
    },
    {
        "prefetch-token", "auto|on|off|copy",
        "while writing, the missing experts are copied while the GPU computes the attention. for models that choose their experts before it. "
        "the GPU writes its choice to the RAM without ending its graph, copy: as before, with a copy between two graphs",
        [](common_params_io_engine & io, const std::string & v) {
            io.prefetch_copy = lower(v) == "copy";
            return parse_switch(io.prefetch_token, io.prefetch_copy ? "auto" : v);
        },
        [](const common_params_io_engine & io) { return std::string(io.prefetch_copy ? "copy" : switch_str(io.prefetch_token)); },
    },
    {
        "second-gpu", "auto|on|off",
        "a second, slower GPU keeps experts that the first one often misses, and computes them",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.second_gpu, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.second_gpu)); },
    },
    {
        "prefetch-prompt", "auto|on|off",
        "while reading a prompt, the experts of the next layer are copied while the GPU computes this one",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.prefetch_prompt, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.prefetch_prompt)); },
    },
    {
        "expert-ram", "auto|all|SIZE",
        "RAM for the experts, e.g. 32G. the others are read from the drive when they are needed. auto: all experts if they fit, else what is free",
        [](common_params_io_engine & io, const std::string & v) {
            const std::string l = lower(v);
            const int64_t size = l == "auto" ? -1 : l == "all" ? 0 : parse_size(v);
            if (size < 0 && l != "auto") {
                return false;
            }
            io.expert_ram = size;
            return true;
        },
        [](const common_params_io_engine & io) {
            return io.expert_ram < 0 ? std::string("auto") : io.expert_ram == 0 ? std::string("all") : std::to_string(io.expert_ram/MiB) + "M";
        },
    },
    {
        "ram-max", "auto|off|SIZE",
        "most RAM that the experts and the KV cache take together, e.g. 40G. sizes that are given (expert-ram, kv-ram, --fit off) stay below it, only a larger ram-max or off lets them cross. auto: the RAM that is free when the model loads, less 4 GiB for the system and what the rest of llama.cpp keeps there",
        [](common_params_io_engine & io, const std::string & v) {
            const std::string l = lower(v);
            const int64_t size = l == "auto" ? -1 : l == "off" ? 0 : parse_size(v);
            if (size <= 0 && l != "auto" && l != "off") {
                return false;
            }
            io.ram_max = size;
            return true;
        },
        [](const common_params_io_engine & io) {
            return io.ram_max < 0 ? std::string("auto") : io.ram_max == 0 ? std::string("off") : std::to_string(io.ram_max/MiB) + "M";
        },
    },
    {
        "fixed-weights", "file|auto|q8|q6|q5|FILE.gguf",
        "the weights that every token needs, on the GPU: with fewer bits than in the model file they take less memory and time, but the answers change a little. "
        "file: as they are (default). auto: fewer bits only if they do not fit otherwise. q8: for files with 16 bits. FILE.gguf: from a file that llama-fitq made for this model",
        [](common_params_io_engine & io, const std::string & v) {
            const std::string l = lower(v);
            if (l.size() > 5 && l.compare(l.size() - 5, 5, ".gguf") == 0) {
                io.fixed_file = v;
                io.fixed_bits = 0;
                return true;
            }
            io.fixed_file.clear();
            if (l != "file" && l != "auto" && l != "q8" && l != "q6" && l != "q5") {
                return false;
            }
            io.fixed_bits = l == "file" ? 0 : l == "auto" ? -1 : l[1] - '0';
            return true;
        },
        [](const common_params_io_engine & io) {
            return !io.fixed_file.empty() ? io.fixed_file : io.fixed_bits == 0 ? std::string("file") : io.fixed_bits < 0 ? std::string("auto") : "q" + std::to_string(io.fixed_bits);
        },
    },
    {
        "expert-heat", "FILE",
        "remembers the most used experts for the next start, if expert-ram does not hold all of them",
        [](common_params_io_engine & io, const std::string & v) { io.expert_heat = v; return !v.empty(); },
        [](const common_params_io_engine & io) { return io.expert_heat; },
    },
    {
        "cache-routing", "off|N%|auto:N%",
        "while writing, an expert in the GPU cache is chosen over others that score up to N% higher. faster with a small cache, but the answers change (default: off). auto:N%: the trial after loading may use up to N%, if that is clearly faster",
        [](common_params_io_engine & io, const std::string & v) {
            std::string l = lower(v);
            if (l == "off" || l == "0" || l == "0%") {
                io.cache_routing     = 0.0f;
                io.cache_routing_max = 0.0f;
                return true;
            }
            const bool may = l.rfind("auto:", 0) == 0;
            if (may) {
                l = l.substr(5);
            }
            char * end = nullptr;
            const double n = std::strtod(l.c_str(), &end);
            if (l.empty() || !std::isdigit((unsigned char) l[0]) || (*end != '\0' && strcmp(end, "%") != 0) || !(n > 0.0 && n <= 100.0)) {
                return false;
            }
            io.cache_routing     = may ? 0.0f : (float) (n/100.0);
            io.cache_routing_max = may ? (float) (n/100.0) : 0.0f;
            return true;
        },
        [](const common_params_io_engine & io) {
            return io.cache_routing_max > 0.0f ? string_format("auto:%g%%", 100.0*io.cache_routing_max) :
                io.cache_routing <= 0.0f ? std::string("off") : string_format("%g%%", 100.0*io.cache_routing);
        },
    },
    {
        "tune", "on|off",
        "tries the choices that can be switched for a few seconds after loading, and keeps the fastest (default: on). off: lookup=auto takes gpu on NVIDIA, else cpu",
        [](common_params_io_engine & io, const std::string & v) {
            common_io_switch s;
            if (!parse_switch(s, v) || s == COMMON_IO_AUTO) {
                return false;
            }
            io.tune = s == COMMON_IO_ON;
            return true;
        },
        [](const common_params_io_engine & io) { return std::string(io.tune ? "on" : "off"); },
    },
    {
        "lookup", "auto|cpu|gpu",
        "who finds the experts in the GPU cache. prefetch-token needs cpu. auto: the faster one (see tune)",
        [](common_params_io_engine & io, const std::string & v) {
            const std::string l = lower(v);
            if (l != "auto" && l != "cpu" && l != "gpu") {
                return false;
            }
            io.lookup_gpu = l == "auto" ? COMMON_IO_AUTO : l == "gpu" ? COMMON_IO_ON : COMMON_IO_OFF;
            return true;
        },
        [](const common_params_io_engine & io) {
            return std::string(io.lookup_gpu == COMMON_IO_AUTO || io.lookup_both ? "auto" : io.lookup_gpu == COMMON_IO_ON ? "gpu" : "cpu");
        },
    },
    {
        "gemv", "auto|on|off",
        "decode kernels tuned for the GPU (RDNA4), for passes of one and two tokens (the draft head checks two). auto: on where the GPU has them",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.gemv, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.gemv)); },
    },
    {
        "gemm", "auto|on|off",
        "prompt kernels tuned for the GPU (RDNA4), for products of F32 weights such as the routers of the experts and of weights with at most 8 rows, in batches of 9 tokens or more, for F16 and BF16 weights from 17 tokens on, and matrix cores for the scores that pick KV cells. They replace AMD's BLAS library, which loads its kernels on first use and at times gives wrong numbers with BF16 weights on this GPU. The last bits of the numbers change. auto: on where the GPU has them",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.gemm, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.gemm)); },
    },
    {
        "ram-lock", "auto|on|off",
        "lock the experts in pinned RAM, and after loading all buffers, so that the system does not swap or move them while the GPU reads them (a move stops the GPU). Saved chats are not locked. auto: on where the lock limit allows it (ulimit -l)",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.ram_lock, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.ram_lock)); },
    },
    {
        "cpu-share", "auto|on|off",
        "while writing, the CPU computes the experts that the GPU cache misses, instead of copying them over a slow link. Short prompts leave all their experts to the CPU, up to the number of tokens that a trial after loading finds (at most 512), longer ones copy them (prefetch-prompt). auto: on below 12 GB/s from RAM to the GPU, measured at the start (--moe-cache-cpu-share sets a share by hand)",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.cpu_share, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.cpu_share)); },
    },
    {
        "fuse", "auto|on|off",
        "fuse a product with its bias, and softplus with its multiplication, also in passes of two tokens (the draft head checks two), as llama.cpp does for one; "
        "and the soft clamp and squared ReLU of the experts into one pass, in prompts into the quantization of the next product. The numbers stay the same. auto: on",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.fuse, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.fuse)); },
    },
    {
        "replay", "auto|on|off",
        "record the kernels of a graph once and give them to the GPU as one buffer of commands (RDNA4), instead of one packet per kernel: a launch then costs about 0.3 us, not 2. "
        "The numbers stay the same. It needs Resizable BAR (BIOS setup): without it the engine says so and stops. auto: on where the GPU can do it",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.replay, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.replay)); },
    },
    {
        "short-list", "auto|on|off",
        "the list of candidates starts without the words that top-k or min-p remove, if no sampler before them changes the list. The chosen words stay the same. auto: on",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.short_list, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.short_list)); },
    },
    {
        "draft-vocab", "auto|on|off",
        "the draft head scores only the likely tokens: the first quarter of the vocabulary (at most 65536) and the last 8192 others of the chats, or all of them while the model "
        "often chooses another one. the model checks every draft, so the answers stay the same. auto: on from 65536 tokens",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.draft_vocab, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.draft_vocab)); },
    },
    {
        "draft-pass", "auto|on|off",
        "the draft head adds the tokens that the model has checked and makes the next draft in one pass, not in two. the drafts stay the same. auto: on where the draft head allows it",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.draft_pass, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.draft_pass)); },
    },
    {
        "draft-depth", "auto|on|off",
        "the draft head drafts only the tokens that are worth the time to check them, by its own probabilities and the times of this PC, up to --spec-draft-n-max. off: always that many. "
        "auto: on",
        [](common_params_io_engine & io, const std::string & v) { return parse_switch(io.draft_depth, v); },
        [](const common_params_io_engine & io) { return std::string(switch_str(io.draft_depth)); },
    },
    {
        "draft-copy", "auto|on|off|N",
        "a draft goes on with what followed the same words earlier in the chat, where that is worth the time, also without a draft head. N: at most so many tokens, up to 30. "
        "the model checks every draft, so the answers stay the same. auto: 11, fewer if taking tokens back needs much memory, "
        "off if several chats could no longer share the start of their prompts",
        [](common_params_io_engine & io, const std::string & v) {
            common_io_switch s;
            if (!v.empty() && v.size() <= 2 && std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; }) && std::stoi(v) <= 30) {
                io.draft_copy = std::stoi(v);
                return true;
            }
            if (!parse_switch(s, v)) {
                return false;
            }
            io.draft_copy = s == COMMON_IO_OFF ? 0 : s == COMMON_IO_ON ? IO_DRAFT_COPY : -1;
            return true;
        },
        [](const common_params_io_engine & io) { return io.draft_copy < 0 ? "auto" : io.draft_copy == 0 ? "off" : std::to_string(io.draft_copy); },
    },
};

common_params_io_engine common_io_engine_parse(const std::string & value) {
    std::vector<std::string> parts;
    {
        std::istringstream ss(value);
        std::string part;
        while (std::getline(ss, part, ',')) {
            parts.push_back(trim(part));
        }
    }

    common_params_io_engine res;
    const std::string engine = parts.empty() ? "" : lower(parts[0]);
    if (engine != "genesis" && engine != "reveries") {
        throw std::invalid_argument("unknown I/O engine '" + engine + "', it is genesis or reveries");
    }
    res.reveries = engine == "reveries";

    for (size_t i = 1; i < parts.size(); i++) {
        const std::string & part = parts[i];
        if (part.empty()) {
            continue;
        }
        if (!res.reveries) {
            res.warnings.push_back("genesis has no options, " + part + " is ignored");
            continue;
        }
        const size_t eq = part.find('=');
        std::string name = lower(trim(part.substr(0, eq)));
        std::replace(name.begin(), name.end(), '_', '-');
        const std::string val = eq == std::string::npos ? "on" : trim(part.substr(eq + 1));

        const auto * opt = std::find_if(std::begin(io_options), std::end(io_options), [&](const io_option & o) { return name == o.name; });
        if (opt == std::end(io_options)) {
            std::string names;
            for (const io_option & o : io_options) {
                names += (names.empty() ? "" : ", ") + std::string(o.name);
            }
            res.warnings.push_back("there is no option " + name + ", it is ignored. the options are " + names);
            continue;
        }
        const common_params_io_engine before = res;
        if (eq == std::string::npos && std::string(opt->values).find("|on|") == std::string::npos) {
            res.warnings.push_back(std::string(opt->name) + " needs a value (" + opt->values + "), it is ignored");
        } else if (!opt->set(res, val)) {
            res = before;
            res.warnings.push_back(std::string(opt->name) + "=" + val + " is not possible (" + opt->values + "), " +
                (opt->get(res).empty() ? "it is ignored" : opt->get(res) + " is used"));
        }
    }
    return res;
}

ggml_type common_io_engine_fixed_type(int32_t bits) {
    return bits == 8 ? GGML_TYPE_Q8_0 : bits == 6 ? GGML_TYPE_Q6_K : bits == 5 ? GGML_TYPE_Q5_K : GGML_TYPE_COUNT;
}

void common_io_engine_early(int argc, char ** argv) {
    const char * env = getenv("LLAMA_ARG_IO_ENGINE");
    std::string value = env ? env : "";
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--io-engine") == 0 || strcmp(argv[i], "--io_engine") == 0) {
            value = argv[i + 1];
        }
    }
    if (lower(trim(value)).rfind("reveries", 0) != 0) {
        return;
    }
#if !defined(_WIN32)
    // with more than 2, the copies can block the computing
    setenv("GPU_MAX_HW_QUEUES", "2", 0);
    // wait for the GPU without interrupts
    setenv("ROC_ACTIVE_WAIT_TIMEOUT", "3000", 0);
    // with more than 1, each graph build maps new memory
    setenv("DEBUG_HIP_FORCE_GRAPH_QUEUES", "1", 0);
    // else copies map saved chats, which Linux may move later
    setenv("GPU_PINNED_MIN_XFER_SIZE", "65536", 0);
#endif
}

std::string common_io_engine_str(const common_params_io_engine & io) {
    if (!io.reveries) {
        return "genesis";
    }
    const common_params_io_engine standard;
    std::string res = "reveries";
    for (const io_option & o : io_options) {
        if (o.get(io) != o.get(standard)) {
            res += "," + std::string(o.name) + "=" + o.get(io);
        }
    }
    return res;
}

// lines of at most 70 characters for the help
static std::string wrap(const std::string & text, size_t indent) {
    std::string res;
    std::string line;
    std::istringstream words(text);
    std::string word;
    while (words >> word) {
        if (!line.empty() && indent + line.size() + 1 + word.size() > 70) {
            res += std::string(indent, ' ') + line + "\n";
            line.clear();
        }
        line += (line.empty() ? "" : " ") + word;
    }
    return res + std::string(indent, ' ') + line + "\n";
}

std::string common_io_engine_help() {
    std::string res =
        wrap("who stores the experts of a MoE model and the KV cache, and moves them between the drive, the RAM and the GPU (default: genesis)", 0) + "\n" +
        wrap("genesis: llama.cpp as it is. it has no options", 0) + "\n" +
        wrap("reveries: looks at the GPU, the RAM and the model first, and chooses the sizes that you do not give (--ctx-size, --ubatch-size, --moe-cache-mib, "
             "--load-mode). the experts are in RAM, the most used ones on the GPU, and data is copied ahead of time. parts that the GPU or the model cannot do stay off, "
             "and sizes that do not fit are lowered (not with --fit off). the log has a warning for each of these, and a list of what runs", 0) + "\n" +
        "options of reveries, each after a comma:\n";
    for (const io_option & o : io_options) {
        res += "  " + std::string(o.name) + "=" + o.values + "\n" + wrap(o.help, 6);
    }
    return res +
        "\n"
        "examples:\n"
        "  --io-engine reveries\n"
        "  --io-engine reveries,kv-paging=off,expert-ram=32G";
}

llama_io_engine_params common_io_engine_to_llama(const common_params_io_engine & io) {
    if (!io.reveries) {
        return {};
    }
    llama_io_engine_params res = llama_io_engine_reveries_params();
    res.kv_paging       = io.kv_paging       != COMMON_IO_OFF;
    res.prefetch_token  = io.prefetch_token  != COMMON_IO_OFF;
    res.prefetch_copy   = io.prefetch_copy;
    res.prefetch_prompt = io.prefetch_prompt != COMMON_IO_OFF;
    res.lookup_device   = io.lookup_both ? 2 : io.lookup_gpu == COMMON_IO_ON ? 1 : 0;
    res.cache_routing   = io.cache_routing;
    res.prefetch_prompt_min = io.two_layers && !io.one_tensor ? res.prefetch_prompt_min : 0;
    res.prefetch_prompt_tensor = io.prefetch_prompt != COMMON_IO_OFF && io.one_tensor;
    res.kv_pool         = io.kv_pool;
    res.kv_ram          = (float) io.kv_share;
    res.kv_dir          = io.kv_dir.empty() ? nullptr : io.kv_dir.c_str();
    res.kv_heads        = io.kv_heads.empty() ? nullptr : io.kv_heads.c_str();
    res.kv_heads_score  = io.kv_heads_score;
    // the plan decides. Without one: the size given, or what is free
    res.kv_heads_ram    = io.kv_windows == 0 ? 0 : io.kv_windows > 0 ? INT64_MAX : io.ram_max > 0 ? io.ram_max : -1;
    res.kv_recall       = io.hkv ? io.hkv_recall : 0;
    res.kv_recall_ram   = res.kv_heads_ram;
    res.expert_ram      = (size_t) std::max<int64_t>(io.expert_ram, 0);
    res.expert_cached   = (size_t) std::max<int64_t>(io.expert_cached, 0);
    res.ram_max         = (size_t) std::max<int64_t>(io.ram_cap, 0);
    res.expert_heat     = io.expert_heat.empty() ? nullptr : io.expert_heat.c_str();
    res.gemv            = io.gemv != COMMON_IO_OFF;
    res.gemm            = io.gemm != COMMON_IO_OFF;
    res.ram_lock        = io.ram_lock == COMMON_IO_ON;
    res.fuse            = io.fuse != COMMON_IO_OFF;
    res.replay          = io.replay != COMMON_IO_OFF;
    res.cpu_batch       = io.cpu_batch;
    res.second_dev      = io.second_dev;
    res.second_size     = (size_t) io.second_size;
    return res;
}


namespace {

// RAM that stays free for the system and other programs
constexpr int64_t ram_reserve = 4*GiB;
// RAM for the prompts that the server keeps, at least
constexpr int64_t prompt_ram_min = 512*MiB;

struct io_planner {
    const common_io_wish    & wish;
    const common_io_pc      & pc;
    const common_io_model   & model;
    const common_io_measure & measure;
    const int32_t             fixed_bits;

    common_io_plan plan = {};

    common_io_need need = {};           // of the last sizes that were tried
    int64_t        cache_min = 256*MiB; // a cache smaller than this is not worth a larger batch
    int64_t        ram_cap_used = 0;    // the RAM limit that the experts were placed with

    // what a layer had left where it did not fit (slack)
    std::map<std::pair<uint32_t, bool>, int64_t> layer_room = {};
    int64_t saving       = 0;     // what one tensor at a time saves
    bool    saving_known = false;
    int     one_layer_ok = -1;    // not known yet

    // the same sizes are tried several times
    std::map<std::vector<int64_t>, std::pair<bool, common_io_need>> known = {};

    bool look(const common_io_sizes & s, common_io_need & n) {
        const auto [it, is_new] = known.try_emplace({ s.n_ctx, s.n_ubatch, s.cache, s.experts_ram, s.draft, s.fixed_bits, s.kv_paging, s.kv_windows, s.prefetch_token, s.prefetch_prompt, s.two_layers, s.one_tensor, s.lookup_gpu, std::llround(s.kv_share*1e6) });
        if (is_new) {
            it->second.first = measure(s, it->second.second);
            const auto & m = it->second.second;
            for (size_t i = 0; i < m.gpus.size() && i < pc.gpus.size(); i++) {
                LOG_DBG("io-engine: plan: ctx %u, ubatch %u, cache %" PRId64 ", draft %d, ahead %d%s: GPU %zu has %" PRId64 " MiB free, model %" PRId64 ", context %" PRId64 ", compute %" PRId64 " (lent %" PRId64 ")%s\n",
                    s.n_ctx, s.n_ubatch, s.cache/MiB, s.draft, s.prefetch_prompt, s.two_layers ? " (two layers)" : s.one_tensor ? " (one tensor)" : "", i, pc.gpus[i]/MiB,
                    m.gpus[i].model/MiB, m.gpus[i].context/MiB, m.gpus[i].compute/MiB, m.gpus[i].lent/MiB, it->second.first ? "" : ", failed");
            }
        }
        n = it->second.second;
        return it->second.first;
    }

    void warn(const std::string & text) {
        plan.warnings.push_back(text);
    }

    // what stays free: up to 640 MiB for buffers of the GPU
    // libraries, and memory for large products
    int64_t margin(const common_io_need & n, size_t i, bool given) const {
        const int64_t usual = pc.margins.empty() ? GiB : pc.margins[std::min(i, pc.margins.size() - 1)];
        const int64_t least = 640*MiB + n.gpus[i].work;
        return given ? std::max(usual - 384*MiB, least) : n.gpus[i].work > 0 ? std::max(usual, least) : usual;
    }

    // the largest cache with these needs
    int64_t room(const common_io_need & n, bool given) const {
        double  sum = 0.0;
        int64_t res = INT64_MAX;
        auto weight = [&](size_t i) { return (double) std::max<int64_t>(pc.gpus[i] - n.gpus[i].model - n.gpus[i].context, 1); };
        for (size_t i = 0; i < pc.gpus.size(); i++) {
            sum += weight(i);
        }
        for (size_t i = 0; i < pc.gpus.size(); i++) {
            const int64_t r = pc.gpus[i] - (n.gpus[i].total() - n.gpus[i].cache) - margin(n, i, given);
            if (r <= 0) {
                return r;
            }
            res = std::min(res, (int64_t) std::min((double) r*sum/weight(i), 1e18));
        }
        return res;
    }

    // same step: as fast as one layer, with larger batches
    static bool tensor_wins(const common_io_sizes & layer, const common_io_sizes & tensor) {
        return !layer.two_layers && tensor.n_ubatch > layer.n_ubatch;
    }

    int64_t gpu_total(const common_io_need & n) const {
        int64_t res = 0;
        for (const auto & g : n.gpus) {
            res += g.total();
        }
        return res;
    }

    std::string gpu_free_str() const {
        int64_t sum = 0;
        for (const int64_t f : pc.gpus) {
            sum += f;
        }
        return size_str(sum) + " of GPU memory are free";
    }

    common_io_plan idle(const std::string & why, bool reset = false, bool keep_cache = false) {
        plan.idle  = why;
        plan.reset = reset;
        plan.sizes.cache           = keep_cache ? wish.cache : 0;
        plan.sizes.kv_paging       = false;
        plan.sizes.prefetch_token  = false;
        plan.sizes.prefetch_prompt = false;
        plan.sizes.lookup_gpu      = false;
        plan.sizes.expert_ram      = 0;
        plan.sizes.fixed_bits      = 0;
        if (wish.cache > 0 && !keep_cache) {
            warn("--moe-cache-mib is not used: " + why);
        }
        const std::pair<common_io_switch, const char *> switches[] = {
            { wish.io.kv_paging, "kv-paging=on" }, { wish.io.prefetch_token, "prefetch-token=on" }, { wish.io.prefetch_prompt, "prefetch-prompt=on" }, { wish.io.lookup_gpu, "lookup=gpu" },
        };
        for (const auto & [s, name] : switches) {
            if (s == COMMON_IO_ON) {
                warn(std::string(name) + " is not used: " + why);
            }
        }
        if (wish.io.expert_ram > 0) {
            warn("expert-ram is not used: " + why);
        }
        if (wish.io.fixed_bits > 0) {
            warn("fixed-weights is not used: " + why);
        }
        return plan;
    }

    // the whole model on the GPUs
    bool fits_whole() {
        common_io_sizes s;
        s.kv_windows = plan.sizes.kv_windows;
        // llama.cpp lowers it later, but not with --fit off
        s.n_ctx    = wish.n_ctx    > 0 ? wish.n_ctx    : wish.no_lowering ? model.n_ctx_train : std::min<uint32_t>(model.n_ctx_train, 32768);
        s.n_ubatch = wish.n_ubatch > 0 ? wish.n_ubatch : 512;
        common_io_need n, all;
        if (!look(s, n)) {
            return false;
        }
        s.kv_windows = s.kv_windows && heads_fit(n);
        if (!look(s, all) || room(all, false) <= 0) {
            return false;
        }
        if (!heads_fit(n)) {
            plan.sizes.kv_windows = false;
            warn_heads(n);
        }
        plan.whole = true;
        return true;
    }

    // which parts can run with this model and these GPUs
    bool find_parts() {
        auto & s = plan.sizes;
        const auto & io = wish.io;
        s.experts_ram     = true;
        s.cache           = cache_min;
        s.n_ctx           = std::min<uint32_t>(wish.n_ctx > 0 ? wish.n_ctx : model.n_ctx_train, 8192);
        s.n_ubatch        = std::min<uint32_t>(wish.n_ubatch > 0 ? wish.n_ubatch : 2048, s.n_ctx);
        s.kv_paging       = io.kv_paging       != COMMON_IO_OFF;
        const bool try_ahead = pc.two_queues || io.prefetch_prompt == COMMON_IO_ON;
        const bool try_token = pc.two_queues || io.prefetch_token  == COMMON_IO_ON;
        s.prefetch_prompt = io.prefetch_prompt != COMMON_IO_OFF && try_ahead;
        s.two_layers      = s.prefetch_prompt;
        // with tune, both lookups exist and the trial picks one
        const bool both   = io.tune && io.lookup_gpu == COMMON_IO_AUTO && io.prefetch_token != COMMON_IO_OFF && try_token;
        s.lookup_gpu      = io.lookup_gpu == COMMON_IO_ON || (io.lookup_gpu == COMMON_IO_AUTO && (both || (pc.gpu_lookup && io.prefetch_token != COMMON_IO_ON)));
        s.prefetch_token  = io.prefetch_token != COMMON_IO_OFF && (!s.lookup_gpu || both) && try_token;
        if (!look(s, need)) {
            return false;
        }

        if (s.lookup_gpu && !need.why_lookup_gpu.empty()) {
            if (io.lookup_gpu == COMMON_IO_ON) {
                warn("lookup=gpu is not possible, cpu is used: " + need.why_lookup_gpu);
            }
            plan.why_lookup_gpu = need.why_lookup_gpu;
            s.lookup_gpu     = false;
            s.prefetch_token = io.prefetch_token != COMMON_IO_OFF && try_token;
            if (!look(s, need)) {
                return false;
            }
        }

        const std::string one_queue = "not tested with this GPU backend (=on tries it)";
        auto part = [&](bool & on, common_io_switch asked, const char * name, const std::string & why_not, std::string & why) {
            if (asked == COMMON_IO_OFF) {
                why = "switched off";
            } else if (on && why_not.empty()) {
                return;
            } else {
                why = why_not;
                if (asked == COMMON_IO_ON) {
                    warn(std::string(name) + "=on is not possible: " + why);
                }
            }
            on = false;
        };
        part(s.kv_paging,       io.kv_paging,       "kv-paging",       need.why_kv_paging, plan.why_kv_paging);
        part(s.prefetch_token,  io.prefetch_token,  "prefetch-token",  s.lookup_gpu && !both ? "the GPU finds and copies the experts itself (lookup=gpu)" : !try_token ? one_queue : need.why_prefetch_token, plan.why_prefetch_token);
        part(s.prefetch_prompt, io.prefetch_prompt, "prefetch-prompt", !try_ahead ? one_queue : need.why_prefetch_prompt, plan.why_prefetch_prompt);
        return true;
    }

    // the context size, if it is not given
    uint32_t choose_ctx(common_io_sizes s) {
        common_io_need lo, hi;
        s.prefetch_prompt = false;
        s.two_layers      = false;
        s.one_tensor      = false;
        s.n_ubatch        = std::min<uint32_t>(wish.n_ubatch > 0 ? wish.n_ubatch : 2048, model.n_ctx_min);
        s.n_ctx           = std::min(model.n_ctx_min, model.n_ctx_train);
        if (model.n_ctx_train <= s.n_ctx || !look(s, lo)) {
            return s.n_ctx;
        }
        const uint32_t n_lo = s.n_ctx;
        s.n_ctx = model.n_ctx_train;
        if (!look(s, hi)) {
            return n_lo;
        }
        // both grow with the size
        const double per_gpu = (double) (gpu_total(hi) - gpu_total(lo))/(model.n_ctx_train - n_lo);
        // without the older tokens of single heads, see heads_fit
        const double per_ram = (double) (hi.ram_context - hi.ram_heads - lo.ram_context + lo.ram_heads)/(model.n_ctx_train - n_lo);
        double gpu_max = 0.0;
        for (const int64_t f : pc.gpus) {
            gpu_max += (double) f/8;
        }
        const double ram_left = (double) (pc.ram - ram_reserve - lo.experts - ram_rest(lo));
        const double ram_max  = std::min(pc.ram == 0 ? 1e18 : std::max(ram_left/2, (double) pc.ram/32), capped() ? (double) ram_cap(lo) : 1e18);

        uint32_t n = model.n_ctx_train;
        while (n/2 >= n_lo && (per_gpu*n > gpu_max || per_ram*n > ram_max)) {
            n /= 2;
        }
        return n;
    }

    // what needs RAM beside the experts and the prompts
    static int64_t ram_rest(const common_io_need & n) {
        return n.ram_weights + n.ram_context + n.ram_compute;
    }

    // ram-max: the experts and the KV cache in RAM together
    bool capped() const {
        return wish.io.ram_max > 0 || (wish.io.ram_max < 0 && pc.ram > 0);
    }
    int64_t prompts_ram() const {
        return wish.prompt_ram_given ? wish.prompt_ram : std::min(wish.prompt_ram, prompt_ram_min);
    }
    // what is free for them: less a reserve and the rest
    int64_t ram_free(const common_io_need & n) const {
        return pc.ram - ram_reserve - n.ram_weights - n.ram_compute - prompts_ram();
    }
    int64_t ram_cap(const common_io_need & n) const {
        return !capped() ? INT64_MAX/4 : wish.io.ram_max > 0 ? wish.io.ram_max : ram_free(n);
    }
    std::string cap_why(int64_t left, const char * what) const {
        const std::string by = wish.io.ram_max > 0 ? "ram-max=" + size_str(wish.io.ram_max) : std::string("the RAM limit");
        return by + " leaves " + size_str(std::max<int64_t>(left, 0)) + " for " + what + (wish.io.ram_max > 0 ? "" : " (a larger ram-max or ram-max=off lets them cross)");
    }

    // for the older tokens of single heads: the experts come first
    int64_t heads_room(const common_io_need & n) const {
        const int64_t asked   = wish.io.expert_ram;
        const int64_t experts = asked > 0 ? std::min(std::max(asked, n.expert_ram_min), n.experts) : n.experts;
        if (capped()) {
            return ram_cap(n) - n.ram_context + n.ram_heads - experts;
        }
        return pc.ram == 0 || wish.no_lowering ? INT64_MAX/4 : pc.ram - ram_reserve/2 - ram_rest(n) + n.ram_heads - experts;
    }
    bool heads_fit(const common_io_need & n) const {
        return n.ram_heads == 0 || n.ram_heads <= heads_room(n);
    }
    void warn_heads(const common_io_need & n) {
        const int64_t left = std::max<int64_t>(heads_room(n), 0);
        warn((n.hkv ? "hkv is off, because its KV cache takes " : "kv-heads: all tokens of a chat stay on the GPU, because the older ones of some heads take up to ") + size_str(n.ram_heads) + " of RAM: " +
            (capped() ? cap_why(left, "them") : size_str(left) + " are left for them"));
    }

    // the batch size, the copies ahead and the cache
    // tensors: one tensor at a time, probe: the smallest sizes
    bool choose_gpu(bool tensors = false, bool probe = false) {
        auto & s = plan.sizes;
        const bool prefetch = s.prefetch_prompt;

        struct candidate {
            uint32_t n_ubatch;
            int      n_layers; // that are copied ahead at a time, 0 = not ahead
            bool     one_tensor = false; // one expert tensor at a time
        };
        // one layer at a time, if the model allows it
        if (prefetch && !tensors && one_layer_ok < 0) {
            common_io_sizes one = s;
            common_io_need  n;
            one.two_layers = false;
            one.one_tensor = false;
            one.cache      = cache_min;
            one_layer_ok   = look(one, n) && n.why_prefetch_prompt.empty();
        }
        const bool one_layer = prefetch && !tensors && one_layer_ok == 1;
        auto candidates = [&](bool keep_ubatch) {
            std::vector<candidate> res;
            // one tensor at a time: for GPUs without room for a layer
            if (tensors) {
                if (!prefetch) {
                    return res;
                }
                if (wish.n_ubatch > 0) {
                    for (uint32_t ub = wish.n_ubatch; ub == wish.n_ubatch || (!keep_ubatch && ub >= 256); ub /= 2) {
                        res.push_back({ ub, 0, true });
                    }
                    return res;
                }
                for (const uint32_t ub : { 4096, 2048, 1024, 512 }) {
                    if (ub <= 512 || (ub <= s.n_ctx && (wish.n_batch == 0 || ub <= wish.n_batch))) {
                        res.push_back({ ub, 0, true });
                    }
                }
                return res;
            }
            if (wish.n_ubatch > 0) {
                for (uint32_t ub = wish.n_ubatch; ub == wish.n_ubatch || (!keep_ubatch && ub >= 256); ub /= 2) {
                    for (int n = prefetch ? 2 : 0; n >= (prefetch && one_layer ? 1 : 0); n--) {
                        if (n != 2 || ub >= 2048) { // smaller batches do not copy whole layers
                            res.push_back({ ub, n });
                        }
                    }
                }
                return res;
            }
            // the fastest first
            for (const int n : { 2, 1 }) {
                for (const uint32_t ub : { 4096, 2048, 1024, 512 }) {
                    if (n == 2 && ub < 2048) {
                        continue; // such batches do not copy whole layers
                    }
                    if (ub <= 512 || (ub <= s.n_ctx && (wish.n_batch == 0 || ub <= wish.n_batch))) {
                        if (prefetch && (n == 2 || one_layer)) {
                            res.push_back({ ub, n });
                        }
                        if (n == 1 && !(prefetch && one_layer)) {
                            res.push_back({ ub, 0 });
                        }
                    }
                }
            }
            return res;
        };
        // the compute buffer is at the expense of the cache
        auto worth_it = [&]() {
            int64_t lent = 0;
            for (const auto & g : need.gpus) {
                lent += g.lent;
            }
            if (wish.n_ubatch > 0 || s.n_ubatch <= 512 || lent > 0) {
                return true;
            }
            common_io_sizes small = s;
            common_io_need  n;
            small.n_ubatch        = 512;
            small.prefetch_prompt = false;
            small.two_layers      = false;
            small.one_tensor      = false;
            return !look(small, n) || room(n, false) - room(need, false) <= room(n, false)/4;
        };
        auto attempt = [&](const candidate & c, bool keep_cache) {
            s.n_ubatch        = c.n_ubatch;
            s.prefetch_prompt = c.n_layers > 0 || c.one_tensor;
            s.two_layers      = c.n_layers == 2;
            s.one_tensor      = c.one_tensor;
            // the buffers depend on the cache too
            s.cache = wish.cache > 0 ? wish.cache : cache_min;
            for (int i = 0; i < 6; i++) {
                if (!look(s, need) || !need.why_prefetch_prompt.empty()) {
                    return false;
                }
                if (!worth_it()) {
                    return false;
                }
                if (wish.cache > 0 && s.cache == wish.cache && room(need, true) >= wish.cache) {
                    return true;
                }
                if (keep_cache) {
                    return false;
                }
                // 8 MiB for the state of the cache on the GPU
                int64_t size = std::min(room(need, false) - 8*MiB, std::max<int64_t>(need.experts, cache_min));
                if (wish.cache > 0) {
                    size = std::min(size, wish.cache);
                }
                if (size < cache_min) {
                    return false;
                }
                if (i > 0 && size >= s.cache) {
                    return true;
                }
                s.cache = size;
            }
            return false;
        };
        auto first_that_fits = [&](bool keep_ubatch, bool keep_cache) {
            const auto cs = candidates(keep_ubatch);
            return std::any_of(cs.begin(), cs.end(), [&](const auto & c) { return attempt(c, keep_cache); });
        };
        // room beside the smallest or given cache, < 0: too small
        auto slack = [&]() {
            const int64_t res = wish.no_lowering && wish.cache > 0 ? INT64_MIN/2 : room(need, false) - 8*MiB - cache_min;
            return wish.cache > 0 ? std::max(res, room(need, true) - wish.cache) : res;
        };
        auto fits = [&]() {
            const auto smallest = candidates(wish.no_lowering);
            const auto key      = std::make_pair(s.n_ctx, s.draft);
            // sizes a layer missed by more than a tensor saves: skipped.
            // With two GPUs the saving is not the same for all sizes
            const int64_t saves = pc.gpus.size() > 1 ? 2*saving : saving;
            if (smallest.empty() || (tensors && !probe && saving_known && layer_room.count(key) && layer_room[key] + saves < 0)) {
                return false;
            }
            // the smallest one tells quickly if there is any
            const bool any = attempt(smallest.back(), probe || (wish.no_lowering && wish.cache > 0));
            if (probe) {
                const auto it = layer_room.find(key);
                saving_known = it != layer_room.end();
                saving       = saving_known ? slack() - it->second : 0;
                return any;
            }
            if (!any) {
                if (!tensors) {
                    layer_room[key] = slack();
                }
                return false;
            }
            return (wish.cache > 0 && first_that_fits(true, true)) ||
                ((wish.cache == 0 || !wish.no_lowering) && first_that_fits(true, false)) ||
                (!wish.no_lowering && first_that_fits(false, false));
        };
        const bool ok = fits();
        if (!ok || probe) {
            s.prefetch_prompt = prefetch;
            s.two_layers      = prefetch;
            s.one_tensor      = false;
        }
        return ok;
    }

    // KV rows in a file: asked bytes in RAM, or what fits
    void choose_kv_file(int64_t asked) {
        auto & s = plan.sizes;
        const std::string dir = wish.io.kv_dir.empty() ? "/var/tmp" : wish.io.kv_dir;
        const double all = (double) need.ram_context; // all the rows in RAM, and a little more
        if (asked > 0 && capped() && asked > ram_cap(need)) {
            const int64_t cap = std::max<int64_t>(ram_cap(need), 1);
            warn("kv-ram=" + size_str(asked) + " crosses the RAM limit, " + size_str(cap) + " is used: " + cap_why(cap, "the KV cache and the experts"));
            asked = cap;
        }
        if (asked > 0 && (double) asked >= all) {
            return;
        }
        std::string why;
        if (pc.kv_drive < 0) {
            why = pc.kv_why.empty() ? "it needs a folder on a drive (kv-dir)" : pc.kv_why;
        } else if (all <= 0.0) {
            why = "the KV cache is not in RAM";
        } else if ((double) pc.kv_drive < all + GiB) {
            why = dir + " has " + size_str(pc.kv_drive) + " free, the file needs " + size_str((int64_t) all);
        }
        if (!why.empty()) {
            if (asked > 0) {
                warn("kv-ram=" + size_str(asked) + " is not possible: " + why);
            }
            return;
        }
        const double share = asked > 0 ? (double) asked/all : capped() ? (double) ram_cap(need)/all : 1.0 - (double) (ram_rest(need) + ram_reserve/2 - pc.ram)/all;
        if (share >= 1.0) {
            return;
        }
        common_io_sizes t = s;
        common_io_need  n;
        constexpr double share_min = 1e-6; // the KV cache keeps at least what one step needs
        t.kv_share = std::max(share, share_min);
        if (!look(t, n)) {
            return;
        }
        // the maps and buffers of the file count too
        for (int i = 0; i < 2 && asked > 0 && n.ram_context > asked && t.kv_share > share_min; i++) {
            t.kv_share = std::max(t.kv_share - (double) (n.ram_context - asked + MiB)/all, share_min);
            if (!look(t, n)) {
                return;
            }
        }
        // without kv-ram only if all fits: map, staging take some
        const auto over = [&]() { return capped() ? n.ram_context - ram_cap(n) : ram_rest(n) + ram_reserve/2 - pc.ram; };
        if ((asked == 0 || capped()) && over() > 0 && t.kv_share > share_min) {
            t.kv_share = std::max(t.kv_share - 1.5*(double) over()/all, share_min);
            if (!look(t, n)) {
                return;
            }
        }
        if (asked == 0 && over() > 0) {
            return;
        }
        s    = t;
        need = n;
        if (asked > 0 && n.ram_context > asked) {
            warn("kv-ram=" + size_str(asked) + " is too small, " + size_str(n.ram_context) + " is used: one step needs that much in RAM" + (s.n_ubatch > 512 ? " (less with a smaller --ubatch-size)" : ""));
        }
        if (asked == 0) {
            warn("the KV cache does not fit in the RAM: " + size_str(n.ram_context) + " of it stays there, the rest goes to a file in " + dir + ", long chats write slower");
        }
    }

    // where the experts go, and the RAM for the prompts
    void choose_ram() {
        auto & s = plan.sizes;
        const int64_t experts = need.experts;
        const int64_t rest    = ram_rest(need);
        const int64_t prompts = wish.prompt_ram_given ? wish.prompt_ram : std::min(wish.prompt_ram, prompt_ram_min);
        const bool    known   = pc.ram > 0;
        // for the experts, the older tokens of heads fit beside them
        const int64_t free    = capped() ? ram_cap(need) - need.ram_context : known ? pc.ram - rest + need.ram_heads - prompts - ram_reserve : INT64_MAX/2;
        ram_cap_used = ram_cap(need);

        // that can be pinned, the older tokens of heads never are
        const int64_t most  = pc.pinned_max > 0 ? pc.pinned_max - need.ram_context + need.ram_heads - need.ram_compute : INT64_MAX/2;
        LOG_DBG("io-engine: plan: RAM %" PRId64 " MiB available, weights %" PRId64 ", context %" PRId64 ", compute %" PRId64 ", prompts %" PRId64 ", reserve %" PRId64 ", experts %" PRId64 ", free for them %" PRId64 "\n",
            pc.ram/MiB, need.ram_weights/MiB, need.ram_context/MiB, need.ram_compute/MiB, prompts/MiB, ram_reserve/MiB, experts/MiB, free/MiB);

        const int64_t asked  = wish.io.expert_ram;
        const bool    part   = asked > 0 && asked < experts;
        const bool    loaded = wish.load_mode && !wish.mapped; // the user wants the whole file loaded

        // all pinned, a part of them, or the page cache
        const bool all = !part && ((experts <= std::min(free, most) && (pc.pinned || loaded || asked >= 0)) || (wish.no_lowering && (asked >= 0 || loaded) && (!capped() || experts <= free)));
        int64_t limit = all ? experts + experts/8 + 64*MiB : 0; // the places are a bit larger than the experts
        if (all && capped()) {
            limit = std::min(limit, free);
        }
        std::string why_not;
        // pages of mapped files stay in RAM: token table, draft
        const int64_t mapped = known && model.file_bytes > experts ? model.file_bytes - experts : 0;
        if (!all && (part || pc.pinned || asked >= 0)) {
            const int64_t room = free - (wish.io.ram_max > 0 ? 0 : mapped); // ram-max=SIZE: for the experts and the KV cache only
            limit = std::min(room, most);
            if (part) {
                limit = capped() ? std::min({ std::max(asked, need.expert_ram_min), room, most }) :
                        wish.no_lowering ? asked : std::min(std::max(asked, need.expert_ram_min), asked <= free + ram_reserve/2 ? most : limit);
            }
            const std::string have = experts > most && most < free ? "the GPU driver can pin " + size_str(pc.pinned_max) + " of RAM" :
                                     capped() ? cap_why(room, "the experts") : size_str(pc.ram) + " of RAM are available";
            if (limit < need.expert_ram_min) {
                limit   = 0;
                why_not = "there is too little RAM, " + have;
            } else if (part && limit > asked) {
                warn(string_format("expert-ram=%s is too small, %s is used: one step can need that much", size_str(asked).c_str(), size_str(limit).c_str()));
            } else if (asked >= 0 && limit != asked) {
                warn(string_format("expert-ram=%s does not fit, %s is used: %s", asked == 0 ? "all" : size_str(asked).c_str(), size_str(limit).c_str(), have.c_str()));
            }
            if (why_not.empty() && !pc.drive) {
                limit   = 0;
                why_not = "this needs Linux, one GPU and a drive with direct I/O";
            }
        }
        if (all && wish.mapped && !pc.drive) {
            limit   = 0;
            why_not = "this needs Linux, one GPU and a drive with direct I/O, or another --load-mode";
        }
        if (limit == 0 && asked >= 0) {
            warn("expert-ram=" + (asked == 0 ? "all" : size_str(asked)) + " is not possible, the system keeps in RAM what fits: " + why_not);
        }
        s.mapped = !all || wish.mapped;
        if (s.mapped && loaded) {
            warn("--load-mode mmap is used: " + std::string(part ? "only then experts can stay on the drive" :
                experts > most ? "the GPU driver can pin only " + size_str(pc.pinned_max) + " of RAM" :
                wish.io.ram_max > 0 ? cap_why(free, "the experts") : "not all the experts fit in the RAM"));
        }
        s.expert_ram = s.mapped ? limit : 0;
        // the page cache takes what the driver does not pin
        const int64_t left_ram = std::min(free - (wish.io.ram_max > 0 ? 0 : mapped), part ? asked : experts);
        s.expert_cached = s.expert_ram > 0 && s.expert_ram == most ? std::max<int64_t>(left_ram - most, 0) : 0;
        // only a limit that is given lets them cross what is free
        if (const int64_t taken = (s.mapped ? s.expert_ram + s.expert_cached : experts) + need.ram_context; known && wish.io.ram_max >= 0 && taken > ram_free(need)) {
            warn("the experts and the KV cache take " + size_str(taken) + " of RAM, more than the " + size_str(std::max<int64_t>(ram_free(need), 0)) +
                " that are free (ram-max=" + (wish.io.ram_max > 0 ? size_str(wish.io.ram_max) : std::string("off")) + "): the system can swap or stop programs");
        }
        s.direct_io = known && 2*experts + rest + prompts + ram_reserve > pc.ram;

        // lock the experts in pinned RAM: no swap, no moves
        const int64_t in_ram = !s.mapped ? experts : s.expert_ram;
        s.ram_lock = false;
        if (in_ram <= 0) {
            plan.why_ram_lock = "the experts are not in pinned RAM";
        } else if (wish.io.ram_lock == COMMON_IO_OFF) {
            plan.why_ram_lock = "switched off";
        } else if (pc.memlock >= 0 && pc.memlock < in_ram) {
            plan.why_ram_lock = "the lock limit is " + size_str(pc.memlock) + " (ulimit -l), the experts need " + size_str(in_ram);
        } else {
            s.ram_lock = true;
            plan.why_ram_lock.clear();
        }
        if (wish.io.ram_lock == COMMON_IO_ON && !s.ram_lock) {
            warn("ram-lock=on is not possible: " + plan.why_ram_lock);
        }
        // else Linux moves and swaps to make large blocks
        s.small_pages = in_ram > 0 && pc.ram_huge >= 0 && pc.ram_huge < in_ram + need.ram_context + need.ram_compute;
        const bool pinned = !s.mapped || s.expert_ram > 0;
        if (!pinned && s.prefetch_prompt) {
            s.prefetch_prompt = false;
            s.one_tensor      = false;
            plan.why_prefetch_prompt = "the experts are not in pinned memory";
            if (wish.io.prefetch_prompt == COMMON_IO_ON) {
                warn("prefetch-prompt=on is not possible: " + plan.why_prefetch_prompt);
            }
        }

        // what is left for the prompts
        s.prompt_ram = wish.prompt_ram;
        if (known && wish.prompt_ram > prompt_ram_min) {
            const int64_t used = s.mapped ? std::min(s.expert_ram + s.expert_cached, experts) : experts;
            const int64_t left = std::max(pc.ram - rest - used - ram_reserve, prompt_ram_min);
            if (wish.prompt_ram > left) {
                if (wish.prompt_ram_given) {
                    warn(string_format("--cache-ram %" PRId64 " does not fit, %" PRId64 " is used", wish.prompt_ram/MiB, left/MiB));
                }
                s.prompt_ram = left;
            }
        }
    }

    common_io_plan run() {
        auto & s = plan.sizes;
        s.n_ctx      = wish.n_ctx;
        s.n_ubatch   = wish.n_ubatch;
        s.prompt_ram = wish.prompt_ram;
        s.mapped     = wish.mapped;
        s.fixed_bits = fixed_bits;

        if (pc.gpus.empty()) {
            return idle("no GPU is used");
        }
        if (pc.gpu_shares_ram) {
            return idle("the GPU shares the RAM with the CPU", false, true);
        }
        if (model.n_expert == 0) {
            return idle("the model has no experts");
        }
        // few large experts, a token takes many: a cache saves little
        if (model.n_expert_used > 0 && 5*model.n_expert_used >= model.n_expert) {
            return idle(string_format("each token uses %u of the %u experts of a layer, too many for a cache of the most used ones", model.n_expert_used, model.n_expert));
        }
        if (!wish.placement && fits_whole()) {
            return idle("the whole model fits in the GPU memory");
        }

        if (!find_parts()) {
            return idle("the memory that the model needs could not be measured", false, true);
        }
        if (need.experts == 0) {
            return idle("no layer has all of its experts in RAM (--cpu-moe)");
        }
        cache_min = std::clamp<int64_t>(need.experts/200, 256*MiB, GiB);

        // the RAM first, the sizes on the GPU depend on it
        s.n_ctx = wish.n_ctx > 0 ? wish.n_ctx : choose_ctx(s);
        s.cache = cache_min;
        uint32_t n_ctx_first = s.n_ctx;
        std::string why_ctx = gpu_free_str();
        if (!look(s, need)) {
            return idle("the memory that the model needs could not be measured", false, true);
        }
        // the KV cache crosses the RAM limit, also with --fit off.
        // The older tokens of single heads give way below
        auto ram_full = [&]() {
            if (capped()) {
                return need.ram_context - need.ram_heads > ram_cap(need);
            }
            return pc.ram > 0 && !wish.no_lowering && ram_rest(need) - need.ram_heads + ram_reserve/2 > pc.ram;
        };
        // kv-ram: the other rows of the KV cache in a file
        const bool kv_asked = wish.io.kv_ram > 0;
        if (s.kv_paging && kv_asked) {
            choose_kv_file(wish.io.kv_ram);
        }
        if (s.kv_paging && ram_full()) {
            // the KV cache can still fit on the GPU, all of it
            common_io_sizes other = s;
            common_io_need  n;
            other.kv_paging  = false;
            other.kv_windows = false;
            if (!kv_asked && look(other, n) && room(n, false) >= cache_min) {
                s.kv_paging = false;
                look(s, need);
                plan.why_kv_paging = "the KV cache does not fit in the RAM, but in the GPU memory";
                if (wish.io.kv_paging == COMMON_IO_ON) {
                    warn("kv-paging=on is not possible: " + plan.why_kv_paging);
                }
            }
            // a given context stays, part of the KV cache to a file
            if (s.kv_paging && ram_full() && wish.n_ctx > 0 && wish.io.kv_ram < 0) {
                choose_kv_file(0);
            }
            while (ram_full() && s.n_ctx/2 >= std::min(model.n_ctx_min, model.n_ctx_train)) {
                s.n_ctx /= 2;
                why_ctx = capped() ? cap_why(ram_cap(need), "the KV cache") : size_str(pc.ram) + " of RAM are available";
                look(s, need);
            }
            // not even the smallest: the KV cache on the GPU
            if (s.kv_paging && capped() && ram_full()) {
                s.kv_paging = false;
                s.kv_share  = 0.0;
                plan.why_kv_paging = "the KV cache does not fit in RAM: " + cap_why(ram_cap(need), "it");
                if (wish.io.kv_paging == COMMON_IO_ON) {
                    warn("kv-paging=on is not possible: " + plan.why_kv_paging);
                }
                look(s, need);
            }
        }
        // single heads without room for their older tokens: a smaller
        // context if none is given, else all tokens on the GPU
        if (!heads_fit(need)) {
            common_io_sizes all = s;
            all.kv_windows = false;
            all.n_ctx      = wish.n_ctx > 0 ? s.n_ctx : std::min(s.n_ctx, choose_ctx(all));
            while (!heads_fit(need) && s.n_ctx/2 >= all.n_ctx) {
                s.n_ctx /= 2;
                look(s, need);
            }
            if (!heads_fit(need)) {
                warn_heads(need);
                s = all;
                look(s, need);
            }
            n_ctx_first = std::min(n_ctx_first, s.n_ctx);
        }
        choose_ram();

        const bool prefetch = s.prefetch_prompt;
        const bool draft    = s.draft;
        const uint32_t n_ctx_ram = s.n_ctx; // what fits in the RAM
        const uint32_t n_ctx_min = std::min(model.n_ctx_min, model.n_ctx_train);
        // steps: a smaller context, then without the draft model
        std::vector<std::pair<bool, uint32_t>> steps;
        for (uint32_t n = n_ctx_ram; ; n /= 2) {
            steps.push_back({ draft, n });
            if ((wish.n_ctx > 0 && wish.no_lowering) || n/2 < n_ctx_min) {
                break;
            }
        }
        // without the draft model: larger, but not above the RAM limit
        const uint32_t n_ctx_free = capped() ? n_ctx_ram : n_ctx_first;
        if (wish.draft && !wish.no_lowering) {
            for (uint32_t n = n_ctx_free; ; n /= 2) {
                steps.push_back({ false, n });
                if (n/2 < n_ctx_min) {
                    break;
                }
            }
        }
        // the first step that fits, before end
        auto first = [&](bool tensors, size_t end) {
            size_t i = 0;
            for (; i < end; i++) {
                s.draft = steps[i].first;
                s.n_ctx = steps[i].second;
                if (choose_gpu(tensors)) {
                    break;
                }
            }
            return i;
        };
        // a layer, else one tensor at a time, before the next step
        const size_t at = first(false, steps.size());
        bool ok = at < steps.size();
        const common_io_sizes layer = s;
        bool edge = false; // a tensor won over a layer
        // one tensor at a time with twice the batch of the layer
        auto larger = [&]() {
            common_io_sizes t = layer;
            common_io_need  n;
            t.n_ubatch        = 2*layer.n_ubatch;
            t.prefetch_prompt = true;
            t.two_layers      = false;
            t.one_tensor      = true;
            t.cache           = cache_min;
            return t.n_ubatch <= std::min(wish.n_ubatch > 0 ? wish.n_ubatch : 4096u, std::max(t.n_ctx, 512u)) && look(t, n) && n.why_prefetch_prompt.empty() && room(n, false) - 8*MiB >= cache_min;
        };
        if (prefetch) {
            const common_io_need layer_need = need;
            s.prefetch_prompt = prefetch;
            s.two_layers      = prefetch;
            s.one_tensor      = false;
            if (at > 0) {
                s.draft = steps[at - 1].first;
                s.n_ctx = steps[at - 1].second;
                choose_gpu(true, true);
            }
            bool won = first(true, at) < at;
            if (!won && ok && !layer.two_layers && larger()) {
                s.draft = layer.draft;
                s.n_ctx = layer.n_ctx;
                won = choose_gpu(true) && tensor_wins(layer, s);
            }
            if (won) {
                edge = ok;
                ok   = true;
            } else if (ok) {
                s    = layer;
                need = layer_need;
            }
        }
        const bool dropped = ok && s.draft != draft;
        if (ok && s.n_ctx < (s.draft == draft ? n_ctx_ram : n_ctx_free)) {
            why_ctx = gpu_free_str();
        }
        if (dropped) {
            warn("the draft model does not fit, it is not used: writing is slower. " + gpu_free_str());
        }
        if (!ok && wish.no_lowering && (wish.n_ctx > 0 || wish.n_ubatch > 0 || wish.cache > 0)) {
            s.n_ctx           = capped() ? n_ctx_ram : n_ctx_first; // the RAM limit stays
            s.n_ubatch        = wish.n_ubatch > 0 ? wish.n_ubatch : 512;
            s.cache           = wish.cache    > 0 ? wish.cache    : cache_min;
            s.prefetch_prompt = false;
            s.two_layers      = false;
            s.one_tensor      = false;
            warn("the sizes do not fit (" + gpu_free_str() + "), but --fit off keeps them");
            plan.forced = true;
            ok = true;
        }
        if (!ok) {
            plan.warnings.clear();
            idle("the model does not fit in the GPU memory, even with all the experts in RAM", true);
            warn("llama.cpp chooses the sizes and what runs on the CPU: the model does not fit in the GPU memory, even with all the experts in RAM");
            return plan;
        }

        if (prefetch && !s.prefetch_prompt) {
            plan.why_prefetch_prompt = "two layers of experts do not fit in the GPU memory beside the rest";
            if (wish.io.prefetch_prompt == COMMON_IO_ON) {
                warn("prefetch-prompt=on is not possible: " + plan.why_prefetch_prompt);
            }
        }
        if (s.one_tensor && !edge) {
            warn("a layer of experts does not fit in the GPU memory beside the rest: prompts copy one expert tensor at a time. " + gpu_free_str());
        }
        if (wish.n_ctx > 0 && s.n_ctx != wish.n_ctx) {
            warn(string_format("--ctx-size %u does not fit, %u is used: %s", wish.n_ctx, s.n_ctx, why_ctx.c_str()) +
                (!s.kv_paging ? ", and the KV cache is there too because kv-paging is off (" + plan.why_kv_paging + ")" : ""));
        }
        if (wish.n_ubatch > 0 && s.n_ubatch != wish.n_ubatch) {
            warn(string_format("--ubatch-size %u does not fit, %u is used: %s", wish.n_ubatch, s.n_ubatch, gpu_free_str().c_str()));
        }
        if (wish.cache > 0 && s.cache != wish.cache) {
            warn(string_format("--moe-cache-mib %" PRId64 " does not fit, %" PRId64 " is used: %s", wish.cache/MiB, s.cache/MiB, gpu_free_str().c_str()));
        }
        plan.need    = need;
        plan.ram_cap = capped() ? std::max<int64_t>(ram_cap_used, 1) : 0;
        return plan;
    }
};

} // namespace

common_io_plan common_io_engine_decide(const common_io_wish & wish, const common_io_pc & pc, const common_io_model & model, const common_io_measure & measure) {
    const auto run = [&](int32_t bits) {
        io_planner planner = { wish, pc, model, measure, bits };
        const common_io_plan plan = planner.run();
        // the last batch size can move more tokens of single heads
        common_io_need need;
        if (!plan.idle.empty() || !planner.look(plan.sizes, need) || planner.heads_fit(need)) {
            return plan;
        }
        io_planner other = { wish, pc, model, measure, bits };
        other.known = planner.known;
        other.plan.sizes.kv_windows = false;
        other.warn_heads(need);
        return other.run();
    };
    const int32_t wanted = wish.io.fixed_bits;
    common_io_plan plan = run(std::max(wanted, 0));
    if (wanted > 0 || (!plan.reset && !plan.forced)) {
        return plan;
    }
    // with fewer bits for the weights that every token needs?
    const auto bytes = [&](int32_t bits) {
        common_io_sizes s;
        s.n_ctx       = 512;
        s.n_ubatch    = 512;
        s.experts_ram = true;
        s.fixed_bits  = bits;
        common_io_need n;
        int64_t res = measure(s, n) ? 0 : -1;
        for (const auto & g : n.gpus) {
            res += g.model;
        }
        return res;
    };
    const int64_t in_file = bytes(0);
    int64_t before = in_file;
    for (const int32_t bits : wanted < 0 ? std::vector<int32_t> { 8, 6, 5 } : std::vector<int32_t> { 5 }) {
        const int64_t now = bytes(bits);
        if (now <= 0 || now >= before) {
            continue;
        }
        common_io_plan other = run(bits);
        if (!other.idle.empty() || other.forced) {
            before = now;
            continue;
        }
        const std::string less = size_str(in_file) + " of weights that every token needs do not fit in the GPU memory";
        if (wanted < 0) {
            other.warnings.insert(other.warnings.begin(), string_format("%s, they get %d bits (%s): the answers change a little", less.c_str(), bits, size_str(now).c_str()));
            return other;
        }
        plan.warnings.push_back(less + ": --io-engine reveries,fixed-weights=auto gives them fewer bits, then it runs, but the answers change a little");
    }
    return plan;
}


namespace {

// no messages while something is only tried out
struct io_quiet {
    ggml_log_callback callback;
    void * user_data;

    io_quiet() {
        llama_log_get(&callback, &user_data);
        llama_log_set([](ggml_log_level, const char * text, void * data) {
            const io_quiet * self = (const io_quiet *) data;
            self->callback(GGML_LOG_LEVEL_DEBUG, text, self->user_data);
        }, this);
    }
    ~io_quiet() {
        llama_log_set(callback, user_data);
    }
};

// sets the params that the plan decides on
void io_apply(common_params & params, const common_io_sizes & s, const common_io_wish & wish) {
    params.n_ctx          = s.n_ctx;
    params.n_ubatch       = s.n_ubatch;
    params.moe_cache_size = (size_t) s.cache;
    if (wish.n_batch == 0) {
        params.n_batch = std::max(params.n_batch, params.n_ubatch);
    }
    if (!wish.placement) {
        auto & tbo = params.tensor_buft_overrides;
        if (tbo.size() < llama_max_tensor_buft_overrides()) {
            tbo.resize(llama_max_tensor_buft_overrides(), { nullptr, nullptr });
        }
        tbo[0] = s.experts_ram ? llm_ffn_exps_cpu_override() : llama_model_tensor_buft_override { nullptr, nullptr };
        params.n_gpu_layers = -2; // all
    }
    if (!s.draft) {
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
        params.speculative.draft.mparams = {};
    }
    auto & io = params.io_engine;
    io.no_draft        = !s.draft;
    io.fixed_bits      = s.fixed_bits;
    io.kv_paging       = s.kv_paging       ? COMMON_IO_ON : COMMON_IO_OFF;
    io.prefetch_token  = s.prefetch_token  ? COMMON_IO_ON : COMMON_IO_OFF;
    io.prefetch_prompt = s.prefetch_prompt ? COMMON_IO_ON : COMMON_IO_OFF;
    io.two_layers      = s.two_layers;
    io.one_tensor      = s.one_tensor;
    io.kv_share        = s.kv_paging ? s.kv_share : 0.0;
    io.kv_windows      = s.kv_windows;
    io.lookup_gpu      = s.lookup_gpu      ? COMMON_IO_ON : COMMON_IO_OFF;
    io.lookup_both     = s.lookup_gpu && s.prefetch_token;
    io.expert_ram      = s.expert_ram;
    io.expert_cached   = s.expert_cached;
    io.ram_lock        = s.ram_lock ? COMMON_IO_ON : COMMON_IO_OFF;
}

// the draft head of the model, or one in a file of its own
bool uses_mtp(const common_params & params) {
    const auto & types = params.speculative.types;
    return std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end();
}

// measures models without data, contexts without memory
struct io_meter {
    const common_params  & base;
    const common_io_wish & wish;

    struct models {
        llama_model_ptr main;
        llama_model_ptr draft;
        bool loaded = false;
    };
    std::map<std::pair<bool, int32_t>, models> loaded = {}; // by experts_ram, fixed_bits

    std::vector<ggml_backend_dev_t> devs;
    int n_measured = 0;

    const llama_model * model(const common_io_sizes & s) const {
        const auto it = loaded.find({ s.experts_ram, s.fixed_bits });
        return it == loaded.end() ? nullptr : it->second.main.get();
    }

    models & load(bool experts_ram, int32_t fixed_bits) {
        models & m = loaded[{ experts_ram, fixed_bits }];
        if (m.loaded) {
            return m;
        }
        m.loaded = true;

        common_io_sizes s;
        s.experts_ram = experts_ram;
        s.fixed_bits  = fixed_bits;
        common_params params = base;
        io_apply(params, s, wish);

        auto mparams = common_model_params_to_llama(params);
        mparams.no_alloc                    = true;
        mparams.load_mode                   = LLAMA_LOAD_MODE_NONE;
        mparams.progress_callback           = nullptr;
        m.main.reset(common_model_load(params.model.get_paths(), mparams));
        if (m.main && params.speculative.has_dft()) {
            common_params params_dft = common_base_params_to_speculative(params);
            auto mparams_dft = common_model_params_to_llama(params_dft);
            mparams_dft.no_alloc          = true;
            mparams_dft.load_mode         = LLAMA_LOAD_MODE_NONE;
            mparams_dft.progress_callback = nullptr;
            mparams_dft.model_main        = spec_mtp() ? m.main.get() : nullptr;
            m.draft.reset(common_model_load(params_dft.model.get_paths(), mparams_dft));
        }
        if (m.main && devs.empty()) {
            for (int i = 0; i < llama_model_n_devices(m.main.get()); i++) {
                devs.push_back(llama_model_get_device(m.main.get(), i));
            }
        }
        return m;
    }

    void reset() {
        loaded.clear();
        devs.clear();
    }

    bool spec_mtp() const {
        return uses_mtp(base);
    }

    bool measure(const common_io_sizes & s, common_io_need & need) {
        io_quiet quiet;
        need = {};
        n_measured++;
        models & m = load(s.experts_ram, s.fixed_bits);
        if (!m.main) {
            return false;
        }
        common_params params = base;
        io_apply(params, s, wish);
        need.gpus.resize(devs.size());
        const llama_context * main = nullptr;

        auto add = [&](const llama_context * ctx, bool with_model, bool shared_compute) {
            for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
                if (ggml_backend_buft_is_host(buft)) {
                    need.ram_weights += with_model ? (int64_t) mb.model : 0;
                    need.ram_context += (int64_t) mb.context;
                    need.ram_compute += (int64_t) mb.compute;
                    continue;
                }
                const auto it = std::find(devs.begin(), devs.end(), ggml_backend_buft_get_device(buft));
                if (it == devs.end()) {
                    continue;
                }
                auto & g = need.gpus[it - devs.begin()];
                g.model   += with_model ? (int64_t) mb.model : 0;
                g.main    += with_model && ctx == main ? (int64_t) mb.model : 0;
                g.context += (int64_t) mb.context;
                g.compute  = shared_compute ? std::max(g.compute, (int64_t) mb.compute) : g.compute + (int64_t) mb.compute;
            }
        };

        llama_context_ptr ctx(llama_init_from_model(m.main.get(), common_context_params_to_llama(params)));
        if (!ctx) {
            return false;
        }
        main = ctx.get();
        add(main, true, false);
        const llama_io_engine_info info = llama_get_io_engine_info(ctx.get());
        for (size_t i = 0; i < devs.size(); i++) {
            need.gpus[i].cache    = llama_get_moe_cache_size(ctx.get(), devs[i]);
            need.gpus[i].context -= need.gpus[i].cache; // the library counts it there
            need.gpus[i].lent     = llama_get_moe_cache_borrow_size(ctx.get(), devs[i]);
            // the pool takes 5% more, kernels of the BLAS library 110 MiB
            need.gpus[i].work     = info.fixed_work > 0 ? (int64_t) info.fixed_work*21/20 + 112*MiB : 0;
        }
        // ram-max counts all of them, also those without a cache
        need.experts             = info.expert_bytes > 0 ? (int64_t) std::max(info.expert_bytes, info.expert_host) : 0;
        need.ram_weights        -= need.experts + (int64_t) llama_model_lazy_size(m.main.get());
        if (!info.prefetch_prompt) {
            // some graphs need room for one more expert tensor
            for (auto & g : need.gpus) {
                g.compute += (int64_t) info.expert_tensor;
            }
        }
        need.expert_ram_min      = (int64_t) info.expert_ram_min;
        need.ram_heads           = (int64_t) (info.kv_heads_host + info.kv_recall_host);
        need.hkv                 = info.kv_recall > 0;
        need.why_kv_paging       = info.why_kv_paging;
        need.why_prefetch_token  = info.why_prefetch_token;
        need.why_prefetch_prompt = info.why_prefetch_prompt;
        need.why_lookup_gpu      = info.why_lookup_device;

        // the context of a draft model or a draft head
        if (s.draft && (m.draft || spec_mtp())) {
            common_params params_dft = common_base_params_to_speculative(params);
            auto cparams_dft = common_context_params_to_llama(params_dft);
            if (spec_mtp()) {
                cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            }
            cparams_dft.n_rs_seq = 0;
            cparams_dft.n_ctx    = llama_n_ctx(ctx.get());
            llama_context_ptr ctx_dft(llama_init_from_model(m.draft ? m.draft.get() : m.main.get(), cparams_dft));
            if (ctx_dft) {
                // it uses the compute buffers of the main context
                const bool shared = params.speculative.draft.ctx_paired && llama_get_compute_shareable(ctx.get()) && llama_get_compute_shareable(ctx_dft.get());
                add(ctx_dft.get(), m.draft != nullptr, shared);
                // a draft model from a FITQ file, a head needs none
                const int64_t work = m.draft ? (int64_t) llama_get_io_engine_info(ctx_dft.get()).fixed_work*21/20 : 0;
                for (auto & g : need.gpus) {
                    g.work += work > 0 && g.work == 0 ? work + 112*MiB : work;
                }
            }
        }
        return true;
    }
};

// leaves out the GPUs that this build has no code for
bool io_skip_gpus(const io_meter & meter, common_params & params) {
    std::vector<ggml_backend_dev_t> skipped;
    const auto skip = [&](const llama_model * model, std::vector<ggml_backend_dev_t> & devices) {
        std::vector<ggml_backend_dev_t> rest;
        for (int i = 0; i < llama_model_n_devices(model); i++) {
            ggml_backend_dev_t dev = llama_model_get_device(model, i);
            auto * has_code = (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_has_code");
            if (has_code == nullptr || has_code(dev)) {
                rest.push_back(dev);
            } else if (std::find(skipped.begin(), skipped.end(), dev) == skipped.end()) {
                skipped.push_back(dev);
                IO_WRN("%s (%s) is not used: this build has no code for it", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
            }
        }
        if ((int) rest.size() == llama_model_n_devices(model)) {
            return false;
        }
        rest.push_back(nullptr);
        devices = rest;
        return true;
    };
    const auto & m = meter.loaded.at({ false, 0 });
    auto & devices_dft = params.speculative.draft.devices;
    skip(m.main.get(), params.devices);
    if (m.draft && skip(m.draft.get(), devices_dft) && devices_dft.front() == nullptr) {
        devices_dft.clear(); // the same as the main model
    }
    if (!skipped.empty() && !params.devices.empty() && params.mmproj_use_gpu && params.mmproj_device == nullptr) {
        params.mmproj_device  = params.devices.front();
        params.mmproj_use_gpu = params.mmproj_device != nullptr;
    }
    return !skipped.empty();
}

// what the PC has free
// free memory that stays free. the server counts the image
// projector there, by the number of its GPU
static int64_t io_margin(const common_params & params, ggml_backend_dev_t dev) {
    const auto & margins = params.fit_params_target;
    size_t i = 0;
    while (i + 1 < margins.size() && i < ggml_backend_dev_count() && ggml_backend_dev_get(i) != dev) {
        i++;
    }
    return (int64_t) margins[i];
}

// GB/s from pinned RAM to the GPU, empty if not possible
static std::vector<double> io_link_samples(ggml_backend_dev_t dev) {
    std::vector<double> res;
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == nullptr) {
        return res;
    }
    const size_t size = 64*MiB;
    ggml_backend_buffer_t host = ggml_backend_buft_alloc_buffer(host_buft, size);
    ggml_backend_buffer_t gpu  = host ? ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), size) : nullptr;
    if (gpu != nullptr) {
        const ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) size);
        if (ggml_backend_tensor_alloc(gpu, t, ggml_backend_buffer_get_base(gpu)) == GGML_STATUS_SUCCESS) {
            void * src = ggml_backend_buffer_get_base(host);
            memset(src, 1, size);
            ggml_backend_tensor_set(t, src, 0, size); // the first one sets up
            for (int i = 0; i < 9; i++) {
                const int64_t t0 = ggml_time_us();
                ggml_backend_tensor_set(t, src, 0, size);
                res.push_back((double) size/1e3/std::max<int64_t>(ggml_time_us() - t0, 1));
            }
        }
        ggml_free(ctx);
        ggml_backend_buffer_free(gpu);
    }
    if (host != nullptr) {
        ggml_backend_buffer_free(host);
    }
    return res;
}

// a GPU that only computes experts
struct io_second {
    ggml_backend_dev_t dev = nullptr;
    int  index = -1;    // among the GPUs of the model, -1 = not there
    bool slow  = false; // its link, against the first GPU
    std::vector<ggml_backend_dev_t> rest; // the GPUs with layers
};

// the layers do not use it
void io_remove_gpu(const io_second & second, common_params & params) {
    if (second.index < 0) {
        return;
    }
    params.devices = second.rest;
    auto * split = params.tensor_split;
    std::copy(split + second.index + 1, std::end(params.tensor_split), split + second.index);
    auto & devices_dft = params.speculative.draft.devices;
    devices_dft.erase(std::remove(devices_dft.begin(), devices_dft.end(), second.dev), devices_dft.end());
    if (devices_dft.size() == 1 && devices_dft.front() == nullptr) {
        devices_dft.clear();
    }
}

io_second io_second_gpu(const io_meter & meter, const common_io_need & need, common_params & params) {
    auto & io = params.io_engine;
    io_second res;
    const llama_model * model = meter.loaded.at({ false, 0 }).main.get();
    const int n = llama_model_n_devices(model);
    if (io.second_gpu == COMMON_IO_OFF) {
        return res;
    }
    if (n == 0 || llama_model_n_expert(model) == 0) {
        io.why_second_gpu = n == 0 ? "no GPU is used" : "the model has no experts";
        return res;
    }
    // tensors that --override-tensor puts on this GPU, or on any
    const auto has_tensors = [&](ggml_backend_dev_t dev) {
        for (const auto & o : params.tensor_buft_overrides) {
            ggml_backend_dev_t at = o.pattern != nullptr ? ggml_backend_buft_get_device(o.buft) : nullptr;
            if (at != nullptr && (dev != nullptr ? at == dev : ggml_backend_dev_type(at) != GGML_BACKEND_DEVICE_TYPE_CPU)) {
                return true;
            }
        }
        return false;
    };
    const bool placed = has_tensors(nullptr) || (params.n_gpu_layers >= 0 && params.n_gpu_layers <= llama_model_n_layer(model)) ||
        std::any_of(std::begin(params.tensor_split), std::end(params.tensor_split), [](float f) { return f != 0.0f; });
    const std::string reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(llama_model_get_device(model, 0)));
    io.why_second_gpu = reg_name != "CUDA" && reg_name != "ROCm" ? "it needs CUDA or ROCm" :
        io.second_gpu == COMMON_IO_AUTO && placed ? "the layers are placed by hand" : "";
    if (!io.why_second_gpu.empty()) {
        return res;
    }
    std::vector<ggml_backend_dev_t> devs;
    for (int i = 0; i < n; i++) {
        devs.push_back(llama_model_get_device(model, i));
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && std::find(devs.begin(), devs.end(), dev) == devs.end()) {
            devs.push_back(dev);
        }
    }
    std::vector<common_io_gpu> gpus;
    for (size_t i = 0; i < devs.size(); i++) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(devs[i]);
        auto * has_code = (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_has_code");
        common_io_gpu gpu;
        gpu.listed = (int) i < n;
        if (reg == ggml_backend_dev_backend_reg(devs[0]) && (has_code == nullptr || has_code(devs[i])) && (gpu.listed || io.second_gpu == COMMON_IO_ON) &&
                ggml_backend_dev_type(devs[i]) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(devs[i], &free, &total);
            gpu.free      = (int64_t) free - io_margin(params, devs[i]);
            gpu.link_gbps = common_io_link_gbps(io_link_samples(devs[i]));
        }
        gpus.push_back(gpu);
    }
    int64_t model_bytes = need.experts + need.ram_weights;
    for (const auto & gpu : need.gpus) {
        model_bytes += gpu.model;
    }
    const common_io_two_gpus two = common_io_engine_second_gpu(io.second_gpu, gpus, model_bytes);
    io.why_second_gpu = two.why;
    if (two.second < 0) {
        return res;
    }
    common_io_pc pc;
    pc.link_gbps = gpus[two.first].link_gbps;
    std::string why;
    if ((params.moe_cache_fit_keep.cpu_share ? params.moe_cache_cpu_share : common_io_engine_cpu_share(io, pc, why)) > 0.0f) {
        io.why_second_gpu = "the CPU computes the missing experts (cpu-share)";
        return res;
    }
    if (has_tensors(devs[two.second])) {
        io.why_second_gpu = "--override-tensor puts tensors on it";
        return res;
    }
    io.second_dev  = devs[two.second];
    io.second_size = gpus[two.second].free;
    res.dev   = devs[two.second];
    res.index = two.second < n ? two.second : -1;
    res.slow  = 2*gpus[two.second].link_gbps <= gpus[two.first].link_gbps;
    for (int i = 0; i < n; i++) {
        if (i != two.second) {
            res.rest.push_back(devs[i]);
        }
    }
    res.rest.push_back(nullptr);
    io_remove_gpu(res, params);
    return res;
}

// what the PC has free
common_io_pc io_find_pc(const common_params & params, const io_meter & meter, const common_io_need * loaded) {
    common_io_pc pc;
    pc.ram        = (int64_t) llama_get_memory_available();
    pc.gpu_lookup = true;
    for (size_t i = 0; i < meter.devs.size(); i++) {
        ggml_backend_dev_t dev = meter.devs[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total); // the GPU libraries are loaded now and have taken their part
        pc.gpus.push_back((int64_t) free + (loaded ? loaded->gpus[i].main : 0));
        pc.margins.push_back(io_margin(params, dev));
        pc.gpu_shares_ram = pc.gpu_shares_ram || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
        // other backends pin about half of the RAM at most
        const std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        if ((reg != "CUDA" && reg != "ROCm") || ggml_backend_dev_host_buffer_type(dev) == nullptr) {
            size_t ram_free, ram_total;
            ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
            auto * copy_queue = (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_copy_queue");
            const bool copies = copy_queue != nullptr && copy_queue(dev) && ggml_backend_dev_host_buffer_type(dev) != nullptr;
            pc.two_queues = pc.two_queues && copies;
            pc.pinned     = pc.pinned && copies;
            pc.pinned_max = std::max<int64_t>((int64_t) ram_total/2 - 2*GiB, 1);
        }
        pc.gpu_lookup = pc.gpu_lookup && reg == "CUDA";
        auto * gemv = (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_gemv");
        pc.gemv = pc.gemv || (gemv != nullptr && gemv(dev));
        auto * replay = (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_replay");
        pc.replay = pc.replay || (replay != nullptr && replay(dev));
        const bool measured = !loaded && !pc.gpu_shares_ram;
        const std::vector<double> samples = measured ? io_link_samples(dev) : std::vector<double>();
        const double gbps = common_io_link_gbps(samples);
        if (gbps > 0.0) {
            pc.link_gbps = pc.link_gbps > 0.0 ? std::min(pc.link_gbps, gbps) : gbps;
        }
        if (measured) {
            std::string text;
            for (const double g : samples) {
                text += string_format(" %.1f", g);
            }
            LOG_DBG("io-engine: plan: copies from RAM to %s, GB/s:%s\n", ggml_backend_dev_name(dev), samples.empty() ? " not measured, no memory for them" : text.c_str());
        }
        IO_INF("%s: %s, %s of %s free%s%s", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), size_str((int64_t) free).c_str(), size_str((int64_t) total).c_str(),
            loaded ? " beside the model" : "", gbps > 0.0 ? string_format(", %.1f GB/s from RAM", gbps).c_str() : "");
    }
#if defined(__linux__)
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        pc.memlock = (int64_t) rl.rlim_cur;
    }
    const auto read_int = [](const char * path) {
        int v = -1;
        if (FILE * f = fopen(path, "r")) {
            if (fscanf(f, "%d", &v) != 1) {
                v = -1;
            }
            fclose(f);
        }
        return v;
    };
    pc.vm_move_locked = read_int("/proc/sys/vm/compact_unevictable_allowed");
    pc.vm_compact_bg  = read_int("/proc/sys/vm/compaction_proactiveness");
    // Node 0, zone Normal, then the free blocks of 1, 2, 4... pages
    std::ifstream blocks("/proc/buddyinfo");
    for (std::string line; std::getline(blocks, line);) {
        std::istringstream words(line);
        std::string word;
        words >> word >> word >> word >> word;
        int64_t size = sysconf(_SC_PAGESIZE);
        for (int64_t n; words >> n; size *= 2) {
            pc.ram_huge = std::max<int64_t>(pc.ram_huge, 0) + (size >= 2*MiB ? n*size : 0);
        }
    }
#endif
    return pc;
}

#if defined(__linux__)
bool io_drive_ok(const std::string & path) {
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        close(fd);
    }
    return fd >= 0;
}
// free bytes for a KV file in dir, -1 if not on a drive
int64_t io_kv_drive(const std::string & dir, std::string & why) {
    struct statfs st;
    struct stat   info;
    if (statfs(dir.c_str(), &st) != 0 || stat(dir.c_str(), &info) != 0) {
        why = dir + ": " + strerror(errno) + " (kv-dir)";
        return -1;
    }
    if (!S_ISDIR(info.st_mode)) {
        why = dir + " is not a folder (kv-dir)";
        return -1;
    }
    if (st.f_type == TMPFS_MAGIC || st.f_type == RAMFS_MAGIC) {
        why = dir + " is in RAM (kv-dir)";
        return -1;
    }
    if (access(dir.c_str(), W_OK) != 0) {
        why = dir + " cannot be written (kv-dir)";
        return -1;
    }
    return (int64_t) st.f_bavail*(int64_t) st.f_bsize;
}
#else
bool io_drive_ok(const std::string &) {
    return false;
}

int64_t io_kv_drive(const std::string &, std::string & why) {
    why = "it needs Linux";
    return -1;
}
#endif

} // namespace

double common_io_link_gbps(std::vector<double> samples) {
    if (samples.empty()) {
        return 0.0;
    }
    const auto mid = samples.begin() + (samples.size() - 1)/2; // the lower one of two
    std::nth_element(samples.begin(), mid, samples.end());
    return *mid;
}

size_t common_io_engine_routing(const std::vector<double> & ms) {
    const double best = ms.empty() ? 0.0 : *std::min_element(ms.begin(), ms.end());
    for (size_t i = 1; i < ms.size() && best < 0.97*ms[0]; i++) {
        // more changes the answers more, so not for a last 1%
        if (ms[i] <= 1.01*best && ms[i] < 0.97*ms[0]) {
            return i;
        }
    }
    return 0;
}

uint32_t common_io_engine_cpu_batch(uint32_t n, double cpu_ms, double copy_ms, uint32_t n_max) {
    if (n == 0 || cpu_ms <= 0.0 || copy_ms <= 0.0) {
        return 0;
    }
    // more tokens share more of the copied experts: the copies
    // grow with about the root, the CPU's work with the tokens
    const double same = n*std::pow(copy_ms/cpu_ms, 2.0);
    // in large steps, so that every start chooses the same
    uint32_t res = 0;
    for (uint32_t i = 64; i <= n_max && same >= 0.7*i; i *= 2) {
        res = i;
    }
    return res;
}

float common_io_engine_cpu_share(const common_params_io_engine & io, const common_io_pc & pc, std::string & why) {
    // below this, the CPU computing from RAM writes faster than
    // copies (RX 6600, 6.7 GB/s: 17.8 against 10.3 tok/s)
    constexpr double slow_gbps = 12.0;
    const bool slow = pc.link_gbps > 0.0 && pc.link_gbps < slow_gbps;
    if (io.cpu_share == COMMON_IO_OFF) {
        why = "switched off";
        return 0.0f;
    }
    if (pc.gpu_shares_ram || !pc.pinned) {
        why = pc.gpu_shares_ram ? "the GPU shares the RAM" : "the GPUs cannot copy from pinned RAM";
        return 0.0f;
    }
    if (io.cpu_share == COMMON_IO_AUTO && !slow) {
        why = pc.link_gbps > 0.0 ? string_format("the link to the GPU is fast (%.1f GB/s)", pc.link_gbps) : "the link to the GPU was not measured";
        return 0.0f;
    }
    why = pc.link_gbps > 0.0 ? string_format("%s (%.1f GB/s)", slow ? "the link to the GPU is slow" : "switched on", pc.link_gbps) : "switched on";
    return 1.0f;
}

common_io_two_gpus common_io_engine_second_gpu(common_io_switch wish, const std::vector<common_io_gpu> & gpus, int64_t model) {
    constexpr int64_t least = GiB; // less is not worth it
    common_io_two_gpus res;
    if (wish == COMMON_IO_OFF) {
        res.why = "switched off";
        return res;
    }
    for (int i = 0; i < (int) gpus.size(); i++) {
        if (gpus[i].listed && (res.first < 0 || gpus[i].link_gbps > gpus[res.first].link_gbps)) {
            res.first = i;
        }
    }
    for (int i = 0; i < (int) gpus.size(); i++) {
        if (i != res.first && (gpus[i].listed || wish == COMMON_IO_ON) && gpus[i].link_gbps > 0.0 && (res.second < 0 || gpus[i].link_gbps < gpus[res.second].link_gbps)) {
            res.second = i;
        }
    }
    if (res.first < 0 || res.second < 0) {
        res.second = -1;
        res.why = "there is no second GPU";
        return res;
    }
    const double a = gpus[res.first].link_gbps;
    const double b = gpus[res.second].link_gbps;
    int64_t all = 0;
    for (const auto & gpu : gpus) {
        all += gpu.listed ? gpu.free : 0;
    }
    if (gpus[res.second].free < least) {
        res.why = "the second GPU has too little free memory";
        res.second = -1;
    } else if (wish == COMMON_IO_AUTO && model <= all) {
        res.why = "the whole model fits on the GPUs";
        res.second = -1;
    } else if (wish == COMMON_IO_AUTO && 2*b > a) {
        res.why = string_format("both GPUs run layers, their links are similar (%.1f and %.1f GB/s)", a, b);
        res.second = -1;
    } else {
        res.why = string_format("its link is %s (%.1f GB/s, the first one has %.1f)", 2*b > a ? "similar" : "slow", b, a);
    }
    return res;
}

int32_t common_io_engine_draft_copy(int32_t wish, int64_t bytes_per_token, int64_t memory) {
    if (wish >= 0) {
        return wish;
    }
    const int64_t n = bytes_per_token > 0 ? memory/50/bytes_per_token : IO_DRAFT_COPY;
    return n < 3 ? 0 : (int32_t) std::min<int64_t>(n, IO_DRAFT_COPY); // fewer bring little
}

int32_t common_io_engine_fit_copy(int32_t n_copy, int32_t n_batch) {
    return n_copy < n_batch ? n_copy : n_batch < 4 ? 0 : n_batch - 1;
}

// larger passes leave the cache, the CPU computes them
void common_io_engine_fit(common_params & params, const llama_context * ctx) {
    auto & io = params.io_engine;
    if (!io.reveries || !io.idle.empty() || io.must_draft_copy || io.draft_copy <= 0) {
        return;
    }
    const llama_io_engine_info info = llama_get_io_engine_info(ctx);
    if (info.expert_slots > 0) {
        io.draft_copy = params.speculative.draft.n_copy = common_io_engine_fit_copy(io.draft_copy, info.expert_batch);
        io.why_draft_copy = io.draft_copy == 0 ? "the expert cache is too small for it" : "";
    }
}

// the drafts of this model, before the other sizes
static void io_plan_drafts(common_params & params, io_meter & meter, const common_io_need & first_need, const common_io_sizes & first) {
    auto & io   = params.io_engine;
    auto & spec = params.speculative;
    io.draft_vocab = io.draft_vocab != COMMON_IO_OFF ? COMMON_IO_ON : COMMON_IO_OFF;
    io.draft_pass  = io.draft_pass  != COMMON_IO_OFF ? COMMON_IO_ON : COMMON_IO_OFF;
    io.draft_depth = io.draft_depth != COMMON_IO_OFF && !spec.has_synth() ? COMMON_IO_ON : COMMON_IO_OFF;
    spec.draft.part_vocab = io.draft_vocab == COMMON_IO_ON;
    spec.draft.one_pass   = io.draft_pass  == COMMON_IO_ON;
    spec.draft.choose     = io.draft_depth == COMMON_IO_ON;

    // other drafters choose their own tokens
    const bool can = !spec.has_synth() && std::all_of(spec.types.begin(), spec.types.end(), [](auto t) {
        return t == COMMON_SPECULATIVE_TYPE_NONE || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
    });
    if (!can || io.draft_copy == 0) {
        io.draft_copy = 0;
        return;
    }
    int64_t bytes = 0, bytes_ram = 0;
    const llama_model * model = meter.model(first);
    const int64_t n_before = spec.need_n_rs_seq();
    if (io.draft_copy < 0 && n_before == 0 && llama_model_is_hybrid(model) && params.n_parallel > 1 && params.kv_unified && !params.ctx_shift && params.n_cache_reuse == 0) {
        io.draft_copy     = 0;
        io.why_draft_copy = "chats that start together could not share their prompt";
        return;
    }
    if (io.draft_copy < 0 && n_before < IO_DRAFT_COPY && (llama_model_is_recurrent(model) || llama_model_is_hybrid(model))) {
        // these models keep something for each token to take back
        common_io_need need;
        spec.draft.n_copy = IO_DRAFT_COPY;
        if (meter.measure(first, need)) {
            for (size_t i = 0; i < need.gpus.size(); i++) {
                bytes += need.gpus[i].context - first_need.gpus[i].context;
            }
            bytes     /= IO_DRAFT_COPY - n_before;
            bytes_ram  = (need.ram_context - first_need.ram_context)/(IO_DRAFT_COPY - n_before);
        }
    }
    int64_t gpu = 0;
    for (ggml_backend_dev_t dev : meter.devs) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        gpu += (int64_t) total;
    }
    const int32_t wish = io.draft_copy;
    io.draft_copy = std::min(common_io_engine_draft_copy(wish, bytes, gpu), common_io_engine_draft_copy(wish, bytes_ram, (int64_t) llama_get_memory_available()));
    if (io.draft_copy == 0) {
        io.why_draft_copy = "this model keeps too much for each token that it takes back";
    }
}

// small sizes for a first look
static const common_io_sizes IO_FIRST = [] {
    common_io_sizes res;
    res.n_ctx    = 512;
    res.n_ubatch = 512;
    return res;
}();

struct common_io_engine_state {
    common_params   params; // as the user gave them
    common_io_wish  wish;
    common_io_model model;
    common_io_pc    pc;
};

// false: the second GPU cannot help, the reason is in io
static bool io_plan(common_params & params, const common_io_wish & wish, io_meter & meter) {
    auto & io = params.io_engine;
    static const common_params standard = common_params();
    const auto & keep = params.moe_cache_fit_keep;
    std::vector<std::string> warnings;
    common_io_need need;
    if (!meter.measure(IO_FIRST, need)) {
        return true;
    }
    const llama_model * model = meter.model(IO_FIRST);

    common_io_model facts;
    const uint32_t n_streams = params.kv_unified ? 1 : std::max(params.n_parallel, 1);
    facts.n_expert      = llama_model_n_expert(model);
    facts.n_expert_used = llama_model_n_expert_used(model);
    facts.n_ctx_train = (uint32_t) std::min<uint64_t>((uint64_t) llama_model_n_ctx_train(model)*n_streams, UINT32_MAX);
    facts.n_ctx_min   = (uint32_t) std::min<uint64_t>((uint64_t) std::max(params.fit_params_min_ctx, 256)*n_streams, UINT32_MAX);
    std::vector<std::string> files = params.model.get_paths();
    if (wish.draft) {
        for (const auto & path : common_base_params_to_speculative(params).model.get_paths()) {
            if (std::find(files.begin(), files.end(), path) == files.end()) {
                files.push_back(path);
            }
        }
    }
    for (const auto & path : files) {
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        facts.file_bytes += ec ? 0 : (int64_t) size;
    }

    common_io_pc pc = io_find_pc(params, meter, nullptr);
    pc.drive = pc.gpus.size() == 1;
    for (const auto & path : params.model.get_paths()) {
        // there are no experts in a FITQ file
        pc.drive = pc.drive && (path == io.fixed_file || io_drive_ok(path));
    }
    pc.kv_drive = pc.gpus.size() == 1 ? io_kv_drive(io.kv_dir.empty() ? "/var/tmp" : io.kv_dir, pc.kv_why) : -1;
    if (pc.gpus.size() != 1) {
        pc.kv_why = "it needs one GPU";
    }
    io.why_gemv = pc.gemv ? "" : "no GPU here has tuned kernels";
    if (io.gemv == COMMON_IO_ON && !pc.gemv) {
        warnings.push_back("gemv=on is not possible, it is off: " + io.why_gemv);
    }
    io.gemv = io.gemv != COMMON_IO_OFF && pc.gemv ? COMMON_IO_ON : COMMON_IO_OFF;
    io.why_gemm = io.why_gemv;
    if (io.gemm == COMMON_IO_ON && !pc.gemv) {
        warnings.push_back("gemm=on is not possible, it is off: " + io.why_gemm);
    }
    io.gemm = io.gemm != COMMON_IO_OFF && pc.gemv ? COMMON_IO_ON : COMMON_IO_OFF;
    io.fuse = io.fuse != COMMON_IO_OFF ? COMMON_IO_ON : COMMON_IO_OFF;
    io.why_replay = pc.replay ? "" : "no GPU here can do it";
    if (io.replay == COMMON_IO_ON && !pc.replay) {
        warnings.push_back("replay=on is not possible, it is off: " + io.why_replay);
    }
    io.replay = io.replay != COMMON_IO_OFF && pc.replay ? COMMON_IO_ON : COMMON_IO_OFF;
    io.short_list = io.short_list != COMMON_IO_OFF ? COMMON_IO_ON : COMMON_IO_OFF;
    params.sampling.short_list = io.short_list == COMMON_IO_ON;

    // the chats share the copied tokens, each needs its scores
    const int32_t n_outputs = params.n_outputs_max, n_outputs_per_seq = params.n_outputs_max_per_seq;
    const auto set_copy = [&](int32_t n) {
        // a batch holds them, a ubatch two more
        n = std::min({ n, params.n_batch - params.n_parallel, std::min(params.n_batch, params.n_ubatch) - 2 });
        n = std::max(n, 0);
        io.draft_copy = params.speculative.draft.n_copy = n;
        if (n_outputs > 0) {
            params.n_outputs_max         = std::max(n_outputs, std::min(params.n_batch, params.n_parallel + n));
            params.n_outputs_max_per_seq = std::max(n_outputs_per_seq, 1 + n);
        }
    };
    const bool copy_auto = io.draft_copy < 0;
    io.must_draft_copy = !copy_auto;
    io_plan_drafts(params, meter, need, IO_FIRST);
    set_copy(io.draft_copy);

    // cpu-share: a share given by hand stays
    if (keep.cpu_share) {
        io.why_cpu_share = "given by hand (--moe-cache-cpu-share)";
        io.cpu_share = params.moe_cache_cpu_share > 0.0f ? COMMON_IO_ON : COMMON_IO_OFF;
    } else {
        const bool wanted = io.cpu_share == COMMON_IO_ON;
        params.moe_cache_cpu_share = common_io_engine_cpu_share(io, pc, io.why_cpu_share);
        if (wanted && params.moe_cache_cpu_share == 0.0f) {
            warnings.push_back("cpu-share=on is not possible, it is off: " + io.why_cpu_share);
        }
        io.cpu_share = params.moe_cache_cpu_share > 0.0f ? COMMON_IO_ON : COMMON_IO_OFF;
    }
    // the most that the trial can choose, with its memory
    io.cpu_batch = params.moe_cache_cpu_share > 0.0f ? 512 : 0;

    const auto decide = [&]() {
        return common_io_engine_decide(wish, pc, facts, [&](const common_io_sizes & s, common_io_need & n) { return meter.measure(s, n); });
    };
    common_io_plan plan = decide();
    if (io.second_dev != nullptr) {
        const auto & sizes = plan.sizes;
        const std::string why = !plan.idle.empty() ? plan.idle : wish.io.lookup_gpu == COMMON_IO_ON ? "it needs lookup=cpu" :
            !sizes.prefetch_token ? "it needs prefetch-token" : sizes.mapped || sizes.expert_ram > 0 ? "it needs all the experts in pinned RAM" : "";
        if (!why.empty()) {
            io.why_second_gpu = why;
            io.idle           = plan.idle;
            return false;
        }
    }
    for (const auto & text : warnings) {
        IO_WRN("%s", text.c_str());
    }
    if (copy_auto && io.draft_copy > 0 && wish.n_ubatch == 0 && plan.idle.empty() && plan.sizes.n_ubatch < 4096) {
        // larger batches help every prompt, copies only some texts
        const int32_t n_copy = io.draft_copy;
        set_copy(0);
        common_io_plan other = decide();
        if (other.idle.empty() && other.sizes.n_ubatch > plan.sizes.n_ubatch && other.sizes.n_ctx >= plan.sizes.n_ctx) {
            plan = std::move(other);
            io.why_draft_copy = string_format("its GPU memory allows batches of %u tokens", plan.sizes.n_ubatch);
        } else {
            set_copy(n_copy);
        }
    }

    // Linux moves pages that the GPU reads: each stops it
    if (const int64_t in_ram = !plan.sizes.mapped ? plan.need.experts : plan.sizes.expert_ram; plan.idle.empty() && pc.ram > 0 && in_ram > 0 && 4*in_ram >= pc.ram) {
        if (pc.vm_compact_bg > 0) {
            IO_WRN("Linux compacts the RAM in the background (vm.compaction_proactiveness=%d) and moves pages that the GPU reads, "
                   "each move stops the GPU, at times for seconds: 0 avoids it", pc.vm_compact_bg);
        }
        if (pc.vm_move_locked == 1) {
            IO_WRN("%s", plan.sizes.ram_lock ? "Linux also moves locked pages (vm.compact_unevictable_allowed=1): 0 keeps the locked experts in place"
                                             : "the experts are not locked in RAM: Linux can swap or move them while the GPU reads them");
        }
    }

#if defined(__linux__)
    // for good: later buffers would make Linux swap as well
    if (plan.idle.empty() && plan.sizes.small_pages && prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) == 0) {
        IO_INF("no huge pages, loading takes some seconds longer: only %s of RAM are free in blocks of 2 MiB, Linux could swap to make more",
            size_str(pc.ram_huge).c_str());
    }
#endif

    io.state                = std::make_shared<common_io_engine_state>(common_io_engine_state { params, wish, facts, pc });
    io.planned              = true;
    io.lowering             = params.fit_params;
    io.must_kv_paging       = io.kv_paging       == COMMON_IO_ON;
    io.must_prefetch_token  = io.prefetch_token  == COMMON_IO_ON;
    io.must_second_gpu      = io.second_gpu      == COMMON_IO_ON;
    io.must_prefetch_prompt = io.prefetch_prompt == COMMON_IO_ON;
    io.idle                 = plan.idle;
    io.ram_cap              = plan.idle.empty() ? plan.ram_cap : 0;
    io.why_kv_paging        = plan.why_kv_paging;
    io.why_prefetch_token   = plan.why_prefetch_token;
    io.why_prefetch_prompt  = plan.why_prefetch_prompt;
    io.why_ram_lock         = plan.why_ram_lock;
    if (plan.idle.empty()) {
        io_apply(params, plan.sizes, wish);
        params.fit_params    = false; // the sizes are chosen, also those of --moe-cache-fit
        params.moe_cache_fit = false;
        params.cache_ram_mib = params.cache_ram_mib == 0 ? 0 : (int32_t) (plan.sizes.prompt_ram/MiB);
        if (plan.sizes.mapped) {
            params.load_mode = LLAMA_LOAD_MODE_MMAP;
        } else if (!wish.load_mode) {
            // without direct I/O the next start is fast
            params.load_mode = plan.sizes.direct_io ? LLAMA_LOAD_MODE_DIRECT_IO : LLAMA_LOAD_MODE_NONE;
        }
    } else {
        params.moe_cache_size = (size_t) plan.sizes.cache;
        io.kv_paging          = COMMON_IO_OFF;
        io.prefetch_token     = COMMON_IO_OFF;
        io.prefetch_prompt    = COMMON_IO_OFF;
        io.lookup_gpu         = COMMON_IO_OFF;
        io.expert_ram         = 0;
        io.expert_cached      = 0;
        io.fixed_bits         = 0;
        // 1: measured with the final context, -1: what is free decides
        io.kv_windows         = !plan.sizes.kv_windows ? 0 : plan.whole && (wish.n_ctx > 0 || wish.no_lowering) ? 1 : -1;
        if (plan.reset) {
            params.n_ctx        = 0;
            params.n_ubatch     = standard.n_ubatch;
            params.n_gpu_layers = standard.n_gpu_layers;
            params.fit_params   = true;
            std::fill(params.tensor_buft_overrides.begin(), params.tensor_buft_overrides.end(), llama_model_tensor_buft_override { nullptr, nullptr });
        }
    }
    for (const auto & text : plan.warnings) {
        IO_WRN("%s", text.c_str());
    }
    for (size_t i = 0; i < plan.need.gpus.size(); i++) {
        const auto & g = plan.need.gpus[i];
        LOG_TRC("io-engine: planned for %s with the draft context: model %" PRId64 " MiB, context %" PRId64 ", compute buffers %" PRId64 ", expert cache %" PRId64 "\n", ggml_backend_dev_name(meter.devs[i]),
            g.model/MiB, g.context/MiB, g.compute/MiB, plan.sizes.cache/MiB);
    }
    return true;
}

// locks the private memory in use, but no mapped files,
// and returns how much of this process is locked now
static int64_t io_lock_memory() {
    int64_t res = 0;
#if defined(__linux__) && defined(MLOCK_ONFAULT)
    std::vector<std::pair<uintptr_t, uintptr_t>> areas;
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);) {
        uintptr_t first, last;
        unsigned long inode;
        char perms[5];
        if (sscanf(line.c_str(), "%" SCNxPTR "-%" SCNxPTR " %4s %*s %*s %lu", &first, &last, perms, &inode) == 4 &&
                inode == 0 && strcmp(perms, "rw-p") == 0) {
            areas.push_back({ first, last });
        }
    }
    for (const auto & area : areas) {
        mlock2((void *) area.first, area.second - area.first, MLOCK_ONFAULT); // unused pages when they are used
    }
    std::ifstream sums("/proc/self/smaps_rollup");
    for (std::string line; std::getline(sums, line);) {
        long long kib;
        if (sscanf(line.c_str(), "Locked: %lld", &kib) == 1) {
            res = kib*1024;
        }
    }
#endif
    return res;
}

void common_io_engine_settle(const common_params & params, const std::vector<llama_context *> & ctxs) {
    const auto & io = params.io_engine;
    if (!io.reveries || !io.idle.empty()) {
        return;
    }
    for (llama_context * ctx : ctxs) {
        if (ctx != nullptr) {
            llama_io_engine_settle(ctx);
        }
    }
    if (io.ram_lock == COMMON_IO_ON) {
        IO_INF("%s of this process locked in RAM", size_str(io_lock_memory()).c_str());
    }
}

// a GPU that cannot multiply with FITQ weights, or nullptr. The
// CPU would have to do it, and that is slow
static ggml_backend_dev_t io_no_fitq(const std::vector<ggml_backend_dev_t> & devs) {
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * w  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_FQ4, 512, 512);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 512, 1);
    ggml_tensor * op = ggml_mul_mat_ext(ctx.get(), w, x, ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 512), nullptr);
    for (ggml_backend_dev_t dev : devs) {
        const auto type = dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
        if ((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) && !ggml_backend_dev_supports_op(dev, op)) {
            return dev;
        }
    }
    return nullptr;
}

// what is wrong with a file of llama-fitq for this model
static std::string io_check_fitq(const std::string & path_model, const std::string & path) {
    struct content {
        ggml_context_ptr ctx;
        gguf_context_ptr gguf;
        bool open(const std::string & name) {
            ggml_context * c = nullptr;
            gguf.reset(gguf_init_from_file(name.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ &c }));
            ctx.reset(c);
            return gguf != nullptr;
        }
    };
    content file;
    std::error_code ec;
    const uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec || !file.open(path)) {
        return "it cannot be read";
    }
    const int64_t version = gguf_find_key(file.gguf.get(), "fitq.version");
    if (version < 0) {
        return "llama-fitq did not make it";
    }
    if (gguf_get_kv_type(file.gguf.get(), version) != GGUF_TYPE_UINT32 || gguf_get_val_u32(file.gguf.get(), version) != 1) {
        return "it needs a newer version";
    }

    // the model can be in several files
    std::map<std::string, std::array<int64_t, GGML_MAX_DIMS>> shapes;
    std::string prefix(4096, '\0');
    int n_files = 1;
    for (int i = 0; i < n_files; i++) {
        std::string name = path_model;
        if (i > 0) {
            name.assign(4096, '\0');
            llama_split_path(name.data(), name.size(), prefix.c_str(), i, n_files);
        }
        content model;
        if (!model.open(name)) {
            return ""; // loading the model gives the error message
        }
        const int64_t key = gguf_find_key(model.gguf.get(), "split.count");
        if (i == 0 && key >= 0 && gguf_get_kv_type(model.gguf.get(), key) == GGUF_TYPE_UINT16) {
            n_files = gguf_get_val_u16(model.gguf.get(), key);
            if (n_files > 1 && llama_split_prefix(prefix.data(), prefix.size(), path_model.c_str(), 0, n_files) == 0) {
                return "";
            }
        }
        for (const char * k : { "general.architecture", "general.name" }) {
            const int64_t a = gguf_find_key(file.gguf.get(), k);
            const int64_t b = gguf_find_key(model.gguf.get(), k);
            if (i == 0 && a >= 0 && gguf_get_kv_type(file.gguf.get(), a) != GGUF_TYPE_STRING) {
                return "it is damaged";
            }
            if (i == 0 && a >= 0 && b >= 0 && gguf_get_kv_type(model.gguf.get(), b) == GGUF_TYPE_STRING && std::strcmp(gguf_get_val_str(file.gguf.get(), a), gguf_get_val_str(model.gguf.get(), b)) != 0) {
                return std::string("it was made for ") + gguf_get_val_str(file.gguf.get(), a);
            }
        }
        const char * rotated = "prism.hadamard.version";
        if (i == 0 && gguf_find_key(file.gguf.get(), rotated) >= 0 && gguf_find_key(model.gguf.get(), rotated) >= 0) {
            return "the model has rotated weights of its own";
        }
        for (ggml_tensor * t = ggml_get_first_tensor(model.ctx.get()); t; t = ggml_get_next_tensor(model.ctx.get(), t)) {
            std::copy(t->ne, t->ne + GGML_MAX_DIMS, shapes[t->name].begin());
        }
    }
    std::ifstream data(path, std::ios::binary);
    for (ggml_tensor * t = ggml_get_first_tensor(file.ctx.get()); t; t = ggml_get_next_tensor(file.ctx.get(), t)) {
        const int64_t id = gguf_find_tensor(file.gguf.get(), t->name);
        if (gguf_get_data_offset(file.gguf.get()) + gguf_get_tensor_offset(file.gguf.get(), id) + ggml_nbytes(t) > size) {
            return "it is not complete";
        }
        const std::string name = t->name;
        const auto it = shapes.find(name);
        const bool is_scale = name.size() > 6 && name.compare(name.size() - 6, 6, ".scale") == 0;
        if (it == shapes.end() ? !is_scale : !std::equal(t->ne, t->ne + GGML_MAX_DIMS, it->second.begin())) {
            return "the model has no " + name + " of this size";
        }
        if (is_scale && t->type == GGML_TYPE_F32) {
            // --check-tensors would stop at these
            std::vector<float> scale(ggml_nelements(t));
            data.seekg((std::streamoff) (gguf_get_data_offset(file.gguf.get()) + gguf_get_tensor_offset(file.gguf.get(), id)));
            data.read((char *) scale.data(), (std::streamsize) ggml_nbytes(t));
            if (!data || std::any_of(scale.begin(), scale.end(), [](float x) { return !std::isfinite(x); })) {
                return "it is damaged";
            }
        }
    }

    // the matrices with rotated inputs: the loader looks at them
    // only after it has read all the data
    const auto list = [&](const char * name, gguf_type type) {
        const int64_t key = gguf_find_key(file.gguf.get(), name);
        return key >= 0 && gguf_get_kv_type(file.gguf.get(), key) == GGUF_TYPE_ARRAY && gguf_get_arr_type(file.gguf.get(), key) == type ? key : -1;
    };
    const int64_t names  = list("prism.hadamard.weight_names", GGUF_TYPE_STRING);
    const int64_t widths = list("prism.hadamard.sign_widths",  GGUF_TYPE_INT32);
    const int64_t block  = gguf_find_key(file.gguf.get(), "prism.hadamard.block_size");
    for (size_t i = 0; names >= 0 && i < gguf_get_arr_n(file.gguf.get(), names); i++) {
        const ggml_tensor * w = ggml_get_tensor(file.ctx.get(), gguf_get_arr_str(file.gguf.get(), names, i));
        if (!w || widths < 0 || block < 0 || gguf_get_kv_type(file.gguf.get(), block) != GGUF_TYPE_UINT32) {
            return "it is damaged";
        }
        const int32_t * n = (const int32_t *) gguf_get_arr_data(file.gguf.get(), widths);
        const uint32_t  b = gguf_get_val_u32(file.gguf.get(), block);
        if (b == 0 || w->ne[0]%b != 0 || std::find(n, n + gguf_get_arr_n(file.gguf.get(), widths), w->ne[0]) == n + gguf_get_arr_n(file.gguf.get(), widths)) {
            return "it is damaged";
        }
    }
    return "";
}

std::vector<std::string> common_io_engine_rebar(const common_params_io_engine & io, const std::vector<std::string> & gpus) {
    if (!io.reveries || io.replay == COMMON_IO_OFF || gpus.empty()) {
        return {};
    }
    const std::string line(72, '*');
    std::vector<std::string> res = {
        line,
        "WARNING: reveries does not work on this PC. It stops here.",
        "",
        "Resizable BAR is off: the CPU cannot write to the memory of",
    };
    for (const auto & gpu : gpus) {
        res.push_back("  " + gpu);
    }
    const std::vector<std::string> help = {
        "",
        "To switch it on, open the BIOS setup of the PC:",
        "  Above 4G Decoding: enabled",
        "  Resizable BAR (also Re-Size BAR, Smart Access Memory): enabled",
        "  CSM: disabled (your system must be installed for UEFI)",
        "Under WSL it is always off: use Linux without Windows.",
        "",
        "Without Resizable BAR, these work:",
        "  --io-engine genesis               plain llama.cpp",
        "  --io-engine reveries,replay=off   slower, HIP launches the kernels",
        line,
    };
    res.insert(res.end(), help.begin(), help.end());
    return res;
}

// GPUs that replay graphs, but the CPU cannot write to them
static std::vector<std::string> io_no_rebar(const std::vector<ggml_backend_dev_t> & devs) {
    std::vector<std::string> res;
    for (ggml_backend_dev_t dev : devs) {
        const auto has = [&](const char * name) {
            auto * get = (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), name);
            return get != nullptr && get(dev);
        };
        if (has("ggml_backend_dev_replay") && !has("ggml_backend_dev_rebar")) {
            res.push_back(string_format("%s (%s)", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev)));
        }
    }
    return res;
}

bool common_io_engine_plan(common_params & params) {
    auto & io = params.io_engine;
    for (const auto & text : io.warnings) {
        IO_WRN("%s", text.c_str());
    }
    io.warnings.clear();
    if (!io.reveries || io.planned) {
        return true;
    }
    const int64_t t0 = ggml_time_us();

    // first, genesis gets the options as they are
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        IO_WRN("%s", "reveries does not work with --split-mode tensor, genesis is used");
        io = {};
        return true;
    }

    if (params.no_host) {
        IO_WRN("%s", "--no-host is not used: reveries needs the experts in pinned memory, where the GPU can copy them from");
        params.no_host = false;
    }

    // llama.cpp keeps a draft and two more tokens in one ubatch
    const int32_t n_draft = (int32_t) params.speculative.need_n_rs_seq();
    if (n_draft > 0 && std::min(params.n_batch, params.n_ubatch) < n_draft + 2) {
        IO_WRN("--batch-size and --ubatch-size are too small for drafts of %d tokens, %d is used", n_draft, n_draft + 2);
        params.n_batch  = std::max(params.n_batch,  n_draft + 2);
        params.n_ubatch = std::max(params.n_ubatch, n_draft + 2);
    }

    if (!io.fixed_file.empty()) {
        const std::string why = io_check_fitq(params.model.path, io.fixed_file);
        if (why.empty()) {
            params.model.shards.push_back(io.fixed_file);
        } else {
            IO_WRN("fixed-weights: %s is not used, %s", io.fixed_file.c_str(), why.c_str());
            io.fixed_file.clear();
        }
    }

    static const common_params standard = common_params();
    const auto & keep = params.moe_cache_fit_keep;
    common_io_wish wish;
    wish.n_ctx            = std::max(params.n_ctx, 0);
    wish.n_batch          = keep.n_batch  || params.n_batch  != standard.n_batch  ? params.n_batch  : 0;
    wish.n_ubatch         = keep.n_ubatch || params.n_ubatch != standard.n_ubatch ? params.n_ubatch : 0;
    wish.cache            = (int64_t) params.moe_cache_size;
    wish.placement        = params.n_gpu_layers != standard.n_gpu_layers || (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides[0].pattern != nullptr);
    wish.load_mode        = keep.load_mode && params.load_mode != LLAMA_LOAD_MODE_AUTO;
    wish.mapped           = params.load_mode == LLAMA_LOAD_MODE_MMAP || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    wish.no_lowering      = !params.fit_params;
    wish.prompt_ram       = params.cache_ram_mib < 0 ? 8*GiB : params.cache_ram_mib*MiB;
    wish.prompt_ram_given = params.cache_ram_mib != standard.cache_ram_mib;
    wish.draft            = params.speculative.has_dft() || uses_mtp(params);
    wish.io               = io;

    io_meter meter = { params, wish, {}, {}, 0 };
    common_io_need need;
    if (!meter.measure(IO_FIRST, need)) {
        if (io.fixed_file.empty()) {
            return true; // loading the model gives the error message
        }
        const std::string path = io.fixed_file;
        io.fixed_file.clear();
        wish.io.fixed_file.clear();
        params.model.shards.pop_back();
        meter.reset();
        if (!meter.measure(IO_FIRST, need)) {
            // not because of the file
            io.fixed_file = path;
            params.model.shards.push_back(path);
            return true;
        }
        IO_WRN("fixed-weights: %s is not used, the model cannot be loaded with it", path.c_str());
    }
    if (io_skip_gpus(meter, params)) {
        meter.reset();
        if (!meter.measure(IO_FIRST, need)) {
            return true;
        }
    }
    const std::vector<std::string> stop = common_io_engine_rebar(io, io_no_rebar(meter.devs));
    for (const auto & text : stop) {
        IO_ERR("%s", text.c_str());
    }
    if (!stop.empty()) {
        return false;
    }
    if (ggml_backend_dev_t other = io.fixed_file.empty() ? nullptr : io_no_fitq(meter.devs)) {
        IO_WRN("fixed-weights: %s is not used, %s has no kernels for it", io.fixed_file.c_str(), ggml_backend_dev_name(other));
        io.fixed_file.clear();
        wish.io.fixed_file.clear();
        params.model.shards.pop_back();
        meter.reset();
        if (!meter.measure(IO_FIRST, need)) {
            return true;
        }
    }
    const common_params given = params;
    const io_second second = io_second_gpu(meter, need, params);
    if (second.index >= 0) {
        meter.reset();
    }
    if (!io_plan(params, wish, meter)) {
        const std::string why = io.why_second_gpu;
        const bool alone = io.idle.empty() && second.slow;
        params = given;
        io.second_gpu = COMMON_IO_OFF;
        if (alone) {
            // layers there would wait for the slow link
            io_remove_gpu(second, params);
            IO_WRN("%s (%s) is not used: %s to compute experts, and its link is slow for layers",
                ggml_backend_dev_name(second.dev), ggml_backend_dev_description(second.dev), why.c_str());
        }
        meter.reset();
        io_plan(params, wish, meter);
        io.why_second_gpu = why;
    }
    if (wish.io.second_gpu == COMMON_IO_ON && io.second_dev == nullptr && !io.why_second_gpu.empty()) {
        IO_WRN("second-gpu=on is not possible, it is off: %s", io.why_second_gpu.c_str());
        io.second_gpu = COMMON_IO_OFF;
    }
    LOG_TRC("io-engine: the plan took %.1f s, %d contexts were measured\n", (ggml_time_us() - t0)/1e6, meter.n_measured);
    return true;
}

bool common_io_engine_retry_model(common_params & params) {
    auto & io = params.io_engine;
    if (!io.reveries || !io.planned || !io.lowering || !io.idle.empty() || params.load_mode == LLAMA_LOAD_MODE_MMAP) {
        return false;
    }
    IO_WRN("%s", "the model could not be loaded into pinned memory, trying again with a mapped file (--load-mode mmap): reading prompts is slower then");
    params.load_mode       = LLAMA_LOAD_MODE_MMAP;
    io.prefetch_prompt     = COMMON_IO_OFF;
    io.why_prefetch_prompt = "the experts are not in pinned memory";
    return true;
}

bool common_io_engine_retry_context(common_params & params, llama_context_params & cparams) {
    auto & io = params.io_engine;
    if (!io.reveries || !io.planned) {
        return false;
    }
    if (!io.lowering || !io.idle.empty()) {
        // no plan, or no experts
        if (io.hkv) {
            IO_WRN("%s", "hkv is off: the context could not be created with it");
            io.hkv = false;
            io.n_retry++;
            cparams.io_engine = common_io_engine_to_llama(io);
            return true;
        }
        if (io.n_retry > 0 && io.lowering && params.n_ctx == 0 && cparams.n_ctx > 8192) {
            // chosen for a smaller KV cache
            cparams.n_ctx /= 2;
            IO_WRN("the context could not be created, trying again with --ctx-size %u", cparams.n_ctx);
            return true;
        }
        return false;
    }
    if (io.state && io.n_retry++ < 3) {
        // GPU memory is missing: plan again
        const auto & st = *io.state;
        common_params again = st.params;
        IO_WRN("%s", "the context could not be created, its sizes are chosen again");
        common_io_wish wish = st.wish;
        wish.io.fixed_bits = io.fixed_bits; // the model has them by now
        if (io.hkv && io.n_retry == 3) { // its rows need pinned memory
            IO_WRN("%s", "hkv is off: the context could not be created with it");
            io.hkv = wish.io.hkv = again.io_engine.hkv = false;
        }
        io_meter meter = { again, wish, {}, {}, 0 };
        common_io_sizes first;
        first.n_ctx       = 512;
        first.n_ubatch    = 512;
        first.experts_ram = true;
        first.fixed_bits  = io.fixed_bits;
        common_io_need need;
        if (meter.measure(first, need)) {
            common_io_pc pc = io_find_pc(again, meter, &need);
            pc.ram      = st.pc.ram; // the experts are in there by now
            pc.drive    = st.pc.drive;
            pc.kv_drive = io.n_retry == 1 ? st.pc.kv_drive : -1; // it can be the file
            pc.kv_why   = io.n_retry == 1 ? st.pc.kv_why   : "the context could not be created with it";
            const common_io_plan plan = common_io_engine_decide(wish, pc, st.model, [&](const common_io_sizes & s, common_io_need & n) { return meter.measure(s, n); });
            if (plan.idle.empty()) {
                const int64_t expert_ram    = io.expert_ram;
                const int64_t expert_cached = io.expert_cached;
                io_apply(params, plan.sizes, wish);
                io.expert_ram          = expert_ram;
                io.expert_cached       = expert_cached;
                io.ram_cap             = plan.ram_cap;
                io.why_prefetch_prompt = plan.why_prefetch_prompt;
                if (params.load_mode == LLAMA_LOAD_MODE_MMAP && expert_ram == 0) {
                    io.prefetch_prompt = COMMON_IO_OFF;
                }
                for (const auto & text : plan.warnings) {
                    IO_WRN("%s", text.c_str());
                }
                cparams.n_ctx          = params.n_ctx;
                cparams.n_batch        = params.n_batch;
                cparams.n_ubatch       = params.n_ubatch;
                cparams.moe_cache_size = params.moe_cache_size;
                cparams.io_engine      = common_io_engine_to_llama(io);
                return true;
            }
        }
    }
    std::string what;
    if (params.moe_cache_size > (size_t) 512*MiB) {
        params.moe_cache_size = std::max<size_t>(params.moe_cache_size/2, (size_t) 256*MiB);
        what = string_format("--moe-cache-mib %zu", params.moe_cache_size/MiB);
    } else if (io.prefetch_prompt != COMMON_IO_OFF) {
        io.prefetch_prompt     = COMMON_IO_OFF;
        io.why_prefetch_prompt = "two layers of experts do not fit in the GPU memory beside the rest";
        what = "prefetch-prompt=off";
    } else if (params.n_ubatch > 512) {
        params.n_ubatch /= 2;
        what = string_format("--ubatch-size %d", params.n_ubatch);
    } else if (params.n_ctx > 8192) {
        params.n_ctx /= 2;
        what = string_format("--ctx-size %d", params.n_ctx);
    } else {
        return false;
    }
    IO_WRN("the context could not be created, trying again with %s", what.c_str());
    cparams.n_ctx          = params.n_ctx;
    cparams.n_ubatch       = params.n_ubatch;
    cparams.moe_cache_size = params.moe_cache_size;
    cparams.io_engine      = common_io_engine_to_llama(io);
    return true;
}

void common_io_engine_report(const common_params & params, const llama_context * ctx) {
    const auto & io = params.io_engine;
    if (!io.reveries) {
        return;
    }
    const std::string gemv = io.gemv != COMMON_IO_OFF ? "decode kernels tuned for the GPU" : io.why_gemv.empty() ? "off" : "off: " + io.why_gemv;
    const std::string gemm = io.gemm != COMMON_IO_OFF ? "prompt kernels tuned for the GPU" : io.why_gemm.empty() ? "off" : "off: " + io.why_gemm;
    const char * fuse = io.fuse == COMMON_IO_OFF ? "off: switched off" : "products with a bias and softplus also for two tokens, the expert activations";
    const std::string replay = io.replay != COMMON_IO_OFF ? "the GPU gets a graph as one buffer of commands" : io.why_replay.empty() ? "off" : "off: " + io.why_replay;
    auto share_str = [&](bool prompts) {
        return params.moe_cache_cpu_share > 0.0f ? string_format("%.2f, %s: the CPU computes the missing experts%s", (double) params.moe_cache_cpu_share,
            io.why_cpu_share.c_str(), prompts ? " while writing and in short prompts, long ones copy them" : ", and reads prompts too") : "off: " + io.why_cpu_share;
    };
    const llama_io_engine_info info = llama_get_io_engine_info(ctx);
    auto kv_heads = [&]() {
        if (io.kv_heads.empty()) {
            return;
        }
        if (info.kv_heads_cut + info.kv_heads_small > 0) {
            const std::string host = info.kv_heads_host > 0 ? ", up to " + size_str((int64_t) info.kv_heads_host) + " in RAM" : "";
            IO_WRN("  %-16s of %u KV heads, %u have fewer bits and %u only their last tokens on the GPU: %s instead of %s%s. The answers change a little", "kv-heads", info.kv_heads, info.kv_heads_small,
                info.kv_heads_cut, size_str((int64_t) info.kv_heads_device).c_str(), size_str((int64_t) info.kv_heads_full).c_str(), host.c_str());
        } else if (!info.why_kv_heads.empty()) {
            IO_WRN("  %-16s off: %s", "kv-heads", info.why_kv_heads.c_str());
        } else {
            IO_INF("  %-16s measures what each head needs: in prompts, %u of the tokens after the first %u are enough. %s keeps it for the next start", "kv-heads",
                info.kv_heads_left, info.kv_heads_first, io.kv_heads.c_str());
        }
    };
    auto hkv = [&]() {
        if (!io.hkv) {
            return;
        }
        if (info.kv_recall > 0) {
            IO_WRN("  %-16s the KV cache is in RAM in 8 bits (%s), and on the GPU in 5 and 4 bits (%s). while writing, tokens with more than 1/%u of the attention of a head are read from RAM. The answers change a little", "hkv",
                size_str((int64_t) info.kv_recall_host).c_str(), size_str((int64_t) info.kv_recall_device).c_str(), info.kv_recall);
        } else {
            IO_WRN("  %-16s off: %s", "hkv", info.why_kv_recall.c_str());
        }
    };
    const auto fixed_weights = [&]() {
        if (info.fixed_tensors > 0) {
            IO_WRN("  %-16s %s, %d matrices that every token needs take %s instead of %s%s: the answers change a little", "fixed-weights",
                io.fixed_bits > 0 ? string_format("q%d", io.fixed_bits).c_str() : "from another file", info.fixed_tensors,
                size_str((int64_t) info.fixed_bytes).c_str(), size_str((int64_t) info.fixed_bytes_file).c_str(), io.fixed_bits > 0 ? string_format(" (%.1f s)", info.fixed_seconds).c_str() : "");
        } else {
            IO_INF("  %-16s as in the file%s", "fixed-weights", io.fixed_bits > 0 ? string_format(", q%d makes none of them smaller", io.fixed_bits).c_str() : "");
        }
    };
    if (!io.idle.empty()) {
        IO_INF("reveries has nothing to move: %s", io.idle.c_str());
        if (info.fixed_tensors > 0) {
            fixed_weights();
        }
        hkv();
        kv_heads();
        IO_INF("  %-16s %s", "gemv", gemv.c_str());
        IO_INF("  %-16s %s", "gemm", gemm.c_str());
        IO_INF("  %-16s %s", "fuse", fuse);
        IO_INF("  %-16s %s", "replay", replay.c_str());
        IO_INF("  %-16s %s", "short-list", io.short_list != COMMON_IO_OFF ? "the list of candidates starts without what top-k or min-p remove" : "off: switched off");
        IO_INF("  %-16s %s", "cpu-share", share_str(false).c_str());
        return;
    }
    int64_t kv_ram = 0;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        kv_ram += ggml_backend_buft_is_host(buft) ? (int64_t) mb.context : 0;
    }
    int64_t lent = 0;
    int64_t cache = 0;
    const llama_model * model = llama_get_model(ctx);
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        lent  += (int64_t) llama_get_moe_cache_borrow_size(ctx, llama_model_get_device(model, i));
        cache += (int64_t) llama_get_moe_cache_size(ctx, llama_model_get_device(model, i));
    }

    // a part that was planned can still fail
    auto line = [](const char * name, bool on, const std::string & text, const std::string & why_plan, const std::string & why_now, bool must) {
        if (on) {
            IO_INF("  %-16s on%s", name, text.empty() ? "" : (", " + text).c_str());
        } else if (!why_now.empty() && must) {
            IO_WRN("  %-16s off: %s", name, why_now.c_str());
        } else if (!why_now.empty()) {
            IO_INF("  %-16s off: %s", name, why_now.c_str());
        } else {
            IO_INF("  %-16s off: %s", name, why_plan.empty() ? "switched off" : why_plan.c_str());
        }
    };
    IO_INF("%s", "reveries runs:");
    IO_INF("  %-16s %s, the most used ones in %s of GPU memory%s", "experts", size_str((int64_t) info.expert_bytes).c_str(), size_str(cache).c_str(),
        lent > 0 ? (", and in " + size_str(lent) + " of the compute buffer while writing").c_str() : "");
    fixed_weights();
    if (io.expert_ram > 0) {
        if (info.expert_ram > 0) {
            const int64_t ram    = (int64_t) info.expert_ram;
            const int64_t cached = (int64_t) info.expert_cached;
            const std::string more = cached > 0 ? " that the GPU driver can pin, " + size_str(cached) + " more in the file cache" : "";
            IO_INF("  %-16s %s", "expert-ram", ram < (int64_t) info.expert_bytes ? (size_str(ram) + more + (ram + cached < (int64_t) info.expert_bytes ? ", the others are read from the drive" : "")).c_str() : "all");
        } else {
            IO_WRN("  %-16s the system keeps in RAM what fits: %s", "expert-ram", info.why_expert_ram.c_str());
        }
    } else {
        IO_INF("  %-16s %s", "expert-ram", params.load_mode == LLAMA_LOAD_MODE_MMAP ? "the system keeps in RAM what fits" : "all");
    }
    if (io.ram_lock != COMMON_IO_ON) {
        IO_INF("  %-16s off: %s", "ram-lock", io.why_ram_lock.empty() ? "switched off" : io.why_ram_lock.c_str());
    } else if (info.ram_locked > 0) {
        IO_INF("  %-16s %s of experts locked in RAM", "ram-lock", size_str((int64_t) info.ram_locked).c_str());
    } else {
        IO_WRN("  %-16s the system did not lock the experts in RAM, see the warning above", "ram-lock");
    }
    if (io.ram_cap > 0) {
        const int64_t experts = (int64_t) (info.expert_ram > 0 ? info.expert_ram + info.expert_cached : info.expert_host);
        IO_INF("  %-16s %s of %s: the experts and the KV cache in RAM%s", "ram-max", size_str(experts + kv_ram).c_str(), size_str(io.ram_cap).c_str(),
            io.ram_max > 0 ? ", given by hand" : "");
    } else {
        IO_INF("  %-16s off: %s", "ram-max", io.ram_max == 0 ? "switched off, sizes that are given can take more than the free RAM" : "the RAM of the PC is not known");
    }
    std::string early;
    if (info.n_layer_known > 0) {
        early = string_format("%d layers know their experts before the attention", info.n_layer_known);
    }
    if (info.n_layer_guess > 0) {
        early += string_format("%s%d layers guess them there", early.empty() ? "" : ", ", info.n_layer_guess);
    }
    if (info.n_layer_known > 0) {
        early += info.prefetch_post ? ", the CPU gets them from within the graph" : ", the CPU gets them between two graphs";
    }
    line("prefetch-token",  info.prefetch_token,  early, io.why_prefetch_token, info.why_prefetch_token, io.must_prefetch_token);
    if (io.second_dev != nullptr || io.must_second_gpu || llama_model_n_devices(llama_get_model(ctx)) > 1) {
        const std::string name = io.second_dev != nullptr ? string_format("%s (%s) keeps %d experts that the first GPU misses, and computes them: %s",
            ggml_backend_dev_name(io.second_dev), ggml_backend_dev_description(io.second_dev), info.second_slots, io.why_second_gpu.c_str()) : "";
        line("second-gpu", info.second_slots > 0, name, io.second_dev == nullptr ? io.why_second_gpu : "", info.why_second_gpu, io.must_second_gpu);
    }
    line("prefetch-prompt", info.prefetch_prompt, string_format("%s at a time, batches of %u tokens", io.one_tensor ? "one expert tensor" : io.two_layers ? "two layers" : "one layer", llama_n_ubatch(ctx)), io.why_prefetch_prompt, info.why_prefetch_prompt, io.must_prefetch_prompt);
    const std::string kv_file = info.kv_slots > 0 ? string_format(", %u of %u entries per layer, the others in a file in %s", info.kv_slots, info.kv_rows, info.kv_dir.c_str()) : "";
    line("kv-paging",       info.kv_paging, string_format("room for %u tokens, %s of it in RAM%s", llama_n_ctx(ctx), size_str(kv_ram).c_str(), kv_file.c_str()), io.why_kv_paging, info.why_kv_paging, io.must_kv_paging);
    hkv();
    kv_heads();
    IO_INF("  %-16s %s%s", "lookup", info.lookup_device ? "gpu" : "cpu", io.lookup_both && io.tune && params.warmup ? ", the trial after loading also tries the other" : "");
    IO_INF("  %-16s %s", "gemv", gemv.c_str());
    IO_INF("  %-16s %s", "gemm", gemm.c_str());
    IO_INF("  %-16s %s", "fuse", fuse);
    IO_INF("  %-16s %s", "replay", replay.c_str());
    IO_INF("  %-16s %s", "short-list", io.short_list != COMMON_IO_OFF ? "the list of candidates starts without what top-k or min-p remove" : "off: switched off");
    IO_INF("  %-16s %s", "cpu-share", share_str(info.prefetch_prompt).c_str());
    if (!io.why_draft_copy.empty()) {
        IO_INF("  %-16s off: %s", "draft-copy", io.why_draft_copy.c_str());
    }
    if (io.cache_routing > 0.0f) {
        IO_WRN("  %-16s %g%%: the answers are not those of the model", "cache-routing", 100.0*io.cache_routing);
    } else if (io.cache_routing_max > 0.0f) {
        IO_INF("  %-16s off, the trial after loading tries up to %g%%", "cache-routing", 100.0*io.cache_routing_max);
    }
    IO_INF("same as: --io-engine %s --ctx-size %u --batch-size %u --ubatch-size %u --moe-cache-mib %zu --load-mode %s --cache-ram %d", common_io_engine_str(io).c_str(),
        llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), params.moe_cache_size/MiB, llama_load_mode_name(params.load_mode), params.cache_ram_mib);
}

// natural text for the trial
static const char * tune_text =
    "The old lighthouse keeper climbed the spiral stairs every evening, counting the steps as his father had taught him. "
    "From the top he could see the fishing boats coming home, their lamps swinging over the dark water, and the long line "
    "of the coast where the village lay. He wrote the weather in a thick notebook: the wind, the clouds, the height of the "
    "waves, and the names of the boats that passed. In winter the storms came from the west and shook the glass of the "
    "lantern room, but the light never went out. Children from the village sometimes visited him on Sundays. He showed "
    "them how the great lens turned, how the oil was kept clean, and how a ship could find its way by counting the flashes. "
    "Years later, when the light was made automatic, he kept climbing the stairs, because the sea still needed someone to watch it.";

// other topics need other experts
static const char * tune_topics[] = {
    ("\n\n```cpp\nstatic size_t lower_bound(const std::vector<int> & v, int x) {\n    size_t lo = 0, hi = v.size();\n    while (lo < hi) {\n"
    "        const size_t mid = (lo + hi)/2;\n        if (v[mid] < x) { lo = mid + 1; } else { hi = mid; }\n    }\n    return lo;\n}\n```\n"),
    "\n\nLe march\u00e9 ouvre \u00e0 sept heures. Les marchands d\u00e9chargent les pommes et les poireaux, et la place se remplit peu \u00e0 peu de voix et d'odeurs.\n",
    "\n\n| Planet | Radius (km) | Moons |\n| --- | --- | --- |\n| Mars | 3390 | 2 |\n\nThe mass follows from the orbit of a moon: $M = 4\\pi^2 a^3 / (G T^2)$.\n",
};

// a text with changes of topic, new topics need new experts
static std::vector<llama_token> io_tune_tokens(llama_context * ctx) {
    std::vector<llama_token> tokens = common_tokenize(ctx, tune_text, true, false);
    tokens.resize(std::min<size_t>(tokens.size(), 48));
    for (const char * text : tune_topics) {
        const auto more = common_tokenize(ctx, text, false, false);
        tokens.insert(tokens.end(), more.begin(), more.end());
    }
    return tokens;
}

// a batch that starts a chat: its ms, 0 = failed
static double io_tune_batch(llama_context * ctx, const std::vector<llama_token> & tokens, uint32_t n) {
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch batch(ctx);
    for (uint32_t i = 0; i < n; i++) {
        batch.add(tokens[i % tokens.size()], i, 0, i == n - 1);
    }
    llama_synchronize(ctx);
    const int64_t t0 = ggml_time_us();
    const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    llama_synchronize(ctx);
    return ret == 0 ? (ggml_time_us() - t0)/1000.0 : 0.0;
}

// loads the kernels for prompts: ROCm takes RAM for them when
// they are first used, and only what is there can be locked
static void io_tune_prompt(const common_params & params, llama_context * ctx) {
    if (params.io_engine.ram_lock != COMMON_IO_ON || !params.warmup || llama_model_has_encoder(llama_get_model(ctx))) {
        return;
    }
    const std::vector<llama_token> tokens = common_tokenize(ctx, tune_text, true, false);
    if (tokens.empty()) {
        return;
    }
    io_tune_batch(ctx, tokens, std::min<uint32_t>({ 128, llama_n_ubatch(ctx), llama_n_ctx_seq(ctx) }));
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
    llama_perf_context_reset(ctx);
}

// reads the text token by token: ms per token, 0 = failed
static double io_tune_read(llama_context * ctx, const std::vector<llama_token> & tokens) {
    std::vector<double> ms;
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch batch(ctx);
    for (size_t i = 0; i < tokens.size(); i++) {
        batch.clear();
        batch.add(tokens[i], i, 0, true);
        const int64_t t0 = ggml_time_us();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return 0.0;
        }
        llama_synchronize(ctx);
        ms.push_back((ggml_time_us() - t0)/1000.0);
    }
        // a pause of the PC is no missing expert
    std::vector<double> sorted = ms;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (const double x : ms) {
        sum += std::min(x, 3*sorted[sorted.size()/2]);
    }
    return sum/ms.size();
}

// is the second GPU worth its work?
static void io_tune_second(common_params & params, llama_context * ctx) {
    auto & io = params.io_engine;
    if (llama_get_io_engine_info(ctx).second_slots == 0 || io.must_second_gpu || !io.tune || !params.warmup) {
        return;
    }
    const std::vector<llama_token> tokens = io_tune_tokens(ctx);
    if (llama_model_has_encoder(llama_get_model(ctx)) || tokens.size() < 32 || llama_n_ctx(ctx) < tokens.size()) {
        return;
    }
    const int64_t t_start = ggml_time_us();
    const auto part = [&](size_t n) { return std::vector<llama_token>(tokens.begin(), tokens.begin() + std::min(tokens.size(), n)); };
    const std::vector<llama_token> some = part(48);
    double on = 0.0, off = 0.0;
    if (io_tune_read(ctx, some)*tokens.size() < 6000.0) {
        io_tune_read(ctx, part(144)); // fills both GPUs
        for (int i = 0; i < 2; i++) {
            llama_set_io_engine_second_gpu(ctx, false);
            off += io_tune_read(ctx, some)/2;
            llama_set_io_engine_second_gpu(ctx, true);
            on  += io_tune_read(ctx, some)/2;
        }
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
    llama_perf_context_reset(ctx);
    if (on <= 0.0 || off <= 0.0) {
        return;
    }
    IO_INF("tried second-gpu for %.1f s, ms per token: on %.2f, off %.2f", (ggml_time_us() - t_start)/1e6, on, off);
    if (on >= off) {
        llama_set_io_engine_second_gpu(ctx, false);
        IO_INF("%s", "second-gpu is switched off: it is not faster");
    }
}

// tries cache-routing, only if the user allowed it
static void io_tune_routing(common_params & params, llama_context * ctx) {
    auto & io = params.io_engine;
    if (io.cache_routing_max <= 0.0f) {
        return;
    }
    const std::vector<llama_token> tokens = io_tune_tokens(ctx);
    std::string skip;
    if (!io.tune || !params.warmup) {
        skip = !io.tune ? "tune=off" : "--no-warmup";
    } else if (llama_model_has_encoder(llama_get_model(ctx)) || tokens.size() < 32 || llama_n_ctx(ctx) < tokens.size()) {
        skip = "not possible with this model";
    }
    const int64_t t_start = ggml_time_us();
    llama_memory_t mem = llama_get_memory(ctx);

    auto run = [&](float value) {
        llama_set_io_engine_cache_routing(ctx, value);
        const double ms = io_tune_read(ctx, tokens);
        skip = ms > 0.0 ? skip : "a decode failed";
        return ms;
    };

    std::vector<float>  values = { 0.0f, io.cache_routing_max/2, io.cache_routing_max };
    std::vector<double> sums(values.size(), 0.0);
    if (skip.empty()) {
        // slow PCs try fewer values
        const double s = run(0.0f)*tokens.size()/1000.0;
        if (s*values.size() > 40.0) {
            values = { 0.0f, io.cache_routing_max };
        }
        if (s*values.size() > 40.0) {
            skip = "it takes too long";
        }
        sums.resize(values.size());
        for (size_t v = 0; v < values.size() && skip.empty(); v++) {
            sums[v] = run(values[v]);
        }
        llama_memory_clear(mem, true);
        llama_synchronize(ctx);
        llama_perf_context_reset(ctx);
    }
    const size_t use = skip.empty() ? common_io_engine_routing(sums) : 0;
    io.cache_routing = values[use];
    llama_set_io_engine_cache_routing(ctx, io.cache_routing);
    if (!skip.empty()) {
        IO_INF("no trial of cache-routing (%s), it stays off", skip.c_str());
        return;
    }
    std::string list;
    for (size_t v = 0; v < values.size(); v++) {
        list += v == 0 ? string_format("off %.2f", sums[v]) : string_format(", %g%% %.2f", 100.0*values[v], sums[v]);
    }
    IO_INF("tried cache-routing for %.1f s with %zu tokens, ms per token: %s", (ggml_time_us() - t_start)/1e6, tokens.size(), list.c_str());
    if (use > 0) {
        IO_WRN("uses cache-routing=%g%%: %.0f%% faster, but the answers are not those of the model", 100.0*values[use], 100.0*(sums[0]/sums[use] - 1.0));
    } else {
        IO_INF("%s", "cache-routing stays off: it is not clearly faster");
    }
}

// cpu-share: which batches leave their experts to the CPU
static void io_tune_cpu_batch(common_params & params, llama_context * ctx) {
    auto & io = params.io_engine;
    if (io.cpu_batch == 0) {
        return;
    }
    const uint32_t n = 128;
    const std::vector<llama_token> tokens = common_tokenize(ctx, tune_text, true, false);
    std::string skip;
    if (!io.tune || !params.warmup) {
        skip = !io.tune ? "tune=off" : "--no-warmup";
    } else if (llama_model_has_encoder(llama_get_model(ctx)) || tokens.empty() || llama_n_ctx(ctx) < n || llama_n_ubatch(ctx) < n) {
        skip = "not possible with this model";
    }
    const int64_t t_start = ggml_time_us();
    auto run = [&](uint32_t n_tokens, uint32_t cpu_batch) {
        llama_set_io_engine_cpu_batch(ctx, cpu_batch);
        const double ms = io_tune_batch(ctx, tokens, n_tokens);
        skip = ms > 0.0 ? skip : "a decode failed";
        return ms;
    };
    double cpu_ms = 0.0, copy_ms = 0.0;
    if (skip.empty()) {
        run(n/2, n);
        cpu_ms  = run(n, n);
        copy_ms = run(n, 0);
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        llama_perf_context_reset(ctx);
    }
    if (skip.empty()) {
        io.cpu_batch = common_io_engine_cpu_batch(n, cpu_ms, copy_ms, io.cpu_batch);
        IO_INF("tried %u tokens for %.1f s: %.0f ms with the experts on the CPU, %.0f ms with copies. %s", n, (ggml_time_us() - t_start)/1e6, cpu_ms, copy_ms,
            io.cpu_batch > 0 ? string_format("prompts of up to %u tokens use the CPU", io.cpu_batch).c_str() : "prompts copy the experts");
    } else {
        IO_INF("no trial of the batch sizes for the CPU (%s), up to %u tokens use it", skip.c_str(), io.cpu_batch);
    }
    llama_set_io_engine_cpu_batch(ctx, io.cpu_batch);
}

static void io_tune_lookup(common_params & params, llama_context * ctx) {
    auto & io = params.io_engine;
    const llama_model * model = llama_get_model(ctx);
    bool gpu_first = io.lookup_both && llama_model_n_devices(model) > 0;
    for (int i = 0; i < llama_model_n_devices(model) && gpu_first; i++) {
        gpu_first = std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(llama_model_get_device(model, i)))) == "CUDA";
    }

    // the choices, the default first
    struct choice {
        bool gpu;
        bool token;
        std::string name;
        std::vector<double> ms;
    };
    std::vector<choice> choices;
    if (io.lookup_both) {
        llama_set_io_engine_lookup_device(ctx, false);
        const bool token = llama_get_io_engine_info(ctx).prefetch_token;
        const choice cpu = { false, token, token ? "lookup=cpu,prefetch-token=on" : "lookup=cpu", {} };
        const choice gpu = { true, false, "lookup=gpu", {} };
        choices.push_back(gpu_first ? gpu : cpu);
        choices.push_back(gpu_first ? cpu : gpu);
        if (token && !io.must_prefetch_token) {
            choices.push_back({ false, false, "lookup=cpu,prefetch-token=off", {} });
        }
    } else if (llama_get_io_engine_info(ctx).prefetch_token && !io.must_prefetch_token) {
        const bool gpu = io.lookup_gpu == COMMON_IO_ON;
        choices.push_back({ gpu, true,  "prefetch-token=on",  {} });
        choices.push_back({ gpu, false, "prefetch-token=off", {} });
    }
    auto set = [&](const choice & c) {
        if (io.lookup_both) {
            llama_set_io_engine_lookup_device(ctx, c.gpu);
        }
        llama_set_io_engine_prefetch_token(ctx, c.token);
    };
    if (choices.empty()) {
        return;
    }
    set(choices[0]);

    std::string skip;
    const std::vector<llama_token> tokens = common_tokenize(ctx, tune_text, true, false);
    if (!io.tune) {
        skip = "tune=off";
    } else if (!params.warmup) {
        skip = "--no-warmup";
    } else if (choices.size() < 2 || llama_model_has_encoder(model) || tokens.size() < 64 || llama_n_ctx(ctx) < 512) {
        skip = "not possible with this model";
    }

    // one token at a time, as while writing
    llama_memory_t mem = llama_get_memory(ctx);
    llama_pos pos = 0;
    double cpu_ms = 0.0; // of the last step, without the wait for the GPU
    auto step = [&]() {
        common_batch batch(ctx);
        batch.add(tokens[pos % tokens.size()], pos, 0, true);
        const int64_t t0 = ggml_time_us();
        const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        cpu_ms = (ggml_time_us() - t0)/1000.0;
        llama_synchronize(ctx);
        pos++;
        return ret == 0 ? (ggml_time_us() - t0)/1000.0 : -1.0;
    };
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size()/2];
    };

    // bytes moved to and from swap so far, -1 if unknown
    auto swapped = []() {
        int64_t res = -1;
#if defined(__linux__)
        if (FILE * f = fopen("/proc/vmstat", "r")) {
            char name[64];
            long long n;
            res = 0;
            while (fscanf(f, "%63s %lld", name, &n) == 2) {
                res += strcmp(name, "pswpin") == 0 || strcmp(name, "pswpout") == 0 ? n*sysconf(_SC_PAGESIZE) : 0;
            }
            fclose(f);
        }
#endif
        return res;
    };

    // this process in RAM and in swap, for the debug log
    auto own_ram = []() {
        std::string res;
#if defined(__linux__)
        if (FILE * f = fopen("/proc/self/status", "r")) {
            char line[256];
            while (fgets(line, sizeof(line), f)) {
                long long kb;
                if (sscanf(line, "VmRSS: %lld", &kb) == 1 || sscanf(line, "VmSwap: %lld", &kb) == 1) {
                    res += string_format("%s%.0f MiB", res.empty() ? "in RAM " : ", in swap ", kb/1024.0);
                }
            }
            fclose(f);
        }
#endif
        return res;
    };

    const int64_t t_start = ggml_time_us();
    constexpr int n_warm = 12, n_steady = 4, n_round = 3, n_block = 8, n_drop = 2;
    std::string warm_text;
    if (skip.empty()) {
        llama_memory_clear(mem, true);
        // until steady: Linux may still be swapping after loading
        const int64_t swap_start = swapped();
        std::vector<double> warm;
        std::vector<double> last;
        while (skip.empty()) {
            const double ms = step();
            if (ms < 0.0) {
                skip = "a decode failed";
                break;
            }
            warm.push_back(ms);
            last.assign(warm.end() - std::min<size_t>(warm.size(), n_steady), warm.end());
            const double m = median(last);
            if ((int) warm.size() >= n_warm && std::all_of(last.begin(), last.end(), [&](double x) { return x < 1.5*m; })) {
                break;
            }
            if (ggml_time_us() - t_start > 30*1000*1000) {
                skip = string_format("the first %zu tokens took %.0f s, the PC is busy", warm.size(), (ggml_time_us() - t_start)/1e6);
            }
        }
        const int64_t swap_end = swapped();
        const double  swap_mib = swap_start >= 0 && swap_end > swap_start ? (double) (swap_end - swap_start)/MiB : 0.0;
        warm_text = string_format("warm-up %zu tokens in %.1f s%s", warm.size(), (ggml_time_us() - t_start)/1e6,
            swap_mib >= 64.0 ? string_format(", Linux moved %.0f MiB to and from swap meanwhile", swap_mib).c_str() : "");
        if (skip.empty() && median(last) > 250.0) {
            skip = string_format("a token takes %.0f ms", median(last));
        }
        // n tokens with choice c, the first n_skip not counted
        auto block = [&](choice & c, int n, int n_skip) {
            const int64_t t_set = ggml_time_us();
            set(c);
            const double set_ms = (ggml_time_us() - t_set)/1000.0;
            std::string times;
            for (int i = 0; i < n && skip.empty(); i++) {
                const double ms = step();
                times += string_format(" %.0f", ms) + (ms > 2*cpu_ms && ms > 100.0 ? string_format("(cpu %.0f)", cpu_ms) : ms > 100.0 ? "(cpu)" : "");
                if (ms < 0.0) {
                    skip = "a decode failed";
                } else if (i >= n_skip) {
                    c.ms.push_back(ms);
                }
            }
            LOG_DBG("io-engine: trial %s: switch %.0f ms, tokens%s ms, %s, swap of the PC %.0f MiB\n", c.name.c_str(), set_ms, times.c_str(),
                own_ram().c_str(), swapped()/(double) MiB);
        };
        // in turns; the other lookup side gets one long block
        for (int r = 0; r < n_round && skip.empty(); r++) {
            for (auto & c : choices) {
                if (c.gpu == choices[0].gpu) {
                    block(c, n_block, n_drop);
                } else if (r == n_round/2) {
                    block(c, n_round*(n_block - n_drop) + n_drop + 1, n_drop + 1);
                }
            }
        }
        llama_memory_clear(mem, true);
        llama_synchronize(ctx);
        llama_perf_context_reset(ctx);
    }

    // the default stays, unless another one is clearly faster
    size_t best = 0;
    if (skip.empty()) {
        std::string list;
        for (size_t i = 0; i < choices.size(); i++) {
            list += string_format("%s%s %.2f", i ? ", " : "", choices[i].name.c_str(), median(choices[i].ms));
            if (median(choices[i].ms) < 0.95*median(choices[best].ms)) {
                best = i;
            }
        }
        IO_INF("tried for %.1f s (%s), ms per token: %s", (ggml_time_us() - t_start)/1e6, warm_text.c_str(), list.c_str());
    } else {
        IO_INF("no trial (%s%s), %s is used", skip.c_str(), warm_text.empty() ? "" : ("; " + warm_text).c_str(), choices[0].name.c_str());
    }
    set(choices[best]);
    if (skip.empty()) {
        IO_INF("uses %s", choices[best].name.c_str());
    }
    if (io.lookup_both) {
        io.lookup_gpu = choices[best].gpu ? COMMON_IO_ON : COMMON_IO_OFF;
    }
    io.prefetch_token = choices[best].token ? COMMON_IO_ON : COMMON_IO_OFF;
}

void common_io_engine_tune(common_params & params, llama_context * ctx) {
    if (params.io_engine.reveries && params.io_engine.idle.empty() && ctx != nullptr) {
        io_tune_prompt(params, ctx);
        io_tune_lookup(params, ctx);
        io_tune_cpu_batch(params, ctx);
        io_tune_second(params, ctx);
        io_tune_routing(params, ctx);
    }
}

