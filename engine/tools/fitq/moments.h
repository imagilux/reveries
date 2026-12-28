#pragma once

// what the inputs of the fixed matrices look like: for each one
// the sum of x*x^T over the tokens of a text

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

struct fitq_matrix {
    std::string   name;
    ggml_tensor * tensor = nullptr; // of the model
    int           input  = -1;
};

struct fitq_input {
    std::string        name;         // of its first matrix
    int64_t            n        = 0;
    int64_t            n_tokens = 0;
    std::vector<float> sum;          // the upper triangle, by rows

    int64_t at(int64_t i, int64_t j) const { return i*n - i*(i - 1)/2 + j - i; } // i <= j
};

void fitq_parallel(int64_t n, const std::function<void(int64_t, int64_t)> & work);

// a backend for this device, the CPU with all its cores
ggml_backend_t fitq_open(ggml_backend_dev_t dev);

// sees each product of a model through its eval callback
class fitq_moments {
public:
    // can this weight get a FITQ type?
    static bool fits(const ggml_tensor * op);

    // first: only find the matrices and which ones share an input
    void find()                               { learning = true; }
    void collect(const std::vector<int> & which);
    void stop()                               { learning = false; wanted.clear(); }

    static bool on_eval(ggml_tensor * t, bool ask, void * user_data);

    std::vector<fitq_matrix> matrices;
    std::vector<fitq_input>  inputs;
    std::function<void()>    pause; // called after each product

private:
    bool see(ggml_tensor * t, bool ask);
    void add(const ggml_tensor * x, fitq_input & input);

    struct device {
        ggml_backend_ptr        backend;
        ggml_backend_buffer_ptr buffer;
    };

    bool                                learning = false;
    std::vector<int>                    wanted;  // by input
    std::map<std::string, int>          by_name; // matrices
    std::map<std::pair<const ggml_tensor *, int64_t>, int> by_node; // inputs of this graph
    std::map<ggml_backend_dev_t, device> devices;
    std::vector<float>                  staging;
};
