#pragma once

// how far the next-word probabilities of a model move when its
// weights change

#include "llama.h"

#include <cstdint>
#include <functional>
#include <vector>

struct fitq_distance {
    double             kl    = 0.0; // KL divergence, mean over the positions
    double             error = 0.0; // standard error of the mean
    double             same  = 0.0; // share with the same best word
    std::vector<float> each;        // KL divergence of each position
};

class fitq_measure {
public:
    // texts of at most n_ctx tokens. Each stride-th word counts
    fitq_measure(llama_context * ctx, std::vector<std::vector<llama_token>> texts, int stride);

    void use(llama_context * other) { ctx = other; } // the reference stays
    bool reference();                  // of the model as it is now
    bool compare(fitq_distance & res); // the model as it is now with the reference
    size_t n_positions() const { return top.size()/N_TOP; }
    std::function<void()> pause;       // called before each batch

private:
    static constexpr int N_TOP = 256;  // the best words one by one, the others together
    bool run(bool ref, std::vector<float> & kl, int64_t & n_same);

    llama_context *                       ctx;
    std::vector<std::vector<llama_token>> texts;
    int                                   stride;
    int                                   n_vocab;
    std::vector<int32_t>                  top;
    std::vector<float>                    log_p;
};
