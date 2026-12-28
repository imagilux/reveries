#pragma once

// gives a matrix a FITQ type. The columns go in blocks of 16,
// the later ones make up for the errors of the earlier ones

#include "ggml.h"
#include "ggml-backend.h"

#include "moments.h"

#include <cstdint>
#include <functional>
#include <vector>

// H = A*D*A^T, H: the moments of an input, D: blocks of 16 x 16,
// A: ones on the diagonal, zeros below
struct fitq_factor {
    int64_t            n = 0;
    std::vector<float> h;            // H, damped
    std::vector<float> a;            // A^T: a[j*n + i], i in an earlier block than j
    std::vector<float> d;            // D, 16 values in a row
    std::vector<float> cost;         // its diagonal: what an error in a column costs
    float              least  = 0.0f; // the damping: no cost is smaller
    double             before = 0.0; // sum of the diagonal of H
    double             after  = 0.0; // and of D: what errors cost with feedback
};

// error of a code for normally distributed weights, about
double fitq_code_error(int code);

// signs: not empty for matrices with mixed inputs, see below
fitq_factor fitq_make_factor(const fitq_input & input, float damping, const std::vector<float> & signs = {});

// Mixing neighbouring inputs makes the weights of a row more
// alike: w*D*H instead of w, D: signs, H: blocks of a Hadamard
// transform. The model does the same with the input
constexpr int64_t FITQ_BLOCK = 128;
std::vector<float> fitq_signs(int64_t n);
void fitq_mix  (float * rows, int64_t n_rows, const std::vector<float> & signs);
void fitq_unmix(float * rows, int64_t n_rows, const std::vector<float> & signs);

// what errors would cost with mixed inputs, for each column.
// Empty if they cannot be mixed
std::vector<float> fitq_mixed_cost(const fitq_factor & factor);

// the error of the products to expect, without encoding.
// Only to compare w and cost with their mixed versions
double fitq_expected_error(const float * w, int64_t n_rows, const std::vector<float> & cost, int code);

struct fitq_encoded {
    int                   code    = 0;
    int64_t               n_cols  = 0;
    int64_t               n_rows  = 0;
    std::vector<uint32_t> words;
    std::vector<float>    scale;       // of each row
    double                error   = 0.0; // of the products: sum of e*H*e^T
    double                energy  = 0.0; // sum of w*H*w^T
    double                mse     = 0.0; // of the weights, relative
};

struct fitq_encode_params {
    int     code   = 0;
    int     n_keep = 256;
    bool    feedback = true;
    bool    weigh    = true;         // errors by the columns' cost
    int64_t n_bytes  = (int64_t) 1 << 30; // memory of the device to use
    std::function<void()> pause;          // called after each step
};

// can this device search? If not, the CPU has to
bool fitq_can_encode(ggml_backend_dev_t dev);

// w: [n_cols, n_rows], n_rows a multiple of 16
bool fitq_encode(ggml_backend_t backend, const fitq_factor & factor, const float * w, int64_t n_rows, const fitq_encode_params & params, fitq_encoded & res);

// Without a search: random errors as a code leaves them, of this
// size (mean square) for a row of size 1. The later columns make
// up for the earlier ones as above, so only the size matters
void fitq_add_errors(const fitq_factor & factor, float * w, int64_t n_rows, double error, uint32_t seed);

// error of the products with other weights q, relative
bool fitq_product_error(ggml_backend_t backend, const fitq_factor & factor, const float * w, const float * q, int64_t n_rows, double & res);

// the weights as a model sees them, with mixed inputs if so
void fitq_decode(const fitq_encoded & m, std::vector<float> & w);
