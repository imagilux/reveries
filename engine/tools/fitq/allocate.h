#pragma once

// how many bits each matrix gets

#include <cstdint>
#include <vector>

struct fitq_option {
    int64_t cost   = 0;   // bytes
    double  damage = 0.0; // expected KL divergence
};

// one option per matrix, the least damage in all for a limit of
// the cost. Empty if even the cheapest options cost more
std::vector<int> fitq_allocate(const std::vector<std::vector<fitq_option>> & options, int64_t limit);
