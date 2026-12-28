#include "allocate.h"

#include <algorithm>
#include <cstddef>

// the best option of each matrix if a byte costs price
static int64_t pick(const std::vector<std::vector<fitq_option>> & options, double price, std::vector<int> & res) {
    int64_t cost = 0;
    res.resize(options.size());
    for (size_t i = 0; i < options.size(); i++) {
        int    best = 0;
        double low  = 0.0;
        for (size_t k = 0; k < options[i].size(); k++) {
            const double total = options[i][k].damage + price*(double) options[i][k].cost;
            if (k == 0 || total < low || (total == low && options[i][k].cost < options[i][best].cost)) {
                best = (int) k;
                low  = total;
            }
        }
        res[i] = best;
        cost  += options[i][best].cost;
    }
    return cost;
}

std::vector<int> fitq_allocate(const std::vector<std::vector<fitq_option>> & options, int64_t limit) {
    std::vector<int> res;
    if (pick(options, 0.0, res) <= limit) {
        return res;
    }
    double low  = 0.0;   // too expensive
    double high = 1e-12;
    while (pick(options, high, res) > limit) {
        low   = high;
        high *= 4.0;
        if (high > 1e12) {
            return {};
        }
    }
    for (int i = 0; i < 100; i++) {
        const double mid = 0.5*(low + high);
        (pick(options, mid, res) > limit ? low : high) = mid;
    }
    int64_t cost = pick(options, high, res);

    // the rest goes where a byte helps most
    while (true) {
        double gain = 0.0;
        int    best = -1;
        int    next = 0;
        for (size_t i = 0; i < options.size(); i++) {
            const fitq_option & now = options[i][res[i]];
            for (size_t k = 0; k < options[i].size(); k++) {
                const fitq_option & o = options[i][k];
                if (o.cost > now.cost && cost - now.cost + o.cost <= limit && now.damage > o.damage) {
                    const double g = (now.damage - o.damage)/(double) (o.cost - now.cost);
                    if (g > gain) {
                        gain = g;
                        best = (int) i;
                        next = (int) k;
                    }
                }
            }
        }
        if (best < 0) {
            return res;
        }
        cost += options[best][next].cost - options[best][res[best]].cost;
        res[best] = next;
    }
}
