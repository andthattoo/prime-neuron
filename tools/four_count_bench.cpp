// clang++ -O3 -std=c++17 tools/four_count_bench.cpp -o /tmp/four_count_bench
// stdin: M, then M rows of kind, 36 codes, and either a b + 256 moduli
// (kinds 0,1) or two rows of 4 neural coefficients (kind 2), then N L and N*L IDs.
#include <array>
#include <chrono>
#include <climits>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using Tokens = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;

struct Model {
    int kind;
    std::array<uint8_t, 36> codes;
    int a, b;
    std::array<uint64_t, 256> bank;
    std::array<int, 8> w;
};

int read_int(int lo, int hi) {
    int x;
    if (!(std::cin >> x) || x < lo || x > hi)
        throw std::runtime_error("missing or out-of-range integer");
    return x;
}

template<bool Neural>
uint64_t run(const Model& m, const Tokens& ids, size_t length) {
    uint64_t total = 0;
    for (size_t start = 0; start < ids.size(); start += length) {
        int h = 0;
        for (size_t i = start; i < start + length; ++i) {
            const int code = m.codes[ids[i]];
            if constexpr (Neural) {
                const int u = h >> 1, v = h & 1, x = code - 8;
                const auto fire = [&](int j) {
                    return m.w[j]*u + m.w[j+1]*v + m.w[j+2]*x + m.w[j+3] >= 0;
                };
                h = 2 * fire(0) + fire(4);
            } else {
                const auto p = m.bank[(m.a*h + m.b) % 256];
                const auto z = uint64_t(code + 1) << 48;
                h = (z % p) & 3;
            }
            total += h == 2;
        }
    }
    return total;
}

int main() try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    const size_t count = read_int(1, 9);
    std::vector<Model> models(count);
    for (auto& m : models) {
        m.kind = read_int(0, 2);
        for (auto& c : m.codes) c = read_int(0, 15);
        if (m.kind == 2) {
            for (auto& w : m.w) w = read_int(-32768, 32767);
        } else {
            m.a = read_int(0, 255);
            m.b = read_int(0, 255);
            for (auto& p : m.bank) {
                std::cin >> std::ws;
                if (std::cin.peek() == '-' || !(std::cin >> p) || p < 2)
                    throw std::runtime_error("invalid modulus");
            }
        }
    }
    const size_t n = read_int(1, INT_MAX), length = read_int(1, INT_MAX);
    Tokens ids;
    if (n > ids.max_size() / length) throw std::runtime_error("input too large");
    while (ids.size() < n * length) ids.push_back(read_int(0, 35));

    // Reload an opaque call target for every pass to prevent reusing a warmup.
    using Kernel = decltype(&run<false>);
    Kernel volatile kernels[] = {run<false>, run<true>};
    std::vector<uint64_t> totals(count);
    std::vector<std::array<double, 9>> timings(count);
    for (size_t i = 0; i < count; ++i)
        totals[i] = kernels[models[i].kind == 2](models[i], ids, length);
    for (size_t trial = 0; trial < 9; ++trial) {
        for (size_t offset = 0; offset < count; ++offset) {
            const size_t i = (trial + offset) % count;
            const auto kernel = kernels[models[i].kind == 2];
            const auto start = Clock::now();
            const auto total = kernel(models[i], ids, length);
            const std::chrono::duration<double, std::nano> dt = Clock::now() - start;
            if (total != totals[i]) throw std::runtime_error("count changed");
            timings[i][trial] = dt.count() / ids.size();
        }
    }
    std::cout << "model,trial,ns_per_token,total\n" << std::fixed << std::setprecision(6);
    for (size_t i = 0; i < count; ++i)
        for (size_t t = 0; t < timings[i].size(); ++t)
            std::cout << i << ',' << t << ',' << timings[i][t] << ',' << totals[i] << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
