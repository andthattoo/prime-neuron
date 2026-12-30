// c++ -std=c++17 -O3 cell_latency.cpp -o cell_latency
// ./cell_latency [trials=21] [bits_per_word=1024] [models=1024] [seed=42]
// Each model runs the same input word once per mode, with a fresh state each time.
// Time includes mode dispatch, the recurrence, final decision and checksum.
// Unpacking parameters, folding task biases, building tables and warmup are untimed.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;
constexpr array<int, 3> primes{5, 7, 11}, composites{6, 9, 10};
constexpr array<const char*, 4> names{"prime", "composite", "bias", "independent"};
struct Row {
    int w, e[2], p;
    array<uint8_t, 8> table{};  // Extra derived cache, one byte per transition.
};
using Model = array<Row, 3>;
// Count stored coefficients, never the samples in the batch. At most three
// independently parameterized triples. The table is a derived runtime cache.
static_assert(3 * tuple_size_v<Model> == 9 && 9 <= 999999);

int reference(int z, int p) {
    return p ? ((z % p + p) % p) & 3 : clamp(z, 0, 3);
}

Row row(int w, int a, int b, int p) {
    Row r{w, {a, b}, p};
    for (int i = 0; i < 8; ++i)
        r.table[i] = reference(w * (i >> 1) + r.e[i & 1], p);
    return r;
}

template<int P>
int direct(const Row& r, const uint8_t* x, int length) {
    // z >= -512 in all modular arms. Add a multiple of P for unsigned remainder.
    const int e[2] = {r.e[0] + 512 * P, r.e[1] + 512 * P};
    int h = 0;
    for (int i = 0; i < length; ++i) {
        const int z = r.w * h + e[x[i]];
        if constexpr (P == 0) h = clamp(z, 0, 3);
        else h = (static_cast<unsigned>(z) % P) & 3;
    }
    return h;
}

// One scalar dependency chain per call. Specialize all fixed moduli equally.
[[gnu::noinline]] int scan(const Row& r, const uint8_t* x, int length, bool cached) {
    if (cached) {
        int h = 0;
        for (int i = 0; i < length; ++i) h = r.table[2*h + x[i]];
        return h;
    }
    switch (r.p) {
        case 0: return direct<0>(r, x, length);
        case 5: return direct<5>(r, x, length);
        case 6: return direct<6>(r, x, length);
        case 7: return direct<7>(r, x, length);
        case 9: return direct<9>(r, x, length);
        case 10: return direct<10>(r, x, length);
        case 11: return direct<11>(r, x, length);
        default: throw logic_error("bad selector");
    }
}

void self_test() {
    const uint8_t x[]{0, 1};
    for (int p : {0, 5, 6, 7, 9, 10, 11}) {
        // Set each possible state with bit 0, then test the full second-step range.
        for (int h = 0; h < 4; ++h)
            for (int w = -128; w <= 127; ++w)
            for (int b = -136; b <= 134; ++b) {
                Row r = row(w, h, b, p);
                const int z = w * h + b;
                for (bool cached : {false, true})
                    if (scan(r, x, 2, cached) != reference(z, p))
                        throw logic_error("bad recurrence");
            }
    }
}

uint64_t run(const vector<Model>& models, const vector<uint8_t>& bits, int len, bool cached) {
    uint64_t checksum = 0;
    const auto* word = bits.data();
    for (const auto& model : models) {
        for (const auto& r : model) {
            const int state = scan(r, word, len, cached);
            checksum = 131 * checksum + (state >= 2);
        }
        word += len;
    }
    return checksum;
}

void trial(int index, int len, int n, unsigned seed) {
    mt19937 rng(seed);
    vector<uint8_t> bits(size_t(n) * len);
    for (auto& b : bits) b = rng() & 1;
    array<vector<Model>, 4> batch;
    for (auto& arm : batch) arm.resize(n);
    const auto byte = [&] { return int(rng() & 255) - 128; };
    const auto nibble = [&] { return int(rng() & 15) - 8; };
    for (int m = 0; m < n; ++m) {
        const int w = byte(), a = byte(), b = byte();
        for (int j = 0; j < 3; ++j) {
            batch[0][m][j] = row(w, a, b, primes[j]);
            batch[1][m][j] = row(w, a, b, composites[j]);
            int bias = nibble();
            batch[2][m][j] = row(w, a + bias, b + bias, 0);
            const int u = nibble(), c = nibble(), d = nibble();
            batch[3][m][j] = row(u, c, d, 0);
        }
    }
    array<int, 8> order{0, 1, 2, 3, 4, 5, 6, 7};
    shuffle(order.begin(), order.end(), rng);
    const int64_t count = int64_t(n) * 3;
    array<uint64_t, 8> sums{};
    array<int64_t, 8> ns{};
    for (int k : order) {
        const auto start = Clock::now();
        sums[k] = run(batch[k % 4], bits, len, k >= 4);
        ns[k] = chrono::duration_cast<chrono::nanoseconds>(Clock::now() - start).count();
    }
    int position = 0;
    for (int k : order) {
        if (sums[k] != sums[k ^ 4]) throw logic_error("direct/cache mismatch");
        if (index == 0) continue;
        cout << index << ',' << ++position << ',' << seed << ',' << n << ',' << len
             << ',' << count << ',' << count * len << ',' << names[k % 4] << ','
             << (k < 4 ? "direct" : "cached") << ',' << ns[k] << ','
             << double(ns[k]) / (count * len) << ',' << double(ns[k]) / count
             << ',' << sums[k] << '\n';
    }
}

int main(int argc, char** argv) try {
    self_test();
    if (argc == 2 && string(argv[1]) == "--self-test") {
        trial(0, 127, 50, 42);
        cout << "ok\n";
        return 0;
    }
    auto option = [&](int pos, int fallback, int low, int high) {
        if (pos >= argc) return fallback;
        size_t end = 0;
        int x = stoi(argv[pos], &end);
        if (argv[pos][end] || x < low || x > high) throw invalid_argument("bad option");
        return x;
    };
    int rounds = option(1, 21, 1, 1000), len = option(2, 1024, 1, 1048576);
    int n = option(3, 1024, 1, 65536), seed = option(4, 42, 0, 1000000000);
    if (argc > 5 || int64_t(n) * len > (1 << 26)) throw invalid_argument("bad batch");
    cout << setprecision(10)
         << "trial,order,seed,models,bits_per_word,words,updates,arm,kernel,"
            "elapsed_ns,ns_per_bit,ns_per_word,checksum\n";
    for (int i = 0; i <= rounds; ++i) trial(i, len, n, seed + i);
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
