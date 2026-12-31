// Each fit gets three 254-character columns. A ? marks a missing label.
// Node 1 is the empty word. Its children 2i and 2i+1 append 0 and 1.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Row = std::array<int, 4>;  // two recurrent coefficients, then offsets for 0, 1
using Codes = std::array<int, 3>;
using Slots = unsigned;  // one bit per anonymous output column
using Options = std::array<Slots, 16>;
constexpr int max_trials = 1 << 17;
constexpr int max_updates = 1 << 24;
constexpr int nparams = 2 * std::tuple_size_v<Row> + std::tuple_size_v<Codes>;
static_assert(nparams == 11 && nparams < 1000000 && 8 * 3 + 3 * 4 == 36);
struct Stop {};

struct Node {
    int label, left, right;
};

// Merge identical labeled subtrees for the partial feasibility test.
struct Examples {
    Slots labels[256][2]{};
    int roots[3][2]{};
    bool active[256]{}, parent[256]{};
    std::vector<int> prefixes;
    std::vector<Node> nodes;
    Examples() {
        std::map<std::array<int, 3>, int> seen;
        for (int t = 0; t < 3; ++t) {
            std::string s;
            if (!(std::cin >> s) || s.size() != 254 || s.find_first_not_of("01?") != s.npos ||
                s.find_first_of("01") == s.npos)
                throw std::invalid_argument("Expected 254 labels (0, 1, ?) with at least one observation per slot");
            int id[256];
            for (int i = 255; i >= 2; --i) {
                int y = s[i-2] == '?' ? -1 : s[i-2] - '0';
                // An unknown answer permits either output. A whole subtree
                // with no answers places no constraint on the state.
                for (int bit : {0,1})
                    if (y < 0 || bit == y) labels[i][bit] |= 1u << t;
                int a = i < 128 ? id[2*i] : -1, b = i < 128 ? id[2*i+1] : -1;
                if (y < 0 && a < 0 && b < 0) {
                    id[i] = -1;
                    continue;
                }
                active[i] = true;
                parent[i/2] = true;
                auto [it, fresh] = seen.emplace(std::array<int, 3>{y,a,b}, nodes.size());
                if (fresh) nodes.push_back({y,a,b});
                id[i] = it->second;
            }
            roots[t][0] = id[2];
            roots[t][1] = id[3];
        }
        for (int i = 2; i < 256; ++i)
            if (active[i]) prefixes.push_back(i);
    }
};

struct Fit {
    const Examples& data;
    std::mt19937 rng;
    int trials = 0, updates = 0, partial_rows = 0;
    Row a{}, b{};
    Codes codes{};
    std::array<int, 16> order;
    std::vector<std::array<int, 4>> cache;

    Fit(const Examples& d, unsigned seed) : data(d), rng(seed), cache(d.nodes.size()) {
        std::iota(order.begin(), order.end(), 0);
        shuffle(order);
    }

    template <size_t N> void shuffle(std::array<int, N>& sequence) {
        for (int i = N; i > 1; --i) {
            unsigned k;
            do { k = rng(); } while (k >= (1ull << 32) / i * i);
            std::swap(sequence[i-1], sequence[k % i]);
        }
    }

    int step(const Row& row, int u, int v, int x, int p) {
        if (updates == max_updates) throw Stop{};
        ++updates;
        int z = row[0]*u + row[1]*v + row[2+x];
        int r = z % p;
        return (r < 0 ? r + p : r) & 3;
    }

    // Try the allowed selectors independently. Run each modulus once per
    // weight proposal, comparing the same predictions to all remaining tasks.
    bool check(const Options& allowed) {
        if (trials == max_trials) throw Stop{};
        ++trials;
        Slots pending = 7;
        int u[256]{}, v[256]{};
        for (int code : order) {
            Slots alive = pending & allowed[code];
            if (!alive) continue;
            for (int i : data.prefixes) {
                int j = i / 2;
                u[i] = step(a, u[j], v[j], i%2, code+2);
                alive &= data.labels[i][u[i] >= 2];
                if (!alive) break;
                if (data.parent[i]) v[i] = step(b, u[j], v[j], i%2, code+2);
            }
            for (int t = 0; t < 3; ++t)
                if (alive & (1u << t)) codes[t] = code;
            pending &= ~alive;
            if (!pending) return true;
        }
        return false;
    }

    bool random_weights() {
        Options all;
        all.fill(7);
        while (trials < max_trials) {
            auto bits = rng();
            for (auto* row : {&a, &b}) for (int& w : *row) {
                w = int(bits & 7) - 4;
                bits >>= 3;
            }
            if (check(all)) return true;
        }
        return false;
    }

    // Given the visible state u at this example prefix, which v values
    // could match the labeled subtree if later hidden writes were arbitrary?
    // A real model's v is always among them, by induction from the leaves.
    int viable(int node, int u, int p) {
        if (node < 0) return 15;
        auto [y, left, right] = data.nodes[node];
        if (y >= 0 && (u >= 2) != y) return 0;
        if (left < 0 && right < 0) return 15;
        auto& mask = cache[node][u];
        if (mask >= 0) return mask;
        mask = 0;
        for (int v = 0; v < 4; ++v) {
            if ((left < 0 || viable(left, step(a, u, v, 0, p), p)) &&
                (right < 0 || viable(right, step(a, u, v, 1, p), p)))
                mask |= 1 << v;
        }
        return mask;
    }

    bool constrained() {
        // Traverse the four pairs of parameters in independent random orders.
        std::array<int, 64> ao, aw, bo, bw;
        for (auto* pairs : {&ao, &aw, &bo, &bw}) {
            std::iota(pairs->begin(), pairs->end(), 0);
            shuffle(*pairs);
        }
        for (int e : ao) {
            a[2] = e / 8 - 4;
            a[3] = e % 8 - 4;
            int first[16][2];
            Options one;
            Slots covered = 0;
            for (int c : order) {
                one[c] = 7;
                for (int x : {0,1}) {
                    first[c][x] = step(a, 0, 0, x, c+2);
                    one[c] &= data.labels[2+x][first[c][x] >= 2];
                }
                covered |= one[c];
            }
            if (covered != 7) continue;

            for (int w : aw) {
                a[0] = w / 8 - 4;
                a[1] = w % 8 - 4;
                ++partial_rows;
                // allowed[x][offset][code] is the set of possible slots
                // after the one-bit word x for this hidden input offset.
                Options allowed[2][8]{};
                covered = 0;
                for (int c : order) {
                    if (!one[c]) continue;
                    for (auto& m : cache) m.fill(-1);
                    Slots slots[2][4]{};
                    for (int t = 0; t < 3; ++t) {
                        Slots bit = 1u << t;
                        if (!(one[c] & bit)) continue;
                        int m0 = viable(data.roots[t][0], first[c][0], c+2);
                        if (!m0) continue;
                        int m1 = viable(data.roots[t][1], first[c][1], c+2);
                        if (!m1) continue;
                        covered |= bit;
                        for (int v = 0; v < 4; ++v) {
                            if (m0 & (1 << v)) slots[0][v] |= bit;
                            if (m1 & (1 << v)) slots[1][v] |= bit;
                        }
                    }
                    for (int k = 0; k < 8; ++k) {
                        int v = step({0,0,k-4,k-4}, 0, 0, 0, c+2);
                        for (int x : {0,1}) allowed[x][k][c] = slots[x][v];
                    }
                }
                if (covered != 7) continue;
                for (int f : bo) {
                    b[2] = f / 8 - 4;
                    b[3] = f % 8 - 4;
                    Options choices;
                    covered = 0;
                    for (int c : order) {
                        choices[c] = allowed[0][f/8][c] & allowed[1][f%8][c];
                        covered |= choices[c];
                    }
                    if (covered != 7) continue;
                    for (int z : bw) {
                        b[0] = z / 8 - 4;
                        b[1] = z % 8 - 4;
                        if (check(choices)) return true;
                    }
                }
            }
        }
        return false;
    }
};

void fit_one(bool constrained, unsigned seed) {
    auto start = std::chrono::steady_clock::now();
    Examples data;
    Fit f(data, seed);
    bool found = false;
    try {
        found = constrained ? f.constrained() : f.random_weights();
    } catch (const Stop&) {}
    double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << found << ',' << f.partial_rows << ',' << f.trials << ',' << f.updates << ',' << ms << ',';
    if (found) {
        for (auto row : {f.a,f.b}) for (int w : row) std::cout << w << ' ';
        std::cout << f.codes[0] << ' ' << f.codes[1] << ' ' << f.codes[2];
    }
    std::cout << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "batch") {
        unsigned seed;
        while (std::cin >> seed) fit_one(true, seed);
        return std::cin.eof() ? 0 : 1;
    }
    if (argc != 3 || (std::string(argv[1]) != "constraint" && std::string(argv[1]) != "random"))
        return 1;
    fit_one(std::string(argv[1]) == "constraint", std::stoul(argv[2]));
}
