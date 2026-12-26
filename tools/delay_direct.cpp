// Direct training with final-count loss only.
// clang++ -O3 -std=c++17 tools/delay_direct.cpp -o delay_direct
// delay_direct ARM SEED BUDGET [compact] < data    (256 primes, then bitstring count rows)
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

enum Arm { Independent, Firing, State, Weighted, Dense };
using Row = std::array<int, 6>;
using ActivationTable = std::array<std::array<int, 16>, 256>;
// Modular rows [a,b,c,e0,e1,s]. Dense and head rows [w0,w1,w2,u,bias].
struct Model {
    std::array<Row, 3> cells{};
    Row head{};
};
struct Example {
    std::string word;
    int count;
};

struct Trainer {
    Arm arm;
    std::mt19937 rng;
    // Training scratch, evaluated once per bank. Model stores bank and shift.
    ActivationTable activation{};
    std::vector<Example> train;
    // A tie-break only. At most 3 * 2 excess values across three cells.
    bool compact = false;
    int scale() const { return compact ? 7 : 1; }
    int sample(int n) { return rng() % n; }
    int weight(int r) { return sample(2 * r + 1) - r; }

    // All units and the head see the previous state. The training-only cache
    // stores next state and pulse together for each visited state and symbol.
    int step(const Model &m, int h, int x) const {
        int field = 0, state = 0;
        const int q[] = {h & 3, (h >> 2) & 3, h >> 4};
        auto linear = [&](const Row &w) {
            return w[0] * q[0] + w[1] * q[1] + w[2] * q[2] + w[3] * x + w[4];
        };
        for (int i = 0; i < 3; ++i) {
            if (arm == Firing) field += q[i] == 2;
            if (arm == State) field += q[i];
            if (arm == Weighted) field += q[i] * m.cells[i][5];
        }
        for (int i = 0; i < 3; ++i) {
            const auto &w = m.cells[i];
            const int index = (w[0] * q[i] + w[1] + w[2] * field) & 255;
            const int y = arm == Dense ? std::clamp(linear(w), 0, 3) : activation[index][w[3 + x]];
            state |= y << (2 * i);
        }
        return state | ((linear(m.head) >= 0) << 6);
    }

    int loss(const Model &m, int ceiling) const {
        uint8_t cache[128] = {};
        unsigned support[] = {1, 1, 1};  // include initial zeros
        int error = 0;
        for (const auto &e : train) {
            int h = 0, total = 0;
            for (char x : e.word) {
                auto &y = cache[2 * h + x];
                if (!y) y = 128 | step(m, h, x);
                total += (y >> 6) & 1;
                h = y & 63;
                if (compact)
                    for (int i = 0; i < 3; ++i)
                        support[i] |= 1u << ((h >> (2 * i)) & 3);
            }
            error += scale() * std::abs(e.count - total);
            if (error > ceiling) break;
        }
        if (compact)
            for (unsigned values : support)
                error += std::max(0, __builtin_popcount(values) - 2);
        return error;
    }

    // Favor simple rules: zeros, small weights, quarter-bank strides, and
    // tied input codes. Full-range proposals keep other values accessible.
    void mutate(Row &w, int j, bool head) {
        if (head || arm == Dense) {
            const int r = head ? 8 : 3;
            if (sample(2)) w[j] = std::clamp(w[j] + (sample(2) ? 1 : -1), -r, r);
            else w[j] = weight(sample(2) ? r : 1);
        } else if (j < 3) {
            if ((j == 2 && arm == Independent) || (j != 1 && sample(3) == 0)) w[j] = 0;
            else w[j] = (j != 1 && sample(2)) ? sample(4) * 64 : sample(256);
        } else if (j < 5) {
            w[j] = sample(2) ? sample(16) : w[7 - j];
        } else if (arm == Weighted) w[j] = weight(3);
    }

    void change(Model &m, int i, bool full) {
        const bool head = i == 3;
        Row &w = head ? m.head : m.cells[i];
        const int n = head || arm != Weighted ? 5 : 6;
        if (full) {
            w = {};
            for (int j = 0; j < n; ++j) mutate(w, j, head);
        } else {
            int j;
            do j = sample(n);
            while (!head && arm == Independent && j == 2);
            mutate(w, j, head);
        }
        // Occasionally cancel the unit's own contribution to the shared
        // field. For firing this is exact only on the support {0,2}.
        if (!head && (arm == State || arm == Weighted) && sample(3) == 0)
            w[0] = (-w[2] * (arm == State ? 1 : w[5])) & 255;
        if (!head && arm == Firing && sample(3) == 0 && w[2] % 2 == 0) w[0] = (-w[2] / 2) & 255;
    }

    // (1+1) search with neutral moves. Restart after 1,800 proposals without
    // strict local improvement. Retain the first global best on ties.
    void run(int budget) {
        int best = std::numeric_limits<int>::max(), error = 0;
        Model winner, current;
        int n = 0, stale = 0;
        while (n < budget && best >= scale()) {
            Model candidate = current;
            const bool restart = !n || stale >= 1800;
            if (restart) {
                for (int i = 0; i < 4; ++i) change(candidate, i, true);
                error = std::numeric_limits<int>::max();
                stale = 0;
            } else {
                do {
                    const int i = sample(4);
                    change(candidate, i, sample(4) == 0);
                } while (sample(4) == 0);
            }
            if (!restart && candidate.cells == current.cells && candidate.head == current.head)
                continue;
            int score = loss(candidate, error);
            ++n;
            ++stale;
            if (score <= error) {
                if (score < error) stale = 0;
                error = score;
                current = candidate;
                if (error < best) {
                    best = error;
                    winner = current;
                }
            }
        }
        auto row = [](const Row &r, int len) {
            std::cout << '[';
            for (int i = 0; i < len; ++i) std::cout << (i ? "," : "") << r[i];
            std::cout << ']';
        };
        std::cout << "{\"cells\":[";
        for (int i = 0; i < 3; ++i) {
            if (i) std::cout << ',';
            row(winner.cells[i], arm == Dense ? 5 : 6);
        }
        std::cout << "],\"head\":";
        row(winner.head, 5);
        std::cout << ",\"error\":" << best / scale() << ",\"evals\":" << n << "}\n";
    }
};

int main(int argc, char **argv) try {
    if (argc != 4 && !(argc == 5 && std::string(argv[4]) == "compact"))
        throw std::runtime_error("expected arm seed budget [compact]");
    const std::array<std::string, 5> names = {"independent", "firing", "state", "weighted",
                                              "dense"};
    auto it = std::find(names.begin(), names.end(), argv[1]);
    if (it == names.end()) throw std::runtime_error("invalid arm");
    Trainer t{Arm(it - names.begin()), std::mt19937(std::stoul(argv[2])), {}, {}};
    t.compact = argc == 5;
    int budget = std::stoi(argv[3]);
    if (budget < 1) throw std::runtime_error("invalid budget");
    // Shared 36-ID grouping, cells, head, bank and shift. Charge unused modular slots too.
    const int stored = 36 + (t.arm == Dense ? 3 * 5 + 5 : 3 * 6 + 5 + 256 + 1);
    if (stored > 999999) throw std::runtime_error("parameter cap");
    for (auto &row : t.activation) {
        int p;
        if (!(std::cin >> p) || p < 2) throw std::runtime_error("invalid modulus");
        for (int e = 0; e < 16; ++e) row[e] = (((uint64_t(e) + 1) << 48) % p) & 3;
    }
    std::string word;
    size_t tokens = 0;
    while (std::cin >> word) {
        tokens += word.size();
        if (tokens >= std::numeric_limits<int>::max() / 7)
            throw std::runtime_error("too many tokens");
        int count;
        if (!(std::cin >> count) || count < 0 || count > (int)word.size())
            throw std::runtime_error("invalid label");
        for (auto &x : word) {
            if (x != '0' && x != '1') throw std::runtime_error("invalid input bit");
            x -= '0';
        }
        t.train.push_back({word, count});
    }
    if (t.train.empty()) throw std::runtime_error("no training data");
    t.run(budget);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
