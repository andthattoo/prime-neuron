#pragma once
// Common automata, readout, targets and exact keys for both two-cell searches.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Bank = std::array<int, 3>;
using Triple = std::array<std::uint32_t, 3>;
constexpr int param_limit = 999999;
constexpr int shared_params = 2 * 4 + 3, independent_params = 3 * 2 * 4;
static_assert(shared_params <= param_limit && independent_params <= param_limit);
static_assert((shared_params - 3) * 3 + 3 * 4 == 36);
static_assert(independent_params / 2 * (1 + 2) == 36 && independent_params == 24);

struct Machine {
    Byte next[16][2]{};
    Byte yes[16]{};
};

// Each byte encodes both destination classes. The last two hold the readout.
// Reachable class count is implicit (largest destination + 1, including 0).
// All machines start at 0 and reject the empty word. Collapse both functions
// constant on nonempty inputs to the reserved all-zero key, which we exclude.
using Key = std::array<Byte, 18>;
Key minimize(const Machine& m) {
    Byte order[16] = {0};
    int n = 1, seen = 1, outputs = 0;
    for (int i = 0; i < n; ++i) {
        for (auto d : m.next[order[i]]) {
            outputs |= 1 << m.yes[d];
            if (!(seen & (1 << d))) {
                order[n++] = d;
                seen |= 1 << d;
            }
        }
    }
    if (outputs != 3) return {};

    // BFS visits states by their shortest, lexicographically first access
    // words. First occurrences therefore also give canonical class numbers.
    Byte color[16]{};
    for (int i = 0; i < n; ++i) color[order[i]] = m.yes[order[i]];
    int classes = 2;
    while (true) {
        Byte ids[512]{}, refined[16]{};
        int count = 0;
        for (int i = 0; i < n; ++i) {
            auto s = order[i];
            int sig = (m.yes[s] << 8) | (color[m.next[s][0]] << 4) | color[m.next[s][1]];
            if (!ids[sig]) ids[sig] = ++count;
            refined[s] = ids[sig] - 1;
        }
        std::copy_n(refined, 16, color);
        if (count == classes) break;
        classes = count;
    }
    Key key{};
    for (int i = 0; i < n; ++i) {
        auto s = order[i], c = color[s];
        key[c] = (color[m.next[s][0]] << 4) | color[m.next[s][1]];
        key[16 + c / 8] |= m.yes[s] << (c % 8);
    }
    return key;
}

constexpr const char* names[] = {"parity", "first", "last", "penultimate", "contains11",
                                 "contains01", "divisible3", "ones_mod3", "alternating"};
// References use a separate rejecting start (0). The other states use
// indices 1+s so a zero remainder may accept after a nonempty prefix.
Key reference(int task) {
    Machine m;
    for (int i = 0; i <= 4; ++i) {
        int s = std::max(0, i - 1);
        for (int x : {0, 1}) {
            int d;
            bool yes;
            switch (task) {
                case 0: d = s ^ x; yes = d; break;
                case 1: d = i ? s : x; yes = d; break;
                case 2: d = x; yes = d; break;
                case 3: d = (2*s + x) % 4; yes = d >= 2; break;
                case 4:
                case 5:
                    d = s == 2 || (s == 1 && x) ? 2 : int(x == (task == 4));
                    yes = d == 2;
                    break;
                case 6: d = (2*s + x) % 3; yes = d == 0; break;
                case 7: d = (s + x) % 3; yes = d == 0; break;
                case 8: d = i && (s == 2 || s == x) ? 2 : x; yes = d != 2; break;
                default: throw std::logic_error("Bad target");
            }
            m.next[i][x] = 1 + d;
            m.yes[1 + d] = yes;
        }
    }
    return minimize(m);
}

// Precompute contributions for each row, solely to accelerate enumeration.
// State = h0 + 4*h1. A row holds W[i,0], W[i,1], E[i,0], E[i,1].
using Row = std::array<Byte, 32>;
std::vector<Row> rows(int p, int levels) {
    std::vector<Row> table;
    int weights = p ? levels : 2;
    auto w = [=](int v) { return p ? v - levels / 2 : 2 * v - 1; };
    for (int a = 0; a < weights; ++a)
    for (int b = 0; b < weights; ++b)
    for (int c = 0; c < levels; ++c)
    for (int d = 0; d < levels; ++d) {
        Row row{};
        for (int h = 0; h < 16; ++h) {
            for (int x : {0, 1}) {
                int v = x ? d : c;
                int e = p || levels == 2 ? w(v) : v;
                int z = w(a) * (h % 4) + w(b) * (h / 4) + e;
                row[2*h+x] = p ? ((z % p + p) % p) % 4 : std::clamp(z, 0, 3);
            }
        }
        table.push_back(row);
    }
    return table;
}

template <class Emit>
void generate(int p, int levels, Emit emit) {
    Machine m;
    for (int h = 0; h < 16; ++h) m.yes[h] = (h % 4) >= 2;
    auto table = rows(p, levels);
    for (auto& lo : table) {
        for (auto& hi : table) {
            for (int h = 0; h < 16; ++h)
                for (int x : {0, 1})
                    m.next[h][x] = lo[2*h+x] + 4 * hi[2*h+x];
            emit(minimize(m));
        }
    }
}

}  // namespace
