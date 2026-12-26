// Exhaustive certificate for the delayed-digit task. Compile with
// clang++ -O3 -std=c++17 independent_bound.cpp -o independent_bound
//
// Restrict the alphabet to one letter (0) and one digit (1). Every exact
// predictor must distinguish all 8 padded three-bit suffixes. Appending
// letters reveals the three bits in order in the successive count increments.
// Thus for any two prefixes with unequal suffixes at least one cell must
// distinguish them. We test only prefixes of lengths 0..7. This necessary
// condition allows any memoryless readout and arbitrary private four-state
// dynamics. It assumes a fixed start, independent deterministic updates,
// and no feedback of the counter, position or other external memory.
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

constexpr int end_id = 1 << 8;  // prefix IDs are binary strings with a leading 1
using Trace = std::array<unsigned char, end_id>;

std::vector<Trace> all_cells() {
    std::vector<Trace> cells;
    for (int packed = 0; packed < (1 << 16); ++packed) {
        // Name states in order of discovery, starting at 0. Scan both outgoing
        // edges of each discovered state. Unreachable rows are zeroed.
        int edges[8];
        int discovered = 1;
        bool canonical = true;
        for (int i = 0; i < 8; ++i) {
            int dst = (packed >> (2 * i)) & 3;
            if ((i / 2 >= discovered && dst != 0) || dst > discovered) {
                canonical = false;
                break;
            }
            if (dst == discovered) ++discovered;
            edges[i] = dst;
        }
        if (!canonical) continue;
        Trace trace{};
        for (int u = 2; u < end_id; ++u)
            trace[u] = edges[2 * trace[u / 2] + u % 2];
        cells.push_back(trace);
    }
    return cells;
}

int main() {
    const auto cells = all_cells();
    constexpr int n = 5477;  // includes 1-, 2- and 3-state cells
    if (cells.size() != n) return 2;
    Trace suffix{};
    for (int u = 2; u < end_id; ++u)
        suffix[u] = (2 * suffix[u / 2] + u % 2) % 8;

    using Bits = std::array<std::uint64_t, (n + 63) / 64>;
    // separate[u][v] is the set of cells that distinguish prefixes u and v.
    static Bits separate[end_id][end_id];
    for (int u = 1; u < end_id; ++u)
        for (int v = 1; v < u; ++v)
            for (int k = 0; k < n; ++k)
                if (cells[k][u] != cells[k][v])
                    separate[u][v][k / 64] |= std::uint64_t{1} << (k % 64);

    // Each unordered pair of cells is combined with ALL possible third cells.
    // The order and state names of the three cells cannot affect collisions.
    std::uint64_t pairs = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            ++pairs;
            Bits possible;
            possible.fill(~std::uint64_t{0});
            possible.back() >>= (64 - n % 64) % 64;

            // Linked lists of prefixes for each joint state of i,j.
            std::array<int, 16> head{};
            std::array<int, end_id> prev;
            bool any = true;
            for (int u = 1; any && u < end_id; ++u) {
                int bin = 4 * cells[i][u] + cells[j][u];
                for (int v = head[bin]; any && v; v = prev[v]) {
                    if (suffix[u] == suffix[v]) continue;
                    std::uint64_t nonempty = 0;
                    for (std::size_t b = 0; b < possible.size(); ++b) {
                        possible[b] &= separate[u][v][b];
                        nonempty |= possible[b];
                    }
                    any = nonempty != 0;
                }
                prev[u] = head[bin];
                head[bin] = u;
            }
            if (any) {
                std::cerr << "Inconclusive at pair " << i << ' ' << j << '\n';
                return 1;
            }
        }
    }
    std::cout << n << " canonical cells, " << pairs
              << " pairs, zero compatible triples.\n";
}
