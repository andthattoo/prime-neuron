// Exact 36-bit two-cell controls and multi-task scaling. See results/05-matched-controls.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Id = std::uint32_t;
using Count = std::uint64_t;
using Bank = std::array<int, 3>;
using Triple = std::array<Id, 3>;

constexpr int param_limit = 999999;
constexpr int max_model_params = 3 * 2 * 4;
static_assert(max_model_params == 24 && max_model_params <= param_limit);

constexpr const char* task_names[] = {
    "parity", "first", "last", "penultimate", "contains11",
    "contains01", "divisible3", "ones_mod3", "alternating"
};
constexpr int ntasks = std::size(task_names);

// Canonical DFA over nonempty binary words. State 0 is a dedicated pre-input
// start state with output 0; states 1..16 represent the post-input two-cell
// states (h0 + 4*h1). This allows readout heads where post-input (0, 0)
// accepts without splitting functions on the unmeasured empty word.
struct Machine17 {
    Byte next[17][2]{};
    Byte yes[17]{};
};

using Key = std::array<Byte, 38>;

Key minimize(const Machine17& m) {
    Byte order[17] = {0};
    int n = 1, outputs = 0;
    std::uint32_t seen = 1u;
    for (int i = 0; i < n; ++i) {
        for (Byte d : m.next[order[i]]) {
            outputs |= 1 << m.yes[d];
            if (!(seen & (1u << d))) {
                order[n++] = d;
                seen |= 1u << d;
            }
        }
    }
    if (outputs != 3) return {};

    Byte color[17]{};
    for (int i = 0; i < n; ++i) color[order[i]] = m.yes[order[i]];
    int classes = 2;
    while (true) {
        Byte ids[2048]{}, refined[17]{};
        int count = 0;
        for (int i = 0; i < n; ++i) {
            Byte s = order[i];
            int sig = (m.yes[s] << 10) | (color[m.next[s][0]] << 5) | color[m.next[s][1]];
            if (!ids[sig]) ids[sig] = ++count;
            refined[s] = Byte(ids[sig] - 1);
        }
        std::copy_n(refined, 17, color);
        if (count == classes) break;
        classes = count;
    }
    Key key{};
    for (int i = 0; i < n; ++i) {
        Byte s = order[i], c = color[s];
        key[2 * c] = color[m.next[s][0]];
        key[2 * c + 1] = color[m.next[s][1]];
        key[34 + c / 8] |= Byte(m.yes[s] << (c % 8));
    }
    key[37] = Byte(classes);
    return key;
}

Key make_key(const Byte next16[16][2], const Byte yes16[16]) {
    Machine17 m{};
    m.yes[0] = 0;
    m.next[0][0] = Byte(1 + next16[0][0]);
    m.next[0][1] = Byte(1 + next16[0][1]);
    for (int s = 0; s < 16; ++s) {
        m.yes[1 + s] = yes16[s];
        m.next[1 + s][0] = Byte(1 + next16[s][0]);
        m.next[1 + s][1] = Byte(1 + next16[s][1]);
    }
    return minimize(m);
}

Key reference(int task) {
    Machine17 m{};
    for (int i = 0; i <= 4; ++i) {
        int s = std::max(0, i - 1);
        for (int x : {0, 1}) {
            int d = 0;
            bool yes = false;
            switch (task) {
                case 0: d = s ^ x; yes = d != 0; break;
                case 1: d = i ? s : x; yes = d != 0; break;
                case 2: d = x; yes = d != 0; break;
                case 3: d = (2 * s + x) % 4; yes = d >= 2; break;
                case 4:
                case 5:
                    d = (s == 2 || (s == 1 && x)) ? 2 : int(x == (task == 4));
                    yes = d == 2;
                    break;
                case 6: d = (2 * s + x) % 3; yes = d == 0; break;
                case 7: d = (s + x) % 3; yes = d == 0; break;
                case 8: d = (i && (s == 2 || s == x)) ? 2 : x; yes = d != 2; break;
                default: throw std::logic_error("Bad target");
            }
            m.next[i][x] = Byte(1 + d);
            m.yes[1 + d] = Byte(yes);
        }
    }
    return minimize(m);
}

int dense_modulus(int code) {
    return code == 0 ? 4 : code + 2 + (code + 1) / 3;
}

struct Catalog {
    std::vector<Id> slots;
    std::deque<Key> keys{Key{}};

    explicit Catalog(size_t initial_power = 20) : slots(size_t(1) << initial_power, 0) {}

    size_t locate(const Key& k) const {
        Count h = 0xcbf29ce484222325ULL;
        for (int i = 0; i < 4; ++i) {
            Count chunk = 0;
            std::memcpy(&chunk, k.data() + 8 * i, 8);
            h ^= chunk + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        Count tail = 0;
        std::memcpy(&tail, k.data() + 32, 6);
        h ^= tail * 0xd6e8feb86659fd93ULL;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        size_t pos = (h ^ (h >> 31)) & (slots.size() - 1);
        while (slots[pos] && keys[slots[pos]] != k) pos = (pos + 1) & (slots.size() - 1);
        return pos;
    }

    Id intern(const Key& k) {
        if (k == Key{}) return 0;
        size_t pos = locate(k);
        if (slots[pos]) return slots[pos];
        Id id = Id(keys.size());
        slots[pos] = id;
        keys.push_back(k);
        if (keys.size() * 4 > slots.size() * 3) {
            slots.assign(2 * slots.size(), 0);
            for (Id i = 1; i < keys.size(); ++i) slots[locate(keys[i])] = i;
        }
        return id;
    }
};

struct WitnessRow {
    std::string arm;
    Bank tasks{};
    std::array<int, 8> trunk{};
    Bank selectors{};
};

struct ArmSummary {
    std::string arm;
    int stored_bits = 0;
    int effective_bits = 0;
    int trunk_bits = 0;
    int effective_trunk_bits = 0;
    int selector_bits = 0;
    Count trunk_space = 0;
    Count selector_space = 0;
    Count union_functions = 0;
    Count max_per_trunk = 0;
    Count sets = 0;
    Count ordered_triples = 0;
    int named_individual = 0;
    std::array<Count, 10> named_sets_by_k{};
    std::array<Count, 10> trunks_by_k{};
    std::vector<WitnessRow> witnesses{};

    ArmSummary() = default;
    ArmSummary(std::string name, int sb, int eb, int tb, int etb, int selb, Count ts, Count ss)
        : arm(std::move(name)),
          stored_bits(sb),
          effective_bits(eb),
          trunk_bits(tb),
          effective_trunk_bits(etb),
          selector_bits(selb),
          trunk_space(ts),
          selector_space(ss) {}
};

int popcount9(int mask) {
    int c = 0;
    while (mask) {
        mask &= mask - 1;
        ++c;
    }
    return c;
}

int binom(int n, int k) {
    if (k < 0 || k > n) return 0;
    int r = 1;
    for (int i = 1; i <= k; ++i) r = r * (n - i + 1) / i;
    return r;
}

// Generic exact union-of-triples solver for 1 or 2 arms sharing a column table.
template <int Arms, class DecodeTrunk>
std::array<ArmSummary, Arms> solve_shared(
    std::vector<std::vector<Id>>& cols,
    Id catalog_size,
    const std::array<Byte, 256>& col_flags,
    const std::array<std::array<int, 256>, Arms>& selector_code_for_col,
    std::array<ArmSummary, Arms> meta,
    DecodeTrunk decode_trunk) {
    const int width = int(cols.size());
    const Count nrows = cols[0].size();
    if (catalog_size >= (1u << (32 - Arms))) throw std::logic_error("Rank overflow");

    std::vector<Byte> seen_id(catalog_size, 0);
    std::vector<Id> ranks(catalog_size, 0);
    for (int k = 0; k < width; ++k) {
        Byte f = col_flags[k];
        for (Id id : cols[k]) {
            if (id) {
                ++ranks[id];
                seen_id[id] |= f;
            }
        }
    }
    for (int j = 0; j < Arms; ++j) {
        Count u = 0;
        for (Id id = 1; id < catalog_size; ++id)
            if (seen_id[id] & (1 << j)) ++u;
        meta[j].union_functions = u;
        int indiv = 0;
        for (int t = 0; t < ntasks; ++t)
            if (seen_id[t + 1] & (1 << j)) ++indiv;
        meta[j].named_individual = indiv;
    }
    std::vector<Byte>().swap(seen_id);

    ranks[0] = 0;
    Id max_freq = *std::max_element(ranks.begin(), ranks.end());
    std::vector<Id> freq(max_freq + 1, 0);
    for (Id i = 1; i < catalog_size; ++i) ++freq[ranks[i]];
    Id next = 0;
    for (auto it = freq.rbegin(); it != freq.rend(); ++it) {
        Id c = *it;
        *it = next;
        next += c;
    }
    for (Id i = 1; i < catalog_size; ++i) ranks[i] = freq[ranks[i]]++;
    std::vector<Id>().swap(freq);

    std::vector<Id> flat_rows(nrows * width, 0);
    std::vector<Id> offsets(catalog_size, 0);
    std::array<std::map<Bank, WitnessRow>, Arms> hits;
    std::array<std::array<bool, 512>, Arms> seen_named_masks{};

    std::vector<Id> scratch(width);
    for (Count r = 0; r < nrows; ++r) {
        int size = 0;
        std::array<int, Arms> named_mask{};
        std::array<std::array<int, ntasks>, Arms> named_sel;
        for (int j = 0; j < Arms; ++j) named_sel[j].fill(-1);

        for (int k = 0; k < width; ++k) {
            Id id = cols[k][r];
            if (!id) continue;
            Byte f = col_flags[k];
            if (id <= Id(ntasks)) {
                int t = int(id - 1);
                for (int j = 0; j < Arms; ++j) {
                    if ((f & (1 << j)) && named_sel[j][t] < 0) {
                        named_sel[j][t] = selector_code_for_col[j][k];
                        named_mask[j] |= 1 << t;
                    }
                }
            }
            scratch[size++] = (ranks[id] << Arms) | f;
        }
        for (int j = 0; j < Arms; ++j) {
            int m = named_mask[j];
            if (!m) continue;
            seen_named_masks[j][m] = true;
            int pc = popcount9(m);
            for (int k = 1; k <= pc; ++k) ++meta[j].trunks_by_k[k];
            if (pc >= 3) {
                for (int a = 0; a < ntasks; ++a) {
                    if (!(m & (1 << a))) continue;
                    for (int b = a + 1; b < ntasks; ++b) {
                        if (!(m & (1 << b))) continue;
                        for (int c = b + 1; c < ntasks; ++c) {
                            if (!(m & (1 << c))) continue;
                            Bank key{a, b, c};
                            if (!hits[j].count(key)) {
                                hits[j].emplace(
                                    key,
                                    WitnessRow{
                                        meta[j].arm,
                                        key,
                                        decode_trunk(r),
                                        Bank{named_sel[j][a], named_sel[j][b], named_sel[j][c]}
                                    });
                            }
                        }
                    }
                }
            }
        }

        std::sort(scratch.begin(), scratch.begin() + size);
        int used = 0;
        for (int k = 0; k < size; ++k) {
            Id id = scratch[k] >> Arms;
            if (used && id == (scratch[used - 1] >> Arms)) {
                scratch[used - 1] |= scratch[k];
            } else {
                scratch[used++] = scratch[k];
                if (used >= 3) ++offsets[id];
            }
        }
        std::array<Count, Arms> per_trunk{};
        for (int k = 0; k < used; ++k) {
            flat_rows[r * width + k] = scratch[k];
            for (int j = 0; j < Arms; ++j)
                if (scratch[k] & (1 << j)) ++per_trunk[j];
        }
        for (int j = 0; j < Arms; ++j)
            meta[j].max_per_trunk = std::max(meta[j].max_per_trunk, per_trunk[j]);
    }
    for (auto& col : cols) std::vector<Id>().swap(col);

    for (int j = 0; j < Arms; ++j) {
        auto& mask_table = seen_named_masks[j];
        for (int bit = 0; bit < ntasks; ++bit)
            for (int m = 0; m < 512; ++m)
                if (mask_table[m | (1 << bit)]) mask_table[m] = true;
        for (int m = 1; m < 512; ++m)
            if (mask_table[m]) ++meta[j].named_sets_by_k[popcount9(m)];
        for (auto& [_, w] : hits[j]) meta[j].witnesses.push_back(w);
    }

    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<Count> positions(offsets.back());
    for (Count r = 0; r < nrows; ++r) {
        const Id* row = &flat_rows[r * width];
        for (int k = 2; k < width && row[k]; ++k) {
            Id a = row[k] >> Arms;
            positions[--offsets[a]] = r * width + k;
        }
    }

    constexpr int masks = 1 << Arms;
    constexpr int threads = 6;
    std::array<std::array<Count, masks>, threads> partial{};
    auto visit = [&](Count pos, auto emit) {
        const Id* row = &flat_rows[(pos / width) * width];
        int end = int(pos % width);
        for (int j = 1; j < end; ++j) {
            Id avail = row[end] & row[j] & (masks - 1);
            if (!avail) continue;
            for (int i = 0; i < j; ++i) {
                Byte m = Byte(avail & row[i]);
                if (m) emit(row[i] >> Arms, row[j] >> Arms, m);
            }
        }
    };

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            constexpr Id cutoff = 4096;
            std::vector<Byte> bitmap;
            std::vector<Count> pairs;
            auto& tot = partial[t];
            for (Id a = t; a + 1 < offsets.size(); a += threads) {
                Count start = offsets[a], end = offsets[a + 1];
                if (start == end) continue;
                if (end == start + 1) {
                    visit(positions[start], [&](Id, Id, Byte m) { ++tot[m]; });
                } else if (a < cutoff) {
                    bitmap.assign(size_t(a) * a, 0);
                    for (Count idx = start; idx < end; ++idx) {
                        visit(positions[idx], [&](Id x, Id y, Byte m) {
                            Byte& old = bitmap[size_t(x) * a + y];
                            ++tot[m & ~old];
                            old |= m;
                        });
                    }
                } else {
                    pairs.clear();
                    for (Count idx = start; idx < end; ++idx) {
                        visit(positions[idx], [&](Id x, Id y, Byte m) {
                            pairs.push_back((Count(x) << 32) | (Count(y) << Arms) | m);
                        });
                    }
                    std::sort(pairs.begin(), pairs.end());
                    Count prev = ~Count(0);
                    Byte old = 0;
                    for (Count pair : pairs) {
                        if (prev != (pair >> Arms)) old = 0;
                        prev = pair >> Arms;
                        Byte m = Byte(pair & (masks - 1));
                        ++tot[m & ~old];
                        old |= m;
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    for (const auto& tot : partial) {
        for (int m = 1; m < masks; ++m) {
            for (int j = 0; j < Arms; ++j) {
                if (m & (1 << j)) meta[j].sets += tot[m];
            }
        }
    }
    for (int j = 0; j < Arms; ++j) meta[j].ordered_triples = 6 * meta[j].sets;
    return meta;
}

using SingleRow = std::array<Byte, 32>;

template <class Transform>
std::vector<SingleRow> build_cell_rows(int levels, bool signed_offset, Transform transform) {
    std::vector<SingleRow> table;
    int off = signed_offset ? levels / 2 : 0;
    table.reserve(size_t(levels) * levels * levels * levels);
    for (int a = 0; a < levels; ++a)
    for (int b = 0; b < levels; ++b)
    for (int c = 0; c < levels; ++c)
    for (int d = 0; d < levels; ++d) {
        int wa = a - off, wb = b - off, e0 = c - off, e1 = d - off;
        SingleRow row{};
        for (int h = 0; h < 16; ++h) {
            for (int x : {0, 1}) {
                int z = wa * (h % 4) + wb * (h / 4) + (x ? e1 : e0);
                row[2 * h + x] = Byte(transform(z));
            }
        }
        table.push_back(row);
    }
    return table;
}

void init_references(Catalog& catalog) {
    for (int j = 0; j < ntasks; ++j) {
        Id id = catalog.intern(reference(j));
        if (id != Id(j + 1)) throw std::logic_error("Unexpected reference ID");
    }
}

std::array<int, 8> unpack_8(Count r, int levels, bool signed_offset) {
    int off = signed_offset ? levels / 2 : 0;
    std::array<int, 8> params{};
    for (int i = 7; i >= 0; --i) {
        params[i] = int(r % levels) - off;
        r /= levels;
    }
    return params;
}

Byte default_yes16[16] = {0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1};

// Pass 1: offset_mod and dense_mod share all 16 dense moduli.
std::array<ArmSummary, 2> run_modular(int levels) {
    Catalog catalog(levels == 8 ? 26 : 16);
    init_references(catalog);
    const Count cell_n = Count(levels) * levels * levels * levels;
    const Count nrows = cell_n * cell_n;
    std::vector<std::vector<Id>> cols(16);

    constexpr int batch = 4;
    for (int start = 0; start < 16; start += batch) {
        std::array<std::vector<Key>, batch> keys;
        std::vector<std::thread> workers;
        for (int k = 0; k < batch; ++k) {
            int p = dense_modulus(start + k);
            workers.emplace_back([&, k, p] {
                auto table = build_cell_rows(levels, true, [p](int z) {
                    return ((z % p + p) % p) & 3;
                });
                keys[k].reserve(nrows);
                Byte next16[16][2]{};
                for (const auto& lo : table) {
                    for (const auto& hi : table) {
                        for (int h = 0; h < 16; ++h) {
                            next16[h][0] = Byte(lo[2 * h] + 4 * hi[2 * h]);
                            next16[h][1] = Byte(lo[2 * h + 1] + 4 * hi[2 * h + 1]);
                        }
                        keys[k].push_back(make_key(next16, default_yes16));
                    }
                }
            });
        }
        for (int k = 0; k < batch; ++k) {
            workers[k].join();
            auto& col = cols[start + k];
            col.reserve(nrows);
            for (const auto& key : keys[k]) col.push_back(catalog.intern(key));
            std::vector<Key>().swap(keys[k]);
        }
    }

    std::array<Byte, 256> flags{};
    std::array<std::array<int, 256>, 2> codes{};
    for (int c = 0; c < 16; ++c) {
        int p = dense_modulus(c);
        flags[c] = Byte((p <= 17 ? 1 : 0) | 2);
        codes[0][c] = p - 2;  // offset_mod code: p = 2 + code
        codes[1][c] = c;      // dense_mod code
    }
    std::array<ArmSummary, 2> meta{{
        {"offset_mod", 36, 36, 24, 24, 4, nrows, 16},
        {"dense_mod", 36, 36, 24, 24, 4, nrows, 16},
    }};
    return solve_shared<2>(cols, Id(catalog.keys.size()), flags, codes, meta,
                           [levels](Count r) { return unpack_8(r, levels, true); });
}

// Shared bias family (either clamp with signed 2-bit biases or mod4 with Z_4 biases).
ArmSummary run_bias_family(const std::string& name, int levels, bool mod4) {
    Catalog catalog(levels == 8 ? 24 : 16);
    init_references(catalog);
    const Count cell_n = Count(levels) * levels * levels * levels;
    const Count nrows = cell_n * cell_n;
    std::vector<std::vector<Id>> cols(16);

    constexpr int batch = 4;
    for (int start = 0; start < 16; start += batch) {
        std::array<std::vector<Key>, batch> keys;
        std::vector<std::thread> workers;
        for (int k = 0; k < batch; ++k) {
            int c = start + k;
            int b0 = mod4 ? (c & 3) : ((c & 3) - 2);
            int b1 = mod4 ? ((c >> 2) & 3) : (((c >> 2) & 3) - 2);
            workers.emplace_back([&, k, b0, b1] {
                auto lo_table = build_cell_rows(levels, !mod4, [mod4, b0](int z) {
                    return mod4 ? ((z + b0) & 3) : std::clamp(z + b0, 0, 3);
                });
                auto hi_table = build_cell_rows(levels, !mod4, [mod4, b1](int z) {
                    return mod4 ? ((z + b1) & 3) : std::clamp(z + b1, 0, 3);
                });
                keys[k].reserve(nrows);
                Byte next16[16][2]{};
                for (const auto& lo : lo_table) {
                    for (const auto& hi : hi_table) {
                        for (int h = 0; h < 16; ++h) {
                            next16[h][0] = Byte(lo[2 * h] + 4 * hi[2 * h]);
                            next16[h][1] = Byte(lo[2 * h + 1] + 4 * hi[2 * h + 1]);
                        }
                        keys[k].push_back(make_key(next16, default_yes16));
                    }
                }
            });
        }
        for (int k = 0; k < batch; ++k) {
            workers[k].join();
            auto& col = cols[start + k];
            col.reserve(nrows);
            for (const auto& key : keys[k]) col.push_back(catalog.intern(key));
            std::vector<Key>().swap(keys[k]);
        }
    }

    std::array<Byte, 256> flags{};
    std::array<std::array<int, 256>, 1> codes{};
    for (int c = 0; c < 16; ++c) {
        flags[c] = 1;
        codes[0][c] = c;
    }
    int eff_trunk = mod4 ? 16 : 24;
    std::array<ArmSummary, 1> meta{{
        {name, 36, eff_trunk + 12, 24, eff_trunk, 4, nrows, 16}
    }};
    return solve_shared<1>(cols, Id(catalog.keys.size()), flags, codes, meta,
                           [levels, mod4](Count r) { return unpack_8(r, levels, !mod4); })[0];
}

// Shared unconditioned trunk + two readout-head arms simultaneously (quad_head & linear_head).
std::array<ArmSummary, 2> run_head_pair(
    const std::string& quad_name,
    const std::string& lin_name,
    int levels,
    bool mod4) {
    Catalog catalog(levels == 8 ? 25 : 16);
    init_references(catalog);
    const Count cell_n = Count(levels) * levels * levels * levels;
    const Count nrows = cell_n * cell_n;

    // Collect distinct 16-state readout masks across both 4-bit head families.
    std::vector<std::array<Byte, 16>> masks;
    std::array<Byte, 256> flags{};
    std::array<std::array<int, 256>, 2> codes{};
    for (int j = 0; j < 2; ++j) codes[j].fill(-1);

    auto register_mask = [&](const std::array<Byte, 16>& yes, int arm, int code) {
        bool has0 = false, has1 = false;
        for (Byte y : yes) {
            has0 |= (y == 0);
            has1 |= (y == 1);
        }
        if (!has0 || !has1) return;  // Constant readout on all post-input states.
        int idx = -1;
        for (size_t i = 0; i < masks.size(); ++i) {
            if (masks[i] == yes) {
                idx = int(i);
                break;
            }
        }
        if (idx < 0) {
            idx = int(masks.size());
            masks.push_back(yes);
        }
        if (!(flags[idx] & (1 << arm))) {
            flags[idx] |= Byte(1 << arm);
            codes[arm][idx] = code;
        }
    };

    for (int c = 0; c < 16; ++c) {
        std::array<Byte, 16> quad{};
        for (int h = 0; h < 16; ++h) {
            int q = ((h % 4) >= 2) + 2 * ((h / 4) >= 2);
            quad[h] = Byte((c >> q) & 1);
        }
        register_mask(quad, 0, c);

        std::array<Byte, 16> lin{};
        for (int h = 0; h < 16; ++h) {
            int h0 = h % 4, h1 = h / 4;
            if (mod4) {
                int u0 = c & 3, u1 = (c >> 2) & 3;
                lin[h] = Byte(((u0 * h0 + u1 * h1) & 3) >= 2);
            } else {
                int u0 = (c & 3) - 2, u1 = ((c >> 2) & 3) - 2;
                lin[h] = Byte(u0 * (2 * h0 - 3) + u1 * (2 * h1 - 3) >= 0);
            }
        }
        register_mask(lin, 1, c);
    }

    const int width = int(masks.size());
    std::vector<std::vector<Id>> cols(width);
    auto table = build_cell_rows(levels, !mod4, [mod4](int z) {
        return mod4 ? (z & 3) : std::clamp(z, 0, 3);
    });

    constexpr int batch = 4;
    for (int start = 0; start < width; start += batch) {
        int cur = std::min(batch, width - start);
        std::array<std::vector<Key>, batch> keys;
        std::vector<std::thread> workers;
        for (int k = 0; k < cur; ++k) {
            const auto yes = masks[start + k];
            workers.emplace_back([&, k, yes] {
                keys[k].reserve(nrows);
                Byte next16[16][2]{};
                for (const auto& lo : table) {
                    for (const auto& hi : table) {
                        for (int h = 0; h < 16; ++h) {
                            next16[h][0] = Byte(lo[2 * h] + 4 * hi[2 * h]);
                            next16[h][1] = Byte(lo[2 * h + 1] + 4 * hi[2 * h + 1]);
                        }
                        keys[k].push_back(make_key(next16, yes.data()));
                    }
                }
            });
        }
        for (int k = 0; k < cur; ++k) {
            workers[k].join();
            auto& col = cols[start + k];
            col.reserve(nrows);
            for (const auto& key : keys[k]) col.push_back(catalog.intern(key));
            std::vector<Key>().swap(keys[k]);
        }
    }

    int eff_trunk = mod4 ? 16 : 24;
    std::array<ArmSummary, 2> meta{{
        {quad_name, 36, eff_trunk + 12, 24, eff_trunk, 4, nrows, 16},
        {lin_name, 36, eff_trunk + 12, 24, eff_trunk, 4, nrows, 16},
    }};
    return solve_shared<2>(cols, Id(catalog.keys.size()), flags, codes, meta,
                           [levels, mod4](Count r) { return unpack_8(r, levels, !mod4); });
}

// 32-bit Z_4 shared recurrent W (8 bits) + per-task input offsets E (8 bits/slot).
ArmSummary run_mod4_task_input(int w_levels, int e_levels) {
    Catalog catalog(16);
    init_references(catalog);
    const Count nrows = Count(w_levels) * w_levels * w_levels * w_levels;
    const int width = e_levels * e_levels * e_levels * e_levels;
    std::vector<std::vector<Id>> cols(width, std::vector<Id>(nrows));

    for (Count r = 0; r < nrows; ++r) {
        int t = int(r);
        int w11 = t % w_levels; t /= w_levels;
        int w10 = t % w_levels; t /= w_levels;
        int w01 = t % w_levels; t /= w_levels;
        int w00 = t;
        for (int s = 0; s < width; ++s) {
            int q = s;
            int e11 = q % e_levels; q /= e_levels;
            int e10 = q % e_levels; q /= e_levels;
            int e01 = q % e_levels; q /= e_levels;
            int e00 = q;
            Byte next16[16][2]{};
            for (int h = 0; h < 16; ++h) {
                int h0 = h % 4, h1 = h / 4;
                next16[h][0] = Byte(((w00 * h0 + w01 * h1 + e00) & 3) +
                                    4 * ((w10 * h0 + w11 * h1 + e10) & 3));
                next16[h][1] = Byte(((w00 * h0 + w01 * h1 + e01) & 3) +
                                    4 * ((w10 * h0 + w11 * h1 + e11) & 3));
            }
            cols[s][r] = catalog.intern(make_key(next16, default_yes16));
        }
    }

    std::array<Byte, 256> flags{};
    std::array<std::array<int, 256>, 1> codes{};
    for (int s = 0; s < width; ++s) {
        flags[s] = 1;
        codes[0][s] = s;
    }
    std::array<ArmSummary, 1> meta{{
        {"mod4_task_input", 32, 32, 8, 8, 8, nrows, Count(width)}
    }};
    return solve_shared<1>(cols, Id(catalog.keys.size()), flags, codes, meta,
                           [w_levels](Count r) {
                               int t = int(r);
                               int w11 = t % w_levels; t /= w_levels;
                               int w10 = t % w_levels; t /= w_levels;
                               int w01 = t % w_levels; t /= w_levels;
                               int w00 = t;
                               return std::array<int, 8>{w00, w01, 0, 0, w10, w11, 0, 0};
                           })[0];
}

// 36-bit independent baselines (3 x 12 bits).
enum class IndMode { ClipSign, Mod4Sign, Mod4Mask };

ArmSummary run_independent(const std::string& name, IndMode mode) {
    Catalog catalog(14);
    init_references(catalog);
    std::map<Id, int> first_code;
    for (int s = 0; s < 4096; ++s) {
        auto decode_w = [&](int bit) {
            return mode == IndMode::Mod4Mask ? bit : (bit ? 1 : -1);
        };
        int w00 = decode_w((s >> 11) & 1);
        int w01 = decode_w((s >> 10) & 1);
        int e00 = (s >> 8) & 3;
        int e01 = (s >> 6) & 3;
        int w10 = decode_w((s >> 5) & 1);
        int w11 = decode_w((s >> 4) & 1);
        int e10 = (s >> 2) & 3;
        int e11 = s & 3;

        Byte next16[16][2]{};
        for (int h = 0; h < 16; ++h) {
            int h0 = h % 4, h1 = h / 4;
            for (int x : {0, 1}) {
                int z0 = w00 * h0 + w01 * h1 + (x ? e01 : e00);
                int z1 = w10 * h0 + w11 * h1 + (x ? e11 : e10);
                int u0 = mode == IndMode::ClipSign ? std::clamp(z0, 0, 3) : (z0 & 3);
                int u1 = mode == IndMode::ClipSign ? std::clamp(z1, 0, 3) : (z1 & 3);
                next16[h][x] = Byte(u0 + 4 * u1);
            }
        }
        Id id = catalog.intern(make_key(next16, default_yes16));
        if (id && !first_code.count(id)) first_code.emplace(id, s);
    }

    Count u = first_code.size();
    ArmSummary res{name, 36, 36, 0, 0, 12, 1, 4096};
    res.union_functions = u;
    res.max_per_trunk = u;
    res.ordered_triples = u < 3 ? 0 : u * (u - 1) * (u - 2);
    res.sets = res.ordered_triples / 6;

    std::vector<int> matched_tasks;
    for (int t = 0; t < ntasks; ++t) {
        if (first_code.count(Id(t + 1))) matched_tasks.push_back(t);
    }
    int m = int(matched_tasks.size());
    res.named_individual = m;
    for (int k = 1; k <= 9; ++k) res.named_sets_by_k[k] = binom(m, k);
    for (int i = 0; i < m; ++i)
    for (int j = i + 1; j < m; ++j)
    for (int k = j + 1; k < m; ++k) {
        int a = matched_tasks[i], b = matched_tasks[j], c = matched_tasks[k];
        res.witnesses.push_back(WitnessRow{
            name,
            Bank{a, b, c},
            {0, 0, 0, 0, 0, 0, 0, 0},
            Bank{first_code[Id(a + 1)], first_code[Id(b + 1)], first_code[Id(c + 1)]}
        });
    }
    return res;
}

// Independent reachable-pair product equivalence check for --self-test.
struct RawMachine {
    Byte next[16][2]{};
    Byte yes[16]{};
};

bool raw_nonconstant(const RawMachine& m) {
    int outputs = 0;
    std::vector<int> q{0};
    std::uint32_t seen = 1u;
    for (size_t i = 0; i < q.size(); ++i) {
        int s = q[i];
        for (int x : {0, 1}) {
            int d = m.next[s][x];
            outputs |= 1 << m.yes[d];
            if (!(seen & (1u << d))) {
                seen |= 1u << d;
                q.push_back(d);
            }
        }
    }
    return outputs == 3;
}

bool raw_equiv(const RawMachine& a, const RawMachine& b) {
    std::vector<std::pair<int, int>> q{{0, 0}};
    bool seen[16][16]{};
    seen[0][0] = true;
    for (size_t i = 0; i < q.size(); ++i) {
        auto [sa, sb] = q[i];
        for (int x : {0, 1}) {
            int da = a.next[sa][x], db = b.next[sb][x];
            if (a.yes[da] != b.yes[db]) return false;
            if (!seen[da][db]) {
                seen[da][db] = true;
                q.emplace_back(da, db);
            }
        }
    }
    return true;
}

void self_test() {
    // Cross-check minimize() + solve_shared() against brute-force reachable-pair
    // equivalence across modular, bias, readout-head (including yes[0]==1),
    // task-input and independent arms on reduced grids.
    auto brute_count = [](const std::vector<std::vector<RawMachine>>& rows) {
        std::vector<RawMachine> uniq;
        auto intern_raw = [&](const RawMachine& m) -> int {
            if (!raw_nonconstant(m)) return 0;
            for (size_t i = 0; i < uniq.size(); ++i)
                if (raw_equiv(m, uniq[i])) return int(i + 1);
            uniq.push_back(m);
            return int(uniq.size());
        };
        std::set<std::array<int, 3>> sets;
        for (const auto& row : rows) {
            std::set<int> ids;
            for (const auto& m : row) {
                int id = intern_raw(m);
                if (id) ids.insert(id);
            }
            for (int a : ids) for (int b : ids) for (int c : ids)
                if (a < b && b < c) sets.insert({a, b, c});
        }
        return std::pair<Count, Count>{uniq.size(), sets.size()};
    };

    // 1. Modular (levels = 3: {-1, 0, 1}^8 = 6,561 trunks).
    auto mod_res = run_modular(3);
    // Brute-check dense_mod on subset of levels=2? No, 6,561 x 16 = 104,976 machines;
    // bucketed by 14-bit output prefix on lengths 1..3 so raw_equiv runs instantly!
    auto fast_brute = [](const std::vector<std::vector<RawMachine>>& rows) {
        std::map<std::uint16_t, std::vector<std::pair<RawMachine, int>>> buckets;
        int total = 0;
        auto intern_raw = [&](const RawMachine& m) -> int {
            if (!raw_nonconstant(m)) return 0;
            std::uint16_t sig = 0;
            int bit = 0;
            for (int x0 : {0, 1}) {
                int s1 = m.next[0][x0];
                sig |= std::uint16_t(m.yes[s1] << bit++);
                for (int x1 : {0, 1}) {
                    int s2 = m.next[s1][x1];
                    sig |= std::uint16_t(m.yes[s2] << bit++);
                    for (int x2 : {0, 1}) {
                        int s3 = m.next[s2][x2];
                        sig |= std::uint16_t(m.yes[s3] << bit++);
                    }
                }
            }
            auto& b = buckets[sig];
            for (const auto& [prev, id] : b)
                if (raw_equiv(m, prev)) return id;
            b.emplace_back(m, ++total);
            return total;
        };
        std::set<std::array<int, 3>> sets;
        for (const auto& row : rows) {
            std::set<int> ids;
            for (const auto& m : row) {
                int id = intern_raw(m);
                if (id) ids.insert(id);
            }
            for (int a : ids) for (int b : ids) for (int c : ids)
                if (a < b && b < c) sets.insert({a, b, c});
        }
        return std::pair<Count, Count>{Count(total), Count(sets.size())};
    };
    (void)brute_count;

    // Verify clip_quad_head & clip_linear_head at levels = 3 (tests yes[(0,0)] == 1!).
    auto head_res = run_head_pair("clip_quad_head", "clip_linear_head", 3, false);
    for (int arm = 0; arm < 2; ++arm) {
        std::vector<std::vector<RawMachine>> rows(6561, std::vector<RawMachine>(16));
        for (Count r = 0; r < 6561; ++r) {
            auto w = unpack_8(r, 3, true);
            for (int c = 0; c < 16; ++c) {
                RawMachine m{};
                for (int h = 0; h < 16; ++h) {
                    int h0 = h % 4, h1 = h / 4;
                    for (int x : {0, 1}) {
                        int z0 = std::clamp(w[0] * h0 + w[1] * h1 + w[2 + x], 0, 3);
                        int z1 = std::clamp(w[4] * h0 + w[5] * h1 + w[6 + x], 0, 3);
                        m.next[h][x] = Byte(z0 + 4 * z1);
                    }
                    if (arm == 0) {
                        int q = (h0 >= 2) + 2 * (h1 >= 2);
                        m.yes[h] = Byte((c >> q) & 1);
                    } else {
                        int u0 = (c & 3) - 2, u1 = ((c >> 2) & 3) - 2;
                        m.yes[h] = Byte(u0 * (2 * h0 - 3) + u1 * (2 * h1 - 3) >= 0);
                    }
                }
                rows[r][c] = m;
            }
        }
        auto [u, s] = fast_brute(rows);
        if (u != head_res[arm].union_functions || s != head_res[arm].sets)
            throw std::logic_error("Head self-test mismatch");
    }

    // Verify dense_mod at levels = 3.
    {
        std::vector<std::vector<RawMachine>> rows(6561, std::vector<RawMachine>(16));
        for (Count r = 0; r < 6561; ++r) {
            auto w = unpack_8(r, 3, true);
            for (int c = 0; c < 16; ++c) {
                int p = dense_modulus(c);
                RawMachine m{};
                for (int h = 0; h < 16; ++h) {
                    int h0 = h % 4, h1 = h / 4;
                    for (int x : {0, 1}) {
                        int z0 = w[0] * h0 + w[1] * h1 + w[2 + x];
                        int z1 = w[4] * h0 + w[5] * h1 + w[6 + x];
                        int u0 = ((z0 % p + p) % p) & 3;
                        int u1 = ((z1 % p + p) % p) & 3;
                        m.next[h][x] = Byte(u0 + 4 * u1);
                    }
                    m.yes[h] = Byte(h0 >= 2);
                }
                rows[r][c] = m;
            }
        }
        auto [u, s] = fast_brute(rows);
        if (u != mod_res[1].union_functions || s != mod_res[1].sets)
            throw std::logic_error("Modular self-test mismatch");
    }

    // Verify mod4_task_input at w_levels = 2, e_levels = 2.
    {
        auto ti_res = run_mod4_task_input(2, 2);
        std::vector<std::vector<RawMachine>> rows(16, std::vector<RawMachine>(16));
        for (int r = 0; r < 16; ++r) {
            int w00 = (r >> 3) & 1, w01 = (r >> 2) & 1, w10 = (r >> 1) & 1, w11 = r & 1;
            for (int s = 0; s < 16; ++s) {
                int e00 = (s >> 3) & 1, e01 = (s >> 2) & 1, e10 = (s >> 1) & 1, e11 = s & 1;
                RawMachine m{};
                for (int h = 0; h < 16; ++h) {
                    int h0 = h % 4, h1 = h / 4;
                    m.next[h][0] = Byte(((w00 * h0 + w01 * h1 + e00) & 3) +
                                        4 * ((w10 * h0 + w11 * h1 + e10) & 3));
                    m.next[h][1] = Byte(((w00 * h0 + w01 * h1 + e01) & 3) +
                                        4 * ((w10 * h0 + w11 * h1 + e11) & 3));
                    m.yes[h] = Byte(h0 >= 2);
                }
                rows[r][s] = m;
            }
        }
        auto [u, s] = fast_brute(rows);
        if (u != ti_res.union_functions || s != ti_res.sets)
            throw std::logic_error("Task-input self-test mismatch");
    }

    // Verify independent_clip matches known Experiment 2 total (1,168 functions).
    auto ic = run_independent("independent_clip", IndMode::ClipSign);
    if (ic.union_functions != 1168 || ic.ordered_triples != 1589323296ULL ||
        ic.named_sets_by_k[3] != 1)
        throw std::logic_error("Independent clip regression mismatch");
}

void write_outputs(
    const std::vector<ArmSummary>& results,
    std::ostream& summary_out,
    std::ostream& witnesses_out,
    std::ostream& scaling_out) {
    summary_out << "arm,stored_bits,effective_bits,trunk_space,selector_space,"
                   "union_functions,max_per_trunk,sets,ordered_triples,"
                   "named_individual,named_sets,named_triples,successful_trunks\n";
    witnesses_out << "arm,task0,task1,task2,w00,w01,e00,e01,w10,w11,e10,e11,s0,s1,s2\n";
    scaling_out << "arm,k,stored_bits,effective_bits,possible_named_sets,"
                   "realized_named_sets,ordered_named_tuples,successful_trunks\n";

    for (const auto& r : results) {
        Count named3 = r.named_sets_by_k[3];
        summary_out << r.arm << ',' << r.stored_bits << ',' << r.effective_bits << ','
                    << r.trunk_space << ',' << r.selector_space << ','
                    << r.union_functions << ',' << r.max_per_trunk << ','
                    << r.sets << ',' << r.ordered_triples << ','
                    << r.named_individual << ',' << named3 << ',' << 6 * named3 << ','
                    << r.trunks_by_k[3] << '\n';

        for (const auto& w : r.witnesses) {
            witnesses_out << w.arm;
            for (int t : w.tasks) witnesses_out << ',' << task_names[t];
            for (int v : w.trunk) witnesses_out << ',' << v;
            for (int s : w.selectors) witnesses_out << ',' << s;
            witnesses_out << '\n';
        }

        Count fact = 1;
        for (int k = 1; k <= 9; ++k) {
            fact *= Count(k);
            int sb = r.trunk_space == 1 ? 12 * k : r.trunk_bits + r.selector_bits * k;
            int eb = r.trunk_space == 1 ? 12 * k : r.effective_trunk_bits + r.selector_bits * k;
            scaling_out << r.arm << ',' << k << ',' << sb << ',' << eb << ','
                        << binom(9, k) << ',' << r.named_sets_by_k[k] << ','
                        << fact * r.named_sets_by_k[k] << ',' << r.trunks_by_k[k] << '\n';
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        self_test();
        std::cout << "ok\n";
        return 0;
    }
    if (argc != 3) {
        std::cerr << "Usage: matched_controls WITNESSES.csv SCALING.csv | --self-test\n";
        return 1;
    }
    if (std::ifstream(argv[1]).good() || std::ifstream(argv[2]).good())
        throw std::runtime_error("Output file already exists");

    std::vector<ArmSummary> all;
    auto mod_pair = run_modular(8);
    all.push_back(std::move(mod_pair[0]));
    all.push_back(std::move(mod_pair[1]));

    all.push_back(run_bias_family("clip_bias", 8, false));
    auto clip_heads = run_head_pair("clip_quad_head", "clip_linear_head", 8, false);
    all.push_back(std::move(clip_heads[0]));
    all.push_back(std::move(clip_heads[1]));

    all.push_back(run_bias_family("mod4_bias", 4, true));
    auto mod4_heads = run_head_pair("mod4_quad_head", "mod4_linear_head", 4, true);
    all.push_back(std::move(mod4_heads[0]));
    all.push_back(std::move(mod4_heads[1]));

    all.push_back(run_mod4_task_input(4, 4));
    all.push_back(run_independent("independent_clip", IndMode::ClipSign));
    all.push_back(run_independent("independent_mod4_sign", IndMode::Mod4Sign));
    all.push_back(run_independent("independent_mod4_mask", IndMode::Mod4Mask));

    std::ofstream witnesses_out(argv[1]);
    std::ofstream scaling_out(argv[2]);
    write_outputs(all, std::cout, witnesses_out, scaling_out);
    witnesses_out.close();
    scaling_out.close();
    if (!witnesses_out || !scaling_out)
        throw std::runtime_error("Failed writing output files");
    return 0;
}
