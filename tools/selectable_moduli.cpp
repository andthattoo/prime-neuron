// Exact union over task-specific selectors, using one shared set of weights.
#include "two_cell.h"

#include <cstring>
#include <deque>
#include <fstream>
#include <numeric>

namespace {
using Id = std::uint32_t;
using Count = std::uint64_t;
// All distinct useful literal 4-bit activations plus the remaining prime
// activations. The 2-bit projection collapses all multiples of 4 and all
// primes greater than 28 with the same residue mod 4. Modulus 2 rejects.
constexpr int mods[] = {3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 19, 23, 29, 31};
constexpr int width = std::size(mods);
using Inputs = std::array<std::vector<Id>, width>;
using Tasks = std::array<Id, std::size(names)>;

struct Catalog {
    // Linear probing. Hashes index the table only. Resolve every collision
    // by comparing the full 18-byte minimized automata.
    std::vector<Id> slots;
    std::deque<Key> keys{Key{}};
    explicit Catalog(int levels) : slots(levels == 8 ? 1u << 27 : 1u << 16) {}

    size_t locate(const Key& k) const {
        Count a, b;
        std::memcpy(&a, k.data(), 8);
        std::memcpy(&b, k.data()+8, 8);
        Count h = (a * 0x9e3779b97f4a7c15ULL) ^ (b * 0xd6e8feb86659fd93ULL);
        h ^= k[16] + (k[17] << 8);
        h = (h ^ (h >> 32)) * 0xbf58476d1ce4e5b9ULL;
        auto pos = (h ^ (h >> 33)) & (slots.size() - 1);
        while (slots[pos] && keys[slots[pos]] != k) pos = (pos + 1) & (slots.size() - 1);
        return pos;
    }
    Id intern(const Key& k) {
        if (k == Key{}) return 0;
        size_t pos = locate(k);
        if (slots[pos]) return slots[pos];
        Id id = keys.size();
        slots[pos] = id;
        keys.push_back(k);
        if (keys.size() * 4 > slots.size() * 3) {
            slots.assign(2 * slots.size(), 0);
            for (Id i = 1; i < keys.size(); ++i) slots[locate(keys[i])] = i;
        }
        return id;
    }
};

// Build each (W,E,p) once. The same column is available to all three slots.
Id build(Inputs& ids, int levels) {
    if (shared_params > param_limit || (levels != 3 && levels != 8))
        throw std::logic_error("Invalid model size");
    Catalog catalog(levels);
    Tasks tasks;
    for (Id j = 0; j < tasks.size(); ++j) {
        tasks[j] = catalog.intern(reference(j));
        if (tasks[j] != j+1) throw std::logic_error("Invalid reference IDs");
    }
    Id n = 1;
    for (int i = 0; i < shared_params - 3; ++i) n *= levels;
    constexpr int batch = 4;
    for (int start = 0; start < width; start += batch) {
        std::array<std::vector<Key>, batch> keys;
        std::vector<std::thread> workers;
        for (int k = 0; k < batch; ++k) {
            workers.emplace_back([&, k] {
                keys[k].reserve(n);
                generate(mods[start+k], levels, [&](Key key) { keys[k].push_back(key); });
            });
        }
        for (int k = 0; k < batch; ++k) {
            workers[k].join();
            auto& output = ids[start+k];
            output.reserve(n);
            for (auto& key : keys[k]) output.push_back(catalog.intern(key));
            if (output.size() != n) throw std::logic_error("Incomplete enumeration");
            std::vector<Key>().swap(keys[k]);
        }
    }
    return catalog.keys.size();
}

constexpr const char* labels[] = {"prime4", "composite4", "literal4", "prime_index", "offset2"};
constexpr int arms = std::size(labels);
constexpr int masks = 1 << arms;
static_assert(arms == 5 && width == 16);

Byte membership(int p) {
    bool prime = true;
    for (int d = 2; d*d <= p; ++d)
        if (p % d == 0) prime = false;
    Byte m = 0;
    if (p <= 15) m |= (prime ? 1 : 2) | 4;
    if (prime) m |= 8;
    if (p <= 17) m |= 16;
    return m;
}

struct Witness {
    Id row;
    Bank selectors;
};
using Hits = std::array<std::map<Bank, Witness>, arms>;
using Totals = std::array<Count, masks>;

// Exact duplicate elimination across different banks. Rank common functions
// first. In each triple only its largest (least frequent) ID owns the pair
// of smaller IDs. Per-function masks say which arms can produce it on this row.
using Members = std::array<Id, width>;
struct Index {
    std::vector<Members> rows;
    std::vector<Id> offsets, positions;
    Hits hits;
    std::array<Id, arms> successful_weights{};
};

void collect_targets(Index& index, Id r, const std::array<int, width>& task) {
    for (int j = 0; j < arms; ++j) {
        std::map<int, int> found;
        for (int k = 0; k < width; ++k)
            if (task[k] >= 0 && (membership(mods[k]) & (1 << j)))
                found.emplace(task[k], mods[k]);
        if (found.size() >= 3) ++index.successful_weights[j];
        for (auto [a, p] : found) for (auto [b, q] : found) for (auto [c, s] : found)
            if (a < b && b < c)
                index.hits[j].emplace(Bank{a, b, c}, Witness{r, {p, q, s}});
    }
}

Index invert(Inputs& ids, Id length) {
    if (length >= (1u << (32 - arms))) throw std::logic_error("Rank overflow");
    std::vector<Id> ranks(length);
    for (const auto& col : ids)
        for (Id id : col) ++ranks[id];
    // Histogram gives a frequency order in linear time. Overcounting an
    // occurrence that appears in two columns is harmless for ordering.
    ranks[0] = 0;
    std::vector<Id> freq(*std::max_element(ranks.begin(), ranks.end()) + 1);
    for (Id i = 1; i < length; ++i) ++freq[ranks[i]];
    Id next = 0;
    for (auto i = freq.rbegin(); i != freq.rend(); ++i) {
        auto n = *i;
        *i = next;
        next += n;
    }
    for (Id i = 1; i < length; ++i) ranks[i] = freq[ranks[i]]++;
    Index index;
    index.rows.resize(ids[0].size());
    index.offsets.resize(length);
    std::array<Byte, width> flags;
    for (int k = 0; k < width; ++k) flags[k] = membership(mods[k]);
    for (Id r = 0; r < index.rows.size(); ++r) {
        auto& row = index.rows[r];
        int size = 0, matched = 0;
        std::array<int, width> task;
        task.fill(-1);
        for (int k = 0; k < width; ++k) {
            Id id = ids[k][r];
            if (!id) continue;
            if (id <= std::size(names)) {
                task[k] = id - 1;
                ++matched;
            }
            row[size++] = (ranks[id] << arms) | flags[k];
        }
        if (matched >= 3) collect_targets(index, r, task);
        std::sort(row.begin(), row.begin() + size);
        int used = 0;
        for (int k = 0; k < size; ++k) {
            Id id = row[k] >> arms;
            if (used && id == (row[used-1] >> arms)) {
                row[used-1] |= row[k];
            } else {
                row[used++] = row[k];
                if (used >= 3) ++index.offsets[id];
            }
        }
        std::fill(row.begin()+used, row.end(), 0);
    }
    for (auto& col : ids) std::vector<Id>().swap(col);
    std::partial_sum(index.offsets.begin(), index.offsets.end(), index.offsets.begin());
    index.positions.resize(index.offsets.back());
    // Decrement each end offset to turn it into a start offset in place.
    for (Id r = 0; r < index.rows.size(); ++r) {
        auto& row = index.rows[r];
        for (int k = 2; k < width && row[k]; ++k) {
            Id a = row[k] >> arms;
            index.positions[--index.offsets[a]] = r * width + k;
        }
    }
    return index;
}

template<class Emit>
void visit(const Index& index, Id pos, Emit emit) {
    auto& row = index.rows[pos / width];
    int end = pos % width;
    for (int j = 1; j < end; ++j) {
        Id available = row[end] & row[j] & (masks-1);
        if (!available) continue;
        for (int i = 0; i < j; ++i) {
            Byte mask = available & row[i];
            if (mask) emit(row[i] >> arms, row[j] >> arms, mask);
        }
    }
}

Totals count_range(const Index& index, Id thread, Id threads) {
    Totals totals{};
    // Each worker needs one pair bitmap for its frequent anchors. For rare
    // anchors, sort only the pairs actually present in their incident rows.
    constexpr Id cutoff = 4096;
    std::vector<Byte> bitmap;
    std::vector<Count> pairs;
    for (Id a = thread; a+1 < index.offsets.size(); a += threads) {
        Id start = index.offsets[a], end = index.offsets[a+1];
        if (start == end) continue;
        if (end == start+1) {
            visit(index, index.positions[start], [&](Id, Id, Byte m) { ++totals[m]; });
        } else if (a < cutoff) {
            bitmap.assign(a*a, 0);
            for (Id i = start; i < end; ++i) {
                visit(index, index.positions[i], [&](Id x, Id y, Byte m) {
                    auto& old = bitmap[x*a+y];
                    ++totals[m & ~old];
                    old |= m;
                });
            }
        } else {
            pairs.clear();
            for (Id i = start; i < end; ++i)
                visit(index, index.positions[i], [&](Id x, Id y, Byte m) {
                    pairs.push_back((Count(x) << 32) | (y << arms) | m);
                });
            std::sort(pairs.begin(), pairs.end());
            Count previous = 0;
            Byte old = 0;
            for (auto pair : pairs) {
                if (previous != (pair >> arms)) old = 0;
                previous = pair >> arms;
                Byte m = pair & (masks-1);
                ++totals[m & ~old];
                old |= m;
            }
        }
    }
    return totals;
}

using Results = std::array<Count, arms>;
Results solve(const Index& index) {
    constexpr int threads = 6;
    std::array<Totals, threads> counts;
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t)
        workers.emplace_back([&, t] { counts[t] = count_range(index, t, threads); });
    for (auto& w : workers) w.join();
    Results results{};
    for (auto& totals : counts)
        for (int mask = 1; mask < masks; ++mask)
            for (int j = 0; j < arms; ++j)
                if (mask & (1<<j)) results[j] += totals[mask];
    return results;
}

void report(const Index& index, Results counts, int levels, std::ostream& proofs) {
    std::cout << "arm,sets,ordered_triples,named_sets,named_triples,successful_weights\n";
    proofs << "arm,task0,task1,task2,w00,w01,e00,e01,w10,w11,e10,e11,p0,p1,p2\n";
    for (int j = 0; j < arms; ++j) {
        auto& hits = index.hits[j];
        std::cout << labels[j] << ',' << counts[j] << ',' << 6*counts[j] << ','
                  << hits.size() << ',' << 6*hits.size() << ',' << index.successful_weights[j] << '\n';
        for (auto& [tasks, witness] : hits) {
            proofs << labels[j];
            for (int task : tasks) proofs << ',' << names[task];
            Id r = witness.row;
            int params[8];
            for (int i = 7; i >= 0; --i) {
                params[i] = int(r % levels) - levels/2;
                r /= levels;
            }
            for (int v : params) proofs << ',' << v;
            for (int p : witness.selectors) proofs << ',' << p;
            proofs << '\n';
        }
    }
}

// A direct union of triples for the small cross-check. Use literal moduli
// (including redundant ones), with no rank, bitmap or packed pair logic.
Results brute(const Inputs& ids) {
    const std::vector<int> primes{2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53};
    const std::vector<int> choices[arms] = {
        {2,3,5,7,11,13}, {4,6,8,9,10,12,14,15},
        {2,3,4,5,6,7,8,9,10,11,12,13,14,15}, primes,
        {2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17}
    };
    Results results{};
    for (int j = 0; j < arms; ++j) {
        std::set<Triple> distinct;
        std::vector<int> columns;
        for (int p : choices[j]) {
            if (p == 2) continue;
            int k = 0;
            for (; k < width; ++k) {
                auto val = [](int z, int q) { return ((z % q + q) % q) % 4; };
                int z = -28;
                while (z <= 21 && val(z,p) == val(z,mods[k])) ++z;
                if (z == 22) break;
            }
            if (k == width) throw std::logic_error("Missing activation");
            columns.push_back(k);
        }
        for (Id r = 0; r < ids[0].size(); ++r) {
            std::set<Id> available;
            for (int k : columns) if (ids[k][r]) available.insert(ids[k][r]);
            for (Id a : available) for (Id b : available) for (Id c : available)
                if (a < b && b < c) distinct.insert({a,b,c});
        }
        results[j] = distinct.size();
    }
    return results;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        Inputs ids;
        auto n = build(ids, 3);
        Results expected = brute(ids);
        auto index = invert(ids, n);
        if (expected != solve(index)) throw std::logic_error("Triple count mismatch");
        std::cout << "ok\n";
        return 0;
    }
    if (argc != 2) {
        std::cerr << "Usage: selectable_moduli WITNESSES.csv | --self-test\n";
        return 1;
    }
    if (std::ifstream(argv[1]).good()) throw std::runtime_error("Output exists");
    Inputs ids;
    auto n = build(ids, 8);
    auto index = invert(ids, n);
    auto counts = solve(index);
    std::ofstream proofs(argv[1]);
    report(index, counts, 8, proofs);
    proofs.close();
    if (!proofs) throw std::runtime_error("Cannot save witnesses");
}
