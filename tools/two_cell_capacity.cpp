// Fixed-bank capacity. See results/02-two-cell-capacity.
#include "two_cell.h"

namespace {
struct Record {
    Key key;
    std::uint32_t index;
    bool operator<(const Record& other) const { return key < other.key; }
};

void fill_records(Record* out, int p, int levels, std::uint32_t index) {
    generate(p, levels, [&](Key key) { *out++ = {key, index++}; });
}

std::uint64_t permutations(std::uint64_t n) {
    return n < 3 ? 0 : n * (n-1) * (n-2);
}

void count(const char* arm, Bank bank, int levels) {
    bool shared = bank[0] != 0;
    int slots = shared ? 3 : 1;
    int params = shared ? shared_params : independent_params;
    if (params > param_limit) throw std::logic_error("Too many stored parameters");
    for (int p : bank)
        if (shared ? (p < 2 || p > 15) : p != 0)
            throw std::logic_error("Invalid selector");
    int width = shared ? levels : 2;
    std::uint32_t size = width * width * levels * levels;
    size *= size;
    if (shared ? (levels != 3 && size != (1u << 24)) : (size != 4096 && size != 256))
        throw std::logic_error("Invalid search space");

    // Merge exact keys across slots to ensure cross-slot equality is tested
    // on function identity, including for different moduli.
    std::vector<Record> entries(slots * size);
    std::vector<std::thread> workers;
    for (int j = 0; j < slots; ++j)
        workers.emplace_back(fill_records, entries.data() + j*size, bank[j], levels, j*size);
    for (auto& worker : workers) worker.join();
    std::sort(entries.begin(), entries.end());

    std::vector<Triple> models(size);
    Triple distinct{};
    std::uint32_t total = 0;
    constexpr int ntasks = std::size(names);
    std::array<std::uint32_t, ntasks> targets{};
    std::array<std::set<int>, 3> named;
    std::map<Key, int> rules;
    for (int t = 0; t < ntasks; ++t) rules.emplace(reference(t), t);
    if (rules.size() != ntasks || rules.count(Key{}))
        throw std::logic_error("Invalid reference machine");

    // Scan the sorted rules and enumerated keys in tandem. Give identical
    // functions one ID, reserving ID 0 for excluded constants.
    auto rule = rules.begin();
    Key previous{};
    int seen = 0, task = -1;
    for (const auto& item : entries) {
        if (item.key == Key{}) continue;
        if (item.key != previous) {
            previous = item.key;
            ++total;
            seen = 0;
            while (rule != rules.end() && rule->first < item.key) ++rule;
            task = rule != rules.end() && rule->first == item.key ? rule->second : -1;
            if (task >= 0) targets[task] = total;
        }
        int j = item.index / size;
        if (!(seen & (1 << j))) {
            ++distinct[j];
            if (task >= 0) named[j].insert(task);
            seen |= 1 << j;
        }
        models[item.index % size][j] = total;
    }
    std::vector<Record>().swap(entries);
    std::uint64_t valid;
    if (shared) {
        auto end = std::remove_if(models.begin(), models.end(), [](Triple abc) {
            auto [a, b, c] = abc;
            return !a || !b || !c || a == b || b == c || a == c;
        });
        std::sort(models.begin(), end);
        end = std::unique(models.begin(), end);
        valid = end - models.begin();
        models.erase(end, models.end());
    } else {
        for (int j : {1, 2}) {
            distinct[j] = total;
            named[j] = named[0];
        }
        valid = permutations(total);
    }
    std::set<std::array<int, 3>> hits, sets;
    for (int a : named[0]) for (int b : named[1]) for (int c : named[2]) {
        if (a == b || b == c || a == c) continue;
        Triple triple{targets[a], targets[b], targets[c]};
        if (shared && !std::binary_search(models.begin(), models.end(), triple)) continue;
        std::array<int, 3> tasks{a, b, c};
        hits.insert(tasks);
        std::sort(tasks.begin(), tasks.end());
        sets.insert(tasks);
    }
    std::cout << arm << ',' << size;
    for (auto n : distinct) std::cout << ',' << n;
    std::cout << ',' << total << ',' << valid << ',' << hits.size() << ',' << sets.size();
    for (auto& slot : named) {
        std::cout << ',';
        for (auto t : slot) std::cout << (t == *slot.begin() ? "" : " ") << names[t];
    }
    std::cout << ',';
    for (const auto& tasks : hits) {
        auto [a, b, c] = tasks;
        if (tasks != *hits.begin()) std::cout << ' ';
        std::cout << names[a] << '/' << names[b] << '/' << names[c];
    }
    std::cout << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
    std::string mode = argc == 1 ? "full" : argv[1];
    if (argc > 2 || (mode != "full" && mode != "--small" && mode != "--clip")) {
        std::cerr << "Usage: two_cell_capacity [--small|--clip]\n";
        return 1;
    }
    std::cout << "arm,assignments_per_search,slot0,slot1,slot2,union,triples,"
                 "named_triples,named_sets,tasks0,tasks1,tasks2,assignments\n";
    count("independent", {}, 4);
    count("binary", {}, 2);
    if (mode != "--clip") {
        int levels = mode == "--small" ? 3 : 8;
        count("prime", {5, 7, 11}, levels);
        count("composite", {6, 9, 10}, levels);
    }
}
