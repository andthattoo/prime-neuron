// Experiment 6: General trainability of 88-bit 4-task models without backward DP pruning.
// Modes:
//   trainability_cliff --self-test
//   trainability_cliff existence WITNESSES_05.csv OUT_EXISTENCE.csv
//   trainability_cliff run FROZEN_OUT.csv SUMMARY_OUT.csv [threads=8]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Bitset256 = std::array<std::uint64_t, 4>;

constexpr int param_limit = 999999;
constexpr int max_stored_scalars = 4 * 9;  // independent_mod_22b: 4 x (8 weights + 1 selector) = 36
static_assert(max_stored_scalars <= param_limit);
static_assert(24 * 3 + 4 * 4 == 88);                  // dense_mod_4c, clip_bias_4c, clip_head_4c
static_assert(4 * (6 * 3 + 2 * 2) == 88);             // independent_clip_22b
static_assert(4 * (4 * 2 + 2 * 3 + 2 * 2 + 4) == 88); // independent_mod_22b

constexpr int total_budget = 1 << 25;       // 33,554,432 scalar cell updates per 4-task fit
constexpr int slot_budget = total_budget / 4; // 8,388,608 scalar cell updates per independent slot

constexpr const char* task_names[] = {
    "parity", "first", "last", "penultimate", "contains11",
    "contains01", "divisible3", "ones_mod3", "alternating"
};
constexpr int ntasks = std::size(task_names);

int dense_modulus(int code) {
    return code == 0 ? 4 : code + 2 + (code + 1) / 3;
}

// Reference minimal automata used ONLY to generate the 254 training bits
// before fitting and to verify infinite-horizon equivalence AFTER freezing.
std::pair<int, int> ref_step(int task, int state, int x) {
    // state == -1 denotes pre-input reset.
    switch (task) {
        case 0: {  // parity
            int b = (state < 0 ? 0 : state) ^ x;
            return {b, b};
        }
        case 1: {  // first
            int b = state < 0 ? x : state;
            return {b, b};
        }
        case 2:  // last
            return {x, x};
        case 3: {  // penultimate
            int prev = state < 0 ? 0 : state;
            return {x, prev};
        }
        case 4:    // contains11
        case 5: {  // contains01
            int want_prev = (task == 4) ? 1 : 0;
            bool found = (state == 2) || (state == want_prev && x == 1);
            int next = found ? 2 : x;
            return {next, int(found)};
        }
        case 6:    // divisible3
        case 7: {  // ones_mod3
            int mul = (task == 6) ? 2 : 1;
            int r = ((state < 0 ? 0 : state) * mul + x) % 3;
            return {r, int(r == 0)};
        }
        case 8: {  // alternating
            bool bad = (state >= 0) && (state == 2 || state == x);
            int next = bad ? 2 : x;
            return {next, int(!bad)};
        }
        default:
            throw std::logic_error("Unknown task");
    }
}

Bitset256 build_task_labels(int task) {
    Bitset256 bits{};
    int ref_state[256];
    ref_state[1] = -1;
    for (int i = 2; i < 256; ++i) {
        auto [ns, out] = ref_step(task, ref_state[i / 2], i & 1);
        ref_state[i] = ns;
        if (out) bits[i >> 6] |= (std::uint64_t(1) << (i & 63));
    }
    return bits;
}

int hamming254(const Bitset256& a, const Bitset256& b) {
    return __builtin_popcountll(a[0] ^ b[0]) +
           __builtin_popcountll(a[1] ^ b[1]) +
           __builtin_popcountll(a[2] ^ b[2]) +
           __builtin_popcountll(a[3] ^ b[3]);
}

int get_bit(const Bitset256& a, int i) {
    return int((a[i >> 6] >> (i & 63)) & 1ULL);
}

// Precomputed Gaussian-smoothed periodic Fourier surrogates for ((z mod p) & 3)
// and 1[((z mod p) & 3) >= 2] on R / pZ for p in 3..22.
struct FourierTables {
    static constexpr int bins = 1024;
    float g_deriv[23][bins]{};
    float a_val[23][bins]{};
    float a_deriv[23][bins]{};

    FourierTables() {
        constexpr double pi = 3.14159265358979323846;
        constexpr double sigma = 0.55;
        for (int p = 3; p <= 22; ++p) {
            std::vector<double> gv(p), av(p);
            double a0 = 0.0;
            for (int k = 0; k < p; ++k) {
                gv[k] = double(k & 3);
                av[k] = double((k & 3) >= 2 ? 1.0 : 0.0);
                a0 += av[k] / p;
            }
            int m_max = p / 2;
            for (int b = 0; b < bins; ++b) {
                double z = (double(b) / bins) * p;
                double gd = 0.0, aval = a0, ad = 0.0;
                for (int m = 1; m <= m_max; ++m) {
                    double omega = 2.0 * pi * m / p;
                    double damp = std::exp(-0.5 * (sigma * omega) * (sigma * omega));
                    double scale = (p % 2 == 0 && m == m_max) ? (1.0 / p) : (2.0 / p);
                    double w = damp * scale;
                    for (int k = 0; k < p; ++k) {
                        double ang = omega * (z - k);
                        double s = std::sin(ang), c = std::cos(ang);
                        gd += w * (-omega) * gv[k] * s;
                        aval += w * av[k] * c;
                        ad += w * (-omega) * av[k] * s;
                    }
                }
                g_deriv[p][b] = float(gd);
                a_val[p][b] = float(std::clamp(aval, 0.02, 0.98));
                a_deriv[p][b] = float(ad);
            }
        }
    }

    int index(int p, float z) const {
        float r = std::fmod(z, float(p));
        if (r < 0.0f) r += float(p);
        int idx = int(r * (float(bins) / float(p))) & (bins - 1);
        return idx;
    }
};

const FourierTables& fourier() {
    static const FourierTables table;
    return table;
}

enum class Arm {
    DenseMod4C,
    ClipBias4C,
    ClipHead4C,
    IndClip22B,
    IndMod22B,
};

enum class Opt {
    Random,
    Anneal,
    GradSTE,
};

constexpr std::array<Arm, 5> all_arms{{
    Arm::DenseMod4C, Arm::ClipBias4C, Arm::ClipHead4C, Arm::IndClip22B, Arm::IndMod22B
}};
constexpr std::array<Opt, 3> all_opts{{Opt::Random, Opt::Anneal, Opt::GradSTE}};

const char* arm_name(Arm a) {
    switch (a) {
        case Arm::DenseMod4C: return "dense_mod_4c";
        case Arm::ClipBias4C: return "clip_bias_4c";
        case Arm::ClipHead4C: return "clip_head_4c";
        case Arm::IndClip22B: return "independent_clip_22b";
        case Arm::IndMod22B: return "independent_mod_22b";
    }
    throw std::logic_error("Bad arm");
}

const char* opt_name(Opt o) {
    switch (o) {
        case Opt::Random: return "random";
        case Opt::Anneal: return "anneal";
        case Opt::GradSTE: return "grad_ste";
    }
    throw std::logic_error("Bad opt");
}

// Unified 88-bit frozen model representation:
// - For 4-cell shared arms: w[0..23] in -4..3 (4 rows of w0,w1,w2,w3,e0,e1), codes[0..3] in 0..15.
// - For independent 2-cell arms: slot_w[t][0..7] (w00,w01,e00,e01,w10,w11,e10,e11), codes[t] in 0..15 (0 for clip).
struct FrozenModel {
    Arm arm = Arm::DenseMod4C;
    std::array<int, 24> shared_w{};
    std::array<std::array<int, 8>, 4> slot_w{};
    std::array<int, 4> codes{};
    int train_err = 1016;
    int updates = 0;

    std::string serialize() const {
        std::ostringstream out;
        if (arm == Arm::DenseMod4C || arm == Arm::ClipBias4C || arm == Arm::ClipHead4C) {
            for (int i = 0; i < 24; ++i) out << (i ? " " : "") << shared_w[i];
            for (int t = 0; t < 4; ++t) out << ' ' << codes[t];
        } else {
            for (int t = 0; t < 4; ++t) {
                for (int i = 0; i < 8; ++i) out << (t || i ? " " : "") << slot_w[t][i];
                out << ' ' << codes[t];
            }
        }
        return out.str();
    }
};

// Exact infinite-horizon product-automaton verifier on all nonempty binary words.
// Returns shortest counterexample string, or "" if exact on all Sigma^+.
std::string verify_slot(const FrozenModel& m, int slot, int task) {
    if (m.arm == Arm::DenseMod4C || m.arm == Arm::ClipBias4C || m.arm == Arm::ClipHead4C) {
        const auto& w = m.shared_w;
        int code = m.codes[slot];
        int p = dense_modulus(code);
        // State index = h0 + 4*h1 + 16*h2 + 64*h3 in 0..255; ref state in -1..3 -> +1 in 0..4.
        bool seen[256][5]{};
        struct Node { int s; int r; std::string word; };
        std::vector<Node> q{{0, -1, ""}};
        seen[0][0] = true;
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int s = q[qi].s, r = q[qi].r;
            std::string prefix = q[qi].word;
            int h[4] = {s & 3, (s >> 2) & 3, (s >> 4) & 3, (s >> 6) & 3};
            for (int x : {0, 1}) {
                int nh[4]{};
                for (int i = 0; i < 4; ++i) {
                    const int* row = &w[6 * i];
                    int z = row[0] * h[0] + row[1] * h[1] + row[2] * h[2] + row[3] * h[3] + row[4 + x];
                    if (m.arm == Arm::DenseMod4C) {
                        int rem = z % p;
                        nh[i] = (rem < 0 ? rem + p : rem) & 3;
                    } else if (m.arm == Arm::ClipBias4C) {
                        int b = ((code >> i) & 1) ? 2 : -2;
                        nh[i] = std::clamp(z + b, 0, 3);
                    } else {
                        nh[i] = std::clamp(z, 0, 3);
                    }
                }
                int pred = 0;
                if (m.arm == Arm::ClipHead4C) {
                    if (code != 0) {
                        int sum = 0;
                        for (int i = 0; i < 4; ++i)
                            if ((code >> i) & 1) sum += (2 * nh[i] - 3);
                        pred = int(sum >= 0);
                    }
                } else {
                    pred = int(nh[0] >= 2);
                }
                auto [nr, truth] = ref_step(task, r, x);
                std::string next_w = prefix + char('0' + x);
                if (pred != truth) return next_w;
                int ns = nh[0] + 4 * nh[1] + 16 * nh[2] + 64 * nh[3];
                if (!seen[ns][nr + 1]) {
                    seen[ns][nr + 1] = true;
                    q.push_back({ns, nr, std::move(next_w)});
                }
            }
        }
        return "";
    } else {
        const auto& w = m.slot_w[slot];
        int p = dense_modulus(m.codes[slot]);
        bool seen[16][5]{};
        struct Node { int s; int r; std::string word; };
        std::vector<Node> q{{0, -1, ""}};
        seen[0][0] = true;
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int s = q[qi].s, r = q[qi].r;
            std::string prefix = q[qi].word;
            int h0 = s & 3, h1 = (s >> 2) & 3;
            for (int x : {0, 1}) {
                int z0 = w[0] * h0 + w[1] * h1 + w[2 + x];
                int z1 = w[4] * h0 + w[5] * h1 + w[6 + x];
                int u0 = 0, u1 = 0;
                if (m.arm == Arm::IndClip22B) {
                    u0 = std::clamp(z0, 0, 3);
                    u1 = std::clamp(z1, 0, 3);
                } else {
                    int r0 = z0 % p, r1 = z1 % p;
                    u0 = (r0 < 0 ? r0 + p : r0) & 3;
                    u1 = (r1 < 0 ? r1 + p : r1) & 3;
                }
                int pred = int(u0 >= 2);
                auto [nr, truth] = ref_step(task, r, x);
                std::string next_w = prefix + char('0' + x);
                if (pred != truth) return next_w;
                int ns = u0 + 4 * u1;
                if (!seen[ns][nr + 1]) {
                    seen[ns][nr + 1] = true;
                    q.push_back({ns, nr, std::move(next_w)});
                }
            }
        }
        return "";
    }
}

// Forward tree evaluator for 4-cell shared models.
Bitset256 forward_4c_selector(Arm arm, const std::array<int, 24>& w, int code,
                              int& updates, int cap) {
    if (updates + 254 * 4 > cap) return Bitset256{~0ULL, ~0ULL, ~0ULL, ~0ULL};
    updates += 254 * 4;
    Bitset256 out{};
    std::uint8_t state[256][4]{};
    int p = dense_modulus(code);
    int b0 = ((code >> 0) & 1) ? 2 : -2;
    int b1 = ((code >> 1) & 1) ? 2 : -2;
    int b2 = ((code >> 2) & 1) ? 2 : -2;
    int b3 = ((code >> 3) & 1) ? 2 : -2;
    const int biases[4] = {b0, b1, b2, b3};

    for (int i = 2; i < 256; ++i) {
        const auto* prev = state[i >> 1];
        int x = i & 1;
        for (int c = 0; c < 4; ++c) {
            const int* row = &w[6 * c];
            int z = row[0] * prev[0] + row[1] * prev[1] + row[2] * prev[2] + row[3] * prev[3] + row[4 + x];
            if (arm == Arm::DenseMod4C) {
                int r = z % p;
                state[i][c] = std::uint8_t((r < 0 ? r + p : r) & 3);
            } else {
                state[i][c] = std::uint8_t(std::clamp(z + biases[c], 0, 3));
            }
        }
        if (state[i][0] >= 2) out[i >> 6] |= (std::uint64_t(1) << (i & 63));
    }
    return out;
}

// Single-pass forward evaluator for ClipHead4C returning all 16 readout bitsets for 1,016 updates!
bool forward_4c_all_heads(const std::array<int, 24>& w, std::array<Bitset256, 16>& outs,
                          int& updates, int cap) {
    if (updates + 254 * 4 > cap) return false;
    updates += 254 * 4;
    for (auto& o : outs) o = Bitset256{};
    std::uint8_t state[256][4]{};
    for (int i = 2; i < 256; ++i) {
        const auto* prev = state[i >> 1];
        int x = i & 1;
        int centered[4];
        for (int c = 0; c < 4; ++c) {
            const int* row = &w[6 * c];
            int z = row[0] * prev[0] + row[1] * prev[1] + row[2] * prev[2] + row[3] * prev[3] + row[4 + x];
            int h = std::clamp(z, 0, 3);
            state[i][c] = std::uint8_t(h);
            centered[c] = 2 * h - 3;
        }
        int word_idx = i >> 6;
        std::uint64_t bit = std::uint64_t(1) << (i & 63);
        // Code 0 always predicts 0.
        for (int code = 1; code < 16; ++code) {
            int sum = 0;
            if (code & 1) sum += centered[0];
            if (code & 2) sum += centered[1];
            if (code & 4) sum += centered[2];
            if (code & 8) sum += centered[3];
            if (sum >= 0) outs[code][word_idx] |= bit;
        }
    }
    return true;
}

// Evaluate subset (or all 16) selectors for 4-cell shared models against 4 target bitsets.
bool eval_4c_subset(Arm arm, const std::array<int, 24>& w,
                    const std::array<Bitset256, 4>& targets,
                    std::uint16_t code_mask,
                    int& out_err, std::array<int, 4>& out_codes,
                    int& updates, int cap) {
    std::array<int, 4> best_e{{255, 255, 255, 255}};
    std::array<int, 4> best_c{{0, 0, 0, 0}};
    if (arm == Arm::ClipHead4C) {
        std::array<Bitset256, 16> outs;
        if (!forward_4c_all_heads(w, outs, updates, cap)) return false;
        for (int c = 0; c < 16; ++c) {
            for (int t = 0; t < 4; ++t) {
                int e = hamming254(outs[c], targets[t]);
                if (e < best_e[t]) {
                    best_e[t] = e;
                    best_c[t] = c;
                }
            }
        }
    } else {
        for (int c = 0; c < 16; ++c) {
            if (!(code_mask & (1u << c))) continue;
            if (updates + 254 * 4 > cap) return false;
            Bitset256 pred = forward_4c_selector(arm, w, c, updates, cap);
            for (int t = 0; t < 4; ++t) {
                int e = hamming254(pred, targets[t]);
                if (e < best_e[t]) {
                    best_e[t] = e;
                    best_c[t] = c;
                }
            }
        }
    }
    out_err = best_e[0] + best_e[1] + best_e[2] + best_e[3];
    out_codes = best_c;
    return true;
}

// Forward tree evaluator for 2-cell 22-bit single-slot models.
bool forward_2c_slot(Arm arm, const std::array<int, 8>& w, int code,
                     Bitset256& out, int& updates, int cap) {
    if (updates + 254 * 2 > cap) return false;
    updates += 254 * 2;
    out = Bitset256{};
    std::uint8_t state[256][2]{};
    int p = dense_modulus(code);
    for (int i = 2; i < 256; ++i) {
        int h0 = state[i >> 1][0], h1 = state[i >> 1][1];
        int x = i & 1;
        int z0 = w[0] * h0 + w[1] * h1 + w[2 + x];
        int z1 = w[4] * h0 + w[5] * h1 + w[6 + x];
        int u0 = 0, u1 = 0;
        if (arm == Arm::IndClip22B) {
            u0 = std::clamp(z0, 0, 3);
            u1 = std::clamp(z1, 0, 3);
        } else {
            int r0 = z0 % p, r1 = z1 % p;
            u0 = (r0 < 0 ? r0 + p : r0) & 3;
            u1 = (r1 < 0 ? r1 + p : r1) & 3;
        }
        state[i][0] = std::uint8_t(u0);
        state[i][1] = std::uint8_t(u1);
        if (u0 >= 2) out[i >> 6] |= (std::uint64_t(1) << (i & 63));
    }
    return true;
}

void slot_bounds_22b(Arm arm, int idx, int& lo, int& hi) {
    if (arm == Arm::IndClip22B) {
        // w00,w01,e00,e01,w10,w11 in -4..3 (18b); e10,e11 in -2..1 (4b) -> 22b
        lo = (idx < 6) ? -4 : -2;
        hi = (idx < 6) ? 3 : 1;
    } else {
        // w00,w01 (0,1), w10,w11 (4,5), e10,e11 (6,7) in -2..1; e00,e01 (2,3) in -4..3 -> 18b + 4b code = 22b
        bool three_bit = (idx == 2 || idx == 3);
        lo = three_bit ? -4 : -2;
        hi = three_bit ? 3 : 1;
    }
}

std::array<int, 24> random_w4c(std::mt19937& rng) {
    std::array<int, 24> w{};
    for (int& v : w) v = int(rng() & 7) - 4;
    return w;
}

std::array<int, 8> random_w2c(Arm arm, std::mt19937& rng) {
    std::array<int, 8> w{};
    for (int i = 0; i < 8; ++i) {
        int lo = 0, hi = 0;
        slot_bounds_22b(arm, i, lo, hi);
        int span = hi - lo + 1;  // 4 or 8 (power of two)
        w[i] = lo + int(rng() & unsigned(span - 1));
    }
    return w;
}

// ---------------------------------------------------------------------------
// Shared 4-cell optimizers: random, anneal, grad_ste
// ---------------------------------------------------------------------------
FrozenModel fit_shared_4c(Arm arm, Opt opt, const std::array<Bitset256, 4>& targets, unsigned seed) {
    std::mt19937 rng(seed);
    FrozenModel best;
    best.arm = arm;
    best.train_err = 1017;
    int updates = 0;

    if (opt == Opt::Random) {
        while (true) {
            auto w = random_w4c(rng);
            int err = 1017;
            std::array<int, 4> codes{};
            if (!eval_4c_subset(arm, w, targets, 0xFFFFu, err, codes, updates, total_budget)) break;
            if (err < best.train_err) {
                best.shared_w = w;
                best.codes = codes;
                best.train_err = err;
                if (err == 0) break;
            }
        }
        best.updates = updates;
        return best;
    }

    if (opt == Opt::Anneal) {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        while (updates + 254 * 4 <= total_budget && best.train_err > 0) {
            auto cur_w = random_w4c(rng);
            int cur_err = 1017;
            std::array<int, 4> cur_codes{};
            if (!eval_4c_subset(arm, cur_w, targets, 0xFFFFu, cur_err, cur_codes, updates, total_budget))
                break;
            if (cur_err < best.train_err) {
                best.shared_w = cur_w;
                best.codes = cur_codes;
                best.train_err = cur_err;
                if (cur_err == 0) break;
            }
            int chain_best = cur_err;
            int stale = 0;
            double temp = 8.0;
            constexpr double cool = 0.9942;  // ~8.0 -> ~0.24 over 600 steps

            while (stale < 250 && best.train_err > 0) {
                auto cand_w = cur_w;
                unsigned roll = rng() % 100;
                if (roll < 65) {
                    int idx = int(rng() % 24);
                    int step = (rng() & 1) ? 1 : -1;
                    int nv = cand_w[idx] + step;
                    if (nv < -4) nv = -3;
                    if (nv > 3) nv = 2;
                    cand_w[idx] = nv;
                } else if (roll < 90) {
                    for (int m = 0; m < 2; ++m) {
                        int idx = int(rng() % 24);
                        int step = (rng() & 1) ? 1 : -1;
                        cand_w[idx] = std::clamp(cand_w[idx] + step, -4, 3);
                    }
                } else {
                    int cell = int(rng() % 4);
                    for (int j = 0; j < 6; ++j) cand_w[6 * cell + j] = int(rng() & 7) - 4;
                }

                std::uint16_t mask = 0xFFFFu;
                if (arm != Arm::ClipHead4C) {
                    mask = 0;
                    for (int c : cur_codes) mask |= std::uint16_t(1u << c);
                    mask |= std::uint16_t(1u << (rng() & 15));
                    mask |= std::uint16_t(1u << (rng() & 15));
                }

                int cand_err = 1017;
                std::array<int, 4> cand_codes{};
                if (!eval_4c_subset(arm, cand_w, targets, mask, cand_err, cand_codes, updates, total_budget)) {
                    best.updates = updates;
                    return best;
                }

                if (cand_err < chain_best && mask != 0xFFFFu) {
                    int full_err = 1017;
                    std::array<int, 4> full_codes{};
                    if (eval_4c_subset(arm, cand_w, targets, 0xFFFFu,
                                       full_err, full_codes, updates, total_budget)) {
                        cand_err = full_err;
                        cand_codes = full_codes;
                    }
                }

                int delta = cand_err - cur_err;
                if (delta <= 0 || u01(rng) < std::exp(-double(delta) / temp)) {
                    cur_w = cand_w;
                    cur_err = cand_err;
                    cur_codes = cand_codes;
                }
                if (cand_err < chain_best) {
                    chain_best = cand_err;
                    stale = 0;
                    if (cand_err < best.train_err) {
                        best.shared_w = cand_w;
                        best.codes = cand_codes;
                        best.train_err = cand_err;
                    }
                } else {
                    ++stale;
                }
                temp = std::max(0.2, temp * cool);
            }
        }
        best.updates = updates;
        return best;
    }

    // Opt::GradSTE: Full-tree BPTT + Straight-Through Quantization + Adam + Restarts.
    const auto& ft = fourier();
    std::uniform_real_distribution<float> init_dist(-4.0f, 3.0f);
    while (updates + 254 * 4 <= total_budget && best.train_err > 0) {
        std::array<float, 24> w_lat{};
        std::array<float, 24> m1{}, m2{};
        for (float& v : w_lat) v = init_dist(rng);

        auto quantize = [&]() {
            std::array<int, 24> q{};
            for (int i = 0; i < 24; ++i)
                q[i] = std::clamp(int(std::lround(w_lat[i])), -4, 3);
            return q;
        };

        auto qw = quantize();
        int init_err = 1017;
        std::array<int, 4> active_codes{};
        if (!eval_4c_subset(arm, qw, targets, 0xFFFFu, init_err, active_codes, updates, total_budget))
            break;
        if (init_err < best.train_err) {
            best.shared_w = qw;
            best.codes = active_codes;
            best.train_err = init_err;
            if (init_err == 0) break;
        }

        int chain_best = init_err;
        int stale = 0;
        int step_num = 0;

        while (stale < 90 && best.train_err > 0) {
            ++step_num;
            qw = quantize();

            if (step_num % 20 == 0 && arm != Arm::ClipHead4C) {
                int sweep_err = 1017;
                std::array<int, 4> sweep_codes{};
                if (!eval_4c_subset(arm, qw, targets, 0xFFFFu, sweep_err, sweep_codes, updates, total_budget)) {
                    best.updates = updates;
                    return best;
                }
                active_codes = sweep_codes;
                if (sweep_err < chain_best) {
                    chain_best = sweep_err;
                    stale = 0;
                    if (sweep_err < best.train_err) {
                        best.shared_w = qw;
                        best.codes = sweep_codes;
                        best.train_err = sweep_err;
                        if (sweep_err == 0) break;
                    }
                }
            }

            std::array<float, 24> grad{};
            int step_err = 0;

            if (arm == Arm::ClipHead4C) {
                // 1 shared forward pass (1,016 updates) + 1 shared backward pass (1,016 updates).
                if (updates + 2 * 254 * 4 > total_budget) {
                    best.updates = updates;
                    return best;
                }
                updates += 2 * 254 * 4;

                std::uint8_t state[256][4]{};
                float z_cont[256][4]{};
                std::array<Bitset256, 16> outs{};

                for (int i = 2; i < 256; ++i) {
                    const auto* prev = state[i >> 1];
                    int x = i & 1;
                    int centered[4];
                    for (int c = 0; c < 4; ++c) {
                        const int* qr = &qw[6 * c];
                        const float* lr = &w_lat[6 * c];
                        int zq = qr[0] * prev[0] + qr[1] * prev[1] + qr[2] * prev[2] + qr[3] * prev[3] + qr[4 + x];
                        z_cont[i][c] = lr[0] * prev[0] + lr[1] * prev[1] + lr[2] * prev[2] + lr[3] * prev[3] + lr[4 + x];
                        int h = std::clamp(zq, 0, 3);
                        state[i][c] = std::uint8_t(h);
                        centered[c] = 2 * h - 3;
                    }
                    int wi = i >> 6;
                    std::uint64_t bit = std::uint64_t(1) << (i & 63);
                    for (int code = 1; code < 16; ++code) {
                        int s = ((code & 1) ? centered[0] : 0) + ((code & 2) ? centered[1] : 0) +
                                ((code & 4) ? centered[2] : 0) + ((code & 8) ? centered[3] : 0);
                        if (s >= 0) outs[code][wi] |= bit;
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    int be = 255, bc = 1;
                    for (int c = 0; c < 16; ++c) {
                        int e = hamming254(outs[c], targets[t]);
                        if (e < be) { be = e; bc = c; }
                    }
                    step_err += be;
                    active_codes[t] = (bc == 0 ? 1 : bc);  // ensure nonzero gradient mask if c==0 tied
                    if (hamming254(outs[0], targets[t]) < be) active_codes[t] = 0;
                }
                if (step_err < best.train_err) {
                    // Record true optimal codes including c=0
                    std::array<int, 4> true_c{};
                    int te = 0;
                    for (int t = 0; t < 4; ++t) {
                        int be = 255, bc = 0;
                        for (int c = 0; c < 16; ++c) {
                            int e = hamming254(outs[c], targets[t]);
                            if (e < be) { be = e; bc = c; }
                        }
                        true_c[t] = bc;
                        te += be;
                    }
                    best.shared_w = qw;
                    best.codes = true_c;
                    best.train_err = te;
                    if (te == 0) break;
                }

                float dh[256][4]{};
                for (int i = 255; i >= 2; --i) {
                    for (int t = 0; t < 4; ++t) {
                        int code = active_codes[t] == 0 ? 1 : active_codes[t];
                        float logit = 0.0f;
                        for (int c = 0; c < 4; ++c) {
                            if ((code >> c) & 1) {
                                float hs = std::clamp(z_cont[i][c], 0.0f, 3.0f);
                                logit += (2.0f * hs - 3.0f);
                            }
                        }
                        float prob = 1.0f / (1.0f + std::exp(-logit));
                        float diff = prob - float(get_bit(targets[t], i));
                        for (int c = 0; c < 4; ++c)
                            if ((code >> c) & 1) dh[i][c] += 2.0f * diff;
                    }
                    int par = i >> 1, x = i & 1;
                    const auto* prev = state[par];
                    for (int c = 0; c < 4; ++c) {
                        float dclip = (z_cont[i][c] >= -0.5f && z_cont[i][c] <= 3.5f) ? 1.0f : 0.1f;
                        float dz = std::clamp(dh[i][c] * dclip, -4.0f, 4.0f);
                        float* gr = &grad[6 * c];
                        const float* lr = &w_lat[6 * c];
                        for (int d = 0; d < 4; ++d) {
                            gr[d] += dz * float(prev[d]);
                            dh[par][d] += lr[d] * dz;
                        }
                        gr[4 + x] += dz;
                    }
                }
            } else {
                // DenseMod4C or ClipBias4C: 4 active task trees (forward + backward = 8 * 1,016 updates).
                if (updates + 8 * 254 * 4 > total_budget) {
                    best.updates = updates;
                    return best;
                }
                for (int t = 0; t < 4; ++t) {
                    updates += 2 * 254 * 4;
                    int code = active_codes[t];
                    int p = dense_modulus(code);
                    const int biases[4] = {
                        ((code >> 0) & 1) ? 2 : -2,
                        ((code >> 1) & 1) ? 2 : -2,
                        ((code >> 2) & 1) ? 2 : -2,
                        ((code >> 3) & 1) ? 2 : -2,
                    };

                    std::uint8_t state[256][4]{};
                    float z_cont[256][4]{};
                    Bitset256 pred{};

                    for (int i = 2; i < 256; ++i) {
                        const auto* prev = state[i >> 1];
                        int x = i & 1;
                        for (int c = 0; c < 4; ++c) {
                            const int* qr = &qw[6 * c];
                            const float* lr = &w_lat[6 * c];
                            int zq = qr[0] * prev[0] + qr[1] * prev[1] + qr[2] * prev[2] + qr[3] * prev[3] + qr[4 + x];
                            float zf = lr[0] * prev[0] + lr[1] * prev[1] + lr[2] * prev[2] + lr[3] * prev[3] + lr[4 + x];
                            if (arm == Arm::DenseMod4C) {
                                int r = zq % p;
                                state[i][c] = std::uint8_t((r < 0 ? r + p : r) & 3);
                                z_cont[i][c] = zf;
                            } else {
                                state[i][c] = std::uint8_t(std::clamp(zq + biases[c], 0, 3));
                                z_cont[i][c] = zf + float(biases[c]);
                            }
                        }
                        if (state[i][0] >= 2) pred[i >> 6] |= (std::uint64_t(1) << (i & 63));
                    }
                    step_err += hamming254(pred, targets[t]);

                    float dh[256][4]{};
                    for (int i = 255; i >= 2; --i) {
                        float y = float(get_bit(targets[t], i));
                        int par = i >> 1, x = i & 1;
                        const auto* prev = state[par];
                        for (int c = 0; c < 4; ++c) {
                            float dz = 0.0f;
                            if (arm == Arm::DenseMod4C) {
                                int idx = ft.index(p, z_cont[i][c]);
                                if (c == 0) {
                                    float diff = ft.a_val[p][idx] - y;
                                    dz += diff * ft.a_deriv[p][idx];
                                }
                                dz += dh[i][c] * ft.g_deriv[p][idx];
                            } else {
                                float zf = z_cont[i][c];
                                float dclip = (zf >= -0.5f && zf <= 3.5f) ? 1.0f : 0.1f;
                                if (c == 0) {
                                    float hs = std::clamp(zf, 0.0f, 3.0f);
                                    float prob = 1.0f / (1.0f + std::exp(-2.0f * (hs - 1.5f)));
                                    dz += 2.0f * (prob - y) * dclip;
                                }
                                dz += dh[i][c] * dclip;
                            }
                            dz = std::clamp(dz, -4.0f, 4.0f);
                            float* gr = &grad[6 * c];
                            const float* lr = &w_lat[6 * c];
                            for (int d = 0; d < 4; ++d) {
                                gr[d] += dz * float(prev[d]);
                                dh[par][d] += lr[d] * dz;
                            }
                            gr[4 + x] += dz;
                        }
                    }
                }

                if (step_err < best.train_err) {
                    best.shared_w = qw;
                    best.codes = active_codes;
                    best.train_err = step_err;
                    if (step_err == 0) break;
                }
            }

            if (step_err < chain_best) {
                chain_best = step_err;
                stale = 0;
            } else {
                ++stale;
            }

            // Gradient norm clipping + Adam update.
            float gnorm2 = 0.0f;
            for (float g : grad) gnorm2 += g * g;
            if (gnorm2 > 1e-12f) {
                float scale = (gnorm2 > 25.0f) ? (5.0f / std::sqrt(gnorm2)) : 1.0f;
                float bc1 = 1.0f - std::pow(0.9f, float(step_num));
                float bc2 = 1.0f - std::pow(0.99f, float(step_num));
                for (int j = 0; j < 24; ++j) {
                    float g = grad[j] * scale;
                    m1[j] = 0.9f * m1[j] + 0.1f * g;
                    m2[j] = 0.99f * m2[j] + 0.01f * g * g;
                    float mh = m1[j] / bc1;
                    float vh = m2[j] / bc2;
                    w_lat[j] -= 0.15f * mh / (std::sqrt(vh) + 1e-6f);
                    w_lat[j] = std::clamp(w_lat[j], -4.45f, 3.45f);
                }
            }
        }
    }
    best.updates = updates;
    return best;
}

// ---------------------------------------------------------------------------
// Independent 22-bit 2-cell optimizers (8,388,608 scalar updates per slot)
// ---------------------------------------------------------------------------
void fit_single_slot_22b(Arm arm, Opt opt, const Bitset256& target, unsigned seed,
                         std::array<int, 8>& best_w, int& best_code,
                         int& best_err, int& total_updates) {
    std::mt19937 rng(seed);
    int updates = 0;
    best_err = 255;
    best_code = 0;

    auto eval_slot = [&](const std::array<int, 8>& w, std::uint16_t mask, int& err, int& code) -> bool {
        if (arm == Arm::IndClip22B) {
            Bitset256 pred;
            if (!forward_2c_slot(arm, w, 0, pred, updates, slot_budget)) return false;
            err = hamming254(pred, target);
            code = 0;
            return true;
        }
        int be = 255, bc = 0;
        for (int c = 0; c < 16; ++c) {
            if (!(mask & (1u << c))) continue;
            Bitset256 pred;
            if (!forward_2c_slot(arm, w, c, pred, updates, slot_budget)) return false;
            int e = hamming254(pred, target);
            if (e < be) {
                be = e;
                bc = c;
                if (e == 0) break;
            }
        }
        err = be;
        code = bc;
        return true;
    };

    if (opt == Opt::Random) {
        while (best_err > 0) {
            auto w = random_w2c(arm, rng);
            int err = 255, code = 0;
            if (!eval_slot(w, 0xFFFFu, err, code)) break;
            if (err < best_err) {
                best_err = err;
                best_w = w;
                best_code = code;
            }
        }
        total_updates += updates;
        return;
    }

    if (opt == Opt::Anneal) {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        while (updates + 254 * 2 <= slot_budget && best_err > 0) {
            auto cur_w = random_w2c(arm, rng);
            int cur_err = 255, cur_code = 0;
            if (!eval_slot(cur_w, 0xFFFFu, cur_err, cur_code)) break;
            if (cur_err < best_err) {
                best_err = cur_err;
                best_w = cur_w;
                best_code = cur_code;
                if (best_err == 0) break;
            }
            int chain_best = cur_err;
            int stale = 0;
            double temp = 4.0;
            while (stale < 200 && best_err > 0) {
                auto cand_w = cur_w;
                unsigned roll = rng() % 100;
                int nmut = (roll < 70) ? 1 : ((roll < 90) ? 2 : 4);
                for (int m = 0; m < nmut; ++m) {
                    int idx = int(rng() % 8);
                    int lo = 0, hi = 0;
                    slot_bounds_22b(arm, idx, lo, hi);
                    int step = (rng() & 1) ? 1 : -1;
                    int nv = cand_w[idx] + step;
                    if (nv < lo) nv = lo + 1;
                    if (nv > hi) nv = hi - 1;
                    cand_w[idx] = nv;
                }
                std::uint16_t mask = 0xFFFFu;
                if (arm == Arm::IndMod22B) {
                    mask = std::uint16_t((1u << cur_code) | (1u << (rng() & 15)) | (1u << (rng() & 15)));
                }
                int cand_err = 255, cand_code = 0;
                if (!eval_slot(cand_w, mask, cand_err, cand_code)) {
                    total_updates += updates;
                    return;
                }
                int delta = cand_err - cur_err;
                if (delta <= 0 || u01(rng) < std::exp(-double(delta) / temp)) {
                    cur_w = cand_w;
                    cur_err = cand_err;
                    cur_code = cand_code;
                }
                if (cand_err < chain_best) {
                    chain_best = cand_err;
                    stale = 0;
                    if (cand_err < best_err) {
                        best_err = cand_err;
                        best_w = cand_w;
                        best_code = cand_code;
                    }
                } else {
                    ++stale;
                }
                temp = std::max(0.15, temp * 0.992);
            }
        }
        total_updates += updates;
        return;
    }

    // Opt::GradSTE for 2-cell 22-bit slot.
    const auto& ft = fourier();
    while (updates + 2 * 254 * 2 <= slot_budget && best_err > 0) {
        std::array<float, 8> w_lat{}, m1{}, m2{};
        for (int j = 0; j < 8; ++j) {
            int lo = 0, hi = 0;
            slot_bounds_22b(arm, j, lo, hi);
            std::uniform_real_distribution<float> d{static_cast<float>(lo), static_cast<float>(hi)};
            w_lat[j] = d(rng);
        }
        auto quantize = [&]() {
            std::array<int, 8> q{};
            for (int j = 0; j < 8; ++j) {
                int lo = 0, hi = 0;
                slot_bounds_22b(arm, j, lo, hi);
                q[j] = std::clamp(int(std::lround(w_lat[j])), lo, hi);
            }
            return q;
        };

        auto qw = quantize();
        int init_err = 255, active_code = 0;
        if (!eval_slot(qw, 0xFFFFu, init_err, active_code)) break;
        if (init_err < best_err) {
            best_err = init_err;
            best_w = qw;
            best_code = active_code;
            if (best_err == 0) break;
        }
        int chain_best = init_err;
        int stale = 0, step_num = 0;

        while (stale < 80 && best_err > 0) {
            ++step_num;
            qw = quantize();
            if (arm == Arm::IndMod22B && step_num % 15 == 0) {
                int se = 255, sc = 0;
                if (!eval_slot(qw, 0xFFFFu, se, sc)) {
                    total_updates += updates;
                    return;
                }
                active_code = sc;
                if (se < chain_best) {
                    chain_best = se;
                    stale = 0;
                    if (se < best_err) {
                        best_err = se;
                        best_w = qw;
                        best_code = sc;
                        if (best_err == 0) break;
                    }
                }
            }

            if (updates + 2 * 254 * 2 > slot_budget) {
                total_updates += updates;
                return;
            }
            updates += 2 * 254 * 2;

            int p = dense_modulus(active_code);
            std::uint8_t state[256][2]{};
            float z_cont[256][2]{};
            Bitset256 pred{};

            for (int i = 2; i < 256; ++i) {
                int h0 = state[i >> 1][0], h1 = state[i >> 1][1];
                int x = i & 1;
                int zq0 = qw[0] * h0 + qw[1] * h1 + qw[2 + x];
                int zq1 = qw[4] * h0 + qw[5] * h1 + qw[6 + x];
                z_cont[i][0] = w_lat[0] * h0 + w_lat[1] * h1 + w_lat[2 + x];
                z_cont[i][1] = w_lat[4] * h0 + w_lat[5] * h1 + w_lat[6 + x];
                if (arm == Arm::IndClip22B) {
                    state[i][0] = std::uint8_t(std::clamp(zq0, 0, 3));
                    state[i][1] = std::uint8_t(std::clamp(zq1, 0, 3));
                } else {
                    int r0 = zq0 % p, r1 = zq1 % p;
                    state[i][0] = std::uint8_t((r0 < 0 ? r0 + p : r0) & 3);
                    state[i][1] = std::uint8_t((r1 < 0 ? r1 + p : r1) & 3);
                }
                if (state[i][0] >= 2) pred[i >> 6] |= (std::uint64_t(1) << (i & 63));
            }
            int step_err = hamming254(pred, target);
            if (step_err < best_err) {
                best_err = step_err;
                best_w = qw;
                best_code = active_code;
                if (best_err == 0) break;
            }
            if (step_err < chain_best) {
                chain_best = step_err;
                stale = 0;
            } else {
                ++stale;
            }

            std::array<float, 8> grad{};
            float dh[256][2]{};
            for (int i = 255; i >= 2; --i) {
                float y = float(get_bit(target, i));
                int par = i >> 1, x = i & 1;
                int h0 = state[par][0], h1 = state[par][1];
                for (int c = 0; c < 2; ++c) {
                    float dz = 0.0f;
                    if (arm == Arm::IndMod22B) {
                        int idx = ft.index(p, z_cont[i][c]);
                        if (c == 0) {
                            float diff = ft.a_val[p][idx] - y;
                            dz += diff * ft.a_deriv[p][idx];
                        }
                        dz += dh[i][c] * ft.g_deriv[p][idx];
                    } else {
                        float zf = z_cont[i][c];
                        float dclip = (zf >= -0.5f && zf <= 3.5f) ? 1.0f : 0.1f;
                        if (c == 0) {
                            float hs = std::clamp(zf, 0.0f, 3.0f);
                            float prob = 1.0f / (1.0f + std::exp(-2.0f * (hs - 1.5f)));
                            dz += 2.0f * (prob - y) * dclip;
                        }
                        dz += dh[i][c] * dclip;
                    }
                    dz = std::clamp(dz, -4.0f, 4.0f);
                    grad[4 * c + 0] += dz * float(h0);
                    grad[4 * c + 1] += dz * float(h1);
                    grad[4 * c + 2 + x] += dz;
                    dh[par][0] += w_lat[4 * c + 0] * dz;
                    dh[par][1] += w_lat[4 * c + 1] * dz;
                }
            }

            float gnorm2 = 0.0f;
            for (float g : grad) gnorm2 += g * g;
            if (gnorm2 > 1e-12f) {
                float scale = (gnorm2 > 16.0f) ? (4.0f / std::sqrt(gnorm2)) : 1.0f;
                float bc1 = 1.0f - std::pow(0.9f, float(step_num));
                float bc2 = 1.0f - std::pow(0.99f, float(step_num));
                for (int j = 0; j < 8; ++j) {
                    int lo = 0, hi = 0;
                    slot_bounds_22b(arm, j, lo, hi);
                    float g = grad[j] * scale;
                    m1[j] = 0.9f * m1[j] + 0.1f * g;
                    m2[j] = 0.99f * m2[j] + 0.01f * g * g;
                    w_lat[j] -= 0.15f * (m1[j] / bc1) / (std::sqrt(m2[j] / bc2) + 1e-6f);
                    w_lat[j] = std::clamp(w_lat[j], float(lo) - 0.45f, float(hi) + 0.45f);
                }
            }
        }
    }
    total_updates += updates;
}

FrozenModel fit_independent_22b(Arm arm, Opt opt, const std::array<Bitset256, 4>& targets, unsigned seed) {
    FrozenModel res;
    res.arm = arm;
    res.train_err = 0;
    res.updates = 0;
    std::mt19937 master(seed);
    for (int t = 0; t < 4; ++t) {
        unsigned sub_seed = master();
        int slot_err = 255;
        fit_single_slot_22b(arm, opt, targets[t], sub_seed,
                            res.slot_w[t], res.codes[t], slot_err, res.updates);
        res.train_err += slot_err;
    }
    return res;
}

FrozenModel fit_panel(Arm arm, Opt opt, const std::array<Bitset256, 4>& targets, unsigned seed) {
    if (arm == Arm::IndClip22B || arm == Arm::IndMod22B)
        return fit_independent_22b(arm, opt, targets, seed);
    return fit_shared_4c(arm, opt, targets, seed);
}

// ---------------------------------------------------------------------------
// Constructive existence proof for K >= 4 named tasks in dense_mod_4c
// ---------------------------------------------------------------------------
int prove_existence(const std::string& exp5_witnesses_path, const std::string& out_path) {
    std::array<Bitset256, ntasks> all_labels;
    for (int t = 0; t < ntasks; ++t) all_labels[t] = build_task_labels(t);

    std::ifstream in(exp5_witnesses_path);
    if (!in) throw std::runtime_error("Cannot open Experiment 5 witnesses");
    std::string line;
    std::getline(in, line);

    std::vector<std::array<int, 8>> base_trunks;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string item;
        std::vector<std::string> cols;
        while (std::getline(ss, item, ',')) cols.push_back(item);
        if (cols.size() >= 15 && cols[0] == "dense_mod") {
            std::array<int, 8> w{};
            for (int i = 0; i < 8; ++i) w[i] = std::stoi(cols[4 + i]);
            base_trunks.push_back(w);
        }
    }

    // Search block-coupled 4-cell extensions of the 15 dense_mod 2-cell witnesses:
    // Keep cells (0, 1) base weights, w12 = w13 = 0, vary (w02, w03) in {-4..3}^2
    // and cell 2 weights (w22, w23, e20, e21) + cell 3 weights (w32, w33, e30, e31).
    // Use sparse productive values {-4, -3, -2, -1, 0, 1, 2, 3} on cell 2 alone first
    // (w03 = 0, cell 3 = 0: 8 * 8^4 = 32,768 fast checks per base witness!), then 2-cell (2,3) if needed.
    std::map<std::vector<int>, std::pair<FrozenModel, std::vector<int>>> found_sets;

    auto check_4c_all_tasks = [&](const std::array<int, 24>& w4) {
        std::vector<std::pair<int, int>> hits;  // (task, code)
        int dummy_updates = 0;
        for (int c = 0; c < 16; ++c) {
            dummy_updates = 0;
            Bitset256 pred = forward_4c_selector(Arm::DenseMod4C, w4, c, dummy_updates, 1 << 20);
            for (int t = 0; t < ntasks; ++t) {
                if (pred == all_labels[t]) {
                    FrozenModel fm;
                    fm.arm = Arm::DenseMod4C;
                    fm.shared_w = w4;
                    fm.codes[0] = c;
                    if (verify_slot(fm, 0, t).empty()) {
                        bool dup = false;
                        for (auto [pt, _] : hits) if (pt == t) dup = true;
                        if (!dup) hits.emplace_back(t, c);
                    }
                }
            }
        }
        if (hits.size() >= 4) {
            std::sort(hits.begin(), hits.end());
            // Record every 4-task subset!
            int m = int(hits.size());
            for (int a = 0; a < m; ++a)
            for (int b = a + 1; b < m; ++b)
            for (int c = b + 1; c < m; ++c)
            for (int d = c + 1; d < m; ++d) {
                std::vector<int> key{hits[a].first, hits[b].first, hits[c].first, hits[d].first};
                if (!found_sets.count(key)) {
                    FrozenModel fm;
                    fm.arm = Arm::DenseMod4C;
                    fm.shared_w = w4;
                    fm.codes = {hits[a].second, hits[b].second, hits[c].second, hits[d].second};
                    found_sets.emplace(key, std::make_pair(fm, std::vector<int>{
                        hits[a].second, hits[b].second, hits[c].second, hits[d].second, m
                    }));
                }
            }
        }
    };

    for (const auto& base : base_trunks) {
        std::array<int, 24> w4{};
        // Row 0: base[0], base[1], w02, 0, base[2], base[3]
        w4[0] = base[0]; w4[1] = base[1]; w4[4] = base[2]; w4[5] = base[3];
        // Row 1: base[4], base[5], 0, 0, base[6], base[7]
        w4[6] = base[4]; w4[7] = base[5]; w4[10] = base[6]; w4[11] = base[7];

        for (int w02 = -4; w02 <= 3; ++w02) {
            if (w02 == 0) continue;
            w4[2] = w02;
            for (int w22 = -4; w22 <= 3; ++w22)
            for (int e20 = -4; e20 <= 3; ++e20)
            for (int e21 = -4; e21 <= 3; ++e21) {
                w4[12 + 2] = w22;
                w4[12 + 4] = e20;
                w4[12 + 5] = e21;
                check_4c_all_tasks(w4);
            }
        }
    }

    // Also try coupling cell 2 & cell 3 with values in {-4, -3, 0, 1, 2} on the first 5 base trunks.
    const int vals[] = {-4, -3, -2, 0, 1, 2};
    for (size_t bi = 0; bi < std::min<size_t>(5, base_trunks.size()); ++bi) {
        const auto& base = base_trunks[bi];
        std::array<int, 24> w4{};
        w4[0] = base[0]; w4[1] = base[1]; w4[4] = base[2]; w4[5] = base[3];
        w4[6] = base[4]; w4[7] = base[5]; w4[10] = base[6]; w4[11] = base[7];
        for (int w02 : {-4, -3, 1, 2}) {
            w4[2] = w02;
            for (int w22 : vals) for (int w23 : {-3, 0, 1})
            for (int e20 : vals) for (int e21 : vals)
            for (int w32 : {-3, 0, 1}) for (int e31 : {-4, -3, 1, 2}) {
                w4[14] = w22; w4[15] = w23; w4[16] = e20; w4[17] = e21;
                w4[20] = w32; w4[23] = e31;
                check_4c_all_tasks(w4);
            }
        }
    }

    std::ofstream out(out_path);
    out << "task0,task1,task2,task3,max_k_on_trunk,c0,c1,c2,c3,weights_24\n";
    for (const auto& [tasks, pair] : found_sets) {
        const auto& fm = pair.first;
        int max_k = pair.second[4];
        out << task_names[tasks[0]] << ',' << task_names[tasks[1]] << ','
            << task_names[tasks[2]] << ',' << task_names[tasks[3]] << ',' << max_k << ','
            << fm.codes[0] << ',' << fm.codes[1] << ',' << fm.codes[2] << ',' << fm.codes[3] << ',';
        for (int i = 0; i < 24; ++i) out << (i ? " " : "") << fm.shared_w[i];
        out << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("Failed writing existence witnesses");
    return int(found_sets.size());
}

// ---------------------------------------------------------------------------
// Full 126-set x 3-seed x 5-arm x 3-optimizer benchmark
// ---------------------------------------------------------------------------
struct FourSet {
    int id;
    std::array<int, 4> tasks;
};

std::vector<FourSet> all_four_sets() {
    std::vector<FourSet> sets;
    int id = 0;
    for (int a = 0; a < ntasks; ++a)
    for (int b = a + 1; b < ntasks; ++b)
    for (int c = b + 1; c < ntasks; ++c)
    for (int d = c + 1; d < ntasks; ++d)
        sets.push_back({++id, {a, b, c, d}});
    return sets;
}

struct RunRecord {
    int seed = 0;
    int set_id = 0;
    std::array<int, 4> slots{};
    Arm arm = Arm::DenseMod4C;
    Opt opt = Opt::Random;
    int train_err = 0;
    int updates = 0;
    int exact_slots = 0;
    bool all4_exact = false;
    std::string model_str;
    std::string counterexamples;
};

void run_benchmark(const std::string& frozen_path, const std::string& summary_path, int nthreads) {
    if (std::ifstream(frozen_path).good() || std::ifstream(summary_path).good())
        throw std::runtime_error("Output file already exists");

    fourier();  // initialize static LUTs before spawning threads
    std::array<Bitset256, ntasks> task_bits;
    for (int t = 0; t < ntasks; ++t) task_bits[t] = build_task_labels(t);

    auto sets = all_four_sets();
    if (sets.size() != 126) throw std::logic_error("Expected 126 4-task sets");

    struct Job {
        int seed;
        FourSet fset;
        std::array<int, 4> perm;
        unsigned fit_seed;
    };
    std::vector<Job> jobs;
    for (int seed = 0; seed < 3; ++seed) {
        std::mt19937 panel_rng(unsigned(1000 + seed));
        for (const auto& fs : sets) {
            std::array<int, 4> perm = fs.tasks;
            std::shuffle(perm.begin(), perm.end(), panel_rng);
            unsigned fseed = panel_rng();
            jobs.push_back({seed, fs, perm, fseed});
        }
    }

    std::vector<std::vector<RunRecord>> job_results(jobs.size());
    std::mutex next_mu;
    size_t next_idx = 0;

    auto worker = [&]() {
        while (true) {
            size_t idx = 0;
            {
                std::lock_guard<std::mutex> lk(next_mu);
                if (next_idx >= jobs.size()) return;
                idx = next_idx++;
            }
            const auto& job = jobs[idx];
            std::array<Bitset256, 4> targets{
                task_bits[job.perm[0]], task_bits[job.perm[1]],
                task_bits[job.perm[2]], task_bits[job.perm[3]]
            };
            std::vector<RunRecord> recs;
            recs.reserve(all_arms.size() * all_opts.size());
            for (Arm arm : all_arms) {
                for (Opt opt : all_opts) {
                    FrozenModel fm = fit_panel(arm, opt, targets, job.fit_seed);
                    if (fm.updates < 0 || fm.updates > total_budget)
                        throw std::logic_error("Budget exceeded");
                    int exact_cnt = 0;
                    std::ostringstream cex;
                    for (int s = 0; s < 4; ++s) {
                        std::string w = verify_slot(fm, s, job.perm[s]);
                        if (w.empty()) {
                            ++exact_cnt;
                        } else {
                            if (cex.tellp() > 0) cex << ' ';
                            cex << task_names[job.perm[s]] << '=' << w;
                        }
                    }
                    recs.push_back(RunRecord{
                        job.seed,
                        job.fset.id,
                        job.perm,
                        arm,
                        opt,
                        fm.train_err,
                        fm.updates,
                        exact_cnt,
                        exact_cnt == 4,
                        fm.serialize(),
                        cex.str()
                    });
                }
            }
            job_results[idx] = std::move(recs);
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    std::ofstream fout(frozen_path);
    fout << "seed,set,slots,arm,optimizer,train_err,updates,exact_slots,all4_exact,model,counterexamples\n";
    for (const auto& recs : job_results) {
        for (const auto& r : recs) {
            fout << r.seed << ',' << r.set_id << ','
                 << task_names[r.slots[0]] << ' ' << task_names[r.slots[1]] << ' '
                 << task_names[r.slots[2]] << ' ' << task_names[r.slots[3]] << ','
                 << arm_name(r.arm) << ',' << opt_name(r.opt) << ','
                 << r.train_err << ',' << r.updates << ','
                 << r.exact_slots << ',' << int(r.all4_exact) << ','
                 << r.model_str << ',' << r.counterexamples << '\n';
        }
    }
    fout.close();

    std::ofstream sout(summary_path);
    sout << "arm,optimizer,stored_bits,panels,zero_train_err_panels,exact_all4_panels,"
            "distinct_sets_solved,exact_individual_slots,mean_train_err,median_updates\n";
    for (Arm arm : all_arms) {
        for (Opt opt : all_opts) {
            int panels = 0, zero_train = 0, all4 = 0, exact_slots = 0;
            long long sum_err = 0;
            std::vector<int> upd;
            std::vector<bool> solved_set(127, false);
            for (const auto& recs : job_results) {
                for (const auto& r : recs) {
                    if (r.arm != arm || r.opt != opt) continue;
                    ++panels;
                    if (r.train_err == 0) ++zero_train;
                    if (r.all4_exact) {
                        ++all4;
                        solved_set[r.set_id] = true;
                    }
                    exact_slots += r.exact_slots;
                    sum_err += r.train_err;
                    upd.push_back(r.updates);
                }
            }
            std::sort(upd.begin(), upd.end());
            int med_upd = upd.empty() ? 0 : upd[upd.size() / 2];
            int distinct_sets = int(std::count(solved_set.begin(), solved_set.end(), true));
            sout << arm_name(arm) << ',' << opt_name(opt) << ",88," << panels << ','
                 << zero_train << ',' << all4 << ',' << distinct_sets << ','
                 << exact_slots << ',' << std::fixed << std::setprecision(2)
                 << (double(sum_err) / std::max(1, panels)) << ',' << med_upd << '\n';
        }
    }
    sout.close();
    if (!fout || !sout) throw std::runtime_error("Failed writing Experiment 6 outputs");
}

void self_test() {
    fourier();
    std::array<Bitset256, 4> targets{
        build_task_labels(1),  // first
        build_task_labels(2),  // last
        build_task_labels(3),  // penultimate
        build_task_labels(4),  // contains11
    };
    // Verify budget enforcement, valid bit bounds and verifier consistency across all 5 arms.
    for (Arm arm : all_arms) {
        FrozenModel fm = fit_panel(arm, Opt::Anneal, targets, 42);
        if (fm.updates <= 0 || fm.updates > total_budget)
            throw std::logic_error("Self-test update cap violated");
        if (arm == Arm::DenseMod4C || arm == Arm::ClipBias4C || arm == Arm::ClipHead4C) {
            for (int v : fm.shared_w)
                if (v < -4 || v > 3) throw std::logic_error("Shared 3-bit bound violated");
            for (int c : fm.codes)
                if (c < 0 || c > 15) throw std::logic_error("4-bit code bound violated");
        } else {
            for (int s = 0; s < 4; ++s) {
                for (int j = 0; j < 8; ++j) {
                    int lo = 0, hi = 0;
                    slot_bounds_22b(arm, j, lo, hi);
                    if (fm.slot_w[s][j] < lo || fm.slot_w[s][j] > hi)
                        throw std::logic_error("22-bit slot bound violated");
                }
            }
        }
        // Check training error matches exact replay on the 254 words.
        int replayed_err = 0;
        for (int s = 0; s < 4; ++s) {
            Bitset256 pred{};
            int dummy = 0;
            if (arm == Arm::ClipHead4C) {
                std::array<Bitset256, 16> outs;
                forward_4c_all_heads(fm.shared_w, outs, dummy, 1 << 20);
                pred = outs[fm.codes[s]];
            } else if (arm == Arm::DenseMod4C || arm == Arm::ClipBias4C) {
                pred = forward_4c_selector(arm, fm.shared_w, fm.codes[s], dummy, 1 << 20);
            } else {
                forward_2c_slot(arm, fm.slot_w[s], fm.codes[s], pred, dummy, 1 << 20);
            }
            replayed_err += hamming254(pred, targets[s]);
            std::string cex = verify_slot(fm, s, s + 1);
            if (hamming254(pred, targets[s]) > 0 && cex.empty())
                throw std::logic_error("Verifier missed finite training error");
        }
        if (replayed_err != fm.train_err)
            throw std::logic_error("Recorded train_err disagrees with replay");
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        self_test();
        std::cout << "ok\n";
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "existence") {
        int found = prove_existence(argv[2], argv[3]);
        std::cout << "existence_sets=" << found << '\n';
        return 0;
    }
    if ((argc == 4 || argc == 5) && std::string(argv[1]) == "run") {
        int threads = (argc == 5) ? std::stoi(argv[4]) : 8;
        run_benchmark(argv[2], argv[3], std::max(1, threads));
        return 0;
    }
    std::cerr << "Usage:\n"
              << "  trainability_cliff --self-test\n"
              << "  trainability_cliff existence EXP5_WITNESSES.csv OUT.csv\n"
              << "  trainability_cliff run FROZEN.csv SUMMARY.csv [threads=8]\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
