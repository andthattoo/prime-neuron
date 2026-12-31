// Two-cell runtime inference benchmark without transition caches.
// Compare runtime division, switch-specialized moduli, clamp, mod-4 (& 3)
// and single-pass readout heads at <=36 stored model bits.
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

namespace {
using Clock = std::chrono::steady_clock;

constexpr int param_limit = 999999;
constexpr int max_params = 24;
static_assert(max_params <= param_limit);

int dense_modulus(int code) {
    return code == 0 ? 4 : code + 2 + (code + 1) / 3;
}

struct TwoCell {
    int w00, w01, e00, e01;
    int w10, w11, e10, e11;
    int aux0, aux1;  // p for modular, or readout weights (u0, u1)
};

using SlotBundle = std::array<TwoCell, 3>;

template <int P>
std::pair<int, int> scan_fixed_mod(const TwoCell& c, const std::uint8_t* x, int len) {
    // Since z >= -28, adding 32*P keeps the dividend strictly positive.
    const unsigned e0[2] = {unsigned(c.e00 + 32 * P), unsigned(c.e01 + 32 * P)};
    const unsigned e1[2] = {unsigned(c.e10 + 32 * P), unsigned(c.e11 + 32 * P)};
    int h0 = 0, h1 = 0;
    for (int i = 0; i < len; ++i) {
        const std::uint8_t bit = x[i];
        const unsigned z0 = unsigned(c.w00 * h0 + c.w01 * h1) + e0[bit];
        const unsigned z1 = unsigned(c.w10 * h0 + c.w11 * h1) + e1[bit];
        h0 = int(z0 % unsigned(P)) & 3;
        h1 = int(z1 % unsigned(P)) & 3;
    }
    return {h0, h1};
}

[[gnu::noinline]] int run_runtime_mod(const TwoCell& c, const std::uint8_t* x, int len) {
    const unsigned p = unsigned(c.aux0);
    const unsigned e0[2] = {unsigned(c.e00 + int(32 * p)), unsigned(c.e01 + int(32 * p))};
    const unsigned e1[2] = {unsigned(c.e10 + int(32 * p)), unsigned(c.e11 + int(32 * p))};
    int h0 = 0, h1 = 0;
    for (int i = 0; i < len; ++i) {
        const std::uint8_t bit = x[i];
        const unsigned z0 = unsigned(c.w00 * h0 + c.w01 * h1) + e0[bit];
        const unsigned z1 = unsigned(c.w10 * h0 + c.w11 * h1) + e1[bit];
        h0 = int(z0 % p) & 3;
        h1 = int(z1 % p) & 3;
    }
    return h0 >= 2;
}

[[gnu::noinline]] int run_switch_mod(const TwoCell& c, const std::uint8_t* x, int len) {
    std::pair<int, int> h{};
    switch (c.aux0) {
        case 2: h = scan_fixed_mod<2>(c, x, len); break;
        case 3: h = scan_fixed_mod<3>(c, x, len); break;
        case 4: h = scan_fixed_mod<4>(c, x, len); break;
        case 5: h = scan_fixed_mod<5>(c, x, len); break;
        case 6: h = scan_fixed_mod<6>(c, x, len); break;
        case 7: h = scan_fixed_mod<7>(c, x, len); break;
        case 8: h = scan_fixed_mod<8>(c, x, len); break;
        case 9: h = scan_fixed_mod<9>(c, x, len); break;
        case 10: h = scan_fixed_mod<10>(c, x, len); break;
        case 11: h = scan_fixed_mod<11>(c, x, len); break;
        case 12: h = scan_fixed_mod<12>(c, x, len); break;
        case 13: h = scan_fixed_mod<13>(c, x, len); break;
        case 14: h = scan_fixed_mod<14>(c, x, len); break;
        case 15: h = scan_fixed_mod<15>(c, x, len); break;
        case 16: h = scan_fixed_mod<16>(c, x, len); break;
        case 17: h = scan_fixed_mod<17>(c, x, len); break;
        case 18: h = scan_fixed_mod<18>(c, x, len); break;
        case 19: h = scan_fixed_mod<19>(c, x, len); break;
        case 21: h = scan_fixed_mod<21>(c, x, len); break;
        case 22: h = scan_fixed_mod<22>(c, x, len); break;
        default: throw std::logic_error("Unsupported modulus");
    }
    return h.first >= 2;
}

[[gnu::noinline]] std::pair<int, int> scan_clip(const TwoCell& c, const std::uint8_t* x, int len) {
    const int e0[2] = {c.e00, c.e01};
    const int e1[2] = {c.e10, c.e11};
    int h0 = 0, h1 = 0;
    for (int i = 0; i < len; ++i) {
        const std::uint8_t bit = x[i];
        const int z0 = c.w00 * h0 + c.w01 * h1 + e0[bit];
        const int z1 = c.w10 * h0 + c.w11 * h1 + e1[bit];
        h0 = std::clamp(z0, 0, 3);
        h1 = std::clamp(z1, 0, 3);
    }
    return {h0, h1};
}

[[gnu::noinline]] std::pair<int, int> scan_mod4(const TwoCell& c, const std::uint8_t* x, int len) {
    const int e0[2] = {c.e00, c.e01};
    const int e1[2] = {c.e10, c.e11};
    int h0 = 0, h1 = 0;
    for (int i = 0; i < len; ++i) {
        const std::uint8_t bit = x[i];
        const int z0 = c.w00 * h0 + c.w01 * h1 + e0[bit];
        const int z1 = c.w10 * h0 + c.w11 * h1 + e1[bit];
        h0 = z0 & 3;
        h1 = z1 & 3;
    }
    return {h0, h1};
}

enum class Kernel {
    OffsetRuntimeDiv,
    OffsetSwitchDiv,
    DenseRuntimeDiv,
    DenseSwitchDiv,
    ClipBias,
    Mod4Bias,
    Mod4TaskInput,
    ClipLinearHeadThreePass,
    ClipLinearHeadSinglePass,
    Mod4LinearHeadThreePass,
    Mod4LinearHeadSinglePass,
    IndependentClip,
    IndependentMod4Sign,
};

struct Spec {
    const char* arm;
    const char* kernel;
    Kernel kind;
    int batch_index;
};

constexpr std::array<Spec, 13> specs{{
    {"offset_mod", "runtime_div", Kernel::OffsetRuntimeDiv, 0},
    {"offset_mod", "switch_div", Kernel::OffsetSwitchDiv, 0},
    {"dense_mod", "runtime_div", Kernel::DenseRuntimeDiv, 1},
    {"dense_mod", "switch_div", Kernel::DenseSwitchDiv, 1},
    {"clip_bias", "direct", Kernel::ClipBias, 2},
    {"mod4_bias", "direct", Kernel::Mod4Bias, 3},
    {"mod4_task_input", "direct", Kernel::Mod4TaskInput, 4},
    {"clip_linear_head", "three_pass", Kernel::ClipLinearHeadThreePass, 5},
    {"clip_linear_head", "single_pass", Kernel::ClipLinearHeadSinglePass, 5},
    {"mod4_linear_head", "three_pass", Kernel::Mod4LinearHeadThreePass, 6},
    {"mod4_linear_head", "single_pass", Kernel::Mod4LinearHeadSinglePass, 6},
    {"independent_clip", "direct", Kernel::IndependentClip, 7},
    {"independent_mod4_sign", "direct", Kernel::IndependentMod4Sign, 8},
}};

std::uint64_t execute(Kernel kind, const std::vector<SlotBundle>& models,
                      const std::vector<std::uint8_t>& bits, int len) {
    std::uint64_t checksum = 0;
    const std::uint8_t* word = bits.data();
    for (const auto& bundle : models) {
        switch (kind) {
            case Kernel::OffsetRuntimeDiv:
            case Kernel::DenseRuntimeDiv:
                for (const auto& slot : bundle)
                    checksum = 131 * checksum + std::uint64_t(run_runtime_mod(slot, word, len));
                break;
            case Kernel::OffsetSwitchDiv:
            case Kernel::DenseSwitchDiv:
                for (const auto& slot : bundle)
                    checksum = 131 * checksum + std::uint64_t(run_switch_mod(slot, word, len));
                break;
            case Kernel::ClipBias:
            case Kernel::IndependentClip:
                for (const auto& slot : bundle) {
                    auto [h0, _] = scan_clip(slot, word, len);
                    checksum = 131 * checksum + std::uint64_t(h0 >= 2);
                }
                break;
            case Kernel::Mod4Bias:
            case Kernel::Mod4TaskInput:
            case Kernel::IndependentMod4Sign:
                for (const auto& slot : bundle) {
                    auto [h0, _] = scan_mod4(slot, word, len);
                    checksum = 131 * checksum + std::uint64_t(h0 >= 2);
                }
                break;
            case Kernel::ClipLinearHeadThreePass:
                for (const auto& slot : bundle) {
                    auto [h0, h1] = scan_clip(slot, word, len);
                    int ans = slot.aux0 * (2 * h0 - 3) + slot.aux1 * (2 * h1 - 3) >= 0;
                    checksum = 131 * checksum + std::uint64_t(ans);
                }
                break;
            case Kernel::ClipLinearHeadSinglePass: {
                auto [h0, h1] = scan_clip(bundle[0], word, len);
                for (const auto& slot : bundle) {
                    int ans = slot.aux0 * (2 * h0 - 3) + slot.aux1 * (2 * h1 - 3) >= 0;
                    checksum = 131 * checksum + std::uint64_t(ans);
                }
                break;
            }
            case Kernel::Mod4LinearHeadThreePass:
                for (const auto& slot : bundle) {
                    auto [h0, h1] = scan_mod4(slot, word, len);
                    int ans = ((slot.aux0 * h0 + slot.aux1 * h1) & 3) >= 2;
                    checksum = 131 * checksum + std::uint64_t(ans);
                }
                break;
            case Kernel::Mod4LinearHeadSinglePass: {
                auto [h0, h1] = scan_mod4(bundle[0], word, len);
                for (const auto& slot : bundle) {
                    int ans = ((slot.aux0 * h0 + slot.aux1 * h1) & 3) >= 2;
                    checksum = 131 * checksum + std::uint64_t(ans);
                }
                break;
            }
        }
        word += len;
    }
    return checksum;
}

void run_trial(int index, int len, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<std::uint8_t> bits(size_t(n) * len);
    for (auto& b : bits) b = std::uint8_t(rng() & 1);

    std::array<std::vector<SlotBundle>, 9> batches;
    for (auto& b : batches) b.resize(n);

    auto w3 = [&] { return int(rng() & 7) - 4; };
    auto code4 = [&] { return int(rng() & 15); };
    auto sign1 = [&] { return (rng() & 1) ? 1 : -1; };
    auto u2 = [&] { return int(rng() & 3); };

    for (int m = 0; m < n; ++m) {
        int w00 = w3(), w01 = w3(), e00 = w3(), e01 = w3();
        int w10 = w3(), w11 = w3(), e10 = w3(), e11 = w3();
        int mw00 = w00 & 3, mw01 = w01 & 3, mw10 = w10 & 3, mw11 = w11 & 3;
        for (int j = 0; j < 3; ++j) {
            int c = code4();
            batches[0][m][j] = {w00, w01, e00, e01, w10, w11, e10, e11, 2 + c, 0};
            batches[1][m][j] = {w00, w01, e00, e01, w10, w11, e10, e11, dense_modulus(c), 0};

            int cb0 = (c & 3) - 2, cb1 = ((c >> 2) & 3) - 2;
            batches[2][m][j] = {w00, w01, e00 + cb0, e01 + cb0, w10, w11, e10 + cb1, e11 + cb1, 0, 0};

            int mb0 = c & 3, mb1 = (c >> 2) & 3;
            batches[3][m][j] = {mw00, mw01, (e00 + mb0) & 3, (e01 + mb0) & 3,
                                mw10, mw11, (e10 + mb1) & 3, (e11 + mb1) & 3, 0, 0};

            batches[4][m][j] = {mw00, mw01, u2(), u2(), mw10, mw11, u2(), u2(), 0, 0};
            batches[5][m][j] = {w00, w01, e00, e01, w10, w11, e10, e11, (c & 3) - 2, ((c >> 2) & 3) - 2};
            batches[6][m][j] = {mw00, mw01, e00 & 3, e01 & 3, mw10, mw11, e10 & 3, e11 & 3, c & 3, (c >> 2) & 3};

            int iw00 = sign1(), iw01 = sign1(), ie00 = u2(), ie01 = u2();
            int iw10 = sign1(), iw11 = sign1(), ie10 = u2(), ie11 = u2();
            batches[7][m][j] = {iw00, iw01, ie00, ie01, iw10, iw11, ie10, ie11, 0, 0};
            batches[8][m][j] = {iw00, iw01, ie00, ie01, iw10, iw11, ie10, ie11, 0, 0};
        }
    }

    std::array<int, specs.size()> order;
    for (size_t i = 0; i < specs.size(); ++i) order[i] = int(i);
    std::shuffle(order.begin(), order.end(), rng);

    std::array<std::uint64_t, specs.size()> sums{};
    std::array<std::int64_t, specs.size()> elapsed{};
    for (int k : order) {
        const auto& s = specs[k];
        const auto t0 = Clock::now();
        sums[k] = execute(s.kind, batches[s.batch_index], bits, len);
        elapsed[k] = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
    }

    if (sums[0] != sums[1] || sums[2] != sums[3] || sums[7] != sums[8] || sums[9] != sums[10])
        throw std::logic_error("Kernel equivalence checksum mismatch");

    if (index == 0) return;
    const std::int64_t slot_words = std::int64_t(n) * 3;
    const std::int64_t slot_bits = slot_words * len;
    int pos = 0;
    for (int k : order) {
        const auto& s = specs[k];
        std::cout << index << ',' << ++pos << ',' << seed << ',' << n << ',' << len << ','
                  << slot_words << ',' << slot_bits << ',' << s.arm << ',' << s.kernel << ','
                  << elapsed[k] << ',' << double(elapsed[k]) / slot_bits << ','
                  << double(elapsed[k]) / n << ',' << sums[k] << '\n';
    }
}

void self_test() {
    // Exhaustive single-step boundary verification across min/max preactivations (-28..21).
    const std::uint8_t seq[2] = {0, 1};
    for (int p : {2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22}) {
        for (int w = -4; w <= 3; ++w) {
            for (int e = -4; e <= 3; ++e) {
                TwoCell c{w, w, 3, e, -w, w, 3, -e, p, 0};
                if (run_runtime_mod(c, seq, 2) != run_switch_mod(c, seq, 2))
                    throw std::logic_error("Runtime/switch mod mismatch");
            }
        }
    }
    run_trial(0, 127, 64, 99);
}

}  // namespace

int main(int argc, char** argv) try {
    self_test();
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        std::cout << "ok\n";
        return 0;
    }
    auto option = [&](int pos, int fallback, int low, int high) {
        if (pos >= argc) return fallback;
        size_t end = 0;
        int v = std::stoi(argv[pos], &end);
        if (argv[pos][end] || v < low || v > high)
            throw std::invalid_argument("Invalid option");
        return v;
    };
    int rounds = option(1, 21, 1, 1000);
    int len = option(2, 1024, 1, 1048576);
    int n = option(3, 1024, 1, 65536);
    int seed = option(4, 42, 0, 1000000000);
    if (argc > 5 || std::int64_t(n) * len > (1 << 26))
        throw std::invalid_argument("Invalid batch");

    std::cout << std::setprecision(10)
              << "trial,order,seed,models,bits_per_word,slot_words,slot_bits,arm,kernel,"
                 "elapsed_ns,ns_per_slot_bit,ns_per_three_task_word,checksum\n";
    for (int i = 0; i <= rounds; ++i) run_trial(i, len, n, unsigned(seed + i));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
