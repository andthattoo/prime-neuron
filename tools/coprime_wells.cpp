// Experiment 7: Co-prime residue wells trained end-to-end with Adam + BPTT.
// Modes:
//   coprime_wells --self-test
//   coprime_wells run OUT_DIR [threads=6]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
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
constexpr double kPi = 3.14159265358979323846;
constexpr int kParamLimit = 999999;
constexpr int kVocab = 4;  // Suite A/B: 0=INC, 1=DEC, 2=NOOP, 3=RESET; Suite C: 4 S3 generators
static_assert(kParamLimit < 1000000, "Every model must stay below 1,000,000 stored parameters");

double sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    double z = std::exp(x);
    return z / (1.0 + z);
}

// Simulate IEEE bfloat16 state truncation (round-to-nearest-even on float32 top 16 bits).
double quantize_bf16(double val) {
    float f = static_cast<float>(val);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    bits &= 0xFFFF0000u;
    std::memcpy(&f, &bits, sizeof(float));
    return static_cast<double>(f);
}

enum class Arm {
    CoprimeWells,
    CompositeWells,
    ContinuousPhase,
    ComplexLRU,
    GRU,
    CoprimeWells2L,
    DihedralWells,
};

const char* arm_name(Arm a) {
    switch (a) {
        case Arm::CoprimeWells: return "coprime_wells";
        case Arm::CompositeWells: return "composite_wells";
        case Arm::ContinuousPhase: return "continuous_phase";
        case Arm::ComplexLRU: return "complex_lru";
        case Arm::GRU: return "gru";
        case Arm::CoprimeWells2L: return "coprime_wells_2L";
        case Arm::DihedralWells: return "dihedral_wells";
    }
    throw std::logic_error("Unknown arm");
}

enum class RolloutMode {
    CleanFP32,
    BF16State,
    Noise004,
    Noise008,
    Noise005,
    IntWells,
};

struct Sequence {
    std::vector<int> tokens;
    std::vector<int> labels;      // 0 or 1 per step
    std::vector<double> weights;  // per-step loss weight
};

// ---------------------------------------------------------------------------
// Differentiable Sequence Models (pure analytical BPTT, double precision)
// ---------------------------------------------------------------------------
struct Model {
    Arm arm;
    std::vector<int> moduli;  // {3,5,7,11} or {4,6,8,9} or {2,3}
    int feat_dim = 0;
    int mlp_hid = 0;
    std::vector<double> params;

    explicit Model(Arm a, unsigned seed = 42) : arm(a) {
        if (arm == Arm::CoprimeWells || arm == Arm::ContinuousPhase) {
            moduli = {3, 5, 7, 11};
            feat_dim = 22;  // (3-1)+(5-1)+(7-1)+(11-1)
            mlp_hid = 8;
            params.resize(48 + feat_dim * mlp_hid + mlp_hid + mlp_hid + 1, 0.0);
            if (params.size() != 241) throw std::logic_error("Expected 241 params");
        } else if (arm == Arm::CompositeWells) {
            moduli = {4, 6, 8, 9};
            feat_dim = 23;  // (4-1)+(6-1)+(8-1)+(9-1)
            mlp_hid = 8;
            params.resize(48 + feat_dim * mlp_hid + mlp_hid + mlp_hid + 1, 0.0);
            if (params.size() != 249) throw std::logic_error("Expected 249 params");
        } else if (arm == Arm::ComplexLRU) {
            feat_dim = 8;
            mlp_hid = 18;
            params.resize(64 + feat_dim * mlp_hid + mlp_hid + mlp_hid + 1, 0.0);
            if (params.size() != 245) throw std::logic_error("Expected 245 params");
        } else if (arm == Arm::GRU) {
            // D = 7, V = 4: 3 * (49 + 28 + 7) + 7 + 1 = 260
            params.resize(260, 0.0);
        } else if (arm == Arm::CoprimeWells2L) {
            moduli = {2, 3};
            feat_dim = 4;   // cos1, sin1, cos2, sin2
            mlp_hid = 13;
            params.resize(36 + feat_dim * mlp_hid + mlp_hid + mlp_hid + 1, 0.0);
            if (params.size() != 115) throw std::logic_error("Expected 115 params");
        } else if (arm == Arm::DihedralWells) {
            moduli = {3, 5, 7, 11};
            feat_dim = 22;
            mlp_hid = 8;
            params.resize(64 + feat_dim * mlp_hid + mlp_hid + mlp_hid + 1, 0.0);
            if (params.size() != 257) throw std::logic_error("Expected 257 params");
        }
        if (int(params.size()) > kParamLimit) throw std::logic_error("Parameter limit exceeded");
        init(seed);
    }

    void init(unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u_small(-0.25, 0.25);
        std::uniform_real_distribution<double> u_step(0.65, 1.35);
        std::uniform_real_distribution<double> u_sym(-0.90, 0.90);

        if (arm == Arm::CoprimeWells || arm == Arm::CompositeWells || arm == Arm::ContinuousPhase) {
            // Layout: [0..15] Delta_{m,v}, [16..31] gamma_{m,v}, [32..47] alpha_{m,v}, then MLP.
            for (int m = 0; m < 4; ++m) {
                for (int v = 0; v < kVocab; ++v) {
                    double sign = (rng() & 1) ? 1.0 : -1.0;
                    params[m * 4 + v] = sign * u_step(rng);
                    params[16 + m * 4 + v] = -4.0 + 0.2 * u_small(rng);
                    params[32 + m * 4 + v] = 0.1 * u_small(rng);
                }
            }
            init_mlp(48, rng);
        } else if (arm == Arm::ComplexLRU) {
            for (int m = 0; m < 4; ++m) {
                for (int v = 0; v < kVocab; ++v) {
                    params[m * 4 + v] = 3.0 + 0.2 * u_small(rng);  // r ~ 0.95
                    double sign = (rng() & 1) ? 1.0 : -1.0;
                    params[16 + m * 4 + v] = sign * u_step(rng);
                    params[32 + m * 4 + v] = u_small(rng);
                    params[48 + m * 4 + v] = u_small(rng);
                }
            }
            init_mlp(64, rng);
        } else if (arm == Arm::GRU) {
            double scale = 1.0 / std::sqrt(7.0);
            std::normal_distribution<double> nd(0.0, scale);
            for (double& p : params) p = nd(rng);
            for (int j = 0; j < 7; ++j) params[49 + 28 + j] = 1.5;
        } else if (arm == Arm::CoprimeWells2L) {
            // Layer 1 (p=2): [0..3] Delta1, [4..7] gamma1, [8..11] alpha1
            // Layer 2 (p=3): [12..19] Delta2(0,1), [20..27] gamma2(0,1), [28..35] alpha2(0,1)
            for (int v = 0; v < kVocab; ++v) {
                params[v] = ((rng() & 1) ? 1.0 : -1.0) * u_step(rng);
                params[4 + v] = -4.5 + 0.2 * u_small(rng);
                params[8 + v] = 0.1 * u_small(rng);

                params[12 + 2 * v] = u_sym(rng);
                params[12 + 2 * v + 1] = u_sym(rng);
                params[20 + 2 * v] = -4.5 + 0.2 * u_small(rng);
                params[20 + 2 * v + 1] = 0.1 * u_small(rng);
                params[28 + 2 * v] = 0.1 * u_small(rng);
                params[28 + 2 * v + 1] = 0.1 * u_small(rng);
            }
            init_mlp(36, rng);
        } else if (arm == Arm::DihedralWells) {
            // Layout: [0..15] Delta_{m,v}, [16..31] gamma_{m,v}, [32..47] alpha_{m,v},
            //         [48..63] eta_{m,v} (reflection rho = tanh(eta)), then MLP.
            std::uniform_real_distribution<double> u_dstep(-1.20, 1.20);
            std::uniform_real_distribution<double> u_eta(-1.50, 1.50);
            for (int m = 0; m < 4; ++m) {
                for (int v = 0; v < kVocab; ++v) {
                    params[m * 4 + v] = u_dstep(rng);
                    params[16 + m * 4 + v] = -4.0 + 0.2 * u_small(rng);
                    params[32 + m * 4 + v] = 0.1 * u_small(rng);
                    params[48 + m * 4 + v] = u_eta(rng);
                }
            }
            init_mlp(64, rng);
        }
    }

    void init_mlp(int offset, std::mt19937& rng) {
        std::normal_distribution<double> w1_dist(0.0, 1.0 / std::sqrt(double(feat_dim)));
        std::normal_distribution<double> w2_dist(0.0, 1.0 / std::sqrt(double(mlp_hid)));
        int idx = offset;
        for (int i = 0; i < mlp_hid * feat_dim; ++i) params[idx++] = w1_dist(rng);
        for (int i = 0; i < mlp_hid; ++i) params[idx++] = 0.0;
        for (int i = 0; i < mlp_hid; ++i) params[idx++] = w2_dist(rng);
        params[idx++] = 0.0;
    }

    double mlp_forward(int offset, const double* feat, double* hid_out) const {
        const double* w1 = &params[offset];
        const double* b1 = w1 + mlp_hid * feat_dim;
        const double* w2 = b1 + mlp_hid;
        double b2 = w2[mlp_hid];
        double logit = b2;
        for (int h = 0; h < mlp_hid; ++h) {
            double s = b1[h];
            const double* row = w1 + h * feat_dim;
            for (int f = 0; f < feat_dim; ++f) s += row[f] * feat[f];
            double th = std::tanh(s);
            hid_out[h] = th;
            logit += w2[h] * th;
        }
        return logit;
    }

    void mlp_backward(int offset, const double* feat, const double* hid_out,
                      double dlogit, double* dfeat, std::vector<double>& grad) const {
        const double* w1 = &params[offset];
        const double* b1 = w1 + mlp_hid * feat_dim;
        const double* w2 = b1 + mlp_hid;
        int idx_w1 = offset;
        int idx_b1 = idx_w1 + mlp_hid * feat_dim;
        int idx_w2 = idx_b1 + mlp_hid;
        int idx_b2 = idx_w2 + mlp_hid;

        grad[idx_b2] += dlogit;
        for (int f = 0; f < feat_dim; ++f) dfeat[f] = 0.0;
        for (int h = 0; h < mlp_hid; ++h) {
            grad[idx_w2 + h] += dlogit * hid_out[h];
            double ds = dlogit * w2[h] * (1.0 - hid_out[h] * hid_out[h]);
            grad[idx_b1 + h] += ds;
            const double* row = w1 + h * feat_dim;
            double* grow = &grad[idx_w1 + h * feat_dim];
            for (int f = 0; f < feat_dim; ++f) {
                grow[f] += ds * feat[f];
                dfeat[f] += ds * row[f];
            }
        }
    }

    // Forward + optional analytical backward pass on one sequence.
    double forward_backward(const Sequence& seq, double beta,
                            std::vector<double>* grad,
                            std::vector<int>* preds_out = nullptr,
                            RolloutMode mode = RolloutMode::CleanFP32,
                            std::mt19937* noise_rng = nullptr) const {
        const int T = int(seq.tokens.size());
        if (preds_out) preds_out->assign(T, 0);
        double eff_beta = (arm == Arm::ContinuousPhase) ? 0.0 : beta;
        double noise_std = 0.0;
        if (mode == RolloutMode::Noise004) noise_std = 0.04;
        if (mode == RolloutMode::Noise005) noise_std = 0.05;
        if (mode == RolloutMode::Noise008) noise_std = 0.08;
        std::normal_distribution<double> nd(0.0, noise_std);

        if (arm == Arm::CoprimeWells || arm == Arm::CompositeWells || arm == Arm::ContinuousPhase) {
            struct StepCache {
                double th_rot[4]{}, g[4]{}, ux[4]{}, uy[4]{}, th_raw[4]{}, th[4]{};
                double feat[24]{}, hid[8]{}, dlogit = 0.0;
            };
            std::vector<StepCache> cache(T);
            double cur_th[4] = {0.0, 0.0, 0.0, 0.0};
            int cur_well[4] = {0, 0, 0, 0};
            double loss = 0.0;

            for (int t = 0; t < T; ++t) {
                int v = seq.tokens[t];
                auto& sc = cache[t];
                int f_idx = 0;
                for (int m = 0; m < 4; ++m) {
                    int p = moduli[m];
                    double th_in = (mode == RolloutMode::IntWells)
                                       ? (2.0 * kPi * double(cur_well[m]) / double(p))
                                       : cur_th[m];
                    double delta = params[m * 4 + v];
                    double gamma = params[16 + m * 4 + v];
                    double alpha = params[32 + m * 4 + v];
                    double g = sigmoid(gamma);
                    double rot = th_in + (2.0 * kPi / double(p)) * delta;
                    double ux = (1.0 - g) * std::cos(rot) + g * std::cos(alpha);
                    double uy = (1.0 - g) * std::sin(rot) + g * std::sin(alpha);
                    double th_raw = std::atan2(uy, ux);
                    // Post-update well contraction rejects residual gate pull and incoming state noise.
                    double th_new = th_raw - (eff_beta / double(p)) * std::sin(double(p) * th_raw);

                    if (mode == RolloutMode::IntWells) {
                        long w = std::lround((double(p) / (2.0 * kPi)) * th_new);
                        int rem = int(w % p);
                        if (rem < 0) rem += p;
                        cur_well[m] = rem;
                        th_new = 2.0 * kPi * double(rem) / double(p);
                    } else {
                        if (noise_std > 0.0 && noise_rng) th_new += nd(*noise_rng);
                        if (mode == RolloutMode::BF16State) th_new = quantize_bf16(th_new);
                    }

                    sc.th_rot[m] = rot;
                    sc.g[m] = g;
                    sc.ux[m] = ux;
                    sc.uy[m] = uy;
                    sc.th_raw[m] = th_raw;
                    sc.th[m] = th_new;
                    cur_th[m] = th_new;

                    int h_lim = (p - 1) / 2;
                    for (int h = 1; h <= h_lim; ++h) {
                        sc.feat[f_idx++] = std::cos(double(h) * th_new);
                        sc.feat[f_idx++] = std::sin(double(h) * th_new);
                    }
                    if (p % 2 == 0) {
                        sc.feat[f_idx++] = std::cos(double(p / 2) * th_new);
                    }
                }
                double logit = mlp_forward(48, sc.feat, sc.hid);
                double prob = sigmoid(logit);
                if (preds_out) (*preds_out)[t] = int(logit >= 0.0);
                double w = seq.weights[t];
                if (w > 0.0) {
                    int y = seq.labels[t];
                    double p_clip = std::clamp(prob, 1e-12, 1.0 - 1e-12);
                    loss += w * (-(y ? std::log(p_clip) : std::log(1.0 - p_clip)));
                    sc.dlogit = w * (prob - double(y));
                }
            }

            if (grad) {
                double dth_next[4] = {0.0, 0.0, 0.0, 0.0};
                for (int t = T - 1; t >= 0; --t) {
                    const auto& sc = cache[t];
                    int v = seq.tokens[t];
                    double dfeat[24]{};
                    if (sc.dlogit != 0.0) {
                        mlp_backward(48, sc.feat, sc.hid, sc.dlogit, dfeat, *grad);
                    }
                    int f_idx = 0;
                    for (int m = 0; m < 4; ++m) {
                        int p = moduli[m];
                        double dth = dth_next[m];
                        int h_lim = (p - 1) / 2;
                        for (int h = 1; h <= h_lim; ++h) {
                            double dfc = dfeat[f_idx++];
                            double dfs = dfeat[f_idx++];
                            dth += dfc * (-double(h) * std::sin(double(h) * sc.th[m])) +
                                   dfs * (double(h) * std::cos(double(h) * sc.th[m]));
                        }
                        if (p % 2 == 0) {
                            double dfc = dfeat[f_idx++];
                            int hn = p / 2;
                            dth += dfc * (-double(hn) * std::sin(double(hn) * sc.th[m]));
                        }

                        double dth_raw = dth * (1.0 - eff_beta * std::cos(double(p) * sc.th_raw[m]));
                        double r2 = sc.ux[m] * sc.ux[m] + sc.uy[m] * sc.uy[m];
                        double dux = 0.0, duy = 0.0;
                        if (r2 > 1e-12) {
                            dux = dth_raw * (-sc.uy[m] / r2);
                            duy = dth_raw * (sc.ux[m] / r2);
                        }
                        double cr = std::cos(sc.th_rot[m]), sr = std::sin(sc.th_rot[m]);
                        double alpha = params[32 + m * 4 + v];
                        double ca = std::cos(alpha), sa = std::sin(alpha);
                        double g = sc.g[m];

                        double dg = dux * (ca - cr) + duy * (sa - sr);
                        (*grad)[16 + m * 4 + v] += dg * g * (1.0 - g);
                        (*grad)[32 + m * 4 + v] += g * (-sa * dux + ca * duy);

                        double drot = (1.0 - g) * (-sr * dux + cr * duy);
                        (*grad)[m * 4 + v] += drot * (2.0 * kPi / double(p));
                        dth_next[m] = drot;
                    }
                }
            }
            return loss;
        }

        if (arm == Arm::DihedralWells) {
            struct StepCacheD {
                double cin[4]{}, sin_in[4]{}, rho[4]{}, ca[4]{}, sa[4]{}, g[4]{};
                double ux[4]{}, uy[4]{}, th_raw[4]{}, th[4]{};
                double feat[22]{}, hid[8]{}, dlogit = 0.0;
            };
            std::vector<StepCacheD> cache(T);
            double cur_th[4] = {0.0, 0.0, 0.0, 0.0};
            int cur_well[4] = {0, 0, 0, 0};
            double loss = 0.0;

            for (int t = 0; t < T; ++t) {
                int v = seq.tokens[t];
                auto& sc = cache[t];
                int f_idx = 0;
                for (int m = 0; m < 4; ++m) {
                    int p = moduli[m];
                    double th_in = (mode == RolloutMode::IntWells)
                                       ? (2.0 * kPi * double(cur_well[m]) / double(p))
                                       : cur_th[m];
                    double cin = std::cos(th_in);
                    double sin_in = std::sin(th_in);
                    double rho = std::tanh(params[48 + m * 4 + v]);
                    double ang = (2.0 * kPi / double(p)) * params[m * 4 + v];
                    double ca = std::cos(ang), sa = std::sin(ang);
                    double rx = cin, ry = rho * sin_in;
                    double rot_x = ca * rx - sa * ry;
                    double rot_y = sa * rx + ca * ry;

                    double g = sigmoid(params[16 + m * 4 + v]);
                    double alpha = params[32 + m * 4 + v];
                    double ux = (1.0 - g) * rot_x + g * std::cos(alpha);
                    double uy = (1.0 - g) * rot_y + g * std::sin(alpha);
                    double th_raw = std::atan2(uy, ux);
                    double th_new = th_raw - (eff_beta / double(p)) * std::sin(double(p) * th_raw);

                    if (mode == RolloutMode::IntWells) {
                        long w = std::lround((double(p) / (2.0 * kPi)) * th_new);
                        cur_well[m] = int((w % p + p) % p);
                        th_new = 2.0 * kPi * double(cur_well[m]) / double(p);
                    } else {
                        if (noise_std > 0.0 && noise_rng) th_new += nd(*noise_rng);
                        if (mode == RolloutMode::BF16State) th_new = quantize_bf16(th_new);
                    }

                    sc.cin[m] = cin;
                    sc.sin_in[m] = sin_in;
                    sc.rho[m] = rho;
                    sc.ca[m] = ca;
                    sc.sa[m] = sa;
                    sc.g[m] = g;
                    sc.ux[m] = ux;
                    sc.uy[m] = uy;
                    sc.th_raw[m] = th_raw;
                    sc.th[m] = th_new;
                    cur_th[m] = th_new;

                    for (int h = 1; h <= (p - 1) / 2; ++h) {
                        sc.feat[f_idx++] = std::cos(double(h) * th_new);
                        sc.feat[f_idx++] = std::sin(double(h) * th_new);
                    }
                }
                double logit = mlp_forward(64, sc.feat, sc.hid);
                double prob = sigmoid(logit);
                if (preds_out) (*preds_out)[t] = int(logit >= 0.0);
                double w = seq.weights[t];
                if (w > 0.0) {
                    int y = seq.labels[t];
                    double p_clip = std::clamp(prob, 1e-12, 1.0 - 1e-12);
                    loss += w * (-(y ? std::log(p_clip) : std::log(1.0 - p_clip)));
                    sc.dlogit = w * (prob - double(y));
                }
            }

            if (grad) {
                double dth_next[4] = {0.0, 0.0, 0.0, 0.0};
                for (int t = T - 1; t >= 0; --t) {
                    const auto& sc = cache[t];
                    int v = seq.tokens[t];
                    double dfeat[22]{};
                    if (sc.dlogit != 0.0) {
                        mlp_backward(64, sc.feat, sc.hid, sc.dlogit, dfeat, *grad);
                    }
                    int f_idx = 0;
                    for (int m = 0; m < 4; ++m) {
                        int p = moduli[m];
                        double dth = dth_next[m];
                        for (int h = 1; h <= (p - 1) / 2; ++h) {
                            double dfc = dfeat[f_idx++];
                            double dfs = dfeat[f_idx++];
                            dth += dfc * (-double(h) * std::sin(double(h) * sc.th[m])) +
                                   dfs * (double(h) * std::cos(double(h) * sc.th[m]));
                        }
                        double dth_raw = dth * (1.0 - eff_beta * std::cos(double(p) * sc.th_raw[m]));
                        double r2 = sc.ux[m] * sc.ux[m] + sc.uy[m] * sc.uy[m];
                        double dux = (r2 > 1e-12) ? dth_raw * (-sc.uy[m] / r2) : 0.0;
                        double duy = (r2 > 1e-12) ? dth_raw * (sc.ux[m] / r2) : 0.0;

                        double rx = sc.cin[m], ry = sc.rho[m] * sc.sin_in[m];
                        double rot_x = sc.ca[m] * rx - sc.sa[m] * ry;
                        double rot_y = sc.sa[m] * rx + sc.ca[m] * ry;
                        double alpha = params[32 + m * 4 + v];
                        double calp = std::cos(alpha), salp = std::sin(alpha);
                        double g = sc.g[m];

                        double dg = dux * (calp - rot_x) + duy * (salp - rot_y);
                        (*grad)[16 + m * 4 + v] += dg * g * (1.0 - g);
                        (*grad)[32 + m * 4 + v] += g * (-salp * dux + calp * duy);

                        double drot_x = (1.0 - g) * dux;
                        double drot_y = (1.0 - g) * duy;
                        double dang = drot_x * (-sc.sa[m] * rx - sc.ca[m] * ry) +
                                      drot_y * (sc.ca[m] * rx - sc.sa[m] * ry);
                        (*grad)[m * 4 + v] += dang * (2.0 * kPi / double(p));

                        double drx = drot_x * sc.ca[m] + drot_y * sc.sa[m];
                        double dry = drot_x * (-sc.sa[m]) + drot_y * sc.ca[m];
                        (*grad)[48 + m * 4 + v] += dry * sc.sin_in[m] * (1.0 - sc.rho[m] * sc.rho[m]);
                        dth_next[m] = drx * (-sc.sin_in[m]) + dry * sc.rho[m] * sc.cin[m];
                    }
                }
            }
            return loss;
        }

        if (arm == Arm::ComplexLRU) {
            struct StepCache {
                double z_prev_re[4]{}, z_prev_im[4]{}, r[4]{}, c[4]{}, s[4]{};
                double feat[8]{}, hid[18]{}, dlogit = 0.0;
            };
            std::vector<StepCache> cache(T);
            double zre[4]{}, zim[4]{};
            double loss = 0.0;

            for (int t = 0; t < T; ++t) {
                int v = seq.tokens[t];
                auto& sc = cache[t];
                for (int m = 0; m < 4; ++m) {
                    sc.z_prev_re[m] = zre[m];
                    sc.z_prev_im[m] = zim[m];
                    double r = sigmoid(params[m * 4 + v]);
                    double om = params[16 + m * 4 + v];
                    double c = std::cos(om), s = std::sin(om);
                    double bre = params[32 + m * 4 + v];
                    double bim = params[48 + m * 4 + v];
                    double nre = r * (c * zre[m] - s * zim[m]) + bre;
                    double nim = r * (s * zre[m] + c * zim[m]) + bim;
                    if (noise_std > 0.0 && noise_rng) {
                        nre += nd(*noise_rng);
                        nim += nd(*noise_rng);
                    }
                    if (mode == RolloutMode::BF16State) {
                        nre = quantize_bf16(nre);
                        nim = quantize_bf16(nim);
                    }
                    sc.r[m] = r;
                    sc.c[m] = c;
                    sc.s[m] = s;
                    zre[m] = nre;
                    zim[m] = nim;
                    sc.feat[2 * m] = nre;
                    sc.feat[2 * m + 1] = nim;
                }
                double logit = mlp_forward(64, sc.feat, sc.hid);
                double prob = sigmoid(logit);
                if (preds_out) (*preds_out)[t] = int(logit >= 0.0);
                double w = seq.weights[t];
                if (w > 0.0) {
                    int y = seq.labels[t];
                    double p_clip = std::clamp(prob, 1e-12, 1.0 - 1e-12);
                    loss += w * (-(y ? std::log(p_clip) : std::log(1.0 - p_clip)));
                    sc.dlogit = w * (prob - double(y));
                }
            }

            if (grad) {
                double dzre[4]{}, dzim[4]{};
                for (int t = T - 1; t >= 0; --t) {
                    const auto& sc = cache[t];
                    int v = seq.tokens[t];
                    double dfeat[8]{};
                    if (sc.dlogit != 0.0) {
                        mlp_backward(64, sc.feat, sc.hid, sc.dlogit, dfeat, *grad);
                    }
                    for (int m = 0; m < 4; ++m) {
                        double gre = dzre[m] + dfeat[2 * m];
                        double gim = dzim[m] + dfeat[2 * m + 1];
                        (*grad)[32 + m * 4 + v] += gre;
                        (*grad)[48 + m * 4 + v] += gim;

                        double pre = sc.z_prev_re[m], pim = sc.z_prev_im[m];
                        double c = sc.c[m], s = sc.s[m], r = sc.r[m];
                        double rot_re = c * pre - s * pim;
                        double rot_im = s * pre + c * pim;

                        double dr = gre * rot_re + gim * rot_im;
                        (*grad)[m * 4 + v] += dr * r * (1.0 - r);

                        double dom = r * (gre * (-s * pre - c * pim) + gim * (c * pre - s * pim));
                        (*grad)[16 + m * 4 + v] += dom;

                        dzre[m] = r * (c * gre + s * gim);
                        dzim[m] = r * (-s * gre + c * gim);
                    }
                }
            }
            return loss;
        }

        if (arm == Arm::GRU) {
            constexpr int D = 7;
            struct StepCache {
                double h_prev[D]{}, z[D]{}, r[D]{}, n[D]{}, h[D]{}, dlogit = 0.0;
            };
            std::vector<StepCache> cache(T);
            double h[D]{};
            double loss = 0.0;

            for (int t = 0; t < T; ++t) {
                int v = seq.tokens[t];
                auto& sc = cache[t];
                std::copy_n(h, D, sc.h_prev);

                for (int i = 0; i < D; ++i) {
                    double az = params[49 + 28 + i] + params[49 + i * 4 + v];
                    double ar = params[84 + 49 + 28 + i] + params[84 + 49 + i * 4 + v];
                    for (int j = 0; j < D; ++j) {
                        az += params[i * D + j] * sc.h_prev[j];
                        ar += params[84 + i * D + j] * sc.h_prev[j];
                    }
                    sc.z[i] = sigmoid(az);
                    sc.r[i] = sigmoid(ar);
                }
                for (int i = 0; i < D; ++i) {
                    double an = params[168 + 49 + 28 + i] + params[168 + 49 + i * 4 + v];
                    for (int j = 0; j < D; ++j) {
                        an += params[168 + i * D + j] * (sc.r[j] * sc.h_prev[j]);
                    }
                    sc.n[i] = std::tanh(an);
                    double nh = (1.0 - sc.z[i]) * sc.n[i] + sc.z[i] * sc.h_prev[i];
                    if (noise_std > 0.0 && noise_rng) nh += nd(*noise_rng);
                    if (mode == RolloutMode::BF16State) nh = quantize_bf16(nh);
                    sc.h[i] = nh;
                    h[i] = nh;
                }
                double logit = params[252 + D];
                for (int i = 0; i < D; ++i) logit += params[252 + i] * h[i];
                double prob = sigmoid(logit);
                if (preds_out) (*preds_out)[t] = int(logit >= 0.0);
                double w = seq.weights[t];
                if (w > 0.0) {
                    int y = seq.labels[t];
                    double p_clip = std::clamp(prob, 1e-12, 1.0 - 1e-12);
                    loss += w * (-(y ? std::log(p_clip) : std::log(1.0 - p_clip)));
                    sc.dlogit = w * (prob - double(y));
                }
            }

            if (grad) {
                double dh_next[D]{};
                for (int t = T - 1; t >= 0; --t) {
                    const auto& sc = cache[t];
                    int v = seq.tokens[t];
                    double dh[D]{};
                    for (int i = 0; i < D; ++i) dh[i] = dh_next[i];
                    if (sc.dlogit != 0.0) {
                        (*grad)[252 + D] += sc.dlogit;
                        for (int i = 0; i < D; ++i) {
                            (*grad)[252 + i] += sc.dlogit * sc.h[i];
                            dh[i] += sc.dlogit * params[252 + i];
                        }
                    }
                    double dh_prev[D]{};
                    double dr_total[D]{};
                    for (int i = 0; i < D; ++i) {
                        dh_prev[i] += dh[i] * sc.z[i];
                        double dz = dh[i] * (sc.h_prev[i] - sc.n[i]);
                        double dn = dh[i] * (1.0 - sc.z[i]);
                        double dan = dn * (1.0 - sc.n[i] * sc.n[i]);
                        (*grad)[168 + 49 + 28 + i] += dan;
                        (*grad)[168 + 49 + i * 4 + v] += dan;
                        for (int j = 0; j < D; ++j) {
                            (*grad)[168 + i * D + j] += dan * (sc.r[j] * sc.h_prev[j]);
                            double d_rh = dan * params[168 + i * D + j];
                            dh_prev[j] += d_rh * sc.r[j];
                            dr_total[j] += d_rh * sc.h_prev[j];
                        }

                        double daz = dz * sc.z[i] * (1.0 - sc.z[i]);
                        (*grad)[49 + 28 + i] += daz;
                        (*grad)[49 + i * 4 + v] += daz;
                        for (int j = 0; j < D; ++j) {
                            (*grad)[i * D + j] += daz * sc.h_prev[j];
                            dh_prev[j] += daz * params[i * D + j];
                        }
                    }
                    for (int i = 0; i < D; ++i) {
                        double dar = dr_total[i] * sc.r[i] * (1.0 - sc.r[i]);
                        (*grad)[84 + 49 + 28 + i] += dar;
                        (*grad)[84 + 49 + i * 4 + v] += dar;
                        for (int j = 0; j < D; ++j) {
                            (*grad)[84 + i * D + j] += dar * sc.h_prev[j];
                            dh_prev[j] += dar * params[84 + i * D + j];
                        }
                    }
                    std::copy_n(dh_prev, D, dh_next);
                }
            }
            return loss;
        }

        // Arm::CoprimeWells2L (Layer 1: p1=2 -> Layer 2: p2=3, post-update well contraction)
        struct StepCache2L {
            double th1_rot = 0, g1 = 0, ux1 = 0, uy1 = 0, th1_raw = 0, th1 = 0, f1 = 0;
            double th2_rot = 0, g2 = 0, alpha2 = 0, ux2 = 0, uy2 = 0, th2_raw = 0, th2 = 0;
            double feat[4]{}, hid[13]{}, dlogit = 0;
        };
        std::vector<StepCache2L> cache(T);
        double th1 = 0.0, th2 = 0.0;
        int w1 = 0, w2 = 0;
        double loss = 0.0;

        for (int t = 0; t < T; ++t) {
            int v = seq.tokens[t];
            auto& sc = cache[t];
            // Layer 1 (p = 2)
            double t1_in = (mode == RolloutMode::IntWells) ? (kPi * double(w1)) : th1;
            double d1 = params[v], gam1 = params[4 + v], alp1 = params[8 + v];
            double g1 = sigmoid(gam1);
            double rot1 = t1_in + kPi * d1;
            double ux1 = (1.0 - g1) * std::cos(rot1) + g1 * std::cos(alp1);
            double uy1 = (1.0 - g1) * std::sin(rot1) + g1 * std::sin(alp1);
            double t1_raw = std::atan2(uy1, ux1);
            double t1_new = t1_raw - (eff_beta / 2.0) * std::sin(2.0 * t1_raw);
            if (mode == RolloutMode::IntWells) {
                long q1 = std::lround(t1_new / kPi);
                w1 = int((q1 % 2 + 2) % 2);
                t1_new = kPi * double(w1);
            } else if (noise_std > 0.0 && noise_rng) {
                t1_new += nd(*noise_rng);
            }
            double f1 = std::cos(t1_new);
            sc.th1_rot = rot1; sc.g1 = g1; sc.ux1 = ux1; sc.uy1 = uy1;
            sc.th1_raw = t1_raw; sc.th1 = t1_new; sc.f1 = f1;
            th1 = t1_new;

            // Layer 2 (p = 3) conditioned on (v, f1)
            double t2_in = (mode == RolloutMode::IntWells) ? (2.0 * kPi * double(w2) / 3.0) : th2;
            double d2 = params[12 + 2 * v] + params[12 + 2 * v + 1] * f1;
            double gam2 = params[20 + 2 * v] + params[20 + 2 * v + 1] * f1;
            double alp2 = params[28 + 2 * v] + params[28 + 2 * v + 1] * f1;
            double g2 = sigmoid(gam2);
            double rot2 = t2_in + (2.0 * kPi / 3.0) * d2;
            double ux2 = (1.0 - g2) * std::cos(rot2) + g2 * std::cos(alp2);
            double uy2 = (1.0 - g2) * std::sin(rot2) + g2 * std::sin(alp2);
            double t2_raw = std::atan2(uy2, ux2);
            double t2_new = t2_raw - (eff_beta / 3.0) * std::sin(3.0 * t2_raw);
            if (mode == RolloutMode::IntWells) {
                long q2 = std::lround((3.0 / (2.0 * kPi)) * t2_new);
                w2 = int((q2 % 3 + 3) % 3);
                t2_new = 2.0 * kPi * double(w2) / 3.0;
            } else if (noise_std > 0.0 && noise_rng) {
                t2_new += nd(*noise_rng);
            }
            sc.th2_rot = rot2; sc.g2 = g2; sc.alpha2 = alp2;
            sc.ux2 = ux2; sc.uy2 = uy2; sc.th2_raw = t2_raw; sc.th2 = t2_new;
            th2 = t2_new;

            sc.feat[0] = f1;
            sc.feat[1] = std::sin(t1_new);
            sc.feat[2] = std::cos(t2_new);
            sc.feat[3] = std::sin(t2_new);

            double logit = mlp_forward(36, sc.feat, sc.hid);
            double prob = sigmoid(logit);
            if (preds_out) (*preds_out)[t] = int(logit >= 0.0);
            double w = seq.weights[t];
            if (w > 0.0) {
                int y = seq.labels[t];
                double p_clip = std::clamp(prob, 1e-12, 1.0 - 1e-12);
                loss += w * (-(y ? std::log(p_clip) : std::log(1.0 - p_clip)));
                sc.dlogit = w * (prob - double(y));
            }
        }

        if (grad) {
            double dth1_next = 0.0, dth2_next = 0.0;
            for (int t = T - 1; t >= 0; --t) {
                const auto& sc = cache[t];
                int v = seq.tokens[t];
                double dfeat[4]{};
                if (sc.dlogit != 0.0) {
                    mlp_backward(36, sc.feat, sc.hid, sc.dlogit, dfeat, *grad);
                }
                // Layer 2 backward
                double dth2 = dth2_next + dfeat[2] * (-std::sin(sc.th2)) + dfeat[3] * std::cos(sc.th2);
                double dth2_raw = dth2 * (1.0 - eff_beta * std::cos(3.0 * sc.th2_raw));
                double r2_2 = sc.ux2 * sc.ux2 + sc.uy2 * sc.uy2;
                double dux2 = r2_2 > 1e-12 ? dth2_raw * (-sc.uy2 / r2_2) : 0.0;
                double duy2 = r2_2 > 1e-12 ? dth2_raw * (sc.ux2 / r2_2) : 0.0;
                double cr2 = std::cos(sc.th2_rot), sr2 = std::sin(sc.th2_rot);
                double ca2 = std::cos(sc.alpha2), sa2 = std::sin(sc.alpha2);
                double dg2 = dux2 * (ca2 - cr2) + duy2 * (sa2 - sr2);
                double dgam2 = dg2 * sc.g2 * (1.0 - sc.g2);
                double dalp2 = sc.g2 * (-sa2 * dux2 + ca2 * duy2);
                double drot2 = (1.0 - sc.g2) * (-sr2 * dux2 + cr2 * duy2);
                double dd2 = drot2 * (2.0 * kPi / 3.0);

                (*grad)[12 + 2 * v] += dd2;
                (*grad)[12 + 2 * v + 1] += dd2 * sc.f1;
                (*grad)[20 + 2 * v] += dgam2;
                (*grad)[20 + 2 * v + 1] += dgam2 * sc.f1;
                (*grad)[28 + 2 * v] += dalp2;
                (*grad)[28 + 2 * v + 1] += dalp2 * sc.f1;
                dth2_next = drot2;

                double df1 = dfeat[0] + dd2 * params[12 + 2 * v + 1] +
                             dgam2 * params[20 + 2 * v + 1] + dalp2 * params[28 + 2 * v + 1];

                // Layer 1 backward
                double dth1 = dth1_next + df1 * (-std::sin(sc.th1)) + dfeat[1] * std::cos(sc.th1);
                double dth1_raw = dth1 * (1.0 - eff_beta * std::cos(2.0 * sc.th1_raw));
                double r2_1 = sc.ux1 * sc.ux1 + sc.uy1 * sc.uy1;
                double dux1 = r2_1 > 1e-12 ? dth1_raw * (-sc.uy1 / r2_1) : 0.0;
                double duy1 = r2_1 > 1e-12 ? dth1_raw * (sc.ux1 / r2_1) : 0.0;
                double cr1 = std::cos(sc.th1_rot), sr1 = std::sin(sc.th1_rot);
                double alp1 = params[8 + v];
                double ca1 = std::cos(alp1), sa1 = std::sin(alp1);
                double dg1 = dux1 * (ca1 - cr1) + duy1 * (sa1 - sr1);
                (*grad)[4 + v] += dg1 * sc.g1 * (1.0 - sc.g1);
                (*grad)[8 + v] += sc.g1 * (-sa1 * dux1 + ca1 * duy1);
                double drot1 = (1.0 - sc.g1) * (-sr1 * dux1 + cr1 * duy1);
                (*grad)[v] += drot1 * kPi;
                dth1_next = drot1;
            }
        }
        return loss;
    }
};

void balance_weights(Sequence& s) {
    int n1 = 0, n0 = 0;
    for (int y : s.labels) {
        if (y) ++n1;
        else ++n0;
    }
    s.weights.resize(s.labels.size());
    if (n1 > 0 && n0 > 0) {
        double w1 = 0.5 / double(n1), w0 = 0.5 / double(n0);
        for (size_t i = 0; i < s.labels.size(); ++i) s.weights[i] = s.labels[i] ? w1 : w0;
    } else {
        double w = 1.0 / double(std::max<size_t>(1, s.labels.size()));
        std::fill(s.weights.begin(), s.weights.end(), w);
    }
}

// ---------------------------------------------------------------------------
// Task Generators: Counter Return-to-Zero (|C_t| <= 120 during training)
// ---------------------------------------------------------------------------
Sequence make_counter_train_seq(std::mt19937& rng, int max_depth) {
    Sequence seq;
    int kind = int(rng() % 4);
    int c = 0;
    auto push = [&](int tok) {
        if (tok == 0) ++c;
        else if (tok == 1) --c;
        else if (tok == 3) c = 0;
        seq.tokens.push_back(tok);
        seq.labels.push_back(int(c == 0));
    };

    if (kind == 0) {
        int L = 12 + int(rng() % 29);
        for (int t = 0; t < L; ++t) {
            unsigned r = rng() % 100;
            int tok = 2;
            if (r < 35 && c < max_depth) tok = 0;
            else if (r < 70 && c > -max_depth) tok = 1;
            else if (r < 85) tok = 3;
            push(tok);
        }
    } else if (kind == 1 || kind == 2) {
        int d = 1 + int(rng() % std::max(1, max_depth));
        int dir = (rng() & 1) ? 0 : 1;
        int rev = 1 - dir;
        if ((rng() % 3) == 0) push(3);
        for (int i = 0; i < d && int(seq.tokens.size()) < 240; ++i) {
            push(dir);
            if ((rng() % 10) == 0 && int(seq.tokens.size()) < 240) push(2);
        }
        int plat = 2 + int(rng() % 4);
        for (int i = 0; i < plat && int(seq.tokens.size()) < 246; ++i) push(2);
        if ((rng() % 4) == 0) {
            push(3);
            push(2);
        } else {
            for (int i = 0; i < d && int(seq.tokens.size()) < 255; ++i) push(rev);
            if (int(seq.tokens.size()) < 256) push(2);
        }
    } else {
        int episodes = 2 + int(rng() % 2);
        for (int ep = 0; ep < episodes && int(seq.tokens.size()) < 230; ++ep) {
            int d = 1 + int(rng() % std::max(1, std::min(max_depth, 90)));
            int dir = (rng() & 1) ? 0 : 1;
            for (int i = 0; i < d && int(seq.tokens.size()) < 248; ++i) push(dir);
            if ((rng() & 1) && int(seq.tokens.size()) + d < 254) {
                for (int i = 0; i < d; ++i) push(1 - dir);
            } else if (int(seq.tokens.size()) < 254) {
                push(3);
                push(0);
                push(1);
            }
        }
    }
    if (seq.tokens.size() > 256) {
        seq.tokens.resize(256);
        seq.labels.resize(256);
    }
    for (int tok_idx = 0, cur = 0; tok_idx < int(seq.tokens.size()); ++tok_idx) {
        int tk = seq.tokens[tok_idx];
        cur = (tk == 3) ? 0 : (cur + (tk == 0 ? 1 : (tk == 1 ? -1 : 0)));
        if (std::abs(cur) > 120) throw std::logic_error("Training excursion exceeded 120");
    }
    balance_weights(seq);
    return seq;
}

void train_counter_model(Model& model, unsigned data_seed) {
    constexpr int steps = 3600;
    constexpr int batch_size = 24;
    constexpr double base_lr = 0.015;

    std::mt19937 rng(data_seed);
    std::vector<double> m1(model.params.size(), 0.0), m2(model.params.size(), 0.0);
    std::vector<double> grad(model.params.size(), 0.0);

    for (int step = 1; step <= steps; ++step) {
        double frac = double(step - 1) / double(steps - 1);
        int max_d = 12;
        if (frac >= 0.18 && frac < 0.48) {
            max_d = 12 + int(std::lround(((frac - 0.18) / 0.30) * 108.0));
        } else if (frac >= 0.48) {
            max_d = 120;
        }
        double beta = 0.0;
        if (frac >= 0.35) {
            beta = 0.95 * ((frac - 0.35) / 0.65);
        }

        std::fill(grad.begin(), grad.end(), 0.0);
        for (int b = 0; b < batch_size; ++b) {
            Sequence seq = make_counter_train_seq(rng, max_d);
            model.forward_backward(seq, beta, &grad);
        }
        for (double& g : grad) g /= double(batch_size);

        double gnorm2 = 0.0;
        for (double g : grad) gnorm2 += g * g;
        double clip = (gnorm2 > 4.0) ? (2.0 / std::sqrt(gnorm2)) : 1.0;

        double lr = base_lr * (0.04 + 0.96 * 0.5 * (1.0 + std::cos(kPi * frac)));
        double bc1 = 1.0 - std::pow(0.9, double(step));
        double bc2 = 1.0 - std::pow(0.999, double(step));

        for (size_t i = 0; i < model.params.size(); ++i) {
            double g = grad[i] * clip;
            m1[i] = 0.9 * m1[i] + 0.1 * g;
            m2[i] = 0.999 * m2[i] + 0.001 * g * g;
            double mh = m1[i] / bc1;
            double vh = m2[i] / bc2;
            model.params[i] -= lr * mh / (std::sqrt(vh) + 1e-8);
        }
    }
}

double eval_horizon_depth(const Model& model, int depth, RolloutMode mode) {
    int correct_pos = 0, total_pos = 0;
    int correct_neg = 0, total_neg = 0;
    for (int dir : {0, 1}) {
        int rev = 1 - dir;
        for (int jitter = 0; jitter < 5; ++jitter) {
            Sequence neg;
            for (int i = 0; i < depth; ++i) {
                neg.tokens.push_back(dir);
                neg.labels.push_back(0);
                if (jitter > 0 && (i % (jitter + 3)) == 0) {
                    neg.tokens.push_back(2);
                    neg.labels.push_back(0);
                }
            }
            for (int k = 0; k < 3; ++k) {
                neg.tokens.push_back(2);
                neg.labels.push_back(0);
            }
            neg.weights.assign(neg.tokens.size(), 0.0);
            std::vector<int> preds;
            model.forward_backward(neg, 0.95, nullptr, &preds, mode);
            for (int k = 1; k <= 3; ++k) {
                ++total_neg;
                if (preds[preds.size() - k] == 0) ++correct_neg;
            }

            Sequence pos;
            for (int i = 0; i < depth; ++i) {
                pos.tokens.push_back(dir);
                pos.labels.push_back(0);
            }
            if (jitter > 0) {
                for (int k = 0; k < jitter; ++k) {
                    pos.tokens.push_back(2);
                    pos.labels.push_back(0);
                }
            }
            for (int i = 0; i < depth; ++i) {
                pos.tokens.push_back(rev);
                pos.labels.push_back(int(i == depth - 1));
            }
            pos.tokens.push_back(2);
            pos.labels.push_back(1);
            pos.weights.assign(pos.tokens.size(), 0.0);
            model.forward_backward(pos, 0.95, nullptr, &preds, mode);
            for (int k = 1; k <= 2; ++k) {
                ++total_pos;
                if (preds[preds.size() - k] == 1) ++correct_pos;
            }
        }
    }
    return 0.5 * (double(correct_pos) / total_pos + double(correct_neg) / total_neg);
}

double eval_long_rollout(const Model& model, int length, RolloutMode mode, unsigned eval_seed) {
    std::mt19937 rng(eval_seed);
    std::mt19937 nrng(eval_seed + 77777);
    int correct_pos = 0, total_pos = 0;
    int correct_neg = 0, total_neg = 0;

    for (int trial = 0; trial < 20; ++trial) {
        Sequence seq;
        seq.tokens.reserve(length);
        seq.labels.reserve(length);
        int c = 0;
        while (int(seq.tokens.size()) < length) {
            unsigned r = rng() % 100;
            if (r < 12 && c != 0) {
                int step_tok = (c > 0) ? 1 : 0;
                int steps_back = std::min(std::abs(c), length - int(seq.tokens.size()));
                for (int i = 0; i < steps_back; ++i) {
                    c += (step_tok == 0 ? 1 : -1);
                    seq.tokens.push_back(step_tok);
                    seq.labels.push_back(int(c == 0));
                }
            } else if (r < 15) {
                c = 0;
                seq.tokens.push_back(3);
                seq.labels.push_back(1);
            } else if (r < 50 && c < 350) {
                ++c;
                seq.tokens.push_back(0);
                seq.labels.push_back(int(c == 0));
            } else if (r < 85 && c > -350) {
                --c;
                seq.tokens.push_back(1);
                seq.labels.push_back(int(c == 0));
            } else {
                seq.tokens.push_back(2);
                seq.labels.push_back(int(c == 0));
            }
        }
        seq.weights.assign(length, 0.0);
        std::vector<int> preds;
        model.forward_backward(seq, 0.95, nullptr, &preds, mode, &nrng);
        for (int t = length / 2; t < length; ++t) {
            if (seq.labels[t] == 1) {
                ++total_pos;
                if (preds[t] == 1) ++correct_pos;
            } else {
                ++total_neg;
                if (preds[t] == 0) ++correct_neg;
            }
        }
    }
    return 0.5 * (double(correct_pos) / std::max(1, total_pos) +
                  double(correct_neg) / std::max(1, total_neg));
}

// ---------------------------------------------------------------------------
// Suite C: Non-Abelian S_3 Permutation Tracking (L_train <= 32 -> L_test = 2000)
// ---------------------------------------------------------------------------
void apply_s3(std::array<int, 3>& perm, int tok) {
    if (tok == 1) std::swap(perm[0], perm[1]);
    else if (tok == 2) std::swap(perm[1], perm[2]);
    else if (tok == 3) perm = {perm[1], perm[2], perm[0]};
}

Sequence make_s3_seq(std::mt19937& rng, int L) {
    Sequence seq;
    seq.tokens.resize(L);
    seq.labels.resize(L);
    std::array<int, 3> perm{0, 1, 2};
    for (int t = 0; t < L; ++t) {
        int tok = int(rng() & 3);
        apply_s3(perm, tok);
        seq.tokens[t] = tok;
        seq.labels[t] = int(perm[0] == 0);
    }
    balance_weights(seq);
    return seq;
}

void train_s3_model(Model& model, unsigned data_seed) {
    constexpr int steps = 3600;
    constexpr int batch_size = 24;
    constexpr double base_lr = 0.015;

    std::mt19937 rng(data_seed);
    std::vector<double> m1(model.params.size(), 0.0), m2(model.params.size(), 0.0);
    std::vector<double> grad(model.params.size(), 0.0);

    for (int step = 1; step <= steps; ++step) {
        double frac = double(step - 1) / double(steps - 1);
        int L = (frac < 0.25) ? (4 + int(rng() % 9)) : (8 + int(rng() % 25));  // always <= 32
        double beta = (frac >= 0.35) ? (0.95 * ((frac - 0.35) / 0.65)) : 0.0;

        std::fill(grad.begin(), grad.end(), 0.0);
        for (int b = 0; b < batch_size; ++b) {
            Sequence seq = make_s3_seq(rng, L);
            model.forward_backward(seq, beta, &grad);
        }
        for (double& g : grad) g /= double(batch_size);

        double gnorm2 = 0.0;
        for (double g : grad) gnorm2 += g * g;
        double clip = (gnorm2 > 4.0) ? (2.0 / std::sqrt(gnorm2)) : 1.0;

        double lr = base_lr * (0.04 + 0.96 * 0.5 * (1.0 + std::cos(kPi * frac)));
        double bc1 = 1.0 - std::pow(0.9, double(step));
        double bc2 = 1.0 - std::pow(0.999, double(step));

        for (size_t i = 0; i < model.params.size(); ++i) {
            double g = grad[i] * clip;
            m1[i] = 0.9 * m1[i] + 0.1 * g;
            m2[i] = 0.999 * m2[i] + 0.001 * g * g;
            model.params[i] -= lr * (m1[i] / bc1) / (std::sqrt(m2[i] / bc2) + 1e-8);
        }
    }
}

double eval_s3(const Model& model, int length, RolloutMode mode, unsigned eval_seed) {
    std::mt19937 rng(eval_seed);
    std::mt19937 nrng(eval_seed + 55555);
    int c_pos = 0, t_pos = 0, c_neg = 0, t_neg = 0;
    for (int trial = 0; trial < 20; ++trial) {
        Sequence seq = make_s3_seq(rng, length);
        std::vector<int> preds;
        model.forward_backward(seq, 0.95, nullptr, &preds, mode, &nrng);
        int start = (length > 64) ? (length / 2) : 0;
        for (int t = start; t < length; ++t) {
            if (seq.labels[t] == 1) {
                ++t_pos;
                if (preds[t] == 1) ++c_pos;
            } else {
                ++t_neg;
                if (preds[t] == 0) ++c_neg;
            }
        }
    }
    return 0.5 * (double(c_pos) / std::max(1, t_pos) + double(c_neg) / std::max(1, t_neg));
}

// ---------------------------------------------------------------------------
// Central Finite-Difference Gradient Check across all 7 architectures
// ---------------------------------------------------------------------------
void self_test() {
    Sequence seq;
    seq.tokens = {0, 0, 2, 1, 3, 0, 1, 2, 0};
    seq.labels = {0, 0, 0, 0, 1, 0, 1, 1, 0};
    balance_weights(seq);

    for (Arm arm : {Arm::CoprimeWells, Arm::CompositeWells, Arm::ContinuousPhase,
                    Arm::ComplexLRU, Arm::GRU, Arm::CoprimeWells2L, Arm::DihedralWells}) {
        Model m(arm, 123);
        std::vector<double> ana(m.params.size(), 0.0);
        m.forward_backward(seq, 0.70, &ana);

        constexpr double eps = 1e-6;
        for (size_t i = 0; i < m.params.size(); ++i) {
            double orig = m.params[i];
            m.params[i] = orig + eps;
            double lp = m.forward_backward(seq, 0.70, nullptr);
            m.params[i] = orig - eps;
            double lm = m.forward_backward(seq, 0.70, nullptr);
            m.params[i] = orig;

            double num = (lp - lm) / (2.0 * eps);
            double diff = std::abs(ana[i] - num);
            double denom = std::max(1.0, std::abs(ana[i]) + std::abs(num));
            if (diff / denom > 1e-5) {
                std::ostringstream err;
                err << "Gradient mismatch on " << arm_name(arm) << " param " << i
                    << ": ana=" << ana[i] << " num=" << num;
                throw std::logic_error(err.str());
            }
        }
    }
}

void run_all(const std::string& out_dir, int nthreads) {
    const std::string horizon_path = out_dir + "/horizon.csv";
    const std::string noise_path = out_dir + "/noise_rollout.csv";
    const std::string s3_path = out_dir + "/s3_boundary.csv";
    if (std::ifstream(horizon_path).good() || std::ifstream(noise_path).good() ||
        std::ifstream(s3_path).good())
        throw std::runtime_error("Output CSV already exists in " + out_dir);

    constexpr std::array<Arm, 5> suite_ab_arms{{
        Arm::CoprimeWells, Arm::CompositeWells, Arm::ContinuousPhase, Arm::ComplexLRU, Arm::GRU
    }};
    constexpr int nseeds = 3;

    struct TrainedAB {
        Arm arm;
        int seed;
        Model model;
    };
    std::vector<TrainedAB> models_ab;
    for (Arm a : suite_ab_arms) {
        for (int s = 0; s < nseeds; ++s) {
            models_ab.push_back({a, s, Model(a, unsigned(500 + 37 * s))});
        }
    }

    {
        std::mutex mu;
        size_t idx = 0;
        auto worker = [&]() {
            while (true) {
                size_t my = 0;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (idx >= models_ab.size()) return;
                    my = idx++;
                }
                train_counter_model(models_ab[my].model, unsigned(9000 + models_ab[my].seed));
            }
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < std::min(nthreads, int(models_ab.size())); ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    const std::vector<int> depths = {
        18, 36, 60, 72, 100, 120, 144, 210, 216, 360, 500, 720, 1000, 1080, 1154, 1155
    };
    std::ofstream hout(horizon_path);
    hout << "arm,params,seed,mode,depth,in_train_range,balanced_acc\n";
    hout << std::fixed << std::setprecision(4);
    for (const auto& item : models_ab) {
        std::vector<std::pair<const char*, RolloutMode>> modes = {{"fp32", RolloutMode::CleanFP32}};
        if (item.arm == Arm::CoprimeWells || item.arm == Arm::CompositeWells) {
            modes.emplace_back("int_wells_12b", RolloutMode::IntWells);
        }
        for (auto [mname, rmode] : modes) {
            for (int d : depths) {
                double acc = eval_horizon_depth(item.model, d, rmode);
                hout << arm_name(item.arm) << ',' << item.model.params.size() << ','
                     << item.seed << ',' << mname << ',' << d << ','
                     << int(d <= 120) << ',' << acc << '\n';
            }
        }
    }
    hout.close();

    const std::vector<int> lengths = {100, 1000, 5000, 10000};
    std::ofstream nout(noise_path);
    nout << "arm,params,seed,condition,length,balanced_acc\n";
    nout << std::fixed << std::setprecision(4);
    for (const auto& item : models_ab) {
        std::vector<std::pair<const char*, RolloutMode>> conds = {
            {"fp32_clean", RolloutMode::CleanFP32},
            {"bf16_state", RolloutMode::BF16State},
            {"noise_0.04", RolloutMode::Noise004},
            {"noise_0.08", RolloutMode::Noise008},
        };
        if (item.arm == Arm::CoprimeWells || item.arm == Arm::CompositeWells) {
            conds.emplace_back("int_wells_12b", RolloutMode::IntWells);
        }
        for (auto [cname, rmode] : conds) {
            for (int L : lengths) {
                double acc = eval_long_rollout(item.model, L, rmode, unsigned(30000 + 100 * item.seed + L));
                nout << arm_name(item.arm) << ',' << item.model.params.size() << ','
                     << item.seed << ',' << cname << ',' << L << ',' << acc << '\n';
            }
        }
    }
    nout.close();

    constexpr std::array<Arm, 7> suite_c_arms{{
        Arm::CoprimeWells, Arm::CompositeWells, Arm::ContinuousPhase,
        Arm::ComplexLRU, Arm::GRU, Arm::CoprimeWells2L, Arm::DihedralWells
    }};
    struct TrainedC {
        Arm arm;
        int seed;
        Model model;
    };
    std::vector<TrainedC> models_c;
    for (Arm a : suite_c_arms) {
        for (int s = 0; s < nseeds; ++s) {
            models_c.push_back({a, s, Model(a, unsigned(1500 + 41 * s))});
        }
    }

    {
        std::mutex mu;
        size_t idx = 0;
        auto worker = [&]() {
            while (true) {
                size_t my = 0;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (idx >= models_c.size()) return;
                    my = idx++;
                }
                train_s3_model(models_c[my].model, unsigned(19000 + models_c[my].seed));
            }
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < std::min(nthreads, int(models_c.size())); ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    std::ofstream sout(s3_path);
    sout << "arm,params,seed,condition,length,balanced_acc\n";
    sout << std::fixed << std::setprecision(4);
    for (const auto& item : models_c) {
        std::vector<std::pair<const char*, RolloutMode>> conds = {
            {"fp32_clean", RolloutMode::CleanFP32},
            {"noise_0.05", RolloutMode::Noise005},
        };
        if (item.arm == Arm::CoprimeWells || item.arm == Arm::CompositeWells ||
            item.arm == Arm::CoprimeWells2L || item.arm == Arm::DihedralWells) {
            conds.emplace_back("int_wells", RolloutMode::IntWells);
        }
        for (auto [cname, rmode] : conds) {
            for (int L : {32, 2000}) {
                double acc = eval_s3(item.model, L, rmode, unsigned(40000 + 100 * item.seed + L));
                sout << arm_name(item.arm) << ',' << item.model.params.size() << ','
                     << item.seed << ',' << cname << ',' << L << ',' << acc << '\n';
            }
        }
    }
    sout.close();
    if (!hout || !nout || !sout) throw std::runtime_error("Failed writing Experiment 7 CSVs");
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        self_test();
        std::cout << "ok\n";
        return 0;
    }
    if ((argc == 3 || argc == 4) && std::string(argv[1]) == "run") {
        int threads = (argc == 4) ? std::stoi(argv[3]) : 6;
        run_all(argv[2], std::max(1, threads));
        return 0;
    }
    std::cerr << "Usage:\n"
              << "  coprime_wells --self-test\n"
              << "  coprime_wells run OUT_DIR [threads=6]\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
