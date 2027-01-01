// Experiment 8: Sliding-Window Causal Transformer + Multi-Bank Co-Prime Residue Well Sidecar.
// Fast local (<10K parameter) de-risking of LLM residual-stream integration before 1B H100/H200 scaling.
// Modes:
//   transformer_sidecar --self-test
//   transformer_sidecar run OUT_DIR [threads=2]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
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
static_assert(kParamLimit < 1000000, "Every model must stay below 1,000,000 stored parameters");

// Vocabulary (24 tokens):
//   0 = ADD (+1), 1 = SUB (-1), 2 = CLR (reset -> 0), 3 = VOID (cancels immediately following op!),
//   4 = QRY (query following register == 0?), 5 = REG_A, 6 = REG_B, 7..23 = 17 distractor chatter words.
constexpr int kVocab = 24;
constexpr int D = 16;                 // Transformer residual stream dimension
constexpr int H = 4;                  // 4 causal attention heads (head_dim = 4)
constexpr int HD = D / H;
constexpr int FFN = 24;               // Block 1 FFN width
constexpr int WIN = 8;                // Sliding-window causal attention span (phrases are 2-3 tokens)
constexpr int REL_BUCKETS = WIN + 1;  // Exact relative position buckets 0..7, plus >=8 bucket
constexpr int NBANKS = 4;             // 4 parallel CRT banks * 4 rings = 16 rings (48 bits quantized state)
constexpr int NRINGS = NBANKS * 4;
constexpr int BANK_HID = 6;           // Per-bank modular tanh decoder width
constexpr int TOT_BANK_HID = NBANKS * BANK_HID;

double sigmoid(double x) {
    return x >= 0.0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x));
}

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
    SwTfCoprime,        // W=8 Transformer + 4-Bank Co-Prime (3,5,7,11) 4-action circular gate + well snap
    SwTfComposite,      // W=8 Transformer + 4-Bank Composite (4,6,8,9) 4-action circular gate + well snap
    SwTfCoprimeNoSnap,  // Ablation: beta = 0, tau = 1 (continuous phase without discrete well contraction)
    SwTfCoprimeNoGate,  // Ablation: un-gated continuous linear delta = w^T h (no sparse write gate)
    SwTfSelectiveLRU,   // W=8 Transformer + Selective Write-Gated Complex Linear SSM (8 complex modes)
    FullTfOnly,         // Full O(L) KV-cache Causal Transformer (no recurrent sidecar)
    SwTfOnly,           // W=8 Sliding-Window Causal Transformer alone (no recurrent sidecar)
    CoprimeNoTf,        // Token MLP (no causal self-attention) + 4-Bank Co-Prime Sidecar
};

const char* arm_name(Arm a) {
    switch (a) {
        case Arm::SwTfCoprime: return "sw_tf_coprime";
        case Arm::SwTfComposite: return "sw_tf_composite";
        case Arm::SwTfCoprimeNoSnap: return "sw_tf_coprime_nosnap";
        case Arm::SwTfCoprimeNoGate: return "sw_tf_coprime_nogate";
        case Arm::SwTfSelectiveLRU: return "sw_tf_selective_lru";
        case Arm::FullTfOnly: return "full_tf_only";
        case Arm::SwTfOnly: return "sw_tf_only";
        case Arm::CoprimeNoTf: return "coprime_notf";
    }
    throw std::logic_error("Unknown arm");
}

enum class EvalMode {
    FP32,
    BF16State,
    IntWells48b,
    AssocScan48b,  // Exact O(log L) parallel associative affine monoid on Z_p!
};

struct Seq {
    std::vector<int> tok;
    std::vector<int> y;
    std::vector<double> w;
};

void label_sequence(Seq& s) {
    int T = int(s.tok.size());
    s.y.assign(T, 0);
    s.w.assign(T, 0.0);
    int reg[2] = {0, 0};
    int n_pos = 0, n_neg = 0;
    std::vector<int> q_idx;
    for (int t = 0; t < T; ++t) {
        int cur = s.tok[t];
        if ((cur == 5 || cur == 6) && t >= 1) {
            int r = cur - 5;
            int prev1 = s.tok[t - 1];
            bool voided = (t >= 2 && s.tok[t - 2] == 3);
            if (prev1 == 0 && !voided) reg[r] += 1;
            else if (prev1 == 1 && !voided) reg[r] -= 1;
            else if (prev1 == 2 && !voided) reg[r] = 0;
            else if (prev1 == 4) {
                s.y[t] = int(reg[r] == 0);
                q_idx.push_back(t);
                if (s.y[t]) ++n_pos;
                else ++n_neg;
            }
        }
    }
    for (int t : q_idx) {
        s.w[t] = (n_pos > 0 && n_neg > 0) ? (s.y[t] ? 0.5 / n_pos : 0.5 / n_neg)
                                          : (1.0 / std::max<size_t>(1, q_idx.size()));
    }
}

struct Model {
    Arm arm;
    std::array<int, 4> moduli{3, 5, 7, 11};
    int harm_per_bank = 22;
    int ffn2_dim = FFN;

    int off_emb = 0;
    int off_rms1a = 0, off_wq1 = 0, off_wk1 = 0, off_wv1 = 0, off_wo1 = 0, off_rel1 = 0;
    int off_rms1b = 0, off_w1_1 = 0, off_b1_1 = 0, off_w2_1 = 0, off_b2_1 = 0;
    int off_rmsm = 0, off_side = 0, side_len = 0;
    int off_rms2a = 0, off_wq2 = 0, off_wk2 = 0, off_wv2 = 0, off_wo2 = 0, off_rel2 = 0;
    int off_rms2b = 0, off_w1_2 = 0, off_b1_2 = 0, off_w2_2 = 0, off_b2_2 = 0;
    int off_rmsf = 0, off_wcls = 0, off_bcls = 0;
    std::vector<double> params;

    explicit Model(Arm a, unsigned seed = 42) : arm(a) {
        if (arm == Arm::SwTfComposite) {
            moduli = {4, 6, 8, 9};
            harm_per_bank = 23;  // (4-1)+(6-1)+(8-1)+(9-1)
        }
        if (arm == Arm::FullTfOnly || arm == Arm::SwTfOnly) ffn2_dim = 62;
        else if (arm == Arm::CoprimeNoTf) ffn2_dim = 88;
        else ffn2_dim = FFN;

        int cur = 0;
        auto alloc = [&](int n) { int o = cur; cur += n; return o; };
        off_emb = alloc(kVocab * D);
        if (arm != Arm::CoprimeNoTf) {
            off_rms1a = alloc(D);
            off_wq1 = alloc(D * D); off_wk1 = alloc(D * D);
            off_wv1 = alloc(D * D); off_wo1 = alloc(D * D);
            off_rel1 = alloc(H * REL_BUCKETS);
        }
        off_rms1b = alloc(D);
        off_w1_1 = alloc(FFN * D); off_b1_1 = alloc(FFN);
        off_w2_1 = alloc(D * FFN); off_b2_1 = alloc(D);

        if (arm == Arm::SwTfCoprime || arm == Arm::SwTfComposite ||
            arm == Arm::SwTfCoprimeNoSnap || arm == Arm::CoprimeNoTf) {
            off_rmsm = alloc(D);
            // 4-action circular prime-generator router per bank: NBANKS * 4 * (D + 1)
            // + per-bank harmonic tanh readout + residual stream projection
            side_len = NBANKS * 4 * (D + 1) +
                       NBANKS * (BANK_HID * harm_per_bank + BANK_HID) +
                       D * TOT_BANK_HID;
            off_side = alloc(side_len);
        } else if (arm == Arm::SwTfCoprimeNoGate) {
            off_rmsm = alloc(D);
            // Un-gated direct continuous linear delta & reset logit per bank: NBANKS * 2 * (D + 1)
            side_len = NBANKS * 2 * (D + 1) +
                       NBANKS * (BANK_HID * harm_per_bank + BANK_HID) +
                       D * TOT_BANK_HID;
            off_side = alloc(side_len);
        } else if (arm == Arm::SwTfSelectiveLRU) {
            off_rmsm = alloc(D);
            side_len = 8 * (5 * (D + 1)) + 16 * 16 + 16 + D * 16;
            off_side = alloc(side_len);
        }

        if (arm != Arm::CoprimeNoTf) {
            off_rms2a = alloc(D);
            off_wq2 = alloc(D * D); off_wk2 = alloc(D * D);
            off_wv2 = alloc(D * D); off_wo2 = alloc(D * D);
            off_rel2 = alloc(H * REL_BUCKETS);
        }
        off_rms2b = alloc(D);
        off_w1_2 = alloc(ffn2_dim * D); off_b1_2 = alloc(ffn2_dim);
        off_w2_2 = alloc(D * ffn2_dim); off_b2_2 = alloc(D);
        off_rmsf = alloc(D);
        off_wcls = alloc(D); off_bcls = alloc(1);

        if (cur > kParamLimit) throw std::logic_error("Parameter limit exceeded");
        params.assign(cur, 0.0);
        init(seed);
    }

    void init(unsigned seed) {
        std::mt19937 rng(seed);
        auto fill_norm = [&](int off, int n, double std) {
            std::normal_distribution<double> nd(0.0, std);
            for (int i = 0; i < n; ++i) params[off + i] = nd(rng);
        };
        auto fill_ones = [&](int off, int n) {
            for (int i = 0; i < n; ++i) params[off + i] = 1.0;
        };

        double sd = 1.0 / std::sqrt(double(D));
        fill_norm(off_emb, kVocab * D, 0.5);
        if (arm != Arm::CoprimeNoTf) {
            fill_ones(off_rms1a, D);
            fill_norm(off_wq1, D * D, sd); fill_norm(off_wk1, D * D, sd);
            fill_norm(off_wv1, D * D, sd); fill_norm(off_wo1, D * D, sd);
            fill_norm(off_rel1, H * REL_BUCKETS, 0.1);
        }
        fill_ones(off_rms1b, D);
        fill_norm(off_w1_1, FFN * D, sd);
        fill_norm(off_w2_1, D * FFN, 1.0 / std::sqrt(double(FFN)));

        if (arm == Arm::SwTfCoprime || arm == Arm::SwTfComposite ||
            arm == Arm::SwTfCoprimeNoSnap || arm == Arm::CoprimeNoTf) {
            fill_ones(off_rmsm, D);
            // Sparse NOOP-biased initialization: NOOP (+1.8), +1/-1 (-1.2), CLR (-3.2)
            const double init_b[4] = {-1.2, -1.2, 1.8, -3.2};
            for (int b = 0; b < NBANKS; ++b) {
                for (int a = 0; a < 4; ++a) {
                    int base = off_side + (b * 4 + a) * (D + 1);
                    fill_norm(base, D, sd);
                    params[base + D] = init_b[a];
                }
            }
            int p = off_side + NBANKS * 4 * (D + 1);
            for (int b = 0; b < NBANKS; ++b) {
                fill_norm(p, BANK_HID * harm_per_bank, 1.0 / std::sqrt(double(harm_per_bank)));
                p += BANK_HID * harm_per_bank + BANK_HID;
            }
            fill_norm(p, D * TOT_BANK_HID, 0.8 / std::sqrt(double(TOT_BANK_HID)));
        } else if (arm == Arm::SwTfCoprimeNoGate) {
            fill_ones(off_rmsm, D);
            int p = off_side;
            for (int b = 0; b < NBANKS; ++b) {
                fill_norm(p, D, sd); p += D; params[p++] = 0.0;   // un-gated delta
                fill_norm(p, D, sd); p += D; params[p++] = -4.0;  // reset logit
            }
            for (int b = 0; b < NBANKS; ++b) {
                fill_norm(p, BANK_HID * harm_per_bank, 1.0 / std::sqrt(double(harm_per_bank)));
                p += BANK_HID * harm_per_bank + BANK_HID;
            }
            fill_norm(p, D * TOT_BANK_HID, 0.8 / std::sqrt(double(TOT_BANK_HID)));
        } else if (arm == Arm::SwTfSelectiveLRU) {
            fill_ones(off_rmsm, D);
            int p = off_side;
            for (int c = 0; c < 8; ++c) {
                fill_norm(p, D, sd); p += D; params[p++] = -2.2;
                fill_norm(p, D, sd); p += D; params[p++] = 2.5;
                fill_norm(p, D, 1.5 * sd); p += D; params[p++] = 0.0;
                fill_norm(p, D, sd); p += D; params[p++] = 0.0;
                fill_norm(p, D, sd); p += D; params[p++] = 0.0;
            }
            fill_norm(p, 16 * 16, 1.0 / std::sqrt(16.0));
            p += 16 * 16 + 16;
            fill_norm(p, D * 16, 0.8 / std::sqrt(16.0));
        }

        if (arm != Arm::CoprimeNoTf) {
            fill_ones(off_rms2a, D);
            fill_norm(off_wq2, D * D, sd); fill_norm(off_wk2, D * D, sd);
            fill_norm(off_wv2, D * D, sd); fill_norm(off_wo2, D * D, sd);
            fill_norm(off_rel2, H * REL_BUCKETS, 0.1);
        }
        fill_ones(off_rms2b, D);
        fill_norm(off_w1_2, ffn2_dim * D, sd);
        fill_norm(off_w2_2, D * ffn2_dim, 1.0 / std::sqrt(double(ffn2_dim)));
        fill_ones(off_rmsf, D);
        fill_norm(off_wcls, D, sd);
    }

    static void rms_fwd(const double* x, const double* g, double* y, double& ir) {
        double ss = 0.0;
        for (int i = 0; i < D; ++i) ss += x[i] * x[i];
        ir = 1.0 / std::sqrt(ss / double(D) + 1e-6);
        for (int i = 0; i < D; ++i) y[i] = x[i] * ir * g[i];
    }
    static void rms_bwd(const double* x, const double* g, double ir,
                        const double* dy, double* dx, double* dg) {
        double dot = 0.0;
        for (int i = 0; i < D; ++i) {
            dg[i] += dy[i] * x[i] * ir;
            dot += (dy[i] * g[i]) * x[i];
        }
        double c = (dot / double(D)) * (ir * ir * ir);
        for (int i = 0; i < D; ++i) dx[i] += (dy[i] * g[i]) * ir - x[i] * c;
    }

    static void rope_f(int pos, const double* in, double* out) {
        static const double fr[2] = {1.0, 0.125};
        for (int h = 0; h < H; ++h) {
            for (int k = 0; k < 2; ++k) {
                double c = std::cos(double(pos) * fr[k]), s = std::sin(double(pos) * fr[k]);
                double x0 = in[h * HD + 2 * k], x1 = in[h * HD + 2 * k + 1];
                out[h * HD + 2 * k]     = x0 * c - x1 * s;
                out[h * HD + 2 * k + 1] = x0 * s + x1 * c;
            }
        }
    }
    static void rope_b(int pos, const double* dout, double* din) {
        static const double fr[2] = {1.0, 0.125};
        for (int h = 0; h < H; ++h) {
            for (int k = 0; k < 2; ++k) {
                double c = std::cos(double(pos) * fr[k]), s = std::sin(double(pos) * fr[k]);
                double g0 = dout[h * HD + 2 * k], g1 = dout[h * HD + 2 * k + 1];
                din[h * HD + 2 * k]     =  g0 * c + g1 * s;
                din[h * HD + 2 * k + 1] = -g0 * s + g1 * c;
            }
        }
    }

    struct AttnCache {
        std::vector<double> xn, ir, q, k, v, ctx;
        std::vector<std::vector<double>> pr;
    };

    void attn_f(int T, int win, int orms, int owq, int owk, int owv, int owo, int orel,
                const std::vector<double>& xin, std::vector<double>& xout, AttnCache& ac, bool sv) const {
        ac.xn.assign(T * D, 0.0); ac.ir.assign(T, 0.0);
        ac.q.assign(T * D, 0.0); ac.k.assign(T * D, 0.0);
        ac.v.assign(T * D, 0.0); ac.ctx.assign(T * D, 0.0);
        if (sv) ac.pr.resize(T);
        xout = xin;

        for (int t = 0; t < T; ++t) {
            rms_fwd(&xin[t * D], &params[orms], &ac.xn[t * D], ac.ir[t]);
            double qr[D]{}, kr[D]{};
            for (int i = 0; i < D; ++i) {
                double sq = 0, sk = 0, svv = 0;
                for (int j = 0; j < D; ++j) {
                    sq += params[owq + i * D + j] * ac.xn[t * D + j];
                    sk += params[owk + i * D + j] * ac.xn[t * D + j];
                    svv += params[owv + i * D + j] * ac.xn[t * D + j];
                }
                qr[i] = sq; kr[i] = sk; ac.v[t * D + i] = svv;
            }
            rope_f(t, qr, &ac.q[t * D]);
            rope_f(t, kr, &ac.k[t * D]);
        }

        const double sc = 1.0 / std::sqrt(double(HD));
        std::vector<double> tmp;
        for (int t = 0; t < T; ++t) {
            int sb = (win > 0) ? std::max(0, t - win + 1) : 0;
            int sl = t - sb + 1;
            if (sv) ac.pr[t].assign(H * sl, 0.0);
            else tmp.assign(sl, 0.0);
            for (int h = 0; h < H; ++h) {
                double* pb = sv ? &ac.pr[t][h * sl] : tmp.data();
                double mx = -1e30;
                for (int s = sb; s <= t; ++s) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d)
                        dot += ac.q[t * D + h * HD + d] * ac.k[s * D + h * HD + d];
                    double v = dot * sc + params[orel + h * REL_BUCKETS + std::min(t - s, WIN)];
                    pb[s - sb] = v;
                    if (v > mx) mx = v;
                }
                double sm = 0.0;
                for (int idx = 0; idx < sl; ++idx) {
                    pb[idx] = std::exp(pb[idx] - mx);
                    sm += pb[idx];
                }
                for (int idx = 0; idx < sl; ++idx) {
                    pb[idx] /= sm;
                    for (int d = 0; d < HD; ++d)
                        ac.ctx[t * D + h * HD + d] += pb[idx] * ac.v[(sb + idx) * D + h * HD + d];
                }
            }
            for (int i = 0; i < D; ++i) {
                double so = 0.0;
                for (int j = 0; j < D; ++j) so += params[owo + i * D + j] * ac.ctx[t * D + j];
                xout[t * D + i] += so;
            }
        }
    }

    void attn_b(int T, int win, int orms, int owq, int owk, int owv, int owo, int orel,
                const std::vector<double>& xin, const AttnCache& ac,
                const std::vector<double>& dxout, std::vector<double>& dxin,
                std::vector<double>& grad) const {
        dxin = dxout;
        std::vector<double> dctx(T * D, 0.0), dq(T * D, 0.0), dk(T * D, 0.0), dv(T * D, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < D; ++i) {
                double g = dxout[t * D + i];
                for (int j = 0; j < D; ++j) {
                    grad[owo + i * D + j] += g * ac.ctx[t * D + j];
                    dctx[t * D + j] += g * params[owo + i * D + j];
                }
            }
        }
        const double sc = 1.0 / std::sqrt(double(HD));
        for (int t = 0; t < T; ++t) {
            int sb = (win > 0) ? std::max(0, t - win + 1) : 0;
            int sl = t - sb + 1;
            for (int h = 0; h < H; ++h) {
                std::vector<double> dp(sl, 0.0);
                double sp = 0.0;
                for (int idx = 0; idx < sl; ++idx) {
                    int s = sb + idx;
                    double p = ac.pr[t][h * sl + idx], d_p = 0.0;
                    for (int d = 0; d < HD; ++d) {
                        double gc = dctx[t * D + h * HD + d];
                        dv[s * D + h * HD + d] += p * gc;
                        d_p += gc * ac.v[s * D + h * HD + d];
                    }
                    dp[idx] = d_p;
                    sp += p * d_p;
                }
                for (int idx = 0; idx < sl; ++idx) {
                    int s = sb + idx;
                    double p = ac.pr[t][h * sl + idx];
                    double dl = p * (dp[idx] - sp);
                    grad[orel + h * REL_BUCKETS + std::min(t - s, WIN)] += dl;
                    double dsc = dl * sc;
                    for (int d = 0; d < HD; ++d) {
                        dq[t * D + h * HD + d] += dsc * ac.k[s * D + h * HD + d];
                        dk[s * D + h * HD + d] += dsc * ac.q[t * D + h * HD + d];
                    }
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            double dqr[D]{}, dkr[D]{}, dxn[D]{};
            rope_b(t, &dq[t * D], dqr);
            rope_b(t, &dk[t * D], dkr);
            for (int i = 0; i < D; ++i) {
                double gq = dqr[i], gk = dkr[i], gv = dv[t * D + i];
                for (int j = 0; j < D; ++j) {
                    grad[owq + i * D + j] += gq * ac.xn[t * D + j];
                    grad[owk + i * D + j] += gk * ac.xn[t * D + j];
                    grad[owv + i * D + j] += gv * ac.xn[t * D + j];
                    dxn[j] += gq * params[owq + i * D + j] +
                              gk * params[owk + i * D + j] +
                              gv * params[owv + i * D + j];
                }
            }
            rms_bwd(&xin[t * D], &params[orms], ac.ir[t], dxn, &dxin[t * D], &grad[orms]);
        }
    }

    struct FFNCache { std::vector<double> xn, ir, hid; };

    void ffn_f(int T, int fdim, int orms, int ow1, int ob1, int ow2, int ob2,
               const std::vector<double>& xin, std::vector<double>& xout, FFNCache& fc) const {
        fc.xn.assign(T * D, 0.0); fc.ir.assign(T, 0.0); fc.hid.assign(T * fdim, 0.0);
        xout = xin;
        for (int t = 0; t < T; ++t) {
            rms_fwd(&xin[t * D], &params[orms], &fc.xn[t * D], fc.ir[t]);
            for (int f = 0; f < fdim; ++f) {
                double s = params[ob1 + f];
                for (int j = 0; j < D; ++j) s += params[ow1 + f * D + j] * fc.xn[t * D + j];
                fc.hid[t * fdim + f] = std::tanh(s);
            }
            for (int i = 0; i < D; ++i) {
                double s = params[ob2 + i];
                for (int f = 0; f < fdim; ++f) s += params[ow2 + i * fdim + f] * fc.hid[t * fdim + f];
                xout[t * D + i] += s;
            }
        }
    }

    void ffn_b(int T, int fdim, int orms, int ow1, int ob1, int ow2, int ob2,
               const std::vector<double>& xin, const FFNCache& fc,
               const std::vector<double>& dxout, std::vector<double>& dxin,
               std::vector<double>& grad) const {
        dxin = dxout;
        for (int t = 0; t < T; ++t) {
            std::vector<double> dhid(fdim, 0.0);
            double dxn[D]{};
            for (int i = 0; i < D; ++i) {
                double g = dxout[t * D + i];
                grad[ob2 + i] += g;
                for (int f = 0; f < fdim; ++f) {
                    grad[ow2 + i * fdim + f] += g * fc.hid[t * fdim + f];
                    dhid[f] += g * params[ow2 + i * fdim + f];
                }
            }
            for (int f = 0; f < fdim; ++f) {
                double th = fc.hid[t * fdim + f], ds = dhid[f] * (1.0 - th * th);
                grad[ob1 + f] += ds;
                for (int j = 0; j < D; ++j) {
                    grad[ow1 + f * D + j] += ds * fc.xn[t * D + j];
                    dxn[j] += ds * params[ow1 + f * D + j];
                }
            }
            rms_bwd(&xin[t * D], &params[orms], fc.ir[t], dxn, &dxin[t * D], &grad[orms]);
        }
    }

    double forward_backward(const Seq& seq, double beta, double tau,
                            std::vector<double>* grad,
                            std::vector<int>* preds = nullptr,
                            EvalMode emode = EvalMode::FP32) const {
        const int T = int(seq.tok.size());
        if (preds) preds->assign(T, 0);
        const int win = (arm == Arm::FullTfOnly) ? 0 : WIN;
        const bool sv = (grad != nullptr);
        const double eb = (arm == Arm::SwTfCoprimeNoSnap) ? 0.0 : beta;
        const double etau = (arm == Arm::SwTfCoprimeNoSnap) ? 1.0 : tau;

        std::vector<double> h0(T * D, 0.0), h1a, h1b, hmem, h2a, h2b;
        for (int t = 0; t < T; ++t) std::copy_n(&params[off_emb + seq.tok[t] * D], D, &h0[t * D]);

        AttnCache ac1, ac2;
        FFNCache fc1, fc2;
        if (arm != Arm::CoprimeNoTf) attn_f(T, win, off_rms1a, off_wq1, off_wk1, off_wv1, off_wo1, off_rel1, h0, h1a, ac1, sv);
        else h1a = h0;
        ffn_f(T, FFN, off_rms1b, off_w1_1, off_b1_1, off_w2_1, off_b2_1, h1a, h1b, fc1);

        struct CircGateStep {
            double xn[D]{}, ir = 0.0;
            double pa[NBANKS][4]{};
            double th_in[NRINGS]{}, ux[NRINGS]{}, uy[NRINGS]{}, th_raw[NRINGS]{}, th[NRINGS]{};
            double feat[NBANKS * 24]{}, bhid[TOT_BANK_HID]{};
        };
        struct NoGateStep {
            double xn[D]{}, ir = 0.0;
            double g[NBANKS]{};
            double rot[NRINGS]{}, ux[NRINGS]{}, uy[NRINGS]{}, th_raw[NRINGS]{}, th[NRINGS]{};
            double feat[NBANKS * 24]{}, bhid[TOT_BANK_HID]{};
        };
        struct LRUStep {
            double xn[D]{}, ir = 0.0;
            double z_pre_re[8]{}, z_pre_im[8]{};
            double u[8]{}, r_sig[8]{}, r_eff[8]{};
            double om_raw[8]{}, c[8]{}, s[8]{}, bre_raw[8]{}, bim_raw[8]{};
            double feat[16]{}, hid[16]{};
        };
        std::vector<CircGateStep> cg_cache;
        std::vector<NoGateStep> ng_cache;
        std::vector<LRUStep> lru_cache;

        const bool has_circ_gate = (arm == Arm::SwTfCoprime || arm == Arm::SwTfComposite ||
                                    arm == Arm::SwTfCoprimeNoSnap || arm == Arm::CoprimeNoTf);

        if (has_circ_gate) {
            cg_cache.resize(T);
            hmem = h1b;
            double cur_th[NRINGS]{};
            int cur_w[NRINGS]{};
            const int o_banks = off_side + NBANKS * 4 * (D + 1);
            const int o_wmem = o_banks + NBANKS * (BANK_HID * harm_per_bank + BANK_HID);

            for (int t = 0; t < T; ++t) {
                auto& sc = cg_cache[t];
                rms_fwd(&h1b[t * D], &params[off_rmsm], sc.xn, sc.ir);
                for (int b = 0; b < NBANKS; ++b) {
                    double lg[4]{}, mx = -1e30;
                    for (int a = 0; a < 4; ++a) {
                        int base = off_side + (b * 4 + a) * (D + 1);
                        double s = params[base + D];
                        for (int j = 0; j < D; ++j) s += params[base + j] * sc.xn[j];
                        lg[a] = s / etau;
                        if (lg[a] > mx) mx = lg[a];
                    }
                    double sm = 0.0;
                    for (int a = 0; a < 4; ++a) { sc.pa[b][a] = std::exp(lg[a] - mx); sm += sc.pa[b][a]; }
                    for (int a = 0; a < 4; ++a) sc.pa[b][a] /= sm;

                    int best_a = int(std::max_element(sc.pa[b], sc.pa[b] + 4) - sc.pa[b]);
                    int f_idx = b * harm_per_bank;

                    for (int m = 0; m < 4; ++m) {
                        int c = b * 4 + m, p = moduli[m];
                        double th_new = 0.0;
                        if (emode == EvalMode::AssocScan48b) {
                            // Exact associative affine monoid on Z_p: s_t = (m_t * s_{t-1} + k_t) mod p
                            if (best_a == 3) cur_w[c] = 0;
                            else if (best_a == 0) cur_w[c] = (cur_w[c] + 1) % p;
                            else if (best_a == 1) cur_w[c] = (cur_w[c] + p - 1) % p;
                            th_new = 2.0 * kPi * double(cur_w[c]) / double(p);
                        } else {
                            double tin = (emode == EvalMode::IntWells48b)
                                             ? (2.0 * kPi * double(cur_w[c]) / double(p))
                                             : cur_th[c];
                            sc.th_in[c] = tin;
                            double step = 2.0 * kPi / double(p);
                            double ux = sc.pa[b][0] * std::cos(tin + step) +
                                        sc.pa[b][1] * std::cos(tin - step) +
                                        sc.pa[b][2] * std::cos(tin) + sc.pa[b][3];
                            double uy = sc.pa[b][0] * std::sin(tin + step) +
                                        sc.pa[b][1] * std::sin(tin - step) +
                                        sc.pa[b][2] * std::sin(tin);
                            double tr = std::atan2(uy, ux);
                            th_new = tr - (eb / double(p)) * std::sin(double(p) * tr);
                            if (emode == EvalMode::IntWells48b) {
                                long w = std::lround((double(p) / (2.0 * kPi)) * th_new);
                                cur_w[c] = int((w % p + p) % p);
                                th_new = 2.0 * kPi * double(cur_w[c]) / double(p);
                            } else if (emode == EvalMode::BF16State) {
                                th_new = quantize_bf16(th_new);
                            }
                            cur_th[c] = th_new;
                            sc.ux[c] = ux; sc.uy[c] = uy; sc.th_raw[c] = tr; sc.th[c] = th_new;
                        }
                        int h_lim = (p - 1) / 2;
                        for (int h = 1; h <= h_lim; ++h) {
                            sc.feat[f_idx++] = std::cos(double(h) * th_new);
                            sc.feat[f_idx++] = std::sin(double(h) * th_new);
                        }
                        if (p % 2 == 0) sc.feat[f_idx++] = std::cos(double(p / 2) * th_new);
                    }
                    int ob = o_banks + b * (BANK_HID * harm_per_bank + BANK_HID);
                    const double* fb = &sc.feat[b * harm_per_bank];
                    for (int h = 0; h < BANK_HID; ++h) {
                        double s = params[ob + BANK_HID * harm_per_bank + h];
                        for (int f = 0; f < harm_per_bank; ++f)
                            s += params[ob + h * harm_per_bank + f] * fb[f];
                        sc.bhid[b * BANK_HID + h] = std::tanh(s);
                    }
                }
                for (int i = 0; i < D; ++i) {
                    double s = 0.0;
                    for (int h = 0; h < TOT_BANK_HID; ++h)
                        s += params[o_wmem + i * TOT_BANK_HID + h] * sc.bhid[h];
                    hmem[t * D + i] += s;
                }
            }
        } else if (arm == Arm::SwTfCoprimeNoGate) {
            ng_cache.resize(T);
            hmem = h1b;
            double cur_th[NRINGS]{};
            const int o_banks = off_side + NBANKS * 2 * (D + 1);
            const int o_wmem = o_banks + NBANKS * (BANK_HID * harm_per_bank + BANK_HID);

            for (int t = 0; t < T; ++t) {
                auto& sc = ng_cache[t];
                rms_fwd(&h1b[t * D], &params[off_rmsm], sc.xn, sc.ir);
                for (int b = 0; b < NBANKS; ++b) {
                    int base = off_side + b * 2 * (D + 1);
                    double sd = params[base + D], sg = params[base + 2 * D + 1];
                    for (int j = 0; j < D; ++j) {
                        sd += params[base + j] * sc.xn[j];
                        sg += params[base + (D + 1) + j] * sc.xn[j];
                    }
                    double g = sigmoid(sg);
                    sc.g[b] = g;
                    int f_idx = b * harm_per_bank;
                    for (int m = 0; m < 4; ++m) {
                        int c = b * 4 + m, p = moduli[m];
                        double rot = cur_th[c] + (2.0 * kPi / double(p)) * sd;
                        double ux = (1.0 - g) * std::cos(rot) + g;
                        double uy = (1.0 - g) * std::sin(rot);
                        double tr = std::atan2(uy, ux);
                        double th_new = tr - (beta / double(p)) * std::sin(double(p) * tr);
                        cur_th[c] = th_new;
                        sc.rot[c] = rot; sc.ux[c] = ux; sc.uy[c] = uy; sc.th_raw[c] = tr; sc.th[c] = th_new;
                        for (int h = 1; h <= (p - 1) / 2; ++h) {
                            sc.feat[f_idx++] = std::cos(double(h) * th_new);
                            sc.feat[f_idx++] = std::sin(double(h) * th_new);
                        }
                    }
                    int ob = o_banks + b * (BANK_HID * harm_per_bank + BANK_HID);
                    const double* fb = &sc.feat[b * harm_per_bank];
                    for (int h = 0; h < BANK_HID; ++h) {
                        double s = params[ob + BANK_HID * harm_per_bank + h];
                        for (int f = 0; f < harm_per_bank; ++f)
                            s += params[ob + h * harm_per_bank + f] * fb[f];
                        sc.bhid[b * BANK_HID + h] = std::tanh(s);
                    }
                }
                for (int i = 0; i < D; ++i) {
                    double s = 0.0;
                    for (int h = 0; h < TOT_BANK_HID; ++h)
                        s += params[o_wmem + i * TOT_BANK_HID + h] * sc.bhid[h];
                    hmem[t * D + i] += s;
                }
            }
        } else if (arm == Arm::SwTfSelectiveLRU) {
            lru_cache.resize(T);
            hmem = h1b;
            double zre[8]{}, zim[8]{};
            const int o_w1 = off_side + 8 * (5 * (D + 1));
            const int o_b1 = o_w1 + 16 * 16;
            const int o_w2 = o_b1 + 16;

            for (int t = 0; t < T; ++t) {
                auto& sc = lru_cache[t];
                rms_fwd(&h1b[t * D], &params[off_rmsm], sc.xn, sc.ir);
                for (int c = 0; c < 8; ++c) {
                    sc.z_pre_re[c] = zre[c]; sc.z_pre_im[c] = zim[c];
                    int base = off_side + c * (5 * (D + 1));
                    double su = params[base + D], sr = params[base + 2 * D + 1];
                    double som = params[base + 3 * D + 2], sbre = params[base + 4 * D + 3], sbim = params[base + 5 * D + 4];
                    for (int j = 0; j < D; ++j) {
                        su += params[base + j] * sc.xn[j];
                        sr += params[base + (D + 1) + j] * sc.xn[j];
                        som += params[base + 2 * (D + 1) + j] * sc.xn[j];
                        sbre += params[base + 3 * (D + 1) + j] * sc.xn[j];
                        sbim += params[base + 4 * (D + 1) + j] * sc.xn[j];
                    }
                    double u = sigmoid(su), r_sig = sigmoid(sr);
                    double r_eff = 1.0 - u * (1.0 - r_sig);
                    double om = u * som;
                    double co = std::cos(om), si = std::sin(om);
                    double nre = r_eff * (co * zre[c] - si * zim[c]) + u * sbre;
                    double nim = r_eff * (si * zre[c] + co * zim[c]) + u * sbim;
                    if (emode == EvalMode::BF16State) { nre = quantize_bf16(nre); nim = quantize_bf16(nim); }
                    zre[c] = nre; zim[c] = nim;
                    sc.u[c] = u; sc.r_sig[c] = r_sig; sc.r_eff[c] = r_eff;
                    sc.om_raw[c] = som; sc.c[c] = co; sc.s[c] = si;
                    sc.bre_raw[c] = sbre; sc.bim_raw[c] = sbim;
                    sc.feat[2 * c] = nre; sc.feat[2 * c + 1] = nim;
                }
                for (int h = 0; h < 16; ++h) {
                    double s = params[o_b1 + h];
                    for (int f = 0; f < 16; ++f) s += params[o_w1 + h * 16 + f] * sc.feat[f];
                    sc.hid[h] = std::tanh(s);
                }
                for (int i = 0; i < D; ++i) {
                    double s = 0.0;
                    for (int h = 0; h < 16; ++h) s += params[o_w2 + i * 16 + h] * sc.hid[h];
                    hmem[t * D + i] += s;
                }
            }
        } else {
            hmem = h1b;
        }

        if (arm != Arm::CoprimeNoTf) attn_f(T, win, off_rms2a, off_wq2, off_wk2, off_wv2, off_wo2, off_rel2, hmem, h2a, ac2, sv);
        else h2a = hmem;
        ffn_f(T, ffn2_dim, off_rms2b, off_w1_2, off_b1_2, off_w2_2, off_b2_2, h2a, h2b, fc2);

        std::vector<double> xnf(T * D, 0.0), irf(T, 0.0), dl(T, 0.0);
        double loss = 0.0;
        for (int t = 0; t < T; ++t) {
            rms_fwd(&h2b[t * D], &params[off_rmsf], &xnf[t * D], irf[t]);
            double lg = params[off_bcls];
            for (int i = 0; i < D; ++i) lg += params[off_wcls + i] * xnf[t * D + i];
            if (preds) (*preds)[t] = int(lg >= 0.0);
            if (seq.w[t] > 0.0) {
                double pr = std::clamp(sigmoid(lg), 1e-12, 1.0 - 1e-12);
                loss += seq.w[t] * (-(seq.y[t] ? std::log(pr) : std::log(1.0 - pr)));
                dl[t] = seq.w[t] * (pr - double(seq.y[t]));
            }
        }
        if (!grad) return loss;

        std::vector<double> dh2b(T * D, 0.0), dh2a, dhmem, dh1b, dh1a, dh0;
        for (int t = 0; t < T; ++t) {
            if (dl[t] == 0.0) continue;
            (*grad)[off_bcls] += dl[t];
            double dxnf[D]{};
            for (int i = 0; i < D; ++i) {
                (*grad)[off_wcls + i] += dl[t] * xnf[t * D + i];
                dxnf[i] = dl[t] * params[off_wcls + i];
            }
            rms_bwd(&h2b[t * D], &params[off_rmsf], irf[t], dxnf, &dh2b[t * D], &(*grad)[off_rmsf]);
        }

        ffn_b(T, ffn2_dim, off_rms2b, off_w1_2, off_b1_2, off_w2_2, off_b2_2, h2a, fc2, dh2b, dh2a, *grad);
        if (arm != Arm::CoprimeNoTf) attn_b(T, win, off_rms2a, off_wq2, off_wk2, off_wv2, off_wo2, off_rel2, hmem, ac2, dh2a, dhmem, *grad);
        else dhmem = dh2a;

        if (has_circ_gate) {
            dh1b = dhmem;
            const int o_banks = off_side + NBANKS * 4 * (D + 1);
            const int o_wmem = o_banks + NBANKS * (BANK_HID * harm_per_bank + BANK_HID);
            double dth_next[NRINGS]{};

            for (int t = T - 1; t >= 0; --t) {
                const auto& sc = cg_cache[t];
                double dbhid[TOT_BANK_HID]{}, dfeat[NBANKS * 24]{};
                for (int i = 0; i < D; ++i) {
                    double g = dhmem[t * D + i];
                    for (int h = 0; h < TOT_BANK_HID; ++h) {
                        (*grad)[o_wmem + i * TOT_BANK_HID + h] += g * sc.bhid[h];
                        dbhid[h] += g * params[o_wmem + i * TOT_BANK_HID + h];
                    }
                }
                for (int b = 0; b < NBANKS; ++b) {
                    int ob = o_banks + b * (BANK_HID * harm_per_bank + BANK_HID);
                    const double* fb = &sc.feat[b * harm_per_bank];
                    for (int h = 0; h < BANK_HID; ++h) {
                        double th = sc.bhid[b * BANK_HID + h];
                        double ds = dbhid[b * BANK_HID + h] * (1.0 - th * th);
                        (*grad)[ob + BANK_HID * harm_per_bank + h] += ds;
                        for (int f = 0; f < harm_per_bank; ++f) {
                            (*grad)[ob + h * harm_per_bank + f] += ds * fb[f];
                            dfeat[b * harm_per_bank + f] += ds * params[ob + h * harm_per_bank + f];
                        }
                    }
                }
                double dxn[D]{};
                for (int b = 0; b < NBANKS; ++b) {
                    double dpa[4]{};
                    double p_pos = sc.pa[b][0], p_neg = sc.pa[b][1], p_nop = sc.pa[b][2];
                    int f_idx = b * harm_per_bank;
                    for (int m = 0; m < 4; ++m) {
                        int c = b * 4 + m, p = moduli[m];
                        double dth = dth_next[c];
                        int h_lim = (p - 1) / 2;
                        for (int h = 1; h <= h_lim; ++h) {
                            double dfc = dfeat[f_idx++], dfs = dfeat[f_idx++];
                            dth += dfc * (-double(h) * std::sin(double(h) * sc.th[c])) +
                                   dfs * (double(h) * std::cos(double(h) * sc.th[c]));
                        }
                        if (p % 2 == 0) {
                            double dfc = dfeat[f_idx++];
                            int hn = p / 2;
                            dth += dfc * (-double(hn) * std::sin(double(hn) * sc.th[c]));
                        }
                        double dtr = dth * (1.0 - eb * std::cos(double(p) * sc.th_raw[c]));
                        double r2 = sc.ux[c] * sc.ux[c] + sc.uy[c] * sc.uy[c];
                        double dux = r2 > 1e-12 ? dtr * (-sc.uy[c] / r2) : 0.0;
                        double duy = r2 > 1e-12 ? dtr * (sc.ux[c] / r2) : 0.0;
                        double tin = sc.th_in[c], step = 2.0 * kPi / double(p);
                        double cp = std::cos(tin + step), sp = std::sin(tin + step);
                        double cm = std::cos(tin - step), sm = std::sin(tin - step);
                        double c0 = std::cos(tin), s0 = std::sin(tin);

                        dpa[0] += dux * cp + duy * sp;
                        dpa[1] += dux * cm + duy * sm;
                        dpa[2] += dux * c0 + duy * s0;
                        dpa[3] += dux;

                        dth_next[c] = dux * (-p_pos * sp - p_neg * sm - p_nop * s0) +
                                      duy * ( p_pos * cp + p_neg * cm + p_nop * c0);
                    }
                    double sum_p_dp = 0.0;
                    for (int a = 0; a < 4; ++a) sum_p_dp += sc.pa[b][a] * dpa[a];
                    for (int a = 0; a < 4; ++a) {
                        double dlg = (sc.pa[b][a] * (dpa[a] - sum_p_dp)) / etau;
                        int base = off_side + (b * 4 + a) * (D + 1);
                        (*grad)[base + D] += dlg;
                        for (int j = 0; j < D; ++j) {
                            (*grad)[base + j] += dlg * sc.xn[j];
                            dxn[j] += dlg * params[base + j];
                        }
                    }
                }
                rms_bwd(&h1b[t * D], &params[off_rmsm], sc.ir, dxn, &dh1b[t * D], &(*grad)[off_rmsm]);
            }
        } else if (arm == Arm::SwTfCoprimeNoGate) {
            dh1b = dhmem;
            const int o_banks = off_side + NBANKS * 2 * (D + 1);
            const int o_wmem = o_banks + NBANKS * (BANK_HID * harm_per_bank + BANK_HID);
            double dth_next[NRINGS]{};

            for (int t = T - 1; t >= 0; --t) {
                const auto& sc = ng_cache[t];
                double dbhid[TOT_BANK_HID]{}, dfeat[NBANKS * 24]{};
                for (int i = 0; i < D; ++i) {
                    double g = dhmem[t * D + i];
                    for (int h = 0; h < TOT_BANK_HID; ++h) {
                        (*grad)[o_wmem + i * TOT_BANK_HID + h] += g * sc.bhid[h];
                        dbhid[h] += g * params[o_wmem + i * TOT_BANK_HID + h];
                    }
                }
                for (int b = 0; b < NBANKS; ++b) {
                    int ob = o_banks + b * (BANK_HID * harm_per_bank + BANK_HID);
                    const double* fb = &sc.feat[b * harm_per_bank];
                    for (int h = 0; h < BANK_HID; ++h) {
                        double th = sc.bhid[b * BANK_HID + h];
                        double ds = dbhid[b * BANK_HID + h] * (1.0 - th * th);
                        (*grad)[ob + BANK_HID * harm_per_bank + h] += ds;
                        for (int f = 0; f < harm_per_bank; ++f) {
                            (*grad)[ob + h * harm_per_bank + f] += ds * fb[f];
                            dfeat[b * harm_per_bank + f] += ds * params[ob + h * harm_per_bank + f];
                        }
                    }
                }
                double dxn[D]{};
                for (int b = 0; b < NBANKS; ++b) {
                    double dsd = 0.0, dg_b = 0.0, g = sc.g[b];
                    int f_idx = b * harm_per_bank;
                    for (int m = 0; m < 4; ++m) {
                        int c = b * 4 + m, p = moduli[m];
                        double dth = dth_next[c];
                        for (int h = 1; h <= (p - 1) / 2; ++h) {
                            double dfc = dfeat[f_idx++], dfs = dfeat[f_idx++];
                            dth += dfc * (-double(h) * std::sin(double(h) * sc.th[c])) +
                                   dfs * (double(h) * std::cos(double(h) * sc.th[c]));
                        }
                        double dtr = dth * (1.0 - beta * std::cos(double(p) * sc.th_raw[c]));
                        double r2 = sc.ux[c] * sc.ux[c] + sc.uy[c] * sc.uy[c];
                        double dux = r2 > 1e-12 ? dtr * (-sc.uy[c] / r2) : 0.0;
                        double duy = r2 > 1e-12 ? dtr * (sc.ux[c] / r2) : 0.0;
                        double cr = std::cos(sc.rot[c]), sr = std::sin(sc.rot[c]);
                        dg_b += dux * (1.0 - cr) + duy * (-sr);
                        double drot = (1.0 - g) * (-sr * dux + cr * duy);
                        dth_next[c] = drot;
                        dsd += drot * (2.0 * kPi / double(p));
                    }
                    int base = off_side + b * 2 * (D + 1);
                    double dsg = dg_b * g * (1.0 - g);
                    (*grad)[base + D] += dsd;
                    (*grad)[base + 2 * D + 1] += dsg;
                    for (int j = 0; j < D; ++j) {
                        (*grad)[base + j] += dsd * sc.xn[j];
                        (*grad)[base + (D + 1) + j] += dsg * sc.xn[j];
                        dxn[j] += dsd * params[base + j] + dsg * params[base + (D + 1) + j];
                    }
                }
                rms_bwd(&h1b[t * D], &params[off_rmsm], sc.ir, dxn, &dh1b[t * D], &(*grad)[off_rmsm]);
            }
        } else if (arm == Arm::SwTfSelectiveLRU) {
            dh1b = dhmem;
            const int o_w1 = off_side + 8 * (5 * (D + 1));
            const int o_b1 = o_w1 + 16 * 16;
            const int o_w2 = o_b1 + 16;
            double dzre[8]{}, dzim[8]{};

            for (int t = T - 1; t >= 0; --t) {
                const auto& sc = lru_cache[t];
                double dhid[16]{}, dfeat[16]{};
                for (int i = 0; i < D; ++i) {
                    double g = dhmem[t * D + i];
                    for (int h = 0; h < 16; ++h) {
                        (*grad)[o_w2 + i * 16 + h] += g * sc.hid[h];
                        dhid[h] += g * params[o_w2 + i * 16 + h];
                    }
                }
                for (int h = 0; h < 16; ++h) {
                    double ds = dhid[h] * (1.0 - sc.hid[h] * sc.hid[h]);
                    (*grad)[o_b1 + h] += ds;
                    for (int f = 0; f < 16; ++f) {
                        (*grad)[o_w1 + h * 16 + f] += ds * sc.feat[f];
                        dfeat[f] += ds * params[o_w1 + h * 16 + f];
                    }
                }
                double dxn[D]{};
                for (int c = 0; c < 8; ++c) {
                    int base = off_side + c * (5 * (D + 1));
                    double gre = dzre[c] + dfeat[2 * c], gim = dzim[c] + dfeat[2 * c + 1];
                    double pre = sc.z_pre_re[c], pim = sc.z_pre_im[c];
                    double co = sc.c[c], si = sc.s[c];
                    double rot_re = co * pre - si * pim, rot_im = si * pre + co * pim;

                    double dr_eff = gre * rot_re + gim * rot_im;
                    double dom = sc.r_eff[c] * (gre * (-si * pre - co * pim) + gim * (co * pre - si * pim));
                    double du = dr_eff * (-(1.0 - sc.r_sig[c])) + dom * sc.om_raw[c] +
                                gre * sc.bre_raw[c] + gim * sc.bim_raw[c];
                    double dsu = du * sc.u[c] * (1.0 - sc.u[c]);
                    double dsr = dr_eff * sc.u[c] * sc.r_sig[c] * (1.0 - sc.r_sig[c]);
                    double dsom = dom * sc.u[c], dsbre = gre * sc.u[c], dsbim = gim * sc.u[c];

                    (*grad)[base + D] += dsu; (*grad)[base + 2 * D + 1] += dsr;
                    (*grad)[base + 3 * D + 2] += dsom; (*grad)[base + 4 * D + 3] += dsbre;
                    (*grad)[base + 5 * D + 4] += dsbim;
                    for (int j = 0; j < D; ++j) {
                        (*grad)[base + j] += dsu * sc.xn[j];
                        (*grad)[base + (D + 1) + j] += dsr * sc.xn[j];
                        (*grad)[base + 2 * (D + 1) + j] += dsom * sc.xn[j];
                        (*grad)[base + 3 * (D + 1) + j] += dsbre * sc.xn[j];
                        (*grad)[base + 4 * (D + 1) + j] += dsbim * sc.xn[j];
                        dxn[j] += dsu * params[base + j] + dsr * params[base + (D + 1) + j] +
                                  dsom * params[base + 2 * (D + 1) + j] + dsbre * params[base + 3 * (D + 1) + j] +
                                  dsbim * params[base + 4 * (D + 1) + j];
                    }
                    dzre[c] = sc.r_eff[c] * (co * gre + si * gim);
                    dzim[c] = sc.r_eff[c] * (-si * gre + co * gim);
                }
                rms_bwd(&h1b[t * D], &params[off_rmsm], sc.ir, dxn, &dh1b[t * D], &(*grad)[off_rmsm]);
            }
        } else {
            dh1b = dhmem;
        }

        ffn_b(T, FFN, off_rms1b, off_w1_1, off_b1_1, off_w2_1, off_b2_1, h1a, fc1, dh1b, dh1a, *grad);
        if (arm != Arm::CoprimeNoTf) attn_b(T, win, off_rms1a, off_wq1, off_wk1, off_wv1, off_wo1, off_rel1, h0, ac1, dh1a, dh0, *grad);
        else dh0 = dh1a;

        for (int t = 0; t < T; ++t) {
            int v = seq.tok[t];
            for (int i = 0; i < D; ++i) (*grad)[off_emb + v * D + i] += dh0[t * D + i];
        }
        return loss;
    }
};

// Shortcut-free training sequence generator (|C| <= 24, gap >= 10..14 > WIN=8).
Seq make_train_seq(std::mt19937& rng, int max_d, int gap) {
    Seq s;
    auto push_dist = [&]() {
        unsigned r = rng() % 100;
        if (r < 78) s.tok.push_back(7 + int(rng() % 17));
        else if (r < 86) s.tok.push_back(3);
        else if (r < 95) s.tok.push_back(5 + int(rng() & 1));
        else { s.tok.push_back(int(rng() % 3)); s.tok.push_back(7 + int(rng() % 17)); }
    };
    auto safe = [&]() { if (!s.tok.empty() && s.tok.back() == 3) s.tok.push_back(7 + int(rng() % 17)); };
    auto pad = [&](int n) { for (int i = 0; i < n; ++i) s.tok.push_back(7 + int(rng() % 17)); };

    if ((rng() % 100) < 38) {
        // Explicit local-order VOID contrast episodes across a distractor gap > WIN
        for (int r : {0, 1}) {
            if (rng() & 1) {
                int nv = 1 + int(rng() % 2);
                for (int k = 0; k < nv; ++k) {
                    s.tok.push_back(3); s.tok.push_back(int(rng() & 1)); s.tok.push_back(5 + r);
                    push_dist();
                }
                pad(gap);
                s.tok.push_back(4); s.tok.push_back(5 + r);  // stays 0 -> label 1
                safe(); s.tok.push_back(int(rng() & 1)); s.tok.push_back(5 + r); s.tok.push_back(3);
                pad(gap);
                s.tok.push_back(4); s.tok.push_back(5 + r);  // +-1 -> label 0
            } else {
                safe(); s.tok.push_back(int(rng() & 1)); s.tok.push_back(5 + r);
                s.tok.push_back(3); s.tok.push_back(2); s.tok.push_back(5 + r);  // VOID CLR
                pad(gap);
                s.tok.push_back(4); s.tok.push_back(5 + r);  // still non-zero -> label 0
                safe(); s.tok.push_back(2); s.tok.push_back(5 + r);              // real CLR
                pad(gap);
                s.tok.push_back(4); s.tok.push_back(5 + r);  // zero -> label 1
            }
        }
        label_sequence(s);
        return s;
    }

    int d[2] = {0, 0}, dir[2] = {int(rng() & 1), int(rng() & 1)};
    for (int r : {0, 1}) d[r] = ((rng() % 100) < 35) ? 0 : (1 + int(rng() % std::max(1, max_d)));
    if (d[0] == 0 && d[1] == 0) d[rng() & 1] = 1 + int(rng() % std::max(1, max_d));

    for (int r : {0, 1}) {
        if (d[r] == 0) {
            s.tok.push_back(3); s.tok.push_back(int(rng() & 1)); s.tok.push_back(5 + r);
            push_dist();
        }
    }
    int c[2] = {0, 0};
    while (c[0] < d[0] || c[1] < d[1]) {
        if ((rng() % 3) == 0) push_dist();
        if ((rng() % 5) == 0) {
            s.tok.push_back(3); s.tok.push_back(int(rng() % 3)); s.tok.push_back(5 + int(rng() & 1));
        }
        int p = (c[0] < d[0] && (c[1] >= d[1] || (rng() & 1))) ? 0 : 1;
        safe(); s.tok.push_back(dir[p]); s.tok.push_back(5 + p); ++c[p];
        if ((rng() % 4) == 0) s.tok.push_back(3);
    }
    pad(gap);
    s.tok.push_back(4); s.tok.push_back(5);
    s.tok.push_back(4); s.tok.push_back(6);

    for (int r : {0, 1}) {
        if (d[r] > 0) {
            if ((rng() % 100) < 75) {
                if ((rng() % 4) == 0) { safe(); s.tok.push_back(2); s.tok.push_back(5 + r); }
                else {
                    for (int i = 0; i < d[r]; ++i) {
                        if ((rng() % 4) == 0) push_dist();
                        safe(); s.tok.push_back(1 - dir[r]); s.tok.push_back(5 + r);
                    }
                }
            } else {
                s.tok.push_back(3); s.tok.push_back(2); s.tok.push_back(5 + r);
            }
        } else if (rng() & 1) {
            int so = 1 + int(rng() % std::max(1, max_d / 2)), dr = int(rng() & 1);
            for (int i = 0; i < so; ++i) { safe(); s.tok.push_back(dr); s.tok.push_back(5 + r); }
        }
    }
    pad(gap);
    s.tok.push_back(4); s.tok.push_back(5);
    s.tok.push_back(4); s.tok.push_back(6);
    label_sequence(s);
    return s;
}

void train_model(Model& m, unsigned data_seed) {
    std::mt19937 rng(data_seed);
    std::vector<double> m1(m.params.size(), 0.0), m2(m.params.size(), 0.0), g(m.params.size(), 0.0);
    constexpr int steps = 3800;
    constexpr int bs = 16;
    constexpr double base_lr = 0.008;

    for (int step = 1; step <= steps; ++step) {
        double frac = double(step - 1) / double(steps - 1);
        int max_d = (frac < 0.20) ? 2 : ((frac < 0.45) ? 8 : 24);
        int gap = (frac < 0.25) ? 10 : 14;
        double beta = (frac >= 0.45) ? (0.95 * std::min(1.0, (frac - 0.45) / 0.40)) : 0.0;
        double tau = (frac < 0.58) ? 1.0 : std::pow(0.06, (frac - 0.58) / 0.42);

        std::fill(g.begin(), g.end(), 0.0);
        for (int b = 0; b < bs; ++b) {
            Seq s = make_train_seq(rng, max_d, gap);
            m.forward_backward(s, beta, tau, &g);
        }
        for (double& x : g) x /= double(bs);
        double gn2 = 0.0;
        for (double x : g) gn2 += x * x;
        double clip = (gn2 > 4.0) ? (2.0 / std::sqrt(gn2)) : 1.0;
        double lr = base_lr * (0.04 + 0.96 * 0.5 * (1.0 + std::cos(kPi * frac)));
        double bc1 = 1.0 - std::pow(0.9, double(step)), bc2 = 1.0 - std::pow(0.999, double(step));
        for (size_t i = 0; i < m.params.size(); ++i) {
            double gi = g[i] * clip;
            m1[i] = 0.9 * m1[i] + 0.1 * gi;
            m2[i] = 0.999 * m2[i] + 0.001 * gi * gi;
            m.params[i] -= lr * (m1[i] / bc1) / (std::sqrt(m2[i] / bc2) + 1e-8);
        }
    }
}

// Suite 1: Zero-shot CRT Count Horizon (trained |C| <= 24 -> test D up to 1155, pure multi-register + gap > WIN)
double eval_horizon(const Model& m, int depth, EvalMode emode) {
    std::mt19937 rng(7000 + depth);
    int cp = 0, tp = 0, cn = 0, tn = 0;
    for (int r : {0, 1}) {
        int other = 1 - r;
        for (int dir : {0, 1}) {
            Seq s;
            // Perturb non-target register so multi-bank demultiplexing is strictly tested!
            s.tok.push_back(dir); s.tok.push_back(5 + other);
            s.tok.push_back(dir); s.tok.push_back(5 + other);
            for (int i = 0; i < depth; ++i) {
                s.tok.push_back(dir); s.tok.push_back(5 + r);
            }
            for (int d = 0; d < 16; ++d) s.tok.push_back(7 + int(rng() % 17));
            s.tok.push_back(4); s.tok.push_back(5 + r);
            int qn = int(s.tok.size()) - 1;

            for (int i = 0; i < depth; ++i) {
                s.tok.push_back(1 - dir); s.tok.push_back(5 + r);
            }
            for (int d = 0; d < 16; ++d) s.tok.push_back(7 + int(rng() % 17));
            s.tok.push_back(4); s.tok.push_back(5 + r);
            int qp = int(s.tok.size()) - 1;

            label_sequence(s);
            std::vector<int> pr;
            m.forward_backward(s, 0.95, 0.06, nullptr, &pr, emode);
            ++tn; if (pr[qn] == 0) ++cn;
            ++tp; if (pr[qp] == 1) ++cp;
        }
    }
    return 0.5 * (double(cp) / tp + double(cn) / tn);
}

// Suite 2: Long-Context Continuous Distractor Desert (span in {16, 256, 1000, 4000} background chatter tokens!)
double eval_distractor_desert(const Model& m, int span, EvalMode emode) {
    std::mt19937 rng(8100 + span);
    int cp = 0, tp = 0, cn = 0, tn = 0;
    for (int r : {0, 1}) {
        for (int dir : {0, 1}) {
            Seq s;
            for (int i = 0; i < 14; ++i) {
                s.tok.push_back(dir); s.tok.push_back(5 + r);
                s.tok.push_back(7 + int(rng() % 17));
            }
            for (int i = 0; i < span; ++i) s.tok.push_back(7 + int(rng() % 17));
            s.tok.push_back(4); s.tok.push_back(5 + r);
            int qn = int(s.tok.size()) - 1;

            for (int i = 0; i < 14; ++i) {
                s.tok.push_back(1 - dir); s.tok.push_back(5 + r);
                s.tok.push_back(7 + int(rng() % 17));
            }
            for (int i = 0; i < span; ++i) s.tok.push_back(7 + int(rng() % 17));
            s.tok.push_back(4); s.tok.push_back(5 + r);
            int qp = int(s.tok.size()) - 1;

            label_sequence(s);
            std::vector<int> pr;
            m.forward_backward(s, 0.95, 0.06, nullptr, &pr, emode);
            ++tn; if (pr[qn] == 0) ++cn;
            ++tp; if (pr[qp] == 1) ++cp;
        }
    }
    return 0.5 * (double(cp) / tp + double(cn) / tn);
}

// Suite 3: Local Non-Commutative Order Disambiguation ([VOID, op, REG] vs [op, REG, VOID] across > WIN gap)
double eval_local_order(const Model& m, EvalMode emode) {
    std::mt19937 rng(4242);
    int cp = 0, tp = 0, cn = 0, tn = 0;
    for (int r : {0, 1}) {
        for (int tr = 0; tr < 12; ++tr) {
            Seq sp;
            for (int k = 0; k < 2; ++k) {
                sp.tok.push_back(3); sp.tok.push_back(k & 1); sp.tok.push_back(5 + r);
                sp.tok.push_back(7 + int(rng() % 17));
            }
            for (int i = 0; i < 16; ++i) sp.tok.push_back(7 + int(rng() % 17));
            sp.tok.push_back(4); sp.tok.push_back(5 + r);
            label_sequence(sp);
            std::vector<int> pr;
            m.forward_backward(sp, 0.95, 0.06, nullptr, &pr, emode);
            ++tp; if (pr.back() == 1) ++cp;

            Seq sn;
            sn.tok.push_back(7 + int(rng() % 17));
            sn.tok.push_back(tr & 1); sn.tok.push_back(5 + r); sn.tok.push_back(3);
            for (int i = 0; i < 16; ++i) sn.tok.push_back(7 + int(rng() % 17));
            sn.tok.push_back(4); sn.tok.push_back(5 + r);
            label_sequence(sn);
            m.forward_backward(sn, 0.95, 0.06, nullptr, &pr, emode);
            ++tn; if (pr.back() == 0) ++cn;
        }
    }
    return 0.5 * (double(cp) / tp + double(cn) / tn);
}

// Verify parallel prefix tree reduction of (m_t, k_t) monoid matches sequential AssocScan48b bit-for-bit!
void verify_associative_monoid_tree() {
    struct Monoid {
        int m;  // 0 = reset, 1 = keep
        int k;  // residue shift mod p
    };
    for (int p : {3, 5, 7, 11}) {
        auto compose = [p](Monoid left, Monoid right) -> Monoid {
            // Apply left (earlier) then right (later): f_R(f_L(s)) = m_R*(m_L*s + k_L) + k_R
            return {right.m * left.m, (right.m * left.k + right.k) % p};
        };
        std::mt19937 rng(123 + p);
        constexpr int N = 128;
        std::vector<Monoid> ops(N);
        int seq_state = 0;
        for (int t = 0; t < N; ++t) {
            int act = int(rng() & 3);
            if (act == 3) ops[t] = {0, 0};
            else if (act == 0) ops[t] = {1, 1};
            else if (act == 1) ops[t] = {1, p - 1};
            else ops[t] = {1, 0};
            seq_state = (ops[t].m * seq_state + ops[t].k) % p;
        }
        // Blelloch / parallel tree reduction
        std::vector<Monoid> tree = ops;
        for (int stride = 1; stride < N; stride <<= 1) {
            for (int i = 0; i + stride < N; i += 2 * stride) {
                tree[i] = compose(tree[i], tree[i + stride]);
            }
        }
        int par_state = tree[0].k % p;
        if (par_state != seq_state) throw std::logic_error("Parallel associative monoid mismatch");
    }
}

void self_test() {
    verify_associative_monoid_tree();
    Seq seq;
    seq.tok = {7, 0, 5, 3, 0, 5, 4, 5, 1, 5, 4, 5, 0, 6, 4, 6, 2, 6, 4, 6};
    label_sequence(seq);

    for (Arm arm : {Arm::SwTfCoprime, Arm::SwTfComposite, Arm::SwTfCoprimeNoSnap,
                    Arm::SwTfCoprimeNoGate, Arm::SwTfSelectiveLRU,
                    Arm::FullTfOnly, Arm::SwTfOnly, Arm::CoprimeNoTf}) {
        Model m(arm, 123);
        std::vector<double> ana(m.params.size(), 0.0);
        m.forward_backward(seq, 0.70, 0.50, &ana);

        constexpr double eps = 1e-6;
        for (size_t i = 0; i < m.params.size(); ++i) {
            double orig = m.params[i];
            m.params[i] = orig + eps;
            double lp = m.forward_backward(seq, 0.70, 0.50, nullptr);
            m.params[i] = orig - eps;
            double lm = m.forward_backward(seq, 0.70, 0.50, nullptr);
            m.params[i] = orig;
            double num = (lp - lm) / (2.0 * eps);
            double rel = std::abs(ana[i] - num) / std::max(1.0, std::abs(ana[i]) + std::abs(num));
            if (rel > 1e-5) {
                std::ostringstream err;
                err << "Gradient mismatch on " << arm_name(arm) << " param " << i
                    << ": ana=" << ana[i] << " num=" << num;
                throw std::logic_error(err.str());
            }
        }
    }
}

void run_all(const std::string& out_dir, int nthreads) {
    const std::string hor_path = out_dir + "/sidecar_horizon.csv";
    const std::string des_path = out_dir + "/sidecar_desert.csv";
    const std::string syn_path = out_dir + "/sidecar_syntax.csv";
    if (std::ifstream(hor_path).good() || std::ifstream(des_path).good() || std::ifstream(syn_path).good()) {
        throw std::runtime_error("Output CSV already exists in " + out_dir);
    }

    constexpr std::array<Arm, 8> arms{{
        Arm::SwTfCoprime, Arm::SwTfComposite, Arm::SwTfCoprimeNoSnap,
        Arm::SwTfCoprimeNoGate, Arm::SwTfSelectiveLRU,
        Arm::FullTfOnly, Arm::SwTfOnly, Arm::CoprimeNoTf
    }};
    constexpr int nseeds = 3;
    struct Item { Arm arm; int seed; Model model; };
    std::vector<Item> items;
    for (Arm a : arms) {
        for (int s = 0; s < nseeds; ++s) {
            items.push_back({a, s, Model(a, unsigned(500 + 37 * s))});
        }
    }

    {
        std::mutex mu;
        size_t idx = 0;
        auto worker = [&]() {
            while (true) {
                size_t my = 0;
                { std::lock_guard<std::mutex> lk(mu); if (idx >= items.size()) return; my = idx++; }
                train_model(items[my].model, unsigned(9100 + 101 * items[my].seed));
            }
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < std::min(nthreads, int(items.size())); ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    const std::vector<int> depths = {18, 24, 72, 144, 240, 500, 720, 1000, 1154, 1155};
    std::ofstream hout(hor_path);
    hout << "arm,params,seed,mode,depth,in_train_range,balanced_acc\n";
    hout << std::fixed << std::setprecision(4);
    for (const auto& it : items) {
        std::vector<std::pair<const char*, EvalMode>> modes = {{"fp32", EvalMode::FP32}};
        if (it.arm == Arm::SwTfCoprime || it.arm == Arm::SwTfComposite) {
            modes.emplace_back("bf16_state", EvalMode::BF16State);
            modes.emplace_back("int_wells_48b", EvalMode::IntWells48b);
            modes.emplace_back("assoc_scan_48b", EvalMode::AssocScan48b);
        }
        for (auto [mname, em] : modes) {
            for (int d : depths) {
                hout << arm_name(it.arm) << ',' << it.model.params.size() << ','
                     << it.seed << ',' << mname << ',' << d << ','
                     << int(d <= 24) << ',' << eval_horizon(it.model, d, em) << '\n';
            }
        }
    }
    hout.close();

    const std::vector<int> spans = {16, 256, 1000, 4000};
    std::ofstream dout(des_path);
    dout << "arm,params,seed,mode,distractor_span,balanced_acc\n";
    dout << std::fixed << std::setprecision(4);
    for (const auto& it : items) {
        std::vector<std::pair<const char*, EvalMode>> modes = {{"fp32", EvalMode::FP32}};
        if (it.arm == Arm::SwTfCoprime || it.arm == Arm::SwTfComposite) {
            modes.emplace_back("bf16_state", EvalMode::BF16State);
            modes.emplace_back("assoc_scan_48b", EvalMode::AssocScan48b);
        }
        for (auto [mname, em] : modes) {
            for (int sp : spans) {
                dout << arm_name(it.arm) << ',' << it.model.params.size() << ','
                     << it.seed << ',' << mname << ',' << sp << ','
                     << eval_distractor_desert(it.model, sp, em) << '\n';
            }
        }
    }
    dout.close();

    std::ofstream sout(syn_path);
    sout << "arm,params,seed,mode,balanced_acc\n";
    sout << std::fixed << std::setprecision(4);
    for (const auto& it : items) {
        std::vector<std::pair<const char*, EvalMode>> modes = {{"fp32", EvalMode::FP32}};
        if (it.arm == Arm::SwTfCoprime) modes.emplace_back("assoc_scan_48b", EvalMode::AssocScan48b);
        for (auto [mname, em] : modes) {
            sout << arm_name(it.arm) << ',' << it.model.params.size() << ','
                 << it.seed << ',' << mname << ',' << eval_local_order(it.model, em) << '\n';
        }
    }
    sout.close();
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        self_test();
        std::cout << "ok\n";
        return 0;
    }
    if ((argc == 3 || argc == 4) && std::string(argv[1]) == "run") {
        int threads = (argc == 4) ? std::stoi(argv[3]) : 2;
        run_all(argv[2], std::max(1, threads));
        return 0;
    }
    std::cerr << "Usage:\n"
              << "  transformer_sidecar --self-test\n"
              << "  transformer_sidecar run OUT_DIR [threads=2]\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
