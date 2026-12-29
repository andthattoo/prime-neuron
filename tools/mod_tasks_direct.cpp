// Ten synchronous two-bit cells. Each modulus sees the same 126 nonempty
// strings through length six, with its own final-bit labels supplied on stdin.
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
constexpr int N = 10, E = N * N, V = E + 2 * N, B = V + N, PARAMS = B + 1;
constexpr int END = 1 << 7; // binary heap, empty word at 1, real words from 2
using Genome = std::array<int, PARAMS>;
using Terms = std::array<int, 5>;
using Labels = std::array<int, END>;
using Score = int (*)(const Genome&, const Labels&);
static_assert(PARAMS == 131 && (PARAMS + 1) * 5 < 1000000);

template <int P>
int errors(const Genome& a, const Labels& y) {
    int h[END][N];
    std::fill_n(h[1], N, 0);
    int wrong = 0;
    for (int k = 2; k < END; ++k) {
        int logit = a[B];
        for (int i = 0; i < N; ++i) {
            int s = a[E + 2*i + (k & 1)];
            for (int j = 0; j < N; ++j) s += a[N*i+j] * h[k/2][j];
            int r = s % P;
            if (r < 0) r += P;
            h[k][i] = r & 3;
            logit += a[V+i] * h[k][i];
        }
        wrong += ((logit >= 0) != y[k]);
    }
    return wrong;
}

Score scorer(int p) {
    switch (p) {
        case 5: return errors<5>;
        case 7: return errors<7>;
        case 11: return errors<11>;
        case 13: return errors<13>;
        case 17: return errors<17>;
        default: throw std::invalid_argument("Unsupported modulus");
    }
}

struct Search {
    int fields;
    std::array<Score,5> scores{};
    std::array<Labels,5> labels{};
    std::mt19937 rng;

    int pick(int n) { return int(rng() % n); }
    int draw() { return pick(2) ? pick(256)-128 : pick(9)-4; }
    int loss(const Genome& g, Terms& terms) const {
        int total = 0;
        for (int j = 0; j < fields; ++j) {
            terms[j] = scores[j](g, labels[j]);
            total += terms[j];
        }
        return total;
    }

    // Reproduce the initialization, edits and tie rule in mod_search.cpp.
    Genome init() {
        Genome g{};
        for (int i=0; i<E; ++i) if (pick(100)<8) g[i]=draw();
        for (int i=E; i<V; ++i) g[i]=draw();
        for (int i=V; i<B; ++i) if (pick(2)) g[i]=pick(7)-3;
        g[B]=pick(17)-8;
        return g;
    }
    void mutate(Genome& g) {
        int n = pick(10)<8 ? 1 : 2+pick(3);
        for (int m=0; m<n; ++m) {
            int t=pick(10);
            int i=t<4 ? pick(E) : (t<7 ? E+pick(V-E) : (t==9 ? B : V+pick(N)));
            int old=g[i], v=old;
            while (v == old) {
                switch (pick(6)) {
                    case 0: case 1: v=0; break;
                    case 2: case 3: v=std::clamp(old+(pick(2)?1:-1),-128,127); break;
                    case 4: v=pick(9)-4; break;
                    default: v=pick(256)-128;
                }
            }
            g[i]=v;
        }
    }

    void run(int budget, int restart) {
        Genome current{}, best{};
        Terms terms{}, trial{}, best_terms{};
        int cur=0, best_loss=fields*(END-2)+1, best_at=0;
        int moves=0, improves=0, conflict=0, accepted=0, traded=0;
        auto start = std::chrono::steady_clock::now();
        for (int i=1; i<=budget; i++) {
            if ((i-1)%restart == 0) {
                current=init();
                cur=loss(current, terms);
            } else {
                Genome proposal=current;
                mutate(proposal);
                int e=loss(proposal, trial);
                bool better=false, worse=false;
                for (int j=0; j<fields; ++j) {
                    better |= trial[j] < terms[j];
                    worse |= trial[j] > terms[j];
                }
                ++moves;
                improves += better;
                conflict += better && worse;
                if (e < cur || (e == cur && pick(5)==0 &&
                    std::count(proposal.begin(),proposal.begin()+E,0) >=
                    std::count(current.begin(),current.begin()+E,0))) {
                    if (e < cur) { ++accepted; traded += worse; }
                    current=proposal;
                    cur=e;
                    terms=trial;
                }
            }
            if (cur < best_loss) {
                best=current;
                best_loss=cur;
                best_terms=terms;
                best_at=i;
            }
            if (i==budget || !best_loss) {
                double s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now()-start).count();
                std::cout<<i<<' '<<best_at<<' '<<s<<' '<<moves<<' '<<improves
                         <<' '<<conflict<<' '<<accepted<<' '<<traded;
                for (int j=0; j<fields; ++j) std::cout<<' '<<best_terms[j];
                for (int w:best) std::cout<<' '<<w;
                std::cout<<'\n';
                return;
            }
        }
    }
};
} // namespace

int main(int argc,char** argv) {
    if (argc!=5 && argc!=9) return 1;
    Search s;
    s.fields=argc-4;
    s.rng.seed(std::stoul(argv[1]));
    int budget=std::stoi(argv[2]), restart=std::stoi(argv[3]);
    if (budget < 1 || restart < 1) return 2;
    for (int j=0; j<s.fields; ++j) {
        s.scores[j]=scorer(std::stoi(argv[j+4]));
        for (int k=2; k<END; ++k) {
            int target;
            if (!(std::cin>>target) || (target!=0 && target!=1)) return 3;
            s.labels[j][k]=target;
        }
    }
    s.run(budget,restart);
}
