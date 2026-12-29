// Integer hill climbing using only whole-string totals. No validation access.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

constexpr int N = 10, E = N*N, V = E + N*2, B = V+N, PARAMS = B+1;
using Genome = array<int, PARAMS>;
using State = array<int, N>;

struct Node {
    int parent = 0, token = 0, target = -1;
    int child[2] = {0,0};
    State h{};
    int count = 0;
};

vector<Node> tree(1);
void insert_word(const string& word, int target) {
    int i=0;
    for(char c:word) {
        int x = c-'0';
        if(x<0 || x>1) throw invalid_argument("binary token expected");
        if(!tree[i].child[x]) {
            tree[i].child[x] = tree.size();
            tree.push_back(Node{i,x});
        }
        i = tree[i].child[x];
    }
    if(target<0 || tree[i].target!=-1) throw invalid_argument("bad target or duplicate");
    tree[i].target = target;
}

// Sum of absolute final count errors over the complete training trie.
// Every modulus sees the SAME candidate before the accept/reject decision.
template<int P>
int score(const Genome &a) {
    int error = 0;
    for(size_t k=1;k<tree.size();++k) {
        Node &z = tree[k];
        const Node &prev = tree[z.parent];
        int logit = a[B];
        for(int i=0;i<N;i++) {
            int s = a[E+i*2+z.token];
            for(int j=0;j<N;j++) s += a[i*N+j]*prev.h[j];
            if constexpr(P==0) z.h[i] = clamp(s,0,3);
            else {
                int r=s%P;
                if(r<0) r+=P;
                z.h[i] = r & 3;
            }
            logit += a[V+i] * z.h[i];
        }
        z.count = prev.count+(logit>=0);
        if(z.target>=0) error+=abs(z.count-z.target);
    }
    return error;
}
using Score = int (*)(const Genome&);
Score get_score(int p) {
    switch(p) {
#define CHOICE(P) case P: return score<P>;
        CHOICE(0) CHOICE(5) CHOICE(7) CHOICE(11) CHOICE(13) CHOICE(17)
        CHOICE(6) CHOICE(9) CHOICE(10) CHOICE(14) CHOICE(15)
#undef CHOICE
        default: throw invalid_argument("unsupported modulus");
    }
}

struct Search {
    vector<Score> scores;
    mt19937 rng;
    int pick(int n) {return int(rng()%n);}
    int draw() {return pick(2)?pick(256)-128:pick(9)-4;}
    using Terms = array<int,5>;
    int loss(const Genome &g, Terms &terms) {
        int cost=0;
        for(size_t j=0; j<scores.size(); ++j) cost+=(terms[j]=scores[j](g));
        return cost;
    }
    Genome init() {
        Genome g{};
        for (int i=0;i<E;i++) if(pick(100)<8) g[i]=draw();
        for (int i=E;i<V;i++) g[i]=draw();
        for (int i=V;i<B;i++) if(pick(2)) g[i]=pick(7)-3;
        g[B]=pick(17)-8;
        return g;
    }
    void mutate(Genome &g) {
        int n=pick(10)<8 ? 1:2+pick(3);
        for(int m=0;m<n;m++) {
            int t=pick(10);
            int i=t<4?pick(E):(t<7? E+pick(V-E):(t==9?B:V+pick(N)));
            int old=g[i], v=old;
            while(v==old) {
                switch(pick(6)) {
                    case 0:case 1: v=0; break;
                    case 2:case 3: v=clamp(old+(pick(2)?1:-1),-128,127); break;
                    case 4: v=pick(9)-4; break;
                    default: v=pick(256)-128;
                }
            }
            g[i]=v;
        }
    }
    void run(int budget, int snapshot, int restart) {
        Genome current{}, best{};
        int cur=0, best_loss=100000000, best_at=0;
        Terms terms{}, trial{};
        int moves=0, improves=0, conflict=0, accepted=0, traded=0;
        auto start=chrono::steady_clock::now();
        for(int i=1;i<=budget;i++) {
            if ((i-1)%restart==0) {
                current=init();
                cur=loss(current,terms);
            } else {
                Genome proposal=current;
                mutate(proposal);
                int e=loss(proposal, trial);
                bool better=false, worse=false;
                for(size_t j=0; j<scores.size(); j++) {
                    better |= trial[j] < terms[j];
                    worse |= trial[j] > terms[j];
                }
                moves++;
                improves+=better;
                conflict+=(better && worse);
                // Allow occasional neutral moves, with no extra recurrent edges on a tie.
                if (e<cur || (e==cur && pick(5)==0 &&
                        count(proposal.begin(),proposal.begin()+E,0)>=
                        count(current.begin(),current.begin()+E,0))) {
                    if(e<cur) {accepted++; traded+=worse;}
                    current=proposal;
                    cur=e;
                    terms=trial;
                }
            }
            if(cur<best_loss) {best=current; best_loss=cur; best_at=i;}
            if(i==snapshot || i==budget || !best_loss) {
                double s = chrono::duration<double>(chrono::steady_clock::now()-start).count();
                cout<<i<<' '<<best_loss<<' '<<best_at<<' '<<tree.size()-1<<' '<<s;
                cout<<' '<<moves<<' '<<improves<<' '<<conflict<<' '<<accepted<<' '<<traded;
                for(int w:best) cout<<' '<<w;
                cout<<'\n';
                if(!best_loss) break;
            }
        }
    }
};

int main(int argc,char**argv) {
    if(argc<6 || argc>10) return 1;
    string word;
    int target;
    while(cin>>word>>target) insert_word(word,target);
    if(tree.size()<2) return 2;
    Search s;
    s.rng.seed(stoul(argv[1]));
    for(int j=5;j<argc;j++) s.scores.push_back(get_score(stoi(argv[j])));
    if(PARAMS+36+s.scores.size()>999999) throw invalid_argument("parameter cap");
    s.run(stoi(argv[2]),stoi(argv[3]),stoi(argv[4]));
}
