// Exact partition counter for 3-stranger slide partitions (n <= 10).
// Computes:
//   1. Exact total legal partitions and exact sign-test counts (all-positive, miss-one).
//   2. Exact min/max partition sums for one-slide cost and two-slide cost.
//   3. For n <= 8 (or when branch-and-bound leaf budget permits), exact counts of partitions
//      meeting one <= th1, two <= th2, both (overlap), and intersections with all-positive,
//      using tight/loose rounding brackets to certify zero unresolved boundary cases.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>
using namespace std;

using u64 = uint64_t;
using i64 = int64_t;
constexpr i64 INF = numeric_limits<i64>::max() / 4;
constexpr u64 UNSET = numeric_limits<u64>::max();

struct Edge {
    i64 c1 = 0;
    i64 c2 = 0;
    bool win = false;
    bool seen = false;
};

struct State {
    u64 ways = UNSET;
    u64 all_win = 0;
    u64 miss_one = 0;
    u64 miss_two = 0;
    i64 lo1 = INF, hi1 = -INF;
    i64 lo2 = INF, hi2 = -INF;
};

static Edge edge_tbl[30][30][30];
static unsigned family_mask[30];
static int N_PAT = 0;
constexpr int WIDTH = 15;
static int rank_low[1 << WIDTH];
static int offset_tbl[11][1 << WIDTH];
static vector<State> dp_states[11];

static void build_index() {
    int hist[WIDTH + 1] = {};
    for (int u = 0; u < (1 << WIDTH); ++u) rank_low[u] = hist[__builtin_popcount(u)]++;
    for (int depth = 0; depth < N_PAT; ++depth) {
        int bits = 3 * N_PAT - depth;
        int req = 3 * (N_PAT - depth);
        int sz = 0;
        int hi_lim = 1 << max(0, bits - WIDTH);
        for (int hi = 0; hi < hi_lim; ++hi) {
            offset_tbl[depth][hi] = sz;
            int lo = req - __builtin_popcount(hi);
            if (lo >= 0 && lo <= WIDTH) sz += hist[lo];
        }
        dp_states[depth].assign(sz, State{});
    }
}

static inline State& get_state(unsigned mask, int depth) {
    unsigned z = mask >> depth;
    int idx = offset_tbl[depth][z >> WIDTH] + rank_low[z & ((1 << WIDTH) - 1)];
    return dp_states[depth][idx];
}

static State solve_dp(unsigned mask, int depth) {
    if (!mask) return State{1, 1, 0, 0, 0, 0, 0, 0};
    State& st = get_state(mask, depth);
    if (st.ways != UNSET) return st;
    State acc{0, 0, 0, 0, INF, -INF, INF, -INF};
    int i = __builtin_ctz(mask);
    unsigned rest = mask & (mask - 1);
    for (unsigned s1 = rest & ~family_mask[i]; s1; s1 &= s1 - 1) {
        int j = __builtin_ctz(s1);
        for (unsigned s2 = (s1 & (s1 - 1)) & ~family_mask[j]; s2; s2 &= s2 - 1) {
            int k = __builtin_ctz(s2);
            const Edge& e = edge_tbl[i][j][k];
            assert(e.seen);
            State r = solve_dp(rest ^ (1u << j) ^ (1u << k), depth + 1);
            if (!r.ways) continue;
            acc.ways += r.ways;
            if (e.win) {
                acc.all_win += r.all_win;
                acc.miss_one += r.miss_one;
                acc.miss_two += r.miss_two;
            } else {
                acc.miss_one += r.all_win;
                acc.miss_two += r.miss_one;
            }
            if (r.lo1 + e.c1 < acc.lo1) acc.lo1 = r.lo1 + e.c1;
            if (r.hi1 + e.c1 > acc.hi1) acc.hi1 = r.hi1 + e.c1;
            if (r.lo2 + e.c2 < acc.lo2) acc.lo2 = r.lo2 + e.c2;
            if (r.hi2 + e.c2 > acc.hi2) acc.hi2 = r.hi2 + e.c2;
        }
    }
    st = acc;
    return acc;
}

static i64 TH1 = 0, TH2 = 0, SLACK = 0;
static u64 MAX_NODES = 0;
static u64 VISITED_NODES = 0;
static bool ABORTED = false;
static u64 CNT[12] = {};
// CNT layout (tight, loose):
// 0,1: one_acc
// 2,3: two_acc
// 4,5: one_and_two
// 6,7: two_and_allwin
// 8,9: one_and_allwin
// 10,11: one_and_two_and_allwin

static void visit(unsigned mask, int depth, i64 e1, i64 e2, bool pos) {
    if (ABORTED) return;
    if (++VISITED_NODES > MAX_NODES) {
        ABORTED = true;
        return;
    }
    if (!mask) {
        bool o_lo = (e1 <= TH1 - SLACK);
        bool o_hi = (e1 <= TH1 + SLACK);
        bool t_lo = (e2 <= TH2 - SLACK);
        bool t_hi = (e2 <= TH2 + SLACK);
        CNT[0] += o_lo;
        CNT[1] += o_hi;
        CNT[2] += t_lo;
        CNT[3] += t_hi;
        CNT[4] += (o_lo && t_lo);
        CNT[5] += (o_hi && t_hi);
        CNT[6] += (t_lo && pos);
        CNT[7] += (t_hi && pos);
        CNT[8] += (o_lo && pos);
        CNT[9] += (o_hi && pos);
        CNT[10] += (o_lo && t_lo && pos);
        CNT[11] += (o_hi && t_hi && pos);
        return;
    }
    const State& st = get_state(mask, depth);
    if (!st.ways) return;
    // Fast prune if neither threshold can possibly be met
    bool can1 = (e1 + st.lo1 <= TH1 + SLACK);
    bool can2 = (e2 + st.lo2 <= TH2 + SLACK);
    if (!can1 && !can2) return;
    // Fast accept if BOTH are guaranteed tight-satisfied for all completions
    if ((e1 + st.hi1 <= TH1 - SLACK) && (e2 + st.hi2 <= TH2 - SLACK)) {
        u64 w = st.ways;
        u64 wp = pos ? st.all_win : 0;
        CNT[0] += w; CNT[1] += w;
        CNT[2] += w; CNT[3] += w;
        CNT[4] += w; CNT[5] += w;
        CNT[6] += wp; CNT[7] += wp;
        CNT[8] += wp; CNT[9] += wp;
        CNT[10] += wp; CNT[11] += wp;
        return;
    }
    int i = __builtin_ctz(mask);
    unsigned rest = mask & (mask - 1);
    for (unsigned s1 = rest & ~family_mask[i]; s1; s1 &= s1 - 1) {
        int j = __builtin_ctz(s1);
        for (unsigned s2 = (s1 & (s1 - 1)) & ~family_mask[j]; s2; s2 &= s2 - 1) {
            int k = __builtin_ctz(s2);
            const Edge& e = edge_tbl[i][j][k];
            unsigned rem = rest ^ (1u << j) ^ (1u << k);
            i64 n1 = e1 + e.c1;
            i64 n2 = e2 + e.c2;
            if (!rem) {
                visit(0, depth + 1, n1, n2, pos && e.win);
            } else {
                const State& r = get_state(rem, depth + 1);
                if (r.ways && ((n1 + r.lo1 <= TH1 + SLACK) || (n2 + r.lo2 <= TH2 + SLACK))) {
                    visit(rem, depth + 1, n1, n2, pos && e.win);
                    if (ABORTED) return;
                }
            }
        }
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int do_bb = 1;
    if (!(cin >> N_PAT >> TH1 >> TH2 >> SLACK >> do_bb >> MAX_NODES)) return 1;
    assert(N_PAT >= 3 && N_PAT <= 10);
    for (int i = 0; i < 3 * N_PAT; ++i) family_mask[i] = 7u << (3 * (i / 3));
    int expected = N_PAT * (N_PAT - 1) * (N_PAT - 2) / 6 * 27;
    for (int idx = 0; idx < expected; ++idx) {
        int i, j, k, w;
        i64 c1, c2;
        cin >> i >> j >> k >> w >> c1 >> c2;
        assert(cin && i >= 0 && k < 3 * N_PAT && i / 3 < j / 3 && j / 3 < k / 3);
        edge_tbl[i][j][k] = Edge{c1, c2, w != 0, true};
    }
    build_index();
    unsigned full = (1u << (3 * N_PAT)) - 1u;
    State root = solve_dp(full, 0);
    if (do_bb) {
        visit(full, 0, 0, 0, true);
    }
    cout << root.ways << " " << root.all_win << " " << root.miss_one << " " << root.miss_two << " "
         << root.lo1 << " " << root.hi1 << " " << root.lo2 << " " << root.hi2 << " "
         << (do_bb ? (ABORTED ? 0 : 1) : -1) << " " << VISITED_NODES;
    for (int q = 0; q < 12; ++q) cout << " " << CNT[q];
    cout << "\n";
    return 0;
}
