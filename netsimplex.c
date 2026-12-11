/* netsimplex.c - the network simplex method for LPs whose matrix is a network matrix (24 November 2026, the LP developer).
 *
 * An LP  min c'x,  rl <= Ax <= ru,  l <= x <= u  whose columns have at most two entries, each +1 or -1, is a minimum-cost
 * flow problem once every column with two entries has one +1 and one -1; rows are negated where that makes it so (the
 * signs are found by a union-find with parity; if no choice of signs works the matrix is not a network matrix and the
 * function says so). The rows are the nodes, a column with entries +1 in row i and -1 in row k is an arc from i to k that
 * carries x_j, a column with one entry is an arc between its node and the root (an extra node that stands for the rows'
 * slack), and the logical variable of a row with a range is an arc between its node and the root as well. A free row is the
 * root itself.
 *
 * The method is the primal simplex method on this graph: a basis is a spanning tree, so there is no factorization; the
 * duals are node potentials (changed by one constant on a subtree at each pivot), and a pivot sends flow around the cycle
 * that the entering arc closes. Two phases: the first minimizes the flow on one artificial arc per node (the arc that
 * absorbs what the starting flows leave unbalanced; an artificial arc that leaves the tree is dropped), the second the
 * costs, with the artificial arcs still in the tree held at zero (each stands for its row's logical variable in the LP's
 * basis). Pricing: the most violated arc of a block of about sqrt(arcs) arcs, the blocks taken in turn. The leaving arc is
 * the last blocking arc of the cycle from its top in the direction of the flow (Cunningham's rule for strongly feasible
 * trees: W. H. Cunningham, A network simplex method, Math. Programming 11 (1976) 105-116), which excludes cycling. The
 * tree is kept as parent, depth and child lists; the subtree that hangs on the leaving arc is turned to hang on the
 * entering arc and its depths and potentials are updated in one pass over it.
 *
 * The result is an optimal basis of the LP as given (column and row statuses): the caller hands it to the simplex code,
 * which factorizes it, checks it and writes the solution, so every result is verified by the general method. */
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>
#include "lpio.h"
#include "simplex.h"
#include "netsimplex.h"

#define NS_INF 1e30
enum { NST_TREE = 0, NST_LOWER = 1, NST_UPPER = -1, NST_FREE = 2, NST_DEAD = 3 };

typedef struct {
    int nn, root;                   /* nodes without the root; the root's index (= nn) */
    int na, nprice, art0;           /* arcs; the arcs that are priced ([0, nprice)); the first artificial arc */
    int *src, *dst; double *cost, *lo, *up, *flow; signed char *st;
    int *parent, *pred, *depth, *fchild, *nsib, *psib; double *pi;
    int phase1;                     /* 1: the costs of the columns and logical arcs count as zero (the pure first phase) */
    double artc;                    /* the cost of an artificial arc */
    long pivots, flips, degen; double subtree, subsmall;
} Net;

static void *ns_alloc(size_t k) { void *p = brisk_try_malloc(k ? k : 1); return p; }

static inline void ns_unlink(Net *N, int v) {
    const int ps = N->psib[v], ns = N->nsib[v];
    if (ps >= 0) N->nsib[ps] = ns; else N->fchild[N->parent[v]] = ns;
    if (ns >= 0) N->psib[ns] = ps;
}
static inline void ns_link(Net *N, int v, int p) {
    const int f = N->fchild[p];
    N->nsib[v] = f; N->psib[v] = -1; if (f >= 0) N->psib[f] = v; N->fchild[p] = v;
}
static inline double ns_cost(const Net *N, int k) { return k >= N->art0 ? N->artc : N->phase1 ? 0.0 : N->cost[k]; }

/* the potentials and depths of the whole tree from the root: the reduced cost c + pi[src] - pi[dst] of every tree arc is zero */
static void ns_potentials(Net *N) {
    const int r = N->root;
    N->pi[r] = 0; N->depth[r] = 0;
    int v = r;
    for (;;) {
        int c = N->fchild[v];
        if (c < 0) { while (v != r && N->nsib[v] < 0) v = N->parent[v]; if (v == r) break; c = N->nsib[v]; }
        const int p = N->parent[c], k = N->pred[c]; const double ck = ns_cost(N, k);
        N->depth[c] = N->depth[p] + 1;
        N->pi[c] = N->src[k] == c ? N->pi[p] - ck : N->pi[p] + ck;
        v = c;
    }
}

/* the entering arc: the most violated arc of the first block that has one, from *next on; -1: none (optimal) */
static int ns_price(const Net *N, int *next, int bsize, double eps) {
    const int np = N->nprice; const int *src = N->src, *dst = N->dst; const signed char *st = N->st; const double *pi = N->pi, *cost = N->cost;
    int e = *next, cnt = bsize, best = -1; double bv = -eps;
    if (N->phase1) {
        for (int k = 0; k < np; k++) {
            const int a = e, s = st[a];
            if (s == NST_LOWER || s == NST_UPPER) { const double v = s * (pi[src[a]] - pi[dst[a]]); if (v < bv) { bv = v; best = a; } }
            else if (s == NST_FREE) { const double v = -fabs(pi[src[a]] - pi[dst[a]]); if (v < bv) { bv = v; best = a; } }
            if (++e == np) e = 0;
            if (--cnt == 0) { if (best >= 0) break; cnt = bsize; }
        }
    } else {
        for (int k = 0; k < np; k++) {
            const int a = e, s = st[a];
            if (s == NST_LOWER || s == NST_UPPER) { const double v = s * (cost[a] + pi[src[a]] - pi[dst[a]]); if (v < bv) { bv = v; best = a; } }
            else if (s == NST_FREE) { const double v = -fabs(cost[a] + pi[src[a]] - pi[dst[a]]); if (v < bv) { bv = v; best = a; } }
            if (++e == np) e = 0;
            if (--cnt == 0) { if (best >= 0) break; cnt = bsize; }
        }
    }
    *next = e; return best;
}

/* one pivot on the entering arc e; returns 1 when no arc of the cycle blocks (unbounded), else 0 */
static int ns_pivot(Net *N, int e) {
    int *parent = N->parent, *pred = N->pred, *depth = N->depth; const int *src = N->src, *dst = N->dst;
    double *flow = N->flow; const double *lo = N->lo, *up = N->up;
    const int s = src[e], t = dst[e];
    const double rc = ns_cost(N, e) + N->pi[s] - N->pi[t];
    const int inc = N->st[e] == NST_LOWER ? 1 : N->st[e] == NST_UPPER ? 0 : rc < 0;
    const int first = inc ? s : t, second = inc ? t : s;       /* the flow added goes from first to second through e */
    int a = first, b = second;
    while (a != b) { if (depth[a] >= depth[b]) a = parent[a]; else b = parent[b]; }
    const int join = a;
    double delta = (lo[e] > -NS_INF && up[e] < NS_INF) ? up[e] - lo[e] : NS_INF;
    int leave = -1, lside = 0;
    for (int v = first; v != join; v = parent[v]) {             /* from the top down to first: against an arc that points up */
        const int k = pred[v];
        const double r = src[k] == v ? (lo[k] > -NS_INF ? flow[k] - lo[k] : NS_INF) : (up[k] < NS_INF ? up[k] - flow[k] : NS_INF);
        if (r < delta) { delta = r; leave = v; lside = 1; }
    }
    for (int v = second; v != join; v = parent[v]) {            /* from second up to the top: along an arc that points up */
        const int k = pred[v];
        const double r = src[k] == v ? (up[k] < NS_INF ? up[k] - flow[k] : NS_INF) : (lo[k] > -NS_INF ? flow[k] - lo[k] : NS_INF);
        if (r <= delta) { delta = r; leave = v; lside = 2; }
    }
    if (delta >= NS_INF) return 1;
    if (delta < 0) delta = 0;
    if (delta > 0) {
        flow[e] += inc ? delta : -delta;
        for (int v = first; v != join; v = parent[v]) { const int k = pred[v]; flow[k] += src[k] == v ? -delta : delta; }
        for (int v = second; v != join; v = parent[v]) { const int k = pred[v]; flow[k] += src[k] == v ? delta : -delta; }
    } else N->degen++;
    N->pivots++;
    if (leave < 0) {                                            /* the entering arc goes to its other bound: the tree stays */
        N->st[e] = inc ? NST_UPPER : NST_LOWER; flow[e] = inc ? up[e] : lo[e]; N->flips++;
        return 0;
    }
    const int w = leave, kl = pred[w];
    {   const int fwd = src[kl] == w; const int atlow = lside == 1 ? fwd : !fwd;
        flow[kl] = atlow ? lo[kl] : up[kl];
        N->st[kl] = (kl >= N->art0 || lo[kl] == up[kl]) ? NST_DEAD : atlow ? NST_LOWER : NST_UPPER; }
    N->st[e] = NST_TREE;
    const int q = lside == 1 ? first : second, p = lside == 1 ? second : first;
    const double dpi = q == t ? rc : -rc;
    {   int v = q, np = p, ka = e;                              /* the path from q up to w turned: q hangs on p by e */
        for (;;) {
            const int op = parent[v], oa = pred[v];
            ns_unlink(N, v); parent[v] = np; pred[v] = ka; ns_link(N, v, np);
            if (v == w) break;
            np = v; ka = oa; v = op;
        } }
    {   double *pi = N->pi; const int *fchild = N->fchild, *nsib = N->nsib; long cnt = 1;
        depth[q] = depth[p] + 1; pi[q] += dpi;
        int v = q;
        for (;;) {
            int c = fchild[v];
            if (c < 0) { while (v != q && nsib[v] < 0) v = parent[v]; if (v == q) break; c = nsib[v]; }
            depth[c] = depth[parent[c]] + 1; pi[c] += dpi; cnt++;
            v = c;
        }
        N->subtree += cnt; N->subsmall += cnt < N->nn + 1 - cnt ? cnt : N->nn + 1 - cnt; }
    return 0;
}

/* the simplex loop of one phase: 0 optimal, 1 unbounded, 3 stopped */
static int ns_run(Net *N, double eps, double tend, const volatile int *stop, int verbose, double t0) {
    int next = 0;
    static double bf = -1; if (bf < 0) bf = getenv("BRISK_NETBLOCK") ? atof(getenv("BRISK_NETBLOCK")) : 1.0;     /* (a test) */
    long chk = 0;
    for (int round = 0; round < 50; round++) {
        const int np = N->nprice;
        const int bsize = (int)fmin(fmax(bf * sqrt((double)np), 16.0), (double)np);
        for (;;) {
            const int e = ns_price(N, &next, bsize, eps);
            if (e < 0) break;
            if (ns_pivot(N, e)) return 1;
            if (++chk >= 20000) { chk = 0;
                if (stop && *stop) return 3;
                if (tend > 0 && omp_get_wtime() > tend) return 3;
                if (verbose > 1 && N->pivots % 1000000 < 20000) { printf("  network simplex  phase %d  %10ld pivots  %.2fs\n", N->phase1 ? 1 : 2, N->pivots, omp_get_wtime() - t0); fflush(stdout); } }
        }
        /* the potentials were moved by a constant per pivot: computed afresh from the tree, and priced once more */
        ns_potentials(N);
        int nx = 0; if (ns_price(N, &nx, np, eps) >= 0) continue;
        return 0;
    }
    return 0;
}
static int ns_find(int *par, signed char *par_sign, int i, int *sg) {      /* union-find with parity: the root of i and i's sign against it */
    int r = i, s = 1;
    while (par[r] != r) { s *= par_sign[r]; r = par[r]; }
    int v = i, sv = s;                                                       /* path compression */
    while (par[v] != r) { const int nx = par[v], ns_ = sv * par_sign[v]; par[v] = r; par_sign[v] = (signed char)sv; v = nx; sv = ns_; }
    *sg = s; return r;
}

int net_simplex_basis(const LpProb *L, int *cstat, int *rstat, int warm, double timelimit, const volatile int *stop, int verbose, NetInfo *info) {
    const int m = L->m, n = L->n; const double t0 = omp_get_wtime();
    NetInfo inf_; if (!info) info = &inf_; memset(info, 0, sizeof *info);
    if (m <= 0 || n <= 0) return 1;
    /* ---- is it a network matrix? each column at most two entries, each +-1, in different rows */
    int n2 = 0;
    for (int j = 0; j < n; j++) {
        int k = 0, i0 = -1;
        for (int p = L->Ap[j]; p < L->Ap[j + 1]; p++) { const double a = L->Ax[p]; if (a == 0) continue; if (a != 1.0 && a != -1.0) return 1; if (++k > 2) return 1; if (k == 1) i0 = L->Ai[p]; else if (L->Ai[p] == i0) return 1; }
        if (k == 2) n2++;
    }
    if (n2 == 0) return 1;
    /* ---- the rows' signs: every column with two entries gets one +1 and one -1 */
    int *par = ns_alloc(sizeof(int) * m); signed char *psg = ns_alloc(m), *sig = ns_alloc(m);
    if (!par || !psg || !sig) { free(par); free(psg); free(sig); return 1; }
    for (int i = 0; i < m; i++) { par[i] = i; psg[i] = 1; }
    int isnet = 1;
    for (int j = 0; j < n && isnet; j++) {
        int i1 = -1, i2 = -1; double a1 = 0, a2 = 0;
        for (int p = L->Ap[j]; p < L->Ap[j + 1]; p++) { if (L->Ax[p] == 0) continue; if (i1 < 0) { i1 = L->Ai[p]; a1 = L->Ax[p]; } else { i2 = L->Ai[p]; a2 = L->Ax[p]; } }
        if (i2 < 0) continue;
        const int want = a1 * a2 > 0 ? -1 : 1;                    /* the product of the two rows' signs */
        int s1, s2; const int r1 = ns_find(par, psg, i1, &s1), r2 = ns_find(par, psg, i2, &s2);
        if (r1 == r2) { if (s1 * s2 != want) isnet = 0; }
        else { par[r1] = r2; psg[r1] = (signed char)(s1 * s2 * want); }
    }
    if (!isnet) { free(par); free(psg); free(sig); return 1; }
    for (int i = 0; i < m; i++) { int s; ns_find(par, psg, i, &s); sig[i] = (signed char)s; }
    free(par); free(psg);
    /* ---- the graph */
    Net N; memset(&N, 0, sizeof N);
    const int root = m; N.nn = m; N.root = root; N.na = n + 2 * m; N.nprice = n + m; N.art0 = n + m;
    const size_t na = (size_t)N.na, nv = (size_t)m + 1;
    N.src = ns_alloc(sizeof(int) * na); N.dst = ns_alloc(sizeof(int) * na); N.cost = ns_alloc(sizeof(double) * na);
    N.lo = ns_alloc(sizeof(double) * na); N.up = ns_alloc(sizeof(double) * na); N.flow = ns_alloc(sizeof(double) * na); N.st = ns_alloc(na);
    N.parent = ns_alloc(sizeof(int) * nv); N.pred = ns_alloc(sizeof(int) * nv); N.depth = ns_alloc(sizeof(int) * nv);
    N.fchild = ns_alloc(sizeof(int) * nv); N.nsib = ns_alloc(sizeof(int) * nv); N.psib = ns_alloc(sizeof(int) * nv); N.pi = ns_alloc(sizeof(double) * nv);
    double *bal = ns_alloc(sizeof(double) * nv), *brow = ns_alloc(sizeof(double) * nv); signed char *rkind = ns_alloc(nv);
    int rc_ = 1;
    if (!N.src || !N.dst || !N.cost || !N.lo || !N.up || !N.flow || !N.st || !N.parent || !N.pred || !N.depth || !N.fchild || !N.nsib || !N.psib || !N.pi || !bal || !brow || !rkind) goto done;
    const double sgn = L->maxim ? -1.0 : 1.0;
    /* rows: kind 0 a free row (the root), 1 lower bound finite (supply rl, the logical arc root -> i with [0, ru - rl]),
     * 2 only the upper bound finite (supply ru, the logical arc i -> root with [0, inf)); in the row's sign */
    double bmax = 0, cmax = 0;
    for (int i = 0; i < m; i++) {
        double rl = L->rl[i], ru = L->ru[i];
        if (sig[i] < 0) { const double t = rl; rl = -ru; ru = -t; }
        if (rl > ru + 1e-9 * (1 + fabs(rl))) { rc_ = 2; goto done; }
        if (rl > ru) ru = rl;
        const int k = n + i, ka = n + m + i;
        rkind[i] = rl > -NS_INF ? 1 : ru < NS_INF ? 2 : 0;
        brow[i] = rkind[i] == 1 ? rl : rkind[i] == 2 ? ru : 0.0;
        bmax = fmax(bmax, fabs(brow[i]));
        N.cost[k] = 0; N.lo[k] = 0; N.flow[k] = 0;
        if (rkind[i] == 1) { N.src[k] = root; N.dst[k] = i; N.up[k] = ru < NS_INF ? ru - rl : NS_INF; N.st[k] = N.up[k] > 0 ? NST_LOWER : NST_DEAD; }
        else if (rkind[i] == 2) { N.src[k] = i; N.dst[k] = root; N.up[k] = NS_INF; N.st[k] = NST_LOWER; }
        else { N.src[k] = root; N.dst[k] = root; N.up[k] = 0; N.st[k] = NST_DEAD; }
        N.cost[ka] = 0; N.lo[ka] = 0; N.up[ka] = NS_INF; N.flow[ka] = 0; N.st[ka] = NST_DEAD; N.src[ka] = i; N.dst[ka] = root;
        bal[i] = 0;
    }
    bal[root] = 0;
    #define NODE(i) (rkind[i] ? (i) : root)
    for (int j = 0; j < n; j++) {
        int i1 = -1, i2 = -1; double a1 = 0, a2 = 0;
        for (int p = L->Ap[j]; p < L->Ap[j + 1]; p++) { if (L->Ax[p] == 0) continue; if (i1 < 0) { i1 = L->Ai[p]; a1 = L->Ax[p] * sig[i1]; } else { i2 = L->Ai[p]; a2 = L->Ax[p] * sig[i2]; } }
        int s = root, t = root;
        if (i1 >= 0) { if (a1 > 0) s = NODE(i1); else t = NODE(i1); }
        if (i2 >= 0) { if (a2 > 0) s = NODE(i2); else t = NODE(i2); }
        const double l = L->l[j], u = L->u[j], c = sgn * L->c[j];
        if (l > u + 1e-9 * (1 + fabs(l))) { rc_ = 2; goto done; }
        N.src[j] = s; N.dst[j] = t; N.cost[j] = c; N.lo[j] = l; N.up[j] = u < l ? l : u; cmax = fmax(cmax, fabs(c));
        if (s == t) {                                            /* no entry in a row that counts: at the bound its cost wants */
            N.st[j] = NST_DEAD;
            if (c > 0) { if (l <= -NS_INF) { rc_ = 2; goto done; } N.flow[j] = l; }
            else if (c < 0) { if (u >= NS_INF) { rc_ = 2; goto done; } N.flow[j] = u; }
            else N.flow[j] = l > -NS_INF ? l : u < NS_INF ? u : 0.0;
            continue;
        }
        if (l > -NS_INF) { N.flow[j] = l; N.st[j] = l == N.up[j] ? NST_DEAD : NST_LOWER; }
        else if (u < NS_INF) { N.flow[j] = u; N.st[j] = NST_UPPER; }
        else { N.flow[j] = 0; N.st[j] = NST_FREE; }
        bal[s] += N.flow[j]; bal[t] -= N.flow[j];
    }
    #undef NODE
    /* ---- the starting tree: every node hangs on the root by its logical arc where that arc can carry what the starting
     * flows leave unbalanced, else by its artificial arc */
    for (int i = 0; i <= m; i++) { N.fchild[i] = -1; N.nsib[i] = -1; N.psib[i] = -1; }
    N.parent[root] = -1; N.pred[root] = -1; N.depth[root] = 0; N.pi[root] = 0;
    double art = 0;
    if (warm) {
        /* ---- the start from a basis (cstat, rstat): the nonbasic arcs at the bound the basis names, the basic arcs the tree.
         * Basic arcs that close a cycle go to a bound and nodes they do not join to the root hang on it by their artificial
         * arcs (a basis of the LP has neither; a start that is not one is still served). The tree arcs' flows follow from
         * the supplies, from the leaves up; a flow outside its bounds: the start is not primal feasible, return 4. */
        for (int i = 0; i <= m; i++) bal[i] = 0;
        for (int j = 0; j < n; j++) {
            if (N.src[j] == N.dst[j]) continue;
            if (N.st[j] != NST_DEAD) {
                const double l = N.lo[j], u = N.up[j];
                if (cstat[j] == SX_BASIC) { N.st[j] = NST_TREE; N.flow[j] = 0; continue; }
                if (cstat[j] == SX_UPPER && u < NS_INF) { N.flow[j] = u; N.st[j] = NST_UPPER; }
                else if (l > -NS_INF) { N.flow[j] = l; N.st[j] = NST_LOWER; }
                else if (u < NS_INF) { N.flow[j] = u; N.st[j] = NST_UPPER; }
                else { N.flow[j] = 0; N.st[j] = NST_FREE; }
            }
            bal[N.src[j]] += N.flow[j]; bal[N.dst[j]] -= N.flow[j];
        }
        for (int i = 0; i < m; i++) {
            const int k = n + i; if (!rkind[i] || N.st[k] == NST_DEAD) continue;
            if (rstat[i] == SX_BASIC) { N.st[k] = NST_TREE; N.flow[k] = 0; continue; }
            int atl = rstat[i] != SX_UPPER; if (sig[i] < 0) atl = !atl;
            if (rkind[i] == 1 && !atl && N.up[k] < NS_INF) { N.flow[k] = N.up[k]; N.st[k] = NST_UPPER; bal[i] -= N.flow[k]; }
            else { N.flow[k] = 0; N.st[k] = NST_LOWER; }
        }
        int *ptr = calloc((size_t)m + 3, sizeof(int)), *queue = ns_alloc(sizeof(int) * nv); char *seen = brisk_try_calloc(nv, 1);
        long nc = 0; for (int a = 0; a < n + m; a++) if (N.st[a] == NST_TREE) { ptr[N.src[a] + 2]++; ptr[N.dst[a] + 2]++; nc++; }
        int *adj = ns_alloc(sizeof(int) * (size_t)(2 * nc));
        if (!ptr || !queue || !seen || !adj) { free(ptr); free(queue); free(seen); free(adj); goto done; }
        for (int i = 0; i <= m; i++) ptr[i + 2] += ptr[i + 1];
        for (int a = 0; a < n + m; a++) if (N.st[a] == NST_TREE) { adj[ptr[N.src[a] + 1]++] = a; adj[ptr[N.dst[a] + 1]++] = a; }
        int qh = 0, qn = 0, nhung = 0, ndrop = 0, nbad = 0, inext = 0;
        seen[root] = 1; queue[qn++] = root;
        for (;;) {
            while (qh < qn) { const int v = queue[qh++];
                for (int p = ptr[v]; p < ptr[v + 1]; p++) { const int a = adj[p], w = N.src[a] == v ? N.dst[a] : N.src[a];
                    if (seen[w]) continue;
                    seen[w] = 1; N.parent[w] = v; N.pred[w] = a; N.depth[w] = N.depth[v] + 1; queue[qn++] = w; } }
            while (inext < m && seen[inext]) inext++;
            if (inext >= m) break;
            {   const int i = inext, ka = n + m + i; seen[i] = 1; N.parent[i] = root; N.pred[i] = ka; N.depth[i] = 1; N.st[ka] = NST_TREE; N.src[ka] = i; N.dst[ka] = root; queue[qn++] = i; if (rkind[i]) nhung++; }
        }
        for (int a = 0; a < n + m; a++) {
            if (N.st[a] != NST_TREE) continue;
            const int s_ = N.src[a], t_ = N.dst[a];
            if ((N.pred[s_] == a && N.parent[s_] == t_) || (N.pred[t_] == a && N.parent[t_] == s_)) continue;
            ndrop++;
            if (N.lo[a] > -NS_INF) { N.flow[a] = N.lo[a]; N.st[a] = NST_LOWER; } else if (N.up[a] < NS_INF) { N.flow[a] = N.up[a]; N.st[a] = NST_UPPER; } else { N.flow[a] = 0; N.st[a] = NST_FREE; }
            if (a < n) { bal[s_] += N.flow[a]; bal[t_] -= N.flow[a]; }
        }
        for (int i = 0; i < m; i++) bal[i] = brow[i] - bal[i];              /* what each node still has to send out */
        const double ftol = 1e-6 * (1.0 + bmax);
        for (int q = qn - 1; q >= 1; q--) {
            const int v = queue[q], a = N.pred[v], p = N.parent[v]; const double e = bal[v];
            if (a >= N.art0) { if (e >= 0) { N.src[a] = v; N.dst[a] = root; N.flow[a] = e; } else { N.src[a] = root; N.dst[a] = v; N.flow[a] = -e; } art += fabs(e); }
            else { double f = N.src[a] == v ? e : -e;
                if (f < N.lo[a] - ftol || f > N.up[a] + ftol) nbad++;
                N.flow[a] = f < N.lo[a] ? N.lo[a] : f > N.up[a] ? N.up[a] : f; }
            if (p != root) bal[p] += e;
            ns_link(&N, v, p);
        }
        free(ptr); free(queue); free(seen); free(adj);
        if (verbose > 1) printf("  network simplex from a basis: %ld basic arcs, %d of them left out of the tree, %d nodes hung on the root, artificial flow %.3g, %d flows outside their bounds\n", nc, ndrop, nhung, art, nbad);
        if (nbad) { rc_ = 4; goto done; }
        if (art <= 1e-9 * (1.0 + bmax) * m) { for (int i = 0; i < m; i++) if (N.st[n + m + i] == NST_TREE) N.flow[n + m + i] = 0; art = 0; }
    } else
    for (int i = m - 1; i >= 0; i--) {
        N.parent[i] = root; N.depth[i] = 1;
        if (!rkind[i]) { N.pred[i] = n + m + i; N.st[n + m + i] = NST_TREE; ns_link(&N, i, root); continue; }   /* (a free row: an isolated node, held by a zero arc) */
        const int k = n + i, ka = n + m + i;
        const double e = brow[i] - bal[i];                      /* what the node still has to send out */
        if (rkind[i] == 1) {
            if (-e > 0 && -e <= N.up[k]) { N.flow[k] = -e; N.st[k] = NST_TREE; N.pred[i] = k; }
            else if (-e > N.up[k]) { if (N.up[k] > 0) { N.flow[k] = N.up[k]; N.st[k] = NST_UPPER; } N.src[ka] = root; N.dst[ka] = i; N.flow[ka] = -e - N.up[k]; N.st[ka] = NST_TREE; N.pred[i] = ka; art += N.flow[ka]; }
            else { N.flow[ka] = e; N.st[ka] = NST_TREE; N.pred[i] = ka; art += e; }
        } else {
            if (e >= 0) { N.flow[k] = e; N.st[k] = NST_TREE; N.pred[i] = k; }
            else { N.src[ka] = root; N.dst[ka] = i; N.flow[ka] = -e; N.st[ka] = NST_TREE; N.pred[i] = ka; art += -e; }
        }
        ns_link(&N, i, root);
    }
    const double tend = timelimit > 0 ? t0 + timelimit : 0;
    const double feps = 1e-9 * (1.0 + bmax);
    info->nodes = m; info->arcs = n;
    /* ---- phase 1: the flow on the artificial arcs minimized (their cost 1, every other cost 0). One phase with the real
     * costs and a large cost on the artificial arcs was tried: 1,476,000 pivots against 388,000 on 16_n14 (LP) */
    if (art > 0) {
        N.phase1 = 1; N.artc = 1.0; ns_potentials(&N);
        const int st1 = ns_run(&N, 1e-9, tend, stop, verbose, t0);
        if (st1 == 3) { rc_ = 3; goto done; }
        double left = 0; for (int i = 0; i < m; i++) if (N.st[n + m + i] == NST_TREE) left += N.flow[n + m + i];
        info->pivots1 = N.pivots;
        if (verbose > 1) printf("  network simplex: phase 1, %ld pivots (%ld without flow), artificial flow %.3g -> %.3g, %.2fs; subtree %.0f, the smaller side %.0f\n", N.pivots, N.degen, art, left, omp_get_wtime() - t0, N.subtree / fmax(1, N.pivots - N.flips), N.subsmall / fmax(1, N.pivots - N.flips));
        if (st1 == 1 || left > feps * m) { rc_ = 2; goto done; }
    }
    for (int i = 0; i < m; i++) { const int ka = n + m + i; N.up[ka] = 0; if (N.st[ka] == NST_TREE) N.flow[ka] = 0; else N.st[ka] = NST_DEAD; }
    /* ---- phase 2 */
    N.phase1 = 0; N.artc = 0.0; ns_potentials(&N);
    {   const int st2 = ns_run(&N, 1e-11 * (1.0 + cmax), tend, stop, verbose, t0);
        if (st2 == 3) { rc_ = 3; goto done; }
        if (st2 == 1) { rc_ = 2; goto done; } }
    /* ---- the basis of the LP */
    for (int j = 0; j < n; j++) {
        const int s = N.st[j];
        if (s == NST_TREE) cstat[j] = SX_BASIC;
        else if (s == NST_LOWER) cstat[j] = SX_LOWER;
        else if (s == NST_UPPER) cstat[j] = SX_UPPER;
        else if (s == NST_FREE) cstat[j] = SX_ZERO;
        else cstat[j] = N.lo[j] == N.up[j] ? SX_FIXED : (N.lo[j] > -NS_INF && N.flow[j] == N.lo[j]) ? SX_LOWER : (N.up[j] < NS_INF && N.flow[j] == N.up[j]) ? SX_UPPER : SX_ZERO;
    }
    for (int i = 0; i < m; i++) {
        const int k = n + i, ka = n + m + i;
        if (!rkind[i] || N.st[k] == NST_TREE || N.st[ka] == NST_TREE) { rstat[i] = SX_BASIC; continue; }
        /* the logical arc at zero: the row (in its sign) at its lower bound for kind 1, at its upper bound for kind 2 */
        int atlow = rkind[i] == 1 ? (N.st[k] != NST_UPPER) : 0;
        if (sig[i] < 0) atlow = !atlow;
        rstat[i] = L->rl[i] == L->ru[i] ? SX_FIXED : atlow ? SX_LOWER : SX_UPPER;
    }
    rc_ = 0;
    if (verbose > 1) printf("  network simplex: in all, subtree %.0f, the smaller side %.0f\n", N.subtree / fmax(1, N.pivots - N.flips), N.subsmall / fmax(1, N.pivots - N.flips));
    info->pivots = N.pivots; info->flips = N.flips; info->degenerate = N.degen; info->subtree = N.pivots > N.flips ? N.subtree / (double)(N.pivots - N.flips) : 0;
done:
    info->time = omp_get_wtime() - t0; info->status = rc_;
    free(N.src); free(N.dst); free(N.cost); free(N.lo); free(N.up); free(N.flow); free(N.st);
    free(N.parent); free(N.pred); free(N.depth); free(N.fchild); free(N.nsib); free(N.psib); free(N.pi);
    free(bal); free(brow); free(rkind); free(sig);
    return rc_;
}
