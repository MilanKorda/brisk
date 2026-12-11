#include <time.h>
/*
 * Sparse Cholesky factorization of the Schur complement.
 *
 * The envelope (RCM profile) path only pays when the pattern is banded. Problems with
 * many small blocks - finite-element models, LP-heavy models, and above all the output of
 * the chordal decomposition - have patterns whose fill under a minimum-degree ordering is
 * far smaller than their profile. On the 793-bus AC-OPF relaxation the decomposition
 * leaves a 13158 x 13158 complement that the dense path factors in 7.6e11 flops; with a
 * fill-reducing ordering the same matrix costs orders of magnitude less.
 *
 * The ordering is minimum degree on the explicit elimination graph, which produces the
 * pattern of L as a by-product (column j of L is the clique of j at elimination time), so
 * the symbolic phase also yields the exact factorization flop count
 * (sum_j |L(:,j)|^2), which the route selection uses instead of an estimate.
 *
 * The numeric phase is a left-looking scalar factorization with a dense accumulator and
 * the usual linked lists of pending column updates.
 */
#include "brisk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <pthread.h>
#ifdef _OPENMP
#include <omp.h>
#else
#include <time.h>   /* the runtime's queries without OpenMP: omp/ompstub.h (ISSUES 713) */
#endif

struct SChol {
    long uid;                        /* unique per analysis (caches keyed on it) */
    const volatile int *stopf;       /* (31 October 2026) the caller's stop flag and deadline (omp_get_wtime; 0: none) for the
                                      * numeric factorization: read at every node, on every thread (kept here, not per thread,
                                      * so that the team's workers see them); stopped: the factorization failed by the stop */
    double deadline; volatile int stopped;
    int m;
    int *perm, *iperm;      /* perm[new] = old */
    int *cp;                /* column pointers of L (size m+1), in permuted order */
    int *ci;                /* row indices of L, sorted, diagonal first (during the analysis only) */

    double flops;           /* exact factorization cost */
    size_t nnz;
    /* workspace */
    double *acc;
    struct SPart *part;      /* (23 October 2026) the solve by independent subtrees: schol_solve_part */
    int *head, *next, *mark, *stack;
    double *acc2;            /* block-solve workspace */
    /* supernodal layout: columns [ss[k], ss[k+1]) share the row pattern of column ss[k];
     * supernode k is a dense (pnr[k] x width) column-major panel at pbase[k]          */
    int ns, *ss, *snof, *prow, *prp, *pnr;
    size_t *pbase, pansz;
    double *pan, *pmat;
    int inplace;             /* 4.22: factor over the assembled values (pan == pmat) */
    int nomv;                /* (17 November 2026) in place for a caller that never multiplies by M (schol_set_inplace_nomv) */
    double *dg0;             /* (24 October 2026) in place with tiny pivots: the original diagonals, by column (the test reads them) */
    int *relind, *relidx, *snhead, *snnext, *snptr;
    double *upd;
    size_t updcap;
    uint64_t *hkey;          /* assembly cache: (row, col) -> panel offset */
    size_t *hval, hmask;
    double *wrk;             /* solve workspace */
    /* the matrix's own pattern (lower triangle, permuted columns): M x without the fill
     * entries of L and without per-entry branches; values live in pmat at moff */
    int *mcp, *mri;
    size_t *moff;
    double tinywf;                   /* (the threshold's factor in the blocked routes; 0: the default 10. tinywf_) */
    double tinypiv;                  /* > 0: pivots below tinypiv * original diagonal are
                                      * replaced by a huge value (that direction is dropped) */
    int ntiny;
    double tinyreg, tinyfloor;       /* (4 November 2026, ISSUES 822) the tiny-pivot setting of the factorization under way, taken
                                      * from the calling thread's schol_set_tinyreg / schol_set_tinyfloor when it starts: every
                                      * thread of its team reads the same values */
    unsigned char *tflag;            /* (26 October 2026, the SOCP developer) with schol_set_tinyflags: 1 at each column (permuted
                                      * order) whose tiny pivot the last factorization regularized (schol_set_tinyreg) */
    int tinydag;                     /* 18 October 2026 (LP/SOCP): with tinypiv, large nodes by the tile task graph too
                                      * (fnode_dag, the tiny-pivot rule in its diagonal tiles); set by the LP method only */
    int smallfirst;                  /* (1 November 2026, the SOCP developer) schol_set_small_first: the left-looking factorization's
                                      * updates of at most smallfirst multiply-adds by the loop, before the contiguous target's product */
    int conetile;                    /* (25 November 2026, the SOCP developer) schol_set_cone_tiling: the SOCP solver's factorizations; a row
                                      * tile's products only up to the tile's last row, and the chunked update only where no source dominates */
    int conesmall;                   /* (8 November 2026, the SOCP developer) schol_set_cone_small: the SOCP solver's normal equations
                                      * (tiny-pivot mode) with its full system's update of a node, by bits: 1 the sources of at most 4
                                      * columns straight into the target, 2 the grouped products, 4 whole rows of tiles (5 by default) */
    int lpsmall;                     /* (26 October 2026, the merge for 1.6) the LP method's small sources straight into the
                                      * target (below, BRISK_LPSMALL); set by the LP method only: the tiny-pivot rule
                                      * alone is no sign of the LP method, the SDP solver's Schur complement, the
                                      * presolve's dependent-row check and the QP method set it too */
    double dynpiv;                   /* > 0 (signed factorization): a pivot of the wrong sign is replaced by
                                      * sign * dynpiv and counted, instead of failing */
    int ndyn;
    int lpmix;                       /* (7 November 2026, schol_set_lpmix) the LP method's nodes of mixed signs by signed_chol_lp
                                      * (the tiny-pivot rule kept); set with the analysis' signs that let the nodes mix */
    int lpdyn;                       /* (7 November 2026, schol_set_lpdyn) with dynpiv: the replacement only, the LP method's
                                      * paths kept (its small sources, the tiles of the updates, the task graph, the split
                                      * of a node by signs); without it dynpiv also selects the SOCP solver's paths */
    double *mval;                    /* compact copy of the M values (valid if mval_ok) */
    size_t *mrq, *mdg; int mdirect;  /* 17 October 2026: the runs' and the diagonal's offsets in pmat (mdirect: no mval copy) */
    int an_hit; size_t an_tot; double an_fl, an_dense; unsigned an_set;   /* 17 October 2026: the analysis's caps (an_over) and settings */
    int an_hit_other, an_own, an_amdcmp; size_t an_amd_tot, an_own_tot; double an_amd_fl, an_own_fl;
    int mval_ok;
    int *mrun, nrun;                 /* runs of consecutive rows in the off-diagonal pattern: (q0, i0, len) triples (4.20) */
    int *mrp;                        /* per column: first run */
    int run_state;                   /* 0 not analysed, 1 use runs, -1 entry loop */
    long fgen;                       /* 5.12: factorizations so far */
    double *tinv; long tinv_gen; int tinv_kt, tinv_kt2;   /* (L_TT L_TT')^{-1} of the top (schol_inverse), for factor tinv_gen */
    double *tl; long tl_gen; int tl_kt, tl_kt2;           /* L_TT, dense lower triangle (the top's solves), for factor tl_gen */
    /* quasi-definite mode: M = L S L' with S = diag(+-1) prescribed per (permuted) column;
     * NULL = ordinary Cholesky */
    signed char *sgn;
    double *sw;              /* scaled copy for the signed updates */
    size_t swcap;
    /* 4.24: canonical (thread-count independent) factorization: static update lists per
     * target supernode (sources in increasing order), supernodal tree, work estimates */
    int *ul_ptr, *ul_j, *ul_p, *ul_a;
    int mv_np, *mv_c; size_t *mv_zo; double *mv_z;
    double *mv2w, *mv_z2;    /* the second column's vectors and chunk tails of schol_mv2 */
    int *sch_ptr, *sch_idx;  /* 4.24: children of each supernode, ascending */   /* 4.24: chunked M x (fixed chunks) */
    int *spar, *sfd;         /* parent supernode (-1: root), first descendant (postorder) */
    double *swk, *ssub;      /* node work estimate, subtree work */
    double tps_par;          /* (the solve) its entries over those of the longest root-to-leaf path; 0: not computed */
    int *pch0;               /* (25 November 2026) a node cut into pieces by the panel budget: the index of its first piece (NULL: no
                              * node cut; -1: a node not cut). fnode_piece_chain */
    char *pwhole;            /* (with pch0) 1: the piece's chain was factored whole at its first piece, in this factorization */
    int chain_ok;            /* (set by schol_factor_) the nodes are factored in their index order, one at a time: a chain of pieces
                              * may be factored whole when its first piece comes */
    int fail;
    struct SWk *wk;          /* (26 October 2026, ISSUES 526) the work buffers of the factorization and the solves */
};
/* (26 October 2026, ISSUES 526) the work buffers of the factorization and the solves, held by each factor object. They
 * were the process's own (one factorization at a time: the command line), indexed by the thread's number in the team:
 * the mixed-integer solver's parallel search factors several LP objects at once, its workers all thread 0 of their own
 * (inactive) teams, and one's buffer grew, and was freed, under another's factorization (a crash in fnode_upd). A factor
 * object is used by one thread at a time; its own parallel regions index the buffers by the thread's number there. */
#define SR_MAXT 256
struct SWk {
    struct FScr_ *fscr; int nfscr, fscr_m;            /* the factorization's scratch, per thread of its team */
    int *fcnt;                                        /* the parallel factorization's children left per node */
    struct SPool_ *spool; int nspool;                 /* the tree-parallel solve's pools, per thread */
    double **ext; int next; char *extp; int *scnt;    /* its contribution vectors and children left per node */
    double *sr_buf[SR_MAXT]; size_t sr_cap[SR_MAXT];  /* the many-right-hand-side solve's chunks, per thread */
    double *sr_xt; size_t sr_xtcap;
    int tps_bad;                                      /* (8 December 2026) the tree-parallel solve: an allocation failed in its regions (tps_fail) */
};

static const double DONE = 1.0, DZERO = 0.0;
static const int IONE = 1;

/* (31 October 2026, the SOCP developer; the owner's SOCP benchmark audit, A5) an allocation that fails ends the process only
 * when no caller has asked to be told: the SOCP solver (socp_solve_body) registers a return point for the thread that runs
 * the solve, and an allocation that fails on that thread returns there (the solve ends with a message, its status numerical
 * difficulties) instead of ending a Python, MATLAB or Julia host. The memory held at that moment is not freed (the solver
 * keeps no list of it). Inside a parallel region, and on the team's other threads, the process still ends, as before */
#include <setjmp.h>
static _Thread_local jmp_buf *g_oom_jmp = NULL;
void schol_set_oom_jmp(void *j) { g_oom_jmp = (jmp_buf *)j; }
void *schol_oom_jmp_get(void) { return (void *)g_oom_jmp; }
/* (8 December 2026, ISSUES 978) in the library, inside a parallel region (any thread of the team, the master included, an
 * inactive region too) the failure is recorded and schol_oom returns: the allocation's caller skips its share, and the
 * thread that started the region calls schol_oom after it when brisk_par_failed (brisk.h): the return point or the end of
 * the process happens there. The command line as before */
void schol_oom(void) {
#if defined(BRISK_LIBRARY) && defined(_OPENMP)
    if (omp_get_level() > 0) { brisk_par_fail(1); return; }
#endif
    brisk_oom_resume();     /* (8 December 2026, ISSUES 978: a small block failed in a region: the solve ends, alloc.h) */
#ifdef _OPENMP
    if (g_oom_jmp && !omp_in_parallel()) longjmp(*g_oom_jmp, 1);     /* (not out of a parallel region: its team would wait for this thread for ever) */
#else
    if (g_oom_jmp) longjmp(*g_oom_jmp, 1);
#endif
    exit(1);
}
static void *sx(size_t n) { void *p = brisk_try_calloc(n ? n : 1, 1); if (!p) { fprintf(stderr, "brisk: out of memory\n"); schol_oom(); } return p; }
/* (25 October 2026, the SOCP developer) every allocation of the analysis and the factorization checked: a work buffer that
 * could not be allocated was written through a null pointer (QPUNB_20000, QP: a factor of 1.6e8 entries under a memory
 * limit, a segmentation fault in dgemm instead of a message) */
static void *sc_malloc(size_t n) { static long long tf_ = -2; if (tf_ == -2) { const char *e_ = getenv("BRISK_FAILALLOC"); tf_ = e_ ? atoll(e_) : -1; }   /* (a test: a request of at least that many bytes fails) */
    return tf_ >= 0 && (long long)n >= tf_ ? NULL : brisk_try_malloc(n ? n : 1); }
static void *sxm(size_t n) { void *p = sc_malloc(n); if (!p) { fprintf(stderr, "brisk: out of memory (the factorization needs %.2g GB more)\n", n / 1e9); schol_oom(); } return p; }
/* (29 November 2026) the columns' patterns of an ordering: pat has m + 1 slots; pat[m] is the list of the blocks that hold
 * them (schol_symb_perm, a NULL-terminated array of int *) or NULL (an allocation a column: the own minimum-degree orderings) */
static void sc_pat_free(int **pat, int m) {
    if (!pat) return;
    if (pat[m]) { int **b = (int **)pat[m]; for (int k = 0; b[k]; k++) free(b[k]); free(b); }
    else for (int j = 0; j < m; j++) free(pat[j]);
    free(pat);
}
static void *sxr(void *q, size_t n) { void *p = brisk_try_realloc(q, n ? n : 1); if (!p) { fprintf(stderr, "brisk: out of memory (the factorization needs %.2g GB more)\n", n / 1e9); schol_oom(); } return p; }
/* a work buffer of doubles grown to twice what is needed, or to exactly that when twice does not fit (QPUNB_20000: the
 * update matrix's 2.5 GB asked as 5 GB) */
static double *sxgrow(double *q, size_t *cap, size_t need) {
    double *p = brisk_try_realloc(q, sizeof(double) * 2 * need);
    if (p) { *cap = 2 * need; return p; }
    p = sxr(q, sizeof(double) * need);
    if (!p) { free(q); *cap = 0; return NULL; }     /* (8 December 2026: inside a parallel region a failure returns, schol_oom; the caller stops) */
    *cap = need; return p;
}

struct SAdj { int *a; int n, cap; int pooled; };   /* (pooled: a points into the caller's pool, not to be freed or grown in place) */
typedef struct SAdj SAdj;
static void sadj_add(SAdj *A, int x) {
    if (A->n == A->cap) { A->cap = A->cap ? 2 * A->cap : 8;
        if (A->pooled) { int *b = sxm(sizeof(int) * A->cap); memcpy(b, A->a, sizeof(int) * A->n); A->a = b; A->pooled = 0; }
        else A->a = sxr(A->a, sizeof(int) * A->cap); }
    A->a[A->n++] = x;
}

/* Minimum-degree ordering of the pattern given as adjacency lists (upper/lower symmetric,
 * no diagonal). Returns the permutation and the per-column patterns of L. Fill is capped:
 * if it exceeds `fillcap` entries the routine gives up (the caller falls back).        */
static SChol *schol_analyze(int m, SAdj *adj, size_t fillcap);
/* (sparsechol-dev) ascending sort of n distinct integers in [0, m): insertion below 48 entries, else radix by bytes
 * (the digits that m needs) with the buffer t of n entries; the same order as qsort with cmp_i */
static void sc_isort(int *a, int n, int *t, int m) {
    if (n < 48) {
        for (int i = 1; i < n; i++) { const int v = a[i]; int q = i - 1; while (q >= 0 && a[q] > v) { a[q + 1] = a[q]; q--; } a[q + 1] = v; }
        return;
    }
    int *src = a, *dst = t;
    for (int sh = 0; sh < 32 && (m - 1) >> sh; sh += 8) {
        int cnt[257] = { 0 };
        for (int i = 0; i < n; i++) cnt[((src[i] >> sh) & 255) + 1]++;
        for (int d = 0; d < 256; d++) cnt[d + 1] += cnt[d];
        for (int i = 0; i < n; i++) dst[cnt[(src[i] >> sh) & 255]++] = src[i];
        int *x = src; src = dst; dst = x;
    }
    if (src != a) memcpy(a, src, sizeof(int) * (size_t)n);
}
static int cmp_ll(const void *a, const void *b) { const long long x = *(const long long *)a, y = *(const long long *)b; return (x > y) - (x < y); }

/* optional cap on the factorization flops (sum of squared column counts): orderings stop
 * as soon as the factor cannot beat the dense path, instead of finishing the analysis
 * only to be rejected (e_moment_stable_17: 0.8 s per analysis) */
/* (26 October 2026, ISSUES 526: per thread, as the other caps below; set by a caller for its own analyses, which run on
 * several threads at once: the dense-column candidates' estimates of the LP method) */
static _Thread_local double g_flopcap = 0;
void schol_set_flopcap(double cap) { g_flopcap = cap; }
/* 17 October 2026: what the caps did in an analysis (schol_analyze_sym): whether an attempt stopped at one, and the
 * largest fill and flops an attempt reached; an analysis that met no cap is the one any caps above those give
 * (schol_analysis_fits) */
/* (23 October 2026, the night: these and g_flopcap_own per thread, since analyses run on several threads at once: the
 * dense-column candidates, the dissection's two trials) */
static _Thread_local int g_an_hit; static _Thread_local size_t g_an_tot, g_an_fillcap; static _Thread_local double g_an_fl;
/* ... by phase (g_an_ph: 1 an AMD attempt, 2 the own orderings after a failed AMD attempt, 0 the rest): a caller's cap
 * met outside the AMD attempts, where the AMD attempts stopped, and what the own orderings reached */
static _Thread_local int g_an_ph, g_an_hit_other, g_an_own; static _Thread_local size_t g_an_amd_tot, g_an_own_tot; static _Thread_local double g_an_amd_fl, g_an_own_fl;
/* ... and a limit of the analysis's own (not the caller's): the second ordering stops once its flops pass those of the
 * first, which it then cannot beat (schol_analyze) */
static _Thread_local double g_flopcap_own = 0;
/* (31 October 2026, the LP developer) the caller's stop flag and deadline for the analysis (CLOCK_MONOTONIC seconds, 0:
 * none), per thread: the symbolic analysis of a nearly dense factor writes and sorts every one of its row indices (220
 * million on degenerate_cover scale 4, LP: 3.5 s past a time limit of 2.6 s). Stopped, the orderings end at their next
 * column and the analysis returns NULL; only an analysis whose result the caller discards is cut */
static _Thread_local const volatile int *g_an_stopf = NULL;
static _Thread_local double g_an_sdl = 0;
static _Thread_local int g_an_stopped = 0;
void schol_set_analysis_stop(const volatile int *f, double deadline) { g_an_stopf = f; g_an_sdl = deadline; g_an_stopped = 0; }
int schol_analysis_stopped(void) { return g_an_stopped; }
void schol_get_analysis_stop(const volatile int **f, double *deadline) { *f = g_an_stopf; *deadline = g_an_sdl; }   /* (a caller that sets its own deadline puts the previous one back) */
static int an_stopped(void) {
    if (g_an_stopped) return 1;
    if (!g_an_stopf && !(g_an_sdl > 0)) return 0;
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    if ((brisk_flag_get(g_an_stopf)) || (g_an_sdl > 0 && t.tv_sec + 1e-9 * t.tv_nsec > g_an_sdl)) g_an_stopped = 1;
    return g_an_stopped;
}
static inline int an_over(size_t total, double flops, size_t fillcap) {
    if (an_stopped()) return 1;
    if (total > g_an_tot) g_an_tot = total;
    if (flops > g_an_fl) g_an_fl = flops;
    if (g_an_ph == 2) { if (total > g_an_own_tot) g_an_own_tot = total; if (flops > g_an_own_fl) g_an_own_fl = flops; }
    if (total > g_an_fillcap || (g_flopcap > 0 && flops > g_flopcap)) {     /* (the caller's caps) */
        g_an_hit = 1;
        if (g_an_ph != 1) g_an_hit_other = 1;
        else { if (total < g_an_amd_tot) g_an_amd_tot = total; if (flops < g_an_amd_fl) g_an_amd_fl = flops; }   /* (where it stopped) */
    }
    return total > fillcap || (g_flopcap > 0 && flops > g_flopcap) || (g_flopcap_own > 0 && flops > g_flopcap_own);
}
/* the ordering mode of the next analyses (0 own, 1 automatic (the default), 2 AMD alone; 3 AMD alone without the own
 * orderings when it gives up, for an estimate under a cap: the LP method's cost model, 22 October 2026); returns the
 * previous one (-1: not yet set) */
static _Thread_local int g_amd;   /* (per thread, ISSUES 454: a caller sets it around its own analysis, and analyses run on several threads at once) */
int schol_set_amd(int mode) { const int old = g_amd; g_amd = mode; return old; }
/* AMD's dense-row parameter for the next analyses (0: its default, 10): rows with more than this times sqrt(n) entries are ordered last */
static _Thread_local double g_amd_dense = 0;
/* an ordering given by the caller for the next analysis in AMD mode (perm[new] = old; NULL: AMD) */
static _Thread_local const int *g_force_perm = NULL;
void schol_set_perm(const int *perm) { g_force_perm = perm; }
/* 7 November 2026 (the SDP solver): the caller's order is analysed as it is, the own ordering not tried beside it (it
 * spent 1.1 s failing beside the compressed dissection's order of a user's moment relaxation, SDP). The other callers of
 * schol_set_perm keep the competition. Thread-local, like the order. */
static _Thread_local int g_force_only = 0;
void schol_set_perm_only(int on) { g_force_only = on; }
/* (2 November 2026) positions of the ordering (new indices) where a supernode must begin, up to two (-1: none): the LP
 * method's bordered normal equations keep the border's columns (negative pivots) in supernodes of their own, so that every
 * supernode has pivots of one sign and runs by the block routines */
static _Thread_local int g_snbreak[2] = { -1, -1 };
void schol_set_snbreak(int a, int b) { g_snbreak[0] = a; g_snbreak[1] = b; }
/* (4 November 2026) the signs of the vertices (original indexing) for the next analysis: no supernode, exact or amalgamated,
 * holds vertices of both signs, so that each runs by the routines of one sign (the positive ones with the tiny-pivot
 * replacement of the LP method); the LP method's free columns ordered among the rows (BRISK_LPFREEQD) */
static _Thread_local const signed char *g_snsign = NULL;
void schol_set_snsign(const signed char *sg) { g_snsign = sg; }
/* (25 November 2026, the LP method's bordered matrix with the kept columns among the rows) the signs given for supernodes
 * that may hold both: the supernodes are found as without signs, and within each the columns are then put in the order
 * "the positive ones, then the negative ones" (each group in its order). The columns of a supernode have the same rows below
 * and a dense block between them, so the order inside it changes no entry of the factor; with the two signs in two runs the
 * node is factorized as two panels at the BLAS rate (panel factorization below) and, when large, by the task graph with one
 * sign a tile (fnode_dag). One sign a supernode (schol_set_snsign) cut the supernodes at every change of sign: rail02 (LP),
 * the factorization 12.0 s against 7.6 s with nodes of both signs */
static _Thread_local const signed char *g_snmix = NULL;
void schol_set_snmix(const signed char *sg) { g_snmix = sg; }
void schol_set_amd_dense(double d) { g_amd_dense = d; }

/* Minimum degree on supervariables. Nodes with identical closed neighbourhoods are
 * indistinguishable and are eliminated together (the Gram entries of one SOS multiplier,
 * the kernel coordinates of one SOS constraint: the Schur pattern of a moment-SOS program
 * has a few dozen such classes among thousands of constraints). Weighted minimum degree
 * runs on the compressed graph, so the analysis costs O(pattern) instead of the O(flops)
 * of the explicit elimination graph. Returns 2 when the compression is too weak (the
 * caller uses the node-by-node ordering), 1 when the fill cap is exceeded. */
static int schol_order_super(int m, SAdj *adj, size_t fillcap, int **perm_out, int **cpat_len,
                             int ***cpat, double *flops_out, size_t *nnz_out) {
    uint64_t *h = sx(sizeof(uint64_t) * m);
    for (int i = 0; i < m; i++) {
        uint64_t a = (uint64_t)i * 0x9e3779b97f4a7c15ULL;
        a ^= a >> 29;
        uint64_t hs = a * 0xbf58476d1ce4e5b9ULL;
        for (int q = 0; q < adj[i].n; q++) {
            uint64_t b = (uint64_t)adj[i].a[q] * 0x9e3779b97f4a7c15ULL;
            b ^= b >> 29;
            hs += b * 0xbf58476d1ce4e5b9ULL;
        }
        h[i] = hs ^ ((uint64_t)adj[i].n << 40);
    }
    /* group by hash: sort node ids by (hash) */
    int *ord = sx(sizeof(int) * m);
    for (int i = 0; i < m; i++) ord[i] = i;
    /* insertion into buckets by hash via sorting */
    {
        /* simple merge sort on keys */
        int *tmp = sx(sizeof(int) * m);
        for (int w = 1; w < m; w *= 2)
            for (int lo = 0; lo < m; lo += 2 * w) {
                int mid = lo + w < m ? lo + w : m, hi = lo + 2 * w < m ? lo + 2 * w : m;
                int a = lo, b = mid, k = lo;
                while (a < mid && b < hi) tmp[k++] = h[ord[a]] <= h[ord[b]] ? ord[a++] : ord[b++];
                while (a < mid) tmp[k++] = ord[a++];
                while (b < hi) tmp[k++] = ord[b++];
                memcpy(ord + lo, tmp + lo, sizeof(int) * (hi - lo));
            }
        free(tmp);
    }
    int *sv = sx(sizeof(int) * m);
    for (int i = 0; i < m; i++) sv[i] = -1;
    char *mk = sx(m);
    int nsv = 0;
    int *rep = sx(sizeof(int) * m);
    for (int a = 0; a < m; ) {
        int b = a + 1;
        while (b < m && h[ord[b]] == h[ord[a]]) b++;
        /* verify candidates of equal hash exactly: closed neighbourhoods equal */
        for (int p = a; p < b; p++) {
            int i = ord[p];
            if (sv[i] >= 0) continue;
            sv[i] = nsv;
            rep[nsv] = i;
            for (int q = 0; q < adj[i].n; q++) mk[adj[i].a[q]] = 1;
            mk[i] = 1;
            for (int p2 = p + 1; p2 < b; p2++) {
                int j = ord[p2];
                if (sv[j] >= 0 || adj[j].n != adj[i].n || !mk[j]) continue;
                int same = 1;
                for (int q = 0; q < adj[j].n && same; q++) if (!mk[adj[j].a[q]]) same = 0;
                if (same) sv[j] = nsv;
            }
            for (int q = 0; q < adj[i].n; q++) mk[adj[i].a[q]] = 0;
            mk[i] = 0;
            nsv++;
        }
        a = b;
    }
    free(h); free(ord);
    if (nsv > m / 2) { free(sv); free(mk); free(rep); return 2; }
    /* members of each supervariable */
    int *wt = sx(sizeof(int) * nsv), *mptr = sx(sizeof(int) * (nsv + 1)), *mem = sx(sizeof(int) * m);
    for (int i = 0; i < m; i++) wt[sv[i]]++;
    for (int k = 0; k < nsv; k++) mptr[k + 1] = mptr[k] + wt[k];
    {
        int *fill = sx(sizeof(int) * nsv);
        for (int i = 0; i < m; i++) { int k = sv[i]; mem[mptr[k] + fill[k]++] = i; }
        free(fill);
    }
    /* compressed adjacency */
    SAdj *ca = sx(sizeof(SAdj) * nsv);
    char *cm = sx(nsv);
    for (int k = 0; k < nsv; k++) {
        int r = rep[k];
        for (int q = 0; q < adj[r].n; q++) {
            int t = sv[adj[r].a[q]];
            if (t != k && !cm[t]) { cm[t] = 1; sadj_add(&ca[k], t); }
        }
        for (int q = 0; q < ca[k].n; q++) cm[ca[k].a[q]] = 0;
    }
    free(rep); free(mk);
    char *gone = sx(nsv);
    double *deg = sx(sizeof(double) * nsv);
    for (int k = 0; k < nsv; k++) { double d = wt[k] - 1; for (int q = 0; q < ca[k].n; q++) d += wt[ca[k].a[q]]; deg[k] = d; }
    int *perm = sx(sizeof(int) * m), *plen = sx(sizeof(int) * m), **pat = sx(sizeof(int *) * ((size_t)m + 1));
    int *nbuf = sx(sizeof(int) * nsv), *ebuf = sx(sizeof(int) * m);
    size_t total = 0;
    double flops = 0, work = 0;
    int step = 0, rc = 0;
    for (int it = 0; it < nsv; it++) {
        int best = -1;
        for (int k = 0; k < nsv; k++) if (!gone[k] && (best < 0 || deg[k] < deg[best])) best = k;
        work += nsv;
        if (work > 1e9) { rc = 1; break; }          /* weakly compressed, dense graph */
        /* live neighbours and their members */
        int nn = 0, ne = 0;
        for (int q = 0; q < ca[best].n; q++) {
            int t = ca[best].a[q];
            if (gone[t]) continue;
            nbuf[nn++] = t;
            for (int z = mptr[t]; z < mptr[t + 1]; z++) ebuf[ne++] = mem[z];
        }
        const int w = wt[best];
        for (int c = 0; c < w; c++) {
            const int len = (w - c) + ne;
            total += (size_t)len;
            flops += (double)len * len;
            if (an_over(total, flops, fillcap)) { rc = 1; break; }
            int *pp = sxm(sizeof(int) * len);
            for (int c2 = c; c2 < w; c2++) pp[c2 - c] = mem[mptr[best] + c2];
            memcpy(pp + (w - c), ebuf, sizeof(int) * ne);
            perm[step] = mem[mptr[best] + c];
            pat[step] = pp;
            plen[step] = len;
            step++;
        }
        if (rc) break;
        gone[best] = 1;
        /* the neighbours become a clique */
        for (int a = 0; a < nn; a++) {
            int u = nbuf[a];
            work += ca[u].n + nn;
            for (int q = 0; q < ca[u].n; q++) cm[ca[u].a[q]] = 1;
            for (int b = 0; b < nn; b++) {
                int v = nbuf[b];
                if (v != u && !cm[v]) { sadj_add(&ca[u], v); cm[v] = 1; }
            }
            for (int q = 0; q < ca[u].n; q++) cm[ca[u].a[q]] = 0;
            double d = wt[u] - 1;
            for (int q = 0; q < ca[u].n; q++) if (!gone[ca[u].a[q]]) d += wt[ca[u].a[q]];
            deg[u] = d;
        }
    }
    for (int k = 0; k < nsv; k++) free(ca[k].a);
    free(ca); free(cm); free(gone); free(deg); free(nbuf); free(ebuf);
    free(wt); free(mptr); free(mem); free(sv);
    if (rc || step != m) {
        for (int i = 0; i < step; i++) free(pat[i]);
        free(perm); free(plen); free(pat);
        return 1;
    }
    *perm_out = perm;
    *cpat = pat;
    *cpat_len = plen;
    *flops_out = flops;
    *nnz_out = total;
    return 0;
}

static int schol_order(int m, SAdj *adj, size_t fillcap, int **perm_out, int **cpat_len,
                       int ***cpat, double *flops_out, size_t *nnz_out) {
    char *gone = sx(m);
    int *deg = sx(sizeof(int) * m);
    char *mark = sx(m);
    int *perm = sx(sizeof(int) * m);
    int **pat = sx(sizeof(int *) * ((size_t)m + 1));
    int *plen = sx(sizeof(int) * m);
    int *buf = sx(sizeof(int) * m);
    size_t total = 0;
    double flops = 0, work = 0;
    /* Work budget: minimum degree on an explicit elimination graph can blow up on
     * irregular patterns with heavy fill (a random-coupled 9000-constraint instance ran
     * for minutes). Give up and let the caller fall back instead of hanging.         */
    const double workcap = 5e8;
    /* degree buckets */
    for (int i = 0; i < m; i++) deg[i] = adj[i].n;
    /* degree buckets: picking the minimum-degree node by scanning all nodes is O(m^2)
     * (0.35 s at m = 7200, seconds at m = 20000); the bucket queue makes it near-linear */
    int *bnext = sx(sizeof(int) * m), *bprev = sx(sizeof(int) * m), *bhead = sx(sizeof(int) * (m + 1));
    for (int i = 0; i <= m; i++) bhead[i] = -1;
    for (int i = 0; i < m; i++) {
        int d = deg[i] < m ? deg[i] : m;
        bnext[i] = bhead[d];
        bprev[i] = -1;
        if (bhead[d] >= 0) bprev[bhead[d]] = i;
        bhead[d] = i;
    }
    int *bin = sx(sizeof(int) * m);
    for (int i = 0; i < m; i++) bin[i] = deg[i] < m ? deg[i] : m;
    #define BUCK_DROP(x) do { int d_ = bin[x]; \
        if (bprev[x] >= 0) bnext[bprev[x]] = bnext[x]; else bhead[d_] = bnext[x]; \
        if (bnext[x] >= 0) bprev[bnext[x]] = bprev[x]; } while (0)
    #define BUCK_PUT(x, d) do { int d_ = (d) < m ? (d) : m; bin[x] = d_; \
        bnext[x] = bhead[d_]; bprev[x] = -1; \
        if (bhead[d_] >= 0) { bprev[bhead[d_]] = x; } \
        bhead[d_] = x; } while (0)
    int mind = 0;
    /* 8 November 2026: a lower bound on the flops and fill still to come, every m/128 steps. After t more eliminations the
     * node eliminated has at least the (t+1)-th smallest present degree less t (an elimination lowers a degree by one at
     * most; fill only raises it), so the rest costs at least the sum over t of (max(d_(t+1) - t, 0) + 1)^2. When the flops
     * and fill so far plus this bound pass a cap, the ordering would stop at that cap later: it stops now, with the same
     * outcome. A user's sum-of-squares relaxation (sosly_n7_d4, SDP: a Schur pattern 74 % dense, m = 2,031) spent 1.0 s
     * here before its cap. */
    const int lbchk = m / 128 > 1 ? m / 128 : 1;
    const int mdlbdbg_ = getenv("BRISK_MDLBDBG") != NULL;      /* (29 November 2026, the QP developer: read once a call; it was read at every step, 2 m times for m unknowns, 3.5 % of a QP of the owner's benchmark) */
    for (int step = 0; step < m; step++) {
        int best = -1;
        while (mind <= m && bhead[mind] < 0) mind++;
        if (step % lbchk == 0) {
            double fl_lb = 0; size_t tl_lb = 0; long t = 0;
            for (int d = mind; d <= m; d++)
                for (int x = bhead[d]; x >= 0; x = bnext[x], t++) { const double c = d - t > 0 ? (double)(d - t) + 1.0 : 1.0; fl_lb += c * c; tl_lb += (size_t)c; }
            const double fq = flops + fl_lb; const size_t tq = total + tl_lb;
            if (mdlbdbg_) printf("   [own ordering m %d step %d: flops %.3g + bound %.3g against caps %.3g / %.3g; fill %zu + %zu against %zu]\n", m, step, flops, fl_lb, g_flopcap, g_flopcap_own, total, tl_lb, fillcap);
            if (tq > fillcap || (g_flopcap > 0 && fq > g_flopcap) || (g_flopcap_own > 0 && fq > g_flopcap_own)) {
                (void)an_over(tq, fq, fillcap);     /* (the statistics of a stop at the cap) */
                if (getenv("BRISK_AMDBG")) printf("   [own ordering m %d: stopped at step %d by the bound on the rest (%.3g flops, %zu entries)]\n", m, step, fq, tq);
                for (int i = 0; i < step; i++) free(pat[i]);
                free(gone); free(deg); free(mark); free(perm); free(pat); free(plen); free(buf);
                free(bnext); free(bprev); free(bhead); free(bin);
                return 1;
            }
        }
        /* 4.20: once the remaining graph is (nearly) complete, the rest of the elimination is
         * one dense block: its patterns follow directly, without the explicit clique updates
         * that made the analysis cost O(flops) (e_moment_stable_17: 0.9 s, most of it on the
         * final dense part) */
        {
            const int r = m - step;
            if (r > 64 && mind <= m && (double)mind >= 0.9 * (r - 1)) {
                int *rem = sxm(sizeof(int) * r), nr_ = 0;
                for (int i = 0; i < m; i++) if (!gone[i]) rem[nr_++] = i;
                double fl2 = 0; size_t tot2 = 0;
                for (int t = 0; t < nr_; t++) { const double len = nr_ - t; fl2 += len * len; tot2 += (size_t)(nr_ - t); }
                if (an_over(total + tot2, flops + fl2, fillcap)) {
                    free(rem);
                    for (int i = 0; i < step; i++) free(pat[i]);
                    free(gone); free(deg); free(mark); free(perm); free(pat); free(plen); free(buf);
                    free(bnext); free(bprev); free(bhead); free(bin);
                    return 1;
                }
                for (int t = 0; t < nr_; t++) {
                    const int len = nr_ - t;
                    pat[step + t] = sxm(sizeof(int) * len);
                    memcpy(pat[step + t], rem + t, sizeof(int) * len);
                    plen[step + t] = len;
                    perm[step + t] = rem[t];
                }
                total += tot2; flops += fl2;
                free(rem);
                step = m;
                break;
            }
        }
        if (mind > m) {
            for (int d = 0; d <= m && best < 0; d++) if (bhead[d] >= 0) { mind = d; }
            if (mind > m) break;
        }
        best = bhead[mind];
        if (best < 0) break;
        BUCK_DROP(best);
        if (mind > 0) mind--;                       /* degrees can only drop by one step */
        /* clique of `best`: its live neighbours */
        int nb = 0;
        for (int q = 0; q < adj[best].n; q++) {
            int w = adj[best].a[q];
            if (!gone[w] && !mark[w]) { mark[w] = 1; buf[nb++] = w; }
        }
        for (int q = 0; q < nb; q++) mark[buf[q]] = 0;
        if (mdlbdbg_ && nb != deg[best]) printf("   [own ordering m %d step %d: degree %d against %d live neighbours]\n", m, step, deg[best], nb);
        total += (size_t)nb + 1;
        flops += (double)(nb + 1) * (nb + 1);
        work += (double)nb * nb;
        if (an_over(total, flops, fillcap) || work > workcap) {
            for (int i = 0; i < m; i++) free(pat[i]);
            free(gone); free(deg); free(mark); free(perm); free(pat); free(plen); free(buf);
            free(bnext); free(bprev); free(bhead); free(bin);
            return 1;
        }
        pat[step] = sxm(sizeof(int) * (nb + 1));
        pat[step][0] = best;
        memcpy(pat[step] + 1, buf, sizeof(int) * nb);
        plen[step] = nb + 1;
        perm[step] = best;
        /* fill: connect the clique */
        for (int a = 0; a < nb; a++) {
            int u = buf[a];
            for (int q = 0; q < adj[u].n; q++) if (!gone[adj[u].a[q]]) mark[adj[u].a[q]] = 1;
            mark[u] = 1;
            for (int b = 0; b < nb; b++) {
                int v = buf[b];
                if (mark[v]) continue;
                sadj_add(&adj[u], v);
                deg[u]++;
                mark[v] = 1;
            }
            for (int q = 0; q < adj[u].n; q++) mark[adj[u].a[q]] = 0;
            mark[u] = 0;
            deg[u]--;                                   /* `best` leaves the graph */
            if (deg[u] < 0) deg[u] = 0;
            BUCK_DROP(u);
            BUCK_PUT(u, deg[u]);
            if (deg[u] < mind) mind = deg[u];
        }
        gone[best] = 1;
    }
    free(gone); free(deg); free(mark); free(buf);
    free(bnext); free(bprev); free(bhead); free(bin);
    #undef BUCK_DROP
    #undef BUCK_PUT
    *perm_out = perm;
    *cpat = pat;
    *cpat_len = plen;
    *flops_out = flops;
    *nnz_out = total;
    return 0;
}


/* Build the factorization structure from a pattern given as adjacency lists.
 * Returns NULL if the ordering gives up (fill cap) or the matrix is trivial.        */
/* entry point: pattern given as per-node neighbour arrays (no diagonal) */
/* panel offset of entry (r, c) (original indices), or SIZE_MAX outside the pattern */
/* 4.22: by binary search in the supernode's (sorted) row list; the hash table it replaces
 * took 3 slots x 16 bytes per panel entry (4.3 GB for the case9241 Schur pattern) */
static inline size_t sc_off(const SChol *S, int i, int j) {
    if (i < j) { const int t = i; i = j; j = t; }
    const int k = S->snof[j], cc = j - S->ss[k], nr = S->pnr[k];
    const int *rw = S->prow + S->prp[k];
    /* (29 October 2026, the SOCP developer) rows contiguous from the column on (a dense supernode, the dense end of a
     * factor): the position by subtraction, the same offset as the search */
    if (rw[nr - 1] - rw[cc] == nr - 1 - cc) { const int d_ = i - rw[cc]; return d_ >= 0 && d_ < nr - cc ? S->pbase[k] + (size_t)cc * nr + cc + d_ : SIZE_MAX; }
    int lo = cc, hi = nr - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1, v = rw[mid];
        if (v < i) lo = mid + 1; else if (v > i) hi = mid - 1;
        else return S->pbase[k] + (size_t)cc * nr + mid;
    }
    return SIZE_MAX;
}
size_t schol_offset(const SChol *S, size_t r, size_t c) {
    return sc_off(S, S->iperm[r], S->iperm[c]);
}
static void sc_ensure(const SChol *Sc) {
    SChol *S = (SChol *)Sc;
    if (!S->pmat) S->pmat = sx(sizeof(double) * (S->pansz ? S->pansz : 1));
}
/* 4.22: the numeric factor's storage back to the system (recreated by the next factorization) */
size_t schol_pansz(const SChol *S) { return S->pansz; }
void schol_release_factor(SChol *S) { if (S->pan != S->pmat) free(S->pan); S->pan = NULL; }
/* (in place, the products read the compact copy mval, gathered through moff: not once moff is gone, sc_drop_moff) */
void schol_set_inplace(SChol *S, int on) { S->inplace = on && S->moff; }
/* (17 November 2026) in place for a caller that assembles M before every factorization and never multiplies by it (the LP
 * interior-point method's normal equations: it reads only the factor): no offsets of M needed, and a product with M is an
 * error. The copy of the factor (8 bytes an entry) is not made: thk_63 (LP), 3.35e8 entries, failed on that copy's 3.0 GB */
void schol_set_inplace_nomv(SChol *S, int on) { S->inplace = on; S->nomv = on; }
int schol_inplace(const SChol *S) { return S ? S->inplace : 0; }
/* (24 October 2026, the SOCP developer) in place with tiny-pivot replacement: the test compares each pivot with its
 * original diagonal, which the factorization overwrites; the diagonals are saved by column first (m values instead of
 * a copy of the factor: the QP method's normal equations). Returns 1 when saved (0: out of memory, the copy is used) */
static int sc_save_diag0(SChol *S) {
    if (!S->dg0) S->dg0 = (double *)sxm(sizeof(double) * ((size_t)S->m + 1));
    if (!S->dg0) return 0;
    for (int k = 0; k < S->ns; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k]; const double *P = S->pmat + S->pbase[k];
        for (int c = 0; c < w; c++) S->dg0[j0 + c] = P[(size_t)c * nr + c];
    }
    return 1;
}
/* 18 October 2026: when the products read the factor's input directly (mdirect) and the factor has its own storage,
 * nothing reads M's offsets after the first factorization: freed before that storage is allocated (8 bytes per
 * entry of M; broyden25 155 MB) */
static void sc_drop_moff(SChol *S) { if (S->mdirect && !S->inplace && S->moff) { free(S->moff); S->moff = NULL; } }
double *schol_values(SChol *S) { sc_ensure(S); S->mval_ok = 0; return S->pmat; }
/* prescribe the signs of the pivots (original indexing): +1 positive definite part, -1
 * negative definite part of a quasi-definite matrix [H A; A' -D]. Any symmetric ordering
 * of such a matrix has an L S L' factorization without pivoting. */
void schol_set_signs(SChol *S, const signed char *sgn_orig) {
    if (!sgn_orig) { free(S->sgn); S->sgn = NULL; return; }
    if (!S->sgn) S->sgn = sxm(S->m + 1);
    for (int j = 0; j < S->m; j++) S->sgn[j] = sgn_orig[S->perm[j]] < 0 ? -1 : 1;
}

static _Thread_local double g_amalg = 0.0;   /* (per thread, as the other settings of an analysis: ISSUES 454) */
double schol_set_amalg(double f) { const double o = g_amalg; g_amalg = f; return o; }
/* (1 November 2026, the SOCP developer) the merged width's cap of the relaxed amalgamation for the next analyses (0: the
 * default 64; BRISK_AMALGW overrides both). The QP interior-point method's normal equations of a long horizon MPC (a chain of
 * dense stage blocks, 256 wide on a 128-mass chain, split by the exact zeros of the dynamics into a block of 226 and about 30
 * narrow ones) could merge none of them under 64: 5,185 supernodes against 414, the factorizations 6.5 -> 1.45 s */
static _Thread_local int g_amalg_w = 0;
int schol_set_amalg_width(int w) { const int o = g_amalg_w; g_amalg_w = w; return o; }
/* (3 December 2026, the LP developer) wide parts merged as well, for the next analyses on this thread: two adjacent parts
 * of any widths join up to a merged width w when the explicit zeros stay below the share f of the merged panel (0: off, the
 * default; the narrow rule above stays as it is). The top of an LP's elimination tree is often a chain of supernodes of 20
 * to 200 columns whose rows are nearly all the columns after them: every source below updates dozens of them, each
 * update a product of a few rows and a scatter of its own. rmine15 (LP; the top 3,800 columns in about 30 nodes): each
 * source of 17-64 columns made about 190 updates a factorization, of 180,000 multiply-adds on average; with the chain
 * merged up to 1,024 columns at 15 % zeros the products and their scatter take 44 thread seconds against 61, the
 * factorizations 16.1 s against 20.2 s. Beyond 1,024 columns the solves lose what the factorization gains (a node's
 * triangle is solved on one thread). The merges depend on the pattern alone: the same bits at any thread count.
 * BRISK_AMALGWW, BRISK_AMALGWF: the width and the share, for tests */
static _Thread_local int g_amalg_ww = 0; static _Thread_local double g_amalg_wf = 0.0;
void schol_set_amalg_wide_width(int w, double f) { g_amalg_ww = w; g_amalg_wf = f; }
/* (25 November 2026, the SOCP developer) the panels' memory for the next analyses on this thread, in bytes (0: no limit, the
 * default; only the SOCP solver's full system sets one). A supernode is stored as a dense column-major panel of its rows times its
 * width, its diagonal block whole, so a node of width w keeps w (w - 1) / 2 entries above its diagonal that the factor never uses:
 * a wide dense root wastes half of its panel. The sparse lasso 200,000 x 40,000 (SOCP), whose full system ends in a dense block of
 * 39,945 columns, had panels of 1.60e9 entries (12.8 GB) for a factor of 8.0e8 entries (6.4 GB), and the machine of 16 GB ran out.
 * When the panels as made pass the budget, every node wider than twice its piece width is cut into pieces of consecutive columns
 * (a chain: each piece is the next one's child), the piece width a multiple of 256, about the node's width / 64, so that a cut
 * node keeps at most about 1/64 of its entries above its pieces' diagonals (the lasso: panels 8.2e8 entries, 6.5 GB). The order,
 * the factor's entries and its work are unchanged. Factored piece by piece, each piece updated from those before it as from any
 * other source, the factorizations took about 1.35 times as long (the sparse lasso 100,000 x 20,000, SOCP, its pieces forced: the
 * same iterations and the same objective to 11 digits); since 25 November 2026 a chain of pieces is factored right-looking as one
 * dense matrix (fnode_piece_chain), at or above one square panel's rate. schol_pan_split: 1 when the last analysis on this thread
 * cut nodes; pch0 records each piece's chain. BRISK_PANSPLIT=1 cuts them whatever the budget (a test) */
static _Thread_local double g_pan_budget = 0.0; static _Thread_local int g_pan_split = 0;
double schol_set_panel_budget(double bytes) { const double o = g_pan_budget; g_pan_budget = bytes; return o; }
/* (25 November 2026, the SOCP developer) nodes at least this wide cut into pieces whatever the budget (0: none; the SOCP solver's full
 * system sets 2048, socp.c kkt_sc_build);
 * only where the nodes are factored in their index order, so that a chain is factored whole (fnode_piece_chain) */
static _Thread_local int g_pan_minw = 0;
int schol_set_panel_minw(int w) { const int o = g_pan_minw; g_pan_minw = w; return o; }
/* (8 December 2026, the SOCP developer) two wide parts merged as well, under the merge's own fraction of explicit zeros, where the
 * merged node is at least the width from which a node is cut in pieces and factored as one matrix (schol_set_panel_minw): see
 * the relaxed amalgamation. Set by the caller for its analysis; 0 (the default): never two wide parts. */
static _Thread_local int g_amalg_wide = 0;
int schol_set_amalg_wide(int on) { const int o = g_amalg_wide; g_amalg_wide = on; return o; }
int schol_pan_split(void) { return g_pan_split; }
/* (2 November 2026, the SOCP developer) a merge decided by the analysis itself: when no fraction is set (schol_set_amalg 0)
 * and the factor has at least r entries per unknown, the fraction f and the width w apply (the QP's normal equations: the rule
 * of qp_amalg, which analysed M a second time for it, 0.94 s of a 5.7 s solve of the 96-mass MPC QP); f = 0: off.
 * schol_amalg_cond_applied: 1 when the last analysis on this thread applied it */
static _Thread_local double g_amalg_cf = 0.0, g_amalg_cr = 0.0; static _Thread_local int g_amalg_cw = 0, g_amalg_capp = 0;
void schol_set_amalg_cond(double f, double r, int w) { g_amalg_cf = f; g_amalg_cr = r; g_amalg_cw = w; g_amalg_capp = 0; }
int schol_amalg_cond_applied(void) { return g_amalg_capp; }
/* (1 November 2026) the pattern of M (mri) kept after the analysis, for schol_reanalyze_amalg: the analysis frees it once its
 * runs are known (mv_runs), so the reanalysis of a caller that learns the factor's size only afterwards (the QP method) could
 * never run */
static _Thread_local int g_keep_pat = 0;
int schol_set_keep_pattern(int on) { const int o = g_keep_pat; g_keep_pat = on; return o; }
/* (21 October 2026, LP/SOCP) the relaxed amalgamation also merges consecutive siblings whose row patterns below the
 * diagonal are the same (their diagonal block stored with explicit zeros): set by the LP method only (0 elsewhere: no
 * change); a transportation LP's 1,000 supply columns were 1,000 one-column nodes, each a rank-one update of the same
 * dense block */
static _Thread_local int g_amalg_sib = 0;
int schol_set_amalg_siblings(int on) { const int o = g_amalg_sib; g_amalg_sib = on; return o; }
static unsigned an_settings(void);
static int an_amd_competes(int m);
/* 17 October 2026: the ordering and the symbolic factorization alone (an estimate of the cost needs no more);
 * schol_attach_pattern adds the pattern of M and its offsets, which the numeric work needs */
SChol *schol_analyze_sym(int m, int *deg, int **nbr, size_t fillcap) {
    SAdj *adj = sx(sizeof(SAdj) * m);
    /* (29 November 2026, the QP developer) the lists copied into one block: an allocation a row cost about 200 instructions
     * with its free, 50,000 a solve on AUG2D (QP, the matrix analysed three times); a list the minimum-degree ordering grows
     * (sadj_add) is copied out of the block first */
    size_t tot_ = 0; for (int i = 0; i < m; i++) tot_ += (size_t)deg[i];
    int *pool_ = sxm(sizeof(int) * (tot_ + 1)), *w_ = pool_;
    for (int i = 0; i < m; i++) {
        adj[i].n = adj[i].cap = deg[i]; adj[i].pooled = 1;
        adj[i].a = w_; memcpy(w_, nbr[i], sizeof(int) * deg[i]); w_ += deg[i];
    }
    SChol *S = schol_analyze(m, adj, fillcap);
    if (S) { S->an_hit = g_an_hit; S->an_tot = g_an_tot; S->an_fl = g_an_fl; S->an_dense = g_amd_dense; S->an_set = an_settings();
             S->an_hit_other = g_an_hit_other; S->an_own = g_an_own; S->an_amd_tot = g_an_amd_tot; S->an_amd_fl = g_an_amd_fl;
             S->an_own_tot = g_an_own_tot; S->an_own_fl = g_an_own_fl; S->an_amdcmp = an_amd_competes(m); }
    for (int i = 0; i < m; i++) if (!adj[i].pooled) free(adj[i].a);
    free(pool_); free(adj);
    return S;
}
/* the analysis S (any caps) is the one schol_analyze_sym gives under (fillcap, flopcap; 0: none) and the present
 * settings: none of its attempts met a cap and none reached these */
int schol_analysis_fits(const SChol *S, size_t fillcap, double flopcap) {
    /* an AMD attempt stopped at a cap and the own ordering, which ran within every cap, was kept: with caps above
     * these, AMD fails again (the own ordering runs as it did) or completes with at least the fill and flops it had
     * reached; the own ordering then runs against it (capped at its flops and the caller's fill) as it did, and is
     * kept, with fewer flops. So the result is the same when the own ordering ran within the caps and its flops are
     * below AMD's at its stop (below the order where AMD runs without a competitor) */
    if (S && S->an_hit && !S->an_hit_other && S->an_own && S->an_amdcmp && S->an_set == an_settings() && S->an_dense == g_amd_dense
        && S->an_own_tot <= fillcap && (flopcap <= 0 || S->an_own_fl <= flopcap) && S->an_own_fl < S->an_amd_fl) return 1;
    return S && !S->an_hit && S->an_tot <= fillcap && (flopcap <= 0 || S->an_fl <= flopcap)
             && S->an_set == an_settings() && S->an_dense == g_amd_dense;
}
/* a key of the adjacency lists in their order (the analysis reads them in that order) */
uint64_t schol_adj_key(int m, const int *deg, int *const *nbr) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t)m;
    for (int i = 0; i < m; i++) {
        h = (h ^ (uint64_t)deg[i]) * 1099511628211ull;
        for (int q = 0; q < deg[i]; q++) h = (h ^ (uint64_t)nbr[i][q]) * 1099511628211ull;
    }
    return h;
}
static void mv_runs(const SChol *S);
void schol_attach_pattern(SChol *S, int *deg, int **nbr) {
    const int m = S->m;
    {
        /* pattern of M: for permuted column j, rows i >= j (permuted) with their offsets */
        size_t tot = (size_t)m;
        for (int r = 0; r < m; r++) tot += deg[r];
        S->mcp = sx(sizeof(int) * (m + 1));
        S->mri = sx(sizeof(int) * (tot / 2 + m + 1));
        S->moff = sx(sizeof(size_t) * (tot / 2 + m + 1));
        int *cnt = sx(sizeof(int) * (m + 1));
        for (int r = 0; r < m; r++) {
            const int pr = S->iperm[r];
            cnt[pr]++;                                            /* diagonal */
            for (int q = 0; q < deg[r]; q++) { const int pc = S->iperm[nbr[r][q]]; if (pc < pr) cnt[pc]++; }
        }
        S->mcp[0] = 0;
        for (int j = 0; j < m; j++) S->mcp[j + 1] = S->mcp[j] + cnt[j];
        memset(cnt, 0, sizeof(int) * (m + 1));
        /* rows visited in increasing permuted order: every column comes out sorted (the
         * per-column qsort was 5% of attr_vdp_d10_I) */
        for (int pr = 0; pr < m; pr++) {
            const int r = S->perm[pr];
            for (int q = 0; q < deg[r]; q++) { const int pc = S->iperm[nbr[r][q]]; if (pc < pr) S->mri[S->mcp[pc] + cnt[pc]++] = pr; }
            /* the diagonal is the first entry of its own column: all rows visited before pr
             * that land in column pr are < pr, which cannot happen (pc < pr only) */
            S->mri[S->mcp[pr] + cnt[pr]++] = pr;
        }
        free(cnt);
        /* 17 October 2026: the offsets by one merge of the column's rows (sorted) with its supernode's row list
         * (sorted, from the column's own position) instead of a binary search per entry: the same offsets
         * (broyden25: 20 million entries, 1.2 s -> see TRICKS) */
        for (int j = 0; j < m; j++) {
            const int k = S->snof[j], cc = j - S->ss[k], nr = S->pnr[k];
            const int *rw = S->prow + S->prp[k];
            const size_t base = S->pbase[k] + (size_t)cc * nr;
            int p = cc;
            for (int q = S->mcp[j]; q < S->mcp[j + 1]; q++) {
                const int i = S->mri[q];
                while (p < nr && rw[p] < i) p++;
                S->moff[q] = (p < nr && rw[p] == i) ? base + p : SIZE_MAX;
            }
        }
    }
    S->run_state = 0; mv_runs(S);
}
/* (1 November 2026, the SOCP developer; the owner's SOCP benchmark, the largest wide cones) the analysis of a dense m x m matrix
 * in the given order, without its pattern: one supernode of m columns and rows 0 .. m-1, the factor's places j m + i. The
 * general analysis of a complete pattern built m (m - 1) neighbour lists, copied them, computed and sorted every column of L
 * and compared them to find the one supernode: A047 (SOCP, 20,002 rows) 13 s for the lists and 34 s for the analysis, and
 * 4 GB of transient lists and 2.4 GB of the matrix's own pattern, which only the products with M use (the caller does not
 * use them). inplace: the factorization over the assembled values (pan == pmat). NULL when m (m + 1) / 2 exceeds the
 * column pointers' range */
SChol *schol_analyze_dense(int m, int inplace) {
    if (m < 1 || (double)m * (m + 1.0) / 2.0 >= 2147483647.0) return NULL;
    SChol *S = sx(sizeof(SChol));
    S->wk = sx(sizeof(struct SWk));
    { static long g_uidd = 1L << 40;          /* (the analyses' uids are distinct from the general ones') */
      #pragma omp atomic capture
      S->uid = ++g_uidd; }
    S->m = m;
    S->perm = sx(sizeof(int) * m); S->iperm = sx(sizeof(int) * m);
    for (int i = 0; i < m; i++) S->perm[i] = S->iperm[i] = i;
    S->cp = sx(sizeof(int) * (m + 1));
    { size_t p = 0; double fl = 0; for (int j = 0; j < m; j++) { S->cp[j] = (int)p; const double l = m - j; p += (size_t)(m - j); fl += l * l; } S->cp[m] = (int)p; S->nnz = p; S->flops = fl; }
    S->ci = NULL;
    S->ns = 1;
    S->ss = sx(sizeof(int) * 2); S->ss[0] = 0; S->ss[1] = m;
    S->snof = sx(sizeof(int) * m);                 /* (all in supernode 0: sx zeroes) */
    S->prp = sx(sizeof(int) * 2); S->prp[0] = 0; S->prp[1] = m;
    S->pnr = sx(sizeof(int) * 1); S->pnr[0] = m;
    S->pbase = sx(sizeof(size_t) * 2); S->pbase[0] = 0; S->pbase[1] = (size_t)m * m;
    S->prow = sx(sizeof(int) * m); for (int i = 0; i < m; i++) S->prow[i] = i;
    S->pan = S->pmat = NULL;
    S->pansz = (size_t)m * m;
    S->relind = sx(sizeof(int) * m);
    S->snhead = sx(sizeof(int) * 2); S->snnext = sx(sizeof(int) * 2); S->snptr = sx(sizeof(int) * 2);
    S->wrk = sx(sizeof(double) * m);
    S->hkey = NULL; S->hval = NULL; S->hmask = 0;
    S->acc = sx(sizeof(double) * m); S->acc2 = NULL;
    S->head = sx(sizeof(int) * m); S->next = sx(sizeof(int) * m); S->mark = sx(sizeof(int) * m); S->stack = sx(sizeof(int) * m);
    S->inplace = inplace != 0;
    return S;
}

SChol *schol_analyze_adj(int m, int *deg, int **nbr, size_t fillcap) {
    SChol *S = schol_analyze_sym(m, deg, nbr, fillcap);
    if (S) schol_attach_pattern(S, deg, nbr);
    return S;
}
/* (23 October 2026, the SOCP developer) the analysis S again, its ordering kept, with the relaxed amalgamation f: for a
 * caller that knows the factor's size only after the analysis (the QP method: its factors with long columns run their
 * narrow exact supernodes at a fraction of the dense kernels' rate). The pattern is the one attached to S. Returns the new
 * analysis, S freed; S itself when the new one fails */
static _Thread_local int g_nd_try;           /* (defined below with the dissection's settings) */
SChol *schol_reanalyze_amalg(SChol *S, double f) {
    if (!S || !S->mcp || !S->mri || !S->perm) return S;
    const int m = S->m;
    int *deg = calloc((size_t)m + 1, sizeof(int));
    for (int j = 0; j < m; j++) for (int q = S->mcp[j]; q < S->mcp[j + 1]; q++) { const int pr = S->mri[q]; if (pr != j) { deg[S->perm[pr]]++; deg[S->perm[j]]++; } }
    size_t tot = 0; for (int i = 0; i < m; i++) tot += deg[i];
    int *pool = brisk_try_malloc(sizeof(int) * (tot + 1)), **nbr = brisk_try_malloc(sizeof(int *) * ((size_t)m + 1)), *perm = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    if (!deg || !pool || !nbr || !perm) { free(deg); free(pool); free(nbr); free(perm); return S; }
    { size_t o = 0; for (int i = 0; i < m; i++) { nbr[i] = pool + o; o += deg[i]; deg[i] = 0; } }
    for (int j = 0; j < m; j++) for (int q = S->mcp[j]; q < S->mcp[j + 1]; q++) { const int pr = S->mri[q]; if (pr != j) { const int r = S->perm[pr], c = S->perm[j]; nbr[r][deg[r]++] = c; nbr[c][deg[c]++] = r; } }
    memcpy(perm, S->perm, sizeof(int) * (size_t)m);
    const int oamd = schol_set_amd(3), ond = g_nd_try; g_nd_try = 0;
    const double oam = schol_set_amalg(f);
    schol_set_perm(perm);
    SChol *S2 = schol_analyze_adj(m, deg, nbr, (size_t)1 << 32);
    schol_set_perm(NULL); schol_set_amalg(oam); schol_set_amd(oamd); g_nd_try = ond;
    free(deg); free(pool); free(nbr); free(perm);
    if (!S2) return S;
    schol_free(S);
    return S2;
}


#ifdef HAVE_AMD
#include "amd/amd.h"          /* 4.32: AMD is bundled (amd/, BSD-3-clause) */
/* 4.22: approximate minimum degree (SuiteSparse AMD, quotient graph: O(pattern) time and
 * memory) and a symbolic factorization along its elimination tree. The explicit-graph
 * minimum degree above costs O(flops) and gave up on the Schur patterns of the large
 * AC-OPF moment forms (case6468: m = 77,459). Same outputs as schol_order.            */
static int schol_symb_perm(int m, SAdj *adj, size_t fillcap, int *P, int **perm_out, int **cpat_len,
                           int ***cpat, double *flops_out, size_t *nnz_out);
static _Thread_local int g_amd = -1;
extern __thread double brisk_amd_deadline;
extern __thread const volatile int *brisk_amd_stop;
extern __thread int brisk_amd_capped;
int brisk_amd_stopped(void);
/* (3 November 2026) AMD's orders kept with the pattern they were made for. The LP method's estimate of a form counts the
 * factor in AMD's order (schol_amd_estimate_cap) and, once the form is chosen, its analysis ordered the same pattern by AMD
 * again: savsched1 (LP, 288,983 rows) 3.7 s and then 4.1 s for the same order. Both now give AMD the pattern in one canonical
 * form (each list sorted, no diagonal, no repeats), so the order depends on the pattern alone, and the order of a complete
 * run is kept (the last eight, with the pattern's size, entries and a hash): a later run on the same pattern takes it, and
 * its result is the order a fresh run would make, whatever ran before. */
static int amdc_cmp(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return x < y ? -1 : x > y; }
/* every list sorted at once by two counting passes (the transpose, then its transpose): time linear in the entries.
 * 1: not done (no memory, or an index outside 0..m-1), and nothing changed */
static int amd_sort_all(int m, const int *Ap, int *Ai) {
    const size_t nz = (size_t)Ap[m];
    int *cnt = brisk_try_calloc((size_t)m + 1, sizeof(int)), *pos = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *T = brisk_try_malloc(sizeof(int) * (nz + 1));
    if (!cnt || !pos || !T) { free(cnt); free(pos); free(T); return 1; }
    for (size_t q = 0; q < nz; q++) { const int k = Ai[q]; if (k < 0 || k >= m) { free(cnt); free(pos); free(T); return 1; } cnt[k + 1]++; }
    for (int k = 0; k < m; k++) cnt[k + 1] += cnt[k];                 /* cnt[k]: where the list of the rows holding k starts */
    for (int i = 0; i < m; i++) { pos[i] = Ap[i]; for (int q = Ap[i]; q < Ap[i + 1]; q++) T[cnt[Ai[q]]++] = i; }
    for (int k = 0, s = 0; k < m; k++) { const int e = cnt[k]; for (int q = s; q < e; q++) Ai[pos[T[q]]++] = k; s = e; }   /* (cnt[k] is now that list's end) */
    free(cnt); free(pos); free(T);
    return 0;
}
static size_t amd_canon(int m, int *Ap, int *Ai) {       /* in place; returns the entries left */
    size_t w = 0;
    /* (3 December 2026, the LP developer; the same canonical form, so the same order) when sorting the long lists one by
     * one would cost more than two passes over the whole pattern (the comparisons of the sorts, len*log2(len) a list,
     * against two moves an entry), all lists are sorted at once by counting. The normal equations of a set-covering LP
     * (scpm1: 5,000 rows, 8.5 million entries, lists of 1,700 in no order) took 0.27 s here at the estimate and again at
     * the analysis, of a solve of 4.7 s; 0.03 s by counting */
    { double qs = 0;
      for (int i = 0; i < m; i++) {
          const int a = Ap[i], b = Ap[i + 1];
          if (b - a <= 24) continue;
          int asc = 1; for (int q = a + 1; q < b; q++) if (Ai[q - 1] > Ai[q]) { asc = 0; break; }
          if (!asc) qs += (double)(b - a) * (double)(31 - __builtin_clz((unsigned)(b - a)));
      }
      if (qs > 2.0 * ((double)Ap[m] + (double)m)) amd_sort_all(m, Ap, Ai);
    }
    for (int i = 0; i < m; i++) {
        const int a = Ap[i], b = Ap[i + 1];
        /* (15 November 2026, the QP developer; the same canonical form, so the same order) a list that is already
         * ascending is not sorted again, and a short one by insertion: the library's qsort cost about 2,000 instructions
         * for a list of 17 neighbours, 545 lists a solve on a QP of 512 variables whose lists arrive sorted, 7 % of the
         * solve (two thirds of the ordering's time), at every solve whether the kept order is found or not */
        { int asc = 1; for (int q = a + 1; q < b; q++) if (Ai[q - 1] > Ai[q]) { asc = 0; break; }
          if (!asc) {
              if (b - a <= 24) { for (int q = a + 1; q < b; q++) { const int v = Ai[q]; int r = q; while (r > a && Ai[r - 1] > v) { Ai[r] = Ai[r - 1]; r--; } Ai[r] = v; } }
              else qsort(Ai + a, (size_t)(b - a), sizeof(int), amdc_cmp);
          } }
        Ap[i] = (int)w;
        int last = -1;
        for (int q = a; q < b; q++) { const int k = Ai[q]; if (k == i || k == last) continue; Ai[w++] = k; last = k; }
    }
    Ap[m] = (int)w;
    return w;
}
static uint64_t amd_hash(int m, const int *Ap, const int *Ai) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t)m;
    for (int i = 0; i < m; i++) { h = (h ^ (uint64_t)(Ap[i + 1] - Ap[i])) * 1099511628211ull; for (int q = Ap[i]; q < Ap[i + 1]; q++) h = (h ^ (uint64_t)(unsigned)Ai[q]) * 1099511628211ull; }
    return h;
}
#define AMDC_N 8
static struct { int m; size_t nz; uint64_t h; int *P; double fl, nnz; int fl_ok; unsigned age; } g_amdc[AMDC_N];
static unsigned g_amdc_clock = 0;
/* a kept order for the pattern (a copy in P, m entries); 1: found; *fl and *nnz the estimate's counts when *fl_ok */
static int amdc_get(int m, size_t nz, uint64_t h, int *P, double *fl, double *nnz, int *fl_ok) {
    int found = 0;
    #pragma omp critical(schol_amdcache)
    {
        for (int t = 0; t < AMDC_N && !found; t++) if (g_amdc[t].P && g_amdc[t].m == m && g_amdc[t].nz == nz && g_amdc[t].h == h) {
            memcpy(P, g_amdc[t].P, sizeof(int) * (size_t)m); if (fl) *fl = g_amdc[t].fl; if (nnz) *nnz = g_amdc[t].nnz; if (fl_ok) *fl_ok = g_amdc[t].fl_ok;
            g_amdc[t].age = ++g_amdc_clock; found = 1;
        }
    }
    return found;
}
static void amdc_put(int m, size_t nz, uint64_t h, const int *P, double fl, double nnz, int fl_ok) {
    int *c = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)); if (!c) return;
    brisk_persist(c);   /* (8 December 2026, ISSUES 978: kept across solves, out of the registry of the solve's allocations, alloc.h) */
    memcpy(c, P, sizeof(int) * (size_t)m);
    #pragma omp critical(schol_amdcache)
    {
        int t0 = -1;
        for (int t = 0; t < AMDC_N; t++) if (g_amdc[t].P && g_amdc[t].m == m && g_amdc[t].nz == nz && g_amdc[t].h == h) t0 = t;
        if (t0 >= 0 && g_amdc[t0].fl_ok >= fl_ok) { free(c); c = NULL; }
        else {
            if (t0 < 0) { t0 = 0; for (int t = 1; t < AMDC_N; t++) if (!g_amdc[t].P || (g_amdc[t0].P && g_amdc[t].age < g_amdc[t0].age)) t0 = t; }
            free(g_amdc[t0].P);
            g_amdc[t0].m = m; g_amdc[t0].nz = nz; g_amdc[t0].h = h; g_amdc[t0].P = c; g_amdc[t0].fl = fl; g_amdc[t0].nnz = nnz; g_amdc[t0].fl_ok = fl_ok;
            g_amdc[t0].age = ++g_amdc_clock;
        }
    }
}
static int schol_order_amd(int m, SAdj *adj, size_t fillcap, int **perm_out, int **cpat_len,
                           int ***cpat, double *flops_out, size_t *nnz_out) {
    /* (3 November 2026, the SOCP developer) the caller's ordering: AMD's copy of the pattern not made (the SOCP solver's full
     * system on CBLIB's beam30: 128 million entries, 1.5 s) */
    if (g_force_perm) {
        int *P = brisk_try_malloc(sizeof(int) * (m + 1)); if (!P) return 1;
        memcpy(P, g_force_perm, sizeof(int) * (size_t)m);
        return schol_symb_perm(m, adj, fillcap, P, perm_out, cpat_len, cpat, flops_out, nnz_out);
    }
    size_t nz = 0;
    for (int i = 0; i < m; i++) nz += adj[i].n;
    int *Ap = brisk_try_malloc(sizeof(int) * (m + 1)), *Ai = brisk_try_malloc(sizeof(int) * (nz + 1)), *P = brisk_try_malloc(sizeof(int) * (m + 1));
    if (!Ap || !Ai || !P) { free(Ap); free(Ai); free(P); return 1; }
    Ap[0] = 0;
    for (int i = 0; i < m; i++) { memcpy(Ai + Ap[i], adj[i].a, sizeof(int) * adj[i].n); Ap[i + 1] = Ap[i] + adj[i].n; }
    const int cache = !g_force_perm && g_amd_dense == 0;
    size_t cnz = 0; uint64_t ch = 0;
    { cnz = amd_canon(m, Ap, Ai); if (cache) ch = amd_hash(m, Ap, Ai); }
    double Control[AMD_CONTROL], Info[AMD_INFO];
    amd_defaults(Control);
    if (g_amd_dense != 0) Control[AMD_DENSE] = g_amd_dense;
    Control[AMD_AGGRESSIVE] = 1;
    int st = AMD_OK;
    if (g_force_perm) memcpy(P, g_force_perm, sizeof(int) * (size_t)m);       /* the caller's ordering */
    else if (cache && amdc_get(m, cnz, ch, P, NULL, NULL, NULL)) {
        if (getenv("BRISK_AMDBG")) printf("   [AMD: the order kept for the same pattern (m %d)]\n", m);
    } else {
        /* (1 November 2026) the analysis's stop flag and deadline to AMD itself (both on CLOCK_MONOTONIC): AMD was stoppable
         * only in the cost estimates, and a pattern whose ordering takes long held the result of the method beside it. A
         * multicommodity flow of the held-out set (LP, 251,005 rows): AMD over the fill cap and the dissection alone took
         * about 25 s; the dual simplex method beside it had its result after 3.7 s, returned at 19.3 s. Stopped part way,
         * AMD's order is incomplete: the analysis is stopped */
        const volatile int *os = brisk_amd_stop; const double od = brisk_amd_deadline;
        brisk_amd_stop = g_an_stopf; brisk_amd_deadline = g_an_sdl; brisk_amd_capped = 0;
        st = amd_order(m, Ap, Ai, P, Control, Info);
        const int stopped = brisk_amd_capped == 2 || brisk_amd_stopped();
        brisk_amd_stop = os; brisk_amd_deadline = od; brisk_amd_capped = 0;
        if (stopped) { g_an_stopped = 1; free(Ap); free(Ai); free(P); return 1; }
        if (cache && (st == AMD_OK || st == AMD_OK_BUT_JUMBLED)) amdc_put(m, cnz, ch, P, 0, 0, 0);
    }
    free(Ap); free(Ai);
    if (st != AMD_OK && st != AMD_OK_BUT_JUMBLED) { free(P); return 1; }
    return schol_symb_perm(m, adj, fillcap, P, perm_out, cpat_len, cpat, flops_out, nnz_out);
}
#endif
/* (23 October 2026) the cost of a factorization in AMD's order from AMD's own counts, without the symbolic factorization:
 * per pivot block of f columns over r rows below, AMD counts lnz = f r + f (f - 1) / 2 and s = sum_{k<f} (r + k)^2; the
 * columns' lengths with the diagonal are r + 1 .. r + f, so this file's measures (flops = sum of the squared lengths, nnz
 * = their sum) are flops = sum s + 2 lnz + m and nnz = lnz + m. AMD's counts are slight upper bounds (mass elimination
 * with approximate degrees; the rows AMD takes as dense it counts in every pivot's column, a rough bound, replaced since 31
 * October 2026 by the exact counts in AMD's order (amd_exact_counts): without its dense rows the estimate of
 * neos-4763324-toguru's default rule took 3.9 s instead of 2.1). It
 * keeps no state, so estimates can run on several threads at once. 0: done. */
#ifdef HAVE_AMD
extern __thread const volatile double *brisk_amd_cap;
extern __thread int brisk_amd_capped;
int brisk_amd_stopped(void);
#endif
/* (25 October 2026) with cap (may be NULL): the ordering stops once its count of the factor's work passes *cap (read as
 * it runs; the caller may lower it from another thread); the counts so far are then returned, a lower bound, and 2 */
/* (31 October 2026) the exact column counts of the Cholesky factor of a symmetric pattern (deg/nbr: both directions, no
 * diagonal) in the order P (P[k]: the vertex eliminated k-th), by the elimination tree and the row-subtree leaves of
 * Gilbert, Ng and Peyton (T. Davis, Direct Methods for Sparse Linear Systems, cs_etree, cs_post, cs_counts): time nearly
 * linear in the pattern. *flops_out = the sum of the squared column lengths (the diagonal included), *nnz_out = their sum,
 * the measures of schol_amd_estimate. 0: done, 1: out of memory */
static int amd_exact_counts_x(int m, const int *deg, int *const *nbr, const int *P, double *flops_out, double *nnz_out, int *par_out, int *cc_out);
__attribute__((unused)) static int amd_exact_counts(int m, const int *deg, int *const *nbr, const int *P, double *flops_out, double *nnz_out) {
    return amd_exact_counts_x(m, deg, nbr, P, flops_out, nnz_out, NULL, NULL);
}
/* (par_out, cc_out: when given, the elimination tree's parents and the factor's column counts, by position in the order) */
static int amd_exact_counts_x(int m, const int *deg, int *const *nbr, const int *P, double *flops_out, double *nnz_out, int *par_out, int *cc_out) {
    size_t nz = 0; for (int i = 0; i < m; i++) nz += (size_t)deg[i];
    int *ip = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *up = brisk_try_calloc((size_t)m + 2, sizeof(int)), *lo = brisk_try_calloc((size_t)m + 2, sizeof(int));
    int *ui = brisk_try_malloc(sizeof(int) * (nz + 1)), *li = brisk_try_malloc(sizeof(int) * (nz + 1));
    int *parent = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *anc = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *post = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    int *first = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *maxf = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *prevl = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    int *cc = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *head = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *nxt = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *stk = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    int rc = 1;
    if (!ip || !up || !lo || !ui || !li || !parent || !anc || !post || !first || !maxf || !prevl || !cc || !head || !nxt || !stk) goto out;
    for (int k = 0; k < m; k++) ip[P[k]] = k;
    /* in the permuted order: up[k] the entries above the diagonal of column k (rows < k), lo[k] those below (rows > k);
     * each pair is met from both of its ends, the duplicates are harmless to both passes */
    for (int v = 0; v < m; v++) for (int q = 0; q < deg[v]; q++) {
        const int a = ip[v], b = ip[nbr[v][q]]; if (a == b) continue;
        const int lo_ = a < b ? a : b, hi = a < b ? b : a; up[hi + 2]++; lo[lo_ + 2]++;
    }
    for (int k = 0; k < m; k++) { up[k + 2] += up[k + 1]; lo[k + 2] += lo[k + 1]; }
    for (int v = 0; v < m; v++) for (int q = 0; q < deg[v]; q++) {
        const int a = ip[v], b = ip[nbr[v][q]]; if (a == b) continue;
        const int lo_ = a < b ? a : b, hi = a < b ? b : a; ui[up[hi + 1]++] = lo_; li[lo[lo_ + 1]++] = hi;
    }
    /* the elimination tree (cs_etree, with path compression) */
    for (int k = 0; k < m; k++) {
        parent[k] = -1; anc[k] = -1;
        for (int p = up[k]; p < up[k + 1]; p++) {
            int i = ui[p];
            while (i != -1 && i < k) { const int in = anc[i]; anc[i] = k; if (in == -1) parent[i] = k; i = in; }
        }
    }
    /* its postorder (cs_post) */
    for (int j = 0; j < m; j++) head[j] = -1;
    for (int j = m - 1; j >= 0; j--) if (parent[j] != -1) { nxt[j] = head[parent[j]]; head[parent[j]] = j; }
    { int k = 0; for (int j = 0; j < m; j++) if (parent[j] == -1) {
        int top = 0; stk[0] = j;
        while (top >= 0) { const int pp = stk[top], c = head[pp]; if (c == -1) { top--; post[k++] = pp; } else { head[pp] = nxt[c]; stk[++top] = c; } }
    } }
    /* the counts (cs_counts, the symmetric case): cc[j] = 1 at a leaf of the tree, then +1 for each row subtree it is a leaf
     * of, -1 at the least common ancestors, summed up the tree */
    for (int j = 0; j < m; j++) { first[j] = -1; maxf[j] = -1; prevl[j] = -1; anc[j] = j; }
    for (int k = 0; k < m; k++) { int j = post[k]; cc[j] = first[j] == -1 ? 1 : 0; for (; j != -1 && first[j] == -1; j = parent[j]) first[j] = k; }
    for (int k = 0; k < m; k++) {
        const int j = post[k];
        if (parent[j] != -1) cc[parent[j]]--;
        for (int p = lo[j]; p < lo[j + 1]; p++) {
            const int i = li[p];
            if (first[j] <= maxf[i]) continue;
            maxf[i] = first[j];
            const int jp = prevl[i]; prevl[i] = j;
            cc[j]++;
            if (jp == -1) continue;
            int q = jp; while (q != anc[q]) q = anc[q];
            for (int s = jp, sp; s != q; s = sp) { sp = anc[s]; anc[s] = q; }
            cc[q]--;
        }
        if (parent[j] != -1) anc[j] = parent[j];
    }
    for (int j = 0; j < m; j++) if (parent[j] != -1) cc[parent[j]] += cc[j];
    { double fl = 0, s = 0; for (int j = 0; j < m; j++) { fl += (double)cc[j] * cc[j]; s += cc[j]; } *flops_out = fl; *nnz_out = s; }
    if (par_out) memcpy(par_out, parent, sizeof(int) * (size_t)m);
    if (cc_out) memcpy(cc_out, cc, sizeof(int) * (size_t)m);
    rc = 0;
out:
    free(ip); free(up); free(lo); free(ui); free(li); free(parent); free(anc); free(post); free(first); free(maxf); free(prevl); free(cc); free(head); free(nxt); free(stk);
    return rc;
}
int schol_amd_estimate_cap(int m, const int *deg, int *const *nbr, const volatile double *cap, double *flops_out, double *nnz_out);
int schol_amd_estimate(int m, const int *deg, int *const *nbr, double *flops_out, double *nnz_out) {
    return schol_amd_estimate_cap(m, deg, nbr, NULL, flops_out, nnz_out);
}
/* 7 November 2026: the exact factor counts of a given order (the elimination tree and the column counts, nearly linear in
 * the pattern), for a caller that costs an order before analysing it (the SDP solver's compressed dissection) */
int schol_exact_counts(int m, const int *deg, int *const *nbr, const int *P, double *flops_out, double *nnz_out) {
#ifdef HAVE_AMD
    return amd_exact_counts(m, deg, nbr, P, flops_out, nnz_out);
#else
    (void)m; (void)deg; (void)nbr; (void)P; (void)flops_out; (void)nnz_out; return 1;
#endif
}
/* (25 November 2026, the LP developer) The exact counts of an order from position k0 on: the sum of the squared column
 * lengths and their sum over the positions k0..m-1. With the vertices before k0 eliminated first, these are the counts of
 * the factor of their Schur complement in the rest of the order (the LP method prices a bordered matrix this way on the
 * graph of rows and columns, without forming the pattern of the normal equations). 0: done */
static _Thread_local double g_cnt_upd = 0;      /* (the last schol_exact_counts_from: the entries of the updates between supernodes) */
double schol_exact_counts_upd(void) { return g_cnt_upd; }
int schol_exact_counts_from(int m, const int *deg, int *const *nbr, const int *P, int k0, double *flops_out, double *nnz_out) {
#ifdef HAVE_AMD
    int *cc = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *par = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)); double f = 0, s = 0; int rc = 1;
    if (cc && par && amd_exact_counts_x(m, deg, nbr, P, &f, &s, par, cc) == 0) {
        double u = 0;
        f = 0; s = 0; for (int k = k0 < 0 ? 0 : k0; k < m; k++) { f += (double)cc[k] * cc[k]; s += cc[k];
            /* (the last column of a supernode: the next one is not its parent with one entry fewer) the entries of its update, schol_upd_entries */
            if (!(k + 1 < m && par[k] == k + 1 && cc[k + 1] == cc[k] - 1)) u += (double)(cc[k] - 1) * (cc[k] - 1); }
        *flops_out = f; *nnz_out = s; g_cnt_upd = u; rc = 0;
    }
    free(cc); free(par); return rc;
#else
    (void)m; (void)deg; (void)nbr; (void)P; (void)k0; (void)flops_out; (void)nnz_out; return 1;
#endif
}
/* (25 November 2026, the LP developer) An order of a quasi-definite matrix whose vertices of the two signs are mixed (sg[v]
 * by original index: > 0 the positive definite part, < 0 the negative): within each run of consecutive vertices whose
 * columns of the factor nest (each the parent of the one before, with one entry fewer: a supernode of the factor), the
 * positive vertices are put first, then the negative ones, each group in its order. The analysis keeps the two signs in
 * separate supernodes (schol_set_snsign), so a run that alternates would be cut into supernodes of a vertex or two;
 * grouped, it gives at most two. Any order within such a run has at most the same fill (a vertex of the run moved before
 * another has, when it is eliminated, neighbours among the run and the run's common rows below only). P (perm[new] = old)
 * is rewritten; the counts returned are those of the order given (the grouped one's are at most these). 0: done. */
int schol_group_signs(int m, const int *deg, int *const *nbr, int *P, const signed char *sg, double *flops_out, double *nnz_out) {
#ifdef HAVE_AMD
    int *par = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *cc = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *tmp = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    int rc = 1;
    if (par && cc && tmp && amd_exact_counts_x(m, deg, nbr, P, flops_out, nnz_out, par, cc) == 0) {
        for (int k0 = 0; k0 < m; ) {
            int k1 = k0; while (k1 + 1 < m && par[k1] == k1 + 1 && cc[k1 + 1] == cc[k1] - 1) k1++;
            if (k1 > k0) {
                int q = 0;
                for (int k = k0; k <= k1; k++) if (sg[P[k]] > 0) tmp[q++] = P[k];
                for (int k = k0; k <= k1; k++) if (!(sg[P[k]] > 0)) tmp[q++] = P[k];
                memcpy(P + k0, tmp, sizeof(int) * (size_t)q);
            }
            k0 = k1 + 1;
        }
        rc = 0;
    }
    free(par); free(cc); free(tmp);
    return rc;
#else
    (void)m; (void)deg; (void)nbr; (void)P; (void)sg; (void)flops_out; (void)nnz_out; return 1;
#endif
}
/* (15 November 2026, the QP developer) AMD's order of a pattern alone, through the same canonical form and the same kept
 * orders as the analysis and the estimate: perm[new] = old (m entries), with AMD's counts when it ran here. For a caller
 * that has its own symbolic step (the QP method's column-by-column factorization, qpldl.c) and needs of this file only
 * the order. 0: an order; 1: none (no AMD, no memory, AMD's failure); 3: stopped by the deadline. Read-only for the
 * analysis: it adds an order to the kept ones as the estimate does. */
int schol_amd_perm(int m, const int *deg, int *const *nbr, int *perm, double *flops_out, double *nnz_out) {
#ifndef HAVE_AMD
    (void)m; (void)deg; (void)nbr; (void)perm; (void)flops_out; (void)nnz_out; return 1;
#else
    if (brisk_amd_stopped()) return 3;
    size_t nz = 0;
    for (int i = 0; i < m; i++) nz += (size_t)deg[i];
    int *Ap = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *Ai = brisk_try_malloc(sizeof(int) * (nz + 1));
    if (!Ap || !Ai) { free(Ap); free(Ai); return 1; }
    Ap[0] = 0;
    for (int i = 0; i < m; i++) { memcpy(Ai + Ap[i], nbr[i], sizeof(int) * (size_t)deg[i]); Ap[i + 1] = Ap[i] + deg[i]; }
    const int cache = 1;
    size_t cnz = 0; uint64_t ch = 0;
    if (cache) {
        cnz = amd_canon(m, Ap, Ai); ch = amd_hash(m, Ap, Ai);
        double cf = 0, cn = 0; int cok = 0;
        if (amdc_get(m, cnz, ch, perm, &cf, &cn, &cok)) { free(Ap); free(Ai); if (flops_out) *flops_out = cok ? cf : -1.0; if (nnz_out) *nnz_out = cok ? cn : -1.0; return 0; }
    }
    double Control[AMD_CONTROL], Info[AMD_INFO];
    amd_defaults(Control);
    Control[AMD_AGGRESSIVE] = 1;
    const int st = amd_order(m, Ap, Ai, perm, Control, Info);
    free(Ap); free(Ai);
    if (st != AMD_OK && st != AMD_OK_BUT_JUMBLED) return brisk_amd_stopped() ? 3 : 1;
    const double fl = Info[AMD_NMULTSUBS_LU] + 2.0 * Info[AMD_LNZ] + m, nn = Info[AMD_LNZ] + m;
    if (flops_out) *flops_out = fl;
    if (nnz_out) *nnz_out = nn;
    if (cache) amdc_put(m, cnz, ch, perm, fl, nn, Info[AMD_NDENSE] > 0 ? 0 : 1);
    return 0;
#endif
}
int schol_amd_estimate_cap(int m, const int *deg, int *const *nbr, const volatile double *cap, double *flops_out, double *nnz_out) {
#ifndef HAVE_AMD
    (void)m; (void)deg; (void)nbr; (void)cap; (void)flops_out; (void)nnz_out; return 1;
#else
    if (brisk_amd_stopped()) return 3;      /* (28 October 2026: stopped before the copy, as AMD_order stops before its passes) */
    size_t nz = 0;
    for (int i = 0; i < m; i++) nz += (size_t)deg[i];
    int *Ap = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *Ai = brisk_try_malloc(sizeof(int) * (nz + 1)), *P = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    if (!Ap || !Ai || !P) { free(Ap); free(Ai); free(P); return 1; }
    Ap[0] = 0;
    for (int i = 0; i < m; i++) { memcpy(Ai + Ap[i], nbr[i], sizeof(int) * (size_t)deg[i]); Ap[i + 1] = Ap[i] + deg[i]; }
    const int cache = 1;
    size_t cnz = 0; uint64_t ch = 0;
    if (cache) {
        cnz = amd_canon(m, Ap, Ai); ch = amd_hash(m, Ap, Ai);
        double cf = 0, cn = 0; int cok = 0;
        if (amdc_get(m, cnz, ch, P, &cf, &cn, &cok) && cok) { free(Ap); free(Ai); free(P); *flops_out = cf; *nnz_out = cn; return 0; }
    }
    double Control[AMD_CONTROL], Info[AMD_INFO];
    /* (7 December 2026) Rows of large degree that stay below AMD's dense-row threshold (10 sqrt(m)) make AMD slow: every
     * pivot next to such a row scans the row's list of elements, which grows to the row's degree, so a row of degree d costs
     * about d^2 steps. An LP of production planning (633,625 rows; 120 capacity rows of degree 3,000 to 5,462, every other
     * row below 30; threshold 7,960): AMD took 27.3 s of the interior-point method's 36.8 s, for a factor of 4.4e6
     * entries. The rule: when the work W = sum of c^2 over the rows with sqrt(m) < d <= 10 sqrt(m), c the number of a row's
     * neighbours of degree at most sqrt(m), is more than 30 passes
     * over the pattern, order first with these rows taken as dense (threshold sqrt(m): 0.14 s on that LP, a factor of
     * 1.0e7 entries) and count the factor exactly; when AMD's predicted time for these rows (5e-9 s a step: 7.6e-9 measured
     * on that LP, 4.8e-9 on one of 186,474 rows) exceeds the predicted time of all the factorizations and solves in that
     * order (50 iterations at 2.5e-10 s a flop and 2e-9 s an entry of the factor: on these LPs the larger factor, whose
     * extra entries are in the dense rows at the end, made no measurable difference to an iteration), no better order
     * can repay it and this order is kept. Otherwise AMD runs as before. Three production-planning LPs, the
     * interior-point method with crossover: 40.9 -> 13.7 s, 4.8 -> 3.0 s, and the third (2.0 s) not taken by the rule.
     * BRISK_AMDHUB=0: the rule off; 2: the first order always kept (tests) */
    static int hub_ = -1; if (hub_ < 0) { const char *e_ = getenv("BRISK_AMDHUB"); hub_ = e_ ? atoi(e_) : 1; }
    double hubw = 0;
    { const double sq = sqrt((double)m), dth = 10 * sq > 16 ? 10 * sq : 16;
      /* (the neighbours counted are the rows of small degree: each of them, when it is eliminated, adds an element to the
       * row's list and scans it; neighbours of large degree are merged with the row or absorbed. A dense block of 6,000
       * rows was priced at 5e9 steps by the degrees alone, 25 s, where AMD takes 0.26 s) */
      /* (7 December 2026) ... and only the neighbours whose elements stay apart: two neighbours that are adjacent to each
       * other give one element (the second pivot absorbs the first one's), and neighbours with the same pattern give equal
       * elements, absorbed as well. So the count is a greedy set of neighbours of small degree, no two adjacent, with
       * distinct patterns. By the degrees alone the work was overpredicted 5 to 200 times on LPs whose rows of large degree
       * sit in a banded structure (irish-electricity: 0.7 to 3 s predicted, 0.13 s taken), and the trial order below was
       * computed and declined up to nine times a solve */
      if (hub_) { int *mk_ = (int *)brisk_try_calloc((size_t)m + 1, sizeof(int)); uint64_t *hs_ = (uint64_t *)brisk_try_malloc(sizeof(uint64_t) * ((size_t)(dth < m ? dth : m) + 2)); double wdeg_ = 0;
        if (mk_ && hs_) for (int i = 0; i < m; i++) if (deg[i] > sq && deg[i] <= dth) { int nc = 0; double cd = 0;
            for (int e = 0; e < deg[i]; e++) { const int j = nbr[i][e]; if (deg[j] > sq) continue;
                cd++; if (mk_[j] == i + 1) continue;
                uint64_t h = 0;
                for (int f = 0; f < deg[j]; f++) { const int k = nbr[j][f]; if (k == i) continue;
                    uint64_t z = (uint64_t)k + 0x9E3779B97F4A7C15ULL; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; h += z ^ (z >> 31);
                    if (deg[k] <= sq) mk_[k] = i + 1; }
                hs_[nc++] = h; }
            /* (the distinct patterns: sort the sums) */
            for (int a = 1; a < nc; a++) { const uint64_t v = hs_[a]; int b = a - 1; if (hs_[b] <= v) continue; while (b >= 0 && hs_[b] > v) { hs_[b + 1] = hs_[b]; b--; } hs_[b + 1] = v; }
            double c = nc > 0; for (int a = 1; a < nc; a++) if (hs_[a] != hs_[a - 1]) c++;
            hubw += c * c; wdeg_ += cd * cd; }
        free(mk_); free(hs_);
        if (getenv("BRISK_AMDBG")) printf("   [AMD: work %.3g (by the degrees alone %.3g); m %d, nz %.3g, work/(nz+m) %.1f]\n", hubw, wdeg_, m, (double)nz, hubw / ((double)nz + m)); } }
    int st = AMD_INVALID, capped = 0;
    for (int pass = hubw > 30.0 * ((double)nz + m) ? 0 : 1; pass < 2; pass++) {
        amd_defaults(Control);
        Control[AMD_AGGRESSIVE] = 1;
        if (pass == 0) Control[AMD_DENSE] = 1;
        brisk_amd_cap = cap; brisk_amd_capped = 0;
        const double tdbg_ = omp_get_wtime();
        st = amd_order(m, Ap, Ai, P, Control, Info);
        if (getenv("BRISK_AMDBG")) printf("   [AMD: pass %d, %.3f s; m %d, nz %.3g, work/(nz+m) %.1f]\n", pass, omp_get_wtime() - tdbg_, m, (double)nz, hubw / ((double)nz + m));
        capped = brisk_amd_capped;
        brisk_amd_cap = NULL; brisk_amd_capped = 0;
        if (st != AMD_OK && st != AMD_OK_BUT_JUMBLED) { if (pass == 0) continue; break; }
        *flops_out = Info[AMD_NMULTSUBS_LU] + 2.0 * Info[AMD_LNZ] + m;
        *nnz_out = Info[AMD_LNZ] + m;
        /* (31 October 2026) with rows AMD took as dense (eliminated last), its counts join each of them to every pivot: an upper
         * bound that can be far off. The exact column counts of the factor in AMD's order instead (amd_exact_counts, nearly
         * linear in the pattern). The dual form of an LAD regression (LP, 12,000 rows, 2,000 of them dense) was priced at 4.3e10
         * flops an iteration for a factor of 3e6 entries, so its primal form with 2,000 dense columns apart was chosen: 33 s of
         * its 44 s, the dual form 8.8 s */
        if (!capped && Info[AMD_NDENSE] > 0) {
            double fl = 0, nz_ = 0;
            if (amd_exact_counts(m, deg, nbr, P, &fl, &nz_) == 0) { *flops_out = fl; *nnz_out = nz_; }
        }
        if (pass == 0 && getenv("BRISK_AMDBG")) printf("   [AMD: rows of large degree, work %.3g (%.2f s predicted); with them last: %.3g flops, %.3g entries (%.2f s predicted for 50 iterations)%s]\n", hubw, 5e-9 * hubw, *flops_out, *nnz_out, 50.0 * (2.5e-10 * *flops_out + 2e-9 * *nnz_out), capped ? "; capped" : "");
        if (pass == 0 && (capped || (hub_ != 2 && 5e-9 * hubw <= 50.0 * (2.5e-10 * *flops_out + 2e-9 * *nnz_out)))) continue;
        break;
    }
    free(Ap); free(Ai);
    if (st != AMD_OK && st != AMD_OK_BUT_JUMBLED) { free(P); return 1; }
    if (cache && !capped) amdc_put(m, cnz, ch, P, *flops_out, *nnz_out, 1);   /* (a complete order only) */
    free(P);
    return capped == 2 ? 3 : capped ? 2 : 0;     /* (26 October 2026: 3, stopped by the deadline or the stop flag) */
#endif
}
/* symbolic factorization along the elimination order P (P[k] = vertex eliminated k-th;
 * takes P); same outputs as schol_order */
__attribute__((unused)) static int schol_symb_perm(int m, SAdj *adj, size_t fillcap, int *P, int **perm_out, int **cpat_len,
                           int ***cpat, double *flops_out, size_t *nnz_out) {
    int *ip = sx(sizeof(int) * m), *mark = sx(sizeof(int) * m), *head = sx(sizeof(int) * (m + 1)), *nxt = sx(sizeof(int) * (m + 1));
    int *plen = sx(sizeof(int) * m), **pat = sx(sizeof(int *) * ((size_t)m + 1)), *buf = sx(sizeof(int) * (m + 1));
    /* (29 November 2026, the QP developer) the columns' patterns in a few blocks, each twice the size of the one before
     * (none is moved or copied, so the memory needed is at most about twice the patterns'), and pat[m] the list of the
     * blocks (sc_pat_free): an allocation a column cost about 250 instructions with its free, 48,000 a solve on AUG2D
     * (QP). The patterns are those of a block a column */
    int **blk_ = sx(sizeof(int *) * 66); int nb_ = 0; size_t bcap_ = (size_t)2 * m + 64, bused_ = 0; int *cur_ = NULL;
    for (int j = 0; j < m; j++) { ip[P[j]] = j; mark[j] = -1; head[j] = -1; }
    size_t total = 0;
    double flops = 0;
    int rc = 0;
    for (int j = 0; j < m && !rc; j++) {
        const int v = P[j];
        int len = 0;
        buf[len++] = v; mark[v] = j;
        for (int q = 0; q < adj[v].n; q++) { const int u = adj[v].a[q]; if (ip[u] > j && mark[u] != j) { mark[u] = j; buf[len++] = u; } }
        for (int c = head[j]; c >= 0; c = nxt[c])
            for (int q = 1; q < plen[c]; q++) { const int u = pat[c][q]; if (mark[u] != j) { mark[u] = j; buf[len++] = u; } }
        total += (size_t)len;
        flops += (double)len * len;
        if (an_over(total, flops, fillcap)) { rc = 1; break; }
        if (!cur_ || bused_ + (size_t)len > bcap_) {
            if (cur_) bcap_ *= 2;
            if (bcap_ < (size_t)len) bcap_ = (size_t)len;
            cur_ = blk_[nb_++] = sxm(sizeof(int) * bcap_); bused_ = 0;   /* (nb_ <= 64: the blocks double) */
        }
        pat[j] = cur_ + bused_; bused_ += (size_t)len;
        memcpy(pat[j], buf, sizeof(int) * len);
        plen[j] = len;
        int par = m;
        for (int q = 1; q < len; q++) if (ip[buf[q]] < par) par = ip[buf[q]];
        if (par < m) { nxt[j] = head[par]; head[par] = j; }
    }
    free(ip); free(mark); free(head); free(nxt); free(buf);
    pat[m] = (int *)blk_;
    if (rc) { sc_pat_free(pat, m); free(plen); free(P); return 1; }
    *perm_out = P; *cpat = pat; *cpat_len = plen; *flops_out = flops; *nnz_out = total;
    return 0;
}

int g_nd_block = 0;          /* 4.22: set around analyses of quasi-definite (signed) matrices */
#ifdef HAVE_CHOLMOD
#include <suitesparse/cholmod.h>
/* 4.22: CHOLMOD's nested dissection (METIS node bisection recursively, CCOLAMD on the
 * separator tree) with large leaves (nd_small 5000). On the AC-OPF Schur patterns it beats
 * AMD from about m = 30000: case9241 6.2e10 against 8.3e10 flops, case6468 1.58e10 against
 * 1.69e10, case2869 1.02e9 against 1.11e9 (plain METIS_NodeND was 5-60% worse than AMD). */
static int schol_order_nesdis(int m, SAdj *adj, size_t fillcap, int **perm_out, int **cpat_len,
                              int ***cpat, double *flops_out, size_t *nnz_out) {
    size_t nz = 0;
    for (int i = 0; i < m; i++) for (int q = 0; q < adj[i].n; q++) if (adj[i].a[q] > i) nz++;
    if (nz + (size_t)m >= (size_t)INT32_MAX) return 1;
    cholmod_common c;
    cholmod_start(&c);
    c.print = 0;
    cholmod_sparse *A = cholmod_allocate_sparse(m, m, nz + m, 0, 1, -1, CHOLMOD_PATTERN, &c);
    if (!A) { cholmod_finish(&c); return 1; }
    int *Ap = A->p, *Ai = A->i;
    size_t w = 0;
    for (int j = 0; j < m; j++) {
        Ap[j] = (int)w; Ai[w++] = j;
        for (int q = 0; q < adj[j].n; q++) if (adj[j].a[q] > j) Ai[w++] = adj[j].a[q];
    }
    Ap[m] = (int)w;
    cholmod_sort(A, &c);      /* METIS's partitions depend on the adjacency order */
    static int nds = -1;
    if (nds < 0) { const char *e = getenv("BRISK_NDSMALL"); nds = e ? atoi(e) : 5000; }
    c.current = 0;
    c.method[0].ordering = CHOLMOD_NESDIS;
    c.method[0].nd_small = nds;
    c.method[0].nd_camd = 1;
    int *Perm = brisk_try_malloc(sizeof(int) * (m + 1)), *CP = brisk_try_malloc(sizeof(int) * (m + 1)), *CM = brisk_try_malloc(sizeof(int) * (m + 1));
    const int64_t nc = (Perm && CP && CM) ? cholmod_nested_dissection(A, NULL, 0, Perm, CP, CM, &c) : -1;
    cholmod_free_sparse(&A, &c);
    cholmod_finish(&c);
    free(CP); free(CM);
    if (nc < 0) { free(Perm); return 1; }
    return schol_symb_perm(m, adj, fillcap, Perm, perm_out, cpat_len, cpat, flops_out, nnz_out);
}
#endif


/* 5.5: the own nested dissection (nd.c); the order is kept when its factorization is cheaper than AMD's */
int nd_order(int n, const int *xadj, const int *adjncy, int *perm);
static _Thread_local int g_nd_try = 0, g_nd_used = 0;
/* (26 October 2026, ISSUES 526: per thread; analyses run on several threads at once, and one's realloc freed the order
 * another was copying) */
/* (the order cache, schol_analyze; 25 November 2026: two entries, the older replaced: the LP method prices two patterns
 * with the dissection, with and without its long columns, before it sets up one of them) */
#define ORDC_N 2
static _Thread_local struct { int *P; int m, used; double ned; uint64_t h; unsigned set, age; } g_ordc[ORDC_N];
static _Thread_local unsigned g_ordc_clock = 0;
/* (25 November 2026) the patterns on which METIS's dissection did not win against AMD's order (four, the oldest replaced):
 * an analysis of the same pattern does not run it again (a priced estimate, then the set-up) */
static _Thread_local struct { int m; double ned; uint64_t h; unsigned set; } g_metlost[4];
static _Thread_local unsigned g_metlost_n = 0;
void schol_set_nd(int on) { g_nd_try = on; }
/* (13 November 2026; the MIP developer's AddressSanitizer run, the LP race at four threads) the per-thread caches of this file freed when
 * their thread ends: the order cache above and the triangular solves' scratch (tps_fwd_unit_i). They are kept per thread between
 * solves, and a thread that ends (the race's interior-point thread, an OpenMP team's threads) left them allocated: netdiversion's
 * root LP (MIPLIB 2017) 408,156 bytes in 4 blocks, of them 398,324 the order cache (schol_analyze) and 6,432 the scratch. A key with a
 * destructor, set for a thread when it first allocates either */
static pthread_key_t g_tls_key; static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT; static _Thread_local int g_tls_reg = 0;
static _Thread_local double **g_tps_tp = NULL;     /* (the address of the scratch pointer of tps_fwd_unit_i, this thread's) */
static void tls_dtor(void *p) {
    (void)p;
    for (int t = 0; t < ORDC_N; t++) { free(g_ordc[t].P); g_ordc[t].P = NULL; g_ordc[t].m = 0; }
    if (g_tps_tp) { free(*g_tps_tp); *g_tps_tp = NULL; g_tps_tp = NULL; }
}
static void tls_key_make(void) { pthread_key_create(&g_tls_key, tls_dtor); }
static void tls_register(void) { if (!g_tls_reg) { pthread_once(&g_tls_once, tls_key_make); pthread_setspecific(g_tls_key, (void *)1); g_tls_reg = 1; } }
/* the dissection's time budget in factorizations' worth of AMD's flops (at 2e10 a second, at least a second; 10 for the LP
 * method; a caller that expects fewer factorizations sets fewer; 0: the default) */
static _Thread_local double g_nd_budget = 0;
void schol_set_nd_budget(double factorizations) { g_nd_budget = factorizations; }
extern int g_nd_block;
static unsigned an_settings(void) { return (unsigned)((g_amd == 3 ? 2 : g_amd) + 2) |     /* (25 November 2026: mode 3, an estimate under a cap, keyed as mode 2: an order it completes is the one mode 2 makes, and the set-up after a priced estimate ran the dissection again: dlr1, LP, 6 s) */
        (unsigned)(g_nd_try >= 2) << 11 | (unsigned)(g_nd_try != 0) << 8 | (unsigned)(g_nd_block != 0) << 9 | (unsigned)(g_force_perm != NULL) << 10; }
int schol_nd_used(void) { return g_nd_used; }
/* (25 November 2026, the LP developer) schol_order_nd with the bundled METIS's nested dissection in place of nd.c's (the same
 * graph, the same convention perm[new] = old; the same order at any number of threads): set for one call by the analysis below */
static _Thread_local int g_ord_metis = 0;
#ifdef HAVE_METIS
static int schol_metis_nd(int m, int *xadj, int *adjncy, int *P) {
    extern int METIS_NodeND(int *nvtxs, int *xadj, int *adjncy, int *vwgt, int *options, int *perm, int *iperm);
    extern void BRISK_METIS_SetThreads(int nt);
    int nv = m, *ip = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    if (!ip) return 1;
#ifdef _OPENMP
    BRISK_METIS_SetThreads(omp_in_parallel() ? 1 : omp_get_max_threads());
#else
    BRISK_METIS_SetThreads(1);
#endif
    const int ok = METIS_NodeND(&nv, xadj, adjncy, NULL, NULL, P, ip) == 1;
    free(ip);
    return ok ? 0 : 1;
}
#endif
static int schol_order_nd(int m, SAdj *adj, size_t fillcap, int **perm_out, int **cpat_len,
                          int ***cpat, double *flops_out, size_t *nnz_out) {
    size_t nz = 0;
    for (int i = 0; i < m; i++) nz += adj[i].n;
    if (nz >= (size_t)INT32_MAX) return 1;
    int *xadj = brisk_try_malloc(sizeof(int) * (m + 1)), *adjncy = brisk_try_malloc(sizeof(int) * (nz + 1)), *P = brisk_try_malloc(sizeof(int) * (m + 1));
    if (!xadj || !adjncy || !P) { free(xadj); free(adjncy); free(P); return 1; }
    size_t w = 0;
    xadj[0] = 0;
    for (int i = 0; i < m; i++) {
        for (int q = 0; q < adj[i].n; q++) if (adj[i].a[q] != i) adjncy[w++] = adj[i].a[q];
        xadj[i + 1] = (int)w;
    }
    { const char *dp = getenv("BRISK_NDDUMP");     /* (27 October 2026, the SOCP developer, experiments: the graph handed to the
                                                     * dissection, as bench/simplex_dev/ndtest.c reads it; file.k for the k-th) */
      if (dp) { static int k_ = 0; char fn[512]; snprintf(fn, sizeof fn, "%s.%d", dp, k_++); FILE *fd = fopen(fn, "w");
        if (fd) { fprintf(fd, "%d\n", m); for (int i = 0; i < m; i++) { for (int q = xadj[i]; q < xadj[i + 1]; q++) fprintf(fd, "%d ", adjncy[q]); fputc('\n', fd); } fclose(fd); } } }
#ifdef HAVE_METIS
    const int st = g_ord_metis ? schol_metis_nd(m, xadj, adjncy, P) : nd_order(m, xadj, adjncy, P);
#else
    const int st = nd_order(m, xadj, adjncy, P);
#endif
    free(xadj); free(adjncy);
    if (st) { free(P); return 1; }
    return schol_symb_perm(m, adj, fillcap, P, perm_out, cpat_len, cpat, flops_out, nnz_out);
}
/* (8 December 2026, the C library's audit, ISSUES 978) schol_order_nd on a thread of a parallel region: an allocation that
 * fails in it (schol_oom records it, brisk.h) ends the try, 1 and no order returned (its memory not freed) */
static int schol_order_nd_par(int m, SAdj *adj, size_t fillcap, int **perm_out, int **cpat_len,
                              int ***cpat, double *flops_out, size_t *nnz_out) {
    volatile int r = 1;
    BRISK_PAR_GUARD(r = schol_order_nd(m, adj, fillcap, perm_out, cpat_len, cpat, flops_out, nnz_out),
                    (r = 1, *perm_out = NULL, *cpat_len = NULL, *cpat = NULL));
    return r;
}
#ifdef HAVE_AMD
static int g_amd_big = -1;
#endif
/* (the own ordering competes with a completed AMD order: automatic mode below BRISK_AMDBIG) */
static int an_amd_competes(int m) {
#ifdef HAVE_AMD
    return g_amd == 1 && g_amd_big > 0 && m < g_amd_big;
#else
    (void)m; return 0;
#endif
}
static SChol *schol_analyze(int m, SAdj *adj, size_t fillcap) {
    /* (25 November 2026, the SOCP developer) the analysis's column offsets (S->cp) are int: a factor of more than INT_MAX entries,
     * the diagonal included, is refused as one over the caller's cap. Callers asked for 2^31 (the SOCP solver, the QCQP route),
     * 2^32 (the QP solver's normal equations) or 4e9 (the first-order method): at the cap cp[m] wrapped, and the supernodes' rows
     * were then read through negative offsets */
    if (fillcap > (size_t)INT_MAX) fillcap = (size_t)INT_MAX;
    g_an_hit = 0; g_an_tot = 0; g_an_fl = 0; g_an_fillcap = fillcap;
    g_an_ph = 0; g_an_hit_other = 0; g_an_own = 0; g_an_amd_tot = SIZE_MAX; g_an_amd_fl = 1e300; g_an_own_tot = 0; g_an_own_fl = 0;
    int *perm = NULL, *plen = NULL, **pat = NULL;
    double flops = 0;
    size_t nnz = 0;
    int ord_ok = 0;
    int amd_tried_any = 0;   /* (AMD's order was computed above and missed the caps: the own orderings are not tried after it) */
    int ocache = 0; uint64_t ohash = 1469598103934665603ull; double oned = 0;    /* (the order cache, below) */
#ifdef HAVE_AMD
    /* (24 October 2026, the night) the last order the dissection made, kept with the pattern it was made for (its size,
     * entries and a hash of the adjacency lists, and the analysis' settings): the same pattern analyzed again takes it
     * without ordering anew. The LP method analyzes a form once to choose it (the problem as read against the presolved
     * one, IMPLEMENTATION 27.10) and again to solve it: rail02 (LP) ordered its 95,791 rows twice, 5.3 s each. */
    ocache = g_nd_try && !g_force_perm && m >= 1000;
    if (ocache) {
        for (int i = 0; i < m; i++) {
            oned += adj[i].n; ohash = (ohash ^ (uint64_t)adj[i].n) * 1099511628211ull;
            for (int q = 0; q < adj[i].n; q++) ohash = (ohash ^ (uint64_t)(unsigned)adj[i].a[q]) * 1099511628211ull;
        }
        int *P = NULL, used = 0;
        #pragma omp critical(schol_ordcache)
        {
            for (int t = 0; t < ORDC_N && !P; t++) if (g_ordc[t].P && g_ordc[t].m == m && g_ordc[t].ned == oned && g_ordc[t].h == ohash && g_ordc[t].set == an_settings()) {
                P = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)); if (P) memcpy(P, g_ordc[t].P, sizeof(int) * (size_t)m); used = g_ordc[t].used; g_ordc[t].age = ++g_ordc_clock;
            }
        }
        if (getenv("BRISK_AMDBG")) printf("   [order cache, m %d: looked up %.0f entries, hash %llx, settings %u: %s]\n", m, oned, (unsigned long long)ohash, an_settings(), P ? "found" : "not found");
        if (P && schol_symb_perm(m, adj, fillcap, P, &perm, &plen, &pat, &flops, &nnz) == 0) {    /* (takes P) */
            ord_ok = 1; g_nd_used = used;
            if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: the order made for the same pattern before, %.3g flops %zu nnz]\n", m, flops, nnz);
            goto ordered;
        }
    }
    /* the ordering mode (schol_set_amd): 0 never, 1 when the own ordering gives up (default), 2 always */
    if (g_amd < 0) g_amd = 1;
    if (g_amd_big < 0) { const char *e = getenv("BRISK_AMDBIG"); g_amd_big = e ? atoi(e) : 20000; }
    g_an_ph = 1;
    if ((g_amd == 2 || g_amd == 3) && m >= 64) {
        if (!schol_order_amd(m, adj, fillcap, &perm, &plen, &pat, &flops, &nnz)) ord_ok = 1;
        /* (23 November 2026, the SOCP developer) AMD's order missed the caps in mode 2 too: the own orderings are not tried after it,
         * as in mode 1 (the rule of 10 November below). socp_socopf_4661_sdet (SOCP): the normal equations' analysis refused after
         * AMD's miss took 2.07 s, of which 1.90 s in the own orderings that found no factor within the cap either, against the full
         * system's set-up of 0.17 s. BRISK_SCHOLOWNAFTERMISS=1: tried as before (a test) */
        else if (g_amd == 2) { static int oam_ = -1; if (oam_ < 0) { const char *e_ = getenv("BRISK_SCHOLOWNAFTERMISS"); oam_ = e_ ? atoi(e_) : 0; }
            if (!oam_) amd_tried_any = 1; }
    }
    g_an_ph = 0;
    g_nd_used = 0;
    /* (31 October 2026) AMD's factor over the fill cap: the dissection alone, against the same cap. It was tried only beside
     * AMD's result (its cap and its target set from it), so a pattern whose AMD factor does not fit got no dissection: the
     * owner's large-LP study, Q003_lattice_equalities (LP, a three-dimensional lattice of 343,000 rows): "the factor of the
     * normal equations does not fit" in both attempts, where a dissection's factor (Gurobi's: 5.4e8 entries) fits */
    int nd_alone = 0;
    extern void nd_set_target(double flops);
    if (!ord_ok && (g_amd == 2 || g_amd == 3) && g_nd_try && m >= 1000 && !g_force_perm && !g_an_stopped) {
        nd_set_target(0);
        if (schol_order_nd(m, adj, fillcap, &perm, &plen, &pat, &flops, &nnz) == 0) { ord_ok = 1; g_nd_used = 1; nd_alone = 1; }
        if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: AMD over the fill cap; nested dissection alone %s, %.3g flops %zu nnz]\n", m, nd_alone ? "ok" : "over", nd_alone ? flops : 0.0, nd_alone ? nnz : (size_t)0);
    }
    /* (only where the factorization costs: the dissection itself takes the time of a few of them.
     * 5.7: from 1e9 flops instead of 2e8: with relaxed supernodes and the left-looking code a
     * factorization of that size takes half the time it did, and the dissection, 0.4-0.5 s on
     * dfl001 and pds-10, no longer pays for itself there: 2.59 -> 2.23 s and 1.11 -> 0.96 s) */
    /* (18 October 2026, LP/SOCP: not when AMD's factor already fills a quarter of the triangle: a graph that fills like
     * that has no small separators, and the dissection only costs its time (set covering 5,000 rows, 89 % full: 6 s of
     * two dissections for the same flops; min-cost flow on a random graph, 37 %: 12 s; the meshes of DC power flow,
     * 13-15 %, gain 2.6-5.4 times in flops). The dissection serves the LP method only.) */
    /* 21 October 2026 (the evening): and not when AMD's fill is light for the graph: the dissection's time grows with the
     * graph's edges, what it can save with the fill AMD leaves, which AMD's flops per edge measure. On 14 LP normal
     * equations it saved 20 % or more from 6,000 flops an edge (s100 6,500, triptim1 10,400, dfl001 13,800, rail01 16,800,
     * pds-20 27,800, rail02 124,000), at most 19 % below 1,000 (s250r10 924), nothing at temuka 517 (two dissections of
     * 63 s), cygnet 1,140 (7 s), supportcase19 280 (4 s), k1mushroom 309; physiciansched3-3 4,400 (two dissections of 22 s for nothing): below 5,000 it is not tried (2,000 since 3 November 2026, below).
     * BRISK_NDEDGE: the threshold (0: none). */
    double ned = 0; for (int i = 0; i < m; i++) ned += adj[i].n;
    /* (3 November 2026) 2,000: with the dissection's budget in counted work (23 October) a trial that saves nothing costs
     * a bounded share of the run (physiciansched3-3, 4,400 flops an edge: 61.0 -> 62.1 s), and with the hubs capped by
     * the cost of their block (nd.c) the dissection now pays below 5,000: sing17 (LP, about 4,500 an edge) 40.3 -> 18.9 s
     * (its presolved form taken, 2.94e9 flops a factorization against AMD's 1.02e10), rail02 68.5 -> 61.3, s250r10 18.7 ->
     * 16.3, pds-20 3.3 -> 2.6 s, on 23 LPs where the ordering matters (on a slower host) */
    static double ndedge = -1; if (ndedge < 0) { const char *e = getenv("BRISK_NDEDGE"); ndedge = e ? atof(e) : 2000.0; }
    /* (21 October 2026, the night) the rule that kept the dissection from patterns AMD fills by more than a quarter is
     * replaced by a time budget: two factorizations' worth (AMD's flops at 2e10 a second, at least a second) when AMD fills
     * more than a quarter, ten otherwise; past it the dissection gives way to AMD (nd.c checks the clock between the tries,
     * the levels and in the vertex cover's matching; an 8,000-row set covering: 1.1 s for a budget of 1 s). A quarter separated nothing: ex9's
     * dual form, 36 % full, has separators (the dissection halves its flops, 2.5e10 -> 1.2e10), a min-cost flow on a random
     * graph, 37 %, had none. */
    extern void nd_set_deadline(double seconds), nd_set_target(double flops); extern double nd_work_count(void), nd_work_rate(void);
    const int ndfull = (double)nnz > 0.25 * 0.5 * (double)m * (m + 1.0);
    /* (24 October 2026, the night) not at all when AMD's factor fills more than half the triangle: such a graph has no
     * separator worth ordering last, the dissection's budget is then lost whole (lp_setcover_8k, LP, 80 % full: 6.3e8 units
     * of work, 4.6 s of the analysis's 5.5, and no order; lp_setcover_5k, 59 %: 1.8 s for AMD's own flops), and where it
     * won a factor was at most 36 % full (ex9's dual form) */
    const int ndhalf = (double)nnz > 0.5 * 0.5 * (double)m * (m + 1.0);
    int metis_won = 0;
#ifdef HAVE_METIS
    /* (25 November 2026, the LP developer; schol_set_nd(2), the LP method) METIS's nested dissection as a further order, tried
     * before nd.c's and kept when its factorization costs less than 0.9 of AMD's; nd.c's dissection is then not tried. Where
     * it is tried: by its time against the factorizations it can save, with fixed rates so that the order does not depend
     * on the threads or the machine: 2.5e-7 s an entry of the graph (measured 1.3e-7 on four threads: bdry2, LP, 282,748 rows
     * and 4.4 million entries, 0.6 s) at most a twentieth of 30 factorizations of AMD's order at 1e10 flops a second, and those
     * at least 0.2 s (on 73 LPs METIS's order was 0.9 of AMD's or less on a quarter of those tried, by 30 % on average: a twentieth
     * leaves out neos-5251015-ogosta, shs1023, tpl-tub-ws1617 and uccase12, LPs, where it took 0.2 to 1.8 s for a worse order). No rule on how full AMD's factor is: nug08-3rd (LP, 4,929 rows): AMD's factor fills two thirds of the
     * triangle at 2.13e10 flops, METIS's order costs 5.9e9 (Gurobi's 4.4e9), found in 0.05 s. On Mittelmann's LPs: datt256
     * 3.30e9 -> 2.13e9 flops (Gurobi 2.24e9), neos 2.58e9 -> 1.90e9 (1.80e9), fome13 7.6e8 -> 4.9e8 (4.4e8), pds-100 5.07e10
     * -> 4.74e10, bdry2 1.20e10 -> 1.05e10 with 1.7 s of ordering in place of nd.c's 14 s over its three analyses. nd.c's
     * dissection stays for the patterns where METIS's order does not beat AMD's: stp3d (LP): AMD 1.22e10, METIS 1.87e10,
     * nd.c 9.3e9. BRISK_LPMETIS=0: not tried. */
    if (ord_ok && !nd_alone && g_nd_try >= 2 && m >= 1000 && !g_force_perm) {
        static int lpm = -1; if (lpm < 0) { const char *e_ = getenv("BRISK_LPMETIS"); lpm = e_ ? atoi(e_) : 1; }
        const double tfac = 30.0 * flops / 1e10, tmet = 2.5e-7 * ned;
        int mlost = 0;
        if (ocache) for (int t = 0; t < 4; t++) if (g_metlost[t].m == m && g_metlost[t].ned == oned && g_metlost[t].h == ohash && g_metlost[t].set == an_settings()) mlost = 1;
        if (mlost && getenv("BRISK_AMDBG")) printf("   [ordering m %d: METIS's dissection did not win on this pattern before: not run again]\n", m);
        if (lpm && !mlost && tfac >= 0.2 && tmet <= 0.05 * tfac) {
            int *permM = NULL, *plenM = NULL, **patM = NULL; double flopsM = 0; size_t nnzM = 0;
            const double tm0 = (double)clock() / CLOCKS_PER_SEC;
            g_ord_metis = 1;
            /* (25 November 2026) up to twice AMD's entries, and taken by an iteration's cost, the factorization and ten solves
             * (40 operations an entry): fhnw-binschedule1 (LP), METIS's order has 2.8e8 entries against AMD's 2.24e8 and
             * 3.1e11 operations against 5.68e11; at 1.2 times AMD's entries it was refused */
            const int rsM = schol_order_nd(m, adj, (size_t)(2.0 * (double)nnz) + (size_t)m, &permM, &plenM, &patM, &flopsM, &nnzM);
            g_ord_metis = 0;
            if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: AMD %.3g flops %zu nnz; METIS's dissection %s %.3g flops %zu nnz (%.2fs of CPU)]\n", m, flops, nnz, rsM ? "failed/over" : "ok", flopsM, nnzM, (double)clock() / CLOCKS_PER_SEC - tm0);
            if (rsM == 0 && flopsM + 40.0 * (double)nnzM < 0.9 * (flops + 40.0 * (double)nnz)) {
                sc_pat_free(pat, m);
                free(plen); free(perm);
                perm = permM; plen = plenM; pat = patM; flops = flopsM; nnz = nnzM; g_nd_used = 1; metis_won = 1;
            } else if (rsM == 0) { sc_pat_free(patM, m); free(plenM); free(permM); }
            if (rsM == 0 && !metis_won && ocache && !g_an_stopped) { const unsigned t = g_metlost_n++ % 4;      /* (completed and not better: not a dissection stopped by a cap) */ g_metlost[t].m = m; g_metlost[t].ned = oned; g_metlost[t].h = ohash; g_metlost[t].set = an_settings(); }
        }
    }
#endif
    /* (g_nd_try 3, 25 November 2026: METIS's dissection only, for a caller that prices a candidate; an order it completes is
     * the one mode 2 makes, since nd.c's dissection is tried only where METIS's does not win) */
    if (ord_ok && !nd_alone && g_nd_try && g_nd_try != 3 && !metis_won && m >= 1000 && flops >= (getenv("BRISK_NDMINFLOPS") ? atof(getenv("BRISK_NDMINFLOPS")) : 1e9) && !g_force_perm
        && !ndhalf && flops >= ndedge * ned) {
        /* (22 October 2026) the factorization's rate per thread, and one budget for both trials below: at 2e10 a second
         * in all, the budget of an 8,000-row set covering (1.23e11 flops, factored at 1.5e11 a second on four threads)
         * was 12.3 s a trial, and its two dissections took 12.9 s for AMD's own order (lp_setcover_8k, LP: 13.7 of its
         * 30.8 s) */
        /* (23 October 2026, the night) the budget in the dissection's counted work (nd.c), the same at any number of threads:
         * divided by the threads, as before, it stopped the dissection on the LPs where it pays most (at four threads
         * triptim1 needed 1.25e9 units for a budget of 6.2e8 and fell back to AMD's order, 2.47e10 flops a factorization
         * against 6.15e9; rail01 and s100 likewise), since the dissection runs on one thread; and the order, so the
         * interior-point method's path, now does not depend on the threads */
        /* (24 October 2026, the night) above a quarter full: two factorizations at 8e10 flops a second (the old rule's
         * budget at four threads, now at any number): the dissection rarely pays there, and the set coverings' took 15 s of
         * the thread-independent budget for AMD's own flops (lp_setcover_8k, LP); ex9's dual form (36 %) keeps its second */
        /* (22 October 2026, the SOCP developer) a caller that sets the budget (the QP method) gets it as work, counted by nd.c
         * at 1.5e8 units a second (measured 1.6-1.9e8 on QPLIB_8602, CVXQP3_L and QPLIB_8785, 0.7e8 on NNLS_100), so that
         * its order does not depend on the machine's load; its two trials run one after the other. (Merged on 26 October
         * 2026 beside the LP developer's budget in counted work of 23 October, which serves every other caller.) */
        extern void nd_set_work_budget(double units); extern int nd_aborted(void);
        const int ndwork = g_nd_budget > 0;
        const double ndb = (ndwork ? g_nd_budget : 10.0) * (getenv("BRISK_NDBX") ? atof(getenv("BRISK_NDBX")) : 1.0);   /* (experiment, 7 November 2026) */
        const double ndcap = ndwork ? fmax(1.0, (ndfull ? fmin(2.0, ndb) : ndb) * flops / 2e10)
                                    : fmax(1.0, ndfull ? 2.0 * flops / 8e10 : 10.0 * flops / 2e10) * (getenv("BRISK_NDBX") ? atof(getenv("BRISK_NDBX")) : 1.0);
#define ND_BUDGET_ON(sec) do { if (ndwork) { nd_set_deadline(0); nd_set_work_budget(1.5e8 * ndcap); } else nd_set_deadline(sec); } while (0)
#define ND_BUDGET_OFF() do { nd_set_deadline(0); nd_set_work_budget(0); } while (0)
        const double ndw0 = nd_work_count();
        int *perm2 = NULL, *plen2 = NULL, **pat2 = NULL;
        double flops2 = 0; size_t nnz2 = 0;
        const double tm = (double)clock() / CLOCKS_PER_SEC;
        extern void nd_set_hubs(int on);
        /* (23 October 2026, the night) the second trial (without the hub rule, below) at the same time as the first, on a
         * second thread, each with the whole budget: both run on one thread each, and the second waited for the first
         * (triptim1, LP: 3.2 + 1.7 s of ordering in a run of 10.7 s; rail01 and rail02 2.7 and 5.9 s more). Its own
         * analysis' accounting is merged into the caller's after it. The result does not depend on the threads (with one
         * thread the two run one after the other, with the same budgets) */
        const int ndpar = !ndwork && flops >= 1e10;
        int rsB = 1, *permB = NULL, *plenB = NULL, **patB = NULL; double flopsB = 0, workB = 0; size_t nnzB = 0;
        int rs = 1;
        ND_BUDGET_ON(ndcap);
        if (ndpar) {
            const int ph0 = g_an_ph; const size_t fc0 = g_an_fillcap; const double fo0 = g_flopcap_own, gc0 = g_flopcap;
            int anstop_b = 0;
            int bhit = 0, bhito = 0; size_t btot = 0, bamdt = SIZE_MAX, bownt = 0; double bfl = 0, bamdf = 1e300, bownf = 0;
            const size_t cap1 = (size_t)(1.2 * (double)nnz) + (size_t)m;
            /* (28 October 2026, the LP developer) the caller's stop flag of the dissection is per thread (nd.c): given to the
             * second try's thread too, or a stopped analysis waited here for that try to end (satellites2-25, LP: 6 s) */
            extern void nd_set_stop(const volatile int *f); extern const volatile int *nd_get_stop(void);
            const volatile int *ndstop0 = nd_get_stop();
            extern void nd_set_stop_deadline(double t); extern double nd_get_stop_deadline(void);
            const double nddl0 = nd_get_stop_deadline();
            const volatile int *anstop0 = g_an_stopf; const double andl0 = g_an_sdl;
            const int pm_ = brisk_par_mark();
            #pragma omp parallel num_threads(2)
            {
                const int tid = omp_get_thread_num(), nt = omp_get_num_threads();
                if (tid == 1) { nd_set_stop(ndstop0); nd_set_stop_deadline(nddl0); schol_set_analysis_stop(anstop0, andl0); }
                /* (8 December 2026, the C library's audit, ISSUES 978) an allocation that fails in a try (schol_oom on a thread of
                 * the region records it, brisk.h) ends that try: no order from it, the approximate minimum degree order kept;
                 * the failure is raised after the region */
                if (tid == 0) { nd_set_target(flops); rs = schol_order_nd_par(m, adj, cap1, &perm2, &plen2, &pat2, &flops2, &nnz2); nd_set_target(0); }
                if ((nt == 1 && tid == 0) || tid == 1) {
                    const int other = tid == 1;
                    int s_ph = 0, s_hit = 0, s_hito = 0; size_t s_tot = 0, s_fc = 0, s_amdt = 0, s_ownt = 0; double s_fl = 0, s_fo = 0, s_amdf = 0, s_ownf = 0;
                    if (!other) { s_ph = g_an_ph; s_hit = g_an_hit; s_hito = g_an_hit_other; s_tot = g_an_tot; s_fc = g_an_fillcap; s_fl = g_an_fl; s_fo = g_flopcap_own;
                                  s_amdt = g_an_amd_tot; s_amdf = g_an_amd_fl; s_ownt = g_an_own_tot; s_ownf = g_an_own_fl; }
                    const double gc_s = g_flopcap; g_flopcap = gc0;   /* (the caller's cap, per thread: given to the other thread) */
                    g_an_ph = ph0; g_an_fillcap = fc0; g_flopcap_own = fo0; g_an_hit = 0; g_an_hit_other = 0; g_an_tot = 0; g_an_fl = 0;
                    g_an_amd_tot = SIZE_MAX; g_an_amd_fl = 1e300; g_an_own_tot = 0; g_an_own_fl = 0;
                    const double w0 = nd_work_count();
                    nd_set_hubs(0); nd_set_deadline(ndcap); nd_set_target(flops);
                    rsB = schol_order_nd_par(m, adj, cap1, &permB, &plenB, &patB, &flopsB, &nnzB);
                    nd_set_hubs(1); nd_set_deadline(0); nd_set_target(0);
                    if (tid == 1) {     /* (the worker keeps no pointer to the caller's flag) */
                        nd_set_stop(NULL); nd_set_stop_deadline(0);
                        if (g_an_stopped) anstop_b = 1;
                        schol_set_analysis_stop(NULL, 0);
                    }
                    workB = nd_work_count() - w0;
                    bhit = g_an_hit; bhito = g_an_hit_other; btot = g_an_tot; bfl = g_an_fl; bamdt = g_an_amd_tot; bamdf = g_an_amd_fl; bownt = g_an_own_tot; bownf = g_an_own_fl;
                    if (!other) { g_an_ph = s_ph; g_an_hit = s_hit; g_an_hit_other = s_hito; g_an_tot = s_tot; g_an_fillcap = s_fc; g_an_fl = s_fl; g_flopcap_own = s_fo;
                                  g_an_amd_tot = s_amdt; g_an_amd_fl = s_amdf; g_an_own_tot = s_ownt; g_an_own_fl = s_ownf; }
                    g_flopcap = gc_s;
                }
            }
            if (brisk_par_failed(pm_)) schol_oom();     /* (exits here on the command line; in a region: recorded, the order kept) */
            /* (the second trial's accounting merged: as if it had run in this thread) */
            if (anstop_b) g_an_stopped = 1;
            g_an_hit |= bhit; g_an_hit_other |= bhito;
            if (btot > g_an_tot) g_an_tot = btot;
            if (bfl > g_an_fl) g_an_fl = bfl;
            if (bamdt < g_an_amd_tot) g_an_amd_tot = bamdt;
            if (bamdf < g_an_amd_fl) g_an_amd_fl = bamdf;
            if (bownt > g_an_own_tot) g_an_own_tot = bownt;
            if (bownf > g_an_own_fl) g_an_own_fl = bownf;
        } else { nd_set_target(flops); rs = schol_order_nd(m, adj, (size_t)(1.2 * (double)nnz) + (size_t)m, &perm2, &plen2, &pat2, &flops2, &nnz2); nd_set_target(0); }
        const int rs_over = rs != 0 && nd_aborted();      /* (read before the budget is cleared) */
        ND_BUDGET_OFF();
        if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: AMD %.3g flops %zu nnz; nested dissection %s %.3g flops %zu nnz (%.2fs, work %.3g, budget %.3g)]\n", m, flops, nnz, rs ? "failed/over" : "ok", flops2, nnz2, (double)clock() / CLOCKS_PER_SEC - tm, nd_work_count() - ndw0, ndcap * nd_work_rate());
        const double famd = flops;
        if (rs == 0 && flops2 < 0.9 * flops) {
            sc_pat_free(pat, m);
            free(plen); free(perm);
            perm = perm2; plen = plen2; pat = pat2; flops = flops2; nnz = nnz2; g_nd_used = 1;
        } else if (rs == 0) { sc_pat_free(pat2, m); free(plen2); free(perm2); }
        {
            /* 18 October 2026 (LP/SOCP): the dissection's hub rule (vertices of more than five times the mean degree
             * ordered last, unsearched) puts every period's resource rows of a staircase LP into the top separator: the
             * dissection's fill passes AMD's. Without the rule it finds the periods' separators (staircase 50 x 500:
             * 3.85e10 flops by AMD, 1.11e10 by the dissection, 1.27e10 by MOSEK's graph partitioning; 200 x 500:
             * 2.37e12 -> 5.55e10), but it takes longer (6 and 23 s against 0.15 s). So the second trial is made when
             * the first did not beat AMD and AMD's factorization costs 1e10 flops or more: at 30 factorizations, tens of
             * seconds that a better order recovers. (The dissection serves the LP method only.)
             * 21 October 2026 (the evening): also when the first beat AMD, the cheaper of the two kept: on the normal
             * equations of set covering the rule puts the rows of many columns last unsearched (rail01: 913 rows over
             * the first four levels; 1.20e10 flops with it, 1.06e10 without, METIS 7.6e9; rail02: 1.29e11, 1.06e11, METIS
             * 9.8e10), for 2.7 and 5.9 s more of ordering. */
            /* (23 October 2026, the night: the budget left by the work done, not by the process's CPU clock, which counted
             * the other threads too) */
            const double ndleft = ndcap - (nd_work_count() - ndw0) / nd_work_rate();
            /* (23 October 2026, the SOCP developer) not when the first dissection stopped at a budget of work (the QP
             * method's): the second runs under the same budget on a harder graph (without the hubs set apart its bisections
             * take longer) and stops as well; QPLIB_8547 (QP): 15.6 s, then 15 s more for nothing */
            const int first_over = rs_over && ndwork;
            if (ndpar) {     /* (the second trial made above, beside the first) */
                if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: nested dissection without hubs %s %.3g flops %zu nnz (beside the first; work %.3g)]\n", m, rsB ? "failed/over" : "ok", flopsB, nnzB, workB);
                if (rsB == 0 && flopsB < (g_nd_used ? 1.0 : 0.9) * flops) {
                    sc_pat_free(pat, m);
                    free(plen); free(perm);
                    perm = permB; plen = plenB; pat = patB; flops = flopsB; nnz = nnzB; g_nd_used = 1;
                } else if (rsB == 0) { sc_pat_free(patB, m); free(plenB); free(permB); }
            } else if (famd >= 1e10 && (ndwork ? !first_over : ndleft > 0.1)) {
                perm2 = NULL; plen2 = NULL; pat2 = NULL; flops2 = 0; nnz2 = 0;
                const double tm2 = (double)clock() / CLOCKS_PER_SEC;
                nd_set_hubs(0); ND_BUDGET_ON(ndleft); nd_set_target(famd);
                const int rs3 = schol_order_nd(m, adj, (size_t)(1.2 * (double)nnz) + (size_t)m, &perm2, &plen2, &pat2, &flops2, &nnz2);
                nd_set_hubs(1); ND_BUDGET_OFF(); nd_set_target(0);
                if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: nested dissection without hubs %s %.3g flops %zu nnz (%.2fs)]\n", m, rs3 ? "failed/over" : "ok", flops2, nnz2, (double)clock() / CLOCKS_PER_SEC - tm2);
                if (rs3 == 0 && flops2 < (g_nd_used ? 1.0 : 0.9) * flops) {     /* (against the first dissection: fewer flops) */
                    sc_pat_free(pat, m);
                    free(plen); free(perm);
                    perm = perm2; plen = plen2; pat = pat2; flops = flops2; nnz = nnz2; g_nd_used = 1;
                } else if (rs3 == 0) { sc_pat_free(pat2, m); free(plen2); free(perm2); }
            }
        }
    }
    /* auto (4.22): AMD first (fast); on large patterns it is kept (TSSOS case2869: 0.89 against
     * 1.3 GF per factorization, and the own ordering took 1.6 s), on small ones the own
     * ordering runs as well, capped at AMD's fill, and the cheaper factorization wins */
    size_t fillcap_own = fillcap;
    int have_amd = 0;
    g_an_ph = 1;
    const int amd_tried = g_amd == 1 && m >= 64;
    const int amd_ok = amd_tried && !schol_order_amd(m, adj, fillcap, &perm, &plen, &pat, &flops, &nnz);
    if (amd_tried && !amd_ok) amd_tried_any = 1;
    g_an_ph = 0;
    if (amd_ok) {
        have_amd = 1;
        if (m >= g_amd_big) {
            ord_ok = 1;
#ifdef HAVE_CHOLMOD
            static int g_nd = -1, g_ndmin = -1;
            if (g_nd < 0) { g_nd = 1; const char *e = getenv("BRISK_NDMIN"); g_ndmin = e ? atoi(e) : 20000; }
            if (m >= g_ndmin && !g_nd_block) {
                int *perm2 = NULL, *plen2 = NULL, **pat2 = NULL;
                double flops2 = 0; size_t nnz2 = 0;
                const double tm = (double)clock() / CLOCKS_PER_SEC;
                const int rs = schol_order_nesdis(m, adj, (size_t)(1.05 * (double)nnz) + (size_t)m, &perm2, &plen2, &pat2, &flops2, &nnz2);
                if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: AMD %.3g flops %zu nnz; NESDIS %s %.3g flops %zu nnz (%.2fs)]\n", m, flops, nnz, rs ? "failed/over" : "ok", flops2, nnz2, (double)clock() / CLOCKS_PER_SEC - tm);
                if (rs == 0 && flops2 < 0.97 * flops) {
                    sc_pat_free(pat, m);
                    free(plen); free(perm);
                    perm = perm2; plen = plen2; pat = pat2; flops = flops2; nnz = nnz2;
                } else if (rs == 0) {
                    sc_pat_free(pat2, m);
                    free(plen2); free(perm2);
                }
            }
#endif
        }
        /* (17 October 2026: the own ordering's limit is AMD's flops, the measure of the choice (g_flopcap_own, below), and
         * the caller's fill cap; its fill was capped at 1.1 x AMD's before, which could reject an order with fewer
         * flops) */
    }
    /* (22 October 2026, the SOCP developer) the own orderings work on the explicit elimination graph, and a dense row's
     * adjacency list is updated at every elimination next to it: their work grows like the sum of the squared degrees of
     * the dense rows (more than 10 sqrt(m) entries, AMD's own threshold), which their flop cap does not bound. A
     * portfolio QP's augmented system (101 dense rows of 5,000-10,000 entries, m = 10,201): 9 s of ordering for a
     * factorization of 3e7 flops. AMD orders dense rows last by itself; the own orderings are skipped when that sum
     * exceeds 2e8 (a few tenths of a second) and 30 times AMD's flops, more work than the ordering can save over the
     * factorizations of an interior-point solve */
    if (!ord_ok && have_amd) {
        const double dth = 10.0 * sqrt((double)m); double wd = 0;
        for (int i = 0; i < m; i++) if (adj[i].n > dth) wd += (double)adj[i].n * adj[i].n;
        if (wd > 2e8 && wd > 30.0 * flops) {
            if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: AMD %.3g flops %zu nnz; own skipped (dense rows: %.3g)]\n", m, flops, nnz, wd);
            ord_ok = 1;
        }
    }
    /* (22 October 2026, the SOCP developer) and when they cannot pay for themselves: kept only with fewer flops than AMD's,
     * they save at most AMD's flops per factorization, some 50 factorizations of an interior-point solve at 1e10 flops a
     * second, while their own work grows with the pattern, about a microsecond per row and entry (UBH1, QP: 0.039 s for
     * m = 12,000 against a factorization of 1.5e5 flops, 15 microseconds). Skipped when 50 x AMD's flops / 1e10 falls below
     * 1e-6 (m + the pattern's entries) */
    if (!ord_ok && have_amd) {
        double na = m; for (int i = 0; i < m; i++) na += adj[i].n;
        if (50.0 * flops / 1e10 < 1e-6 * na) {
            if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: AMD %.3g flops %zu nnz; own skipped (it cannot pay for itself)]\n", m, flops, nnz);
            ord_ok = 1;
        }
    }
    if (!ord_ok && have_amd && g_force_perm && g_force_only) ord_ok = 1;   /* (the caller's order alone) */
    if (!ord_ok && have_amd) {
        int *perm2 = NULL, *plen2 = NULL, **pat2 = NULL;
        double flops2 = 0; size_t nnz2 = 0;
        /* 17 October 2026: it is kept only with fewer flops than AMD's, and its flops only grow: it stops once they
         * pass AMD's (broyden25: it ran on to 1.4e11 against AMD's 2.7e10). The same choice, sooner */
        g_flopcap_own = flops;
        const double t_own0 = (double)clock() / CLOCKS_PER_SEC;
        int rs = schol_order_super(m, adj, fillcap_own, &perm2, &plen2, &pat2, &flops2, &nnz2);
        if (rs == 2 && schol_order(m, adj, fillcap_own, &perm2, &plen2, &pat2, &flops2, &nnz2)) rs = 1;
        else if (rs == 2) rs = 0;
        g_flopcap_own = 0;
        if (getenv("BRISK_AMDBG")) printf("   [ordering m %d: AMD %.3g flops %zu nnz; own %s %.3g flops %zu nnz (%.3f s)]\n", m, flops, nnz, rs ? "failed" : "ok", flops2, nnz2, (double)clock() / CLOCKS_PER_SEC - t_own0);
        if (rs == 0 && flops2 < flops) {
            sc_pat_free(pat, m);
            free(plen); free(perm);
            perm = perm2; plen = plen2; pat = pat2; flops = flops2; nnz = nnz2;
        } else if (rs == 0) {
            sc_pat_free(pat2, m);
            free(plen2); free(perm2);
        }
        ord_ok = 1;
    }
#endif
    /* 10 November 2026: not after AMD missed the caps. On the 713 SDPA files of the sets the own orderings ran after AMD's miss on
     * 24 and found a factor within the caps on 2, both within 15 % of the flop cap (where the dense factorization is about as
     * cheap: mbb14weight_nmt__008 2.43e10 against 2.82e10, roa_brockett_d6_I 6.6e8 against 7.5e8); on the 22 others they found
     * none after up to 1.5 s (buck5 1.5 s, roa_acrobot_d6_K_perm_s1110 1.07, mbb14compl_nmt__003 0.78, the outside tester's
     * many_blocks, SDP, 0.3-0.5 s of a 2 s run) */
    const int skip_own = (g_amd == 1 || g_amd == 2) && m >= 64 && amd_tried_any;
    if (!ord_ok && (g_amd != 3 || m < 64) && !skip_own) {
        /* the own orderings: minimum degree with least-fill ties (better than AMD on the
         * clique-structured moment-SOS patterns: attr_vdp_d10_I 4.1e8 flops against a
         * rejected factor), but O(flops) work; on large patterns they give up */
        g_an_ph = 2;
        const double tow0 = getenv("BRISK_OWNDBG") ? (double)clock() / CLOCKS_PER_SEC : 0;
        int rs = schol_order_super(m, adj, fillcap, &perm, &plen, &pat, &flops, &nnz);
        if (rs == 0) ord_ok = 1;
        else if (rs == 2 && !schol_order(m, adj, fillcap, &perm, &plen, &pat, &flops, &nnz)) ord_ok = 1;
        g_an_ph = 0;
        g_an_own = ord_ok;
        if (getenv("BRISK_OWNDBG")) printf("   [own orderings after AMD (tried %d): m %d, %s, %.3g flops against the cap %.3g, %.3f s of processor time]\n",
                                           amd_tried, m, ord_ok ? "a factor within the caps" : "none within the caps", ord_ok ? flops : 0.0, g_flopcap, (double)clock() / CLOCKS_PER_SEC - tow0);
    }
#ifdef HAVE_AMD
    g_an_ph = 1;
    /* 8 November 2026: not again when it ran above and failed (the same caps; the own orderings since only added fill
     * edges to the lists): sosly_n7_d4, SDP, a second AMD over the cap */
    if (!ord_ok && g_amd == 1 && m >= 64 && !amd_tried) {
        const int ok2 = !schol_order_amd(m, adj, fillcap, &perm, &plen, &pat, &flops, &nnz);
        if (ok2) ord_ok = 1;
    }
    g_an_ph = 0;
#endif
ordered:
    if (!ord_ok) return NULL;
    if (an_stopped()) {      /* (31 October 2026: stopped; no symbolic factorization, and the order is not kept) */
        sc_pat_free(pat, m);
        free(plen); free(perm); return NULL;
    }
#ifdef HAVE_AMD
    if (ocache && g_nd_used && perm) {      /* (the order kept for an analysis of the same pattern) */
        #pragma omp critical(schol_ordcache)
        {
            int t0 = -1;
            for (int t = 0; t < ORDC_N; t++) if (g_ordc[t].P && g_ordc[t].m == m && g_ordc[t].ned == oned && g_ordc[t].h == ohash && g_ordc[t].set == an_settings()) t0 = t;
            if (t0 < 0) { t0 = 0; for (int t = 1; t < ORDC_N; t++) if (!g_ordc[t].P || (g_ordc[t0].P && g_ordc[t].age < g_ordc[t0].age)) t0 = t; }
            if (getenv("BRISK_AMDBG")) printf("   [order cache, m %d: stored %.0f entries, hash %llx, settings %u, entry %d]\n", m, oned, (unsigned long long)ohash, an_settings(), t0);
            int *c = brisk_try_realloc(g_ordc[t0].P, sizeof(int) * ((size_t)m + 1));
            brisk_persist(c);   /* (8 December 2026, ISSUES 978: kept across solves, out of the registry of the solve's allocations, alloc.h) */
            if (c) { memcpy(c, perm, sizeof(int) * (size_t)m); g_ordc[t0].P = c; g_ordc[t0].m = m; g_ordc[t0].ned = oned; g_ordc[t0].h = ohash; g_ordc[t0].set = an_settings(); g_ordc[t0].used = g_nd_used; g_ordc[t0].age = ++g_ordc_clock; tls_register(); }
        }
    }
#endif
    {
        /* postorder the elimination tree (same fill): a parent then follows its last
         * child, which the relaxed amalgamation below needs; the child with the longest
         * column goes last so the heavy chains become contiguous */
        int *ip = sx(sizeof(int) * m), *par = sx(sizeof(int) * m);
        for (int i = 0; i < m; i++) ip[perm[i]] = i;
        for (int j = 0; j < m; j++) {
            int p = m;
            for (int q = 0; q < plen[j]; q++) { const int r = ip[pat[j][q]]; if (r > j && r < p) p = r; }
            par[j] = p < m ? p : -1;
        }
        int *head = sx(sizeof(int) * (m + 1)), *nxt = sx(sizeof(int) * m), *stk = sx(sizeof(int) * (m + 1));
        for (int i = 0; i <= m; i++) head[i] = -1;
        /* children lists sorted by column length descending when pushed (so popped ascending) */
        int *ordc = sx(sizeof(int) * m);
        for (int j = 0; j < m; j++) ordc[j] = j;
        /* counting sort by plen */
        int maxl = 0; for (int j = 0; j < m; j++) if (plen[j] > maxl) maxl = plen[j];
        int *cntl = sx(sizeof(int) * (maxl + 2));
        for (int j = 0; j < m; j++) cntl[plen[j]]++;
        for (int l = 1; l <= maxl + 1; l++) cntl[l] += cntl[l - 1];
        for (int j = m - 1; j >= 0; j--) ordc[--cntl[plen[j]]] = j;   /* ascending length */
        free(cntl);
        /* insert at list heads in ascending order -> each list is descending by length */
        for (int t = 0; t < m; t++) { const int j = ordc[t], p = par[j] < 0 ? m : par[j]; nxt[j] = head[p]; head[p] = j; }
        free(ordc);
        int *post = sx(sizeof(int) * m), np = 0;
        /* iterative DFS from the virtual root m; children visited in list order (longest
         * first), the node emitted after all of its children: longest child ends up last?
         * no: emitted order = order visited; reverse the list so the longest is visited last */
        for (int p = 0; p <= m; p++) {                  /* reverse each child list */
            int prev = -1, c = head[p];
            while (c >= 0) { const int nx = nxt[c]; nxt[c] = prev; prev = c; c = nx; }
            head[p] = prev;
        }
        int top = 0; stk[top++] = m;
        int *it = sx(sizeof(int) * (m + 1));
        for (int i = 0; i <= m; i++) it[i] = head[i];
        while (top) {
            const int v = stk[top - 1];
            if (it[v] >= 0) { const int c = it[v]; it[v] = nxt[c]; stk[top++] = c; }
            else { top--; if (v < m) post[np++] = v; }
        }
        free(it); free(head); free(nxt); free(stk); free(par); free(ip);
        int *perm2 = sx(sizeof(int) * m), *plen2 = sx(sizeof(int) * m), **pat2 = sx(sizeof(int *) * ((size_t)m + 1));
        for (int i = 0; i < m; i++) { perm2[i] = perm[post[i]]; plen2[i] = plen[post[i]]; pat2[i] = pat[post[i]]; }
        pat2[m] = pat[m];
        free(post); free(perm); free(plen); free(pat);
        perm = perm2; plen = plen2; pat = pat2;
    }
    SChol *S = sx(sizeof(SChol));
    S->wk = sx(sizeof(struct SWk));
    { static long g_uid = 0;
      #pragma omp atomic capture
      S->uid = ++g_uid; }
    S->m = m;
    S->perm = perm;
    S->iperm = sx(sizeof(int) * m);
    for (int i = 0; i < m; i++) S->iperm[perm[i]] = i;
    S->cp = sx(sizeof(int) * (m + 1));
    S->ci = sx(sizeof(int) * (nnz ? nnz : 1));

    size_t p = 0;
    int maxl = 1; for (int j = 0; j < m; j++) if (plen[j] > maxl) maxl = plen[j];
    int *stmp = sxm(sizeof(int) * (size_t)maxl);
    for (int j = 0; j < m; j++) {
        if ((j & 255) == 0 && an_stopped()) {           /* (31 October 2026: stopped) */
            if (pat[m]) sc_pat_free(pat, m); else { for (int q = j; q < m; q++) free(pat[q]); free(pat); }
            free(stmp); free(plen); schol_free(S); return NULL;
        }
        S->cp[j] = (int)p;
        /* column j in permuted indices: its clique, mapped and sorted, diagonal first (sc_isort: distinct integers, so
         * the order qsort gave; qsort was 6 % of the cone solver's lp_2000x6000) */
        int len = plen[j];
        int *col = S->ci + p;
        int k = 0;
        for (int q = 0; q < len; q++) {
            int r = S->iperm[pat[j][q]];
            if (r >= j) col[k++] = r;
        }
        sc_isort(col, k, stmp, m);
        p += (size_t)k;
        if (!pat[m]) free(pat[j]);
    }
    free(stmp);
    S->cp[m] = (int)p;
    S->nnz = p;
    S->flops = flops;
    if (pat[m]) sc_pat_free(pat, m); else free(pat);
    free(plen);
    /* ---- supernodes: consecutive columns whose patterns nest exactly */
    S->ss = sx(sizeof(int) * (m + 1));
    S->snof = sx(sizeof(int) * m);
    int ns = 0;
    for (int j = 0; j < m; ) {
        int e = j + 1;
        while (e < m) {
            int lj = S->cp[e] - S->cp[e - 1], le = S->cp[e + 1] - S->cp[e];
            if (le != lj - 1) break;
            if (e == g_snbreak[0] || e == g_snbreak[1]) break;
            if (g_snsign && (g_snsign[S->perm[e]] < 0) != (g_snsign[S->perm[e - 1]] < 0)) break;
            int ok = 1;
            for (int q = 0; q < le; q++)
                if (S->ci[S->cp[e] + q] != S->ci[S->cp[e - 1] + 1 + q]) { ok = 0; break; }
            if (!ok) break;
            e++;
        }
        S->ss[ns++] = j;
        for (int c2 = j; c2 < e; c2++) S->snof[c2] = ns - 1;
        j = e;
    }
    S->ss[ns] = m;
    /* ---- relaxed amalgamation: a supernode whose last column has the first column of the
     * next supernode as its etree parent is merged into it when the explicit zeros stay
     * below a fraction of the merged panel (rows = own columns + the next node's rows).
     * Small exact supernodes (width ~8 on the AC-OPF Schur patterns) ran the dgemm updates
     * and the solves at a fraction of the BLAS rate.                                     */
    int *slast = sx(sizeof(int) * (ns + 1));          /* last merged exact supernode start */
    {
        /* 5.7: the fraction is set by the caller (schol_set_amalg: 0.3 for the normal equations of the LP
         * method, where the exact supernodes are narrow and the factorization ran at an eighth of the
         * BLAS rate; 0 = exact supernodes for the Schur complements of the SDP path, where it measured
         * neutral); BRISK_AMALG overrides */
        static double aenv = -2; static int amaxw = 0;
        if (aenv < -1) { const char *e = getenv("BRISK_AMALG"); aenv = e ? atof(e) : -1;
                         const char *w = getenv("BRISK_AMALGW"); amaxw = w ? atoi(w) : 64; }
        double afrac = aenv >= 0 ? aenv : g_amalg;
        const int ow_cond_ = g_amalg_w;
        if (!(afrac > 0) && aenv < 0 && g_amalg_cf > 0 && (double)S->cp[S->m] >= g_amalg_cr * (double)S->m) {
            afrac = g_amalg_cf; g_amalg_w = g_amalg_cw; g_amalg_capp = 1;
        }
        int *ss2 = sx(sizeof(int) * (ns + 1)), n2 = 0;
        int cj0 = S->ss[0], clast = S->ss[0];
        double ctrue = 0;
        enum { WCMAX_ = 256 }; int wcut_[WCMAX_], wcl_[WCMAX_], nwc_ = 0;     /* (the wide merges of the node being built: the column where the second part starts, the first part's last exact supernode) */
        /* (26 October 2026, the merge for 1.6: an empty system, ns = 0, has no ss[1]: the SOCP solver object's re-solve
         * of a node whose rows are all eliminated read past the array, found by AddressSanitizer) */
        if (ns > 0) for (int c = S->ss[0]; c < S->ss[1]; c++) ctrue += S->cp[c + 1] - S->cp[c];
        for (int k = 1; k <= ns; k++) {
            int merged = 0;
            if (k < ns && afrac > 0 && S->ss[k] != g_snbreak[0] && S->ss[k] != g_snbreak[1] && !(g_snsign && (g_snsign[S->perm[S->ss[k]]] < 0) != (g_snsign[S->perm[cj0]] < 0))) {
                const int e = S->ss[k], lc = e - 1;
                const int par = (S->cp[lc + 1] - S->cp[lc] > 1) ? S->ci[S->cp[lc] + 1] : -1;
                int sib = 0;
                if (par != e && g_amalg_sib) {     /* (siblings: the same pattern below the diagonal, so the same parent) */
                    const int l1 = S->cp[lc + 1] - S->cp[lc], l2 = S->cp[e + 1] - S->cp[e];
                    if (l1 == l2 && l1 > 1 && !memcmp(S->ci + S->cp[lc] + 1, S->ci + S->cp[e] + 1, sizeof(S->ci[0]) * (size_t)(l1 - 1))) sib = 1;
                }
                if (par == e || sib) {
                    const int wn = S->ss[k + 1] - cj0, nrn = (e - cj0) + (S->cp[e + 1] - S->cp[e]);
                    double tn = ctrue;
                    for (int c = e; c < S->ss[k + 1]; c++) tn += S->cp[c + 1] - S->cp[c];
                    const double store = (double)wn * nrn - 0.5 * (double)wn * (wn - 1);
                    /* (with schol_set_amalg_width: a narrow part, at most the default width, merged into its neighbour up to the
                     * set width, but never two wide parts: they gain no rate and add the explicit zeros) */
                    const int wfit_ = (getenv("BRISK_AMALGW") || g_amalg_w <= 0) ? wn <= amaxw
                                    : (wn <= g_amalg_w && ((e - cj0) <= amaxw || (S->ss[k + 1] - e) <= amaxw));
                    static int eww_ = -2; static double ewf_ = -1;
                    if (eww_ < -1) { const char *x_ = getenv("BRISK_AMALGWW"); eww_ = x_ ? atoi(x_) : -1; x_ = getenv("BRISK_AMALGWF"); ewf_ = x_ ? atof(x_) : -1; }
                    const int ww_ = eww_ >= 0 ? eww_ : g_amalg_ww; const double wf_ = ewf_ >= 0 ? ewf_ : g_amalg_wf;
                    /* (8 December 2026, the SOCP developer; schol_set_amalg_wide) two wide parts merged as well where the caller
                     * has wide nodes cut in pieces and factored as one matrix by the dense kernel (g_pan_minw): "never two wide
                     * parts" held while every node was factored on its own. A nearly dense trailing block that the ordering left
                     * in a dozen wide nodes with a few rows' difference becomes one node. Robust portfolio X0316 (SOCP), the normal
                     * equations: the last 13,800 columns in 14 nodes of 73 to 972 columns before a root of 9,716; an iteration
                     * 6.24 -> 5.07 s (the full system's 5.5 s at 8 % more flops). The places of such merges are kept: a merged
                     * node that ends narrower than g_pan_minw is not factored as one matrix, gains nothing and is cut back there */
                    const int wide_ok_ = !wfit_ && g_amalg_wide && g_pan_minw > 0 && g_amalg_w > 0 && !getenv("BRISK_AMALGW");
                    if ((wfit_ || wide_ok_) && store - tn <= afrac * store) {
                        if (!wfit_ && nwc_ < WCMAX_) { wcut_[nwc_] = e; wcl_[nwc_] = clast; nwc_++; }
                        else if (!wfit_) goto no_merge_;     /* (no room to remember the place: not merged) */
                        merged = 1; clast = e; ctrue = tn; }
                    else if (ww_ > 0 && wn <= ww_ && store - tn <= wf_ * store) { merged = 1; clast = e; ctrue = tn; }
                    no_merge_: ;
                }
            }
            if (!merged) {
                if (nwc_ > 0 && S->ss[k] - cj0 < g_pan_minw)     /* (too narrow to be factored as one matrix: the wide parts apart again) */
                    for (int q = 0; q < nwc_; q++) { ss2[n2] = cj0; slast[n2] = wcl_[q]; n2++; cj0 = wcut_[q]; }
                nwc_ = 0;
                ss2[n2] = cj0; slast[n2] = clast; n2++;
                if (k < ns) {
                    cj0 = clast = S->ss[k]; ctrue = 0;
                    for (int c = S->ss[k]; c < S->ss[k + 1]; c++) ctrue += S->cp[c + 1] - S->cp[c];
                }
            }
        }
        ss2[n2] = m;
        if (getenv("BRISK_AMDBG")) {
            int npar = 0;
            for (int k = 1; k < ns; k++) { const int e = S->ss[k], lc = e - 1; if (S->cp[lc + 1] - S->cp[lc] > 1 && S->ci[S->cp[lc] + 1] == e) npar++; }
            printf("   [amalgamation: %d -> %d supernodes (m %d), %d adjacent parents; fraction %.2f, width %d]\n", ns, n2, m, npar, afrac, g_amalg_w);
        }
        memcpy(S->ss, ss2, sizeof(int) * (n2 + 1));
        free(ss2);
        ns = n2;
        for (int k = 0; k < ns; k++) for (int c2 = S->ss[k]; c2 < S->ss[k + 1]; c2++) S->snof[c2] = k;
        g_amalg_w = ow_cond_;
    }
    /* (1 December 2026, the SOCP developer, a test: BRISK_DENSESW=g) the switch to a dense trailing block: the trailing block
     * [s, m) whose dense factorization, at g times the rate, saves the most of its sparse work (sum of the squared column
     * counts) becomes one supernode, its explicit zeros stored. A nearly dense end of the factor otherwise stays cut into narrow supernodes
     * (the amalgamation's width cap, patterns that do not nest exactly) whose updates of each other run far below the dense
     * kernels' rate: quay_loading Q020 (SOCP), the primal's full system: 99.4 % of the work in 39 supernodes of at most 64
     * columns, the last 2,419 columns at least 80 % dense; its dual form ends in one supernode of 1,928 and factors at 2.5
     * times the rate. Not where supernodes must keep one sign (g_snsign) or a break is set inside the block. */
    {   static double dsw = -2; if (dsw < -1) { const char *e_ = getenv("BRISK_DENSESW"); dsw = e_ ? atof(e_) : 0.0; }
        if (dsw > 0 && ns > 2 && !g_snsign) {
            /* the block chosen by predicted time: its dense work at g times the rate of the sparse supernodes' work it replaces,
             * the trailing block minimizing wd / g - wsp (g: the dense kernels' rate over the narrow supernodes') */
            double wsp = 0, best = 0; int kbest = -1;
            for (int k = ns - 1; k >= 0; k--) {
                /* (a supernode's work at the dense rate when it is wide: the penalty g for a width up to 64, falling as 64 / w beyond:
                 * the normal equations of activity_planning P142, SOCP, nodes of hundreds of columns at 118 Gflop/s, were merged into a
                 * dense block of twice their flops and ran 1.8 times longer when every node was charged g) */
                const double wk_ = S->ss[k + 1] - S->ss[k], ck_ = 1.0 + (dsw - 1.0) * fmin(1.0, 64.0 / wk_);
                for (int c = S->ss[k]; c < S->ss[k + 1]; c++) { const double l = S->cp[c + 1] - S->cp[c]; wsp += ck_ * l * l; }
                if (S->ss[k] == g_snbreak[0] || S->ss[k] == g_snbreak[1]) break;
                const double t = m - S->ss[k], wd = t * (t + 1) * (2 * t + 1) / 6.0, gain = wsp - wd;
                if (gain > best) { best = gain; kbest = k; }
            }
            if (kbest >= 0 && kbest < ns - 2) {
                if (getenv("BRISK_CONEDBG") || getenv("BRISK_SNSTAT")) printf("   [dense switch: the last %d columns (%d supernodes) as one]\n", m - S->ss[kbest], ns - kbest);
                slast[kbest] = slast[ns - 1]; S->ss[kbest + 1] = m; ns = kbest + 1;
                for (int c2 = S->ss[kbest]; c2 < m; c2++) S->snof[c2] = kbest;
            }
        }
    }
    g_pan_split = 0;
    {   static int force_ = -1; if (force_ < 0) { const char *e_ = getenv("BRISK_PANSPLIT"); force_ = e_ ? atoi(e_) : 0; }
        double ptot0 = 0.0;
        for (int k = 0; k < ns; k++) { const int sl = slast[k]; ptot0 += (double)((sl - S->ss[k]) + (S->cp[sl + 1] - S->cp[sl])) * (S->ss[k + 1] - S->ss[k]); }
        const int all_ = force_ > 0 || (g_pan_budget > 0 && 8.0 * ptot0 > g_pan_budget), minw_ = all_ ? 0 : g_pan_minw;
        if (all_ || minw_ > 0) {
            #define PAN_PIECE(w_) (256 * (((w_) + 64 * 256 - 1) / (64 * 256)))
            #define PAN_CUT(w_) ((w_) > 2 * PAN_PIECE(w_) && (w_) >= minw_)
            int n3 = 0; for (int k = 0; k < ns; k++) { const int w_ = S->ss[k + 1] - S->ss[k], b_ = PAN_PIECE(w_); n3 += PAN_CUT(w_) ? (w_ + b_ - 1) / b_ : 1; }
            if (n3 > ns) {
                /* (a piece [a, a + b) of a node [j0, j1) whose last exact supernode starts at sl: its rows are those of the node from
                 * a on, columns a .. sl - 1 and then column sl's pattern; from sl on, column a's own pattern, the tail of sl's) */
                int *ss3 = sx(sizeof(int) * (n3 + 1)), *sl3 = sx(sizeof(int) * (n3 + 1)), q3 = 0;
                free(S->pch0); S->pch0 = sx(sizeof(int) * (n3 + 1)); free(S->pwhole); S->pwhole = sx(n3 + 1);
                for (int k = 0; k < ns; k++) {
                    const int j0 = S->ss[k], j1 = S->ss[k + 1], w_ = j1 - j0, b_ = PAN_PIECE(w_), sl = slast[k];
                    if (PAN_CUT(w_)) { const int q0_ = q3; for (int a = j0; a < j1; a += b_) { ss3[q3] = a; sl3[q3] = a >= sl ? a : sl; S->pch0[q3] = q0_; q3++; } }
                    else { ss3[q3] = j0; sl3[q3] = sl; S->pch0[q3] = -1; q3++; }
                }
                ss3[n3] = m;
                free(S->ss); S->ss = ss3; free(slast); slast = sl3; ns = n3; g_pan_split = 1;
                for (int k = 0; k < ns; k++) for (int c2 = S->ss[k]; c2 < S->ss[k + 1]; c2++) S->snof[c2] = k;
            }
            #undef PAN_PIECE
            #undef PAN_CUT
        }
    }
    S->ns = ns;
    S->prp = sx(sizeof(int) * (ns + 1));
    S->pnr = sx(sizeof(int) * ns);
    S->pbase = sx(sizeof(size_t) * (ns + 1));
    size_t rtot = 0, ptot = 0;
    for (int k = 0; k < ns; k++) {
        int j0 = S->ss[k], w = S->ss[k + 1] - j0, sl = slast[k], nr = (sl - j0) + (S->cp[sl + 1] - S->cp[sl]);
        S->pnr[k] = nr;
        S->prp[k] = (int)rtot;
        rtot += nr;
        S->pbase[k] = ptot;
        ptot += (size_t)nr * w;
    }
    S->prp[ns] = (int)rtot;
    S->pbase[ns] = ptot;
    S->prow = sx(sizeof(int) * (rtot ? rtot : 1));
    for (int k = 0; k < ns; k++) {
        int j0 = S->ss[k], sl = slast[k], q = 0;
        for (int c = j0; c < sl; c++) S->prow[S->prp[k] + q++] = c;
        for (int t = S->cp[sl]; t < S->cp[sl + 1]; t++) S->prow[S->prp[k] + q++] = S->ci[t];
    }
    free(slast);
    /* 18 October 2026: the column-wise row indices end with the analysis (the supernodes' row lists replace them):
     * 4 bytes per entry of L (broyden25: 77 MB) */
    free(S->ci); S->ci = NULL;
    /* numeric storage on first use (4.22): the chordal conversion analyzes candidate
     * patterns only for their cost (two 2.1 GB arrays per candidate on case9241) */
    S->pan = S->pmat = NULL;
    S->pansz = ptot;
    S->relind = sx(sizeof(int) * m);
    S->snhead = sx(sizeof(int) * (ns + 1));
    S->snnext = sx(sizeof(int) * (ns + 1));
    S->snptr = sx(sizeof(int) * (ns + 1));
    S->wrk = sx(sizeof(double) * m);
    /* ---- assembly cache: panel offset of every lower-triangle panel position */
    S->hkey = NULL; S->hval = NULL; S->hmask = 0;     /* (offsets by binary search, sc_off) */
    S->acc = sx(sizeof(double) * m);
    S->acc2 = NULL;
    S->head = sx(sizeof(int) * m);
    S->next = sx(sizeof(int) * m);
    S->mark = sx(sizeof(int) * m);
    S->stack = sx(sizeof(int) * m);
    if (g_snmix) {      /* (schol_set_snmix) within each supernode: the positive columns, then the negative ones */
        int *np = (int *)malloc(sizeof(int) * (size_t)(m + 1)), chg = 0, mxr = 0;
        unsigned char *ng = (unsigned char *)malloc((size_t)m + 1);
        for (int j = 0; j < m; j++) ng[j] = g_snmix[S->perm[j]] < 0;
        for (int k = 0; k < ns; k++) {
            const int j0 = S->ss[k], j1 = S->ss[k + 1]; int q = j0;
            for (int j = j0; j < j1; j++) if (!ng[j]) np[j] = q++;
            for (int j = j0; j < j1; j++) if (ng[j]) np[j] = q++;
            for (int j = j0; j < j1 && !chg; j++) if (np[j] != j) chg = 1;
            if (S->pnr[k] > mxr) mxr = S->pnr[k];
        }
        if (chg) {
            int *tmp = (int *)malloc(sizeof(int) * (size_t)((m > mxr ? m : mxr) + 1));
            /* the rows of each supernode below its own columns: those within one later supernode in the same two groups */
            for (int k = 0; k < ns; k++) {
                const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k]; int *rw = S->prow + S->prp[k];
                for (int t = w; t < nr; ) {
                    const int sk = S->snof[rw[t]]; int e = t, q = 0;
                    while (e < nr && S->snof[rw[e]] == sk) e++;
                    for (int u = t; u < e; u++) if (!ng[rw[u]]) tmp[q++] = np[rw[u]];
                    for (int u = t; u < e; u++) if (ng[rw[u]]) tmp[q++] = np[rw[u]];
                    memcpy(rw + t, tmp, sizeof(int) * (size_t)(e - t));
                    t = e;
                }
            }
            for (int j = 0; j < m; j++) tmp[np[j]] = S->perm[j];
            memcpy(S->perm, tmp, sizeof(int) * (size_t)m);
            for (int j = 0; j < m; j++) S->iperm[S->perm[j]] = j;
            free(tmp);
        }
        free(np); free(ng);
    }
    return S;
}

void schol_free(SChol *S) {
    if (!S) return;
    free(S->perm); free(S->iperm); free(S->cp); free(S->ci); free(S->mcp); free(S->mri); free(S->moff); free(S->mval); free(S->mrq); free(S->mdg); free(S->mrun); free(S->mrp); free(S->sgn); free(S->sw);
    free(S->acc); free(S->acc2); free(S->head); free(S->next); free(S->mark); free(S->stack); free(S->tinv); free(S->tl);
    free(S->ss); free(S->snof); free(S->pbase); free(S->prow); free(S->prp); free(S->pnr); free(S->dg0);
    if (S->pan != S->pmat) free(S->pan);
    free(S->pmat); free(S->relind); free(S->relidx); free(S->upd); free(S->wrk);
    free(S->snhead); free(S->snnext); free(S->snptr); free(S->hkey); free(S->hval);
    free(S->mv_c); free(S->mv_zo); free(S->mv_z); free(S->mv2w); free(S->mv_z2); free(S->sch_ptr); free(S->sch_idx);
    free(S->ul_ptr); free(S->ul_j); free(S->ul_p); free(S->ul_a); free(S->spar); free(S->sfd); free(S->swk); free(S->ssub);
    free(S->tflag); free(S->pch0); free(S->pwhole);
    { extern void schol_part_free(SChol *S_); schol_part_free(S); }
    { extern void schol_wk_free(struct SWk *W); schol_wk_free(S->wk); }
    free(S);
}

/* (10 November 2026) the caller's stop flag or deadline, read only (any thread, inside the parallel loops that prepare a factorization:
 * the zeroing and the copy of the values, seconds each on a large factor) */
static inline int sc_stop_seen(const SChol *S) { return (brisk_flag_get(S->stopf)) || (S->deadline > 0 && omp_get_wtime() > S->deadline); }
static int g_panel_nt;      /* (defined with panel_team below) */
void schol_zero(SChol *S) {
    sc_ensure(S); S->mval_ok = 0;
    const size_t n = S->pansz, ch = 1 << 20, nc = (n + ch - 1) / ch;
    /* (25 November 2026, a helper of the SOCP developer) on the caller's team for the large nodes (schol_set_panel_threads) when it is
     * larger than OpenMP's count: the SOCP solver keeps OpenMP's count at one during a solve and passes its own, so the zeroing of the
     * factor's storage ran on one thread. Nonnegative least squares on a 300 x 300 image (SOCP): 0.6 GB, 0.08 s a factorization of
     * about 0.85 s. Zeroes only: the same bits */
    int nt_ = 1;
#ifdef _OPENMP
    nt_ = omp_get_max_threads(); if (g_panel_nt > nt_) nt_ = g_panel_nt;
#endif
    #pragma omp parallel for schedule(static) num_threads(nt_) if (nc > 4 && !omp_in_parallel())
    for (size_t c = 0; c < nc; c++) { const size_t a = c * ch, b = a + ch < n ? a + ch : n;
        /* (10 November 2026) a stop flag set meanwhile ends the zeroing (the caller checks it before filling the values): 2.4 GB
         * took 2.4-3.8 s after the race's dual simplex job had won (the network LP of 60,000 nodes, E0005_3); the deadline as well */
        if (sc_stop_seen(S)) continue;
        memset(S->pmat + a, 0, sizeof(double) * (b - a)); }
}

/* Load the matrix from a dense lower triangle M (original indices, column-major m x m,
 * entry (r, c) with r >= c at M[r + c m]). Used when the Schur complement is assembled
 * densely: the per-entry hashed writes of schol_add cost more than the factorization on
 * dense-ish patterns (moment-SOS image forms: 15-30% of the entries). */
void schol_gather_dense(SChol *S, const double *M) {
    sc_ensure(S);
    S->mval_ok = 0;
    const size_t m = (size_t)S->m;
    for (int k = 0; k < S->ns; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const int *rw = S->prow + S->prp[k];
        double *P = S->pmat + S->pbase[k];
        for (int cc = 0; cc < w; cc++) {
            const size_t c = (size_t)S->perm[j0 + cc];
            for (int q = cc; q < nr; q++) {
                const size_t r = (size_t)S->perm[rw[q]];
                P[(size_t)cc * nr + q] = r >= c ? M[r + c * m] : M[c + r * m];
            }
        }
    }
}

/* Accumulate a value at (r, c) of the matrix (original indices). Every panel position was
 * hashed during analysis, so this is a constant-time lookup instead of a binary search
 * through a factor column. */
void schol_add(SChol *S, size_t r, size_t c, double v) {
    sc_ensure(S);
    const size_t o = sc_off(S, S->iperm[r], S->iperm[c]);
    if (o != SIZE_MAX) { S->pmat[o] += v; if (S->mval_ok) S->mval_ok = 0; }   /* (no write of the shared field per entry) */
}

/* value at (r, c) of the assembled matrix (0 outside the pattern) */
double schol_get(const SChol *S, size_t r, size_t c) {
    sc_ensure(S);
    const size_t o = sc_off(S, S->iperm[r], S->iperm[c]);
    return o != SIZE_MAX ? S->pmat[o] : 0.0;
}

#define MV_P 32
/* y = M x (symmetric), original indexing, over the pattern of M */
double g_tmv[2], g_tmvg; long g_nmv[2], g_nmvg;   /* 4.26 debug: time and calls of schol_mv / schol_solve_tp */
static void schol_mv_(const SChol *S, const double *x, double *y);
void schol_mv(const SChol *S, const double *x, double *y) { double t0 = omp_get_wtime(); schol_mv_(S, x, y); g_tmv[0] += omp_get_wtime() - t0; g_nmv[0]++; }
/* runs of consecutive row indices: dense-ish patterns (moment-SOS Schur complements with a few wide supernodes) turn
 * the gather/scatter loop of the products into dot/axpy on contiguous segments. 18 October 2026: decided when the
 * pattern is attached (was: at the first product), and the row indices of M freed when the runs are taken (no product
 * reads them then: 4 bytes per entry of M, before the factor's storage is allocated) */
static void mv_runs(const SChol *S) {
    const int m = S->m;
    /* runs of consecutive row indices: dense-ish patterns (moment-SOS Schur complements
     * with a few wide supernodes) turn the gather/scatter loop into dot/axpy on
     * contiguous segments */
    SChol *Sm = (SChol *)S;
    const size_t nq = (size_t)S->mcp[m];
    long nr = 0;
    for (int j = 0; j < m; j++)
        for (int q = S->mcp[j] + 1; q < S->mcp[j + 1]; q++)
            if (q == S->mcp[j] + 1 || S->mri[q] != S->mri[q - 1] + 1) nr++;
    const double offd = (double)nq - m;
    if (getenv("BRISK_RUNDBG")) printf("   [schol_mv: %ld runs, %.1f entries per run]\n", nr, nr ? offd / nr : 0.0);
    static double runmin = -1;
    if (runmin < 0) { const char *e = getenv("BRISK_RUNMIN"); runmin = e ? atof(e) : 6.0; }
    if (nr > 0 && offd / nr >= runmin) {
        Sm->mrun = sx(sizeof(int) * 3 * (nr + 1));
        Sm->mrp = sx(sizeof(int) * (m + 1));
        int t = 0;
        for (int j = 0; j < m; j++) {
            Sm->mrp[j] = t;
            for (int q = S->mcp[j] + 1; q < S->mcp[j + 1]; q++) {
                if (q == S->mcp[j] + 1 || S->mri[q] != S->mri[q - 1] + 1) { Sm->mrun[3 * t] = q; Sm->mrun[3 * t + 1] = S->mri[q]; Sm->mrun[3 * t + 2] = 0; t++; }
                Sm->mrun[3 * (t - 1) + 2]++;
            }
        }
        Sm->mrp[m] = t;
        Sm->nrun = t;
        Sm->run_state = 1;
        /* 17 October 2026: when every run is contiguous in pmat (consecutive rows of M are consecutive rows of
         * the panel), the products read pmat directly and the copy mval, a gather of the whole pattern after
         * every factorization (broyden25: 0.1 s each, 2.3 s of 3.9 s of residual products), is not made.
         * The values are the same, so are the products. */
        {   int ok = 1;
            for (int r = 0; r < t && ok; r++) { const size_t q = (size_t)Sm->mrun[3 * r]; const int len = Sm->mrun[3 * r + 2]; if (S->moff[q + len - 1] - S->moff[q] != (size_t)(len - 1)) ok = 0; }
            if (ok) {
                Sm->mrq = sx(sizeof(size_t) * ((size_t)t + 1)); Sm->mdg = sx(sizeof(size_t) * ((size_t)m + 1));
                for (int r = 0; r < t; r++) Sm->mrq[r] = S->moff[Sm->mrun[3 * r]];
                for (int j = 0; j < m; j++) Sm->mdg[j] = S->moff[S->mcp[j]];
                Sm->mdirect = 1;
                if (S->pan != S->pmat) Sm->mval_ok = 1;
            }
        }
    } else Sm->run_state = -1;
    if (S->run_state == 1 && !g_keep_pat) { free(((SChol *)S)->mri); ((SChol *)S)->mri = NULL; }
}
static void mv_prepare(const SChol *S) {
    if (S->nomv) { fprintf(stderr, "brisk: internal error: a product with M after an in-place factorization (schol_set_inplace_nomv)\n"); exit(1); }
    sc_ensure(S);
    const int m = S->m;
    if (S->run_state == 0) mv_runs(S);
    if (!S->mval_ok && S->mdirect && S->pan != S->pmat) ((SChol *)S)->mval_ok = 1;   /* (the runs read pmat itself) */
    if (!S->mval_ok) {
        SChol *Sm = (SChol *)S;
        const size_t nq = (size_t)S->mcp[m];
        const double tg0 = omp_get_wtime();
        if (!Sm->mval) Sm->mval = sx(sizeof(double) * (nq + 1));
        for (size_t q = 0; q < nq; q++) Sm->mval[q] = S->pmat[S->moff[q]];
        Sm->mval_ok = 1;
        g_tmvg += omp_get_wtime() - tg0; g_nmvg++;
    }
    if (S->mcp[m] >= 200000) {
        SChol *Sm = (SChol *)S;
        if (!Sm->mv_c) {
            const int np = MV_P;
            Sm->mv_c = sx(sizeof(int) * (np + 1)); Sm->mv_zo = sx(sizeof(size_t) * (np + 1));
            const double tot = (double)S->mcp[m];
            int p = 0; Sm->mv_c[0] = 0;
            for (int j = 0; j < m && p < np - 1; j++) if ((double)S->mcp[j + 1] >= tot * (p + 1) / np) Sm->mv_c[++p] = j + 1;
            while (p < np) Sm->mv_c[++p] = m;
            for (int q = 0; q < np; q++) Sm->mv_zo[q + 1] = Sm->mv_zo[q] + (size_t)(m - Sm->mv_c[q]);
            Sm->mv_z = sx(sizeof(double) * (Sm->mv_zo[np] + 1));
            Sm->mv_np = np;
        }
    }
}
static void schol_mv_(const SChol *S, const double *x, double *y) {
    mv_prepare(S);
    const int m = S->m;
    double *xp = S->wrk, *yp = S->acc;
    for (int i = 0; i < m; i++) { xp[i] = x[S->perm[i]]; yp[i] = 0; }
    const double *mv = S->mval;
    const int dir = S->mdirect && S->pan != S->pmat; const double *pm = S->pmat;   /* (see mv_prepare) */
    if (S->mcp[m] >= 200000) {
        /* 4.24: fixed column chunks (independent of the thread count): each chunk gathers
         * its own rows and scatters the transposed part into a private tail vector; the
         * results are summed per row in chunk order */
        const int np = S->mv_np, runs = S->run_state == 1;
        #pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
        for (int p = 0; p < np; p++) {
            const int c0 = S->mv_c[p], c1 = S->mv_c[p + 1];
            double *z = S->mv_z + S->mv_zo[p] - c0;          /* z[i], i >= c0 */
            memset(z + c0, 0, sizeof(double) * (size_t)(m - c0));
            for (int j = c0; j < c1; j++) {
                const double xj = xp[j];
                double sj = (dir ? pm[S->mdg[j]] : mv[S->mcp[j]]) * xj;
                if (runs) {
                    for (int t = S->mrp[j]; t < S->mrp[j + 1]; t++) {
                        const int q = S->mrun[3 * t], i0 = S->mrun[3 * t + 1], len = S->mrun[3 * t + 2];
                        const double *vq = dir ? pm + S->mrq[t] : mv + q, *xq = xp + i0;
                        double *zq = z + i0, acc = 0;
                        #pragma omp simd reduction(+:acc)
                        for (int e = 0; e < len; e++) { acc += vq[e] * xq[e]; zq[e] += vq[e] * xj; }
                        sj += acc;
                    }
                } else {
                    for (int q = S->mcp[j] + 1; q < S->mcp[j + 1]; q++) { const double v = mv[q]; const int i = S->mri[q]; sj += v * xp[i]; z[i] += v * xj; }
                }
                yp[j] = sj;
            }
        }
        #pragma omp parallel for schedule(static) if (!omp_in_parallel())
        for (int i = 0; i < m; i++) {
            double acc = yp[i];
            for (int p = 0; p < np && S->mv_c[p] <= i; p++) acc += S->mv_z[S->mv_zo[p] + (size_t)(i - S->mv_c[p])];
            y[S->perm[i]] = acc;
        }
        return;
    }
    if (S->run_state == 1) {
        for (int j = 0; j < m; j++) {
            const double xj = xp[j];
            double sj = (dir ? pm[S->mdg[j]] : mv[S->mcp[j]]) * xj;
            for (int t = S->mrp[j]; t < S->mrp[j + 1]; t++) {
                const int q = S->mrun[3 * t], i0 = S->mrun[3 * t + 1], len = S->mrun[3 * t + 2];
                const double *vq = dir ? pm + S->mrq[t] : mv + q;
                const double *xq = xp + i0;
                double *yq = yp + i0;
                double acc = 0;
                #pragma omp simd reduction(+:acc)
                for (int e = 0; e < len; e++) { acc += vq[e] * xq[e]; yq[e] += vq[e] * xj; }
                sj += acc;
            }
            yp[j] += sj;
        }
        for (int i = 0; i < m; i++) y[S->perm[i]] = yp[i];
        return;
    }
    for (int j = 0; j < m; j++) {
        const int q0 = S->mcp[j], q1 = S->mcp[j + 1];
        const double xj = xp[j];
        double sj = mv[q0] * xj;                            /* diagonal first */
        for (int q = q0 + 1; q < q1; q++) {
            const double v = mv[q];
            const int i = S->mri[q];
            sj += v * xp[i];
            yp[i] += v * xj;
        }
        yp[j] += sj;
    }
    for (int i = 0; i < m; i++) y[S->perm[i]] = yp[i];
}

/* 18 October 2026: y1 = M x1 and y2 = M x2 in one pass over M. The product is bound by the memory traffic of M
 * (broyden25: 162 MB, 7.5 ms at the host's 24 GB/s), and the multi-column checks and PCG steps of the solves took
 * one pass per column. The same chunks and the same operations per column as schol_mv. */
void schol_mv2(const SChol *S, const double *x1, const double *x2, double *y1, double *y2) {
    const int m = S->m;
    if (!(S->mcp[m] >= 200000)) { schol_mv(S, x1, y1); schol_mv(S, x2, y2); return; }
    double t0 = omp_get_wtime();
    SChol *Sm = (SChol *)S;
    mv_prepare(S);
    if (!Sm->mv2w) Sm->mv2w = sx(sizeof(double) * 2 * ((size_t)m + 1));
    const int np = S->mv_np;
    if (!Sm->mv_z2) Sm->mv_z2 = sx(sizeof(double) * (S->mv_zo[np] + 1));
    double *xp = S->wrk, *yp = S->acc, *xq2 = Sm->mv2w, *yp2 = Sm->mv2w + m + 1;
    for (int i = 0; i < m; i++) { xp[i] = x1[S->perm[i]]; xq2[i] = x2[S->perm[i]]; yp[i] = 0; yp2[i] = 0; }
    const double *mv = S->mval;
    const int dir = S->mdirect && S->pan != S->pmat; const double *pm = S->pmat;   /* (see mv_prepare) */
    const int runs = S->run_state == 1;
    #pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
    for (int p = 0; p < np; p++) {
        const int c0 = S->mv_c[p], c1 = S->mv_c[p + 1];
        double *z = S->mv_z + S->mv_zo[p] - c0, *z2 = S->mv_z2 + S->mv_zo[p] - c0;
        memset(z + c0, 0, sizeof(double) * (size_t)(m - c0));
        memset(z2 + c0, 0, sizeof(double) * (size_t)(m - c0));
        for (int j = c0; j < c1; j++) {
            const double xj = xp[j], xj2 = xq2[j];
            const double dj = dir ? pm[S->mdg[j]] : mv[S->mcp[j]];
            double sj = dj * xj, sj2 = dj * xj2;
            if (runs) {
                for (int t = S->mrp[j]; t < S->mrp[j + 1]; t++) {
                    const int q = S->mrun[3 * t], i0 = S->mrun[3 * t + 1], len = S->mrun[3 * t + 2];
                    const double *vq = dir ? pm + S->mrq[t] : mv + q, *xq = xp + i0, *xr = xq2 + i0;
                    double *zq = z + i0, *zr = z2 + i0, acc = 0, acc2 = 0;
                    #pragma omp simd reduction(+:acc,acc2)
                    for (int e = 0; e < len; e++) { const double v = vq[e]; acc += v * xq[e]; zq[e] += v * xj; acc2 += v * xr[e]; zr[e] += v * xj2; }
                    sj += acc; sj2 += acc2;
                }
            } else {
                for (int q = S->mcp[j] + 1; q < S->mcp[j + 1]; q++) {
                    const double v = mv[q]; const int i = S->mri[q];
                    sj += v * xp[i]; z[i] += v * xj; sj2 += v * xq2[i]; z2[i] += v * xj2;
                }
            }
            yp[j] = sj; yp2[j] = sj2;
        }
    }
    #pragma omp parallel for schedule(static) if (!omp_in_parallel())
    for (int i = 0; i < m; i++) {
        double acc = yp[i], acc2 = yp2[i];
        for (int p = 0; p < np && S->mv_c[p] <= i; p++) {
            acc += S->mv_z[S->mv_zo[p] + (size_t)(i - S->mv_c[p])];
            acc2 += S->mv_z2[S->mv_zo[p] + (size_t)(i - S->mv_c[p])];
        }
        y1[S->perm[i]] = acc; y2[S->perm[i]] = acc2;
    }
    g_tmv[0] += omp_get_wtime() - t0; g_nmv[0] += 2;
}


/* Supernodal left-looking Cholesky: each supernode is factored as a dense panel, and the
 * updates from earlier supernodes are one dgemm each, scattered into the panel. */
static size_t g_small_upd = (size_t)-1;
/* -1 if every column of the supernode is negative, +1 if every one is positive, 0 mixed */
static int panel_sign_uniform(const SChol *S, int j0, int w) {
    if (!S->sgn) return 1;
    int neg = 0;
    for (int c = 0; c < w; c++) neg += S->sgn[j0 + c] < 0;
    return neg == w ? -1 : neg == 0 ? 1 : 0;
}
static int g_fstat = -1; static long g_nupd = 0, g_nsmall = 0; static double g_updfl = 0;
void schol_fstat_print(void) { if (g_fstat > 0) printf("   [factor updates: %ld (%ld with tot*a < 256), %.2e update flops]\n", g_nupd, g_nsmall, g_updfl); }


/* (sparsechol-dev) The panel kernels of the factorization: B := B L^{-T} (sc_trsm: B m x n, L n x n lower) and the
 * Cholesky factor of a diagonal block (sc_potrf, LAPACK's info), by recursion on halves of the columns (the first
 * half a multiple of 8): the halves are coupled by one dgemm (dsyrk), the leaves of at most SC_TL (SC_PL) columns are
 * column loops in C. OpenBLAS's dtrsm and dpotrf run at 15-20 GF/s on the panels of the sparse factor (8 to 132
 * columns, a few hundred rows below; at n = 132 for any number of rows) where its dgemm runs at 50-70, and a node of
 * a few columns paid two library calls for a few hundred flops (case2000_goc: 12,000 of its 13,500 nodes have at most
 * 8 columns). On panels of 4 to 132 columns the two together take 0.40-0.47 of the time of dpotrf and dtrsm
 * (bench/sparsechol_dev/panel.c). It is the blocked Cholesky with its operations in another order, backward stable as
 * the column loop; the blocks depend on the sizes alone, so the results are the same at any thread count. The leaves
 * scale by the reciprocal of the pivot, as OpenBLAS's kernels do. Measured on the sets with the same classes (and one
 * more OPTIMAL among the occupation measures), the factorizations 5-34 % faster (REPORT_sparsechol_1). The dense
 * Cholesky's task graph and panel loop use them too (in both precisions, sc_*_s; the dense Schur factorizations of
 * the structural and occupation-measure sets 10-15 % faster). */
#define SC_TL 4                 /* (sc_trsm's leaf is written out for at most four columns) */
_Static_assert(SC_TL == 4, "sc_trsm's leaf handles 1 to 4 columns");
#define SC_PL 8
#define SC_KERNELS(SUF, T, GEMM, SYRK, SQRT, TRSM, POTRF)                                                                         \
static void sc_trsm##SUF(int m, int n, const T *L, int ldl, T *B, int ldb) {                                          \
    if (m <= 0 || n <= 0) return;                                                                                    \
    if (n <= SC_TL) {                   /* (a row's n columns in registers, one pass; each entry the operations of    \
                                         * the column loop in its order: bc -= L_ck bk over k ascending, then *= 1/L_cc) */ \
        T *restrict b0 = B;                                                                                          \
        const T i0 = (T)1 / L[0];                                                                                    \
        if (n == 1) { for (int r = 0; r < m; r++) b0[r] *= i0; return; }                                             \
        T *restrict b1 = B + ldb;                                                                                    \
        const T l10 = L[1], i1 = (T)1 / L[1 + ldl];                                                                  \
        if (n == 2) { for (int r = 0; r < m; r++) { const T x0 = b0[r] * i0; T x1 = b1[r]; x1 -= l10 * x0; b0[r] = x0; b1[r] = x1 * i1; } return; } \
        T *restrict b2 = B + 2 * (size_t)ldb;                                                                        \
        const T l20 = L[2], l21 = L[2 + ldl], i2 = (T)1 / L[2 + 2 * (size_t)ldl];                                    \
        if (n == 3) { for (int r = 0; r < m; r++) { const T x0 = b0[r] * i0; T x1 = b1[r]; x1 -= l10 * x0; x1 *= i1; T x2 = b2[r]; x2 -= l20 * x0; x2 -= l21 * x1; b0[r] = x0; b1[r] = x1; b2[r] = x2 * i2; } return; } \
        T *restrict b3 = B + 3 * (size_t)ldb;                                                                        \
        const T l30 = L[3], l31 = L[3 + ldl], l32 = L[3 + 2 * (size_t)ldl], i3 = (T)1 / L[3 + 3 * (size_t)ldl];      \
        for (int r = 0; r < m; r++) {                                                                                \
            const T x0 = b0[r] * i0;                                                                                 \
            T x1 = b1[r]; x1 -= l10 * x0; x1 *= i1;                                                                  \
            T x2 = b2[r]; x2 -= l20 * x0; x2 -= l21 * x1; x2 *= i2;                                                  \
            T x3 = b3[r]; x3 -= l30 * x0; x3 -= l31 * x1; x3 -= l32 * x2;                                            \
            b0[r] = x0; b1[r] = x1; b2[r] = x2; b3[r] = x3 * i3;                                                     \
        }                                                                                                            \
        return;                                                                                                      \
    }                                                                                                                \
    int n1 = ((n + 1) / 2 + 7) / 8 * 8; if (n1 >= n) n1 = n / 2;                                                     \
    const int n2 = n - n1; const T one = 1, mone = -1;                                                               \
    sc_trsm##SUF(m, n1, L, ldl, B, ldb);                                                                             \
    GEMM("N", "T", &m, &n2, &n1, &mone, B, &ldb, L + n1, &ldl, &one, B + (size_t)n1 * ldb, &ldb);                    \
    sc_trsm##SUF(m, n2, L + n1 + (size_t)n1 * ldl, ldl, B + (size_t)n1 * ldb, ldb);                                  \
}                                                                                                                    \
static int sc_potrf##SUF(int n, T *A, int lda) {                                                                     \
    if (n <= 0) return 0;                                                                                            \
    if (n <= SC_PL) {                                                                                                \
        for (int c = 0; c < n; c++) {                                                                                \
            T *restrict ac = A + (size_t)c * lda;                                                                    \
            for (int k = 0; k < c; k++) { const T f = A[c + (size_t)k * lda]; const T *restrict ak = A + (size_t)k * lda; for (int r = c; r < n; r++) ac[r] -= f * ak[r]; } \
            const T d = ac[c];                                                                                       \
            if (!(d > 0)) return c + 1;                                                                              \
            const T l = SQRT(d), il = (T)1 / l;                                                                      \
            ac[c] = l;                                                                                               \
            for (int r = c + 1; r < n; r++) ac[r] *= il;                                                             \
        }                                                                                                            \
        return 0;                                                                                                    \
    }                                                                                                                \
    int n1 = ((n + 1) / 2 + 7) / 8 * 8; if (n1 >= n) n1 = n / 2;                                                     \
    const int n2 = n - n1; const T one = 1, mone = -1;                                                               \
    int info = sc_potrf##SUF(n1, A, lda);                                                                            \
    if (info) return info;                                                                                           \
    sc_trsm##SUF(n2, n1, A, lda, A + n1, lda);                                                                       \
    SYRK("L", "N", &n2, &n1, &mone, A + n1, &lda, &one, A + n1 + (size_t)n1 * lda, &lda);                            \
    info = sc_potrf##SUF(n2, A + n1 + (size_t)n1 * lda, lda);                                                        \
    return info ? info + n1 : 0;                                                                                     \
}
SC_KERNELS(, double, BL(dgemm_), BL(dsyrk_), sqrt, BL(dtrsm_), BL(dpotrf_))

/* Cholesky of the w x w diagonal block (lower, leading dimension ld) with replacement of the
 * pivots that are not positive (the dynamic regularization of the signed factorization) */
static int chol_dyn_block(double *P, int ld, int w, double piv) {
    int nrep = 0;
    for (int c = 0; c < w; c++) {
        double *col = P + (size_t)c * ld;
        for (int k2 = 0; k2 < c; k2++) {
            const double *ck = P + (size_t)k2 * ld;
            const double f = ck[c];
            if (f == 0) continue;
            for (int r = c; r < w; r++) col[r] -= f * ck[r];
        }
        double d = col[c];
        if (!(d > 0)) { d = piv; nrep++; }
        const double l = sqrt(d), il = 1.0 / l;
        col[c] = l;
        for (int r = c + 1; r < w; r++) col[r] *= il;
    }
    return nrep;
}
/* dpotrf of the diagonal block of a panel; with dynpiv a failed factorization is repeated from a
 * copy with replaced pivots. 0: done */
static int panel_potrf_dyn(SChol *S, double *Pk, int nr, int w, double **buf, size_t *cap) {
    int info = 0;
    if (!(S->dynpiv > 0)) { info = sc_potrf(w, Pk, nr); return info != 0; }
    const size_t nw = (size_t)w * w;
    if (nw > *cap) { free(*buf); *buf = (double *)sxgrow(NULL, cap, nw); }
    double *T = *buf;
    if (!T) { S->stopped = 1; return 1; }              /* (8 December 2026, ISSUES 978: as fnode_upd_v) */
    for (int c = 0; c < w; c++) memcpy(T + (size_t)c * w + c, Pk + (size_t)c * nr + c, sizeof(double) * (size_t)(w - c));
    info = sc_potrf(w, Pk, nr);
    if (info == 0) return 0;
    for (int c = 0; c < w; c++) memcpy(Pk + (size_t)c * nr + c, T + (size_t)c * w + c, sizeof(double) * (size_t)(w - c));
    const int nrep = chol_dyn_block(Pk, nr, w, S->dynpiv);
#pragma omp atomic
    S->ndyn += nrep;
    return 0;
}


/* Signed Cholesky P = L S L' of the w x w diagonal block of a panel with columns of both signs
 * (lower triangle, leading dimension ld; sg: the signs), by blocks: the diagonal block of SB columns
 * by the column loop, the rows below by dtrsm and a sign scaling, the trailing update by two dsyrk
 * (the positive and the negative columns). A pivot of the wrong sign is replaced by sign * dynpiv
 * when dynpiv > 0 (counted in *nrep); otherwise 1 is returned. */
#define SIGNED_SB 48         /* (17 October 2026: 96, 128 and 192 measured, no gain on lasso_5000) */
/* 17 October 2026: a team of threads for the large nodes of a factorization whose tree runs sequentially (the cone
 * solver, which stays on one thread: schol_set_panel_threads; 0 or 1: none). The work it is given is cut into
 * fixed tiles, so the arithmetic does not depend on its size. */
static int g_panel_nt = 0;
void schol_set_panel_threads(int nt) { g_panel_nt = nt; }
typedef struct { double w; int k; } BigU;
static int bigu_cmp(const void *a, const void *b) { const BigU *x = (const BigU *)a, *y = (const BigU *)b; return x->w > y->w ? -1 : x->w < y->w ? 1 : (x->k > y->k) - (x->k < y->k); }
static _Thread_local int g_bigseq = 0;      /* (the SOCP solver's factorizations, schol_factor_: above 1, the subtrees below the tree's cut on
                                              * that many threads and the nodes above it sequential, OpenMP's count staying at one) */
void schol_set_bigseq(int nt) { g_bigseq = nt; }
int schol_panel_threads(void) { return g_panel_nt > 1 ? g_panel_nt : 1; }
static inline int panel_team(double work) {
#ifdef _OPENMP
    return (g_panel_nt > 1 && !omp_in_parallel() && work >= 4e6) ? g_panel_nt : 1;
#else
    (void)work; return 1;
#endif
}
/* (22 October 2026, LP/SOCP) tiles of 512 rows instead of 256: fewer, larger products for the dense roots of the cone
 * solver's factorizations; the 122 cone programs (SOCP) 0.988 in total time, no status changed; the sparse-feature SVMs
 * 200k x 20k 520 -> 453 s, 100k x 8000 50.9 -> 46.6 s. BRISK_SIGNEDTR=t: tiles of t rows */
#define SIGNED_TR 512
/* (21 October 2026, LP/SOCP) the block width by the node's: w / 32 within [SIGNED_SB, 256], so that the trailing updates of
 * a wide node (the dense root of a sparse-feature SVM, 8,002 columns) are products of rank 256 rather than 48: its
 * factorization 2.17 -> 1.78 s, the solve 67.6 -> 60.2 s; a node of a few hundred columns keeps 48. BRISK_SIGNEDSB=b: b */
static int signed_sb(int w) { static int v = -1; if (v < 0) { const char *e = getenv("BRISK_SIGNEDSB"); v = e && atoi(e) > 0 ? atoi(e) : 0; }
    if (v > 0) return v;
    const int b = w / 32; return b < SIGNED_SB ? SIGNED_SB : b > 256 ? 256 : b; }
static int signed_tr(void) { static int v = -1; if (v < 0) { const char *e = getenv("BRISK_SIGNEDTR"); v = e && atoi(e) >= 64 ? atoi(e) : SIGNED_TR; } return v; }
static int signed_chol_blocked(double *P, int ld, int w, const signed char *sg, double dynpiv, int *nrep) {
    double *buf = NULL;
    const int SB_ = signed_sb(w), TR_ = signed_tr();
    if (w >= 1000 && getenv("BRISK_SIGNEDDBG")) { int np_ = 0; for (int c = 0; c < w; c++) np_ += sg[c] > 0;
        fprintf(stderr, "   [signed node: %d columns, %d positive, %d below, block %d, tile %d]\n", w, np_, ld - w, SB_, TR_); }
    if (w > 2 * SB_ && dynpiv > 0) buf = (double *)brisk_try_malloc(sizeof(double) * (size_t)w * SB_);   /* (blocks for the cone solver; the column loop, as before, otherwise) */
    const int sb = buf ? SB_ : w;
    for (int j0 = 0; j0 < w; j0 += sb) {
        const int jb = w - j0 < sb ? w - j0 : sb, j1 = j0 + jb;
        for (int c = j0; c < j1; c++) {
            double *col = P + (size_t)c * ld;
            for (int k2 = j0; k2 < c; k2++) {
                const double *ck = P + (size_t)k2 * ld;
                const double f = ck[c] * sg[k2];
                if (f == 0) continue;
                for (int r = c; r < j1; r++) col[r] -= f * ck[r];
            }
            double d = col[c]; const double sc = sg[c];
            if (!(d * sc > 0)) { if (!(dynpiv > 0)) { free(buf); return 1; } d = sc * dynpiv; (*nrep)++; }
            const double l = sqrt(fabs(d)), il = 1.0 / (l * sc);
            col[c] = l;
            for (int r = c + 1; r < j1; r++) col[r] *= il;
        }
        const int below = w - j1;
        if (below <= 0) continue;
        double *L11 = P + (size_t)j0 * ld + j0, *P21 = P + (size_t)j0 * ld + j1;
        double *P22 = P + (size_t)j1 * ld + j1;
        const double mone = -1.0, one = 1.0;
        if (buf) {
            /* 17 October 2026: the rows below and the trailing update by fixed tiles of SIGNED_TR rows (by tile pairs
             * below the diagonal), on the team of panel_team for a large node; the same arithmetic for any team */
            const int nti = (below + TR_ - 1) / TR_, tn = panel_team((double)below * below * jb);
            int npos = 0, nneg = 0;
            for (int c = 0; c < jb; c++) { if (sg[j0 + c] < 0) nneg++; else npos++; }
            #pragma omp parallel for schedule(static) num_threads(tn) if (tn > 1 && nti > 1)
            for (int t = 0; t < nti; t++) {
                const int r0 = t * TR_, rr = below - r0 < TR_ ? below - r0 : TR_;
                sc_trsm(rr, jb, L11, ld, P21 + r0, ld);
                for (int c = 0; c < jb; c++) if (sg[j0 + c] < 0) { double *col = P21 + (size_t)c * ld + r0; for (int r = 0; r < rr; r++) col[r] = -col[r]; }
                if (npos != jb && nneg != jb) {   /* the positive and the negative columns side by side in buf */
                    int a = 0, b = npos;
                    for (int c = 0; c < jb; c++) memcpy(buf + (size_t)(sg[j0 + c] > 0 ? a++ : b++) * below + r0, P21 + (size_t)c * ld + r0, sizeof(double) * (size_t)rr);
                }
            }
            const int npair = nti * (nti + 1) / 2;
            #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1 && nti > 1)
            for (int q = 0; q < npair; q++) {
                int ti = 0; while ((ti + 1) * (ti + 2) / 2 <= q) ti++;
                const int tj = q - ti * (ti + 1) / 2;
                const int i0 = ti * TR_, ni = below - i0 < TR_ ? below - i0 : TR_;
                const int c0 = tj * TR_, nc = below - c0 < TR_ ? below - c0 : TR_;
                double *C = P22 + (size_t)c0 * ld + i0;
                const double *Pp = npos == jb || nneg == jb ? P21 : buf, *Pn = npos == jb || nneg == jb ? P21 : buf + (size_t)npos * below;
                const int lp = npos == jb || nneg == jb ? ld : below;
                const int kp = nneg == jb ? 0 : npos, kn = npos == jb ? 0 : nneg;
                if (ti == tj) {
                    if (kp) BL(dsyrk_)("L", "N", &ni, &kp, &mone, Pp + i0, &lp, &one, C, &ld);
                    if (kn) BL(dsyrk_)("L", "N", &ni, &kn, &one, Pn + i0, &lp, &one, C, &ld);
                } else {
                    if (kp) BL(dgemm_)("N", "T", &ni, &nc, &kp, &mone, Pp + i0, &lp, Pp + c0, &lp, &one, C, &ld);
                    if (kn) BL(dgemm_)("N", "T", &ni, &nc, &kn, &one, Pn + i0, &lp, Pn + c0, &lp, &one, C, &ld);
                }
            }
            continue;
        }
        sc_trsm(below, jb, L11, ld, P21, ld);
        int npos = 0, nneg = 0;
        for (int c = 0; c < jb; c++) {
            double *col = P21 + (size_t)c * ld;
            if (sg[j0 + c] < 0) { for (int r = 0; r < below; r++) col[r] = -col[r]; nneg++; } else npos++;
        }
        if (npos == jb) BL(dsyrk_)("L", "N", &below, &jb, &mone, P21, &ld, &one, P22, &ld);
        else if (nneg == jb) BL(dsyrk_)("L", "N", &below, &jb, &one, P21, &ld, &one, P22, &ld);
        else {
            int a = 0;
            for (int c = 0; c < jb; c++) if (sg[j0 + c] > 0) memcpy(buf + (size_t)(a++) * below, P21 + (size_t)c * ld, sizeof(double) * (size_t)below);
            BL(dsyrk_)("L", "N", &below, &npos, &mone, buf, &below, &one, P22, &ld);
            a = 0;
            for (int c = 0; c < jb; c++) if (sg[j0 + c] < 0) memcpy(buf + (size_t)(a++) * below, P21 + (size_t)c * ld, sizeof(double) * (size_t)below);
            BL(dsyrk_)("L", "N", &below, &nneg, &one, buf, &below, &one, P22, &ld);
        }
    }
    free(buf);
    return 0;
}

/* (sparsechol-dev) the left-looking step of the column loops of the tiny-pivot mode: col[r] -= f_k P[r + k ld] over
 * the earlier columns k in [k0, c) with f_k = P[c + k ld] != 0, in ascending order, for r in [r0, r1); four columns per
 * pass over col. Each entry receives the same operations in the same order as in the loop column by column (the
 * same bits), with a quarter of the loads and stores of col (the loop was 4 % of the LP pds-20). */
static inline void sc_colupd(double *restrict col, const double *P, int ld, int k0, int c, int r0, int r1) {
    const double *ck[4]; double f[4]; int nk = 0;
    for (int k = k0; k < c; k++) {
        const double *p = P + (size_t)k * ld; const double fk = p[c];
        if (fk == 0) continue;
        ck[nk] = p; f[nk] = fk;
        if (++nk == 4) {
            const double *a0 = ck[0], *a1 = ck[1], *a2 = ck[2], *a3 = ck[3]; const double f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
            for (int r = r0; r < r1; r++) { double t = col[r]; t -= f0 * a0[r]; t -= f1 * a1[r]; t -= f2 * a2[r]; t -= f3 * a3[r]; col[r] = t; }
            nk = 0;
        }
    }
    for (int q = 0; q < nk; q++) { const double *a = ck[q]; const double fq = f[q]; for (int r = r0; r < r1; r++) col[r] -= fq * a[r]; }
}

/* Blocked Cholesky of a column panel (nr x w, leading dimension ld, lower part used) with
 * tiny-pivot replacement (4.20): a pivot that has lost all but tinypiv of its original
 * diagonal d0[c] becomes 1e128 and its column of L is zeroed. Diagonal blocks of nb
 * columns by the checked column loop, the rows below by dtrsm, the trailing columns by one
 * dgemm: BLAS-3 speed instead of the column loop over the whole panel (roa_vdp_d8_I, 4
 * supernodes of up to 2,000 columns: that loop was 38% of the run). Returns the number
 * of replaced pivots.                                                                 */
/* (26 October 2026, the SOCP developer, a test: schol_set_tinyreg(eps) > 0) a tiny pivot replaced by eps times its original
 * diagonal, its column kept, instead of 1e128 with its column zeroed: the factor of a nearby nonsingular matrix, whose
 * difference the caller's refinement against the true operator removes, rather than one that has lost the direction */
/* (4 November 2026, the SOCP developer; ISSUES 822) the setting is per thread: if the panels and tiles of one factorization run on
 * the team's threads, those see 0 and drop the tiny pivots (1e128) that the calling thread regularizes, so the treatment of a
 * pivot can depend on the thread that factors its block. A floor (schol_set_tinyfloor, the caller's regularization delta): every pivot of M + delta I is at least delta in exact
 * arithmetic, so a replacement below it is not a pivot of the matrix (eps times an original diagonal of 1e-9 gave 1e-22, and
 * the column of L below it overflowed). Set by the caller around one factorization at a time */
static _Thread_local double g_tinyreg = 0.0, g_tinyfloor = 0.0;     /* (per thread for now: the shared setting changes the default route's results where tiny pivots fall in the team's blocks; ISSUES 822, to validate) */
void schol_set_tinyreg(double eps) { g_tinyreg = eps; }
void schol_set_tinyfloor(double f) { g_tinyfloor = f; }
/* (3 December 2026, the LP developer) the factor on the tiny-pivot threshold in the blocked routes (panels wider than 96
 * columns, the tile graph, the chains): 10 unless the caller sets another (schol_set_tinywide). With 10 the pivots a
 * factorization replaces depend on how the columns are grouped into supernodes: a column in a node of 97 columns is
 * dropped below 1e-15 of its diagonal, the same column in a node of 96 below 1e-16. The LP method sets 1 (one rule for
 * every column). BRISK_TINYW: the factor, for tests */
static inline double tinywf_(const SChol *S) { static double v = -2; if (v < -1) { const char *e = getenv("BRISK_TINYW"); v = e ? atof(e) : -1; } return v > 0 ? v : S->tinywf > 0 ? S->tinywf : 10.0; }
static inline int tiny_replace(double *d, double dd, double treg, double tfloor) {     /* 1: the column is dropped (1e128), 0: kept */
    if (treg > 0 && dd > 0) { *d = fmax(treg * dd, tfloor); return 0; }
    *d = 1e128; return 1;
}
static int chol_tiny_blocked_f(int nr, int w, double *P, int ld, const double *d0, int d0stride, double tinypiv, unsigned char *tf, double treg, double tfloor);
/* (tf: when not NULL, tf[c] = 1 for each column whose tiny pivot is regularized and kept) */
/* (28 October 2026, the SOCP developer) the rows below a diagonal block by fixed tiles of CT_TR rows and the trailing update
 * by strips of CT_TR columns (each strip's square by dsyrk, the rows below it by one tall dgemm), with diagonal blocks of 128
 * columns, on the team of panel_team: the SOCP solver's dense normal equations are one node, whose single dsyrk per block
 * ran on one thread (H_A_scaling_3072, SOCP: 3,075 columns, 9.7e9 flops a factorization, 0.46 s at 1 thread and 0.42 s at 4).
 * On a dense 3,075 x 3,075 matrix alone: 0.243 s untiled, 0.257 s by the strips at one thread, 0.128 at two, 0.083 at four
 * (6,000: 1.75, 1.61, 0.85, 0.44 s). The tiles depend only on the sizes, so the arithmetic is the same for any team; set for
 * the calling thread by schol_set_cone_tiles (the SOCP solver at any thread count: the same bits at 1 and at 4 threads; the
 * other solvers' factorizations unchanged). BRISK_CONETILES=0: off */
#define CT_TR 128
/* (8 November 2026, the SOCP developer, a test) the block width and the strip width of chol_dyn_tiled and of chol_tiny_blocked_f's tiles: BRISK_CTNB (128), BRISK_CTTR (CT_TR) */
static int ct_nb(void) { static int v = -1; if (v < 0) { const char *e = getenv("BRISK_CTNB"); v = e && atoi(e) >= 16 ? atoi(e) : 128; } return v; }
static int ct_tr(void) { static int v = -1; if (v < 0) { const char *e = getenv("BRISK_CTTR"); v = e && atoi(e) >= 16 ? atoi(e) : CT_TR; } return v; }
static _Thread_local int g_cone_tiles = 0;
void schol_set_cone_tiles(int on) { static int off = -1; if (off < 0) { const char *e = getenv("BRISK_CONETILES"); off = e && atoi(e) == 0; } g_cone_tiles = on && !off; }
static int chol_tiny_blocked_f(int nr, int w, double *P, int ld, const double *d0, int d0stride, double tinypiv, unsigned char *tf, double treg, double tfloor) {
    const int tiles = g_cone_tiles && (double)nr * w * w >= 8.0 * CT_TR * CT_TR * CT_TR;     /* (a fixed size rule: at least a few strips) */
    const int nb = tiles ? ct_nb() : 64, CTR_ = ct_tr();       /* (the strips' products of rank 128: half the passes over the trailing part) */
    int ntiny = 0;
    for (int c0 = 0; c0 < w; c0 += nb) {
        const int b = w - c0 < nb ? w - c0 : nb;
        /* diagonal block: rows c0 .. c0+b, columns c0 .. c0+b (already updated by the
         * earlier blocks) */
        for (int c = c0; c < c0 + b; c++) {
            double *col = P + (size_t)c * ld;
            sc_colupd(col, P, ld, c0, c, c, c0 + b);
            double d = col[c];
            const double dd = fabs(d0[(size_t)c * d0stride]);
            int tiny = 0;
            if (!(d > tinypiv * dd) || !(d > 0)) { ntiny++; tiny = tiny_replace(&d, dd, treg, tfloor); if (!tiny && tf) tf[c] = 1; }
            const double l = sqrt(d), il = 1.0 / l;
            col[c] = l;
            if (tiny) { for (int r = c + 1; r < c0 + b; r++) col[r] = 0; }
            else for (int r = c + 1; r < c0 + b; r++) col[r] *= il;
        }
        const int below = nr - (c0 + b);
        const int tw = w - (c0 + b);
        if (tiles && below > 0) {
            const double mone = -1.0;
            const double *Ld = P + (size_t)c0 * ld + c0, *L1 = P + (size_t)c0 * ld + c0 + b;
            double *L1w = P + (size_t)c0 * ld + c0 + b;
            const int nri = (below + CTR_ - 1) / CTR_;
            const int tn = panel_team((double)below * (tw > 0 ? tw : 1) * b);
            #pragma omp parallel for schedule(static) num_threads(tn) if (tn > 1 && nri > 1)
            for (int I = 0; I < nri; I++) {
                const int r0 = I * CTR_, rh = below - r0 < CTR_ ? below - r0 : CTR_;
                sc_trsm(rh, b, Ld, ld, L1w + r0, ld);
            }
            for (int c = c0; c < c0 + b; c++)
                if (P[(size_t)c * ld + c] >= 1e63) { double *col = P + (size_t)c * ld + c0 + b; for (int r = 0; r < below; r++) col[r] = 0; }
            if (tw > 0) {
                /* by strips of CT_TR columns of the trailing part: strip J's square by dsyrk (lower), all the rows below it
                 * (those below tw included) by one tall dgemm */
                const int ncs = (tw + CTR_ - 1) / CTR_;
                #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1 && ncs > 1)
                for (int J = 0; J < ncs; J++) {              /* (the tallest strips first) */
                    const int q0 = J * CTR_, cw = tw - q0 < CTR_ ? tw - q0 : CTR_;
                    double *C = P + (size_t)(c0 + b + q0) * ld + c0 + b + q0;
                    BL(dsyrk_)("L", "N", &cw, &b, &mone, L1 + q0, &ld, &DONE, C, &ld);
                    const int rest = below - q0 - cw;
                    if (rest > 0) BL(dgemm_)("N", "T", &rest, &cw, &b, &mone, L1 + q0 + cw, &ld, L1 + q0, &ld, &DONE, C + cw, &ld);
                }
            }
            continue;
        }
        if (below > 0) {
            sc_trsm(below, b, P + (size_t)c0 * ld + c0, ld, P + (size_t)c0 * ld + c0 + b, ld);
            /* columns of dropped pivots: exactly zero below (as the column loop gave) */
            for (int c = c0; c < c0 + b; c++)
                if (P[(size_t)c * ld + c] >= 1e63) { double *col = P + (size_t)c * ld + c0 + b; for (int r = 0; r < below; r++) col[r] = 0; }
        }
        if (tw > 0 && below > 0) {
            /* P[c0+b : nr, c0+b : w] -= L[c0+b : nr, c0 : c0+b] L[c0+b : w, c0 : c0+b]':
             * the square part by dsyrk (lower triangle), the rows below w by dgemm */
            const double mone = -1.0;
            const double *L1 = P + (size_t)c0 * ld + c0 + b;
            BL(dsyrk_)("L", "N", &tw, &b, &mone, L1, &ld, &DONE, P + (size_t)(c0 + b) * ld + c0 + b, &ld);
            const int rb = nr - w;
            if (rb > 0)
                BL(dgemm_)("N", "T", &rb, &tw, &b, &mone, P + (size_t)c0 * ld + w, &ld,
                           L1, &ld, &DONE, P + (size_t)(c0 + b) * ld + w, &ld);
        }
    }
    return ntiny;
}

/* (31 October 2026, the SOCP developer; ISSUES 809, the owner's SOCP benchmark: portfolio models) a whole panel (nr x w, its
 * w x w diagonal block and the nr - w rows below) of uniform sign with dynamic pivots by the fixed tiles of
 * chol_tiny_blocked_f: the diagonal blocks of 128 columns by the column loop (a pivot that is not positive replaced by
 * piv, as in chol_dyn_block), the rows below by row tiles of CT_TR (dtrsm), the trailing part by column strips of CT_TR
 * (dsyrk on each strip's square, one dgemm below it), the tiles on the panel team. Before, such a node was one dpotrf and
 * one dtrsm on one thread (OpenBLAS runs on one thread during a solve): the dense root of a factor-model portfolio's full
 * system (P007, SOCP: 6 s of panels a factorization run at one core's speed at four threads). The tiles do not depend
 * on the team, so the bits are the same at any thread count. Returns the number of replaced pivots. */
#define CT_RH 256
static int g_pantl = -1;
static int chol_dyn_tiled(int nr, int w, double *P, int ld, double piv, int rtile) {
    const int nb = ct_nb(), CTR_ = ct_tr(); int nrep = 0;
    const double mone = -1.0;
    for (int c0 = 0; c0 < w; c0 += nb) {
        const int b = w - c0 < nb ? w - c0 : nb;
        for (int c = c0; c < c0 + b; c++) {
            double *col = P + (size_t)c * ld;
            sc_colupd(col, P, ld, c0, c, c, c0 + b);
            double d = col[c];
            if (!(d > 0)) { d = piv; nrep++; }
            const double l = sqrt(d), il = 1.0 / l;
            col[c] = l;
            for (int r = c + 1; r < c0 + b; r++) col[r] *= il;
        }
        const int below = nr - (c0 + b), tw = w - (c0 + b);
        if (below <= 0) continue;
        const double *Ld = P + (size_t)c0 * ld + c0, *L1 = P + (size_t)c0 * ld + c0 + b;
        double *L1w = P + (size_t)c0 * ld + c0 + b;
        const int nri = (below + CTR_ - 1) / CTR_;
        const int tn = panel_team((double)below * (tw > 0 ? tw : 1) * b);
        #pragma omp parallel for schedule(static) num_threads(tn) if (tn > 1 && nri > 1)
        for (int I = 0; I < nri; I++) {
            const int r0 = I * CTR_, rh = below - r0 < CTR_ ? below - r0 : CTR_;
            sc_trsm(rh, b, Ld, ld, L1w + r0, ld);
        }
        if (tw > 0) {
            const int ncs = (tw + CTR_ - 1) / CTR_;
            /* (25 November 2026, a helper of the SOCP developer) the trailing update by tiles of a strip's columns and CT_RH of its rows
             * below the strip's diagonal block (the block itself by dsyrk with the first), not by whole strips: the strips (tw / 128 of
             * them, 6, 5, ..., 1 in the blocks of an 876-column node) left threads idle in every block, the panels of the nonnegative least
             * squares SOCPs' large separators at about two thirds of the team's rate. Each entry receives the same product of the block's
             * columns, but OpenBLAS's sums differ in the last bits when a product's rows are cut, so only for the SOCP solver's full
             * system (rtile: schol_set_cone_tiling; the QP solver's factorizations keep their strips and their bits); the tiles follow
             * from the node's sizes alone, the same bits at any thread count. BRISK_CONEPANTILES=0: the strips (a test switch) */
            if (g_pantl < 0) { const char *e = getenv("BRISK_CONEPANTILES"); g_pantl = e ? atoi(e) : 1; }
            int *tp_ = g_pantl && rtile ? (int *)malloc(sizeof(int) * (size_t)(ncs + 1)) : NULL;
            if (tp_) {
                tp_[0] = 0;
                for (int J = 0; J < ncs; J++) { const int q0 = J * CTR_, cw = tw - q0 < CTR_ ? tw - q0 : CTR_, rest = below - q0 - cw;
                    tp_[J + 1] = tp_[J] + (rest > 0 ? (rest + CT_RH - 1) / CT_RH : 1); }
                const int ntl = tp_[ncs];
                #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1 && ntl > 1)
                for (int t = 0; t < ntl; t++) {
                    int J = 0; while (tp_[J + 1] <= t) J++;
                    const int i = t - tp_[J], q0 = J * CTR_, cw = tw - q0 < CTR_ ? tw - q0 : CTR_, rest = below - q0 - cw;
                    double *C = P + (size_t)(c0 + b + q0) * ld + c0 + b + q0;
                    if (i == 0) BL(dsyrk_)("L", "N", &cw, &b, &mone, L1 + q0, &ld, &DONE, C, &ld);
                    const int ra = i * CT_RH, rh = rest - ra < CT_RH ? rest - ra : CT_RH;
                    if (rh > 0) BL(dgemm_)("N", "T", &rh, &cw, &b, &mone, L1 + q0 + cw + ra, &ld, L1 + q0, &ld, &DONE, C + cw + ra, &ld);
                }
                free(tp_);
            } else {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1 && ncs > 1)
            for (int J = 0; J < ncs; J++) {
                const int q0 = J * CTR_, cw = tw - q0 < CTR_ ? tw - q0 : CTR_;
                double *C = P + (size_t)(c0 + b + q0) * ld + c0 + b + q0;
                BL(dsyrk_)("L", "N", &cw, &b, &mone, L1 + q0, &ld, &DONE, C, &ld);
                const int rest = below - q0 - cw;
                if (rest > 0) BL(dgemm_)("N", "T", &rest, &cw, &b, &mone, L1 + q0 + cw, &ld, L1 + q0, &ld, &DONE, C + cw, &ld);
            }
            }
        }
    }
    return nrep;
}

static inline int fstop_now(SChol *S) {
    if ((brisk_flag_get(S->stopf)) || (S->deadline > 0 && omp_get_wtime() > S->deadline)) { S->stopped = 1; return 1; }
    return S->stopped;
}
void schol_set_stop(SChol *S, const volatile int *f, double deadline) { S->stopf = f; S->deadline = deadline; }
int schol_stopped(const SChol *S) { return S->stopped; }
static int snp_on(void); static void snp_mark(SChol *S, int k);     /* (BRISK_SNPROF, below fnode) */
static int schol_factor_ll(SChol *S, double shift) {
    S->stopped = 0;
    if (g_fstat < 0) g_fstat = getenv("BRISK_FSTAT") != NULL;
    if (g_small_upd == (size_t)-1) { const char *e = getenv("BRISK_SMALLUPD"); g_small_upd = e ? (size_t)atol(e) : 0; }
    if (!S->relidx) S->relidx = sx(sizeof(int) * (S->m + 1));
    const int ns = S->ns;
    S->mval_ok = 0;
    sc_ensure(S);
    if (S->inplace && (S->tinypiv <= 0 || sc_save_diag0(S))) {
        /* the caller refills the values before every factorization */
        if (S->pan && S->pan != S->pmat) free(S->pan);
        S->pan = S->pmat;
    } else {
        sc_drop_moff(S);
        if (!S->pan || S->pan == S->pmat) S->pan = sxm(sizeof(double) * (S->pansz ? S->pansz : 1));
        if (!S->pan) { fprintf(stderr, "brisk: out of memory (the copy of a sparse factor, %.1f GB)\n", 8.0 * (double)S->pansz / 1e9); schol_oom(); }
        for (size_t a = 0; a < S->pansz; a += (size_t)1 << 18) {      /* (by chunks, the stop seen between them) */
            if (fstop_now(S)) return 1;
            memcpy(S->pan + a, S->pmat + a, sizeof(double) * (S->pansz - a < ((size_t)1 << 18) ? S->pansz - a : ((size_t)1 << 18))); }
    }
    for (int k = 0; k <= ns; k++) { S->snhead[k] = -1; S->snptr[k] = 0; }
    const int snp_ = snp_on();
    for (int k = 0; k < ns; k++) {
        if (snp_) snp_mark(S, k);
        if (fstop_now(S)) return 1;
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const int *rw = S->prow + S->prp[k];
        double *Pk = S->pan + S->pbase[k];
        if (shift != 0)
            for (int cc = 0; cc < w; cc++) {
                double *d = &Pk[(size_t)cc * nr + cc];
                *d += shift * (fabs(*d) > 0 ? fabs(*d) : 1.0);
            }
        for (int q = 0; q < nr; q++) S->relind[rw[q]] = q;
        /* updates from earlier supernodes */
        for (int j = S->snhead[k]; j != -1; ) {
            const int jnext = S->snnext[j];
            const int nrj = S->pnr[j], wj = S->ss[j + 1] - S->ss[j];
            const int *rwj = S->prow + S->prp[j];
            int p = S->snptr[j];
            int a = 0;
            /* (1 November 2026, the SOCP developer; the owner's QP benchmark) a one-column source into a one-column target, with
             * schol_set_small_first: the column's entries straight into the target, the arithmetic of the loop at small_upd
             * below (the same products in the same order: the same bits) without its staging (the relative indices, the
             * buffer's size, the signs' scan, the search of the target's rows). The QP's normal equations of a sparse MPC plant
             * (the quadrotor, 332 variables: 252 unknowns in 240 supernodes) have about 7 multiply-adds an update, and the
             * staging cost about 150 instructions an update, 2/3 of the factorization */
            if (w == 1 && wj == 1 && S->smallfirst > 0 && nrj - p <= S->smallfirst) {
                const double *U = S->pan + S->pbase[j] + p;
                const double u = (S->sgn && S->sgn[S->ss[j]] < 0) ? U[0] * S->sgn[S->ss[j]] : U[0];
                const int tq = nrj - p;
                if (g_fstat) { g_nupd++; g_updfl += 2.0 * tq; if (tq < 256) g_nsmall++; }
                if (u != 0) { const int *restrict rr = rwj + p; const int *restrict rl = S->relind; for (int q = 0; q < tq; q++) Pk[rl[rr[q]]] -= u * U[q]; }
                a = 1;
                goto advance;
            }
            while (p + a < nrj && rwj[p + a] < S->ss[k + 1]) a++;
            const int tot = nrj - p;
            if (a > 0 && g_fstat) { g_nupd++; g_updfl += 2.0 * tot * a * wj; if (tot * a < 256) g_nsmall++; }
            if (a > 0) {
                size_t need = (size_t)tot * a;
                if (need > S->updcap) S->upd = sxgrow(S->upd, &S->updcap, need);
                const double *U = S->pan + S->pbase[j] + p;          /* (tot x wj), ld = nrj */
                int neg = 0;
                if (S->sgn) for (int c = 0; c < wj; c++) if (S->sgn[S->ss[j] + c] < 0) { neg = 1; break; }
                /* contiguous target (rows and columns land on consecutive panel positions,
                 * common after the postorder): one dgemm straight into the panel, no scatter
                 * (the scatter cost 60% of the dgemm time on the TSSOS Schur patterns) */
                /* (1 November 2026, the SOCP developer; the owner's QP benchmark) with schol_set_small_first, a small update by the loop
                 * below before the contiguous target's library product: the QP's normal equations of a sparse MPC plant (the
                 * quadrotor, 2,572 variables) have 1,914 supernodes for 1,932 unknowns, about 19,000 updates a factorization, most
                 * of a few multiply-adds and contiguous; each was a dgemm call with its buffer lock (half of the solve's
                 * instructions in OpenBLAS's call overhead and its mutex). Each entry gets the source columns' products in turn */
                if (S->smallfirst > 0 && (size_t)tot * a * wj <= (size_t)S->smallfirst) goto small_upd;
                {
                    const int r0 = S->relind[rwj[p]], c0 = rwj[p];
                    int contig = (rwj[p + a - 1] == c0 + a - 1);
                    for (int q = 1; contig && q < tot; q++) contig = S->relind[rwj[p + q]] == r0 + q;
                    if (contig && !neg) {
                        const double mone = -1.0;
                        BL(dgemm_)("N", "T", &tot, &a, &wj, &mone, U, &nrj, U, &nrj, &DONE, Pk + (size_t)(c0 - j0) * nr + r0, &nr);
                        goto advance;
                    }
                    if (contig) {
                        /* 4.22: signed source (quasi-definite bordered system): U S U_top' straight
                         * into the panel as well, with the top rows sign-scaled */
                        size_t nw = (size_t)a * wj;
                        if (nw > S->swcap) S->sw = sxgrow(S->sw, &S->swcap, nw);
                        for (int c = 0; c < wj; c++) {
                            const double sc = S->sgn[S->ss[j] + c];
                            for (int r = 0; r < a; r++) S->sw[r + (size_t)c * a] = sc * U[r + (size_t)c * nrj];
                        }
                        const double mone = -1.0;
                        BL(dgemm_)("N", "T", &tot, &a, &wj, &mone, U, &nrj, S->sw, &a, &DONE, Pk + (size_t)(c0 - j0) * nr + r0, &nr);
                        goto advance;
                    }
                }
                /* small update: straight into the panel (no dgemm call, no buffer); on the
                 * TSSOS Schur patterns 70% of the updates have tot * a < 256 */
                if ((size_t)tot * a * wj <= g_small_upd) {
                  small_upd: ;
                    int *restrict ri = S->relidx;
                    for (int q = 0; q < tot; q++) ri[q] = S->relind[rwj[p + q]];
                    for (int cc = 0; cc < a; cc++) {
                        double *restrict dst = Pk + (size_t)(rwj[p + cc] - j0) * nr;
                        for (int c = 0; c < wj; c++) {
                            const double *restrict col = U + (size_t)c * nrj;
                            const double u = neg ? col[cc] * S->sgn[S->ss[j] + c] : col[cc];
                            if (u == 0) continue;
                            for (int q = cc; q < tot; q++) dst[ri[q]] -= u * col[q];
                        }
                    }
                    goto advance;
                }
                if (!neg) BL(dgemm_)("N", "T", &tot, &a, &wj, &DONE, U, &nrj, U, &nrj, &DZERO, S->upd, &tot);
                else {
                    /* U S U_top': the top a rows scaled by the column signs */
                    size_t nw = (size_t)a * wj;
                    if (nw > S->swcap) S->sw = sxgrow(S->sw, &S->swcap, nw);
                    for (int c = 0; c < wj; c++) {
                        const double sc = S->sgn[S->ss[j] + c];
                        for (int r = 0; r < a; r++) S->sw[r + (size_t)c * a] = sc * U[r + (size_t)c * nrj];
                    }
                    BL(dgemm_)("N", "T", &tot, &a, &wj, &DONE, U, &nrj, S->sw, &a, &DZERO, S->upd, &tot);
                }
                for (int cc = 0; cc < a; cc++) {
                    const int lc = rwj[p + cc] - j0;                 /* local column in k */
                    double *dst = Pk + (size_t)lc * nr;
                    const double *src = S->upd + (size_t)cc * tot;
                    for (int q = cc; q < tot; q++) dst[S->relind[rwj[p + q]]] -= src[q];
                }
            }
            advance:
            /* advance this source to its next target supernode */
            S->snptr[j] = p + a;
            if (S->snptr[j] < nrj) {
                int t = S->snof[rwj[S->snptr[j]]];
                S->snnext[j] = S->snhead[t];
                S->snhead[t] = j;
            }
            j = jnext;
        }
        /* factor the panel */
        int neg = 0;
        if (S->sgn) for (int c = 0; c < w; c++) if (S->sgn[j0 + c] < 0) { neg = 1; break; }
        int rest = nr - w;
        if (!neg && S->tinypiv > 0) {
            /* unblocked column Cholesky of the panel with tiny-pivot replacement (Wright's
             * trick for degenerate IPM normal equations): a pivot that has lost all but
             * tinypiv of its original diagonal becomes 1e128, its column of L ~ 0 */
            const double *P0 = S->pmat + S->pbase[k];
            const int ip0 = S->pan == S->pmat;           /* (in place: the saved diagonals) */
            /* blocked for wide panels; its pivots carry more cancellation noise (blocked
             * sums), so the drop threshold sits 10x higher (at 1e-14 the drop decisions were
             * noise: attr_lorenz_d8_I 36 -> 75 iterations) */
            if (w > 96) S->ntiny += chol_tiny_blocked_f(nr, w, Pk, nr, ip0 ? S->dg0 + j0 : P0, ip0 ? 1 : nr + 1, tinywf_(S) * S->tinypiv, S->tflag ? S->tflag + j0 : NULL, S->tinyreg, S->tinyfloor);
            else
            for (int c = 0; c < w; c++) {
                double *col = Pk + (size_t)c * nr;
                sc_colupd(col, Pk, nr, 0, c, c, nr);
                double d = col[c];
                const double d0 = fabs(ip0 ? S->dg0[j0 + c] : P0[(size_t)c * nr + c]);
                if (!(d > S->tinypiv * d0) || !(d > 0)) { S->ntiny++; if (tiny_replace(&d, d0, S->tinyreg, S->tinyfloor)) for (int r = c + 1; r < nr; r++) col[r] = 0; else if (S->tflag) S->tflag[j0 + c] = 1; }
                const double l = sqrt(d), il = 1.0 / l;
                col[c] = l;
                for (int r = c + 1; r < nr; r++) col[r] *= il;
            }
        } else if (!neg) {
            if (panel_potrf_dyn(S, Pk, nr, w, &S->sw, &S->swcap)) return 1;
            if (rest > 0)
                sc_trsm(rest, w, Pk, nr, Pk + w, nr);
        } else if (panel_sign_uniform(S, j0, w) < 0) {
            /* all columns negative: -P = L L' by dpotrf on the negated panel gives the same
             * factor as the signed column loop (l_cc = sqrt(|d|), L_rc = -P_rc / l_cc), at
             * the BLAS rate (the loop made the bordered factorization 2.3x slower) */
            for (int c = 0; c < w; c++) { double *col = Pk + (size_t)c * nr; for (int r = c; r < nr; r++) col[r] = -col[r]; }
            if (panel_potrf_dyn(S, Pk, nr, w, &S->sw, &S->swcap)) return 1;
            if (rest > 0) sc_trsm(rest, w, Pk, nr, Pk + w, nr);
        } else {
            /* signed column Cholesky of the whole panel: l_cc = sqrt(|d|), sign prescribed */
            /* diagonal block by the column loop, the rows below by one dtrsm and a column
             * sign scaling: P21 = L21 S L11' gives L21 = P21 L11^{-T} S */
            { int nrep = 0; if (signed_chol_blocked(Pk, nr, w, S->sgn + j0, S->dynpiv, &nrep)) return 1; S->ndyn += nrep; }
            if (rest > 0) {
                /* L11 (lower part of the diagonal block) copied to a square buffer */
                size_t nw = (size_t)w * w;
                if (nw > S->swcap) S->sw = sxgrow(S->sw, &S->swcap, nw);
                double *T = S->sw;
                for (int c = 0; c < w; c++)
                    for (int r = 0; r < w; r++) T[r + (size_t)c * w] = r < c ? 0.0 : Pk[r + (size_t)c * nr];
                sc_trsm(rest, w, T, w, Pk + w, nr);
                for (int c = 0; c < w; c++) {
                    const double sc = S->sgn[j0 + c];
                    if (sc < 0) { double *col = Pk + (size_t)c * nr + w; for (int r = 0; r < rest; r++) col[r] = -col[r]; }
                }
            }
        }
        S->snptr[k] = w;
        if (w < nr) {
            int t = S->snof[rw[w]];
            S->snnext[k] = S->snhead[t];
            S->snhead[t] = k;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------------------
 * 4.24: tree- and node-parallel supernodal factorization, bitwise independent of the
 * number of threads.
 *
 * The arithmetic is fixed by the structure alone:
 *  - every target supernode receives the updates of its sources in increasing source
 *    order (static lists built once per pattern), in row blocks of FB_RB local rows;
 *  - panels wider than FB_NB are factored by a tiled right-looking Cholesky with FB_NB
 *    column tiles and FB_RB-row chunks.
 * Scheduling (which thread runs which unit, and when) never changes a single operation:
 * independent subtrees run concurrently, and a large node's row blocks and tiles run as
 * OpenMP tasks. BLAS runs single-threaded inside.
 * ------------------------------------------------------------------------------------ */
static int FB_RB = 256, FB_NB = 128, g_fcb = -1;
#define FSRC_PAIR 64.0   /* (10 December 2026) a row tile's call against a copy's entry, in time (fnode_body's chunked copies) */
#define FSRC_CH 8   /* 17 October 2026: FB_RB 512 -> 256 with the column tiles of fnode (FB_CB) */   /* fixed per run (BRISK_FRB, BRISK_FNB): they define the arithmetic */
#if defined(__APPLE__) || defined(BRISK_NO_OPENBLAS)
static void (*const BL(openblas_set_num_threads))(int) = 0;
static int (*const BL(openblas_get_num_threads))(void) = 0;
#else
extern void BL(openblas_set_num_threads)(int) __attribute__((weak));
extern int BL(openblas_get_num_threads)(void) __attribute__((weak));
#endif
typedef struct FScr_ { int *relind; double *upd; size_t updcap; double *sw; size_t swcap; double *ib; size_t ibcap; double *br; size_t brcap; double *bc; size_t bccap; double *ism; size_t ismcap; int *ri; size_t ricap; } FScr;
static int g_fpar = -1;             /* (the settings below read once) */
static double g_fcut = -1;
/* the scratch of the calling thread: its number in the team of the object's own parallel region; outside one (a caller's
 * team, of which only this thread uses the object) the first */
static FScr *fscr_get(const SChol *S) {
    struct SWk *W = S->wk;
#ifdef _OPENMP
    /* (23 November 2026, the SOCP developer) the number in the innermost team of more than one thread: a region that a node opens
     * with one thread (num_threads(1), or an if clause that is false) inside the tree's team renumbers its thread 0, and every
     * thread of the team then took the master's scratch: a segmentation fault in fnode_upd_v under the tree-parallel factorization
     * (image denoising P174, SOCP, through the library, where nested regions are on) */
    int t = 0;
    for (int lv = omp_get_level(); lv >= 1; lv--) if (omp_get_team_size(lv) > 1) { t = omp_get_ancestor_thread_num(lv); break; }
    return &W->fscr[t < W->nfscr ? t : 0];
#else
    return &W->fscr[0];
#endif
}
static void fscr_free(struct SWk *W) {
    for (int t = 0; t < W->nfscr; t++) { free(W->fscr[t].relind); free(W->fscr[t].upd); free(W->fscr[t].sw); free(W->fscr[t].ib); free(W->fscr[t].br); free(W->fscr[t].bc); free(W->fscr[t].ism); free(W->fscr[t].ri); }
    free(W->fscr); W->fscr = NULL; W->nfscr = 0; W->fscr_m = 0;
}
static int fscr_ensure(const SChol *S, int nt, int m) {
    struct SWk *W = S->wk;
    if (nt > W->nfscr || m > W->fscr_m) {
        const int nn = nt > W->nfscr ? nt : W->nfscr, mm = m > W->fscr_m ? m : W->fscr_m;
        fscr_free(W);
        W->fscr = sx(sizeof(FScr) * nn);
        if (!W->fscr) return 0;              /* (8 December 2026: inside a parallel region a failure returns, schol_oom) */
        W->nfscr = nn; W->fscr_m = mm;
        int ok = 1;
        for (int t = 0; t < W->nfscr; t++) if (!(W->fscr[t].relind = sx(sizeof(int) * (W->fscr_m + 1)))) ok = 0;
        if (!ok) { fscr_free(W); return 0; }
    }
    return 1;
}
static double *fscr_buf(double **b, size_t *cap, size_t need) {
    if (need > *cap) *b = sxgrow(*b, cap, need);
    return *b;
}
/* static structure: update lists, supernodal tree, work */
static void sc_build_tree(SChol *S) {
    const int ns = S->ns;
    int *cnt = sx(sizeof(int) * (ns + 1));
    for (int j = 0; j < ns; j++) {
        const int wj = S->ss[j + 1] - S->ss[j], nrj = S->pnr[j];
        const int *rw = S->prow + S->prp[j];
        for (int p = wj; p < nrj; ) { const int t = S->snof[rw[p]]; int a = 0; while (p + a < nrj && rw[p + a] < S->ss[t + 1]) a++; cnt[t]++; p += a; }
    }
    S->ul_ptr = sx(sizeof(int) * (ns + 1));
    for (int k = 0; k < ns; k++) S->ul_ptr[k + 1] = S->ul_ptr[k] + cnt[k];
    const int nu = S->ul_ptr[ns];
    S->ul_j = sx(sizeof(int) * (nu + 1)); S->ul_p = sx(sizeof(int) * (nu + 1)); S->ul_a = sx(sizeof(int) * (nu + 1));
    for (int k = 0; k < ns; k++) cnt[k] = S->ul_ptr[k];
    S->spar = sx(sizeof(int) * (ns + 1)); S->sfd = sx(sizeof(int) * (ns + 1));
    S->swk = sx(sizeof(double) * (ns + 1)); S->ssub = sx(sizeof(double) * (ns + 1));
    for (int j = 0; j < ns; j++) {
        const int wj = S->ss[j + 1] - S->ss[j], nrj = S->pnr[j];
        const int *rw = S->prow + S->prp[j];
        S->spar[j] = nrj > wj ? S->snof[rw[wj]] : -1;
        for (int p = wj; p < nrj; ) {
            const int t = S->snof[rw[p]]; int a = 0;
            while (p + a < nrj && rw[p + a] < S->ss[t + 1]) a++;
            const int u = cnt[t]++;
            S->ul_j[u] = j; S->ul_p[u] = p; S->ul_a[u] = a;
            S->swk[t] += 2.0 * (double)(nrj - p) * a * wj;        /* update flops into t */
            p += a;
        }
        S->swk[j] += (double)wj * wj * wj / 3.0 + (double)(nrj - wj) * wj * wj;
    }
    for (int k = 0; k < ns; k++) S->sfd[k] = k;
    for (int k = 0; k < ns; k++) { S->ssub[k] += S->swk[k]; if (S->spar[k] >= 0) { S->ssub[S->spar[k]] += S->ssub[k]; if (S->sfd[k] < S->sfd[S->spar[k]]) S->sfd[S->spar[k]] = S->sfd[k]; } }
    free(cnt);
}
/* updates of target k from all its sources, restricted to local rows [R0, R1) */
#define SMALL_CB 256
#define BATCH_K 512
static double g_batchd = 0.9;
static double g_batchd4 = -1.0;     /* (2 November 2026, a test: BRISK_BATCHD4, the share of the tile a source of at most 4 columns must cover to be batched; 0.08) */
static int g_lpsmall = -1;
static int g_batchw = -1;       /* (18 October 2026, LP/SOCP: the widest source batched, cone solver only; BRISK_BATCHW, 4 as before) */
static int g_ftime = -1; static double g_ft[6], g_pansz_dbg, g_ftd[2], g_ftb[3], g_ftsm[4];   /* (g_ftd: thread seconds of fnode_dag's trsm and gemm tasks) */   /* BRISK_FTIME: seconds in the update products, their scatter, the panel factor */
static double g_fts[5][8];      /* (BRISK_FTIME=2, a test print: the updates by the source's width, up to 1, 4, 16, 64, more: the general path's products and scatter (seconds), its count, its scattered entries; the contiguous path's seconds and count) */
static inline int fts_cls(int w) { return w <= 1 ? 0 : w <= 4 ? 1 : w <= 16 ? 2 : w <= 64 ? 3 : 4; }
void schol_ftime_print(void) { if (g_ftime > 1) for (int b = 0; b < 5; b++) printf("   [sparse factor, sources of width class %d: products %.2fs, scatter %.2fs, %.3g updates, %.3g entries scattered; straight into the target %.2fs, %.3g updates; multiply-adds %.3g and %.3g]\n", b, g_fts[b][0], g_fts[b][1], g_fts[b][2], g_fts[b][3], g_fts[b][4], g_fts[b][5], g_fts[b][6], g_fts[b][7]); if (g_ftime > 0 && g_ftsm[2] + g_ftsm[3] > 0) printf("   [sparse factor, the sequential tree: %.0f nodes of work below 1e8 %.2fs, %.0f others %.2fs (wall)]\n", g_ftsm[2], g_ftsm[0], g_ftsm[3], g_ftsm[1]); if (g_ftime > 0) printf("   [sparse factor: the batched sources %.2fs, their products %.2fs, %.3g flops]\n", g_ftb[0], g_ftb[1], g_ftb[2]); if (g_ftime > 0) printf("   [sparse factor: update products %.2fs, scatter %.2fs, panels %.2fs (thread seconds; the task graph: trsm %.2fs, gemm %.2fs); wall: the calls %.2fs, their parallel regions %.2fs, the copy of the values %.2fs; pansz %.3g]\n", g_ft[0], g_ft[1], g_ft[2], g_ftd[0], g_ftd[1], g_ft[3], g_ft[4], g_ft[5], g_pansz_dbg); }
static void fnode_upd_v(SChol *S, int k, int R0, int R1, int C0, int C1, FScr *w, int ua, int ub, double *Pt);
static void fnode_upd_r(SChol *S, int k, int R0, int R1, int C0, int C1, FScr *w, int ua, int ub, double *Pt) { fnode_upd_v(S, k, R0, R1, C0, C1, w, ua, ub, Pt); }
static void fnode_upd(SChol *S, int k, int R0, int R1, int C0, int C1, FScr *w) { fnode_upd_r(S, k, R0, R1, C0, C1, w, S->ul_ptr[k], S->ul_ptr[k + 1], S->pan + S->pbase[k]); }
/* the update of node k's rows [R0, R1) and columns [C0, C1) by its sources ua .. ub - 1, subtracted from Pt (the node's
 * layout: nr x w, ld nr) */
static void fnode_upd_v(SChol *S, int k, int R0, int R1, int C0, int C1, FScr *w, int ua, int ub, double *Pt) {
    if (fstop_now(S)) return;                          /* (stopped: the factorization is abandoned, its tiles skipped) */
    if (g_ftime < 0) g_ftime = getenv("BRISK_FTIME") ? atoi(getenv("BRISK_FTIME")) : 0;
    if (g_batchw < 0) { const char *e = getenv("BRISK_BATCHW"); g_batchw = e ? atoi(e) : 64; e = getenv("BRISK_BATCHD"); g_batchd = e ? atof(e) : 0.9; }
    if (g_batchd4 < 0) { const char *e = getenv("BRISK_BATCHD4"); g_batchd4 = e ? atof(e) : 0.08; }
    const int j0 = S->ss[k], nr = S->pnr[k];
    const int *rw = S->prow + S->prp[k];
    double *Pk = Pt;
    int *relind = w->relind;
    for (int q = 0; q < nr; q++) relind[rw[q]] = q;
    const double mone = -1.0;
    int *small = NULL, nsmall = 0, *batch = NULL, nbatch = 0, nbcols = 0;
    const int wk = S->ss[k + 1] - j0;
    const int nloop = ub - ua;
    for (int t_ = 0; t_ < nloop; t_++) {
        const int u = ua + t_;
        const int j = S->ul_j[u], p = S->ul_p[u], a = S->ul_a[u];
        const int nrj = S->pnr[j], wj = S->ss[j + 1] - S->ss[j], tot = nrj - p;
        const int *rwj = S->prow + S->prp[j] + p;           /* rows of the source from p */
        const double *U = S->pan + S->pbase[j] + p;          /* (tot x wj), ld = nrj */
        /* source rows whose target rows fall in [R0, R1): relind[rwj[q]] increases with q */
        int lo = 0, hi = tot, q0, q1;
        {
            while (lo < hi) { const int mid = (lo + hi) >> 1; if (relind[rwj[mid]] < R0) lo = mid + 1; else hi = mid; }
            q0 = lo;
            hi = tot;
            while (lo < hi) { const int mid = (lo + hi) >> 1; if (relind[rwj[mid]] < R1) lo = mid + 1; else hi = mid; }
            q1 = lo;
        }
        const int nq = q1 - q0;
        if (nq <= 0) continue;
        /* 17 October 2026: the target columns [C0, C1) only (fnode tiles the update by rows and columns): the
         * source columns cc0 .. cc1 land there (rwj ascending), and rows above cc0 add nothing to them */
        int cc0 = 0, cc1 = a;
        /* (25 November 2026, the SOCP developer; schol_set_cone_tiling) a tile of rows [R0, R1) has no entry of the lower triangle in a
         * target column at or right of R1: the products stop at the column before the tile's last row. Without it a tile of the node's
         * diagonal block computed the whole rectangle of every source's columns, the part above the diagonal wasted, and the first
         * tiles took about three times as long as the others (nonnegative least squares on a 180 x 180 image, SOCP: a node of 1,586
         * rows and 504 columns, eight tiles of 256 rows, the two diagonal ones 0.011 and 0.008 s against 0.002-0.004 s); the scatter
         * already kept only the lower part. The entries computed and their sums are those of before */
        const int C1e = S->conetile && R1 < C1 ? R1 : C1;
        if (C0 > 0 || C1e < wk) {
            lo = 0; hi = a; while (lo < hi) { const int mid = (lo + hi) >> 1; if (rwj[mid] - j0 < C0) lo = mid + 1; else hi = mid; }
            cc0 = lo; hi = a; while (lo < hi) { const int mid = (lo + hi) >> 1; if (rwj[mid] - j0 < C1e) lo = mid + 1; else hi = mid; }
            cc1 = lo;
            if (cc1 <= cc0) continue;
        }
        int neg = 0;
        if (S->sgn) for (int c = 0; c < wj; c++) if (S->sgn[S->ss[j] + c] < 0) { neg = 1; break; }
        const double *V = U; int ldv = nrj;
        if (neg) {
            double *sw = fscr_buf(&w->sw, &w->swcap, (size_t)a * wj);
            if (!sw) { S->stopped = 1; return; }      /* (8 December 2026, ISSUES 978: an allocation failed in a parallel region, schol_oom: the factorization stops, schol_factor raises it) */
            for (int c = 0; c < wj; c++) {
                const double sc = S->sgn[S->ss[j] + c];
                for (int r = 0; r < a; r++) sw[r + (size_t)c * a] = sc * U[r + (size_t)c * nrj];
            }
            V = sw; ldv = a;
        }
        const int r0f = relind[rwj[q0]], c0 = rwj[0];
        int contig = (rwj[a - 1] == c0 + a - 1) && (relind[rwj[q1 - 1]] == r0f + nq - 1);
        const int q0c = q0 > cc0 ? q0 : cc0, nqc = q1 - q0c, ac = cc1 - cc0;     /* the tile's rows and columns */
        if (nqc <= 0) continue;
        const int r0 = relind[rwj[q0c]];
        /* a source of a few columns that is dense into the target tile: its columns go to a batch
         * and the whole batch is one dgemm (a dense block of order w fed by thousands of rows of
         * the data: 20,000 rank-one updates of a 200 x 200 block cost 0.2 s as scatter or as
         * dgemm with k = 1, and 0.01 s as one product) */
        if (wj <= g_batchw && ((S->dynpiv > 0 && !S->lpdyn) || (S->conesmall & 2)) && a >= 8 && nq >= 8 && (wj <= 4 || contig) && (C1 - C0 < wk ? (double)ac * nq >= (wj <= 4 ? g_batchd4 : g_batchd) * (double)(C1e - C0) * (R1 - R0) : (double)a * nq >= (wj <= 4 ? g_batchd4 : g_batchd) * (double)wk * (R1 - R0))) {
            if (!batch) { batch = (int *)fscr_buf(&w->ib, &w->ibcap, 4 * (size_t)(S->ul_ptr[k + 1] - S->ul_ptr[k]) + 8); if (!batch) { S->stopped = 1; return; } }
            batch[4 * nbatch] = u; batch[4 * nbatch + 1] = q0; batch[4 * nbatch + 2] = q1; batch[4 * nbatch + 3] = 0;
            nbatch++; nbcols += wj;
            continue;
        }
        /* (25 October 2026, LP) the LP method's factorizations: a source of at most g_lpsmall columns straight into the
         * target as the cone solver's small sources below (the tile's columns only), without the library's product:
         * rmatr200-p5's dual form (LP) has 24,750 nodes, most of one or two columns, and each product with beta = 0
         * zeroed its block (OpenBLAS's dgemm_beta: 17 % of the run's instructions, more than the products' kernel) and
         * took the library's buffer lock. Each source is still subtracted from the target in turn (the order of the
         * sources): the cone solver's batches, which sum many sources' products before subtracting them (one product),
         * were tried for the LP and cost accuracy near the end, where a large update cancels the target and the small
         * ones summed with it are lost (rail01, rail02, neos-5052403-cygnet, LPs: OPTIMAL -> SOLVED TO REDUCED ACCURACY;
         * rmatr200-p5's factorizations 0.70 -> 0.46 s). BRISK_LPSMALL (4; 0 = the products as before) */
        if (S->lpsmall && S->tinypiv > 0 && (!(S->dynpiv > 0) || S->lpdyn)) {
            if (g_lpsmall < 0) { const char *e = getenv("BRISK_LPSMALL"); g_lpsmall = e ? atoi(e) : 4; }
            static int lpsneg = -1; if (lpsneg < 0) { const char *e_ = getenv("BRISK_LPSMALLNEG"); lpsneg = e_ ? atoi(e_) : 0; }      /* (a test: the sources with columns of negative sign too; the loop applies each column's sign) */
            if (wj <= g_lpsmall && wj <= 4 && (!neg || lpsneg)) {
                if (!small) { small = (int *)fscr_buf(&w->ism, &w->ismcap, 2 * (size_t)(S->ul_ptr[k + 1] - S->ul_ptr[k]) + 2); if (!small) { S->stopped = 1; return; } }
                small[4 * nsmall] = u; small[4 * nsmall + 1] = q0; small[4 * nsmall + 2] = q1; small[4 * nsmall + 3] = cc0;
                nsmall++;
                continue;
            }
        }
        if (contig) {
            const double tf0 = g_ftime > 0 ? omp_get_wtime() : 0;
            BL(dgemm_)("N", "T", &nqc, &ac, &wj, &mone, U + q0c, &nrj, V + cc0, &ldv, &DONE, Pk + (size_t)(rwj[cc0] - j0) * nr + r0, &nr);
            if (g_ftime > 0) { const double tf1 = omp_get_wtime();
                #pragma omp atomic
                g_ft[0] += tf1 - tf0;
                if (g_ftime > 1) { const int b_ = fts_cls(wj);
                    #pragma omp atomic
                    g_fts[b_][4] += tf1 - tf0;
                    #pragma omp atomic
                    g_fts[b_][5] += 1.0;
                    #pragma omp atomic
                    g_fts[b_][7] += (double)nqc * ac * wj; } }
            continue;
        }
        if (wj <= 4 && ((S->dynpiv > 0 && !S->lpdyn) || ((S->conesmall & 1) && !neg))) {
            /* (the cone solver's factorizations only: the order of the updates, and so the rounding, of
             * the SDP solver's factorizations is left as it was)
             * a few columns: the update straight into the target (lower part only), without the
             * product and its scatter (a linear variable, or a variable and its row, in the cone
             * solver's systems: tens of thousands of such updates of a few hundred rows each).
             * They are done after the loop, by blocks of target columns. */
            if (!small) { small = (int *)fscr_buf(&w->ism, &w->ismcap, 2 * (size_t)(S->ul_ptr[k + 1] - S->ul_ptr[k]) + 2); if (!small) { S->stopped = 1; return; } }
            /* (the source's first column in the tile: cc0, 0 for the full system's untiled calls; the normal equations' nodes are
             * tiled by columns too, and a start at 0 subtracted the columns left of the tile once more in every column tile) */
            small[4 * nsmall] = u; small[4 * nsmall + 1] = q0; small[4 * nsmall + 2] = q1; small[4 * nsmall + 3] = cc0;
            nsmall++;
            continue;
        }
        double *upd = fscr_buf(&w->upd, &w->updcap, (size_t)nqc * ac);
        if (!upd) { S->stopped = 1; return; }
        const double tf0 = g_ftime > 0 ? omp_get_wtime() : 0;
        BL(dgemm_)("N", "T", &nqc, &ac, &wj, &DONE, U + q0c, &nrj, V + cc0, &ldv, &DZERO, upd, &nqc);
        const double tf1 = g_ftime > 0 ? omp_get_wtime() : 0;
        /* (sparsechol-dev) the target rows once for all the columns, and two columns per pass: each entry receives the
         * same subtraction as before (the same bits); the scatter read rwj and relind again for every column */
        if ((size_t)nqc > w->ricap) { w->ricap = 2 * (size_t)nqc; free(w->ri); w->ri = sxm(sizeof(int) * w->ricap); if (!w->ri) { w->ricap = 0; S->stopped = 1; return; } }
        int *restrict ri = w->ri;
        for (int q = q0c; q < q1; q++) ri[q - q0c] = relind[rwj[q]];
        int cc = cc0;
        for (; cc + 1 < cc1; cc += 2) {
            double *restrict d0 = Pk + (size_t)(rwj[cc] - j0) * nr, *restrict d1 = Pk + (size_t)(rwj[cc + 1] - j0) * nr;
            const double *s0 = upd + (size_t)(cc - cc0) * nqc, *s1 = s0 + nqc;      /* (entry q at q - q0c) */
            const int qa = q0c > cc ? q0c : cc, qb = q0c > cc + 1 ? q0c : cc + 1;
            for (int q = qa; q < qb && q < q1; q++) d0[ri[q - q0c]] -= s0[q - q0c];
            for (int q = qb; q < q1; q++) { const int i = ri[q - q0c]; d0[i] -= s0[q - q0c]; d1[i] -= s1[q - q0c]; }
        }
        if (cc < cc1) {
            double *dst = Pk + (size_t)(rwj[cc] - j0) * nr;
            const double *src = upd + (size_t)(cc - cc0) * nqc;
            for (int q = (q0c > cc ? q0c : cc); q < q1; q++) dst[ri[q - q0c]] -= src[q - q0c];
        }
        if (g_ftime > 0) { const double tf2 = omp_get_wtime();
            #pragma omp atomic
            g_ft[0] += tf1 - tf0;
            #pragma omp atomic
            g_ft[1] += tf2 - tf1;
            if (g_ftime > 1) { const int b_ = fts_cls(wj);
                #pragma omp atomic
                g_fts[b_][0] += tf1 - tf0;
                #pragma omp atomic
                g_fts[b_][1] += tf2 - tf1;
                #pragma omp atomic
                g_fts[b_][2] += 1.0;
                #pragma omp atomic
                g_fts[b_][3] += (double)nqc * ac;
                #pragma omp atomic
                g_fts[b_][6] += (double)nqc * ac * wj; } }
    }
    if (nsmall) {
        /* the small sources, by blocks of target columns: the block of the target (rows of the tile
         * x SMALL_CB columns) stays in the cache while the sources pass over it (the scatter into a
         * wide panel was bound by the memory: 4 ns per entry on the dense block of a lasso problem) */
        const int wk = S->ss[k + 1] - j0;
        const int cbw = (double)(R1 - R0) * wk * 8.0 > 1.5e6 ? SMALL_CB : wk;
        /* (the tile's columns [C0, C1): all of them for the cone solver, whose small sources come from untiled calls) */
        for (int cb0 = C0; cb0 < C1; cb0 += cbw) {
            const int chi = j0 + (cb0 + cbw < C1 ? cb0 + cbw : C1);          /* target columns below chi */
            for (int t = 0; t < nsmall; t++) {
                int *e = small + 4 * t;
                const int u = e[0], q0 = e[1], q1 = e[2];
                const int j = S->ul_j[u], p = S->ul_p[u], a = S->ul_a[u];
                int cc = e[3];
                /* (sparsechol-dev: a column at or past q1 meets no row of the tile, since its rows start at max(q0, cc):
                 * those columns are left out, which skips only empty loops; on the root of lasso_5000, a dense node of
                 * 1502 columns fed by one-column sources, about 40 % of the visits) */
                if (cc >= a || cc >= q1) continue;
                const int nrj = S->pnr[j], wj = S->ss[j + 1] - S->ss[j];
                const int *rwj = S->prow + S->prp[j] + p;
                if (rwj[cc] >= chi) continue;
                const double *U = S->pan + S->pbase[j] + p;
                const double *U1 = U + nrj, *U2 = U + 2 * (size_t)nrj, *U3 = U + 3 * (size_t)nrj;
                double sg[4] = { 1.0, 1.0, 1.0, 1.0 };
                if (S->sgn) for (int c = 0; c < wj; c++) sg[c] = S->sgn[S->ss[j] + c];
                for (; cc < a && cc < q1 && rwj[cc] < chi; cc++) {
                    double *dst = Pk + (size_t)(rwj[cc] - j0) * nr;
                    const int qs = q0 > cc ? q0 : cc;
                    const double f0 = sg[0] * U[cc];
                    if (wj == 1) {
                        if (f0 == 0) continue;
                        for (int q = qs; q < q1; q++) dst[relind[rwj[q]]] -= f0 * U[q];
                    } else if (wj == 2) {
                        const double f1 = sg[1] * U1[cc];
                        for (int q = qs; q < q1; q++) dst[relind[rwj[q]]] -= f0 * U[q] + f1 * U1[q];
                    } else if (wj == 3) {
                        const double f1 = sg[1] * U1[cc], f2 = sg[2] * U2[cc];
                        for (int q = qs; q < q1; q++) dst[relind[rwj[q]]] -= f0 * U[q] + f1 * U1[q] + f2 * U2[q];
                    } else {
                        const double f1 = sg[1] * U1[cc], f2 = sg[2] * U2[cc], f3 = sg[3] * U3[cc];
                        for (int q = qs; q < q1; q++) dst[relind[rwj[q]]] -= f0 * U[q] + f1 * U1[q] + f2 * U2[q] + f3 * U3[q];
                    }
                }
                e[3] = cc;
            }
        }
    }
    if (nbatch) {
        /* the batch: Urow (tile rows x K) and Ucol (w x K) zero-padded, signs on Ucol, one dgemm per
         * chunk of K <= BATCH_K columns: P[R0:R1, :] -= Urow Ucol' */
        const double tb0_ = g_ftime > 0 ? omp_get_wtime() : 0; double tbg_ = 0, fbg_ = 0;
        /* (25 November 2026, the SOCP developer) a tile of target columns [C0, C1) (fnode's column tiles, cone_col_tiles): the batch's
         * product only for those columns and for the rows from C0 on (the rows above lie above the diagonal); a tile of whole rows
         * (C0 = 0, C1 = wk) computes what it computed before */
        const int R0b = C0 > R0 ? C0 : R0;
        const int ntile = R1 - R0b;
        int t = 0;
        while (ntile > 0 && t < nbatch) {
            int K = 0, t1 = t;
            while (t1 < nbatch && K + (S->ss[S->ul_j[batch[4 * t1]] + 1] - S->ss[S->ul_j[batch[4 * t1]]]) <= BATCH_K) { K += S->ss[S->ul_j[batch[4 * t1]] + 1] - S->ss[S->ul_j[batch[4 * t1]]]; t1++; }
            if (t1 == t) { K = S->ss[S->ul_j[batch[4 * t]] + 1] - S->ss[S->ul_j[batch[4 * t]]]; t1 = t + 1; }
            double *Ur = fscr_buf(&w->br, &w->brcap, (size_t)ntile * K), *Uc = fscr_buf(&w->bc, &w->bccap, (size_t)wk * K);
            if (!Ur || !Uc) { S->stopped = 1; return; }
            memset(Ur, 0, sizeof(double) * (size_t)ntile * K); memset(Uc, 0, sizeof(double) * (size_t)wk * K);
            int col = 0;
            for (int b_ = t; b_ < t1; b_++) {
                const int u = batch[4 * b_], q0 = batch[4 * b_ + 1], q1 = batch[4 * b_ + 2];
                const int j = S->ul_j[u], p = S->ul_p[u], a = S->ul_a[u];
                const int nrj = S->pnr[j], wj = S->ss[j + 1] - S->ss[j];
                const int *rwj = S->prow + S->prp[j] + p;
                const double *U = S->pan + S->pbase[j] + p;
                for (int c = 0; c < wj; c++, col++) {
                    const double *Uj = U + (size_t)c * nrj;
                    const double sg = S->sgn ? (double)S->sgn[S->ss[j] + c] : 1.0;
                    double *ur = Ur + (size_t)col * ntile, *uc = Uc + (size_t)col * wk;
                    for (int q = q0; q < q1; q++) { const int r_ = relind[rwj[q]]; if (r_ >= R0b) ur[r_ - R0b] = Uj[q]; }
                    for (int cc = 0; cc < a; cc++) uc[rwj[cc] - j0] = sg * Uj[cc];
                }
            }
            const double tg0_ = g_ftime > 0 ? omp_get_wtime() : 0;
            /* (27 October 2026, the SOCP developer) only the columns left of the tile's last row: the factor is lower
             * triangular, and a tile of the node's diagonal block wrote its upper part too (a soft-margin classification of
             * the owner's independent benchmark, 2,048 data rows into a block of 1,025: 5.2e10 flops in 12 factorizations,
             * half of them above the diagonal). Each entry is the same sum: the same bits. */
            const int ncol = (R1 < C1 ? R1 : C1) - C0;
            if (ncol > 0) BL(dgemm_)("N", "T", &ntile, &ncol, &K, &mone, Ur, &ntile, Uc + C0, &wk, &DONE, Pk + (size_t)C0 * nr + R0b, &nr);
            if (g_ftime > 0) { tbg_ += omp_get_wtime() - tg0_; fbg_ += 2.0 * ntile * (double)ncol * K; }
            t = t1;
        }
        if (g_ftime > 0) { const double tb1_ = omp_get_wtime();
            #pragma omp atomic
            g_ftb[0] += tb1_ - tb0_;
            #pragma omp atomic
            g_ftb[1] += tbg_;
            #pragma omp atomic
            g_ftb[2] += fbg_; }
    }
}
/* tiled right-looking Cholesky of the (nr x w) panel P (ld nr), lower part */
static int fpanel_tiled(double *P, int nr, int w, int par) {
    int bad = 0;
    for (int c0 = 0; c0 < w && !bad; c0 += FB_NB) {
        int cb = (w - c0 < FB_NB) ? w - c0 : FB_NB;
        double *D = P + (size_t)c0 * nr + c0;
        int info = 0;
        info = sc_potrf(cb, D, nr);
        if (info) { bad = 1; break; }
        const int rb0 = c0 + cb;
        for (int r = rb0; r < nr; r += FB_RB) {
            int rr = (nr - r < FB_RB) ? nr - r : FB_RB;
            double *B = P + (size_t)c0 * nr + r;
            if (par) {
                #pragma omp task firstprivate(B, rr) shared(D, nr)
                sc_trsm(rr, cb, D, nr, B, nr);
            } else sc_trsm(rr, cb, D, nr, B, nr);
        }
        if (par) {
            #pragma omp taskwait
        }
        const double mone = -1.0;
        for (int c1 = rb0; c1 < w; c1 += FB_NB) {
            int cb1 = (w - c1 < FB_NB) ? w - c1 : FB_NB;
            const double *A1 = P + (size_t)c0 * nr + c1;         /* rows c1.., columns of tile c0 */
            double *Cd = P + (size_t)c1 * nr + c1;
            if (par) {
                #pragma omp task firstprivate(A1, Cd, cb1) shared(nr)
                BL(dsyrk_)("L", "N", &cb1, &cb, &mone, A1, &nr, &DONE, Cd, &nr);
            } else BL(dsyrk_)("L", "N", &cb1, &cb, &mone, A1, &nr, &DONE, Cd, &nr);
            for (int r = c1 + cb1; r < nr; r += FB_RB) {
                int rr = (nr - r < FB_RB) ? nr - r : FB_RB;
                const double *Ar = P + (size_t)c0 * nr + r;
                double *Cr = P + (size_t)c1 * nr + r;
                if (par) {
                    #pragma omp task firstprivate(A1, Ar, Cr, rr, cb1) shared(nr)
                    BL(dgemm_)("N", "T", &rr, &cb1, &cb, &mone, Ar, &nr, A1, &nr, &DONE, Cr, &nr);
                } else BL(dgemm_)("N", "T", &rr, &cb1, &cb, &mone, Ar, &nr, A1, &nr, &DONE, Cr, &nr);
            }
        }
        if (par) {
            #pragma omp taskwait
        }
    }
    return bad;
}
/* (7 November 2026, the LP method's exact free columns with mixed supernodes, schol_set_lpmix) the signed Cholesky
 * P = L S L' of the w x w diagonal block of a panel whose columns have both signs in any order, by blocks of
 * signed_sb(w) columns: the block's columns by the column loop, the rows below it in the diagonal block by one trsm and
 * a sign scaling, the trailing block by one dsyrk per sign (the columns of each sign packed side by side). The positive
 * pivots keep the LP method's tiny-pivot rule (a pivot below thr times its original diagonal d0 is replaced, as
 * tiny_replace, and its column of L is zero when dropped), the negative ones the replacement by -dynpiv (a free
 * column dependent on the others); with no dynpiv a negative pivot of the wrong sign fails (1). The positive ones of the
 * nodes of one sign go by chol_tiny_blocked_f, as before: this kernel is for the nodes that mix the signs only */
static int signed_chol_lp(SChol *S, double *P, int ld, int w, const signed char *sg, const double *d0, int d0s, unsigned char *tf, double thr, int *nrep, int *ntiny, double **buf, size_t *cap) {
    const int SB_ = signed_sb(w);
    for (int j0 = 0; j0 < w; j0 += SB_) {
        const int jb = w - j0 < SB_ ? w - j0 : SB_, j1 = j0 + jb;
        for (int c = j0; c < j1; c++) {
            double *col = P + (size_t)c * ld;
            for (int k2 = j0; k2 < c; k2++) {
                const double *ck = P + (size_t)k2 * ld;
                const double f = ck[c] * sg[k2];
                if (f == 0) continue;
                for (int r = c; r < j1; r++) col[r] -= f * ck[r];
            }
            double d = col[c]; const double sc = sg[c];
            int drop = 0;
            if (sc > 0) {
                const double dd = fabs(d0[(size_t)c * d0s]);
                if (!(d > thr * dd) || !(d > 0)) { (*ntiny)++; if (tiny_replace(&d, dd, S->tinyreg, S->tinyfloor)) drop = 1; else if (tf) tf[c] = 1; }
            } else if (!(d < 0)) { if (!(S->dynpiv > 0)) return 1; d = -S->dynpiv; (*nrep)++; }
            const double l = sqrt(fabs(d)), il = 1.0 / (l * sc);
            col[c] = l;
            if (drop) for (int r = c + 1; r < j1; r++) col[r] = 0;
            else for (int r = c + 1; r < j1; r++) col[r] *= il;
        }
        const int below = w - j1;
        if (below <= 0) continue;
        double *L11 = P + (size_t)j0 * ld + j0, *P21 = P + (size_t)j0 * ld + j1, *P22 = P + (size_t)j1 * ld + j1;
        sc_trsm(below, jb, L11, ld, P21, ld);
        int npos = 0, nneg = 0;
        for (int c = 0; c < jb; c++) {
            double *col = P21 + (size_t)c * ld;
            if (L11[(size_t)c * ld + c] >= 1e63) for (int r = 0; r < below; r++) col[r] = 0;   /* (a dropped pivot) */
            if (sg[j0 + c] < 0) { for (int r = 0; r < below; r++) col[r] = -col[r]; nneg++; } else npos++;
        }
        const double mone = -1.0, one = 1.0;
        if (npos == jb) BL(dsyrk_)("L", "N", &below, &jb, &mone, P21, &ld, &one, P22, &ld);
        else if (nneg == jb) BL(dsyrk_)("L", "N", &below, &jb, &one, P21, &ld, &one, P22, &ld);
        else {
            const size_t need = (size_t)below * jb;
            double *B = fscr_buf(buf, cap, need); int a = 0, b = npos;
            if (!B) { S->stopped = 1; return 1; }       /* (8 December 2026, ISSUES 978: as fnode_upd_v) */
            for (int c = 0; c < jb; c++) memcpy(B + (size_t)(sg[j0 + c] > 0 ? a++ : b++) * below, P21 + (size_t)c * ld, sizeof(double) * (size_t)below);
            BL(dsyrk_)("L", "N", &below, &npos, &mone, B, &below, &one, P22, &ld);
            BL(dsyrk_)("L", "N", &below, &nneg, &one, B + (size_t)npos * below, &below, &one, P22, &ld);
        }
    }
    return 0;
}
/* panel factorization of supernode k (same numerics as the left-looking code for narrow
 * or special panels; tiled for wide uniform-sign ones) */
static int fnode_factor(SChol *S, int k, FScr *wsc, int par) {
    if (fstop_now(S)) return 1;
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    double *Pk = S->pan + S->pbase[k];
    int neg = 0;
    if (S->sgn) for (int c = 0; c < w; c++) if (S->sgn[j0 + c] < 0) { neg = 1; break; }
    if (!neg && S->tinypiv > 0) {
        const double *P0 = S->pmat + S->pbase[k];
        const int ip0 = S->pan == S->pmat;              /* (in place: the saved diagonals) */
        int nt = 0;
        if (w > 96) nt = chol_tiny_blocked_f(nr, w, Pk, nr, ip0 ? S->dg0 + j0 : P0, ip0 ? 1 : nr + 1, tinywf_(S) * S->tinypiv, S->tflag ? S->tflag + j0 : NULL, S->tinyreg, S->tinyfloor);
        else
        for (int c = 0; c < w; c++) {
            double *col = Pk + (size_t)c * nr;
            sc_colupd(col, Pk, nr, 0, c, c, nr);
            double d = col[c];
            const double d0 = fabs(ip0 ? S->dg0[j0 + c] : P0[(size_t)c * nr + c]);
            if (!(d > S->tinypiv * d0) || !(d > 0)) { nt++; if (tiny_replace(&d, d0, S->tinyreg, S->tinyfloor)) for (int r = c + 1; r < nr; r++) col[r] = 0; else if (S->tflag) S->tflag[j0 + c] = 1; }
            const double l = sqrt(d), il = 1.0 / l;
            col[c] = l;
            for (int r = c + 1; r < nr; r++) col[r] *= il;
        }
        if (nt) {
            #pragma omp atomic
            S->ntiny += nt;
        }
        return 0;
    }
    const int uni = neg ? panel_sign_uniform(S, j0, w) : 1;
    if (uni != 0) {
        if (uni < 0) for (int c = 0; c < w; c++) { double *col = Pk + (size_t)c * nr; for (int r = c; r < nr; r++) col[r] = -col[r]; }
        if (w == 1) {
            /* 17 October 2026: a one-column node without the two library calls (dpotrf of 1 x 1, dtrsm of one column):
             * the cone solver's factorizations have tens of thousands of them (robustlp_400: 61,500), where those
             * calls were most of the time of the node. The pivot is replaced as in chol_dyn_block. */
            double d = Pk[0];
            if (!(d > 0)) {
                if (!(S->dynpiv > 0)) return 1;
                d = S->dynpiv;
#pragma omp atomic
                S->ndyn += 1;
            }
            const double l = sqrt(d), il = 1.0 / l;
            Pk[0] = l;
            for (int r = 1; r < nr; r++) Pk[r] *= il;
            return 0;
        }
        if (w > FB_NB && !(S->dynpiv > 0)) return fpanel_tiled(Pk, nr, w, par);
        if (S->dynpiv > 0 && w > 96 && g_cone_tiles && (double)nr * w * w >= 8.0 * CT_TR * CT_TR * CT_TR) {     /* (by size alone, not by the tree's parallel part, which depends on the thread count) */
            const int nrep = chol_dyn_tiled(nr, w, Pk, nr, S->dynpiv, S->conetile);      /* (the whole panel, the rows below included; the trailing update by tiles of rows too in the SOCP solver's full system, schol_set_cone_tiling) */
            if (nrep) {
#pragma omp atomic
                S->ndyn += nrep;
            }
            return 0;
        }
        if (panel_potrf_dyn(S, Pk, nr, w, &wsc->sw, &wsc->swcap)) return 1;
        if (rest > 0) sc_trsm(rest, w, Pk, nr, Pk + w, nr);
        return 0;
    }
    /* (2 November 2026) mixed signs with the positive columns first and the negative ones after (the LP method's bordered
     * normal equations: the top separator and the dense columns as border rows, BRISK_LPBORDER): the positive part as a
     * positive panel (with the tiny-pivot rule when set), its update of the rest by one dsyrk and one dgemm, then the
     * negative part as a negative panel, all at the BLAS rate; the column loop below took 3.3 of a_dense_columns_04's
     * (LP) 3.7 s on a root of separator and border */
    int w1 = 0; while (w1 < w && S->sgn[j0 + w1] > 0) w1++;
    { int ok = S->lpsmall && w1 > 0 && (!(S->dynpiv > 0) || S->lpdyn);   /* (the LP method's factorizations only: the SOCP solver's and the QP method's keep their arithmetic) */ for (int c = w1; ok && c < w; c++) if (S->sgn[j0 + c] > 0) ok = 0;
      if (ok) {
        const int w2 = w - w1, nb = nr - w1;
        if (S->tinypiv > 0) {
            const double *P0 = S->pmat + S->pbase[k];
            const int ip0 = S->pan == S->pmat;
            const int nt = chol_tiny_blocked_f(nr, w1, Pk, nr, ip0 ? S->dg0 + j0 : P0, ip0 ? 1 : nr + 1, tinywf_(S) * S->tinypiv, S->tflag ? S->tflag + j0 : NULL, S->tinyreg, S->tinyfloor);   /* (the merge of 5 November 2026: the LP developer's two arguments) */
            if (nt) {
                #pragma omp atomic
                S->ntiny += nt;
            }
        } else {
            if (panel_potrf_dyn(S, Pk, nr, w1, &wsc->sw, &wsc->swcap)) return 1;
            sc_trsm(nb, w1, Pk, nr, Pk + w1, nr);
        }
        {   const double mone = -1.0, one = 1.0; double *C = Pk + (size_t)w1 * nr + w1; const double *Lb = Pk + w1;
            BL(dsyrk_)("L", "N", &w2, &w1, &mone, Lb, &nr, &one, C, &nr);
            if (rest > 0) BL(dgemm_)("N", "T", &rest, &w2, &w1, &mone, Lb + w2, &nr, Lb, &nr, &one, C + w2, &nr); }
        double *P2 = Pk + (size_t)w1 * nr + w1;
        for (int c = 0; c < w2; c++) { double *col = P2 + (size_t)c * nr; for (int r = c; r < nb; r++) col[r] = -col[r]; }
        if (panel_potrf_dyn(S, P2, nr, w2, &wsc->sw, &wsc->swcap)) return 1;   /* (without dynpiv: sc_potrf; lpdyn: the replacement) */
        if (rest > 0) sc_trsm(rest, w2, P2, nr, P2 + w2, nr);
        return 0;
      } }
    /* mixed signs: signed Cholesky by blocks */
    if (S->lpmix && S->tinypiv > 0) {      /* (the LP method's exact free columns among the rows: the tiny-pivot rule kept) */
        const double *P0 = S->pmat + S->pbase[k];
        const int ip0 = S->pan == S->pmat;
        int nrep = 0, nt = 0;
        if (signed_chol_lp(S, Pk, nr, w, S->sgn + j0, ip0 ? S->dg0 + j0 : P0, ip0 ? 1 : nr + 1, S->tflag ? S->tflag + j0 : NULL, (w > 96 ? tinywf_(S) : 1.0) * S->tinypiv, &nrep, &nt, &wsc->upd, &wsc->updcap)) return 1;
        if (nrep) {
#pragma omp atomic
            S->ndyn += nrep;
        }
        if (nt) {
#pragma omp atomic
            S->ntiny += nt;
        }
    } else
    { int nrep = 0;
      if (signed_chol_blocked(Pk, nr, w, S->sgn + j0, S->dynpiv, &nrep)) return 1;
      if (nrep) {
#pragma omp atomic
          S->ndyn += nrep;
      } }
    if (rest > 0) {
        double *T = fscr_buf(&wsc->sw, &wsc->swcap, (size_t)w * w);
        if (!T) { S->stopped = 1; return 1; }          /* (8 December 2026, ISSUES 978: as fnode_upd_v) */
        for (int c = 0; c < w; c++)
            for (int r = 0; r < w; r++) T[r + (size_t)c * w] = r < c ? 0.0 : Pk[r + (size_t)c * nr];
        sc_trsm(rest, w, T, w, Pk + w, nr);
        for (int c = 0; c < w; c++) {
            const double sc = S->sgn[j0 + c];
            if (S->lpmix && T[(size_t)c * w + c] >= 1e63) { double *col = Pk + (size_t)c * nr + w; for (int r = 0; r < rest; r++) col[r] = 0; }
            if (sc < 0) { double *col = Pk + (size_t)c * nr + w; for (int r = 0; r < rest; r++) col[r] = -col[r]; }
        }
    }
    return 0;
}

/* 4.24: dense Cholesky of an n x n matrix (lower, ld lda): LAPACK below FB_DENSE_MIN, the
 * tiled task-parallel form above (fixed tiles: the same arithmetic for any thread count) */
#define FB_DENSE_MIN 512
extern void BL(spotrf_)(const char *, const int *, float *, const int *, int *);
extern void BL(strsm_)(const char *, const char *, const char *, const char *, const int *, const int *, const float *, const float *, const int *, float *, const int *);
extern void BL(ssyrk_)(const char *, const char *, const int *, const int *, const float *, const float *, const int *, const float *, float *, const int *);
extern void BL(sgemm_)(const char *, const char *, const int *, const int *, const int *, const float *, const float *, const int *, const float *, const int *, const float *, float *, const int *);
/* (sparsechol-dev) the panel kernels in single precision, and both with the calling sequences of dpotrf / dtrsm (lower;
 * right, lower, transposed: the only forms used here) for the dense task graph's macro */
SC_KERNELS(_s, float, BL(sgemm_), BL(ssyrk_), sqrtf, BL(strsm_), BL(spotrf_))
/* 19 October 2026 (the integration, public 1.5.3): the dense Cholesky of the Schur complement keeps the library's dpotrf
 * and dtrsm by default; BRISK_DENSEKERN=1 takes the panel kernels there too. With the kernels SDPLIB's dense files
 * moved both ways (control10 REDUCED -> OPTIMAL, 30 -> 23 iterations; qap9 16 -> 23 iterations, 0.6 -> 4.0 s; equalG51
 * 19 -> 22) for a dense factor up to 15 % faster; the sparse factor's gain (a fifth of its factorizations) does not
 * depend on it. Left for a judgement on more sets (IDEAS). */
static int g_densekern = -1;
static inline int sc_densekern(void) {
    if (g_densekern < 0) { const char *e = getenv("BRISK_DENSEKERN"); g_densekern = e && atoi(e) > 0; }
    return g_densekern;
}
static void sc_dpotrf_w(const char *u, const int *n, double *A, const int *lda, int *info) {
    if (!sc_densekern()) { BL(dpotrf_)(u, n, A, lda, info); return; }
    *info = sc_potrf(*n, A, *lda);
}
static void sc_spotrf_w(const char *u, const int *n, float *A, const int *lda, int *info) {
    if (!sc_densekern()) { BL(spotrf_)(u, n, A, lda, info); return; }
    *info = sc_potrf_s(*n, A, *lda);
}
static void sc_dtrsm_w(const char *sd, const char *u, const char *t, const char *dg, const int *m, const int *n, const double *al, const double *L, const int *ldl, double *B, const int *ldb) {
    if (*al != 1 || !sc_densekern()) { BL(dtrsm_)(sd, u, t, dg, m, n, al, L, ldl, B, ldb); return; }
    sc_trsm(*m, *n, L, *ldl, B, *ldb);
}
static void sc_strsm_w(const char *sd, const char *u, const char *t, const char *dg, const int *m, const int *n, const float *al, const float *L, const int *ldl, float *B, const int *ldb) {
    if (*al != 1 || !sc_densekern()) { BL(strsm_)(sd, u, t, dg, m, n, al, L, ldl, B, ldb); return; }
    sc_trsm_s(*m, *n, L, *ldl, B, *ldb);
}
/* (8 December 2026; measured by the LP developer, passed on by the integrator) the single-precision dense Cholesky with results
 * below the smallest normal number (1.17e-38 in magnitude) flushed to zero. Where products or entries fall there (the normal
 * equations of an LP late in the solve, where columns' scalings differ by many orders: 2 to 9 times its flops' time; a
 * matrix D B D of order 3,072 with a third of D at 1e-17 or 1e-20, bench/linalg_1208/sub_bench.c: 1.4 and 2.1 s on four
 * threads against 0.033 and 0.042 s) the processor handles every operation by microcode. A flushed number is at least 30
 * orders below the largest entries; what is lost is a block whose own entries are all that small, whose off-diagonal part
 * becomes zero: single precision cannot carry such a block anyway (its subnormal numbers have a few bits). Operands are read
 * as they are (a subnormal diagonal entry is still a positive pivot): reading them as zero too (mode 2) is no faster. The
 * mode is the thread's (the MXCSR register): set and given back around every kernel call of brisk_spotrf, on whichever
 * thread runs it, so every piece has it at any thread count (the same bits) and no caller's mode changes. x86 only.
 * BRISK_SPOTRFFTZ=0: off; 2: subnormal operands read as zero as well (test switches) */
static int g_sftz = 1;
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#include <xmmintrin.h>
#define SFTZ_IN  const unsigned csr_ = _mm_getcsr(); const int fz_ = g_sftz; if (fz_) _mm_setcsr(csr_ | (fz_ == 2 ? 0x8040u : 0x8000u))
#define SFTZ_OUT if (fz_) _mm_setcsr(csr_)
#else
#define SFTZ_IN  (void)g_sftz
#define SFTZ_OUT (void)0
#endif
static void sz_potrf_w(const char *u, const int *n, float *A, const int *lda, int *info) { SFTZ_IN; sc_spotrf_w(u, n, A, lda, info); SFTZ_OUT; }
static void sz_trsm_w(const char *sd, const char *u, const char *t, const char *dg, const int *m, const int *n, const float *al, const float *L, const int *ldl, float *B, const int *ldb) {
    SFTZ_IN; sc_strsm_w(sd, u, t, dg, m, n, al, L, ldl, B, ldb); SFTZ_OUT; }
static void sz_syrk(const char *u, const char *t, const int *n, const int *k, const float *al, const float *A, const int *lda, const float *be, float *C, const int *ldc) {
    SFTZ_IN; BL(ssyrk_)(u, t, n, k, al, A, lda, be, C, ldc); SFTZ_OUT; }
static void sz_gemm(const char *ta, const char *tb, const int *m, const int *n, const int *k, const float *al, const float *A, const int *lda, const float *B, const int *ldb, const float *be, float *C, const int *ldc) {
    SFTZ_IN; BL(sgemm_)(ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc); SFTZ_OUT; }
static int sz_potrf(int n, float *A, int lda) { SFTZ_IN; const int r = sc_potrf_s(n, A, lda); SFTZ_OUT; return r; }
static void sz_trsm(int m, int n, const float *L, int ldl, float *B, int ldb) { SFTZ_IN; sc_trsm_s(m, n, L, ldl, B, ldb); SFTZ_OUT; }
/* 4.25: row tiles of the dense (Schur, X, Z) Cholesky: 2048 rows instead of the sparse
 * factor's 512 (fewer OpenBLAS packings; still fixed, so the same bits at any thread count).
 * 5.12: 512 again. With 2048 the triangular solve of each panel was one task up to order 2176
 * and the updates few and long: at four threads order 2000 took 48-63 ms (double) and 26-28 ms
 * (single) against 27 and 15 ms with 512, slower than at two threads; order 3500 115-130 against
 * 94 ms, 6910 651 / 338 against 628 / 304 ms; one thread at 6910 about 10 % slower
 * (bench/dense_5.12/potrf_bench.c, BRISK_FDRB). Below order 1536 the same tiles run on one
 * thread: the tasks cost more than they share (order 1000: 10.6 ms at four threads, 9.1 at one). */
static int FD_RB = 512;
static int FD_PAR_MIN = 1536;     /* (BRISK_FDPARMIN, test: the task graph from that order) */
static void pd_env(void);
static int fpanel_tiled_ld(double *P, int nr, int w, int ld, int par) {
    int bad = 0;
    const double mone = -1.0;
    for (int c0 = 0; c0 < w && !bad; c0 += FB_NB) {
        int cb = (w - c0 < FB_NB) ? w - c0 : FB_NB;
        double *D = P + (size_t)c0 * ld + c0;
        int info = 0; sc_dpotrf_w("L", &cb, D, &ld, &info);
        if (info) { bad = 1; break; }
        for (int r = c0 + cb; r < nr; r += FD_RB) {
            int rr = (nr - r < FD_RB) ? nr - r : FD_RB;
            double *B = P + (size_t)c0 * ld + r;
            if (par) {
                #pragma omp task firstprivate(B, rr) shared(D, ld)
                sc_dtrsm_w("R", "L", "T", "N", &rr, &cb, &DONE, D, &ld, B, &ld);
            } else sc_dtrsm_w("R", "L", "T", "N", &rr, &cb, &DONE, D, &ld, B, &ld);
        }
        if (par) {
            #pragma omp taskwait
        }
        for (int c1 = c0 + cb; c1 < w; c1 += FB_NB) {
            int cb1 = (w - c1 < FB_NB) ? w - c1 : FB_NB;
            const double *A1 = P + (size_t)c0 * ld + c1;
            double *Cd = P + (size_t)c1 * ld + c1;
            if (par) {
                #pragma omp task firstprivate(A1, Cd, cb1) shared(ld)
                BL(dsyrk_)("L", "N", &cb1, &cb, &mone, A1, &ld, &DONE, Cd, &ld);
            } else BL(dsyrk_)("L", "N", &cb1, &cb, &mone, A1, &ld, &DONE, Cd, &ld);
            for (int r = c1 + cb1; r < nr; r += FD_RB) {
                int rr = (nr - r < FD_RB) ? nr - r : FD_RB;
                const double *Ar = P + (size_t)c0 * ld + r;
                double *Cr = P + (size_t)c1 * ld + r;
                if (par) {
                    #pragma omp task firstprivate(A1, Ar, Cr, rr, cb1) shared(ld)
                    BL(dgemm_)("N", "T", &rr, &cb1, &cb, &mone, Ar, &ld, A1, &ld, &DONE, Cr, &ld);
                } else BL(dgemm_)("N", "T", &rr, &cb1, &cb, &mone, Ar, &ld, A1, &ld, &DONE, Cr, &ld);
            }
        }
        if (par) {
            #pragma omp taskwait
        }
    }
    return bad;
}
static int fpanel_tiled_s(float *P, int nr, int w, int ld, int par) {
    int bad = 0;
    const float one = 1.0f, mone = -1.0f;
    for (int c0 = 0; c0 < w && !bad; c0 += FB_NB) {
        int cb = (w - c0 < FB_NB) ? w - c0 : FB_NB;
        float *D = P + (size_t)c0 * ld + c0;
        int info = 0; sz_potrf_w("L", &cb, D, &ld, &info);
        if (info) { bad = 1; break; }
        for (int r = c0 + cb; r < nr; r += FD_RB) {
            int rr = (nr - r < FD_RB) ? nr - r : FD_RB;
            float *B = P + (size_t)c0 * ld + r;
            if (par) {
                #pragma omp task firstprivate(B, rr) shared(D, ld)
                sz_trsm_w("R", "L", "T", "N", &rr, &cb, &one, D, &ld, B, &ld);
            } else sz_trsm_w("R", "L", "T", "N", &rr, &cb, &one, D, &ld, B, &ld);
        }
        if (par) {
            #pragma omp taskwait
        }
        for (int c1 = c0 + cb; c1 < w; c1 += FB_NB) {
            int cb1 = (w - c1 < FB_NB) ? w - c1 : FB_NB;
            const float *A1 = P + (size_t)c0 * ld + c1;
            float *Cd = P + (size_t)c1 * ld + c1;
            if (par) {
                #pragma omp task firstprivate(A1, Cd, cb1) shared(ld)
                sz_syrk("L", "N", &cb1, &cb, &mone, A1, &ld, &one, Cd, &ld);
            } else sz_syrk("L", "N", &cb1, &cb, &mone, A1, &ld, &one, Cd, &ld);
            for (int r = c1 + cb1; r < nr; r += FD_RB) {
                int rr = (nr - r < FD_RB) ? nr - r : FD_RB;
                const float *Ar = P + (size_t)c0 * ld + r;
                float *Cr = P + (size_t)c1 * ld + r;
                if (par) {
                    #pragma omp task firstprivate(A1, Ar, Cr, rr, cb1) shared(ld)
                    sz_gemm("N", "T", &rr, &cb1, &cb, &mone, Ar, &ld, A1, &ld, &one, Cr, &ld);
                } else sz_gemm("N", "T", &rr, &cb1, &cb, &mone, Ar, &ld, A1, &ld, &one, Cr, &ld);
            }
        }
        if (par) {
            #pragma omp taskwait
        }
    }
    return bad;
}
/* returns LAPACK-style info (0 ok, > 0 not positive definite) */
/* 5.12: the tiled Cholesky as a task graph: column blocks of FB_NB, row groups of FD_RB fixed by
 * the order (aligned at multiples of FD_RB), one dependence token per (row group, column
 * block). A column block's factorization starts as soon as its own updates are done, while
 * the rest of the trailing matrix is still being updated (lookahead without a schedule of its
 * own); each tile receives its updates in panel order through the chain of its token, so the
 * result does not depend on the thread count. Called inside a single region. */
#define FD_DAG(NAME, T, POTRF, TRSM, SYRK, GEMM)                                                     \
static int NAME(T *A, int n, int ld, int NB, int RB) {                                              \
    const int nJ = (n + NB - 1) / NB, nG = (n + RB - 1) / RB;                                        \
    char *tok = brisk_try_calloc((size_t)nG * nJ + 1, 1);                                                      \
    if (!tok) { fprintf(stderr, "brisk: out of memory\n"); schol_oom(); return -1; }  /* (8 December 2026: was not checked) */ \
    int bad = 0;                                                                                     \
    const T one = 1, mone = -1;                                                                      \
    for (int J = 0; J < nJ; J++) {                                                                   \
        int c0 = J * NB, cb = c0 + NB < n ? NB : n - c0, gd = c0 / RB;                         \
        T *D = A + c0 + (size_t)c0 * ld;                                                             \
        char *tdj = tok + (size_t)gd * nJ + J; (void)tdj;                                            \
        _Pragma("omp task depend(inout: tdj[0]) shared(bad)")                                       \
        { int info = 0; if (!bad) { POTRF("L", &cb, D, &ld, &info); if (info) { _Pragma("omp atomic write") bad = 1; } } } \
        for (int G = gd; G < nG; G++) {                         /* the column block below its diagonal */ \
            int r0 = G == gd ? c0 + cb : G * RB, r1 = (G + 1) * RB < n ? (G + 1) * RB : n;      \
            if (r0 >= r1) continue;                                                                  \
            int rr = r1 - r0;                                                                  \
            T *B = A + r0 + (size_t)c0 * ld;                                                         \
            char *tg = tok + (size_t)G * nJ + J; (void)tg;                                           \
            if (G == gd) {                                      /* (the diagonal block's own group) */ \
                _Pragma("omp task depend(inout: tdj[0]) shared(bad)")                               \
                { if (!bad) TRSM("R", "L", "T", "N", &rr, &cb, &one, D, &ld, B, &ld); }              \
            } else {                                                                                 \
                _Pragma("omp task depend(in: tdj[0]) depend(inout: tg[0]) shared(bad)")             \
                { if (!bad) TRSM("R", "L", "T", "N", &rr, &cb, &one, D, &ld, B, &ld); }              \
            }                                                                                        \
        }                                                                                            \
        for (int K = J + 1; K < nJ; K++) {                      /* the updates of column block K */  \
            int k0 = K * NB, kb = k0 + NB < n ? NB : n - k0, gk = k0 / RB;                     \
            const T *AK = A + k0 + (size_t)c0 * ld;                     /* rows of K in panel J */  \
            char *tkj = tok + (size_t)gk * nJ + J, *tkk = tok + (size_t)gk * nJ + K; (void)tkj; (void)tkk; \
            T *DK = A + k0 + (size_t)k0 * ld;                                                        \
            _Pragma("omp task depend(in: tkj[0]) depend(inout: tkk[0]) shared(bad)")                \
            { if (!bad) SYRK("L", "N", &kb, &cb, &mone, AK, &ld, &one, DK, &ld); }                   \
            for (int G = gk; G < nG; G++) {                                                          \
                int r0 = G == gk ? k0 + kb : G * RB, r1 = (G + 1) * RB < n ? (G + 1) * RB : n;  \
                if (r0 >= r1) continue;                                                              \
                int rr = r1 - r0;                                                              \
                const T *AR = A + r0 + (size_t)c0 * ld;                                              \
                T *CR = A + r0 + (size_t)k0 * ld;                                                    \
                char *tgj = tok + (size_t)G * nJ + J, *tgk = tok + (size_t)G * nJ + K; (void)tgj; (void)tgk; \
                _Pragma("omp task depend(in: tgj[0], tkj[0]) depend(inout: tgk[0]) shared(bad)")    \
                { if (!bad) GEMM("N", "T", &rr, &kb, &cb, &mone, AR, &ld, AK, &ld, &one, CR, &ld); } \
            }                                                                                        \
        }                                                                                            \
    }                                                                                                \
    _Pragma("omp taskwait")                                                                          \
    free(tok);                                                                                       \
    return bad;                                                                                      \
}
FD_DAG(fd_dag_d, double, sc_dpotrf_w, sc_dtrsm_w, BL(dsyrk_), BL(dgemm_))
FD_DAG(fd_dag_s, float, sz_potrf_w, sz_trsm_w, sz_syrk, sz_gemm)
/* (8 December 2026, the SOCP developer; a test, BRISK_DENSECHOL=1) The dense Cholesky right-looking by column blocks of
 * FS_NB columns, each step on the threads by two loops over fixed pieces and no task graph: (1) the rows below the block's
 * triangle are solved by chunks of rows, each chunk by the recursive solve (sc_trsm) on one thread; (2) the trailing
 * matrix is updated by FS_NS column strips of about equal area, a strip's diagonal block by one dsyrk and all its rows
 * below by one dgemm. Few and large library calls (each operand is packed once a strip), the library's dtrsm and dpotrf
 * are not called at all (OpenBLAS's run at 15-40 Gflop/s where its dgemm gives 60-70), and the only part on one thread is
 * the factorization of the FS_NB x FS_NB diagonal block. The blocks, the chunks and the strips depend on the order alone
 * and every entry is computed by one library call on one thread: the same bits at any thread count.
 * Measured outside the solver first (bench/linalg_1208/rchol.c, a 4-core Xeon with AVX-512, OpenBLAS, four threads, 4
 * strips): order 1024 117 Gflop/s, 2048 180, 4096 220; MKL's own threaded dpotrf, whose bits depend on the thread
 * count, gives 130, 171 and 209.
 * The pieces of a step (8 December, 14:00; bench/linalg_1208/NOTES.md 13:53 and 14:02): four column strips of equal area
 * (BRISK_FSNS: another number), each cut by rows only when the step is large: one piece a strip below 2,048 rows left, two
 * below 6,144, four above (BRISK_FSNR); a strip's diagonal block is cut into trapezoids of equal area, the rows below it
 * into equal parts; the pieces are sorted by area, the largest first, and the threads take them one at a time. Every
 * further piece costs speed even on one thread (the library packs its operands again for each call: 4 x 2 pieces cost 7
 * to 19 % on four threads, 4 x 4 13 to 23 %), and a number of strips that four threads cannot share evenly, or a large
 * piece taken last, leaves threads idle (order 4096: 189 against 234 Gflop/s). The rule that stood here first, m / 320
 * strips between 4 and 32, gave nothing on large-block SDPs for those two reasons. Against the task graph, the routine
 * alone in its process, double precision, best of two passes, Gflop/s on one thread and on four: order 256 26.9 -> 33.9
 * and 27.0 -> 33.6; 512 29.3 -> 39.4 and 29.9 -> 62.9; 1024 38.8 -> 48.5 and 38.6 -> 126.8; 2048 44.4 -> 55.9 and 123.3
 * -> 170.1; 4096 46.4 -> 58.4 and 166.1 -> 190.4; 6144 52.5 -> 63.2 and 197.2 -> 209.3; the same bits at 1, 2 and 4
 * threads. In the SDP solver: 2 to 8 % on four large-block SDPs, SDPLIB 56.1 -> 53.3 s. Off by default: the bits change,
 * and the default is the SDP developer's judgement on the SDP sets. */
/* The column block by the order (9 December 2026, bench/strips_1209/scan3.tsv: the routine alone, four threads, medians of
 * five rounds): 128 columns below order FS_WIDE, 256 from there, the wider block without row cuts. A wider block makes the
 * trailing update's library calls of rank 256 instead of 128 (faster per flop) but makes the diagonal block, factored on
 * one thread with no overlap, a larger share of a small matrix; the two balance near order 3,500. Row cuts multiply the
 * library calls and each repacks its operands: at width 256 they lost at every order. Double precision, Gflop/s, today's
 * task graph -> width 128 -> width 256 without cuts: 3072 174 192 178; 4096 165 184 208; 6144 194 186 212; 8192 205
 * 186 232; 11000 227 206 231; 14000 228 221 242; 16384 218 175 222 (single: 4096 336 392 417, 16384 399 419 498).
 * Widths 384 and 512 and 8 strips instead of 4 gave no consistent gain (scan2.tsv, scan3.tsv). BRISK_FSNB, BRISK_FSNR fix
 * them for tests. */
static int FS_NB = 0, FS_NS = 0, FS_NR = 0, FS_MIN = 256, FS_TOP = 1 << 30, g_fs_on = 1;
#define FS_WIDE 3584
/* The strips are the dense Cholesky from order FS_MIN to below FS_TOP, the task graph (fd_dag) from FS_TOP up (9 December
 * 2026, bench/strips_1209/micro/fl_*.log, every factorization timed inside the SDP solver, BRISK_FSLOG=1: the strips' time
 * over the task graph's, mean per call, 0.32-0.41 at orders 800-1,200, 0.78-0.85 at 1,680-1,761, 0.84-0.94 at 3,280-3,379,
 * 0.80 at 5,174, 0.87-0.93 at 6,187; at 14,026 (fap09) 1.03 in double and 1.14 in single precision, where the task graph's
 * overlap of the diagonal block with the update pays and the strips' rank-256 updates gain nothing more; the routine alone
 * gave the same ties at 11,000-16,384 (scan3.tsv). Since the look-ahead (below; 9 December, evening) the strips are faster at
 * every order, so there is no upper limit any more (bench/strips_1209/scan4.tsv, the routine alone, four threads, medians of
 * five rounds, Gflop/s, task graph -> strips with the look-ahead: double 1024 41 -> 99, 4096 167 -> 216, 8192 201 -> 245,
 * 11000 234 -> 269, 14000 240 -> 271, 16384 227 -> 248; single 4096 346 -> 425, 11000 467 -> 584, 16384 443 -> 543; in the
 * solver, fap09 (SDP, order 14,025), per call: single 1.85 -> 1.68-1.76 s, double 4.02-4.15 -> 3.31-3.83 s).
 * BRISK_DENSECHOL=0: the task graph at every order; BRISK_FSTOP: an upper limit for tests. */
#define FS_MAXR 16
#define FS_MAXS 64
/* The pieces of a trailing update of order m (columns and rows [0, m) of the trailing matrix): ns column strips of about
 * equal area, each cut by rows into nr; sorted by area, the largest first. Fixed by m, ns and nr alone. Returns their number. */
static int fs_pieces(int m, int ns, int nr, int *cut, int (*pc)[3], int *ord) {
    cut[0] = 0;        /* (strip i: the columns [cut[i], cut[i + 1]) of the trailing matrix) */
    for (int i = 1; i < ns; i++) {
        int c = (int)(m * (1.0 - sqrt(1.0 - (double)i / ns))); c = (c + 7) / 8 * 8;
        if (c < cut[i - 1]) c = cut[i - 1];
        if (c > m) c = m;
        cut[i] = c;
    }
    cut[ns] = m;
    int npc = 0;       /* (a piece: its strip and its rows [r0, r1) of the trailing matrix) */
    for (int i = 0; i < ns; i++) {
        const int q0 = cut[i], q1 = cut[i + 1], cc = q1 - q0, rb = m - q1;
        if (cc <= 0) continue;
        /* the strip's diagonal block in nd pieces of equal area (trapezoids), the rows below it in nw of equal height */
        int nd = nr, nw = 0, prev = q0;
        if (rb > 0) { nd = (int)(nr * 0.5 * cc / (0.5 * cc + rb) + 0.5); if (nd > nr - 1) nd = nr - 1; if (nd < 1) nd = 1; nw = nr - nd < 1 ? 1 : nr - nd; }
        for (int j = 1; j <= nd; j++) {
            int r = j == nd ? q1 : q0 + (int)(cc * sqrt((double)j / nd)) / 8 * 8;
            if (r < prev) r = prev;
            if (r > prev) { pc[npc][0] = i; pc[npc][1] = prev; pc[npc][2] = r; npc++; }
            prev = r;
        }
        for (int j = 1; j <= nw; j++) {
            int r = j == nw ? m : q1 + (int)((double)rb * j / nw) / 8 * 8;
            if (r < prev) r = prev;
            if (r > prev) { pc[npc][0] = i; pc[npc][1] = prev; pc[npc][2] = r; npc++; }
            prev = r;
        }
    }
    /* the largest pieces first: the threads take them in turn, and a large piece taken last would be waited for (four strips
     * whose diagonal blocks and rows below were taken in the strips' order: 189 Gflop/s at order 4,096 on four threads against 234) */
    double pa[FS_MAXS * (FS_MAXR + 1)];
    for (int a = 0; a < npc; a++) {
        const int q0 = cut[pc[a][0]], q1 = cut[pc[a][0] + 1], r0 = pc[a][1], rr = pc[a][2] - r0;
        const double ar = r0 >= q1 ? (double)rr * (q1 - q0) : (double)rr * (r0 - q0) + 0.5 * rr * rr;
        int b = a;
        while (b > 0 && pa[b - 1] < ar) { pa[b] = pa[b - 1]; ord[b] = ord[b - 1]; b--; }
        pa[b] = ar; ord[b] = a;
    }
    return npc;
}
static int fs_ns(void) { return FS_NS > 0 ? (FS_NS > FS_MAXS ? FS_MAXS : FS_NS) : 4; }
static int fs_nr(int nb, int m) { return FS_NR > 0 ? (FS_NR > FS_MAXR ? FS_MAXR : FS_NR) : nb >= 256 || m < 2048 ? 1 : m < 6144 ? 2 : 4; }
/* one piece a of a trailing update: the rows [r0, r1) of strip i, A21s the solved rows (cb columns), A22s the trailing matrix */
#define FS_PIECE(GEMM, SYRK, A21s, A22s, a)                                                         \
    do { const int q0_ = cut[pc[a][0]], q1_ = cut[pc[a][0] + 1], r0_ = pc[a][1], rr_ = pc[a][2] - r0_, cc_ = q1_ - q0_, lc_ = r0_ - q0_; \
        if (r0_ >= q1_) GEMM("N", "T", &rr_, &cc_, &cb, &mone, A21s + r0_, &ld, A21s + q0_, &ld, &one, A22s + r0_ + (size_t)q0_ * ld, &ld); \
        else {      /* (inside the diagonal block: the columns of the strip left of the piece, then the piece's own triangle) */ \
            if (lc_ > 0) GEMM("N", "T", &rr_, &lc_, &cb, &mone, A21s + r0_, &ld, A21s + q0_, &ld, &one, A22s + r0_ + (size_t)q0_ * ld, &ld); \
            SYRK("L", "N", &rr_, &cb, &mone, A21s + r0_, &ld, &one, A22s + r0_ + (size_t)r0_ * ld, &ld); \
        } } while (0)
/* (9 December 2026) The step with a look-ahead (BRISK_FSLA, on by default): the next column block of nb2 columns is updated
 * first, by its diagonal block (one dsyrk) and row chunks below it (one dgemm each); one thread factors its diagonal block as
 * soon as that is updated, and each row chunk is solved as soon as both are done; meanwhile the other threads update the
 * rest of the trailing matrix (columns nb2 on) by its own pieces, the largest first. The next step then starts with its
 * column block done: the factorization of the diagonal block on one thread, the one part of a step that no other thread
 * could share, overlaps the update. Which pieces and in which order every entry is updated depend on the sizes alone (the
 * look-ahead is taken by the sizes, never by the thread count): the same bits at any thread count. */
static int g_fs_la = 1;
#define FD_STRIPS(NAME, T, POTRFK, TRSMK, SYRK, GEMM)                                               \
static int NAME(T *A, int n, int ld, int par) {                                                     \
    const T one = 1, mone = -1;                                                                      \
    const int nb = FS_NB > 0 ? (FS_NB < 8 ? 8 : FS_NB) : n < FS_WIDE ? 128 : 256;                  \
    int ready = 0;              /* (the column block at c0 is done: diagonal block factored, rows below solved) */ \
    for (int c0 = 0; c0 < n; c0 += nb) {                                                             \
        const int cb = n - c0 < nb ? n - c0 : nb;                                                    \
        T *D = A + c0 + (size_t)c0 * ld;                                                             \
        if (!ready && POTRFK(cb, D, ld)) return 1;                                                   \
        const int m = n - c0 - cb;                                                                   \
        if (m <= 0) break;                                                                           \
        T *A21 = D + cb, *A22 = D + cb + (size_t)cb * ld;                                            \
        /* the pieces of the step, by the rows left alone (BRISK_FSNS, BRISK_FSNR fix them): ns column strips, each cut by rows into nr */ \
        const int ns = fs_ns(), nr = fs_nr(nb, m);                                                  \
        const int team = par && (double)m * cb * ((double)cb + m) >= 8e6;   /* (a step's flops, by the sizes alone; at 4e6, the last step of order 256, two threads lost a tenth) */ \
        if (!ready) {                                                                                \
            int rc = ((m + ns * nr - 1) / (ns * nr) + 7) / 8 * 8; if (rc < 32) rc = 32;             \
            const int nch = (m + rc - 1) / rc;                                                      \
            _Pragma("omp parallel for schedule(dynamic, 1) if (team && nch > 1)")                   \
            for (int i = 0; i < nch; i++) {                                                         \
                const int r0 = i * rc, rr = m - r0 < rc ? m - r0 : rc;                              \
                TRSMK(rr, cb, D, ld, A21 + r0, ld);                                                 \
            }                                                                                       \
        }                                                                                           \
        ready = 0;                                                                                  \
        int cut[FS_MAXS + 1], pc[FS_MAXS * (FS_MAXR + 1)][3], ord[FS_MAXS * (FS_MAXR + 1)];          \
        const int nb2 = m < nb ? m : nb, m2 = m - nb2;                                              \
        if (g_fs_la && m2 > 0 && (double)m * cb * ((double)cb + m) >= 8e6) {                         \
            /* the next column block first (its diagonal block, then row chunks of the next step's solve), the rest by pieces */ \
            const int ns2 = fs_ns(), nr2 = fs_nr(nb, m2);                                           \
            int rc2 = ((m2 + ns2 * nr2 - 1) / (ns2 * nr2) + 7) / 8 * 8; if (rc2 < 32) rc2 = 32;     \
            const int nch2 = (m2 + rc2 - 1) / rc2;                                                  \
            const T *A21r = A21 + nb2; T *A22r = A22 + nb2 + (size_t)nb2 * ld, *L2 = A22;          \
            const int npc = fs_pieces(m2, ns2, nr2, cut, pc, ord);                                  \
            int bad = 0; char dtok = 0, tok[FS_MAXS * (FS_MAXR + 1)];                               \
            (void)dtok; (void)tok;                                                                  \
            _Pragma("omp parallel if (team)")                                                       \
            _Pragma("omp single")                                                                   \
            {   /* (the dependent tasks under one explicit task: the runtime frees its dependence table   \
                 * when it ends; on the implicit task of the single its table outlived a failed solve,  \
                 * 136-408 bytes, tools/alloc_fault_test.sh big_sdp, 9 December 2026) */                \
              _Pragma("omp task shared(bad)")                                                       \
              {                                                                                     \
                _Pragma("omp task depend(out: dtok) shared(bad)")                                   \
                {   SYRK("L", "N", &nb2, &cb, &mone, A21, &ld, &one, L2, &ld);                      \
                    if (POTRFK(nb2, L2, ld)) bad = 1; }                                             \
                for (int j = 0; j < nch2; j++) {                                                    \
                    _Pragma("omp task depend(out: tok[j]) firstprivate(j)")                         \
                    {   const int r0 = nb2 + j * rc2, rr = m - r0 < rc2 ? m - r0 : rc2;             \
                        GEMM("N", "T", &rr, &nb2, &cb, &mone, A21 + r0, &ld, A21, &ld, &one, L2 + r0, &ld); } \
                    _Pragma("omp task depend(in: tok[j], dtok) firstprivate(j) shared(bad)")        \
                    {   const int r0 = nb2 + j * rc2, rr = m - r0 < rc2 ? m - r0 : rc2;             \
                        if (!bad) TRSMK(rr, nb2, L2, ld, L2 + r0, ld); }                            \
                }                                                                                   \
                _Pragma("omp taskwait")                                                             \
              }                                                                                     \
                for (int a_ = 0; a_ < npc; a_++) {                                                  \
                    _Pragma("omp task firstprivate(a_)")                                            \
                    { const int a = ord[a_]; FS_PIECE(GEMM, SYRK, A21r, A22r, a); }                 \
                }                                                                                   \
            }                                                                                       \
            if (bad) return 1;                                                                      \
            ready = 1;                                                                              \
            continue;                                                                               \
        }                                                                                           \
        const int npc = fs_pieces(m, ns, nr, cut, pc, ord);                                         \
        _Pragma("omp parallel for schedule(dynamic, 1) if (team)")                                  \
        for (int a_ = 0; a_ < npc; a_++) {                                                          \
            const int a = ord[a_];                                                                  \
            FS_PIECE(GEMM, SYRK, A21, A22, a);                                                      \
        }                                                                                           \
    }                                                                                                \
    return 0;                                                                                        \
}
FD_STRIPS(fd_strips_d, double, sc_potrf, sc_trsm, BL(dsyrk_), BL(dgemm_))
FD_STRIPS(fd_strips_s, float, sz_potrf, sz_trsm, sz_syrk, sz_gemm)
static int g_fd_fixed = 0;
/* 5.12: the task graph's tiles grow with the order: 128 x 512 below 4500, 192 x 1152 below
 * 11000, 256 x 1536 above (the inner dimension of the updates is the column block: 128 kept the
 * double updates at 150 GF/s where dgemm gives 215). They depend on n only: the same bits for any
 * thread count. Measured on a 4-core Cascade Lake, four threads (bench/dense_5.12/potrf_tiles_cl_T4.txt):
 * double 150 -> 196 GF/s at n = 14949, 160 -> 185 at 8000; single 305 -> 386 at 14949; below
 * 4500 the small tiles stay best. BRISK_FNB / BRISK_FDRB (test): fixed tiles for every order. */
static void fd_tiles(int n, int *nb, int *rb) {
    if (g_fd_fixed || n < 4500) { *nb = FB_NB; *rb = FD_RB; }
    else if (n < 11000) { *nb = 192; *rb = 1152; }
    else { *nb = 256; *rb = 1536; }
    /* 8 December 2026: the task graph (FD_DAG) needs every column block inside one row group, i.e. the row group a
     * multiple of the column block; test settings that are not (BRISK_FNB=48 or 96 with the row group 512) overlapped
     * the diagonal block's solve with the next group's and broke the factorization at its first column */
    if (*nb < 1) *nb = 1;
    if (*rb % *nb) *rb += *nb - *rb % *nb;
}
static int dpotrf_in(int n, double *A, int lda) {
    if (n <= 0) return 0;                      /* 4.25: m = 0 (LAPACK rejects lda = 0) */
    pd_env();
    int info = 0;
    const int fs_ = g_fs_on && n >= FS_MIN && n < FS_TOP;
    if (n < FB_DENSE_MIN && !fs_) { BL(dpotrf_)("L", &n, A, &lda, &info); return info; }
    int nt = 1;
#ifdef _OPENMP
    nt = omp_in_parallel() ? 1 : omp_get_max_threads();
#endif
    if (fs_) return fd_strips_d(A, n, lda, nt > 1);
    if (n < FD_PAR_MIN) return fpanel_tiled_ld(A, n, n, lda, 0);
    int fnb, frb; fd_tiles(n, &fnb, &frb);
    if (nt <= 1) return fd_dag_d(A, n, lda, fnb, frb);   /* (the same tasks, in order: the same bits) */
    int bad = 0;
    const int pm_ = brisk_par_mark();
    #pragma omp parallel
    #pragma omp single
    bad = fd_dag_d(A, n, lda, fnb, frb);
    if (brisk_par_failed(pm_)) schol_oom();     /* (8 December 2026, ISSUES 978: a failure in the region, raised on this thread) */
    return bad;
}
static int spotrf_in(int n, float *A, int lda) {
    if (n <= 0) return 0;
    pd_env();
    int info = 0;
    const int fs_ = g_fs_on && n >= FS_MIN && n < FS_TOP;
    if (n < FB_DENSE_MIN && !fs_) { SFTZ_IN; BL(spotrf_)("L", &n, A, &lda, &info); SFTZ_OUT; return info; }
    int nt = 1;
#ifdef _OPENMP
    nt = omp_in_parallel() ? 1 : omp_get_max_threads();
#endif
    if (fs_) return fd_strips_s(A, n, lda, nt > 1);
    if (n < FD_PAR_MIN) return fpanel_tiled_s(A, n, n, lda, 0);
    int fnb, frb; fd_tiles(n, &fnb, &frb);
    if (nt <= 1) return fd_dag_s(A, n, lda, fnb, frb);   /* (the same tasks, in order: the same bits) */
    int bad = 0;
    const int pm_ = brisk_par_mark();
    #pragma omp parallel
    #pragma omp single
    bad = fd_dag_s(A, n, lda, fnb, frb);
    if (brisk_par_failed(pm_)) schol_oom();     /* (8 December 2026, ISSUES 978: a failure in the region, raised on this thread) */
    return bad;
}
/* (9 December 2026, a test: BRISK_FSLOG=1 prints the order, the precision and the time of every dense Cholesky to stderr) */
static int g_fslog = -1;
static void fslog(char p, int n, double t) {
    if (g_fslog < 0) { const char *e = getenv("BRISK_FSLOG"); g_fslog = e && atoi(e) > 0; }
    if (g_fslog && n >= 256) fprintf(stderr, "fslog %c %d %.4f %.1f\n", p, n, t, (double)n * n * n / 3e9 / (t > 0 ? t : 1e-9));
}
int brisk_dpotrf(int n, double *A, int lda) {
    const double t0 = omp_get_wtime(); const int r = dpotrf_in(n, A, lda); fslog('d', n, omp_get_wtime() - t0); return r;
}
int brisk_spotrf(int n, float *A, int lda) {
    const double t0 = omp_get_wtime(); const int r = spotrf_in(n, A, lda); fslog('s', n, omp_get_wtime() - t0); return r;
}
/* 18 October 2026: the Bunch-Kaufman factorization A = L D L' (lower) of LAPACK's dsytrf with its trailing updates
 * on the threads. dsytrf runs on one core here (OpenBLAS is single-threaded in BRISK, and its own threads would
 * change the bits with their number): the saddle system of the free variables of a sphere SOS (order 4,998) took
 * 1.5 s a factorization against 0.27 s for the threaded Cholesky of M alone. The blocked algorithm of dsytrf /
 * dlasyf (lower, blocks of 64 columns) with the same BLAS calls in the same order; the update of the trailing
 * matrix by the block's columns, A22 -= L21 W', is one block column of 64 at a time in dlasyf, and the block
 * columns write disjoint parts of A, so they run in parallel, each one single-threaded call as before: the factor
 * is the same at any thread count. The panel (the pivot search and its level-2 updates) stays sequential. The
 * result is in dsytrf's format (dsytrs solves with it). Returns LAPACK's info. */
extern void BL(dcopy_)(const int *, const double *, const int *, double *, const int *);
extern void BL(dswap_)(const int *, double *, const int *, double *, const int *);
extern int BL(idamax_)(const int *, const double *, const int *);
extern void BL(dsytf2_)(const char *, const int *, double *, const int *, int *, int *);
extern void BL(dscal_)(const int *, const double *, double *, const int *);
#define SY_NB 64
/* y -= A x (A len x kc, column-major) by fixed chunks of rows on the threads: each row's sum is formed by the same
 * single-threaded call on its chunk, in the same order (checked: the factor equals LAPACK's bit for bit) */
static void sy_gemv_rows(int len, int kc, const double *A, int lda, const double *x, int incx, double *y, int par) {
    const double one = 1.0, mone = -1.0;
    if (kc <= 0) return;
    const int ch = 1024, nch = (len + ch - 1) / ch;
    #pragma omp parallel for schedule(static) if (par && nch > 1 && (double)len * kc >= 2e5)
    for (int c = 0; c < nch; c++) {
        const int r0 = c * ch, rl = len - r0 < ch ? len - r0 : ch;
        BL(dgemv_)("N", &rl, &kc, &mone, A + r0, &lda, x, &incx, &one, y + r0, &IONE);
    }
}
/* dlasyf, lower: factor up to nb columns of the n x n submatrix A (with W, ldw >= n), update the trailing part */
double g_sy_t[3];
static int sy_lasyf(int n, int nb, int *kb_out, double *A, int lda, int *ipiv, double *W, int ldw, int par) {
    const double one = 1.0, mone = -1.0, alpha = (1.0 + sqrt(17.0)) / 8.0;
    int info = 0, k = 1;     /* (1-based as in LAPACK) */
#define AA(i, j) A[((i) - 1) + (size_t)((j) - 1) * lda]
#define WW(i, j) W[((i) - 1) + (size_t)((j) - 1) * ldw]
    for (;;) {
        if ((k >= nb && nb < n) || k > n) break;
        int len = n - k + 1, km1 = k - 1, kstep = 1, kp, imax = 0;
        BL(dcopy_)(&len, &AA(k, k), &IONE, &WW(k, k), &IONE);
        sy_gemv_rows(len, km1, &AA(k, 1), lda, &WW(k, 1), ldw, &WW(k, k), par);
        const double absakk = fabs(WW(k, k));
        double colmax = 0;
        if (k < n) { const int l = n - k; imax = k + BL(idamax_)(&l, &WW(k + 1, k), &IONE); colmax = fabs(WW(imax, k)); }
        if (fmax(absakk, colmax) == 0) { if (info == 0) info = k; kp = k; }
        else {
            if (absakk >= alpha * colmax) kp = k;
            else {
                int l1 = imax - k, l2 = n - imax + 1;
                BL(dcopy_)(&l1, &AA(imax, k), &lda, &WW(k, k + 1), &IONE);
                BL(dcopy_)(&l2, &AA(imax, imax), &IONE, &WW(imax, k + 1), &IONE);
                sy_gemv_rows(len, km1, &AA(k, 1), lda, &WW(imax, 1), ldw, &WW(k, k + 1), par);
                int jmax = k - 1 + BL(idamax_)(&l1, &WW(k, k + 1), &IONE);
                double rowmax = fabs(WW(jmax, k + 1));
                if (imax < n) { const int l3 = n - imax; jmax = imax + BL(idamax_)(&l3, &WW(imax + 1, k + 1), &IONE); rowmax = fmax(rowmax, fabs(WW(jmax, k + 1))); }
                if (absakk >= alpha * colmax * (colmax / rowmax)) kp = k;
                else if (fabs(WW(imax, k + 1)) >= alpha * rowmax) { kp = imax; BL(dcopy_)(&len, &WW(k, k + 1), &IONE, &WW(k, k), &IONE); }
                else { kp = imax; kstep = 2; }
            }
            const int kk = k + kstep - 1;
            if (kp != kk) {
                AA(kp, kp) = AA(kk, kk);
                int l4 = kp - kk - 1;
                BL(dcopy_)(&l4, &AA(kk + 1, kk), &IONE, &AA(kp, kk + 1), &lda);
                if (kp < n) { int l5 = n - kp; BL(dcopy_)(&l5, &AA(kp + 1, kk), &IONE, &AA(kp + 1, kp), &IONE); }
                if (k > 1) BL(dswap_)(&km1, &AA(kk, 1), &lda, &AA(kp, 1), &lda);
                int l6 = kk;
                BL(dswap_)(&l6, &WW(kk, 1), &ldw, &WW(kp, 1), &ldw);
            }
            if (kstep == 1) {
                BL(dcopy_)(&len, &WW(k, k), &IONE, &AA(k, k), &IONE);
                if (k < n) { const double r1 = one / AA(k, k); int l7 = n - k; BL(dscal_)(&l7, &r1, &AA(k + 1, k), &IONE); }
            } else {
                if (k < n - 1) {
                    double d21 = WW(k + 1, k);
                    const double d11 = WW(k + 1, k + 1) / d21, d22 = WW(k, k) / d21, t = one / (d11 * d22 - one);
                    d21 = t / d21;
                    for (int j = k + 2; j <= n; j++) {
                        AA(j, k) = d21 * (d11 * WW(j, k) - WW(j, k + 1));
                        AA(j, k + 1) = d21 * (d22 * WW(j, k + 1) - WW(j, k));
                    }
                }
                AA(k, k) = WW(k, k); AA(k + 1, k) = WW(k + 1, k); AA(k + 1, k + 1) = WW(k + 1, k + 1);
            }
        }
        if (kstep == 1) ipiv[k - 1] = kp; else { ipiv[k - 1] = -kp; ipiv[k] = -kp; }
        k += kstep;
    }
    extern double g_sy_t[3]; const double tsy0 = omp_get_wtime();
    /* A22 -= L21 W' by blocks of nb columns: each block column on its own (the diagonal block's lower triangle by
     * one dgemv a column, the rest by one dgemm), independent of the others */
    {
        const int kk1 = k - 1, nblk = (n - k + nb) / nb;
        #pragma omp parallel for schedule(dynamic, 1) if (par && nblk > 1)
        for (int bj = 0; bj < nblk; bj++) {
            const int j = k + bj * nb, jb = nb < n - j + 1 ? nb : n - j + 1;
            for (int jj = j; jj <= j + jb - 1; jj++) {
                int l = j + jb - jj;
                if (kk1 > 0) BL(dgemv_)("N", &l, &kk1, &mone, &AA(jj, 1), &lda, &WW(jj, 1), &ldw, &one, &AA(jj, jj), &IONE);
            }
            if (j + jb <= n && kk1 > 0) { int r = n - j - jb + 1; BL(dgemm_)("N", "T", &r, &jb, &kk1, &mone, &AA(j + jb, 1), &lda, &WW(j, 1), &ldw, &one, &AA(j + jb, j), &lda); }
        }
    }
    g_sy_t[1] += omp_get_wtime() - tsy0;
    /* L21 in standard form: the interchanges of rows in columns 1:k-1 partly undone, from k-1 back */
    {
        int j = k - 1;
        while (j > 1) {
            const int jj = j; int jp = ipiv[j - 1];
            if (jp < 0) { jp = -jp; j--; }
            j--;
            if (jp != jj && j >= 1) BL(dswap_)(&j, &AA(jp, 1), &lda, &AA(jj, 1), &lda);
        }
    }
#undef AA
#undef WW
    *kb_out = k - 1;
    return info;
}
int brisk_dsytrf(int n, double *A, int lda, int *ipiv) {
    if (n <= 0) return 0;
    const int nb = SY_NB;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_in_parallel() ? 1 : omp_get_max_threads();
#endif
    if (nb >= n) { int info = 0; BL(dsytf2_)("L", &n, A, &lda, ipiv, &info); return info; }
    double *W = brisk_try_malloc(sizeof(double) * (size_t)n * nb);
    if (!W) { int info = 0; BL(dsytf2_)("L", &n, A, &lda, ipiv, &info); return info; }
    int info = 0, k = 1;
    const double tsy = omp_get_wtime(); g_sy_t[1] = 0;
    while (k <= n) {
        int kb, iinfo = 0, m = n - k + 1;
        double *Akk = A + (size_t)(k - 1) + (size_t)(k - 1) * lda;
        if (k <= n - nb) iinfo = sy_lasyf(m, nb, &kb, Akk, lda, ipiv + k - 1, W, n, nt > 1);
        else { BL(dsytf2_)("L", &m, Akk, &lda, ipiv + k - 1, &iinfo); kb = m; }
        if (info == 0 && iinfo > 0) info = iinfo + k - 1;
        for (int j = k; j <= k + kb - 1; j++) { if (ipiv[j - 1] > 0) ipiv[j - 1] += k - 1; else ipiv[j - 1] -= k - 1; }
        k += kb;
    }
    free(W);
    if (getenv("BRISK_SYTIME")) printf("     [brisk_dsytrf N %d: %.3f s, of it the trailing updates %.3f s]\n", n, omp_get_wtime() - tsy, g_sy_t[1]);
    return info;
}
/* 18 October 2026: dsytrf's factor (lower) turned into P A P' = L D L' with one permutation P and a unit lower L, as
 * LAPACK's dsyconv ("C") does for dsytrs2: the off-diagonal entries of the 2 x 2 blocks of D into e (n), the rows
 * of L permuted. Then brisk_dsytrs1 solves with two threaded triangular solves (the panels and fixed chunks of
 * brisk_dtrsv1: the same bits at any thread count) instead of dsytrs's rank-one updates on one core. */
void brisk_dsyconv(int n, double *A, int lda, const int *ipiv, double *e) {
#define AA(i, j) A[(i) + (size_t)(j) * lda]
    e[n - 1] = 0;
    for (int i = 0; i < n; i++) {
        if (i < n - 1 && ipiv[i] < 0) { e[i] = AA(i + 1, i); e[i + 1] = 0; AA(i + 1, i) = 0; i++; }
        else e[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        if (ipiv[i] > 0) {
            const int ip = ipiv[i] - 1;
            for (int j = 0; j < i; j++) { const double t = AA(ip, j); AA(ip, j) = AA(i, j); AA(i, j) = t; }
        } else {
            const int ip = -ipiv[i] - 1;
            for (int j = 0; j < i; j++) { const double t = AA(ip, j); AA(ip, j) = AA(i + 1, j); AA(i + 1, j) = t; }
            i++;
        }
    }
#undef AA
}
static void dtrsv1_d(int trans, const char *dg, int n, const double *L, int lda, double *x);
void brisk_dsytrs1(int n, const double *A, int lda, const int *ipiv, const double *e, double *x) {
#define AA(i, j) A[(i) + (size_t)(j) * lda]
    for (int k = 0; k < n; ) {                                  /* P' x */
        if (ipiv[k] > 0) { const int kp = ipiv[k] - 1; if (kp != k) { const double t = x[k]; x[k] = x[kp]; x[kp] = t; } k++; }
        else { const int kp = -ipiv[k + 1] - 1; if (kp == -ipiv[k] - 1) { const double t = x[k + 1]; x[k + 1] = x[kp]; x[kp] = t; } k += 2; }
    }
    dtrsv1_d(0, "U", n, A, lda, x);
    for (int i = 0; i < n; i++) {                               /* D \ x */
        if (ipiv[i] > 0) x[i] *= 1.0 / AA(i, i);
        else {
            const double akm1k = e[i], akm1 = AA(i, i) / akm1k, ak = AA(i + 1, i + 1) / akm1k, denom = akm1 * ak - 1.0;
            const double bkm1 = x[i] / akm1k, bk = x[i + 1] / akm1k;
            x[i] = (ak * bkm1 - bk) / denom; x[i + 1] = (akm1 * bk - bkm1) / denom;
            i++;
        }
    }
    dtrsv1_d(1, "U", n, A, lda, x);
    for (int k = n - 1; k >= 0; ) {                             /* P x */
        if (ipiv[k] > 0) { const int kp = ipiv[k] - 1; if (kp != k) { const double t = x[k]; x[k] = x[kp]; x[kp] = t; } k--; }
        else { const int kp = -ipiv[k] - 1; if (k > 0 && kp == -ipiv[k - 1] - 1) { const double t = x[k]; x[k] = x[kp]; x[kp] = t; } k -= 2; }   /* (the pair's second row, as swapped forward) */
    }
#undef AA
}

/* 5.11 (a user's patch): L L' x = b, one right-hand side, L lower: the dense Schur solves.
 * OpenBLAS's level-2 solves run on one core (m = 6264: about 19 ms per pair). Here each sweep
 * goes over panels of FB_NB columns; the rows below a panel go in fixed chunks of PS_RB, summed
 * in chunk order: the same bits for any thread count (6 threads: 5.6 ms). Below 2 FB_DENSE_MIN
 * the two level-2 solves. Measured on a 4-core host
 * (bench/threads_5.11/potrs_bench.c): 0.4-0.56 times the two trsv at four threads from n = 3,000,
 * 1.0-1.2 times on one thread; in the solver 2 % less time per iteration at four threads,
 * nothing measurable on one (REPORT_5.11 section 3). */
#define PS_RB 256
#define BRISK_POTRS1(NAME, T, TRSV, GEMV)                                                     \
void NAME(int n, const T *L, int lda, T *x) {                                               \
    if (n < 2 * FB_DENSE_MIN) {                                                             \
        TRSV("L", "N", "N", &n, L, &lda, x, &IONE); TRSV("L", "T", "N", &n, L, &lda, x, &IONE); return; } \
    const T one = 1, mone = -1, zero = 0;                                                   \
    T *wk = brisk_try_malloc(sizeof(T) * (size_t)((n + PS_RB - 1) / PS_RB) * FB_NB);                  \
    if (!wk) {   /* (8 December 2026, ISSUES 978: not checked before; the LAPACK solves instead, other bits) */ \
        TRSV("L", "N", "N", &n, L, &lda, x, &IONE); TRSV("L", "T", "N", &n, L, &lda, x, &IONE); return; } \
    _Pragma("omp parallel if (!omp_in_parallel())")                                         \
    {                                                                                       \
        for (int j = 0; j < n; j += FB_NB) {                                                \
            const int w = j + FB_NB < n ? FB_NB : n - j, r0 = j + w, nch = (n - r0 + PS_RB - 1) / PS_RB; \
            _Pragma("omp single")                                                           \
            TRSV("L", "N", "N", &w, L + j + (size_t)j * lda, &lda, x + j, &IONE);           \
            _Pragma("omp for schedule(static)")                                             \
            for (int c = 0; c < nch; c++) {                                                 \
                const int a = r0 + c * PS_RB, len = a + PS_RB <= n ? PS_RB : n - a;         \
                GEMV("N", &len, &w, &mone, L + a + (size_t)j * lda, &lda, x + j, &IONE, &one, x + a, &IONE); \
            }                                                                               \
        }                                                                                   \
        for (int j = (n - 1) / FB_NB * FB_NB; j >= 0; j -= FB_NB) {                         \
            const int w = j + FB_NB < n ? FB_NB : n - j, r0 = j + w, nch = (n - r0 + PS_RB - 1) / PS_RB; \
            _Pragma("omp for schedule(static)")                                             \
            for (int c = 0; c < nch; c++) {                                                 \
                const int a = r0 + c * PS_RB, len = a + PS_RB <= n ? PS_RB : n - a;         \
                GEMV("T", &len, &w, &one, L + a + (size_t)j * lda, &lda, x + a, &IONE, &zero, wk + (size_t)c * FB_NB, &IONE); \
            }                                                                               \
            _Pragma("omp single")                                                           \
            {                                                                               \
                for (int c = 0; c < nch; c++) for (int i = 0; i < w; i++) x[j + i] -= wk[(size_t)c * FB_NB + i]; \
                TRSV("L", "T", "N", &w, L + j + (size_t)j * lda, &lda, x + j, &IONE);       \
            }                                                                               \
        }                                                                                   \
    }                                                                                       \
    free(wk);                                                                               \
}
BRISK_POTRS1(brisk_dpotrs1, double, BL(dtrsv_), BL(dgemv_))
/* 5.12: one sweep of the above (trans 0: L x = b, 1: L' x = b), for the Lanczos step lengths on
 * dense blocks (L^{-1} D L^{-T} v): the same panels and fixed chunks, so the same bits for any
 * thread count. Below 2 FB_DENSE_MIN, and inside a parallel region, the level-2 solve. */
static void dtrsv1_d(int trans, const char *dg, int n, const double *L, int lda, double *x);
void brisk_dtrsv1(int trans, int n, const double *L, int lda, double *x) { dtrsv1_d(trans, "N", n, L, lda, x); }
/* (dg "U": L with a unit diagonal, the solves of brisk_dsytrs1) */
static void dtrsv1_d(int trans, const char *dg, int n, const double *L, int lda, double *x) {
    if (n < 2 * FB_DENSE_MIN) { BL(dtrsv_)("L", trans ? "T" : "N", dg, &n, L, &lda, x, &IONE); return; }
    const double one = 1, mone = -1, zero = 0;
    double *wk = trans ? malloc(sizeof(double) * (size_t)((n + PS_RB - 1) / PS_RB) * FB_NB) : NULL;
    if (trans && !wk) { BL(dtrsv_)("L", "T", dg, &n, L, &lda, x, &IONE); return; }   /* (8 December 2026, ISSUES 978: not checked before; the LAPACK solve instead, other bits) */
    /* 5.12: the same panels inside a parallel region, on one thread there (it fell back to
     * dtrsv: other bits than at the top level) */
    #pragma omp parallel if (!omp_in_parallel())
    {
        if (!trans) for (int j = 0; j < n; j += FB_NB) {
            const int w = j + FB_NB < n ? FB_NB : n - j, r0 = j + w, nch = (n - r0 + PS_RB - 1) / PS_RB;
            #pragma omp single
            BL(dtrsv_)("L", "N", dg, &w, L + j + (size_t)j * lda, &lda, x + j, &IONE);
            #pragma omp for schedule(static)
            for (int c = 0; c < nch; c++) {
                const int a = r0 + c * PS_RB, len = a + PS_RB <= n ? PS_RB : n - a;
                BL(dgemv_)("N", &len, &w, &mone, L + a + (size_t)j * lda, &lda, x + j, &IONE, &one, x + a, &IONE);
            }
        }
        else for (int j = (n - 1) / FB_NB * FB_NB; j >= 0; j -= FB_NB) {
            const int w = j + FB_NB < n ? FB_NB : n - j, r0 = j + w, nch = (n - r0 + PS_RB - 1) / PS_RB;
            #pragma omp for schedule(static)
            for (int c = 0; c < nch; c++) {
                const int a = r0 + c * PS_RB, len = a + PS_RB <= n ? PS_RB : n - a;
                BL(dgemv_)("T", &len, &w, &one, L + a + (size_t)j * lda, &lda, x + a, &IONE, &zero, wk + (size_t)c * FB_NB, &IONE);
            }
            #pragma omp single
            {
                for (int c = 0; c < nch; c++) for (int i = 0; i < w; i++) x[j + i] -= wk[(size_t)c * FB_NB + i];
                BL(dtrsv_)("L", "T", dg, &w, L + j + (size_t)j * lda, &lda, x + j, &IONE);
            }
        }
    }
    free(wk);
}
BRISK_POTRS1(brisk_spotrs1, float, BL(strsv_), BL(sgemv_))
/* 5.12: L L' X = B for k right-hand sides (X n x k, leading dimension ldx): the panels and fixed
 * chunks of brisk_*potrs1 with a product of k columns per chunk, so that L is read once for all the
 * columns instead of once per column by a level-2 solve on one thread (the Schur solves of the
 * embedding with two or three right-hand sides). The same bits for any thread count. */
#define BRISK_POTRSK(NAME, T, TRSM, GEMM, POTRS1)                                             \
void NAME(int n, int k, const T *L, int lda, T *X, int ldx) {                               \
    if (k <= 0) return;                                                                     \
    if (k == 1) { POTRS1(n, L, lda, X); return; }                                           \
    const T one = 1, mone = -1, zero = 0;                                                   \
    if (n < 2 * FB_DENSE_MIN) {                                                             \
        TRSM("L", "L", "N", "N", &n, &k, &one, L, &lda, X, &ldx);                           \
        TRSM("L", "L", "T", "N", &n, &k, &one, L, &lda, X, &ldx); return; }                 \
    T *wk = brisk_try_malloc(sizeof(T) * (size_t)((n + PS_RB - 1) / PS_RB) * FB_NB * k);              \
    if (!wk) {   /* (8 December 2026, ISSUES 978: not checked before; the LAPACK solves instead, other bits) */ \
        TRSM("L", "L", "N", "N", &n, &k, &one, L, &lda, X, &ldx);                           \
        TRSM("L", "L", "T", "N", &n, &k, &one, L, &lda, X, &ldx); return; }                 \
    _Pragma("omp parallel if (!omp_in_parallel())")                                         \
    {                                                                                       \
        for (int j = 0; j < n; j += FB_NB) {                                                \
            const int w = j + FB_NB < n ? FB_NB : n - j, r0 = j + w, nch = (n - r0 + PS_RB - 1) / PS_RB; \
            _Pragma("omp single")                                                           \
            TRSM("L", "L", "N", "N", &w, &k, &one, L + j + (size_t)j * lda, &lda, X + j, &ldx); \
            _Pragma("omp for schedule(static)")                                             \
            for (int c = 0; c < nch; c++) {                                                 \
                const int a = r0 + c * PS_RB, len = a + PS_RB <= n ? PS_RB : n - a;         \
                GEMM("N", "N", &len, &k, &w, &mone, L + a + (size_t)j * lda, &lda, X + j, &ldx, &one, X + a, &ldx); \
            }                                                                               \
        }                                                                                   \
        for (int j = (n - 1) / FB_NB * FB_NB; j >= 0; j -= FB_NB) {                         \
            const int w = j + FB_NB < n ? FB_NB : n - j, r0 = j + w, nch = (n - r0 + PS_RB - 1) / PS_RB; \
            _Pragma("omp for schedule(static)")                                             \
            for (int c = 0; c < nch; c++) {                                                 \
                const int a = r0 + c * PS_RB, len = a + PS_RB <= n ? PS_RB : n - a;         \
                GEMM("T", "N", &w, &k, &len, &one, L + a + (size_t)j * lda, &lda, X + a, &ldx, &zero, wk + (size_t)c * FB_NB * k, &w); \
            }                                                                               \
            _Pragma("omp single")                                                           \
            {                                                                               \
                for (int c = 0; c < nch; c++)                                               \
                    for (int q = 0; q < k; q++) {                                           \
                        const T *wc = wk + (size_t)c * FB_NB * k + (size_t)q * w; T *xq = X + j + (size_t)q * ldx; \
                        for (int i = 0; i < w; i++) xq[i] -= wc[i];                         \
                    }                                                                       \
                TRSM("L", "L", "T", "N", &w, &k, &one, L + j + (size_t)j * lda, &lda, X + j, &ldx); \
            }                                                                               \
        }                                                                                   \
    }                                                                                       \
    free(wk);                                                                               \
}
BRISK_POTRSK(brisk_dpotrsk, double, BL(dtrsm_), BL(dgemm_), brisk_dpotrs1)
BRISK_POTRSK(brisk_spotrsk, float, BL(strsm_), BL(sgemm_), brisk_spotrs1)
/* 5.12: the full inverse of an SPD matrix from its Cholesky factor (the HKM method's Z^{-1}),
 * from n = 768 outside parallel regions: column panels of 128, W = L^{-1} by triangular solves of
 * the identity's panels, then Z^{-1} = W' W by a triangular product per panel, both panel loops
 * on the threads (each panel by single-threaded BLAS on one thread: the same bits for any thread
 * count), and the upper triangle copied. LAPACK's dpotri ran on one core: at n = 2000 115 ms
 * against 44 ms at four threads (141 ms on one; bench/dense_5.12/potri_bench.c); the results
 * agree to 3e-15 relative. A: the factor in the lower triangle on entry, the full inverse on
 * exit. Returns LAPACK's info (from dpotri below the threshold). */
int brisk_dpotri_full(int n, double *A, int lda) {
    if (n < 768 || lda != n) {
        int info;
        BL(dpotri_)("L", &n, A, &lda, &info);
        if (info == 0) for (int j = 0; j < n; j++) for (int i = j + 1; i < n; i++) A[j + (size_t)i * lda] = A[i + (size_t)j * lda];
        return info;
    }
    for (int j = 0; j < n; j++) if (!(A[j + (size_t)j * lda] != 0)) return j + 1;
    /* 5.16 (ISSUES 83): the same panels inside a parallel region (a loop over blocks runs them on
     * one thread, with a work array of its own). Until 5.15 LAPACK's dpotri ran there: a block of
     * order >= 768 among several blocks got other bits at one thread (no active region) than at
     * two or more (a user's f24_fixed__007: 32 iterations at one thread, 28 at two). */
    static _Thread_local double *Ws = NULL; static _Thread_local size_t wn = 0;   /* (per thread: two solves outside any parallel region on two threads, ISSUES 454) */
    const int inner = omp_in_parallel();
    double *W;
    if (inner) { W = brisk_try_malloc(sizeof(double) * (size_t)n * n); if (!W) { int info; BL(dpotri_)("L", &n, A, &lda, &info); return info; } }
    else {
        if ((size_t)n * n > wn) { free(Ws); Ws = NULL; wn = 0; Ws = brisk_try_malloc(sizeof(double) * ((size_t)n * n)); brisk_persist(Ws); wn = (size_t)n * n; if (!Ws) { wn = 0; int info; BL(dpotri_)("L", &n, A, &lda, &info); return info; } }
        W = Ws;
    }
    const double one = 1.0;
    const int nb = 128, np = (n + nb - 1) / nb;
    #pragma omp parallel for schedule(dynamic, 1) if (!inner)
    for (int p = 0; p < np; p++) {             /* W(j0:, J) = L(j0:, j0:)^{-1} I(j0:, J) */
        const int j0 = p * nb, nj = j0 + nb < n ? nb : n - j0, r = n - j0;
        for (int j = j0; j < j0 + nj; j++) { double *w = W + (size_t)j * n; memset(w + j0, 0, sizeof(double) * r); w[j] = 1.0; }
        BL(dtrsm_)("L", "L", "N", "N", &r, &nj, &one, A + j0 + (size_t)j0 * n, &n, W + j0 + (size_t)j0 * n, &n);
    }
    #pragma omp parallel for schedule(dynamic, 1) if (!inner)
    for (int p = 0; p < np; p++) {             /* A(j0:, J) = W(j0:, j0:)' W(j0:, J) */
        const int j0 = p * nb, nj = j0 + nb < n ? nb : n - j0, r = n - j0;
        for (int j = j0; j < j0 + nj; j++) memcpy(A + j0 + (size_t)j * n, W + j0 + (size_t)j * n, sizeof(double) * r);
        BL(dtrmm_)("L", "L", "T", "N", &r, &nj, &one, W + j0 + (size_t)j0 * n, &n, A + j0 + (size_t)j0 * n, &n);
    }
    #pragma omp parallel for schedule(static) if (!inner)
    for (int j = 0; j < n; j++) for (int i = j + 1; i < n; i++) A[j + (size_t)i * n] = A[i + (size_t)j * n];
    if (inner) free(W);
    return 0;
}
/* 5.12: Householder tridiagonalization of a symmetric matrix (lower triangle), LAPACK's dsytrd
 * with uplo "L" (the same reflectors, d, e, tau, so that dormtr applies them), with its two costly
 * parts on the threads: the product of the trailing matrix with each Householder vector (half
 * of the 4/3 n^3 flops, memory-bound: one thread was 93 ms at n = 1001) in fixed column panels of
 * equal area whose partial vectors are added in panel order, and the rank-2k update after each
 * panel of 32 columns in fixed column blocks of 128. The panels and blocks depend on the sizes
 * only, so the bits do not depend on the thread count. Below order 256 LAPACK's dsytrd. */
extern void BL(dlarfg_)(const int *, double *, double *, const int *, double *);
extern void BL(dsytd2_)(const char *, const int *, double *, const int *, double *, double *, double *, int *);
extern void BL(dsyr2k_)(const char *, const char *, const int *, const int *, const double *, const double *, const int *,
                        const double *, const int *, const double *, double *, const int *);
extern void BL(dscal_)(const int *, const double *, double *, const int *);
#define TRD_NB 32
#define TRD_NX 128
#define TRD_PMAX 32
/* All the functions below run inside one parallel region per tridiagonalization (orphaned
 * work-sharing): a region per column cost more than the column's work when the caller is itself
 * in a parallel region (an inactive one, a loop over blocks with one block): libgomp creates the
 * threads of a nested team anew for each region (swissroll, n = 799: 120 ms a reduction against
 * 31 ms outside such a loop). */
/* y = A x for A s x s symmetric (lower, ld lda); buf: TRD_PMAX * s doubles */
static void trd_symv(int s, const double *A, int lda, const double *x, double *y, double *buf) {
    const double one = 1.0, zero = 0.0;
    if (s < 512) {
        #pragma omp single
        BL(dsymv_)("L", &s, &one, A, &lda, x, &IONE, &zero, y, &IONE);
        return;
    }
    int P = s / 128; if (P < 4) P = 4; if (P > TRD_PMAX) P = TRD_PMAX;
    int cut[TRD_PMAX + 1];
    for (int b = 0; b <= P; b++) cut[b] = (int)(s - s * sqrt(1.0 - (double)b / P) + 0.5);
    cut[0] = 0; cut[P] = s;
    #pragma omp for schedule(dynamic, 1)
    for (int b = 0; b < P; b++) {
        const int c0 = cut[b], c1 = cut[b + 1], nc = c1 - c0, nr = s - c1;
        double *w = buf + (size_t)b * s;
        if (nc <= 0) continue;
        BL(dsymv_)("L", &nc, &one, A + c0 + (size_t)c0 * lda, &lda, x + c0, &IONE, &zero, w + c0, &IONE);
        if (nr > 0) {
            BL(dgemv_)("N", &nr, &nc, &one, A + c1 + (size_t)c0 * lda, &lda, x + c0, &IONE, &zero, w + c1, &IONE);
            BL(dgemv_)("T", &nr, &nc, &one, A + c1 + (size_t)c0 * lda, &lda, x + c1, &IONE, &one, w + c0, &IONE);
        }
    }
    #pragma omp for schedule(static)
    for (int i = 0; i < s; i++) {
        double t = 0;
        for (int b = 0; b < P && cut[b] <= i; b++) if (cut[b + 1] > cut[b]) t += buf[(size_t)b * s + i];
        y[i] = t;
    }
}
/* C -= V W' + W V' (lower, s x s), V and W s x k: fixed column blocks of 128 */
static void trd_syr2k(int s, int k, const double *V, int ldv, const double *W, int ldw, double *C, int ldc) {
    const double one = 1.0, mone = -1.0;
    const int nbk = 128, np = (s + nbk - 1) / nbk;
    #pragma omp for schedule(dynamic, 1)
    for (int p = 0; p < np; p++) {
        const int j0 = p * nbk, nj = s - j0 < nbk ? s - j0 : nbk, nr = s - j0 - nj;
        BL(dsyr2k_)("L", "N", &nj, &k, &mone, V + j0, &ldv, W + j0, &ldw, &one, C + j0 + (size_t)j0 * ldc, &ldc);
        if (nr > 0) {
            BL(dgemm_)("N", "T", &nr, &nj, &k, &mone, V + j0 + nj, &ldv, W + j0, &ldw, &one, C + j0 + nj + (size_t)j0 * ldc, &ldc);
            BL(dgemm_)("N", "T", &nr, &nj, &k, &mone, W + j0 + nj, &ldw, V + j0, &ldv, &one, C + j0 + nj + (size_t)j0 * ldc, &ldc);
        }
    }
}
/* LAPACK's dlatrd, uplo "L": the first nb columns of the k x k matrix A, W k x nb */
static void trd_latrd(int k, int nb, double *A, int lda, double *e, double *tau, double *W, int ldw, double *buf) {
    const double one = 1.0, zero = 0.0, mone = -1.0;
    for (int i = 0; i < nb; i++) {
        const int r = k - i;
        int q = k - i - 1;
        double *ai = A + (i + 1) + (size_t)i * lda, *wi = W + (i + 1) + (size_t)i * ldw, *wt = W + (size_t)i * ldw;
        #pragma omp single
        {
            if (i > 0) {
                BL(dgemv_)("N", &r, &i, &mone, A + i, &lda, W + i, &ldw, &one, A + i + (size_t)i * lda, &IONE);
                BL(dgemv_)("N", &r, &i, &mone, W + i, &ldw, A + i, &lda, &one, A + i + (size_t)i * lda, &IONE);
            }
            if (i < k - 1) {
                BL(dlarfg_)(&q, ai, A + (i + 2 < k ? i + 2 : k - 1) + (size_t)i * lda, &IONE, tau + i);
                e[i] = ai[0]; ai[0] = 1.0;
            }
        }
        if (i < k - 1) {
            trd_symv(q, A + (i + 1) + (size_t)(i + 1) * lda, lda, ai, wi, buf);
            #pragma omp single
            {
                if (i > 0) {
                    BL(dgemv_)("T", &q, &i, &one, W + (i + 1), &ldw, ai, &IONE, &zero, wt, &IONE);
                    BL(dgemv_)("N", &q, &i, &mone, A + (i + 1), &lda, wt, &IONE, &one, wi, &IONE);
                    BL(dgemv_)("T", &q, &i, &one, A + (i + 1), &lda, ai, &IONE, &zero, wt, &IONE);
                    BL(dgemv_)("N", &q, &i, &mone, W + (i + 1), &ldw, wt, &IONE, &one, wi, &IONE);
                }
                BL(dscal_)(&q, tau + i, wi, &IONE);
                const double alpha = -0.5 * tau[i] * BL(ddot_)(&q, wi, &IONE, ai, &IONE);
                BL(daxpy_)(&q, &alpha, ai, &IONE, wi, &IONE);
            }
        }
    }
}
int brisk_dsytrd_low(int n, double *A, int lda, double *d, double *e, double *tau) {
    int info = 0;
    if (n < 256) {
        int lwork = -1; double wq;
        BL(dsytrd_)("L", &n, A, &lda, d, e, tau, &wq, &lwork, &info);
        lwork = (int)wq + 1;
        double *work = brisk_try_malloc(sizeof(double) * (size_t)lwork), w1_;
        double *wuse = work ? work : &w1_; if (!work) lwork = 1;   /* (8 December 2026, ISSUES 978: not checked before; LAPACK's unblocked reduction then, other bits) */
        BL(dsytrd_)("L", &n, A, &lda, d, e, tau, wuse, &lwork, &info);
        free(work);
        return info;
    }
    double *W = brisk_try_malloc(sizeof(double) * (size_t)n * TRD_NB), *buf = brisk_try_malloc(sizeof(double) * (size_t)n * TRD_PMAX);
    if (!W || !buf) { free(W); free(buf); return -1; }
    int iend = 0;
    #pragma omp parallel if (!omp_in_parallel())
    {
        int i = 0;
        for (; i + 1 <= n - TRD_NX; i += TRD_NB) {
            const int k = n - i;
            trd_latrd(k, TRD_NB, A + i + (size_t)i * lda, lda, e + i, tau + i, W, k, buf);
            trd_syr2k(k - TRD_NB, TRD_NB, A + (i + TRD_NB) + (size_t)i * lda, lda, W + TRD_NB, k, A + (i + TRD_NB) + (size_t)(i + TRD_NB) * lda, lda);
            #pragma omp single
            for (int j = i; j < i + TRD_NB; j++) { A[(j + 1) + (size_t)j * lda] = e[j]; d[j] = A[j + (size_t)j * lda]; }
        }
        #pragma omp single
        iend = i;
    }
    const int nl = n - iend;
    BL(dsytd2_)("L", &nl, A + iend + (size_t)iend * lda, &lda, d + iend, e + iend, tau + iend, &info);
    free(W); free(buf);
    return info;
}

/* 4.24: BRISK owns the threads: OpenBLAS runs single-threaded (its pthread workers spin
 * next to the OpenMP ones: case14 0.02 -> 0.14 s at 2 threads; its threaded kernels also
 * change the results with the thread count). BRISK_BLASMT=1 keeps OpenBLAS threading. */
static int blas_T_host = 0;      /* the OpenBLAS thread count found at the first call of a run */
#ifdef __APPLE__
/* 5.11 (a user's report, 8 October 2026): on macOS the BLAS is Accelerate, which runs threads of
 * its own: trto5 at -threads 1 used 200 % of the CPU on an M1 and 400 % on an Intel i9, and on
 * the M1 the iteration count changed from run to run (its threaded kernels add in an order of
 * their own). BLASSetThreading (macOS 15; the setting is per thread) asks for one thread:
 * value 1 (BLAS_THREADING_SINGLE_THREADED of vecLib's thread_api.h; 0 lets Accelerate decide).
 * Looked up at run time, so that older systems and other BLAS libraries are left as they are;
 * set on the calling thread and on every OpenMP thread, and the caller's setting is given back
 * at the end of a library call (BLASGetThreading).
 * 5.15: before macOS 15 (no BLASSetThreading) VECLIB_MAXIMUM_THREADS=1 is set in the process,
 * unless it is set already. Accelerate reads it at its first threaded call, so setting it here,
 * before BRISK's first BLAS call, is enough (the variable outside the process is not needed).
 * Without it, on an M3 under macOS 14 at -threads 1, 3-5 % of the runs of theta4 took another
 * path (Accelerate's LAPACK ran on 7 dispatch threads); with it, 200 of 200 runs were the same.
 * In a library host the setting stays for the rest of the process (as when the user sets it). */
#include <dlfcn.h>
static int (*accel_set)(unsigned) = NULL;
static unsigned (*accel_get)(void) = NULL;
static int accel_looked = 0;
static long accel_host = -1;          /* the caller's setting, to give back (-1: none saved) */
static void accel_single(void) {
    if (!accel_looked) {
        accel_looked = 1;
        accel_set = (int (*)(unsigned))dlsym(RTLD_DEFAULT, "BLASSetThreading");
        accel_get = (unsigned (*)(void))dlsym(RTLD_DEFAULT, "BLASGetThreading");
    }
    if (!accel_set) { if (!getenv("VECLIB_MAXIMUM_THREADS")) setenv("VECLIB_MAXIMUM_THREADS", "1", 1); return; }
    if (accel_get && accel_host < 0) accel_host = (long)accel_get();
    (void)accel_set(1u);
    #pragma omp parallel
    (void)accel_set(1u);
}
#endif
#if !defined(__APPLE__) && !defined(_WIN32)
/* 27 October 2026 (a user's report, ISSUES 708): MKL, MATLAB's BLAS and LAPACK in the MEX file. Inside MATLAB MKL and
 * BRISK share one OpenMP runtime (Intel's libiomp5), and MKL takes its thread count from it, i.e. from BRISK's own
 * omp_set_num_threads: the same dsyevd of a 60 x 60 block returned other eigenvectors at -threads 1, 4 and 16, a threaded
 * dpotrf of the Schur matrix other bits from call to call, and a cut SDP of PolyOpt took 30 iterations at one thread
 * and 32 at four, with Intel's runtime and MKL under the command-line solver too (the busy-machine rule also changes the
 * count during a solve). MKL_NUM_THREADS and MATLAB's maxNumCompThreads(1) (which sets the OpenMP count that BRISK sets
 * again) change nothing; MKL's per-thread setting does. As for OpenBLAS: one MKL thread on the calling thread during
 * the call (in BRISK's parallel regions MKL runs on one thread by itself), the caller's setting given back at the end.
 * Looked up at run time: without MKL nothing happens. (The user's fix, judged here: the same iterates at 1 to 16
 * threads on his laptop; this host has no MKL by default.) */
#include <dlfcn.h>
static int (*mkl_set_local)(int) = NULL;
static int mkl_looked = 0, mkl_host = -1;    /* the caller's setting, to give back (-1: none saved) */
static int mkl_unrepro = 0;                  /* MKL found without its reproducible mode, which could not be set */
/* 27 October 2026 (ISSUES 708): with one MKL thread a call, MKL still took other code paths from run to run at more
 * than one BRISK thread (a user's cut SDP, cutsdp_4, under MKL 2026.2 and Intel's OpenMP runtime: 29, 30, 31 and 33
 * iterations in four runs at 4 threads, with MKL_NUM_THREADS=1 too): outside its reproducible mode MKL chooses kernels
 * by the alignment of the arrays in memory, which BRISK's threads allocate in an order of their own. MKL_CBWR=AUTO (the
 * mode of the processor's own code path, documented by Intel for run-to-run reproducibility) gave one result at 1, 2, 3
 * and 4 threads on three of the user's SDPs, at the same speed. The command line sets MKL_CBWR=AUTO in its environment
 * unless the user set it (main.c, before MKL's first call); a library host (MATLAB, Python) has started MKL before
 * BRISK runs, when the mode can no longer change: BRISK asks for it, and when it is refused says so in the log. */
static int mkl_sym2(const char *a, const char *b, void **out) {
    static const char *const lib[] = { "mkl.so", "libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so",
                                       "libmkl_intel_lp64.so.3", "libmkl_intel_lp64.so.2", "libmkl_intel_lp64.so",
                                       "libmkl_intel_thread.so.3", "libmkl_intel_thread.so.2", "libmkl_gnu_thread.so.3",
                                       "libmkl_gnu_thread.so.2", "libmkl_core.so.3", "libmkl_core.so.2", "libmkl_core.so" };
    const char *sym[2] = { a, b };
    *out = NULL;
    /* (RTLD_DEFAULT is the null pointer on Linux: the process-wide lookup is made apart, not through a handle test) */
    for (int j = 0; j < 2 && !*out; j++) *out = dlsym(RTLD_DEFAULT, sym[j]);
    for (int i = 0; i < (int)(sizeof lib / sizeof *lib) && !*out; i++) {
        void *h = dlopen(lib[i], RTLD_NOW | RTLD_NOLOAD);
        for (int j = 0; h && j < 2 && !*out; j++) *out = dlsym(h, sym[j]);
        if (h && !*out) dlclose(h);    /* (a handle that gave the function stays open) */
    }
    return *out != NULL;
}
int brisk_blas_unreproducible(void) { return mkl_unrepro; }
static void mkl_single(void) {
    if (!mkl_looked) {
        /* MATLAB's mkl.so exports only mkl_serv_set_num_threads_local and is opened by libmwblas without RTLD_GLOBAL,
         * so it is also looked for by name (never loaded here: RTLD_NOLOAD) */
        /* (MKL 2025 and later name their libraries .so.3; the setting is exported by the interface library
         * libmkl_intel_lp64 or by libmkl_rt, by the threading library as mkl_serv_set_num_threads_local) */
        /* the reproducible mode (MKL_CBWR_BRANCH = 1 asks for the branch; MKL_CBWR_BRANCH_OFF = 1 is off, MKL_CBWR_OFF = 0
         * unset, MKL_CBWR_AUTO = 2; success 0): asked for before
         * BRISK's first BLAS call when MKL is already in the process (a host where BRISK is MKL's first user), and again
         * after it (MATLAB's libmwblas opens mkl.so at its first call), when MKL refuses a change once it has run */
        void *fg = NULL, *fs = NULL;
        for (int pass = 0; pass < 2; pass++) {
            if (pass) { const int one = 1; const double x = 0; (void)BL(ddot_)(&one, &x, &one, &x, &one); }
            if (mkl_sym2("MKL_CBWR_Get", "mkl_serv_cbwr_get", &fg) && ((int (*)(int))fg)(1) <= 1)
                mkl_unrepro = !(mkl_sym2("MKL_CBWR_Set", "mkl_serv_cbwr_set", &fs) && ((int (*)(int))fs)(2) == 0);
            else if (fg) mkl_unrepro = 0;
        }
        void *f = NULL;
        if (mkl_sym2("MKL_Set_Num_Threads_Local", "mkl_serv_set_num_threads_local", &f)) mkl_set_local = (int (*)(int))f;
        mkl_looked = 1;
    }
    if (!mkl_set_local) return;
    const int prev = mkl_set_local(1);
    if (mkl_host < 0) mkl_host = prev;
}
#else
int brisk_blas_unreproducible(void) { return 0; }
#endif
void brisk_threads_init(void) {
    if (getenv("BRISK_BLASMT")) return;
#ifdef __APPLE__
    accel_single();
#elif !defined(_WIN32)
    mkl_single();
#endif
    if (BL(openblas_set_num_threads)) {
        if (BL(openblas_get_num_threads) && blas_T_host == 0) { const int t = BL(openblas_get_num_threads)(); if (t > 1) blas_T_host = t; }
        BL(openblas_set_num_threads)(1);
    }
}
/* Library interfaces: the host gets its OpenBLAS thread count back when the call returns.
 * A host that shares this OpenBLAS (Python with SciPy and BLAS=scipy, Octave) was left with
 * one BLAS thread for the rest of the process: scipy dgemm, n = 1500, 0.06 -> 0.13 s on two
 * cores after the first solve. */
void brisk_threads_restore(void) {
#ifdef __APPLE__
    if (accel_set && accel_host >= 0) (void)accel_set((unsigned)accel_host);
    accel_host = -1;
#elif !defined(_WIN32)
    if (mkl_set_local && mkl_host >= 0) (void)mkl_set_local(mkl_host);
    mkl_host = -1;
#endif
    if (blas_T_host > 1 && BL(openblas_set_num_threads)) BL(openblas_set_num_threads)(blas_T_host);
    blas_T_host = 0;
}

/* 4.24: tiled dgemm / dsymm for large products, parallel outside parallel regions. The
 * tiles are fixed by the sizes, so the arithmetic is the same for any thread count;
 * below PD_MIN (m n k) the plain BLAS call. */
#define PD_MIN 8e6
/* 4.25: 2048 x 512 tiles (1024 x 256 in 4.24 cost 29% against one dgemm at n = 5000 - A was
 * packed once per column tile - and made maxG55/60 10-15% slower than 4.13; now 11%) */
static int PD_RB = 2048, PD_CB = 512;   /* fixed tiles (BRISK_PDRB, BRISK_PDCB): they define the arithmetic */
static int pd_cb_fixed = 0;
static void pd_env(void) {
    /* 5.16: called from several threads at once (pdgemm inside the parallel Schur loops; a
     * ThreadSanitizer run reported it): the settings are read once, under a lock, and published
     * with release/acquire order, so no thread sees the flag before the values */
    static int done = 0;
    if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
    #pragma omp critical(brisk_pd_env)
    if (!__atomic_load_n(&done, __ATOMIC_RELAXED)) {
        const char *e;
        if ((e = getenv("BRISK_PDRB"))) PD_RB = atoi(e);
        if ((e = getenv("BRISK_SPOTRFFTZ"))) g_sftz = atoi(e);      /* (0: off; 2: subnormal operands read as zero as well) */
        if ((e = getenv("BRISK_PDCB"))) { PD_CB = atoi(e); pd_cb_fixed = 1; }
        if ((e = getenv("BRISK_FNB"))) { FB_NB = atoi(e); g_fd_fixed = 1; }
        if ((e = getenv("BRISK_FDRB"))) { FD_RB = atoi(e); g_fd_fixed = 1; }
        if ((e = getenv("BRISK_FDPARMIN"))) FD_PAR_MIN = atoi(e);
        if ((e = getenv("BRISK_DENSECHOL"))) g_fs_on = atoi(e) > 0;      /* (the dense Cholesky by column strips below FS_TOP, on by default since 9 December 2026; 0 the task graph everywhere) */
        if ((e = getenv("BRISK_FSTOP")) && atoi(e) >= 1) FS_TOP = atoi(e);
        if ((e = getenv("BRISK_FSLA"))) g_fs_la = atoi(e) > 0;   /* (the strips' look-ahead: 0 off, a test) */
        if ((e = getenv("BRISK_FSNB")) && atoi(e) >= 8) FS_NB = atoi(e);
        if ((e = getenv("BRISK_FSNS")) && atoi(e) >= 1) FS_NS = atoi(e);
        if ((e = getenv("BRISK_FSNR")) && atoi(e) >= 1) FS_NR = atoi(e);
        if ((e = getenv("BRISK_FSMIN")) && atoi(e) >= 1) FS_MIN = atoi(e);
        __atomic_store_n(&done, 1, __ATOMIC_RELEASE);
    }
}
/* 5.12: the reference tiles and verified fast cuts. The fixed tiles below (pd_ref_*) define the
 * arithmetic: they depend on the sizes only, so the bits do not depend on the thread count. Two
 * faster ways give the same bits whenever the BLAS computes every entry the same way wherever
 * it sits in the cut (OpenBLAS does from order ~1000, not always below): one call on one thread
 * (the reference tiles pack the large operand once per tile: 17-19 % more at n = 1761 ... 3000)
 * and one tile per thread otherwise (better balanced than the fixed tiles). Neither is assumed:
 * for each kind and size at a thread count both ways are computed once on random data of that
 * size, leading dimensions and alignment (pd_verify), and the fast way is used only if the bits
 * are the same (OpenBLAS: yes at n = 1000-3000 for every cut on multiples of 16; at n = 500 not
 * for three tiles). Two extra products per size and thread count; above 256 MB of result no
 * check (the reference). Side "R" products are cut in row tiles of PD_CB (512) since 5.12: with tiles of
 * PD_RB (2048) a product of order below 2048 was one tile, on one thread (maxG32: half of the
 * solve). BRISK_PDDBG=1: the verdicts. */
/* 5.12: below 1024 columns the column tiles are 128 wide (were 512: a product of order 462 was one
 * tile, on one thread; bench/dense_5.12/trsm_blocked.txt). By the size only: the same bits for
 * any thread count. */
static inline int pd_cb(int len) { return (len < 1024 && !pd_cb_fixed) ? 128 : PD_CB; }
static void pd_ref_gemm(const char *ta, const char *tb, int m, int n, const int *k_, const double *alpha, const double *A, int lda,
                        const double *B, int ldb, const double *beta, double *C, int ldc) {
    const int tA = ta[0] == 'T' || ta[0] == 't', tB = tb[0] == 'T' || tb[0] == 't';
    const int CB = pd_cb(n);
    const int nr = (m + PD_RB - 1) / PD_RB, nc = (n + CB - 1) / CB, nt = nr * nc;
    #pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && nt > 1)
    for (int t = 0; t < nt; t++) {
        const int i0 = (t % nr) * PD_RB, j0 = (t / nr) * CB;
        const int mi = m - i0 < PD_RB ? m - i0 : PD_RB, nj = n - j0 < CB ? n - j0 : CB;
        const double *Ai = tA ? A + (size_t)i0 * lda : A + i0;
        const double *Bj = tB ? B + j0 : B + (size_t)j0 * ldb;
        BL(dgemm_)(ta, tb, &mi, &nj, k_, alpha, Ai, &lda, Bj, &ldb, beta, C + i0 + (size_t)j0 * ldc, &ldc);
    }
}
static void pd_ref_symm(const char *side, const char *uplo, int m, int n, const double *alpha, const double *A, const int *lda_,
                        const double *B, int ldb, const double *beta, double *C, int ldc) {
    const int left = side[0] == 'L' || side[0] == 'l';
    const int CB = pd_cb(left ? n : m);
    const int nt = left ? (n + CB - 1) / CB : (m + CB - 1) / CB;
    #pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && nt > 1)
    for (int t = 0; t < nt; t++) {
        const int a0 = t * CB, len = (left ? n : m) - a0 < CB ? (left ? n : m) - a0 : CB;
        if (left) BL(dsymm_)(side, uplo, &m, &len, alpha, A, lda_, B + (size_t)a0 * ldb, &ldb, beta, C + (size_t)a0 * ldc, &ldc);    /* C(:, J) = A B(:, J) */
        else BL(dsymm_)(side, uplo, &len, &n, alpha, A, lda_, B + a0, &ldb, beta, C + a0, &ldc);                                    /* C(I, :) = B(I, :) A */
    }
}
/* the fast way: one call for T = 1, else T tiles of the longer side (gemm) or of the side the
 * symm keeps whole (columns for "L", rows for "R"), cut on multiples of 16 */
static void pd_fast(int symm, const char *a, const char *b, int m, int n, const int *k_, const double *alpha, const double *A, const int *lda_,
                    const double *B, int ldb, const double *beta, double *C, int ldc, int T) {
    const int lda = *lda_;
    const int rows = symm ? !(a[0] == 'L' || a[0] == 'l') : m >= n;
    if (T <= 1) {
        if (symm) BL(dsymm_)(a, b, &m, &n, alpha, A, lda_, B, &ldb, beta, C, &ldc);
        else BL(dgemm_)(a, b, &m, &n, k_, alpha, A, lda_, B, &ldb, beta, C, &ldc);
        return;
    }
    const int tA = !symm && (a[0] == 'T' || a[0] == 't'), tB = !symm && (b[0] == 'T' || b[0] == 't');
    const int len = rows ? m : n, u = (len + 15) / 16;
    #pragma omp parallel for schedule(static, 1)
    for (int t = 0; t < T; t++) {
        int a0 = (int)((long)u * t / T) * 16, a1 = (int)((long)u * (t + 1) / T) * 16;
        if (a1 > len) a1 = len;
        if (a0 >= a1) continue;
        const int l = a1 - a0;
        if (symm) {
            if (rows) BL(dsymm_)(a, b, &l, &n, alpha, A, lda_, B + a0, &ldb, beta, C + a0, &ldc);
            else BL(dsymm_)(a, b, &m, &l, alpha, A, lda_, B + (size_t)a0 * ldb, &ldb, beta, C + (size_t)a0 * ldc, &ldc);
        } else {
            if (rows) BL(dgemm_)(a, b, &l, &n, k_, alpha, tA ? A + (size_t)a0 * lda : A + a0, lda_, B, &ldb, beta, C + a0, &ldc);
            else BL(dgemm_)(a, b, &m, &l, k_, alpha, A, lda_, tB ? B + a0 : B + (size_t)a0 * ldb, &ldb, beta, C + (size_t)a0 * ldc, &ldc);
        }
    }
}
#define PD_NV 64
/* (per thread, ISSUES 526: entries appended from several threads at once) */
static _Thread_local struct { int kind, m, n, k, T; signed char ok; } pd_ver[PD_NV];
static _Thread_local int pd_nver = 0;
/* -1 unknown, 0 the reference, 1 the fast way (for this kind, size and thread count) */
static int pd_lookup(int kind, int m, int n, int k, int T) {
    for (int i = 0; i < pd_nver; i++)
        if (pd_ver[i].kind == kind && pd_ver[i].m == m && pd_ver[i].n == n && pd_ver[i].k == k && pd_ver[i].T == T) return pd_ver[i].ok;
    return -1;
}
/* does the fast way give the reference's bits for products of this kind and size? Checked on
 * random data with the same sizes, leading dimensions and alignments (mod 64 bytes) as the call:
 * the solver's own first product can have a special structure (Z^{-1} nearly diagonal at the
 * start: entries that are single exact terms), and mcp500-1 passed the check on it and then
 * differed at three threads. */
static int pd_verify(int symm, const char *a, const char *b, int m, int n, const int *k_, int lda, int ldb, int ldc,
                     const void *pA, const void *pB, const void *pC, int T) {
    const int left = symm && (a[0] == 'L' || a[0] == 'l');
    const int tA = !symm && (a[0] == 'T' || a[0] == 't'), tB = !symm && (b[0] == 'T' || b[0] == 't');
    const int k = symm ? (left ? m : n) : *k_;
    const size_t la = (size_t)lda * (symm ? k : (tA ? m : k)), lb = (size_t)ldb * (symm ? n : (tB ? k : n)), lc = (size_t)ldc * n;
    const size_t oa = (uintptr_t)pA % 64, ob = (uintptr_t)pB % 64, oc = (uintptr_t)pC % 64;
    char *bA = brisk_try_malloc(sizeof(double) * la + 128), *bB = brisk_try_malloc(sizeof(double) * lb + 128);
    char *bC = brisk_try_malloc(sizeof(double) * lc + 128), *bD = brisk_try_malloc(sizeof(double) * lc + 128);
    if (!bA || !bB || !bC || !bD) { free(bA); free(bB); free(bC); free(bD); return 0; }
    double *A = (double *)(bA + (64 - (uintptr_t)bA % 64) % 64 + oa), *B = (double *)(bB + (64 - (uintptr_t)bB % 64) % 64 + ob);
    double *C1 = (double *)(bC + (64 - (uintptr_t)bC % 64) % 64 + oc), *C2 = (double *)(bD + (64 - (uintptr_t)bD % 64) % 64 + oc);
    uint64_t r = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)m << 32) ^ (uint64_t)n;
    for (size_t i = 0; i < la; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; A[i] = (double)(r >> 11) * 0x1.0p-53 - 0.5; }
    for (size_t i = 0; i < lb; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; B[i] = (double)(r >> 11) * 0x1.0p-53 - 0.5; }
    const double one = 1.0, zero = 0.0;
    if (symm) pd_ref_symm(a, b, m, n, &one, A, &lda, B, ldb, &zero, C1, ldc);
    else pd_ref_gemm(a, b, m, n, k_, &one, A, lda, B, ldb, &zero, C1, ldc);
    pd_fast(symm, a, b, m, n, k_, &one, A, &lda, B, ldb, &zero, C2, ldc, T);
    int same = 1;
    for (int j = 0; j < n && same; j++) same = memcmp(C1 + (size_t)j * ldc, C2 + (size_t)j * ldc, sizeof(double) * m) == 0;
    free(bA); free(bB); free(bC); free(bD);
    return same;
}
/* the product: the fast way where it was verified to give the reference's bits for this kind,
 * size and thread count, else the reference tiles */
static void pd_run(int symm, const char *a, const char *b, int m, int n, const int *k_, const double *alpha, const double *A, const int *lda_,
                   const double *B, int ldb, const double *beta, double *C, int ldc) {
    static int dbg = -1;
    if (dbg < 0) dbg = getenv("BRISK_PDDBG") != NULL;
    int T = 1;
#ifdef _OPENMP
    T = omp_in_parallel() ? 0 : omp_get_max_threads();       /* inside a region: the reference, serially */
#endif
    const int kind = (symm ? 8 : 0) + 2 * (a[0] == 'T' || a[0] == 't' || a[0] == 'R' || a[0] == 'r') + (b[0] == 'T' || b[0] == 't' || b[0] == 'U' || b[0] == 'u');
    const int k = symm ? 0 : *k_;
    int v = T == 0 ? 0 : pd_lookup(kind, m, n, k, T);
    if (v < 0) {
        if (pd_nver >= PD_NV || (double)ldc * n * 8.0 > 256e6) v = 0;
        else {
            v = pd_verify(symm, a, b, m, n, k_, *lda_, ldb, ldc, A, B, C, T);
            pd_ver[pd_nver].kind = kind; pd_ver[pd_nver].m = m; pd_ver[pd_nver].n = n; pd_ver[pd_nver].k = k; pd_ver[pd_nver].T = T; pd_ver[pd_nver].ok = (signed char)v;
            pd_nver++;
            if (dbg) printf("   [pd: %s %c%c %d x %d x %d at %d threads: %s]\n", symm ? "dsymm" : "dgemm", a[0], b[0], m, n, symm ? (a[0] == 'L' || a[0] == 'l' ? m : n) : k, T,
                            v ? "the fast way gives the same bits" : "the reference tiles");
        }
    }
    if (v == 1) { pd_fast(symm, a, b, m, n, k_, alpha, A, lda_, B, ldb, beta, C, ldc, T); return; }
    if (symm) pd_ref_symm(a, b, m, n, alpha, A, lda_, B, ldb, beta, C, ldc);
    else pd_ref_gemm(a, b, m, n, k_, alpha, A, *lda_, B, ldb, beta, C, ldc);
}
void pdgemm(const char *ta, const char *tb, const int *m_, const int *n_, const int *k_, const double *alpha,
            const double *A, const int *lda_, const double *B, const int *ldb_, const double *beta, double *C, const int *ldc_) {
    const int m = *m_, n = *n_, k = *k_;
    pd_env();
    if ((double)m * n * k < PD_MIN) {
        /* 27 October 2026: a small A'B ("T", "N") takes OpenBLAS's general path, which allocates its buffers under one lock
         * for all threads: 0.10 us a call on one thread and 1.7-1.8 us from four, against 0.03-0.05 for "NN", "NT" and
         * "TT", which its small-matrix kernels serve (orders 3-5). The NT scaling of 50,000 blocks of order 2-5 (tiny_lmi,
         * SDP) waited at that lock. A' is copied into a buffer on the stack and the product made as "NN" */
        if ((ta[0] == 'T' || ta[0] == 't' || ta[0] == 'C' || ta[0] == 'c') && (tb[0] == 'N' || tb[0] == 'n')
            && m > 0 && k > 0 && m * k <= 1024) {
            double At[1024];
            const int lda = *lda_;
            for (int j = 0; j < k; j++) for (int i = 0; i < m; i++) At[i + (size_t)j * m] = A[j + (size_t)i * lda];
            BL(dgemm_)("N", "N", m_, n_, k_, alpha, At, m_, B, ldb_, beta, C, ldc_);
            return;
        }
        BL(dgemm_)(ta, tb, m_, n_, k_, alpha, A, lda_, B, ldb_, beta, C, ldc_);
        return;
    }
    pd_run(0, ta, tb, m, n, k_, alpha, A, lda_, B, *ldb_, beta, C, *ldc_);
}
void pdsymm(const char *side, const char *uplo, const int *m_, const int *n_, const double *alpha,
            const double *A, const int *lda_, const double *B, const int *ldb_, const double *beta, double *C, const int *ldc_) {
    const int m = *m_, n = *n_;
    const int left = side[0] == 'L' || side[0] == 'l', k = left ? m : n;
    pd_env();
    if ((double)m * n * k < PD_MIN) { BL(dsymm_)(side, uplo, m_, n_, alpha, A, lda_, B, ldb_, beta, C, ldc_); return; }
    pd_run(1, side, uplo, m, n, NULL, alpha, A, lda_, B, *ldb_, beta, C, *ldc_);
}
/* 5.12: triangular solves and products with many right-hand sides on the threads. The
 * right-hand side splits into independent fixed panels (128 columns of B for side "L", 128
 * rows for side "R"), each one single-threaded BLAS call; the panels are the same inside a
 * parallel region (computed one after the other there), so the bits do not depend on the
 * thread count. Below PD_MIN flops (m n k) one call as before. The corrector of the embedding
 * spent 3.8 of thetaG51's 28 s in these calls on one thread. */
#define PT_W 128
/* 5.12: one panel by blocks of PT_NB: the triangle's diagonal blocks by dtrsm / dtrmm, the rest by
 * dgemm updates (L lower, non-unit). OpenBLAS's dtrsm on these shapes (order 462-792, 128 columns)
 * ran at 12-20 GF/s on one core, the blocked form at 25-34 (bench/dense_5.12/trsm_blocked.txt);
 * the blocks are fixed, so the bits do not depend on the thread count. */
#define PT_NB 64
static void pt_blocked(int solve, int left, int tr, int m, int n, double alpha, const double *L, int ldl, double *B, int ldb) {
    const double one = 1.0, mone = -1.0;
    const int k = left ? m : n, nbk = (k + PT_NB - 1) / PT_NB;
    if (alpha != 1.0) for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) B[i + (size_t)j * ldb] *= alpha;
    /* forward (block 0 first) or backward, by the variant: see the comments of each case */
    for (int s = 0; s < nbk; s++) {
        int q;
        if (solve) q = (left ? !tr : tr) ? s : nbk - 1 - s;      /* L^{-1}B, B L^{-T}: forward; L^{-T}B, B L^{-1}: backward */
        else q = (left ? tr : !tr) ? s : nbk - 1 - s;             /* L'B, B L: forward (they read the rows/columns not yet changed) */
        const int j = q * PT_NB, b = k - j < PT_NB ? k - j : PT_NB, r = k - j - b;
        const double *Ljj = L + j + (size_t)j * ldl;
        if (left) {
            double *Bj = B + j;
            if (solve) {
                BL(dtrsm_)("L", "L", tr ? "T" : "N", "N", &b, &n, &one, Ljj, &ldl, Bj, &ldb);
                if (!tr && r > 0) BL(dgemm_)("N", "N", &r, &n, &b, &mone, Ljj + b, &ldl, Bj, &ldb, &one, Bj + b, &ldb);   /* B_below -= L_below,j X_j */
                if (tr && j > 0) BL(dgemm_)("T", "N", &j, &n, &b, &mone, L + j, &ldl, Bj, &ldb, &one, B, &ldb);         /* B_above -= L_j,above' X_j */
            } else {
                BL(dtrmm_)("L", "L", tr ? "T" : "N", "N", &b, &n, &one, Ljj, &ldl, Bj, &ldb);
                if (tr && r > 0) BL(dgemm_)("T", "N", &b, &n, &r, &one, Ljj + b, &ldl, Bj + b, &ldb, &one, Bj, &ldb);    /* + L_below,j' B_below */
                if (!tr && j > 0) BL(dgemm_)("N", "N", &b, &n, &j, &one, L + j, &ldl, B, &ldb, &one, Bj, &ldb);           /* + L_j,above B_above */
            }
        } else {
            double *Bj = B + (size_t)j * ldb;
            if (solve) {
                BL(dtrsm_)("R", "L", tr ? "T" : "N", "N", &m, &b, &one, Ljj, &ldl, Bj, &ldb);
                if (!tr && j > 0) BL(dgemm_)("N", "N", &m, &j, &b, &mone, Bj, &ldb, L + j, &ldl, &one, B, &ldb);           /* B_left -= X_j L_j,left */
                if (tr && r > 0) BL(dgemm_)("N", "T", &m, &r, &b, &mone, Bj, &ldb, Ljj + b, &ldl, &one, Bj + (size_t)b * ldb, &ldb);  /* B_right -= X_j L_right,j' */
            } else {
                BL(dtrmm_)("R", "L", tr ? "T" : "N", "N", &m, &b, &one, Ljj, &ldl, Bj, &ldb);
                if (!tr && r > 0) BL(dgemm_)("N", "N", &m, &b, &r, &one, Bj + (size_t)b * ldb, &ldb, Ljj + b, &ldl, &one, Bj, &ldb);  /* + B_right L_right,j */
                if (tr && j > 0) BL(dgemm_)("N", "T", &m, &b, &j, &one, B, &ldb, L + j, &ldl, &one, Bj, &ldb);           /* + B_left L_j,left' */
            }
        }
    }
}
static void pdtri(int solve, const char *side, const char *uplo, const char *ta, const char *diag, const int *m_, const int *n_,
                  const double *alpha, const double *A, const int *lda_, double *B, const int *ldb_) {
    const int m = *m_, n = *n_, left = side[0] == 'L' || side[0] == 'l', k = left ? m : n;
    pd_env();
    if ((double)m * n * k < PD_MIN || (left ? n : m) <= PT_W) {
        if (solve) BL(dtrsm_)(side, uplo, ta, diag, m_, n_, alpha, A, lda_, B, ldb_);
        else BL(dtrmm_)(side, uplo, ta, diag, m_, n_, alpha, A, lda_, B, ldb_);
        return;
    }
    const int ldb = *ldb_, np = ((left ? n : m) + PT_W - 1) / PT_W;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_in_parallel() ? 1 : omp_get_max_threads();
#endif
    const int blk = (uplo[0] == 'L' || uplo[0] == 'l') && (diag[0] == 'N' || diag[0] == 'n') && k > 2 * PT_NB;
    #pragma omp parallel for schedule(dynamic, 1) if (nt > 1)
    for (int p = 0; p < np; p++) {
        const int r0 = p * PT_W, w = ((left ? n : m) - r0) < PT_W ? ((left ? n : m) - r0) : PT_W;
        double *Bp = left ? B + (size_t)r0 * ldb : B + r0;
        const int mm = left ? m : w, nn = left ? w : n;
        if (blk) pt_blocked(solve, left, ta[0] == 'T' || ta[0] == 't', mm, nn, *alpha, A, *lda_, Bp, ldb);
        else if (solve) BL(dtrsm_)(side, uplo, ta, diag, &mm, &nn, alpha, A, lda_, Bp, ldb_);
        else BL(dtrmm_)(side, uplo, ta, diag, &mm, &nn, alpha, A, lda_, Bp, ldb_);
    }
}
void pdtrsm(const char *side, const char *uplo, const char *ta, const char *diag, const int *m_, const int *n_,
            const double *alpha, const double *A, const int *lda_, double *B, const int *ldb_) {
    pdtri(1, side, uplo, ta, diag, m_, n_, alpha, A, lda_, B, ldb_);
}
void pdtrmm(const char *side, const char *uplo, const char *ta, const char *diag, const int *m_, const int *n_,
            const double *alpha, const double *A, const int *lda_, double *B, const int *ldb_) {
    pdtri(0, side, uplo, ta, diag, m_, n_, alpha, A, lda_, B, ldb_);
}
/* 18 October 2026: a large node as one task graph over square tiles of g_ftile (the rows of its own columns tiled as
 * the columns, the rows below from w): each tile's update from the earlier nodes (fnode_upd, the sources in their
 * order), then the right-looking Cholesky of the panel (potrf, trsm, syrk/gemm per tile), every task waiting only
 * for the tiles it reads. Before, the updates and each column step of the panel were separate phases of tasks with
 * a barrier between them, and the update tiles (256 x 256, the last 24 columns wide on broyden25's nodes of 792)
 * left threads idle: a node of broyden25's chain (792 columns, 1715 rows) took 16 ms, 12 ms as one graph. The order
 * of the updates of a tile is fixed by the graph, so the result does not depend on the thread count.
 * BRISK_FTILE=0: the phases. */
static int g_ftile = -1;
/* (sparsechol-dev) the tile is twice g_ftile on a node of at least g_ftilew such double tiles (264 columns from a
 * width of 792): the inner dimension of the graph's products doubles where three column tiles still give the graph
 * enough tasks (broyden25's nodes of 792 columns: its factorizations 4.73 -> 4.45 s, mbb14weight's of 968 and 3528
 * 4.72 -> 4.13 s; a tile of 264 for every node made the AC-OPF relaxations' nodes of 133-264 columns leave the graph,
 * and two tiles (from 528 columns) slowed a node of 569 columns). It depends on the node's width only: the same bits
 * at any thread count. BRISK_FTILEW (3; 0 = g_ftile everywhere). */
static int g_ftilew = -1;
static int g_ftile_lp = -1;     /* (18 October 2026, LP/SOCP: the tiles of the LP method's nodes, tinydag; BRISK_LPFTILE.
                                 * 264: the LP's nodes are few and large (set covering 8,000 rows: factorizations 29 ->
                                 * 24 s against 132; min-cost flow 110,000 arcs: 107 -> 81 s; 396 no better). The LP's
                                 * rule comes first; the width rule above is for the other factorizations) */
static int fnode_dag(SChol *S, int k, int par) {
    if (fstop_now(S)) return 1;
    if (g_ftilew < 0) { const char *e = getenv("BRISK_FTILEW"); g_ftilew = e ? atoi(e) : 3; }
    if (g_ftile_lp < 0) { const char *e = getenv("BRISK_LPFTILE"); g_ftile_lp = e ? atoi(e) : 264; }
    const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k];
    /* (8 November 2026, BRISK_LPFTILEW=k, 6 by default; 0: off) the LP's tile doubled (528) on a node of at least k such double
     * tiles (3,168 columns), as the width rule below does for the other factorizations: a dense node of 6,480 columns
     * (near_parallel, LP; one node, all the work) factors at 187 Gflop/s on 4 threads with tiles of 264 and 218 with 528, the
     * products' inner dimension doubled while 12 column tiles still give the graph its tasks. From 3 double tiles (k=3)
     * highschool1-aigio and ex10 (LPs) lost (11.4 -> 20.6 s, 3.4 -> 6.2 s): too few tasks. At k=6, the default route, 4
     * threads, interleaved: 23 problem LPs 0.991, 40 development LPs 0.997, 55 tall LPs 0.999, 45 fresh LPs of the outside
     * benchmark's families 0.994, 49 held-out relaxations 0.994, its 42 reproduced weak cases 0.995 (dense_border 34.1 -> 30.8 s,
     * near_parallel 11.6 -> 10.7 s). It depends on the node's width only: the same bits at any thread count */
    static int g_ftilew_lp = -1; if (g_ftilew_lp < 0) { const char *e = getenv("BRISK_LPFTILEW"); g_ftilew_lp = e ? atoi(e) : 6; }
    const int nb = S->tinydag && g_ftile_lp > 0 ? (g_ftilew_lp > 0 && w >= g_ftilew_lp * 2 * g_ftile_lp ? 2 * g_ftile_lp : g_ftile_lp) : g_ftilew > 0 && w >= g_ftilew * 2 * g_ftile ? 2 * g_ftile : g_ftile;
    double *Pk = S->pan + S->pbase[k];
    /* (25 November 2026) a node whose columns are the positive ones and then the negative ones (schol_set_snmix): the
     * tiles of each run apart, so that a tile has one sign. A negative tile: its diagonal block negated and factorized
     * (-D = L L'), its rows below negated and solved (the true L, as the panel factorization of such a node keeps it), and
     * its updates of the later tiles added instead of subtracted (C_ij -= A_ic s_c A_jc'). w1 = w: the node of one sign,
     * tiles and arithmetic as before */
    int w1 = w; if (S->sgn) { w1 = 0; while (w1 < w && S->sgn[S->ss[k] + w1] > 0) w1++; }
    const int nct1 = (w1 + nb - 1) / nb, nct = nct1 + (w - w1 + nb - 1) / nb, nrt = nct + (nr - w + nb - 1) / nb;
    int *r0 = brisk_try_malloc(sizeof(int) * (size_t)(nrt + 1));
    if (!r0) { fprintf(stderr, "brisk: out of memory\n"); schol_oom(); S->stopped = 1; return 1; }   /* (8 December 2026, ISSUES 978: was not checked) */
    for (int i = 0; i < nct1; i++) r0[i] = i * nb;
    for (int i = nct1; i < nct; i++) r0[i] = w1 + (i - nct1) * nb;
    for (int i = nct; i < nrt; i++) r0[i] = w + (i - nct) * nb;
    r0[nrt] = nr;
    int bad = 0;
    #define FT(i, j) (Pk + (size_t)r0[j] * nr + r0[i])
    for (int j = 0; j < nct; j++)
        for (int i = j; i < nrt; i++) {
            double *Cij = FT(i, j);
            const int R0 = r0[i], R1 = r0[i + 1], C0 = r0[j], C1 = r0[j + 1];
            (void)Cij;                                   /* (read by the depend clause only) */
            #pragma omp task if(par) depend(out: Cij[0]) firstprivate(R0, R1, C0, C1)
            fnode_upd(S, k, R0, R1, C0, C1, fscr_get(S));
        }
    for (int c = 0; c < nct; c++) {
        double *D = FT(c, c);
        const int cb = r0[c + 1] - r0[c];
        const int tneg = c >= nct1;
        if (tneg) {
            #pragma omp task if(par) depend(inout: D[0]) firstprivate(D, cb) shared(bad)
            { for (int q = 0; q < cb; q++) { double *col = D + (size_t)q * nr; for (int r = q; r < cb; r++) col[r] = -col[r]; }
              FScr *sc_ = fscr_get(S);
              if (panel_potrf_dyn(S, D, nr, cb, &sc_->sw, &sc_->swcap)) {
                #pragma omp atomic write
                bad = 1; } }
        } else
        if (S->tinypiv > 0) {
            /* (the LP's tiny-pivot rule, as chol_tiny_blocked_f: a pivot below 10 tinypiv of its original diagonal becomes
             * 1e128 and its column of L is zero; the original diagonal of the tile from pmat) */
            const int ip0 = S->pan == S->pmat;          /* (in place: the saved diagonals) */
            const double *D0 = ip0 ? S->dg0 + S->ss[k] + r0[c] : S->pmat + S->pbase[k] + (size_t)r0[c] * nr + r0[c];
            const int d0s = ip0 ? 1 : nr + 1;
            #pragma omp task if(par) depend(inout: D[0]) firstprivate(D, D0, cb, d0s)
            { const int nt = chol_tiny_blocked_f(cb, cb, D, nr, D0, d0s, tinywf_(S) * S->tinypiv, S->tflag ? S->tflag + S->ss[k] + r0[c] : NULL, S->tinyreg, S->tinyfloor);
              if (nt) {
                #pragma omp atomic
                S->ntiny += nt; } }
        } else {
        #pragma omp task if(par) depend(inout: D[0]) firstprivate(D, cb) shared(bad)
        { const int info = sc_potrf(cb, D, nr); if (info) {
            #pragma omp atomic write
            bad = 1; } }
        }
        for (int i = c + 1; i < nrt; i++) {
            double *Ti = FT(i, c);
            const int rr = r0[i + 1] - r0[i];
            #pragma omp task if(par) depend(in: D[0]) depend(inout: Ti[0]) firstprivate(D, Ti, rr, cb, tneg)
            if (!fstop_now(S)) { const double t0 = g_ftime > 0 ? omp_get_wtime() : 0;
              if (tneg) for (int q = 0; q < cb; q++) { double *col = Ti + (size_t)q * nr; for (int r = 0; r < rr; r++) col[r] = -col[r]; }
              sc_trsm(rr, cb, D, nr, Ti, nr);
              if (S->tinypiv > 0 && !tneg) for (int q = 0; q < cb; q++) if (D[(size_t)q * nr + q] >= 1e63) { double *col = Ti + (size_t)q * nr; for (int r = 0; r < rr; r++) col[r] = 0; }
              if (g_ftime > 0) { const double t1 = omp_get_wtime();
                #pragma omp atomic
                g_ftd[0] += t1 - t0; } }
        }
        for (int j = c + 1; j < nct; j++) {
            double *Ajc = FT(j, c);
            const int cj = r0[j + 1] - r0[j];
            for (int i = j; i < nrt; i++) {
                double *Aic = FT(i, c), *Cij = FT(i, j);
                const int rr = r0[i + 1] - r0[i];
                if (i == j) {
                    #pragma omp task if(par) depend(in: Ajc[0]) depend(inout: Cij[0]) firstprivate(Ajc, Cij, cj, cb, tneg)
                    if (!fstop_now(S)) { const double mone = tneg ? 1.0 : -1.0; BL(dsyrk_)("L", "N", &cj, &cb, &mone, Ajc, &nr, &DONE, Cij, &nr); }
                } else {
                    #pragma omp task if(par) depend(in: Aic[0], Ajc[0]) depend(inout: Cij[0]) firstprivate(Aic, Ajc, Cij, rr, cj, cb, tneg)
                    if (!fstop_now(S)) { const double mone = tneg ? 1.0 : -1.0, t0 = g_ftime > 0 ? omp_get_wtime() : 0; BL(dgemm_)("N", "T", &rr, &cj, &cb, &mone, Aic, &nr, Ajc, &nr, &DONE, Cij, &nr);
                      if (g_ftime > 0) { const double t1 = omp_get_wtime();
                        #pragma omp atomic
                        g_ftd[1] += t1 - t0; } }
                }
            }
        }
    }
    #undef FT
    #pragma omp taskwait
    free(r0);
    return bad || S->stopped;
}
/* (25 November 2026, the SOCP developer) a node cut into a chain of pieces by the panel budget (schol_set_panel_budget), factored
 * as the one dense matrix it is, stored in pieces. Factored piece by piece, each piece updated from the pieces before it as from any
 * other source (fnode's row tiles, left-looking), the chain ran 1.24-1.37 times slower than the same node as one square panel
 * (sparse lasso SOCPs): every piece's update gathers and scatters the earlier pieces' columns tile by tile, and the threads idle on
 * the last pieces, which have few row tiles (lasso 40,000 x 12,000, SOCP, BRISK_FTIME=2: the 45 pieces of its root of 11,447 columns
 * 4.1 s a factorization at 80-165 Gflop/s, the square panel 2.8 s at 179). Here, when the chain's first piece comes: (1) every piece
 * receives its sources from outside the chain (fnode_upd's row tiles, a piece's rows cut by the work of those sources, all pieces'
 * tiles in one team); (2) the chain is factored right-looking as one dense matrix, by the blocks and strips of chol_dyn_tiled with each
 * block's columns and each strip's columns found in their piece: the diagonal block of 128 columns by the column loop, the rows below
 * it by tiles of 128 rows (dtrsm), and every later column by strips of 128 (each strip's square by dsyrk, all the rows below it by one
 * tall dgemm), in whichever piece they lie. A piece's rows are the node's rows from its first column on, so a strip's rows in its piece
 * are the rows it has in the square panel and every product has the sizes it has in chol_dyn_tiled; the tiles depend only on the
 * sizes, so the same bits at any thread count. The pivot rule is the one the square panel would use: mode 1, one sign, the dynamic
 * pivots of chol_dyn_tiled; mode 2, positive with the tiny-pivot rule (the normal equations), that of chol_tiny_blocked_f; mode 3,
 * both signs (the full system's dense root that holds a cone's extra unknowns beside the free variables), that of
 * signed_chol_blocked, a negative column's products added instead of subtracted. The bits differ from one panel's in the last
 * digits (the outside sources are summed by other tiles, and the square panel of both signs takes signed_chol_blocked's blocks).
 * Taken only where the nodes are factored in their index order (schol_factor_'s sequential routes; the tree's subtrees keep a chain
 * whole: a later piece's other children all come before its first piece). The ten lasso SOCPs (40,000 x 4,000 to 100,000 x 20,000),
 * pieces forced, 4 threads: 0.81-0.99 of one square panel's total time, 0.92 in the geometric mean, the same iterations and
 * objectives (piece by piece: 1.24-1.42). BRISK_PANCHAIN=0: off (each piece as a node) */
/* (25 November 2026, the SOCP developer) the tiles of a large node's update in the SOCP solver's full system (fnode) and of a chain's
 * outside sources (fnode_piece_chain): blocks of CT_TR target columns, each over its rows from its first column down (no entry of the
 * lower triangle lies above), its rows cut into equal bands (multiples of 32) when the node would otherwise have fewer than CT_NT tiles.
 * The row tiles of FB_RB rows that stood here gave each source's product only the source's rows within 256 target rows: on the
 * separators of nonnegative least squares (SOCP; nodes of 420-880 columns and 1,700-2,700 rows fed by two or three wide child separators
 * that meet about a third of the target's rows), products of 30-190 x 450-880 x 410-880 that ran at 30-45 Gflop/s a thread, the
 * packing of the wide operand repeated for every tile. A column block over all its rows gives products of hundreds of rows by the
 * source's columns in the block: 45-55 Gflop/s a thread, the update of those nodes 1.2-1.4 times faster. The tiles follow from the
 * node's sizes alone and each writes its own entries, in the sources' order: the same bits at any thread count. Fills tl with
 * (R0, R1, C0, C1) by decreasing area (the largest first, for the team's balance); nb: the bands of rows; returns the count */
#define CT_NT 12
static int cone_col_tiles(int nr, int w, int nb, int **tl) {
    const int nc = (w + CT_TR - 1) / CT_TR, r0 = 0;
    if (nb < 1) nb = 1;
    const int h = ((nr - r0 + nb - 1) / nb + 31) / 32 * 32;
    int *t = (int *)brisk_try_malloc(sizeof(int) * 4 * (size_t)(nc * nb + 1)); double *ar = (double *)brisk_try_malloc(sizeof(double) * (size_t)(nc * nb + 1));
    if (!t || !ar) { free(t); free(ar); *tl = NULL; return -1; }
    int n = 0;
    for (int cb = 0; cb < nc; cb++) {
        const int C0 = cb * CT_TR, C1 = C0 + CT_TR < w ? C0 + CT_TR : w;
        for (int b = 0; b < nb; b++) {
            int R0 = r0 + b * h, R1 = r0 + (b + 1) * h; if (R1 > nr) R1 = nr; if (R0 < C0) R0 = C0;
            if (R0 >= R1) continue;
            const double a = (double)(R1 - R0) * (C1 - C0);
            int q = n; while (q > 0 && ar[q - 1] < a) { ar[q] = ar[q - 1]; memcpy(t + 4 * q, t + 4 * (q - 1), 4 * sizeof(int)); q--; }
            ar[q] = a; t[4 * q] = R0; t[4 * q + 1] = R1; t[4 * q + 2] = C0; t[4 * q + 3] = C1; n++;
        }
    }
    free(ar); *tl = t; return n;
}
static int g_colt = -1;     /* (BRISK_CONECOLTILES=0: the row tiles of before, a test switch) */
static int g_panchain = -1;
/* the chain's last piece, or -1 when the chain is factored piece by piece; *mode: 1 the dynamic pivots of chol_dyn_tiled (the full
 * system, one sign), 2 the tiny-pivot rule of chol_tiny_blocked_f (the normal equations: positive pivots, a pivot below 10 tinypiv
 * times its column's original diagonal replaced or its column dropped), 3 both signs with the dynamic pivots of signed_chol_blocked
 * (the full system's dense root that holds a cone's extra unknowns beside the free variables: P = L S L', S = diag(+-1)) */
static int piece_chain_end(const SChol *S, int k0, int *mode) {
    if (!S->pch0 || !S->chain_ok || k0 < 0 || S->pch0[k0] != k0) return -1;
    if (g_panchain < 0) { const char *e = getenv("BRISK_PANCHAIN"); g_panchain = e ? atoi(e) : 1; }
    int k1 = k0; while (k1 + 1 < S->ns && S->pch0[k1 + 1] == k0) k1++;
    const int J0 = S->ss[k0], NR = S->pnr[k0], W = S->ss[k1 + 1] - J0;
    const int sg = panel_sign_uniform(S, J0, W);
    const char *why = NULL;
    if (!g_panchain) why = "off";
    else if (!g_cone_tiles || S->lpdyn || S->lpmix) why = "not the SOCP solver's dense tiles";
    else if (k1 == k0) why = "one piece";
    else if (sg == 0) { if (S->dynpiv > 0) *mode = 3; else why = "mixed signs without dynamic pivots"; }
    else if (S->tinypiv > 0 && sg > 0) *mode = 2;
    else if (S->dynpiv > 0) *mode = 1;
    else why = "no pivot rule";
    for (int p = k0; !why && p <= k1; p++) {          /* (the rows nest: a piece's rows are the chain's from its first column on) */
        if (S->pnr[p] != NR - (S->ss[p] - J0)) why = "rows do not nest";
        else if (p < k1 && S->spar[p] != p + 1) why = "not a chain of the tree";
    }
    if (why) {
        if (g_ftime > 1) { static int npr_ = 0; if (npr_++ < 3) printf("   [chain of %d pieces, %d columns, %d rows: piece by piece (%s)]\n", k1 - k0 + 1, W, NR, why); }
        return -1;
    }
    return k1;
}
static int chain_piece(const SChol *S, int k0, int k1, int c) {     /* the piece holding the chain's column c (from its first) */
    const int J = S->ss[k0] + c; int lo = k0, hi = k1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (S->ss[mid] <= J) lo = mid; else hi = mid - 1; }
    return lo;
}
static int fnode_piece_chain(SChol *S, int k0, int k1, double shift, int mode) {
    if (fstop_now(S)) return 1;
    const int J0 = S->ss[k0], W = S->ss[k1 + 1] - J0, NR = S->pnr[k0];
    const double tq0 = g_ftime > 0 ? omp_get_wtime() : 0;
    /* (1) the shift and the sources from outside the chain (each piece's sources before its own chain's: the update lists are in
     * ascending order of the source, and the chain's pieces come after every other source of theirs) */
    /* (the tiles of a piece's rows by the work of its outside sources, at least 2e8 flops a tile: a piece of the lasso 40,000 x 12,000,
     * SOCP, receives about 8,400 small sources, 6e7 flops; by fnode's tiles of FB_RB rows, 23 tiles a piece each searching all 8,400
     * sources, the outside sources took 0.36 s a factorization against about 0.06 s as one panel. The tiles depend on the problem
     * alone: the same sums at any thread count) */
    int ntile = 0; double wext = 0.0;
    int *tpp = (int *)brisk_try_malloc(sizeof(int) * 2 * (size_t)(k1 - k0 + 1));
    if (!tpp) return 1;
    for (int p = k0; p <= k1; p++) {
        const int w = S->ss[p + 1] - S->ss[p], nr = S->pnr[p];
        double *Pp = S->pan + S->pbase[p];
        if (shift != 0) for (int cc = 0; cc < w; cc++) { double *d = &Pp[(size_t)cc * nr + cc]; *d += shift * (fabs(*d) > 0 ? fabs(*d) : 1.0); }
        int ux = S->ul_ptr[p]; double wp = 0.0;
        while (ux < S->ul_ptr[p + 1] && S->ul_j[ux] < k0) { const int j = S->ul_j[ux]; wp += 2.0 * (double)(S->pnr[j] - S->ul_p[ux]) * S->ul_a[ux] * (S->ss[j + 1] - S->ss[j]); ux++; }
        int nt_p = 0;
        if (ux > S->ul_ptr[p]) { const int mx = (nr + FB_RB - 1) / FB_RB; nt_p = (int)ceil(wp / 2e8); if (nt_p < 1) nt_p = 1; if (nt_p > mx) nt_p = mx; }
        tpp[2 * (p - k0)] = ux; tpp[2 * (p - k0) + 1] = nt_p; ntile += nt_p; wext += wp;
    }
    /* (25 November 2026, the SOCP developer) a piece that takes two row tiles or more (its outside sources' work) takes the column
     * tiles of cone_col_tiles instead, the chain's tiles in one list by decreasing area, each piece's rows cut into bands when the chain
     * would have fewer than CT_NT such tiles; the pieces of one tile keep it (the small sources of the lasso SOCPs' pieces) */
    if (g_colt < 0) { const char *e = getenv("BRISK_CONECOLTILES"); g_colt = e ? atoi(e) : 1; }
    int ncol_ = 0;
    if (g_colt && g_cone_tiles && S->dynpiv > 0) for (int p = k0; p <= k1; p++) if (tpp[2 * (p - k0) + 1] >= 2) ncol_ += (S->ss[p + 1] - S->ss[p] + CT_TR - 1) / CT_TR;
    if (ntile > 0 && ncol_ > 0) {
        const int nb_ = (CT_NT + ncol_ - 1) / ncol_;
        int cap = 0; for (int p = k0; p <= k1; p++) cap += tpp[2 * (p - k0) + 1] >= 2 ? ((S->ss[p + 1] - S->ss[p] + CT_TR - 1) / CT_TR) * nb_ : 1;
        int *tl = (int *)brisk_try_malloc(sizeof(int) * 5 * (size_t)(cap + 1)); double *ar = (double *)brisk_try_malloc(sizeof(double) * (size_t)(cap + 1)); int nt_ = 0, bad_ = !tl || !ar;
        for (int p = k0; p <= k1 && !bad_; p++) {
            const int ntp = tpp[2 * (p - k0) + 1], nr = S->pnr[p], w = S->ss[p + 1] - S->ss[p];
            if (!ntp) continue;
            int *pt = NULL, np;
            if (ntp >= 2) { np = cone_col_tiles(nr, w, nb_, &pt); if (np < 0) { bad_ = 1; break; } }
            else { np = 1; pt = (int *)malloc(sizeof(int) * 4); if (!pt) { bad_ = 1; break; } pt[0] = 0; pt[1] = nr; pt[2] = 0; pt[3] = w; }
            for (int i = 0; i < np; i++) {
                const double a = (double)(pt[4 * i + 1] - pt[4 * i]) * (pt[4 * i + 3] - pt[4 * i + 2]);
                int q = nt_; while (q > 0 && ar[q - 1] < a) { ar[q] = ar[q - 1]; memcpy(tl + 5 * q, tl + 5 * (q - 1), 5 * sizeof(int)); q--; }
                ar[q] = a; tl[5 * q] = p; memcpy(tl + 5 * q + 1, pt + 4 * i, 4 * sizeof(int)); nt_++;
            }
            free(pt);
        }
        free(ar);
        if (bad_) { free(tl); free(tpp); return 1; }
        const int tn = panel_team(wext);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1)
        for (int t = 0; t < nt_; t++) {
            const int p = tl[5 * t], ux = tpp[2 * (p - k0)];
            fnode_upd_r(S, p, tl[5 * t + 1], tl[5 * t + 2], tl[5 * t + 3], tl[5 * t + 4], fscr_get(S), S->ul_ptr[p], ux, S->pan + S->pbase[p]);
        }
        free(tl); ntile = nt_;
    } else
    if (ntile > 0) {
        int *tl = (int *)brisk_try_malloc(sizeof(int) * 2 * (size_t)ntile), nt_ = 0;
        if (!tl) { free(tpp); return 1; }
        for (int p = k0; p <= k1; p++) for (int b = 0; b < tpp[2 * (p - k0) + 1]; b++) { tl[2 * nt_] = p; tl[2 * nt_ + 1] = b; nt_++; }
        const int tn = panel_team(wext);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1)
        for (int t = 0; t < nt_; t++) {
            const int p = tl[2 * t], b = tl[2 * t + 1], ux = tpp[2 * (p - k0)], ntp = tpp[2 * (p - k0) + 1], nr = S->pnr[p], w = S->ss[p + 1] - S->ss[p];
            const int rb = ((nr + ntp - 1) / ntp + 31) / 32 * 32, R0 = b * rb, R1 = (b + 1) * rb < nr ? (b + 1) * rb : nr;
            if (R0 < R1) fnode_upd_r(S, p, R0, R1, 0, w, fscr_get(S), S->ul_ptr[p], ux, S->pan + S->pbase[p]);
        }
        free(tl);
    }
    free(tpp);
    if (S->fail || fstop_now(S)) return 1;
    const double tq1 = g_ftime > 0 ? omp_get_wtime() : 0;
    /* (2) one sign over the chain: a negative chain is factored as the negated matrix, as fnode_factor does a negative panel */
    if (mode == 1 && panel_sign_uniform(S, J0, W) < 0)
        for (int p = k0; p <= k1; p++) {
            const int w = S->ss[p + 1] - S->ss[p], nr = S->pnr[p]; double *Pp = S->pan + S->pbase[p];
            for (int c = 0; c < w; c++) { double *col = Pp + (size_t)c * nr; for (int r = c; r < nr; r++) col[r] = -col[r]; }
        }
    /* (3) right-looking by the blocks and strips of chol_dyn_tiled (mode 2: of chol_tiny_blocked_f, its pivot rule), each in its piece */
    const int nb = ct_nb(), CTR_ = ct_tr(); int nrep = 0, ntiny = 0;
    const double mone = -1.0, piv = S->dynpiv, tpiv = tinywf_(S) * S->tinypiv;
    const int ip0 = S->pan == S->pmat;              /* (in place: the original diagonal saved in dg0) */
    int *sts = (int *)brisk_try_malloc(sizeof(int) * 2 * ((size_t)W / (CTR_ > 0 ? CTR_ : 1) + (size_t)(k1 - k0) + 4));
    if (!sts) return 1;
    for (int c0 = 0; c0 < W; ) {
        const int p = chain_piece(S, k0, k1, c0), off = S->ss[p] - J0, ld = S->pnr[p], pend = S->ss[p + 1] - J0;
        double *P = S->pan + S->pbase[p];
        int b = W - c0 < nb ? W - c0 : nb; if (c0 + b > pend) b = pend - c0;      /* (a block never crosses a piece) */
        const int cl = c0 - off;                                                     /* (the block's first column in its piece) */
        if (mode == 2) {
            const double *P0 = S->pmat + S->pbase[p];
            for (int c = cl; c < cl + b; c++) {
                double *col = P + (size_t)c * ld;
                sc_colupd(col, P, ld, cl, c, c, cl + b);
                double d = col[c];
                const double dd = fabs(ip0 ? S->dg0[S->ss[p] + c] : P0[(size_t)c * ld + c]);
                int tiny = 0;
                if (!(d > tpiv * dd) || !(d > 0)) { ntiny++; tiny = tiny_replace(&d, dd, S->tinyreg, S->tinyfloor); if (!tiny && S->tflag) S->tflag[S->ss[p] + c] = 1; }
                const double l = sqrt(d), il = 1.0 / l;
                col[c] = l;
                if (tiny) { for (int r = c + 1; r < cl + b; r++) col[r] = 0; }
                else for (int r = c + 1; r < cl + b; r++) col[r] *= il;
            }
        } else if (mode == 3) {      /* (the column loop of signed_chol_blocked within the block) */
            const signed char *sgp = S->sgn + S->ss[p];
            for (int c = cl; c < cl + b; c++) {
                double *col = P + (size_t)c * ld;
                for (int k2 = cl; k2 < c; k2++) {
                    const double *ck = P + (size_t)k2 * ld;
                    const double f = ck[c] * sgp[k2];
                    if (f == 0) continue;
                    for (int r = c; r < cl + b; r++) col[r] -= f * ck[r];
                }
                double d = col[c]; const double sc = sgp[c];
                if (!(d * sc > 0)) { d = sc * piv; nrep++; }
                const double l = sqrt(fabs(d)), il = 1.0 / (l * sc);
                col[c] = l;
                for (int r = c + 1; r < cl + b; r++) col[r] *= il;
            }
        } else
        for (int c = cl; c < cl + b; c++) {
            double *col = P + (size_t)c * ld;
            sc_colupd(col, P, ld, cl, c, c, cl + b);
            double d = col[c];
            if (!(d > 0)) { d = piv; nrep++; }
            const double l = sqrt(d), il = 1.0 / l;
            col[c] = l;
            for (int r = c + 1; r < cl + b; r++) col[r] *= il;
        }
        const int below = NR - (c0 + b), tw = W - (c0 + b);
        if (below > 0) {
            const double *Ld = P + (size_t)cl * ld + cl;
            double *L1 = P + (size_t)cl * ld + cl + b;           /* (the rows below the block: row c0 + b + i of the chain at L1[i]) */
            const int nri = (below + CTR_ - 1) / CTR_;
            const int tn = panel_team((double)below * (tw > 0 ? tw : 1) * b);
            #pragma omp parallel for schedule(static) num_threads(tn) if (tn > 1 && nri > 1)
            for (int I = 0; I < nri; I++) {
                const int r0 = I * CTR_, rh = below - r0 < CTR_ ? below - r0 : CTR_;
                sc_trsm(rh, b, Ld, ld, L1 + r0, ld);
                if (mode == 3)       /* (L21 = P21 L11^-T S: the negative columns negated) */
                    for (int c = 0; c < b; c++) if (S->sgn[S->ss[p] + cl + c] < 0) { double *col = L1 + (size_t)c * ld + r0; for (int r = 0; r < rh; r++) col[r] = -col[r]; }
            }
            if (mode == 2)       /* (a dropped column: exactly zero below, as chol_tiny_blocked_f) */
                for (int c = cl; c < cl + b; c++)
                    if (P[(size_t)c * ld + c] >= 1e63) { double *col = P + (size_t)c * ld + cl + b; for (int r = 0; r < below; r++) col[r] = 0; }
            if (tw > 0) {
                /* (mode 3: the block's positive columns subtract their products and its negative ones add them; a block of both signs,
                 * rare (the cone's few unknowns), gets its two kinds of columns side by side in a copy, as signed_chol_blocked does) */
                int npos = b, nneg = 0;
                if (mode == 3) { npos = 0; for (int c = 0; c < b; c++) npos += S->sgn[S->ss[p] + cl + c] > 0; nneg = b - npos; }
                const double al = npos == 0 ? 1.0 : -1.0, one = 1.0;
                double *mb = NULL;
                if (npos > 0 && nneg > 0) {
                    mb = (double *)brisk_try_malloc(sizeof(double) * (size_t)below * b);
                    if (!mb) { free(sts); return 1; }
                    int a = 0, q = npos;
                    for (int c = 0; c < b; c++) memcpy(mb + (size_t)(S->sgn[S->ss[p] + cl + c] > 0 ? a++ : q++) * below, L1 + (size_t)c * ld, sizeof(double) * (size_t)below);
                }
                int ns_ = 0;                                    /* (the strips, none crossing a piece) */
                for (int s = c0 + b; s < W; ) {
                    const int p2 = chain_piece(S, k0, k1, s), e2 = S->ss[p2 + 1] - J0;
                    int cw = W - s < CTR_ ? W - s : CTR_; if (s + cw > e2) cw = e2 - s;
                    sts[2 * ns_] = s; sts[2 * ns_ + 1] = p2; ns_++; s += cw;
                }
                #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1 && ns_ > 1)
                for (int J = 0; J < ns_; J++) {
                    const int s = sts[2 * J], p2 = sts[2 * J + 1], e2 = S->ss[p2 + 1] - J0, off2 = S->ss[p2] - J0, ld2 = S->pnr[p2];
                    int cw = W - s < CTR_ ? W - s : CTR_; if (s + cw > e2) cw = e2 - s;
                    double *C = S->pan + S->pbase[p2] + (size_t)(s - off2) * ld2 + (s - off2);
                    const int rest = NR - s - cw;
                    if (!mb) {
                        const double *A = L1 + (s - c0 - b);
                        BL(dsyrk_)("L", "N", &cw, &b, &al, A, &ld, &DONE, C, &ld2);
                        if (rest > 0) BL(dgemm_)("N", "T", &rest, &cw, &b, &al, A + cw, &ld, A, &ld, &DONE, C + cw, &ld2);
                    } else {
                        const double *Ap = mb + (s - c0 - b), *An = mb + (size_t)npos * below + (s - c0 - b);
                        BL(dsyrk_)("L", "N", &cw, &npos, &mone, Ap, &below, &DONE, C, &ld2);
                        BL(dsyrk_)("L", "N", &cw, &nneg, &one, An, &below, &DONE, C, &ld2);
                        if (rest > 0) { BL(dgemm_)("N", "T", &rest, &cw, &npos, &mone, Ap + cw, &below, Ap, &below, &DONE, C + cw, &ld2);
                                        BL(dgemm_)("N", "T", &rest, &cw, &nneg, &one, An + cw, &below, An, &below, &DONE, C + cw, &ld2); }
                    }
                }
                free(mb);
            }
        }
        c0 += b;
    }
    free(sts);
    if (nrep) {
#pragma omp atomic
        S->ndyn += nrep;
    }
    if (ntiny) {
#pragma omp atomic
        S->ntiny += ntiny;
    }
    if (g_ftime > 0) {
        const double tq2 = omp_get_wtime();
        #pragma omp atomic
        g_ft[2] += tq2 - tq1;
        if (g_ftime > 1) { static int npr_ = 0; if (npr_++ < 2) printf("   [chain of %d pieces, %d columns, %d rows, mode %d: outside sources %.3fs (%d tiles, %.3g flops), the chain %.3fs (%.1f Gflop/s)]\n",
            k1 - k0 + 1, W, NR, mode, tq1 - tq0, ntile, wext, tq2 - tq1, ((double)W * W * W / 3.0 + (double)(NR - W) * W * W) / (tq2 - tq1) / 1e9); }
    }
    return 0;
}
/* one node: shift, updates (row blocks, as tasks when par), panel factorization */
/* (27 November 2026, the QP developer) BRISK_SNPROF=1, a measurement for every solver that uses this factorization:
 * the time of each supernode (its updates received and its own factorization, as the route does them) by its width
 * (columns) and its rows, in powers of two; at exit a table to stderr, or appended to the file BRISK_SNPROF_OUT. It only
 * reads the clock around a node: the arithmetic and its order are unchanged. */
static int g_snprof = -1;
static long long g_snp_ns[11][11], g_snp_n[11][11], g_snp_tot_ns, g_snp_calls; static double g_snp_fl[11][11];
static _Thread_local double g_snp_mark_t; static _Thread_local int g_snp_mark_k = -1; static _Thread_local SChol *g_snp_mark_S;
static int snp_b(int x) { int b = 0; while (b < 10 && (2 << b) <= x) b++; return b; }
static void snp_add(const SChol *S, int k, double dt) {
    const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k], a = snp_b(w), b = snp_b(nr);
    const double fl = (double)w * w * w / 3.0 + (double)(nr - w) * w * w + (double)(nr - w) * (nr - w) * w;
    __atomic_fetch_add(&g_snp_ns[a][b], (long long)(dt * 1e9), __ATOMIC_RELAXED); __atomic_fetch_add(&g_snp_n[a][b], 1LL, __ATOMIC_RELAXED);
    #pragma omp atomic
    g_snp_fl[a][b] += fl;
}
static void snp_print(void) {
    FILE *f = stderr; const char *o = getenv("BRISK_SNPROF_OUT"); if (o && *o) { FILE *g = fopen(o, "a"); if (g) f = g; }
    double tot = 0; for (int a = 0; a < 11; a++) for (int b = 0; b < 11; b++) tot += g_snp_ns[a][b] * 1e-9;
    fprintf(f, "[snprof] factorizations %lld, their time %.6f s, in the nodes %.6f s\n", g_snp_calls, g_snp_tot_ns * 1e-9, tot);
    fprintf(f, "[snprof] width_lo width_hi rows_lo rows_hi nodes seconds gflop\n");
    for (int a = 0; a < 11; a++) for (int b = 0; b < 11; b++) if (g_snp_n[a][b])
        fprintf(f, "[snprof] %d %d %d %d %lld %.6f %.6f\n", 1 << a, a == 10 ? -1 : (2 << a) - 1, 1 << b, b == 10 ? -1 : (2 << b) - 1, g_snp_n[a][b], g_snp_ns[a][b] * 1e-9, g_snp_fl[a][b] * 1e-9);
    if (f != stderr) fclose(f);
}
static int snp_on(void) { if (g_snprof < 0) { g_snprof = getenv("BRISK_SNPROF") && atoi(getenv("BRISK_SNPROF")) > 0; if (g_snprof) atexit(snp_print); } return g_snprof; }
/* (the left-looking route: the time from one node's start to the next's is the first node's) */
static void snp_mark(SChol *S, int k) {
    const double t = omp_get_wtime();
    if (g_snp_mark_k >= 0 && g_snp_mark_S == S) snp_add(S, g_snp_mark_k, t - g_snp_mark_t);
    g_snp_mark_k = k; g_snp_mark_t = t; g_snp_mark_S = S;
}
static void fnode_body(SChol *S, int k, double shift, int par);
static void fnode(SChol *S, int k, double shift, int par) {
    if (!snp_on()) { fnode_body(S, k, shift, par); return; }
    const double t0 = omp_get_wtime(); fnode_body(S, k, shift, par); snp_add(S, k, omp_get_wtime() - t0);
}
static void fnode_body(SChol *S, int k, double shift, int par) {
    if (S->fail) return;
    if (S->pch0 && S->pch0[k] >= 0) {          /* (a piece of a chain factored whole: at its first piece, nothing at the others) */
        if (S->pch0[k] == k) {
            int md_ = 0; const int k1_ = piece_chain_end(S, k, &md_);
            for (int p_ = k; p_ < S->ns && S->pch0[p_] == k; p_++) S->pwhole[p_] = k1_ >= 0;
            if (k1_ >= 0) { if (fnode_piece_chain(S, k, k1_, shift, md_)) S->fail = 1; return; }
        } else if (S->pwhole[k]) return;
    }
    const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k];
    double *Pk = S->pan + S->pbase[k];
    if (shift != 0)
        for (int cc = 0; cc < w; cc++) { double *d = &Pk[(size_t)cc * nr + cc]; *d += shift * (fabs(*d) > 0 ? fabs(*d) : 1.0); }
    /* (2 November 2026, the SOCP developer) the cone solver's nodes keep whole rows of tiles (below), FB_RB rows
     * each; a node of few rows fed by many sources then had its whole update on one or two threads: CBLIB's beam7 (SOCP), the
     * root of about 470 rows (the 467 dense columns) receives about 218,000 one-column sources, two tiles of 256 rows, and the
     * profile at four threads found one thread working in most samples. Such a node (at least 1,024 sources, fewer than 8 FB_RB
     * rows) is cut into 8 tiles of rows (at least 32 rows, a multiple of 32): fixed by the node alone, so the same tiles, and the
     * same arithmetic, at any thread count */
    int rbw = FB_RB;
    if (S->dynpiv > 0 && S->ul_ptr[k + 1] - S->ul_ptr[k] >= 1024 && nr < 8 * FB_RB && S->swk[k] >= 8 * 4e6) {   /* (and work for 8 tiles: each at least the 4e6 flops from which panel_team starts a team; a small node cut into tiles only scans its sources 8 times) */
        int t_ = (nr + 7) / 8; t_ = (t_ + 31) / 32 * 32; if (t_ < 32) t_ = 32; if (t_ < rbw) rbw = t_;
    }
    const int nblk = (nr + rbw - 1) / rbw;
    /* 17 October 2026: the updates also by blocks of FB_CB target columns (the SDP path's factorizations; the cone
     * solver's, with dynamic pivots, keep whole rows of tiles). A chain of large supernodes (the dense cliques of a
     * chained SOS relaxation: broyden25, 19 nodes of about 840 columns) gave a node's update from its one child
     * as three row tasks for four threads. The tiles are fixed, so the arithmetic is the same at any thread count
     * (BRISK_FCB: their width, 0 = whole rows as before). */
    if (g_fcb < 0) { const char *e = getenv("BRISK_FCB"); g_fcb = e ? atoi(e) : 256; }
    if (g_ftile < 0) { const char *e = getenv("BRISK_FTILE"); g_ftile = e ? atoi(e) : 132; }
    /* (every such node, not only those of the parallel part of the tree, which depends on the thread count: on the
     * others the tasks run in place, in the order made, so the arithmetic is the same) */
    /* (24 November 2026, the SOCP developer) the SOCP solver's factorizations (g_bigseq): the graph for a node of at least 1e8 flops,
     * by the node alone, wherever it lies (with a team where one is free, in place inside the subtrees' region: the graph's order is
     * fixed, so the same bits; schol_set_tinydag 2); the smaller nodes keep the tiles below. A choice by the team, or by the top of the tree, followed the
     * thread count (mesh flow A283, SOCP: three iteration logs at 1, 2 and 4 threads); the graph for every node, run in place, made
     * two small SOCPs 6-7 % slower (socp_socopf_1354_pegase, socp_riskinf_10000x50xnear) */
    if (g_ftile > 0 && w > g_ftile && (!(S->dynpiv > 0) || S->lpdyn) && (!(S->tinypiv > 0) || S->tinydag == 1 || (S->tinydag == 2 && S->swk[k] >= 1e8))) {     /* (tinydag 2: the SOCP solver's, by the node's work alone) */
        int neg = 0;
        if (S->sgn) for (int c = 0; c < w; c++) if (S->sgn[S->ss[k] + c] < 0) { neg = 1; break; }
        /* (25 November 2026) the LP method's nodes of both signs, the positive columns first (schol_set_snmix, schol_set_lpmix):
         * the same graph with one sign a tile. A node of negative columns only stays with the panel factorization below */
        if (neg && S->lpmix && S->lpsmall && S->sgn[S->ss[k]] > 0) {
            int w1 = 0; while (w1 < w && S->sgn[S->ss[k] + w1] > 0) w1++;
            int two = 1; for (int c = w1; two && c < w; c++) if (S->sgn[S->ss[k] + c] > 0) two = 0;
            if (two) neg = 0;
        }
        if (!neg) {
            const double tp0 = g_ftime > 0 ? omp_get_wtime() : 0;
            /* (24 November 2026, the SOCP developer, with BRISK_CONENEDAG) a node of the top that the SOCP solver's tree loop calls
             * outside any team (schol_set_bigseq): the graph on its own team (panel_team), OpenBLAS on one thread inside it and the
             * master's per-thread setting given to the team, as in the subtrees' region; called without a team the graph's tasks
             * ran in place, one after the other */
            const int tnd_ = !par && g_bigseq && S->tinydag ? panel_team(S->swk[k]) : 1;
            if (tnd_ > 1) {
                int bprev_ = 0; const int tiles_ = g_cone_tiles; int bad_ = 0;
                if (BL(openblas_get_num_threads) && BL(openblas_set_num_threads)) { bprev_ = BL(openblas_get_num_threads)(); if (bprev_ > 1) BL(openblas_set_num_threads)(1); }
                #pragma omp parallel num_threads(tnd_)
                {   const int own_ = g_cone_tiles; g_cone_tiles = tiles_;
                    #pragma omp single
                    bad_ = fnode_dag(S, k, 1);
                    g_cone_tiles = own_; }
                if (bprev_ > 1) BL(openblas_set_num_threads)(bprev_);
                if (bad_) S->fail = 1;
            } else
            if (fnode_dag(S, k, par)) S->fail = 1;
            if (g_ftime > 0) { const double tp1 = omp_get_wtime();
                #pragma omp atomic
                g_ft[2] += tp1 - tp0; }
            return;
        }
    }
    /* (3 November 2026, the SOCP developer) a node of few rows fed by many small sources, by chunks of its
     * sources instead of tiles of its rows: each of FSRC_CH chunks (fixed by the sources' work, so the same at any thread count)
     * subtracts its sources' updates from its own zeroed copy of the node, and the copies are added to the node in chunk order
     * (the same bits at any thread count; the sums' order differs from the tiles'). With row tiles every source's inner loops
     * ran over its rows within one tile only: beam7 (SOCP), sources of about 68 entries into a root of about 470 rows, 8
     * tiles of 64 rows, inner loops of about 9 multiply-adds, the loop overhead several times the arithmetic. The copies cost
     * FSRC_CH times the node (at most 64 MB in all) */
    /* (15 November 2026, the SOCP developer, on the QP developer's finding) the chunked route also
     * asks that the copies' entries (FSRC_CH x nr x w, zeroed and summed at each factorization) be at most the sources' work tot: on
     * NNLS_20 (QP) about 4,400 single-column sources of about 20 entries feed a dense root of about 1,000 rows, the copies (8e6
     * entries, 64 MB) cost several times the sources' few million multiply-adds (64 ms a factorization against 10 ms by the row
     * tiles); beam7 (SOCP), the case of the rule, has copies of 1.8e6 entries against a work of about 5e8 */
    double fs_tot = -1.0;
    if (S->dynpiv > 0 && S->ul_ptr[k + 1] - S->ul_ptr[k] >= 1024 && nr < 8 * FB_RB && S->swk[k] >= 8 * 4e6 && (double)nr * w * FSRC_CH * 8.0 <= 6.4e7) {
        fs_tot = 0.0; double fs_max = 0.0;
        for (int u = S->ul_ptr[k]; u < S->ul_ptr[k + 1]; u++) { const int j = S->ul_j[u]; const double wu = (double)(S->pnr[j] - S->ul_p[u]) * S->ul_a[u] * (S->ss[j + 1] - S->ss[j]); fs_tot += wu; if (wu > fs_max) fs_max = wu; }
        /* (25 November 2026, the SOCP developer; schol_set_cone_tiling) the chunks are cut at equal shares of the sources' work, so
         * they balance only when no source holds more than a chunk's share: a source above it fills a chunk alone and the team waits
         * for it. Such a node takes the row tiles instead. Nonnegative least squares on a 180 x 180 image (SOCP): nodes of about
         * 1,600 rows fed by about 1,050 sources, two wide ones (the child separators) holding most of the work, updated on about one
         * thread (0.025 s, 0.013 s by the row tiles); beam7 (SOCP), the case of the chunks, has only small sources */
        if (S->conetile && fs_max * FSRC_CH > fs_tot) fs_tot = -1.0;
        /* (10 December 2026, the QP developer) the copies replace the row tiles' many short calls: a source whose rows span the
         * node's nblk row tiles is applied in up to nblk slices, each a call with its own searches and loops. The copies pay
         * when those calls cost more than the copies' entries, each zeroed and summed once (a call costs about FSRC_PAIR
         * entries); so the route also asks that the slices number at least the copies' entries over FSRC_PAIR. beam7
         * (SOCP), the case of the route: about 218,000 sources of 68 rows over 8 tiles, 1.7e6 slices against 1.8e6 entries;
         * CVXQP1_L (QP), a dense root of 792 rows fed by 2,239 sources of tens of columns: at most 15,700 slices against
         * 5.0e6 entries, the copies 0.45 s against 0.31 s by the row tiles at one thread (10 factorizations), 0.29 s
         * against 0.21 s at four. The QPs of the QP method's middle band have 0.001-0.005 slices an entry, the SOCPs that take
         * the copies 0.10-0.98 (huber_2000, portfolio_10000, robustlp_400, svm_5000); BRISK_FSRCPAIR: the constant (0: off) */
        static double pair_ = -1.0; if (pair_ < 0.0) { const char *e_ = getenv("BRISK_FSRCPAIR"); pair_ = e_ ? atof(e_) : FSRC_PAIR; if (!(pair_ >= 0.0)) pair_ = 0.0; }   /* (a test: the constant, 0 the rule off) */
        if (fs_tot >= 0.0 && pair_ > 0.0) {
            double pairs = 0.0;
            for (int u = S->ul_ptr[k]; u < S->ul_ptr[k + 1]; u++) { const int t_ = S->pnr[S->ul_j[u]] - S->ul_p[u]; pairs += t_ < nblk ? t_ : nblk; }
            if (pairs * pair_ < (double)FSRC_CH * nr * w) fs_tot = -1.0;
        }
    }
    if (S->dynpiv > 0 && S->ul_ptr[k + 1] - S->ul_ptr[k] >= 1024 && nr < 8 * FB_RB && S->swk[k] >= 8 * 4e6 && (double)nr * w * FSRC_CH * 8.0 <= 6.4e7
        && (double)FSRC_CH * nr * w <= fs_tot) {
        const int u0 = S->ul_ptr[k], u1 = S->ul_ptr[k + 1];
        double *buf = (double *)brisk_try_malloc(sizeof(double) * (size_t)nr * w * FSRC_CH);
        if (buf) {
            int cbd[FSRC_CH + 1];
            double tot = 0.0;
            for (int u = u0; u < u1; u++) { const int j = S->ul_j[u]; tot += (double)(S->pnr[j] - S->ul_p[u]) * S->ul_a[u] * (S->ss[j + 1] - S->ss[j]); }
            { double acc = 0.0; int c = 1; cbd[0] = u0;
              for (int u = u0; u < u1 && c < FSRC_CH; u++) { const int j = S->ul_j[u]; acc += (double)(S->pnr[j] - S->ul_p[u]) * S->ul_a[u] * (S->ss[j + 1] - S->ss[j]);
                  while (c < FSRC_CH && acc >= tot * c / FSRC_CH) cbd[c++] = u + 1; }
              while (c <= FSRC_CH) cbd[c++] = u1; cbd[FSRC_CH] = u1; }
            const size_t nw = (size_t)nr * w;
            if (par) {
                for (int c = FSRC_CH - 1; c >= 0; c--) {
                    #pragma omp task firstprivate(c)
                    { double *bc = buf + (size_t)c * nw; memset(bc, 0, sizeof(double) * nw); if (cbd[c + 1] > cbd[c]) fnode_upd_r(S, k, 0, nr, 0, w, fscr_get(S), cbd[c], cbd[c + 1], bc); }
                }
                #pragma omp taskwait
            } else {
                const int tn = panel_team(S->swk[k]);
                #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1)
                for (int c = FSRC_CH - 1; c >= 0; c--) { double *bc = buf + (size_t)c * nw; memset(bc, 0, sizeof(double) * nw); if (cbd[c + 1] > cbd[c]) fnode_upd_r(S, k, 0, nr, 0, w, fscr_get(S), cbd[c], cbd[c + 1], bc); }
            }
            for (size_t e = 0; e < nw; e++) { double v = Pk[e]; for (int c = 0; c < FSRC_CH; c++) v += buf[(size_t)c * nw + e]; Pk[e] = v; }
            free(buf);
            goto fsrc_done;
        }
    }
    /* (25 November 2026, the SOCP developer) the SOCP solver's full system: a node of at least CT_NT times the 4e6 flops from which
     * panel_team starts a team, by the column tiles of cone_col_tiles (chosen by the node alone; smaller nodes keep the row tiles) */
    if (g_colt < 0) { const char *e = getenv("BRISK_CONECOLTILES"); g_colt = e ? atoi(e) : 1; }
    if (g_colt && S->conetile && S->dynpiv > 0 && !S->lpdyn && S->swk[k] >= CT_NT * 4e6) {
        int *tl = NULL; const int nc_ = (w + CT_TR - 1) / CT_TR, nt = cone_col_tiles(nr, w, (CT_NT + nc_ - 1) / nc_, &tl);
        if (nt > 0) {
            if (par) {
                for (int t = 0; t < nt; t++) {
                    #pragma omp task firstprivate(t)
                    fnode_upd(S, k, tl[4 * t], tl[4 * t + 1], tl[4 * t + 2], tl[4 * t + 3], fscr_get(S));
                }
                #pragma omp taskwait
            } else {
                const int tn = nt > 1 ? panel_team(S->swk[k]) : 1;
                #pragma omp parallel for schedule(dynamic, 1) num_threads(tn) if (tn > 1)
                for (int t = 0; t < nt; t++) fnode_upd(S, k, tl[4 * t], tl[4 * t + 1], tl[4 * t + 2], tl[4 * t + 3], fscr_get(S));
            }
            free(tl);
            goto fsrc_done;
        }
    }
    const int cbw = (g_fcb > 0 && (!(S->dynpiv > 0) || S->lpdyn) && !(S->conesmall & 4)) ? g_fcb : w, ncb = (w + cbw - 1) / cbw;     /* (the SOCP solver's normal equations with schol_set_cone_small: whole rows of tiles, as its full system's, for the grouped products below) */
    /* (2 November 2026, the SOCP developer) the tiles handed out from the last rows up: in the lower triangle a tile's work
     * grows with its rows (8 row tiles: 1 : 3 : ... : 15), and handed out from the first, the largest started last and ran
     * alone at the end (about 1.7 times the ideal time on four threads); from the last, they balance. Each tile writes its own
     * rows of the node and computes the same in any order: the same bits */
    if (par && nblk * ncb > 1) {
        for (int b = nblk - 1; b >= 0; b--)
            for (int cb = 0; cb < ncb; cb++) {
                #pragma omp task firstprivate(b, cb)
                fnode_upd(S, k, b * rbw, (b + 1) * rbw < nr ? (b + 1) * rbw : nr, cb * cbw, (cb + 1) * cbw < w ? (cb + 1) * cbw : w, fscr_get(S));
            }
        #pragma omp taskwait
    } else {
        /* (17 October 2026: a large node's tiles on the team of panel_team, when the tree runs sequentially; the
         * tiles write disjoint parts of the node, so the results are those of the loop) */
        const int tn = nblk * ncb > 1 ? panel_team(S->swk[k]) : 1;
        if (tn > 1) {                                   /* (a team only when there is one: a region per node costs) */
            #pragma omp parallel for schedule(dynamic, 1) num_threads(tn)
            for (int bc = nblk * ncb - 1; bc >= 0; bc--) {
                const int b = bc / ncb, cb = bc % ncb;
                fnode_upd(S, k, b * rbw, (b + 1) * rbw < nr ? (b + 1) * rbw : nr, cb * cbw, (cb + 1) * cbw < w ? (cb + 1) * cbw : w, fscr_get(S));
            }
        } else
            for (int b = 0; b < nblk; b++)
                for (int cb = 0; cb < ncb; cb++)
                    fnode_upd(S, k, b * rbw, (b + 1) * rbw < nr ? (b + 1) * rbw : nr, cb * cbw, (cb + 1) * cbw < w ? (cb + 1) * cbw : w, fscr_get(S));
    }
fsrc_done:;
    const double tp0 = g_ftime > 0 ? omp_get_wtime() : 0;
    if (fnode_factor(S, k, fscr_get(S), par)) S->fail = 1;
    if (g_ftime > 0) { const double tp1 = omp_get_wtime();
        #pragma omp atomic
        g_ft[2] += tp1 - tp0; }
}
/* task driver: a finished node releases its parent once all children are done */
static void fnode_chain(SChol *S, int k, double shift, const char *big) {
    for (;;) {
        fnode(S, k, shift, big[k]);
        const int p = S->spar[k];
        if (p < 0) return;
        int left;
        #pragma omp flush
        #pragma omp atomic capture
        left = --S->wk->fcnt[p];
        if (left != 0) return;
        #pragma omp flush
        k = p;                                   /* the last child continues with the parent */
    }
}
static void fsubtree(SChol *S, int u, double shift) {
    for (int k = S->sfd[u]; k <= u; k++) fnode(S, k, shift, 0);
}
static _Thread_local int g_solve_seq;       /* (defined with the solve routines) */
static int schol_factor_(SChol *S, double shift);
int schol_factor(SChol *S, double shift) {
    {   /* (1 December 2026, the SOCP developer, a diagnostic: BRISK_SNSTAT=1) the supernodes by width, weighted by their own work
         * (the dense block's factorization and the update it sends: w nr^2 - w^2 nr + w^3/3 with nr its rows), once per factor */
        static int sns = -1; if (sns < 0) sns = getenv("BRISK_SNSTAT") ? 1 : 0;
        static SChol *last_ = NULL;
        if (sns && S != last_ && S->ss && S->pnr) { last_ = S; double cnt[8] = {0}, fl[8] = {0}, tot = 0; int wmax = 0;
            for (int k = 0; k < S->ns; k++) { const double w = S->ss[k + 1] - S->ss[k], r = S->pnr[k];
                const double f = w * r * r - w * w * r + w * w * w / 3.0; int b = w <= 1 ? 0 : w <= 4 ? 1 : w <= 16 ? 2 : w <= 64 ? 3 : w <= 256 ? 4 : w <= 1024 ? 5 : 6;
                cnt[b]++; fl[b] += f; tot += f; if (w > wmax) wmax = (int)w; }
            printf("   [supernodes %d (widest %d): by width 1 | 2-4 | 5-16 | 17-64 | 65-256 | 257-1024 | >1024: counts %.0f %.0f %.0f %.0f %.0f %.0f %.0f; work %% %.1f %.1f %.1f %.1f %.1f %.1f %.1f of %.3g]\n",
                   S->ns, wmax, cnt[0], cnt[1], cnt[2], cnt[3], cnt[4], cnt[5], cnt[6], 100 * fl[0] / tot, 100 * fl[1] / tot, 100 * fl[2] / tot, 100 * fl[3] / tot, 100 * fl[4] / tot, 100 * fl[5] / tot, 100 * fl[6] / tot, tot);
            /* (8 December 2026, the SOCP developer) and the last 64 nodes: width x rows, a piece of a cut node marked p */
            printf("   [the last nodes, width x rows:");
            for (int k = S->ns > 64 ? S->ns - 64 : 0; k < S->ns; k++) printf(" %dx%d%s", S->ss[k + 1] - S->ss[k], S->pnr[k], S->pch0 && S->pch0[k] >= 0 ? "p" : "");
            printf("]\n");
            /* the trailing blocks: from each supernode's first column to the end, the density of L there and the share of the work */
            { const double thr[3] = {0.6, 0.8, 0.95}; int best[3] = {-1, -1, -1}; double nz = 0, wk = 0, bw[3] = {0}, bd[3] = {0};
              for (int k = S->ns - 1; k >= 0; k--) { const double w = S->ss[k + 1] - S->ss[k], r = S->pnr[k];
                  nz += w * r - 0.5 * w * (w - 1); wk += w * r * r - w * w * r + w * w * w / 3.0;
                  const double t = S->m - S->ss[k], d = nz / (0.5 * t * (t + 1));
                  for (int q = 0; q < 3; q++) if (d >= thr[q]) { best[q] = S->ss[k]; bw[q] = wk / tot; bd[q] = d; } }
              printf("   [trailing dense blocks: density >= 0.6: %d columns (%.1f %% of the work); >= 0.8: %d (%.1f %%); >= 0.95: %d (%.1f %%)]\n",
                     best[0] < 0 ? 0 : S->m - best[0], 100 * bw[0], best[1] < 0 ? 0 : S->m - best[1], 100 * bw[1], best[2] < 0 ? 0 : S->m - best[2], 100 * bw[2]); (void)bd; } }
    }
    if (g_ftime < 0) g_ftime = getenv("BRISK_FTIME") ? atoi(getenv("BRISK_FTIME")) : 0;
    const double t0 = g_ftime > 0 ? omp_get_wtime() : 0;
    S->tinyreg = g_tinyreg; S->tinyfloor = g_tinyfloor;      /* (the caller's setting, for every thread of the factorization: ISSUES 822) */
    const int snp_ = snp_on(); const double ts_ = snp_ ? omp_get_wtime() : 0;
    const int pm_ = brisk_par_mark();
    const int r = schol_factor_(S, shift);
    if (brisk_par_failed(pm_)) schol_oom();     /* (8 December 2026, ISSUES 978) an allocation failed in the parallel regions (S stopped): the return point or the end of the process, on this thread */
    if (snp_) { if (g_snp_mark_k >= 0 && g_snp_mark_S == S) snp_add(S, g_snp_mark_k, omp_get_wtime() - g_snp_mark_t); g_snp_mark_k = -1;
        __atomic_fetch_add(&g_snp_tot_ns, (long long)((omp_get_wtime() - ts_) * 1e9), __ATOMIC_RELAXED); __atomic_fetch_add(&g_snp_calls, 1LL, __ATOMIC_RELAXED); }
    if (g_ftime > 0) g_ft[3] += omp_get_wtime() - t0;
    return r;
}
static int schol_factor_(SChol *S, double shift) {
    /* (10 November 2026) stopped before it starts: nothing done. The copy of the values below is itself seconds on a large
     * factor (2.4 GB: 5.7 s on the outside LP benchmark's network LP of 60,000 nodes, E0005_3), and the race's dual simplex
     * job had won before the interior-point method's first factorization began: the race took 15 s for a 5.7 s solve */
    S->stopped = 0;
    if (fstop_now(S)) return 1;
    S->fgen++;
    if (g_fpar < 0) {
        g_fpar = 1; const char *e = getenv("BRISK_FCUT"); g_fcut = e ? atof(e) : 16.0;
        if ((e = getenv("BRISK_FRB"))) FB_RB = atoi(e);
        if ((e = getenv("BRISK_FNB"))) FB_NB = atoi(e);
    }
    /* 5.7: also for a caller that works sequentially (the LP method: schol_set_solve_seq): at one thread
     * the plain left-looking code is 25-30 % faster than the tree-parallel one on its patterns */
    if (g_solve_seq) return schol_factor_ll(S, shift);
    if (g_fstat < 0) g_fstat = getenv("BRISK_FSTAT") != NULL;
    const int ns = S->ns;
    S->mval_ok = 0;
    sc_ensure(S);
    if (S->inplace && (S->tinypiv <= 0 || sc_save_diag0(S))) {
        if (S->pan && S->pan != S->pmat) free(S->pan);
        S->pan = S->pmat;
    } else {
        const double tc0 = g_ftime > 0 ? omp_get_wtime() : 0;
        sc_drop_moff(S);
        if (!S->pan || S->pan == S->pmat) S->pan = sc_malloc(sizeof(double) * (S->pansz ? S->pansz : 1));
        if (!S->pan) { fprintf(stderr, "brisk: out of memory (the copy of a sparse factor, %.1f GB)\n", 8.0 * (double)S->pansz / 1e9); schol_oom(); }
        {   /* 17 October 2026: the copy of the values by chunks on the threads (the first one also faults the new
             * storage in on all of them: broyden25, 219 MB, 1.3-1.9 s on one thread on a host with dear page faults) */
            const size_t n = S->pansz, ch = (size_t)1 << 18, nch = (n + ch - 1) / ch;
            double *dst = S->pan; const double *src = S->pmat;
            #pragma omp parallel for schedule(static) if (n >= ((size_t)1 << 21) && !omp_in_parallel())
            for (size_t h = 0; h < nch; h++) { const size_t a = h * ch, l = a + ch < n ? ch : n - a;
                if (sc_stop_seen(S)) continue;     /* (10 November 2026: stopped meanwhile, the rest of the copy skipped; checked after the loop) */
                memcpy(dst + a, src + a, sizeof(double) * l); }
        }
        if (g_ftime > 0) { g_ft[5] += omp_get_wtime() - tc0; g_pansz_dbg = (double)S->pansz; if (g_ftime > 1) printf("   [copy %p <- %p: %.3f s]\n", (void *)S->pan, (void *)S->pmat, omp_get_wtime() - tc0); }
    }
    if (!S->ul_ptr) sc_build_tree(S);
    S->fail = 0;
    if (fstop_now(S)) return 1;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
    if (g_bigseq > 1) nt = g_bigseq;     /* (the SOCP solver: its count passed here, OpenMP's own count left at one; changing that count
                                          * around each factorization made the same calls twice as slow: socp_robustls_20000x2000, SOCP) */
    if (omp_in_parallel()) nt = 1;
#endif
    if (!fscr_ensure(S, nt > g_panel_nt ? nt : g_panel_nt, S->m)) { S->stopped = 1; return 1; }     /* (8 December 2026: as fscr_ensure) */
    const double tot = ns > 0 ? S->ssub[ns - 1] + 0.0 : 0.0;
    double totw = 0; for (int k = 0; k < ns; k++) if (S->spar[k] < 0) totw += S->ssub[k];
    (void)tot;
    if (g_ftime < 0) g_ftime = getenv("BRISK_FTIME") ? atoi(getenv("BRISK_FTIME")) : 0;
    if (g_ftime > 0) { static int once = 0; if (!once++) { double mx = 0; for (int k = 0; k < ns; k++) if (S->swk[k] > mx) mx = S->swk[k]; printf("   [sparse factor: nt %d, ns %d, totw %.3g, largest node work %.3g]\n", nt, ns, totw, mx); } }
    if (g_ftime > 1) { static int lastns = -1; if (ns != lastns) { lastns = ns;      /* (BRISK_FTIME=2: the nodes' work by their width, once per analysis) */
        static const int wb[7] = { 1, 4, 16, 64, 256, 1024, 1 << 30 }; double hw[7] = { 0 }; long hc[7] = { 0 }, hn[7] = { 0 };
        for (int k = 0; k < ns; k++) { const int w = S->ss[k + 1] - S->ss[k]; int b = 0; while (w > wb[b]) b++; hw[b] += S->swk[k]; hc[b]++; hn[b] += w; }
        printf("   [sparse factor: %d nodes; by width up to 1, 4, 16, 64, 256, 1024, more: nodes", ns); for (int b = 0; b < 7; b++) printf(" %ld", hc[b]);
        printf("; columns"); for (int b = 0; b < 7; b++) printf(" %ld", hn[b]); printf("; work"); for (int b = 0; b < 7; b++) printf(" %.2g", hw[b]); printf("]\n"); } }
    S->chain_ok = nt <= 1 || totw < 2e7 || g_bigseq;      /* (the routes below that factor the nodes in their index order: fnode_piece_chain) */
    if (nt <= 1 || totw < 2e7) {
        if (g_ftime > 0) {      /* (8 November 2026, the SOCP developer, a measurement: the nodes of work below 1e8 apart from the rest, wall seconds) */
            for (int k = 0; k < ns && !S->fail; k++) { const double t0_ = omp_get_wtime(); fnode(S, k, shift, 0); g_ftsm[S->swk[k] < 1e8 ? 0 : 1] += omp_get_wtime() - t0_; g_ftsm[S->swk[k] < 1e8 ? 2 : 3] += 1; }
        } else
        for (int k = 0; k < ns && !S->fail; k++) fnode(S, k, shift, 0);
        return S->fail;
    }
    if (g_bigseq) {
        /* (23 November 2026, the SOCP developer; schol_set_bigseq, set by the SOCP solver) the subtrees below the cut on the
         * threads, each whole, as tasks; then the nodes above it one by one in their order, outside the parallel region, as
         * the sequential loop does (a large node by the panel team, schol_set_panel_threads). Every node is factored by the
         * same calls as in the sequential loop, in an order that respects the tree: the same factor bit for bit. The task
         * route for the nodes above the cut (below) took socp_robustls_20000x2000 (SOCP: one root node of 2.7e9 of its
         * 2.7e9 operations) from 0.6 to 2.5 s a solve's factorizations, beam7 (SOCP) 51 -> 217 s. Off: BRISK_CONETREEPAR2=0 */
        const double cut = totw / (g_fcut * nt);
        int nunit = 0; int *units = sx(sizeof(int) * (ns + 1));
        /* (25 November 2026, fnode_piece_chain) a chain of pieces is wholly in a subtree below the cut or wholly above it: each piece
         * counted with the subtree of the chain's last piece. A chain whose first pieces lay below the cut would be factored whole
         * from a subtree's task while the later pieces' other children were still being factored by other threads */
        double *ssc_ = sx(sizeof(double) * (ns + 1));
        for (int k = ns - 1; k >= 0; k--) ssc_[k] = (S->pch0 && S->pch0[k] >= 0 && k + 1 < ns && S->pch0[k + 1] == S->pch0[k]) ? ssc_[k + 1] : S->ssub[k];
        for (int k = 0; k < ns; k++) if (ssc_[k] < cut && (S->spar[k] < 0 || ssc_[S->spar[k]] >= cut)) units[nunit++] = k;
        {   /* (the largest first, ties by the index: a sort of n log n steps; the insertion sort of the route below takes the
             * square of the number of subtrees, 1.0 of 1.4 s on socp_robustls_20000x2000, SOCP) */
            BigU *bu_ = (BigU *)brisk_try_malloc(sizeof(BigU) * ((size_t)nunit + 1));
            if (bu_) { for (int i = 0; i < nunit; i++) { bu_[i].w = S->ssub[units[i]]; bu_[i].k = units[i]; } qsort(bu_, (size_t)nunit, sizeof(BigU), bigu_cmp); for (int i = 0; i < nunit; i++) units[i] = bu_[i].k; free(bu_); }
        }
        const double tpr0 = g_ftime > 0 ? omp_get_wtime() : 0;
        if (nunit > 1) {
            /* (the master's per-thread settings that the node factorization reads, given to every thread of the team for the region and
             * then given back: the dense nodes by fixed tiles, schol_set_cone_tiles. Without it a subtree factored by the master took the
             * tiled path and the same subtree on another thread did not, so the bits followed the schedule: mesh flow A283, SOCP, a
             * different iteration log on every run, 23 November 2026) */
            const int tiles_ = g_cone_tiles;
            /* (OpenBLAS on one thread inside the region, as the task route below: several threads in OpenBLAS's own threading at once
             * crashed in dsyrk under a node's factorization, image denoising P174, SOCP, through the library, 23 November 2026) */
            int bprev_ = 0;
            if (BL(openblas_get_num_threads) && BL(openblas_set_num_threads)) { bprev_ = BL(openblas_get_num_threads)(); if (bprev_ > 1) BL(openblas_set_num_threads)(1); }
            #pragma omp parallel num_threads(nt)
            {   const int own_ = g_cone_tiles; g_cone_tiles = tiles_;
                #pragma omp for schedule(dynamic, 1)
                for (int i = 0; i < nunit; i++) if (!S->fail) fsubtree(S, units[i], shift);
                g_cone_tiles = own_; }
            if (bprev_ > 1) BL(openblas_set_num_threads)(bprev_);
        } else for (int i = 0; i < nunit; i++) fsubtree(S, units[i], shift);
        if (g_ftime > 0) g_ft[4] += omp_get_wtime() - tpr0;
        if (g_ftime > 1) {      /* (24 November 2026, the SOCP developer, a measurement: the top's nodes of work 1e9 and more, wall seconds, first factorization) */
            static int nprint_ = 0; const int pr_ = nprint_++ == 0; double tsm_ = 0; int nsm_ = 0;
            for (int k = 0; k < ns && !S->fail; k++) if (ssc_[k] >= cut) { const double t0_ = omp_get_wtime(); fnode(S, k, shift, 0); const double dt_ = omp_get_wtime() - t0_;
                if (pr_ && S->swk[k] >= 1e9) printf("   [top node %d: %d columns, %d rows, %ld sources, work %.3g, %.3fs, %.1f Gflop/s]\n", k, S->ss[k + 1] - S->ss[k], S->pnr[k], (long)(S->ul_ptr[k + 1] - S->ul_ptr[k]), S->swk[k], dt_, S->swk[k] / dt_ / 1e9);
                else { tsm_ += dt_; nsm_++; } }
            if (pr_) printf("   [the top's other %d nodes %.3fs; the subtrees %.3fs]\n", nsm_, tsm_, omp_get_wtime() - tpr0 - tsm_);
        } else
        for (int k = 0; k < ns && !S->fail; k++) if (ssc_[k] >= cut) fnode(S, k, shift, 0);
        free(units); free(ssc_);
        return S->fail;
    }
    int blas_prev = 0;
    if (BL(openblas_get_num_threads) && BL(openblas_set_num_threads)) { blas_prev = BL(openblas_get_num_threads)(); if (blas_prev > 1) BL(openblas_set_num_threads)(1); }
    /* units: maximal subtrees below the cut (work < totw / (fcut * nt)), run whole; nodes
     * above it run one by one, large ones with task-parallel row blocks and tiles */
    const double cut = totw / (g_fcut * nt);
    char *big = sx(ns + 1);
    int *fcnt = S->wk->fcnt = sx(sizeof(int) * (ns + 1));
    for (int k = 0; k < ns; k++) big[k] = S->ssub[k] >= cut;
    for (int k = 0; k < ns; k++) if (S->spar[k] >= 0 && big[S->spar[k]]) fcnt[S->spar[k]]++;
    /* a node is "big" for intra-node tasks only if its own work is worth splitting */
    char *nodepar = sx(ns + 1);
    for (int k = 0; k < ns; k++) nodepar[k] = big[k] && S->swk[k] >= 4e6;
    int nunit = 0;
    int *units = sx(sizeof(int) * (ns + 1));
    for (int k = 0; k < ns; k++) if (!big[k] && (S->spar[k] < 0 || big[S->spar[k]])) units[nunit++] = k;
    /* largest units first (23 November 2026, the SOCP developer: by a sort of n log n steps, ties by the index as the insertion sort
     * that stood here, which took the square of the number of units: about 1 s of 1.4 s in a solve's factorizations of
     * socp_robustls_20000x2000, SOCP, on the route above) */
    {   BigU *bu_ = (BigU *)brisk_try_malloc(sizeof(BigU) * ((size_t)nunit + 1));
        if (bu_) { for (int i = 0; i < nunit; i++) { bu_[i].w = S->ssub[units[i]]; bu_[i].k = units[i]; } qsort(bu_, (size_t)nunit, sizeof(BigU), bigu_cmp); for (int i = 0; i < nunit; i++) units[i] = bu_[i].k; free(bu_); }
        else for (int i = 1; i < nunit; i++) { int u = units[i], q = i; while (q > 0 && S->ssub[units[q - 1]] < S->ssub[u]) { units[q] = units[q - 1]; q--; } units[q] = u; } }
    /* big leaves (no children among the big nodes and no units below) start directly */
    const double tpr0 = g_ftime > 0 ? omp_get_wtime() : 0;
    #pragma omp parallel
    #pragma omp single
    {
        for (int i = 0; i < nunit; i++) {
            int u = units[i];
            #pragma omp task firstprivate(u)
            {
                fsubtree(S, u, shift);
                const int p = S->spar[u];
                if (p >= 0) {
                    int left;
                    #pragma omp flush
                    #pragma omp atomic capture
                    left = --fcnt[p];
                    #pragma omp flush
                    if (left == 0) fnode_chain(S, p, shift, nodepar);
                }
            }
        }
        for (int k = 0; k < ns; k++)
            if (big[k] && S->sfd[k] == k) {             /* a big leaf (no descendants at all) */
                int kk = k;
                #pragma omp task firstprivate(kk)
                fnode_chain(S, kk, shift, nodepar);
            }
        /* big nodes whose children are all big and have no units: covered by the chain */
    }
    if (g_ftime > 0) g_ft[4] += omp_get_wtime() - tpr0;
    free(big); free(nodepar); free(units); free(S->wk->fcnt); S->wk->fcnt = NULL;
    if (blas_prev > 1) BL(openblas_set_num_threads)(blas_prev);
    return S->fail;
}

/* ------------------------------------------------------------------------------------
 * 4.24: tree-parallel triangular solves, bitwise independent of the thread count.
 * Forward (multifrontal form): a node subtracts its children's contribution vectors from
 * its columns and adds the rest to its own, children in increasing order, solves its
 * diagonal block, and adds L21 x to its contribution vector (read by its parent only), so
 * concurrent subtrees never write the same entry. Backward is the gather form (a node
 * reads its ancestors' final values). Right-hand sides are held transposed (k x m).
 * ------------------------------------------------------------------------------------ */
static int g_tps = -1;
typedef struct SPool_ { double *pool; size_t cap, top; } SPool;
/* (the pools, the contribution vectors ext (extp[k]: vector on a pool) and the children left scnt: in the factor
 * object's work buffers, S->wk, ISSUES 526) */
static void sc_build_children(SChol *S) {
    const int ns = S->ns;
    int *cnt = sx(sizeof(int) * (ns + 2));
    for (int k = 0; k < ns; k++) if (S->spar[k] >= 0) cnt[S->spar[k] + 1]++;
    S->sch_ptr = sx(sizeof(int) * (ns + 1));
    for (int k = 0; k < ns; k++) S->sch_ptr[k + 1] = S->sch_ptr[k] + cnt[k + 1];
    S->sch_idx = sx(sizeof(int) * (S->sch_ptr[ns] + 1));
    int *f = sx(sizeof(int) * (ns + 1)); memcpy(f, S->sch_ptr, sizeof(int) * ns);
    for (int k = 0; k < ns; k++) if (S->spar[k] >= 0) S->sch_idx[f[S->spar[k]]++] = k;   /* ascending */
    free(f); free(cnt);
}
/* (8 December 2026, ISSUES 978) an allocation of the tree-parallel solve failed: inside a parallel region schol_oom records it
 * and returns; the solve's remaining nodes are then skipped (tps_isbad, one test a node) and schol_solve_tp_ raises it on its
 * own thread after the region. At level 0 schol_oom does not return (the return point or the end of the process, as before) */
static void tps_fail(const SChol *S) { fprintf(stderr, "brisk: out of memory\n"); schol_oom(); __atomic_store_n(&S->wk->tps_bad, 1, __ATOMIC_RELAXED); }
static inline int tps_isbad(const SChol *S) { return __atomic_load_n(&S->wk->tps_bad, __ATOMIC_RELAXED); }
static double *spool_alloc(SPool *p, size_t n) {
    if (p->top + n > p->cap) return NULL;
    double *r = p->pool + p->top; p->top += n; return r;
}
/* e[q] += sum_{c0 <= c < c1} L[q + c ld] x[c] for q < n, the terms in ascending c as by one column at a time, by four
 * columns per pass over e (the same operations on each entry, so the same bits as the column loop; e is read and
 * written a quarter as often) */
static inline void tps_lmv(double *restrict e, const double *L, size_t ld, const double *x, int c0, int c1, int n) {
    int c = c0;
    for (; c + 4 <= c1; c += 4) {
        const double *restrict l0 = L + (size_t)c * ld, *restrict l1 = l0 + ld, *restrict l2 = l1 + ld, *restrict l3 = l2 + ld;
        const double v0 = x[c], v1 = x[c + 1], v2 = x[c + 2], v3 = x[c + 3];
        for (int q = 0; q < n; q++) { double s = e[q]; s += l0[q] * v0; s += l1[q] * v1; s += l2[q] * v2; s += l3[q] * v3; e[q] = s; }
    }
    for (; c < c1; c++) { const double *restrict l0 = L + (size_t)c * ld; const double v0 = x[c]; for (int q = 0; q < n; q++) e[q] += l0[q] * v0; }
}
/* v[c - c0] = x[c] - sum_q L[q + c ld] t[q] for c0 <= c < c1 <= c0 + 4, each a chain over ascending q as by one column
 * at a time, the four chains in one pass (the same bits; a single chain waits on each subtraction) */
static inline void tps_ldots(double *v, const double *L, size_t ld, const double *x, const double *t, int c0, int c1, int n) {
    if (c1 - c0 == 4) {
        const double *restrict l0 = L + (size_t)c0 * ld, *restrict l1 = l0 + ld, *restrict l2 = l1 + ld, *restrict l3 = l2 + ld;
        double v0 = x[c0], v1 = x[c0 + 1], v2 = x[c0 + 2], v3 = x[c0 + 3];
        for (int q = 0; q < n; q++) { const double tq = t[q]; v0 -= l0[q] * tq; v1 -= l1[q] * tq; v2 -= l2[q] * tq; v3 -= l3[q] * tq; }
        v[0] = v0; v[1] = v1; v[2] = v2; v[3] = v3;
        return;
    }
    for (int c = c0; c < c1; c++) { const double *restrict l0 = L + (size_t)c * ld; double v0 = x[c]; for (int q = 0; q < n; q++) v0 -= l0[q] * t[q]; v[c - c0] = v0; }
}
/* a[c - c0] = sum_q L[q + c ld] t[q] for c0 <= c < c1 <= c0 + 4 and n < 32: tps_dot's short loop (a chain over
 * ascending q from 0) for the columns in one pass */
static inline void tps_dots(double *a, const double *L, size_t ld, const double *t, int c0, int c1, int n) {
    if (c1 - c0 == 4) {
        const double *restrict l0 = L + (size_t)c0 * ld, *restrict l1 = l0 + ld, *restrict l2 = l1 + ld, *restrict l3 = l2 + ld;
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int q = 0; q < n; q++) { const double tq = t[q]; s0 += l0[q] * tq; s1 += l1[q] * tq; s2 += l2[q] * tq; s3 += l3[q] * tq; }
        a[0] = s0; a[1] = s1; a[2] = s2; a[3] = s3;
        return;
    }
    for (int c = c0; c < c1; c++) { const double *restrict l0 = L + (size_t)c * ld; double s0 = 0; for (int q = 0; q < n; q++) s0 += l0[q] * t[q]; a[c - c0] = s0; }
}
/* forward step of node k on xt (k rhs, transposed); ext[k] receives its contribution */
/* the dot of a column's off-diagonal part with t in the backward solve (one function for the sequential and the
 * threaded node, so that both form it alike) */
static __attribute__((noinline)) double tps_dot(const double *a, const double *b, int n) {
    double s = 0;
    if (n >= 32) {
        #pragma omp simd reduction(+:s)
        for (int q = 0; q < n; q++) s += a[q] * b[q];
    } else for (int q = 0; q < n; q++) s += a[q] * b[q];
    return s;
}
/* 17 October 2026: the backward triangle of a wide supernode (w >= TPS_TB2) by fixed blocks of TPS_TB columns from the
 * right: for a block [c0, c1) the tails sum_{i >= c1} L_ic x_i of its columns first (independent: on the threads when
 * par), then the block's columns in turn, x_c = (x_c - a1_c - (tail_c + sum_{c < i < c1} L_ic x_i)) / L_cc. The
 * blocks are fixed, so is the arithmetic, at any thread count and in both branches of the solve (the
 * tree-parallel one calls it with par = 0). a1: the off-diagonal dots L21' t. */
#define TPS_TB 128
#define TPS_TB2 256
static inline int tps_tri_node(int w) {
    return w >= TPS_TB2;
}
static void tps_bwd_tri(const double *P, int nr, int w, double *xs, const double *a1, int par) {
    double tl[TPS_TB];
    for (int c1 = w; c1 > 0; c1 -= TPS_TB) {
        const int c0 = c1 - TPS_TB > 0 ? c1 - TPS_TB : 0;
        #pragma omp parallel for schedule(static) if (par)
        for (int c = c0; c < c1; c++) tl[c - c0] = tps_dot(P + (size_t)c * nr + c1, xs + c1, w - c1);
        for (int c = c1 - 1; c >= c0; c--) {
            const double *col = P + (size_t)c * nr;
            const double a2 = tl[c - c0] + tps_dot(col + c + 1, xs + c + 1, c1 - c - 1);
            xs[c] = (xs[c] - a1[c] - a2) / col[c];
        }
    }
}
static inline __attribute__((always_inline)) void tps_fwd_node_i(const SChol *S, int k, double *xt, const int nr_, SPool *pool, int *relind) {
    if (tps_isbad(S)) return;                          /* (8 December 2026: a node below may have no contribution) */
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    const int *rw = S->prow + S->prp[k];
    const double *P = S->pan + S->pbase[k];
    double *xs = xt + (size_t)j0 * nr_;
    double *e = NULL;
    if (rest > 0) {
        const size_t need = (size_t)rest * nr_;
        e = pool ? spool_alloc(pool, need) : NULL;
        S->wk->extp[k] = e != NULL;
        if (!e) { e = brisk_try_malloc(sizeof(double) * need); if (!e) { tps_fail(S); return; } }
        memset(e, 0, sizeof(double) * need);
        for (int q = w; q < nr; q++) relind[rw[q]] = q - w;
    }
    for (int u = S->sch_ptr[k]; u < S->sch_ptr[k + 1]; u++) {
        const int c = S->sch_idx[u];
        const int wc = S->ss[c + 1] - S->ss[c], rc = S->pnr[c] - wc;
        const int *rwc = S->prow + S->prp[c] + wc;
        const double *ec = S->wk->ext[c];
        for (int q = 0; q < rc; q++) {
            const int R = rwc[q];
            const double *eq = ec + (size_t)q * nr_;
            if (R < j0 + w) { double *d = xs + (size_t)(R - j0) * nr_; for (int r = 0; r < nr_; r++) d[r] -= eq[r]; }
            else { double *d = e + (size_t)relind[R] * nr_; for (int r = 0; r < nr_; r++) d[r] += eq[r]; }
        }
        if (!S->wk->extp[c]) free(S->wk->ext[c]);
        S->wk->ext[c] = NULL; S->wk->extp[c] = 0;
    }
    for (int c = 0; c < w; c++) {
        const double *col = P + (size_t)c * nr;
        double *xc = xs + (size_t)c * nr_;
        const double id = 1.0 / col[c];
        for (int r = 0; r < nr_; r++) xc[r] *= id;
        for (int i = c + 1; i < w; i++) { double *xi = xs + (size_t)i * nr_; const double l = col[i]; for (int r = 0; r < nr_; r++) xi[r] -= l * xc[r]; }
        if (rest > 0 && nr_ > 1) {
            const double *lo = col + w;
            for (int q = 0; q < rest; q++) { double *eq = e + (size_t)q * nr_; const double l = lo[q]; for (int r = 0; r < nr_; r++) eq[r] += l * xc[r]; }
        }
    }
    if (rest > 0 && nr_ == 1) tps_lmv(e, P + w, (size_t)nr, xs, 0, w, rest);   /* (after the triangle: e and xs apart) */
    S->wk->ext[k] = e;
}
static inline __attribute__((always_inline)) void tps_bwd_node_i(const SChol *S, int k, double *xt, const int nr_, double *t) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    const int *rw = S->prow + S->prp[k];
    const double *P = S->pan + S->pbase[k];
    double *xs = xt + (size_t)j0 * nr_;
    if (nr_ == 1) for (int q = 0; q < rest; q++) t[q] = xt[rw[w + q]];
    else for (int q = 0; q < rest; q++) { const double *src = xt + (size_t)rw[w + q] * nr_; double *dst = t + (size_t)q * nr_; for (int r = 0; r < nr_; r++) dst[r] = src[r]; }
    if (nr_ == 1 && tps_tri_node(w)) {                  /* (the arithmetic of tps_bwd_node_par, on this thread) */
        double *a1 = malloc(sizeof(double) * (size_t)w);
        for (int c = 0; c < w; c++) a1[c] = tps_dot(P + (size_t)c * nr + w, t, rest);
        tps_bwd_tri(P, nr, w, xs, a1, 0);
        free(a1);
        return;
    }
    if (nr_ == 1 && rest < 32) {                        /* tps_dot's short loop for four columns at once: four chains */
        for (int c1 = w; c1 > 0; c1 -= 4) {
            const int c0 = c1 - 4 > 0 ? c1 - 4 : 0;
            double a[4];
            tps_dots(a, P + w, (size_t)nr, t, c0, c1, rest);
            for (int c = c1 - 1; c >= c0; c--) {
                const double *col = P + (size_t)c * nr;
                double a2 = 0;
                if (w - c > 32) {
                    #pragma omp simd reduction(+:a2)
                    for (int i = c + 1; i < w; i++) a2 += col[i] * xs[i];
                } else for (int i = c + 1; i < w; i++) a2 += col[i] * xs[i];
                xs[c] = (xs[c] - a[c - c0] - a2) / col[c];
            }
        }
        return;
    }
    for (int c = w - 1; c >= 0; c--) {
        const double *col = P + (size_t)c * nr;
        double *xc = xs + (size_t)c * nr_;
        const double *lo = col + w;
        if (nr_ == 1) {
            double a1 = tps_dot(lo, t, rest), a2 = 0;
            if (w - c > 32) {
                #pragma omp simd reduction(+:a2)
                for (int i = c + 1; i < w; i++) a2 += col[i] * xs[i];
            } else for (int i = c + 1; i < w; i++) a2 += col[i] * xs[i];
            xc[0] = (xc[0] - a1 - a2) / col[c];
        } else {
            for (int q = 0; q < rest; q++) { const double l = lo[q]; const double *tq = t + (size_t)q * nr_; for (int r = 0; r < nr_; r++) xc[r] -= l * tq[r]; }
            for (int i = c + 1; i < w; i++) { const double l = col[i]; const double *xi = xs + (size_t)i * nr_; for (int r = 0; r < nr_; r++) xc[r] -= l * xi[r]; }
            const double id = 1.0 / col[c];
            for (int r = 0; r < nr_; r++) xc[r] *= id;
        }
    }
}
/* 17 October 2026: one right-hand side through a large supernode on the threads. When the tree has few supernodes
 * (schol_solve_tp's serial branch, ns < 64: the dense cliques of SOS relaxations, broyden25's 19 supernodes and 20
 * million factor entries), one thread streamed the whole factor. The off-diagonal part of a node (rest x w, the
 * larger part) is split by rows (forward: e = L21 x1) or by columns (backward: the dots L21' t) across the
 * threads; the diagonal triangle stays sequential. Every entry is formed by the same operations in the same order
 * as in tps_fwd_node_i / tps_bwd_node_i (e[q] adds lo[q] x_c over c ascending; the dots by tps_dot), so the
 * results are the same at any thread count and the same as the sequential code's. */
static int tps_par_node(const SChol *S, int k) {
    const int w = S->ss[k + 1] - S->ss[k], rest = S->pnr[k] - w;
    return tps_tri_node(w) || (rest >= 256 && (double)rest * w >= 65536.0);
}
static void tps_fwd_node_par(const SChol *S, int k, double *xt, int *relind) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    const int *rw = S->prow + S->prp[k];
    const double *P = S->pan + S->pbase[k];
    double *xs = xt + j0;
    double *e = brisk_try_calloc((size_t)rest ? (size_t)rest : 1, sizeof(double));
    if (!e) { tps_fail(S); return; }
    S->wk->extp[k] = 0;
    for (int q = w; q < nr; q++) relind[rw[q]] = q - w;
    for (int u = S->sch_ptr[k]; u < S->sch_ptr[k + 1]; u++) {
        const int c = S->sch_idx[u];
        const int wc = S->ss[c + 1] - S->ss[c], rc = S->pnr[c] - wc;
        const int *rwc = S->prow + S->prp[c] + wc;
        const double *ec = S->wk->ext[c];
        for (int q = 0; q < rc; q++) {
            const int R = rwc[q];
            if (R < j0 + w) xs[R - j0] -= ec[q]; else e[relind[R]] += ec[q];
        }
        if (!S->wk->extp[c]) free(S->wk->ext[c]);
        S->wk->ext[c] = NULL; S->wk->extp[c] = 0;
    }
    if (tps_tri_node(w)) {
        /* 17 October 2026: the triangle too, by blocks of TPS_TB columns: a block's own triangle in turn, then every
         * row below it (the triangle's and L21's, by chunks of 256 on the threads) takes the block's columns in
         * ascending order. Each entry receives its terms in the order of tps_fwd_node_i, so the results are its. */
        for (int c0 = 0; c0 < w; c0 += TPS_TB) {
            const int c1 = c0 + TPS_TB < w ? c0 + TPS_TB : w;
            for (int c = c0; c < c1; c++) {
                const double *col = P + (size_t)c * nr;
                xs[c] *= 1.0 / col[c];
                const double v = xs[c];
                for (int i = c + 1; i < c1; i++) xs[i] -= col[i] * v;
            }
            const int nb = nr - c1, nch = (nb + 255) / 256;
            #pragma omp parallel for schedule(static)
            for (int h = 0; h < nch; h++) {
                const int i0 = c1 + h * 256, i1 = i0 + 256 < nr ? i0 + 256 : nr;
                for (int c = c0; c < c1; c++) {
                    const double v = xs[c], *col = P + (size_t)c * nr;
                    const int ia = i0, ib = i1 < w ? i1 : w;     /* the triangle's rows */
                    for (int i = ia; i < ib; i++) xs[i] -= col[i] * v;
                }
                const int ja = i0 > w ? i0 : w;                 /* L21's rows */
                if (ja < i1) tps_lmv(e + (ja - w), P + ja, (size_t)nr, xs, c0, c1, i1 - ja);
            }
        }
        S->wk->ext[k] = e;
        return;
    }
    for (int c = 0; c < w; c++) {                       /* the triangle, as in tps_fwd_node_i */
        const double *col = P + (size_t)c * nr;
        xs[c] *= 1.0 / col[c];
        const double v = xs[c];
        for (int i = c + 1; i < w; i++) xs[i] -= col[i] * v;
    }
    const int nch = (rest + 255) / 256;
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < nch; h++) {                     /* e = L21 x1, rows by chunks; e[q] over c ascending */
        const int q0 = h * 256, q1 = q0 + 256 < rest ? q0 + 256 : rest;
        tps_lmv(e + q0, P + w + q0, (size_t)nr, xs, 0, w, q1 - q0);
    }
    S->wk->ext[k] = e;
}
static void tps_bwd_node_par(const SChol *S, int k, double *xt, double *t) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    const int *rw = S->prow + S->prp[k];
    const double *P = S->pan + S->pbase[k];
    double *xs = xt + j0;
    for (int q = 0; q < rest; q++) t[q] = xt[rw[w + q]];
    double *a1 = brisk_try_malloc(sizeof(double) * (size_t)w);
    if (!a1) { tps_fail(S); return; }
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < w; c++) a1[c] = tps_dot(P + (size_t)c * nr + w, t, rest);
    if (tps_tri_node(w)) { tps_bwd_tri(P, nr, w, xs, a1, 1); free(a1); return; }
    for (int c = w - 1; c >= 0; c--) {
        const double *col = P + (size_t)c * nr;
        double a2 = 0;
        if (w - c > 32) {
            #pragma omp simd reduction(+:a2)
            for (int i = c + 1; i < w; i++) a2 += col[i] * xs[i];
        } else for (int i = c + 1; i < w; i++) a2 += col[i] * xs[i];
        xs[c] = (xs[c] - a1[c] - a2) / col[c];
    }
    free(a1);
}
static int tps_ensure(const SChol *S, int nt, int nr_) {
    struct SWk *W = S->wk;
    if (W->nspool < nt) {
        for (int t = 0; t < W->nspool; t++) free(W->spool[t].pool);
        free(W->spool); W->spool = sx(sizeof(SPool) * nt); W->nspool = W->spool ? nt : 0;
    }
    if (W->next < S->ns) { free(W->ext); W->ext = sx(sizeof(double *) * (S->ns + 1)); free(W->scnt); W->scnt = sx(sizeof(int) * (S->ns + 1)); free(W->extp); W->extp = sx(S->ns + 1);
        W->next = W->ext && W->scnt && W->extp ? S->ns : 0; }     /* (8 December 2026: a failure inside a parallel region returns, schol_oom) */
    (void)nr_;
    return W->nspool >= nt && W->next >= S->ns;
}
/* unit: whole subtree of u, right-looking into x for rows inside the subtree (its columns
 * are the contiguous range [ss[sfd[u]], ss[u+1]) in postorder); rows outside go to the
 * unit's contribution vector, in node order */
static inline __attribute__((always_inline)) void tps_fwd_unit_i(const SChol *S, int u, double *xt, const int nr_) {
    int *relind = fscr_get(S)->relind;
    const int wu = S->ss[u + 1] - S->ss[u], ru = S->pnr[u] - wu, hi = S->ss[u + 1];
    const int *rwu = S->prow + S->prp[u] + wu;
    double *e = NULL;
    if (ru > 0) { e = calloc((size_t)ru * nr_, sizeof(double)); for (int q = 0; q < ru; q++) relind[rwu[q]] = q; }
    static __thread double *t = NULL; static __thread size_t tcap = 0;
    for (int k = S->sfd[u]; k <= u; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
        const int *rw = S->prow + S->prp[k];
        const double *P = S->pan + S->pbase[k];
        double *xs = xt + (size_t)j0 * nr_;
        if ((size_t)rest * nr_ > tcap) { free(t); t = NULL; tcap = 0; t = malloc(sizeof(double) * ((size_t)rest * nr_ + 64)); brisk_persist(t); tcap = (size_t)rest * nr_ + 64; if (!g_tps_tp) { g_tps_tp = &t; tls_register(); } }
        if (rest > 0) memset(t, 0, sizeof(double) * (size_t)rest * nr_);
        for (int c = 0; c < w; c++) {
            const double *col = P + (size_t)c * nr;
            double *xc = xs + (size_t)c * nr_;
            const double id = 1.0 / col[c];
            for (int r = 0; r < nr_; r++) xc[r] *= id;
            if (nr_ == 1) {
                const double v = xc[0];
                for (int i = c + 1; i < w; i++) xs[i] -= col[i] * v;
            } else {
                for (int i = c + 1; i < w; i++) { double *xi = xs + (size_t)i * nr_; const double l = col[i]; for (int r = 0; r < nr_; r++) xi[r] -= l * xc[r]; }
                const double *lo = col + w;
                for (int q = 0; q < rest; q++) { double *tq = t + (size_t)q * nr_; const double l = lo[q]; for (int r = 0; r < nr_; r++) tq[r] += l * xc[r]; }
            }
        }
        if (nr_ == 1 && rest > 0) tps_lmv(t, P + w, (size_t)nr, xs, 0, w, rest);
        for (int q = 0; q < rest; q++) {
            const int R = rw[w + q];
            const double *tq = t + (size_t)q * nr_;
            if (R < hi) { double *d = xt + (size_t)R * nr_; for (int r = 0; r < nr_; r++) d[r] -= tq[r]; }
            else { double *d = e + (size_t)relind[R] * nr_; for (int r = 0; r < nr_; r++) d[r] += tq[r]; }
        }
    }
    S->wk->ext[u] = e; S->wk->extp[u] = 0;
}
#define TPS_DISPATCH(call1, callk) do { switch (nr_) { case 1: call1(1); break; case 2: call1(2); break; case 3: call1(3); break; case 4: call1(4); break; default: callk; } } while (0)
static void tps_fwd_node(const SChol *S, int k, double *xt, int nr_, SPool *pool, int *relind) {
#define F1(K) tps_fwd_node_i(S, k, xt, K, pool, relind)
    TPS_DISPATCH(F1, tps_fwd_node_i(S, k, xt, nr_, pool, relind));
#undef F1
}
static void tps_bwd_node(const SChol *S, int k, double *xt, int nr_, double *t) {
#define F1(K) tps_bwd_node_i(S, k, xt, K, t)
    TPS_DISPATCH(F1, tps_bwd_node_i(S, k, xt, nr_, t));
#undef F1
}
static void tps_fwd_unit(const SChol *S, int u, double *xt, int nr_) {
#define F1(K) tps_fwd_unit_i(S, u, xt, K)
    TPS_DISPATCH(F1, tps_fwd_unit_i(S, u, xt, nr_));
#undef F1
}
static void tps_fwd_chain(const SChol *S, int k, double *xt, int nr_) {
    for (;;) {
        tps_fwd_node(S, k, xt, nr_, NULL, fscr_get(S)->relind);
        const int p = S->spar[k];
        if (p < 0) return;
        int left;
        #pragma omp flush
        #pragma omp atomic capture
        left = --S->wk->scnt[p];
        if (left != 0) return;
        #pragma omp flush
        k = p;
    }
}
static void tps_bwd_unit(const SChol *S, int u, double *xt, int nr_, double *t) {
    for (int k = u; k >= S->sfd[u]; k--) tps_bwd_node(S, k, xt, nr_, t);
}
/* 24 October 2026 (evening): the least work of a task of the threaded solve, in factor entries read per right-hand side.
 * A task costs about 2 us to schedule; the solve streams about 1.4 entries a nanosecond (snl1_150, SDP: 0.54 ms for the
 * 341,561 panel entries of both passes on one thread), so 16,384 entries (about 12 us) keep the scheduling near a sixth.
 * Below it the small subtrees under the large nodes were a task each: about 1,300 tasks a solve on snl1_150, 3.1 ms a
 * solve on four threads against 0.54 ms on one. Measured on six factors of 78,000 to 1.1 million entries (three runs,
 * the best): 16,384 the fastest or within 10 % of it on each, against 4,096 to 65,536 (snl1_150 0.075 s of solves on one
 * thread -> 0.055 s; case588_fr 0.229 -> 0.133 s; case1354_fr 0.958 -> 0.472 s). BRISK_TPSGRAIN: the grain. */
static double tps_grain(void) { static double g = -1; if (g < 0) { const char *e = getenv("BRISK_TPSGRAIN"); g = e ? atof(e) : 16384.0; } return g; }
#define TPS_GRAIN tps_grain()
/* the children at positions [p0, p1) of node k's list that are units (not big), in turn */
static void tps_bwd_kids(const SChol *S, int p0, int p1, double *xt, int nr_, const char *big, size_t tmax) {
    double *tt = brisk_try_malloc(sizeof(double) * tmax);
    if (!tt) { tps_fail(S); return; }
    for (int p = p0; p < p1; p++) { const int c = S->sch_idx[p]; if (!big[c]) tps_bwd_unit(S, c, xt, nr_, tt); }
    free(tt);
}
static void tps_bwd_task(const SChol *S, int k, double *xt, int nr_, const char *big, size_t tmax, const double *pw) {
    for (;;) {
        double *t = brisk_try_malloc(sizeof(double) * tmax);
        if (!t) { tps_fail(S); return; }
        tps_bwd_node(S, k, xt, nr_, t);
        free(t);
        int next = -1, p0 = -1;
        double bw = 0;
        for (int u = S->sch_ptr[k]; u < S->sch_ptr[k + 1]; u++) {
            int c = S->sch_idx[u];
            if (!big[c]) {                               /* the units among the children: in groups of TPS_GRAIN */
                if (p0 < 0) p0 = u;
                bw += (pw[c + 1] - pw[S->sfd[c]]) * nr_;
                if (bw >= TPS_GRAIN) {
                    const int a = p0, b = u + 1;
                    #pragma omp task firstprivate(a, b)
                    tps_bwd_kids(S, a, b, xt, nr_, big, tmax);
                    p0 = -1; bw = 0;
                }
            } else if (next < 0) next = c;
            else {
                #pragma omp task firstprivate(c)
                tps_bwd_task(S, c, xt, nr_, big, tmax, pw);
            }
        }
        if (p0 >= 0) {                                   /* the last group: here when no big child follows */
            const int a = p0, b = S->sch_ptr[k + 1];
            if (next < 0) tps_bwd_kids(S, a, b, xt, nr_, big, tmax);
            else {
                #pragma omp task firstprivate(a, b)
                tps_bwd_kids(S, a, b, xt, nr_, big, tmax);
            }
        }
        if (next < 0) return;
        k = next;
    }
}
/* the units ub[a..b) under big nodes, in turn: each one's update to its parent counted, the parent's chain run by the
 * task that completes its children */
static void tps_fwd_units(const SChol *S, const int *ub, int a, int b, double *xt, int nr_) {
    for (int i = a; i < b; i++) {
        const int u = ub[i];
        tps_fwd_unit(S, u, xt, nr_);
        const int p = S->spar[u];
        if (p >= 0) { int left;
            #pragma omp flush
            #pragma omp atomic capture
            left = --S->wk->scnt[p];
            #pragma omp flush
            if (left == 0) tps_fwd_chain(S, p, xt, nr_); }
    }
}
/* B: m x nr_ (column-major, original indexing), solved in place */
/* mid: (1 November 2026, the dense columns of lpsolve.c) called once between the forward and the backward half with the
 * permuted intermediate vector (nr_ = 1), which it may change: the Woodbury correction applied between the halves */
static void schol_solve_tp_(const SChol *S, double *B, int nr_, void (*mid)(void *, double *), void *mctx);
static void schol_solve_tp(const SChol *S, double *B, int nr_) { double t0 = omp_get_wtime(); schol_solve_tp_(S, B, nr_, NULL, NULL); g_tmv[1] += omp_get_wtime() - t0; g_nmv[1] += nr_; }
static void schol_solve_tp_(const SChol *S, double *B, int nr_, void (*mid)(void *, double *), void *mctx) {
    const int m = S->m, ns = S->ns;
    SChol *Sm = (SChol *)S;
    if (!Sm->sch_ptr) sc_build_children(Sm);
    int nt = 1;
#ifdef _OPENMP
    nt = omp_in_parallel() ? 1 : omp_get_max_threads();
#endif
    if (!fscr_ensure(S, nt, m) || !tps_ensure(S, nt, nr_)) return;              /* (8 December 2026: inside an enclosing parallel region an allocation failed, schol_oom) */
    __atomic_store_n(&S->wk->tps_bad, 0, __ATOMIC_RELAXED);
    const int pm_ = brisk_par_mark();
    double *xt = sxm(sizeof(double) * (size_t)m * nr_);
    if (!xt) return;
    for (int r = 0; r < nr_; r++) for (int i = 0; i < m; i++) xt[(size_t)i * nr_ + r] = B[(size_t)S->perm[i] + (size_t)r * m];
    size_t tmax = 1;
    for (int k = 0; k < ns; k++) { const size_t rr = (size_t)(S->pnr[k] - (S->ss[k + 1] - S->ss[k])) * nr_; if (rr > tmax) tmax = rr; }
    double totw = 0; for (int k = 0; k < ns; k++) if (S->spar[k] < 0) totw += S->ssub[k];
    /* the units are fixed (not by the thread count): they define the order of additions */
    const double cut = totw / 256.0;
    char *big = sx(ns + 1);
    if (!big) { free(xt); return; }
    for (int k = 0; k < ns; k++) { big[k] = S->ssub[k] >= cut; S->wk->scnt[k] = 0; }
    for (int k = 0; k < ns; k++) if (S->spar[k] >= 0 && big[S->spar[k]]) S->wk->scnt[S->spar[k]]++;
    static int tdbg = -1; if (tdbg < 0) tdbg = getenv("BRISK_TPSDBG") != NULL;
    double tt0 = tdbg ? omp_get_wtime() : 0, tt1 = 0, tt2 = 0;
    long ntk[4] = {0, 0, 0, 0};                         /* (BRISK_TPSDBG: units under big nodes, -, big nodes) */
    /* 24 October 2026 (evening): the threads only when the factor holds two tasks' work (2 TPS_GRAIN) per thread; below
     * it the parallel regions cost more than they share (acopf_case118, SDP with SOCP: 78,320 panel entries, 0.071 s of
     * solves on one thread, 0.083 s at the best grain on four; case240_pserc_fr, 171,033: 0.113 and 0.106 s).
     * BRISK_TPSMIN: the work per thread (entries; 0: always the threads). */
    /* 8 November 2026: no longer serial below 64 supernodes; the tree's parallelism (tps_par, below) and the work per thread
     * decide alone, as they do above. The subtrees' path gives the serial path's bits (the units fix the order of the
     * additions): a user's unsteady Navier-Stokes model the same X and y at 1 and 4 threads and with the old rule. On 52
     * SDP files with factors of fewer than 64 supernodes the same results, 76.3 -> 73.5 s (broyden25 21.7 -> 18.1 s; a
     * grid without the facial reduction: 301 solves 2.42 -> 1.77 s); 113 LPs and 24 SOCPs the same results and time.
     * BRISK_TPSNS=64: as before */
    static int tpsns = -1; if (tpsns < 0) { const char *e = getenv("BRISK_TPSNS"); tpsns = e ? atoi(e) : 2; }
    double pwt = 0;
    if (nt > 1 && ns >= tpsns) for (int k = 0; k < ns; k++) pwt += (double)S->pnr[k] * (S->ss[k + 1] - S->ss[k]);
    static double tpsmin = -1; if (tpsmin < 0) { const char *e = getenv("BRISK_TPSMIN"); tpsmin = e ? atof(e) : 2.0 * TPS_GRAIN; }
    /* (25 October 2026, the LP developer) the tree's parallelism for the solve: its entries over those of the longest
     * root-to-leaf path (a bound on the speedup of solving subtrees side by side). Below 1.5 the subtrees are solved in
     * order and only the large nodes use the threads inside them: the tasks cost more than the little they can overlap
     * (buildingenergy's dual form, LP: parallelism 1.40, 2,920 large nodes of 12,468; its 320 solves 5.4 s on four threads against 3.1 s in
     * order; dano3_3 1.06, qap15 1.10, dfl001 1.26, where dfl001's large root nodes keep their threads; rail01 4.3 and
     * irish-electricity 21.7 keep the subtrees on the threads). BRISK_TPSPAR=x: the threshold (0: always the threads) */
    if (S->tps_par <= 0) {
        double *c = sx(sizeof(double) * ((size_t)ns + 1)), *cm = sx(sizeof(double) * ((size_t)ns + 1)), tot = 0, crit = 0;
        if (!c || !cm) { free(c); free(cm); free(big); free(xt); return; }
        for (int k = 0; k < ns; k++) { const double w = S->ss[k + 1] - S->ss[k], e = w * S->pnr[k] - w * (w - 1) / 2; tot += e; c[k] = e + cm[k];
            if (S->spar[k] >= 0) { if (c[k] > cm[S->spar[k]]) cm[S->spar[k]] = c[k]; } else if (c[k] > crit) crit = c[k]; }
        Sm->tps_par = crit > 0 ? tot / crit : 1.0;
        free(c); free(cm);
    }
    static double tpspar = -1; if (tpspar < 0) { const char *e = getenv("BRISK_TPSPAR"); tpspar = e ? atof(e) : 1.5; }
    if (tdbg) { int nbig = 0; for (int k = 0; k < ns; k++) nbig += big[k]; static int once = 0; if (!once++) printf("   [tps: %d big nodes of %d; parallelism %.2f]\n", nbig, ns, S->tps_par); }
    if (nt <= 1 || ns < tpsns || pwt * nr_ < nt * tpsmin || S->tps_par < tpspar) {
        const int npar = nt > 1 && nr_ == 1;          /* (one right-hand side: the nodes' off-diagonal parts on the threads) */
        for (int k = 0; k < ns; k++) {
            if (!big[k] && (S->spar[k] < 0 || big[S->spar[k]])) tps_fwd_unit(S, k, xt, nr_);
            else if (big[k]) { if (npar && tps_par_node(S, k)) tps_fwd_node_par(S, k, xt, fscr_get(S)->relind); else tps_fwd_node(S, k, xt, nr_, NULL, fscr_get(S)->relind); }
        }
        if (S->sgn) for (int i = 0; i < m; i++) if (S->sgn[i] < 0) for (int r = 0; r < nr_; r++) xt[(size_t)i * nr_ + r] = -xt[(size_t)i * nr_ + r];
        if (mid) mid(mctx, xt);
        if (tdbg) tt1 = omp_get_wtime();
        double *t = sxm(sizeof(double) * tmax);
        if (t) for (int k = ns - 1; k >= 0; k--) { if (npar && tps_par_node(S, k)) tps_bwd_node_par(S, k, xt, t); else tps_bwd_node(S, k, xt, nr_, t); }
        free(t);
        if (tdbg) { tt2 = omp_get_wtime(); static int cnt = 0; if (cnt++ < 3) printf("   [tps serial: fwd %.1f ms bwd %.1f ms]\n", 1e3 * (tt1 - tt0), 1e3 * (tt2 - tt1)); }
        for (int k = 0; k < ns; k++) if (S->spar[k] < 0 && S->wk->ext[k]) { free(S->wk->ext[k]); S->wk->ext[k] = NULL; }
    } else {
        if (tdbg) { for (int k = 0; k < ns; k++) { if (!big[k] && S->spar[k] >= 0 && big[S->spar[k]]) ntk[0]++; if (big[k]) ntk[2]++; } }
        /* 24 October 2026: the independent trees below the cut (a root that is not big) go in batches of about the cut's
         * work, one task each, in both passes: a factor of 30,000 one-column supernodes, each its own tree (sep30000, SDP:
         * 30,000 blocks of order 2, a diagonal Schur complement), made 60,000 tasks per solve and 0.18 s of scheduling for
         * microseconds of arithmetic (38 solves, 6.8 s of a 9.4 s run). The trees share no update, so the arithmetic and
         * its order are those of one task per tree */
        /* (24 October, evening: the units under big nodes too, in groups of TPS_GRAIN factor entries in postorder) */
        double *pw = sxm(sizeof(double) * (ns + 1));
        int *ub = sxm(sizeof(int) * (ns + 1)), nub = 0, u0 = 0;
        if (!pw || !ub) { free(pw); free(ub); free(big); free(xt); return; }
        double uw = 0;
        pw[0] = 0; for (int k = 0; k < ns; k++) pw[k + 1] = pw[k] + (double)S->pnr[k] * (S->ss[k + 1] - S->ss[k]);
        #pragma omp parallel
        #pragma omp single
        {
            int b0 = -1; double bw = 0;
            for (int k = 0; k < ns; k++) {
                if (!big[k] && S->spar[k] < 0) {                       /* an independent tree: into the batch */
                    if (b0 < 0) b0 = k;
                    bw += S->ssub[k];
                    if (bw >= cut || k == ns - 1) {
                        const int lo = b0, hi = k;
                        #pragma omp task firstprivate(lo, hi)
                        for (int u = lo; u <= hi; u++) if (!big[u] && S->spar[u] < 0) tps_fwd_unit(S, u, xt, nr_);
                        b0 = -1; bw = 0;
                    }
                    continue;
                }
                if (!big[k] && big[S->spar[k]]) {                    /* a unit under a big node: into the group */
                    ub[nub++] = k;
                    uw += (pw[k + 1] - pw[S->sfd[k]]) * nr_;
                    if (uw >= TPS_GRAIN) {
                        const int a = u0, b = nub;
                        #pragma omp task firstprivate(a, b)
                        tps_fwd_units(S, ub, a, b, xt, nr_);
                        u0 = nub; uw = 0;
                    }
                } else if (big[k] && S->sfd[k] == k) {
                    int kk = k;
                    #pragma omp task firstprivate(kk)
                    tps_fwd_chain(S, kk, xt, nr_);
                }
            }
            if (b0 >= 0) {
                const int lo = b0, hi = ns - 1;
                #pragma omp task firstprivate(lo, hi)
                for (int u = lo; u <= hi; u++) if (!big[u] && S->spar[u] < 0) tps_fwd_unit(S, u, xt, nr_);
            }
            if (u0 < nub) {
                const int a = u0, b = nub;
                #pragma omp task firstprivate(a, b)
                tps_fwd_units(S, ub, a, b, xt, nr_);
            }
        }
        for (int k = 0; k < ns; k++) if (S->spar[k] < 0 && S->wk->ext[k]) { free(S->wk->ext[k]); S->wk->ext[k] = NULL; }
        if (brisk_par_failed(pm_)) { free(pw); free(ub); free(big); free(xt); schol_oom(); return; }    /* (8 December 2026, ISSUES 978: on this thread, after the region) */
        if (S->sgn) for (int i = 0; i < m; i++) if (S->sgn[i] < 0) for (int r = 0; r < nr_; r++) xt[(size_t)i * nr_ + r] = -xt[(size_t)i * nr_ + r];
        if (mid) mid(mctx, xt);
        if (tdbg) tt1 = omp_get_wtime();
        #pragma omp parallel
        #pragma omp single
        {
            int b0 = -1; double bw = 0;
            for (int k = 0; k < ns; k++) if (S->spar[k] < 0) {
                int kk = k;
                if (big[kk]) {
                    #pragma omp task firstprivate(kk)
                    tps_bwd_task(S, kk, xt, nr_, big, tmax, pw);
                } else {                                               /* an independent tree: into the batch */
                    if (b0 < 0) b0 = k;
                    bw += S->ssub[k];
                    if (bw >= cut) {
                        const int lo = b0, hi = k;
                        #pragma omp task firstprivate(lo, hi)
                        { double *tt = brisk_try_malloc(sizeof(double) * tmax); if (!tt) tps_fail(S); else for (int u = lo; u <= hi; u++) if (S->spar[u] < 0 && !big[u]) tps_bwd_unit(S, u, xt, nr_, tt); free(tt); }
                        b0 = -1; bw = 0;
                    }
                }
            }
            if (b0 >= 0) {
                const int lo = b0, hi = ns - 1;
                #pragma omp task firstprivate(lo, hi)
                { double *tt = brisk_try_malloc(sizeof(double) * tmax); if (!tt) tps_fail(S); else for (int u = lo; u <= hi; u++) if (S->spar[u] < 0 && !big[u]) tps_bwd_unit(S, u, xt, nr_, tt); free(tt); }
            }
        }
        free(pw); free(ub);
    }
    if (brisk_par_failed(pm_)) { free(big); free(xt); schol_oom(); return; }    /* (8 December 2026, ISSUES 978: on this thread, after the regions) */
    if (tdbg && !(nt <= 1 || ns < tpsns)) {
        tt2 = omp_get_wtime(); static int cnt = 0;
        if (cnt++ < 3) { size_t nz = 0; for (int k = 0; k < ns; k++) nz += (size_t)S->pnr[k] * (S->ss[k + 1] - S->ss[k]);
            int nroot = 0; for (int k = 0; k < ns; k++) nroot += S->spar[k] < 0;
            printf("   [tps parallel: fwd %.2f ms bwd %.2f ms; %d supernodes, %d roots, %ld big, %ld units under big nodes, panel entries %zu, rhs %d]\n",
                   1e3 * (tt1 - tt0), 1e3 * (tt2 - tt1), ns, nroot, ntk[2], ntk[0], nz, nr_); }
    }
    free(big);
    for (int r = 0; r < nr_; r++) for (int i = 0; i < m; i++) B[(size_t)S->perm[i] + (size_t)r * m] = xt[(size_t)i * nr_ + r];
    free(xt);
}

static size_t g_solve_blas = 0;     /* panels above this many entries use BLAS in the solve */
static _Thread_local int g_solve_nt = 0;     /* (the large supernodes' solve: the caller's thread count; 0: OpenMP's) */

/* (10 November 2026, the SOCP developer) the solve of one large supernode on the threads. When one supernode carries most of a
 * factor (the dense block that large second-order cones make in the SOCP solver's matrices: 98-99 % of the solve's work on robust
 * dose and trust region problems, where the solve by subtrees has nothing to divide), its triangular solve ran on one thread at the
 * memory's speed for one core (0.035-0.063 s an application, a quarter of the solve's time). Here the supernode's columns are taken
 * in blocks of SBIG_B; each block's triangle is solved in order, and its product with the rows below it is split into fixed chunks of
 * SBIG_R rows that the threads share. The forward step writes each row once per block; the backward step's sums over rows are
 * formed chunk by chunk and added in the chunks' order. The chunks do not depend on the thread count, so the bits are the same at
 * any count. z holds the supernode's nr entries: on entry its w own entries (and, backward, the rows below as x has them; forward,
 * zeros there); on exit, forward, the own entries solved and -L_rest x_own below. BRISK_SOLVEBIG=0: the earlier calls */
#define SBIG_B 256
#define SBIG_R 512
static int g_solve_big = -1;
static size_t g_solve_big_min = 0;
/* (17 November 2026, the SOCP developer) every supernode whose first block has two chunks of rows below it, not only the widest.
 * A solve with one right-hand side reads each entry of the factor once and runs at the memory's speed for one core whatever
 * the supernode's width (truss design, SOCP, 34,560 rows, the normal equations under nested dissection: 0.57-0.61 ns an entry
 * in the supernodes of 65 to 511 columns, which held half of the entries and took 2.2 s of the solves' 4.0 s, the same at 1, 2
 * and 4 threads; the tree has no subtrees to divide, three quarters of the entries in its 30 top supernodes). A chunk holds
 * about SBIG_B * SBIG_R entries of the block whatever the block's width (sbig_rows: SBIG_R rows for a full block, more for a
 * narrower one), so a region on the threads has the same work to share for narrow and wide blocks. The chunks depend on the
 * supernode's shape only. BRISK_SOLVEBIG=2: the rule of 10 November (512 columns and 2e6 entries) */
static inline int sbig_rows(int cb) { const int r = (SBIG_B * SBIG_R + cb - 1) / cb; return (r + SBIG_R - 1) / SBIG_R * SBIG_R; }
static int sbig_on(size_t w, size_t nr) {
    if (g_solve_big < 0) { const char *e = getenv("BRISK_SOLVEBIG"); g_solve_big = e ? atoi(e) : 1; const char *f = getenv("BRISK_SOLVEBIGMIN"); g_solve_big_min = f ? (size_t)atol(f) : (size_t)2000000; }
    if (g_solve_big <= 0 || g_solve_nt <= 0) return 0;     /* (only for a caller that passed its thread count: the other solvers' bits unchanged) */
    if (g_solve_big == 2) return w >= 2 * SBIG_B && w * nr >= g_solve_big_min;
    const size_t cb = w < SBIG_B ? w : SBIG_B;
    return w >= 16 && nr >= cb + 2 * (size_t)sbig_rows((int)cb);
}
static void sbig_fwd(const double *P, int nr, int w, double *z) {
    int nt = 1;
#ifdef _OPENMP
    nt = omp_in_parallel() ? 1 : (g_solve_nt > 0 ? g_solve_nt : omp_get_max_threads());
#endif
    if (getenv("BRISK_SOLVEBIGDBG")) { static int c_ = 0; if (c_++ < 3) fprintf(stderr, "[sbig: w %d nr %d threads %d]\n", w, nr, nt); }
    for (int c0 = 0; c0 < w; c0 += SBIG_B) {
        int cb = w - c0 < SBIG_B ? w - c0 : SBIG_B;
        BL(dtrsv_)("L", "N", "N", &cb, P + (size_t)c0 * nr + c0, &nr, z + c0, &IONE);
        const int r0 = c0 + cb, R = nr - r0;
        if (R <= 0) continue;
        const int rc = g_solve_big == 2 ? SBIG_R : sbig_rows(cb), nch = (R + rc - 1) / rc;
        const double mone = -1.0;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1 && nch > 1)
        for (int ch = 0; ch < nch; ch++) {
            const int a = r0 + ch * rc; int rr = nr - a < rc ? nr - a : rc;
            BL(dgemv_)("N", &rr, &cb, &mone, P + (size_t)c0 * nr + a, &nr, z + c0, &IONE, &DONE, z + a, &IONE);
        }
    }
}
static void sbig_bwd(const double *P, int nr, int w, double *z, double *part) {
    int nt = 1;
#ifdef _OPENMP
    nt = omp_in_parallel() ? 1 : (g_solve_nt > 0 ? g_solve_nt : omp_get_max_threads());
#endif
    const int last = (w - 1) / SBIG_B * SBIG_B;
    for (int c0 = last; c0 >= 0; c0 -= SBIG_B) {
        int cb = w - c0 < SBIG_B ? w - c0 : SBIG_B;
        const int r0 = c0 + cb, R = nr - r0;
        if (R > 0) {
            const int rc = g_solve_big == 2 ? SBIG_R : sbig_rows(cb), nch = (R + rc - 1) / rc;
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1 && nch > 1)
            for (int ch = 0; ch < nch; ch++) {
                const int a = r0 + ch * rc; int rr = nr - a < rc ? nr - a : rc;
                BL(dgemv_)("T", &rr, &cb, &DONE, P + (size_t)c0 * nr + a, &nr, z + a, &IONE, &DZERO, part + (size_t)ch * SBIG_B, &IONE);
            }
            for (int ch = 0; ch < nch; ch++) { const double *pp = part + (size_t)ch * SBIG_B; for (int c = 0; c < cb; c++) z[c0 + c] -= pp[c]; }
        }
        BL(dtrsv_)("L", "T", "N", &cb, P + (size_t)c0 * nr + c0, &nr, z + c0, &IONE);
    }
}
static _Thread_local double *g_sbig_z = NULL, *g_sbig_part = NULL; static _Thread_local size_t g_sbig_n = 0;
static int sbig_buf(const SChol *S, int nr) {     /* (per thread: z and the chunks' partial sums; kept between solves, sized up only) */
    (void)S;
    if ((size_t)nr <= g_sbig_n) return 1;
    free(g_sbig_z); free(g_sbig_part); g_sbig_z = g_sbig_part = NULL; g_sbig_n = 0;
    /* (8 December 2026, ISSUES 978: kept across solves, out of the registry of the solve's allocations, alloc.h) */
    g_sbig_z = (double *)brisk_try_malloc(sizeof(double) * (size_t)nr); brisk_persist(g_sbig_z);
    g_sbig_part = (double *)brisk_try_malloc(sizeof(double) * ((size_t)(nr / SBIG_R + 2) * SBIG_B)); brisk_persist(g_sbig_part);
    if (!g_sbig_z || !g_sbig_part) { free(g_sbig_z); free(g_sbig_part); g_sbig_z = g_sbig_part = NULL; g_sbig_n = 0; return 0; }
    g_sbig_n = (size_t)nr; return 1;
}
/* one supernode of a solve by the kernel above: 1 when done, 0 when the supernode is not one of its (or no memory) */
static int sbig_node_fwd(const SChol *S, int k, double *x) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    if (!sbig_on((size_t)w, (size_t)nr) || !sbig_buf(S, nr)) return 0;
    const int *rw = S->prow + S->prp[k]; double *xs = x + j0, *z = g_sbig_z;
    memcpy(z, xs, sizeof(double) * (size_t)w); memset(z + w, 0, sizeof(double) * (size_t)rest);
    sbig_fwd(S->pan + S->pbase[k], nr, w, z);
    memcpy(xs, z, sizeof(double) * (size_t)w);
    for (int q = 0; q < rest; q++) x[rw[w + q]] += z[w + q];
    return 1;
}
static int sbig_node_bwd(const SChol *S, int k, double *x) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    if (!sbig_on((size_t)w, (size_t)nr) || !sbig_buf(S, nr)) return 0;
    const int *rw = S->prow + S->prp[k]; double *xs = x + j0, *z = g_sbig_z;
    memcpy(z, xs, sizeof(double) * (size_t)w); for (int q = 0; q < rest; q++) z[w + q] = x[rw[w + q]];
    sbig_bwd(S->pan + S->pbase[k], nr, w, z, g_sbig_part);
    memcpy(xs, z, sizeof(double) * (size_t)w);
    return 1;
}
/* solve M x = b in place (original indexing) */
/* 1: single right-hand sides by the sequential supernode loops (the cone solver: 1.2 to 1.5 times faster on one thread) */
static _Thread_local int g_solve_seq = 0;   /* (per thread: set around a caller's own solve, ISSUES 454) */
void schol_set_solve_seq(int on) { g_solve_seq = on; }
/* (10 November 2026) the threads of the large supernodes' solve (sbig_*), set by a caller that keeps OpenMP's own count at one during
 * its solve (the SOCP solver: its thread count is passed to each parallel region); 0: OpenMP's count */
void schol_set_solve_nt(int nt) { g_solve_nt = nt; }
/* (1 November 2026) M x = b in place with mid(ctx, w) called on w = L^-1 P b between the halves (the factor's solve on the
 * threads, the same units and order as schol_solve); 0 when that solve is not used here (then nothing is done and the
 * caller makes its own sweeps) */
int schol_solve_mid(const SChol *S, double *b, void (*mid)(void *, double *), void *ctx) {
    if (!S->pan || S->sgn) return 0;
    if (g_tps < 0) g_tps = 1;
    if (!(g_tps && S->spar && !g_solve_seq)) return 0;
    double t0 = omp_get_wtime(); schol_solve_tp_(S, b, 1, mid, ctx); g_tmv[1] += omp_get_wtime() - t0; g_nmv[1] += 1;
    return 1;
}
void schol_solve(const SChol *S, double *b, double *work) {
    if (!S->pan) { static int w = 0; if (!w++) fprintf(stderr, "brisk: internal: sparse solve without a factor\n"); memset(b, 0, sizeof(double) * S->m); return; }
    if (g_tps < 0) g_tps = 1;
    if (g_tps && S->spar && !g_solve_seq) { schol_solve_tp(S, b, 1); return; }
    const int m = S->m;
    double *x = work;
    for (int i = 0; i < m; i++) x[i] = b[S->perm[i]];
    if (!g_solve_blas) { const char *e = getenv("BRISK_SOLVEBLAS"); g_solve_blas = e ? (size_t)atol(e) : 4096; }
    /* plain loops per supernode: the four BLAS calls per supernode (dtrsv, dgemv each
     * way) cost more in call overhead than in work on patterns with thousands of narrow
     * supernodes (15% of the run on the 1354-bus TSSOS model) */
    double *restrict t = S->acc;
    for (int k = 0; k < S->ns; k++) {                                /* forward */
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
        const int *rw = S->prow + S->prp[k];
        const double *restrict Pk = S->pan + S->pbase[k];
        double *restrict xs = x + j0;
        if (sbig_on((size_t)w, (size_t)nr) && sbig_buf(S, nr)) {
            double *z = g_sbig_z; memcpy(z, xs, sizeof(double) * (size_t)w); memset(z + w, 0, sizeof(double) * (size_t)rest);
            sbig_fwd(Pk, nr, w, z);
            memcpy(xs, z, sizeof(double) * (size_t)w);
            for (int q = 0; q < rest; q++) x[rw[w + q]] += z[w + q];
            continue;
        }
        if ((size_t)w * nr > g_solve_blas) {
            BL(dtrsv_)("L", "N", "N", &w, Pk, &nr, xs, &IONE);
            if (rest > 0) {
                BL(dgemv_)("N", &rest, &w, &DONE, Pk + w, &nr, xs, &IONE, &DZERO, t, &IONE);
                for (int q = 0; q < rest; q++) x[rw[w + q]] -= t[q];
            }
            continue;
        }
        if (w == 1) {                                                /* one column: scatter directly (no pass over t) */
            const double xc = xs[0] / Pk[0];
            xs[0] = xc;
            const double *restrict lo = Pk + 1; const int *restrict rwr = rw + 1;
            for (int q = 0; q < rest; q++) x[rwr[q]] -= lo[q] * xc;
            continue;
        }
        for (int q = 0; q < rest; q++) t[q] = 0;
        for (int c = 0; c < w; c++) {
            const double *restrict col = Pk + (size_t)c * nr;
            const double xc = xs[c] / col[c];
            xs[c] = xc;
            for (int r = c + 1; r < w; r++) xs[r] -= col[r] * xc;
        }
        tps_lmv(t, Pk + w, (size_t)nr, xs, 0, w, rest);
        for (int q = 0; q < rest; q++) x[rw[w + q]] -= t[q];
    }
    if (S->sgn) for (int i = 0; i < m; i++) if (S->sgn[i] < 0) x[i] = -x[i];
    for (int k = S->ns - 1; k >= 0; k--) {                           /* backward */
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
        const int *rw = S->prow + S->prp[k];
        const double *restrict Pk = S->pan + S->pbase[k];
        double *restrict xs = x + j0;
        if (w == 1 && (size_t)nr <= g_solve_blas) {                 /* one column: the dot directly */
            double v = xs[0];
            const double *restrict lo = Pk + 1; const int *restrict rwr = rw + 1;
            for (int q = 0; q < rest; q++) v -= lo[q] * x[rwr[q]];
            xs[0] = v / Pk[0];
            continue;
        }
        if (sbig_on((size_t)w, (size_t)nr) && sbig_buf(S, nr)) {
            double *z = g_sbig_z; memcpy(z, xs, sizeof(double) * (size_t)w); for (int q = 0; q < rest; q++) z[w + q] = x[rw[w + q]];
            sbig_bwd(Pk, nr, w, z, g_sbig_part);
            memcpy(xs, z, sizeof(double) * (size_t)w);
            continue;
        }
        for (int q = 0; q < rest; q++) t[q] = x[rw[w + q]];
        if ((size_t)w * nr > g_solve_blas) {
            double mone = -1.0;
            if (rest > 0) BL(dgemv_)("T", &rest, &w, &mone, Pk + w, &nr, t, &IONE, &DONE, xs, &IONE);
            BL(dtrsv_)("L", "T", "N", &w, Pk, &nr, xs, &IONE);
            continue;
        }
        for (int c1 = w; c1 > 0; c1 -= 4) {                        /* the dots with t by four columns: four chains */
            const int c0 = c1 - 4 > 0 ? c1 - 4 : 0;
            double v[4];
            tps_ldots(v, Pk + w, (size_t)nr, xs, t, c0, c1, rest);
            for (int c = c1 - 1; c >= c0; c--) {
                const double *restrict col = Pk + (size_t)c * nr;
                double vc = v[c - c0];
                for (int r = c + 1; r < w; r++) vc -= col[r] * xs[r];
                xs[c] = vc / col[c];
            }
        }
    }
    for (int i = 0; i < m; i++) b[S->perm[i]] = x[i];
}


/* (23 October 2026, the SOCP developer) the solve with one right-hand side by independent subtrees of the supernodal tree. A
 * supernode's forward step reads its own columns and writes the rows below it, its ancestors; the backward step reads them.
 * The tree is cut into SP_NTASK-odd subtrees (tasks: a supernode's subtree is the range [sfd, k] in postorder) and a top part
 * (their ancestors). Forward: the tasks in parallel, each node's update scattered into x for the rows of its own task and
 * into the task's buffer for the top's rows; the buffers summed into x in task order, then the top's nodes in order.
 * Backward: the top's nodes in reverse order, then the tasks in parallel. The cut depends only on the tree, the arithmetic of
 * each node is the sequential solve's, so the bits are the same at any thread count (not the sequential solve's: the top's
 * rows get their updates summed by tasks). */
#define SP_NTASK 64
typedef struct SPart { int ok, ntask, *tlo, *thi, *order, ntop, *top, ntc, *topidx; double *buf; int maxrest, nta; double *tacc;
    double *xm, *tm, *bm; size_t xmn, tmn, bmn; int mrest; int *tcp, *tci; double *acc; } SPart;      /* (tcp, tci: each task's top columns, ascending; acc: their sums) */      /* (xm, tm, bm: the work of schol_solve_block) */
void schol_part_free(SChol *S) {
    SPart *P = S->part; if (!P) return;
    free(P->tlo); free(P->thi); free(P->order); free(P->top); free(P->topidx); free(P->buf); free(P->tacc); free(P->xm); free(P->tm); free(P->bm); free(P->tcp); free(P->tci); free(P->acc); free(P); S->part = NULL;
}
typedef struct { double w; int a; } SpTaskW;
static int sp_taskw_cmp(const void *x_, const void *y_) { const SpTaskW *x = (const SpTaskW *)x_, *y = (const SpTaskW *)y_; return x->w > y->w ? -1 : x->w < y->w ? 1 : (x->a > y->a) - (x->a < y->a); }
static int cmp_int_asc(const void *a, const void *b);
static _Thread_local double g_part_topmax = 0;
void schol_set_part_topmax(double f) { g_part_topmax = f; }
static void sp_build(SChol *S) {
    SPart *P = (SPart *)calloc(1, sizeof(SPart)); S->part = P; if (!P) return;
    const int ns = S->ns, m = S->m;
    if (ns < 2 * SP_NTASK) return;
    if (!S->ul_ptr) sc_build_tree(S);
    double *w = (double *)malloc(sizeof(double) * (size_t)ns), *tw = (double *)malloc(sizeof(double) * (size_t)ns);
    int *cnt = (int *)calloc((size_t)ns, sizeof(int)), *head = (int *)malloc(sizeof(int) * (size_t)ns), *nxt = (int *)malloc(sizeof(int) * (size_t)ns), *stk = (int *)malloc(sizeof(int) * (size_t)ns);
    int *istask = (int *)malloc(sizeof(int) * (size_t)ns);
    unsigned char *istop = (unsigned char *)calloc((size_t)ns, 1);
    P->tlo = (int *)malloc(sizeof(int) * (size_t)ns); P->thi = (int *)malloc(sizeof(int) * (size_t)ns);
    double tot = 0; int post = 1;
    for (int k = 0; k < ns; k++) { const int wk = S->ss[k + 1] - S->ss[k]; w[k] = 2.0 * wk * (double)S->pnr[k] + 1.0; head[k] = -1; istask[k] = -1; }
    for (int k = 0; k < ns; k++) { cnt[k]++; if (S->spar[k] >= 0) { w[S->spar[k]] += w[k]; cnt[S->spar[k]] += cnt[k]; } }
    for (int k = 0; k < ns; k++) if (cnt[k] != k - S->sfd[k] + 1) post = 0;       /* (a subtree must be a range of postorder) */
    for (int k = ns - 1; k >= 0; k--) if (S->spar[k] >= 0) { nxt[k] = head[S->spar[k]]; head[S->spar[k]] = k; }
    int ns_ = 0; for (int k = 0; k < ns; k++) if (S->spar[k] < 0) { stk[ns_++] = k; tot += w[k]; }
    const double target = tot / SP_NTASK;
    int ntask = 0, ntop = 0; double wtop = 0;
    while (ns_ && post) {
        const int v = stk[--ns_];
        if (w[v] <= target) { P->tlo[ntask] = S->sfd[v]; P->thi[ntask] = v; tw[ntask] = w[v]; istask[v] = ntask++; continue; }
        istop[v] = 1; ntop++; double own = w[v];
        for (int c = head[v]; c >= 0; c = nxt[c]) { own -= w[c]; stk[ns_++] = c; }
        wtop += own;
    }
    if (post && ntask > 1) {        /* adjacent tasks merged (consecutive ranges of postorder, no top node between them) up to the target */
        long long *key = (long long *)malloc(sizeof(long long) * (size_t)ntask); int *ord = (int *)malloc(sizeof(int) * (size_t)ntask);
        for (int a = 0; a < ntask; a++) key[a] = ((long long)P->tlo[a] << 32) | (unsigned)a;
        qsort(key, (size_t)ntask, sizeof(long long), cmp_ll);
        for (int a = 0; a < ntask; a++) ord[a] = (int)(key[a] & 0xffffffffLL);
        free(key);
        int *lo2 = (int *)malloc(sizeof(int) * (size_t)ntask), *hi2 = (int *)malloc(sizeof(int) * (size_t)ntask); double *w2 = (double *)malloc(sizeof(double) * (size_t)ntask); int n2 = 0;
        for (int a = 0; a < ntask; a++) {
            const int t = ord[a];
            if (n2 > 0 && hi2[n2 - 1] + 1 == P->tlo[t] && w2[n2 - 1] + tw[t] <= target) { hi2[n2 - 1] = P->thi[t]; w2[n2 - 1] += tw[t]; }
            else { lo2[n2] = P->tlo[t]; hi2[n2] = P->thi[t]; w2[n2] = tw[t]; n2++; }
        }
        for (int a = 0; a < n2; a++) { P->tlo[a] = lo2[a]; P->thi[a] = hi2[a]; tw[a] = w2[a]; }
        ntask = n2; free(ord); free(lo2); free(hi2); free(w2);
    }
    /* (23 November 2026, the SOCP developer) the largest share of the work in the top: one half by default; the SOCP solver sets no
     * limit for its own factors (schol_set_part_topmax): METIS's orders put most of the work in the top (truss design, SOCP: 75 %),
     * whose large supernodes are solved on the threads anyway, and the subtrees' quarter then runs in parallel too (52 SOCPs and
     * mesh-like ones: 0.978, truss design's solves 3.3 -> 2.0 s; bench/socp_1123/threads/NOTES.md). BRISK_SPARTTOP=f: f for all */
    static double topenv = -2; if (topenv < -1) { const char *e_ = getenv("BRISK_SPARTTOP"); topenv = e_ ? atof(e_) : -1.0; }
    const double topmax = topenv >= 0 ? topenv : g_part_topmax > 0 ? g_part_topmax : 0.5;
    if (post && ntask >= 4 && wtop <= topmax * tot) {
        P->top = (int *)malloc(sizeof(int) * (size_t)(ntop + 1)); int t = 0;
        for (int k = 0; k < ns; k++) if (istop[k]) P->top[t++] = k;
        P->topidx = (int *)malloc(sizeof(int) * (size_t)m); for (int i = 0; i < m; i++) P->topidx[i] = -1;
        int ntc = 0; for (int a = 0; a < ntop; a++) { const int k = P->top[a]; for (int j = S->ss[k]; j < S->ss[k + 1]; j++) P->topidx[j] = ntc++; }
        int maxrest = 1; for (int k = 0; k < ns; k++) { const int r = S->pnr[k] - (S->ss[k + 1] - S->ss[k]); if (r > maxrest) maxrest = r; }
        P->order = (int *)malloc(sizeof(int) * (size_t)(ntask + 1));
        for (int a = 0; a < ntask; a++) P->order[a] = a;
        /* (16 November 2026, the SOCP developer) the tasks by decreasing work, equal ones in their order: a sort of n log n steps for many
         * tasks (the insertion sort is quadratic; the same line of the SOCP solver's column factorization took 23.5 s on a tree whose
         * top is one long chain, 272,580 subtrees). The same order as before. */
        int sorted_ = 0;
        if (ntask > 64) { SpTaskW *tq_ = (SpTaskW *)brisk_try_malloc(sizeof(SpTaskW) * (size_t)ntask);
            if (tq_) { sorted_ = 1; for (int a = 0; a < ntask; a++) { tq_[a].w = tw[a]; tq_[a].a = a; } qsort(tq_, (size_t)ntask, sizeof(SpTaskW), sp_taskw_cmp); for (int a = 0; a < ntask; a++) P->order[a] = tq_[a].a; free(tq_); } }
        if (!sorted_) for (int a = 1; a < ntask; a++) { const int v = P->order[a]; int b = a; while (b > 0 && tw[P->order[b - 1]] < tw[v]) { P->order[b] = P->order[b - 1]; b--; } P->order[b] = v; }
        P->ntask = ntask; P->ntop = ntop; P->ntc = ntc; P->maxrest = maxrest;
        P->buf = (double *)brisk_try_malloc(sizeof(double) * ((size_t)ntask * (ntc ? ntc : 1)));
        P->ok = P->buf != NULL && (double)ntask * ntc <= 5e7;
        /* (23 November 2026, the SOCP developer) each task's top columns: the rows of its supernodes that lie in the top, ascending. The
         * solve clears and sums only these: clearing and summing the whole buffer cost ntask x ntc a solve (socp_manysmall, SOCP: 1,038
         * tasks and 8,829 top columns, 27 ms a solve against 3 ms sequential). The sums still run in task order over each column,
         * the omitted terms being exact zeros: the same bits */
        if (P->ok) {
            int *mk = (int *)brisk_try_malloc(sizeof(int) * ((size_t)ntc + 1)); size_t tot_ = 0, cap_ = (size_t)ntask * 16 + 64;
            P->tcp = (int *)brisk_try_malloc(sizeof(int) * ((size_t)ntask + 1)); P->tci = (int *)brisk_try_malloc(sizeof(int) * cap_); P->acc = (double *)brisk_try_malloc(sizeof(double) * ((size_t)ntc + 1));
            if (!mk || !P->tcp || !P->tci || !P->acc) { free(mk); free(P->tcp); free(P->tci); free(P->acc); P->tcp = P->tci = NULL; P->acc = NULL; }
            else {
                for (int c = 0; c < ntc; c++) mk[c] = -1;
                P->tcp[0] = 0;
                for (int a = 0; a < ntask && P->tci; a++) {
                    const size_t st_ = tot_;
                    for (int k = P->tlo[a]; k <= P->thi[a]; k++) {
                        const int *rw = S->prow + S->prp[k]; const int nr = S->pnr[k];
                        for (int q = 0; q < nr; q++) { const int c = P->topidx[rw[q]]; if (c < 0 || mk[c] == a) continue; mk[c] = a;
                            if (tot_ == cap_) { cap_ *= 2; int *t_ = (int *)brisk_try_realloc(P->tci, sizeof(int) * cap_); if (!t_) { free(P->tci); P->tci = NULL; break; } P->tci = t_; }
                            P->tci[tot_++] = c; }
                        if (!P->tci) break;
                    }
                    if (!P->tci) break;
                    qsort(P->tci + st_, tot_ - st_, sizeof(int), cmp_int_asc);
                    P->tcp[a + 1] = (int)tot_;
                }
                if (!P->tci) { free(P->tcp); free(P->acc); P->tcp = NULL; P->acc = NULL; }
                free(mk);
            }
        }
    }
    if (getenv("BRISK_SPARTDBG")) fprintf(stderr, "[the solve by subtrees: %d tasks, %d top supernodes of %d (%d columns), the top's work %.1f %%, postorder %d, %s]\n", ntask, ntop, ns, P->ntc, 100.0 * wtop / fmax(tot, 1), post, P->ok ? "used" : "not used");
    free(w); free(tw); free(cnt); free(head); free(nxt); free(stk); free(istask); free(istop);
}
/* the forward step of supernode k (the sequential solve's arithmetic); the rows of the top go to tb when given */
static inline void sp_fwd(const SChol *S, int k, double *restrict x, double *restrict t, const int *topidx, double *tb) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    const int *rw = S->prow + S->prp[k];
    const double *restrict Pk = S->pan + S->pbase[k];
    double *restrict xs = x + j0;
#define SP_SCAT(r_, v_) do { const int r__ = (r_); if (tb && topidx[r__] >= 0) tb[topidx[r__]] += (v_); else x[r__] -= (v_); } while (0)
    if ((size_t)w * nr > g_solve_blas) {
        BL(dtrsv_)("L", "N", "N", &w, Pk, &nr, xs, &IONE);
        if (rest > 0) {
            BL(dgemv_)("N", &rest, &w, &DONE, Pk + w, &nr, xs, &IONE, &DZERO, t, &IONE);
            for (int q = 0; q < rest; q++) SP_SCAT(rw[w + q], t[q]);
        }
        return;
    }
    if (w == 1) {
        const double xc = xs[0] / Pk[0];
        xs[0] = xc;
        const double *restrict lo = Pk + 1; const int *restrict rwr = rw + 1;
        for (int q = 0; q < rest; q++) SP_SCAT(rwr[q], lo[q] * xc);
        return;
    }
    for (int q = 0; q < rest; q++) t[q] = 0;
    for (int c = 0; c < w; c++) {
        const double *restrict col = Pk + (size_t)c * nr;
        const double xc = xs[c] / col[c];
        xs[c] = xc;
        for (int r = c + 1; r < w; r++) xs[r] -= col[r] * xc;
    }
    tps_lmv(t, Pk + w, (size_t)nr, xs, 0, w, rest);
    for (int q = 0; q < rest; q++) SP_SCAT(rw[w + q], t[q]);
#undef SP_SCAT
}
static inline void sp_bwd(const SChol *S, int k, double *restrict x, double *restrict t) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    const int *rw = S->prow + S->prp[k];
    const double *restrict Pk = S->pan + S->pbase[k];
    double *restrict xs = x + j0;
    if (w == 1 && (size_t)nr <= g_solve_blas) {
        double v = xs[0];
        const double *restrict lo = Pk + 1; const int *restrict rwr = rw + 1;
        for (int q = 0; q < rest; q++) v -= lo[q] * x[rwr[q]];
        xs[0] = v / Pk[0];
        return;
    }
    for (int q = 0; q < rest; q++) t[q] = x[rw[w + q]];
    if ((size_t)w * nr > g_solve_blas) {
        double mone = -1.0;
        if (rest > 0) BL(dgemv_)("T", &rest, &w, &mone, Pk + w, &nr, t, &IONE, &DONE, xs, &IONE);
        BL(dtrsv_)("L", "T", "N", &w, Pk, &nr, xs, &IONE);
        return;
    }
    for (int c1 = w; c1 > 0; c1 -= 4) {
        const int c0 = c1 - 4 > 0 ? c1 - 4 : 0;
        double v[4];
        tps_ldots(v, Pk + w, (size_t)nr, xs, t, c0, c1, rest);
        for (int c = c1 - 1; c >= c0; c--) {
            const double *restrict col = Pk + (size_t)c * nr;
            double vc = v[c - c0];
            for (int r = c + 1; r < w; r++) vc -= col[r] * xs[r];
            xs[c] = vc / col[c];
        }
    }
}
/* returns 0 when the solve was done here, 1 when the caller is to use another (no cut, or no factor) */
int schol_solve_part(SChol *S, double *b, double *work, int nt) {
    if (!S->pan) return 1;
    if (!g_solve_blas) { const char *e = getenv("BRISK_SOLVEBLAS"); g_solve_blas = e ? (size_t)atol(e) : 4096; }
    if (!S->part) sp_build(S);
    SPart *P = S->part;
    if (!P || !P->ok) return 1;
    if (nt < 1) nt = 1;
    if (P->nta < nt) { free(P->tacc); P->tacc = (double *)brisk_try_malloc(sizeof(double) * (size_t)nt * (P->maxrest + 1)); P->nta = P->tacc ? nt : 0; if (!P->tacc) return 1; }
    const int m = S->m;
    double *x = work;
    for (int i = 0; i < m; i++) x[i] = b[S->perm[i]];
    const int ntc = P->ntc;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
    for (int a = 0; a < P->ntask; a++) {
        const int tk = P->order[a];
#ifdef _OPENMP
        const int me = omp_get_thread_num();
#else
        const int me = 0;
#endif
        double *tb = P->buf + (size_t)tk * ntc, *ta = P->tacc + (size_t)me * (P->maxrest + 1);
        if (P->tcp) for (int q = P->tcp[tk]; q < P->tcp[tk + 1]; q++) tb[P->tci[q]] = 0.0;
        else memset(tb, 0, sizeof(double) * (size_t)ntc);
        for (int k = P->tlo[tk]; k <= P->thi[tk]; k++) sp_fwd(S, k, x, ta, P->topidx, tb);
    }
    if (P->tcp) {       /* (the tasks' updates of each top column summed in task order, over the columns each task touches) */
        double *acc = P->acc; for (int c = 0; c < ntc; c++) acc[c] = 0.0;
        for (int tk = 0; tk < P->ntask; tk++) { const double *tb = P->buf + (size_t)tk * ntc; for (int q = P->tcp[tk]; q < P->tcp[tk + 1]; q++) acc[P->tci[q]] += tb[P->tci[q]]; }
        for (int a = 0; a < P->ntop; a++) { const int k = P->top[a]; for (int j = S->ss[k]; j < S->ss[k + 1]; j++) x[j] -= acc[P->topidx[j]]; }
    } else
    for (int a = 0; a < P->ntop; a++) {
        const int k = P->top[a];
        for (int j = S->ss[k]; j < S->ss[k + 1]; j++) {      /* (the tasks' updates of this column, in task order) */
            const int c = P->topidx[j]; double u = 0;
            for (int tk = 0; tk < P->ntask; tk++) u += P->buf[(size_t)tk * ntc + c];
            x[j] -= u;
        }
    }
    /* (17 November 2026, the SOCP developer) the top's supernodes on the threads inside them (sbig_*: the same bits at any thread
     * count), for a caller that passed its thread count (schol_set_solve_nt); they ran on one thread */
    for (int a = 0; a < P->ntop; a++) if (!sbig_node_fwd(S, P->top[a], x)) sp_fwd(S, P->top[a], x, P->tacc, NULL, NULL);
    if (S->sgn) for (int i = 0; i < m; i++) if (S->sgn[i] < 0) x[i] = -x[i];
    for (int a = P->ntop - 1; a >= 0; a--) if (!sbig_node_bwd(S, P->top[a], x)) sp_bwd(S, P->top[a], x, P->tacc);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
    for (int a = 0; a < P->ntask; a++) {
        const int tk = P->order[a];
#ifdef _OPENMP
        const int me = omp_get_thread_num();
#else
        const int me = 0;
#endif
        double *ta = P->tacc + (size_t)me * (P->maxrest + 1);
        for (int k = P->thi[tk]; k >= P->tlo[tk]; k--) sp_bwd(S, k, x, ta);
    }
    for (int i = 0; i < m; i++) b[S->perm[i]] = x[i];
    return 0;
}

/* (16 November 2026, the SOCP developer) nb right-hand sides through the factor together: schol_solve_block.
 * The work of several solves with one factor is arranged by what limits each part of the elimination tree:
 * - the subtrees of schol_solve_part's cut (many small supernodes: index loads and scattered updates) hold the right-hand sides
 *   interleaved (x[i nb + b]: entry i of right-hand side b), so that each supernode's entries and row indices are read once and
 *   applied to all of them by loops whose innermost index is b (contiguous, unrolled for nb = 2, 3, 4); the subtrees side by side
 *   on the threads, their updates of the top's rows summed in task order;
 * - the top of the tree (few large dense blocks: arithmetic) takes each right-hand side on its own thread, with the
 *   sequential solve's kernels on a contiguous vector. A factor without a cut (a dense one) is all top.
 * The operations and their order for a right-hand side depend on the tree and on nb only, never on the thread count.
 * B: m x nb, column-major, original ordering, solved in place. Returns 0 when done, 1 when not (no factor, no memory). */
static inline __attribute__((always_inline)) void spb_fwd_(const SChol *S, int k, double *restrict x, const int nb, double *restrict t, const int *topidx, double *tb) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    const int *rw = S->prow + S->prp[k];
    const double *restrict Pk = S->pan + S->pbase[k];
    double *restrict xs = x + (size_t)j0 * nb;
    if ((size_t)w * nr > g_solve_blas) {
        BL(dtrsm_)("R", "L", "T", "N", &nb, &w, &DONE, Pk, &nr, xs, &nb);
        if (rest > 0) BL(dgemm_)("N", "T", &nb, &rest, &w, &DONE, xs, &nb, Pk + w, &nr, &DZERO, t, &nb);
    } else if (w == 1) {
        const double d = Pk[0];
        for (int b = 0; b < nb; b++) xs[b] /= d;
        const double *restrict lo = Pk + 1; const int *restrict rwr = rw + 1;
        for (int q = 0; q < rest; q++) {
            const int r = rwr[q]; const double l = lo[q];
            if (tb && topidx[r] >= 0) { double *restrict o = tb + (size_t)topidx[r] * nb; for (int b = 0; b < nb; b++) o[b] += l * xs[b]; }
            else { double *restrict o = x + (size_t)r * nb; for (int b = 0; b < nb; b++) o[b] -= l * xs[b]; }
        }
        return;
    } else {
        for (int c = 0; c < w; c++) {
            const double *restrict col = Pk + (size_t)c * nr; double *restrict xc = xs + (size_t)c * nb;
            for (int b = 0; b < nb; b++) xc[b] /= col[c];
            for (int r = c + 1; r < w; r++) { const double l = col[r]; double *restrict xr = xs + (size_t)r * nb; for (int b = 0; b < nb; b++) xr[b] -= l * xc[b]; }
        }
        if (rest > 0) {
            memset(t, 0, sizeof(double) * (size_t)rest * nb);
            for (int c = 0; c < w; c++) {
                const double *restrict lo = Pk + (size_t)c * nr + w; const double *restrict xc = xs + (size_t)c * nb;
                for (int q = 0; q < rest; q++) { const double l = lo[q]; double *restrict tq = t + (size_t)q * nb; for (int b = 0; b < nb; b++) tq[b] += l * xc[b]; }
            }
        }
    }
    for (int q = 0; q < rest; q++) {
        const int r = rw[w + q]; const double *restrict tq = t + (size_t)q * nb;
        if (tb && topidx[r] >= 0) { double *restrict o = tb + (size_t)topidx[r] * nb; for (int b = 0; b < nb; b++) o[b] += tq[b]; }
        else { double *restrict o = x + (size_t)r * nb; for (int b = 0; b < nb; b++) o[b] -= tq[b]; }
    }
}
static inline __attribute__((always_inline)) void spb_bwd_(const SChol *S, int k, double *restrict x, const int nb, double *restrict t) {
    const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
    const int *rw = S->prow + S->prp[k];
    const double *restrict Pk = S->pan + S->pbase[k];
    double *restrict xs = x + (size_t)j0 * nb;
    if (w == 1 && (size_t)nr <= g_solve_blas) {
        const double *restrict lo = Pk + 1; const int *restrict rwr = rw + 1;
        double v[8]; for (int b = 0; b < nb; b++) v[b] = xs[b];
        for (int q = 0; q < rest; q++) { const double l = lo[q]; const double *restrict xr = x + (size_t)rwr[q] * nb; for (int b = 0; b < nb; b++) v[b] -= l * xr[b]; }
        const double d = Pk[0];
        for (int b = 0; b < nb; b++) xs[b] = v[b] / d;
        return;
    }
    for (int q = 0; q < rest; q++) { const double *restrict xr = x + (size_t)rw[w + q] * nb; double *restrict tq = t + (size_t)q * nb; for (int b = 0; b < nb; b++) tq[b] = xr[b]; }
    if ((size_t)w * nr > g_solve_blas) {
        const double mone = -1.0;
        if (rest > 0) BL(dgemm_)("N", "N", &nb, &w, &rest, &mone, t, &nb, Pk + w, &nr, &DONE, xs, &nb);
        BL(dtrsm_)("R", "L", "N", "N", &nb, &w, &DONE, Pk, &nr, xs, &nb);
        return;
    }
    for (int c = w - 1; c >= 0; c--) {
        const double *restrict col = Pk + (size_t)c * nr; double *restrict xc = xs + (size_t)c * nb;
        const double *restrict lo = col + w;
        double v[8]; for (int b = 0; b < nb; b++) v[b] = xc[b];
        for (int q = 0; q < rest; q++) { const double l = lo[q]; const double *restrict tq = t + (size_t)q * nb; for (int b = 0; b < nb; b++) v[b] -= l * tq[b]; }
        for (int r = c + 1; r < w; r++) { const double l = col[r]; const double *restrict xr = xs + (size_t)r * nb; for (int b = 0; b < nb; b++) v[b] -= l * xr[b]; }
        for (int b = 0; b < nb; b++) xc[b] = v[b] / col[c];
    }
}
/* the supernodes lo..hi forward, hi..lo backward, with the loops over the right-hand sides unrolled for the usual counts */
static void spb_fwd_range(const SChol *S, int lo, int hi, double *x, int nb, double *t, const int *topidx, double *tb) {
    switch (nb) {
    case 2: for (int k = lo; k <= hi; k++) spb_fwd_(S, k, x, 2, t, topidx, tb); break;
    case 3: for (int k = lo; k <= hi; k++) spb_fwd_(S, k, x, 3, t, topidx, tb); break;
    case 4: for (int k = lo; k <= hi; k++) spb_fwd_(S, k, x, 4, t, topidx, tb); break;
    default: for (int k = lo; k <= hi; k++) spb_fwd_(S, k, x, nb, t, topidx, tb);
    }
}
static void spb_bwd_range(const SChol *S, int lo, int hi, double *x, int nb, double *t) {
    switch (nb) {
    case 2: for (int k = hi; k >= lo; k--) spb_bwd_(S, k, x, 2, t); break;
    case 3: for (int k = hi; k >= lo; k--) spb_bwd_(S, k, x, 3, t); break;
    case 4: for (int k = hi; k >= lo; k--) spb_bwd_(S, k, x, 4, t); break;
    default: for (int k = hi; k >= lo; k--) spb_bwd_(S, k, x, nb, t);
    }
}
/* (24 November 2026, the SOCP developer) the solve with a factor that is diagonal (every supernode one column of one entry: the
 * normal equations of a problem whose rows meet only through columns kept apart, such as a factor model's risk cone in the dual
 * form), for nb right-hand sides B0 (stride ld) into B: each entry divided by its pivot, its sign applied, divided again, as the
 * general solve does it, entry by entry on nt threads (the same bits at any count and as the general solve). Entries of a column
 * beyond the factor's order are copied. Returns 1 when the factor is not diagonal (nothing done). */
int schol_solve_diag_cols(const SChol *S, const double *B0, double *B, int nb, size_t ld, int nt) {
    if (!S || !S->pan || S->ns != S->m || nb < 1 || ld < (size_t)S->m) return 1;
    const int m = S->m;
    for (int k = 0; k < m; k++) if (S->ss[k] != k || S->pnr[k] != 1) return 1;
    if (nt < 1) nt = 1;
#ifdef _OPENMP
    if (omp_in_parallel()) nt = 1;
#endif
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (int i = 0; i < m; i++) {
        const size_t o = (size_t)S->perm[i]; const double d = S->pan[S->pbase[i]]; const int neg = S->sgn && S->sgn[i] < 0;
        for (int b = 0; b < nb; b++) { double v = B0[o + (size_t)b * ld] / d; if (neg) v = -v; B[o + (size_t)b * ld] = v / d; }
    }
    if (ld > (size_t)m) for (int b = 0; b < nb; b++) memcpy(B + (size_t)b * ld + m, B0 + (size_t)b * ld + m, sizeof(double) * (ld - (size_t)m));
    return 0;
}
int schol_solve_block(SChol *S, double *B, int nb, int nt) {
    if (!S->pan || nb < 1 || nb > 8) return 1;
    if (!g_solve_blas) { const char *e = getenv("BRISK_SOLVEBLAS"); g_solve_blas = e ? (size_t)atol(e) : 4096; }
    if (!S->part) sp_build(S);
    SPart *P = S->part;
    if (!P) return 1;
    if (nt < 1) nt = 1;
#ifdef _OPENMP
    if (omp_in_parallel()) nt = 1;
#endif
    const int m = S->m, ns = S->ns, cut = P->ok, ntc = P->ntc, ntb = nt < nb ? nt : nb;
    if (!P->mrest) { int mr = 1; for (int k = 0; k < ns; k++) { const int r = S->pnr[k] - (S->ss[k + 1] - S->ss[k]); if (r > mr) mr = r; } P->mrest = mr; }
    const size_t tsz = ((size_t)P->mrest + 1) * nb;
    { const size_t nx = 2 * (size_t)m * nb + 8, ntm = ((size_t)nt + nb) * tsz + 8, nbm = cut ? (size_t)P->ntask * (ntc ? ntc : 1) * nb + 8 : 0;
      if (P->xmn < nx) { free(P->xm); P->xm = (double *)brisk_try_malloc(sizeof(double) * nx); P->xmn = P->xm ? nx : 0; }
      if (P->tmn < ntm) { free(P->tm); P->tm = (double *)brisk_try_malloc(sizeof(double) * ntm); P->tmn = P->tm ? ntm : 0; }
      if (P->bmn < nbm) { free(P->bm); P->bm = (double *)brisk_try_malloc(sizeof(double) * nbm); P->bmn = P->bm ? nbm : 0; }
      if (!P->xm || !P->tm || (cut && !P->bm)) return 1; }
    double *x = P->xm, *xb = P->xm + (size_t)m * nb;      /* (x: interleaved; xb: one contiguous vector for each right-hand side, the top's rows) */
    if (!cut) {      /* (no cut: each right-hand side by the sequential solve's kernels, on its own thread) */
        #pragma omp parallel for schedule(static, 1) num_threads(ntb) if (ntb > 1)
        for (int b = 0; b < nb; b++) {
            double *restrict xv = xb + (size_t)b * m, *restrict t = P->tm + (size_t)b * tsz, *restrict Bb = B + (size_t)b * m;
            for (int i = 0; i < m; i++) xv[i] = Bb[S->perm[i]];
            for (int k = 0; k < ns; k++) sp_fwd(S, k, xv, t, NULL, NULL);
            if (S->sgn) for (int i = 0; i < m; i++) if (S->sgn[i] < 0) xv[i] = -xv[i];
            for (int k = ns - 1; k >= 0; k--) sp_bwd(S, k, xv, t);
            for (int i = 0; i < m; i++) Bb[S->perm[i]] = xv[i];
        }
        return 0;
    }
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1 && m >= 65536)
    for (int i = 0; i < m; i++) { const size_t o = (size_t)S->perm[i]; double *xi = x + (size_t)i * nb; for (int b = 0; b < nb; b++) xi[b] = B[o + (size_t)b * m]; }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
    for (int a = 0; a < P->ntask; a++) {
        const int tk = P->order[a];
#ifdef _OPENMP
        const int me = omp_get_thread_num();
#else
        const int me = 0;
#endif
        double *tb = P->bm + (size_t)tk * ntc * nb, *ta = P->tm + (size_t)(nb + me) * tsz;
        memset(tb, 0, sizeof(double) * (size_t)ntc * nb);
        spb_fwd_range(S, P->tlo[tk], P->thi[tk], x, nb, ta, P->topidx, tb);
    }
    /* the top: each right-hand side's rows gathered (the tasks' updates summed in task order), solved forward and backward by one
     * thread, and put back */
    #pragma omp parallel for schedule(static, 1) num_threads(ntb) if (ntb > 1)
    for (int b = 0; b < nb; b++) {
        double *restrict xv = xb + (size_t)b * m, *restrict t = P->tm + (size_t)b * tsz;
        for (int a = 0; a < P->ntop; a++) {
            const int k = P->top[a];
            for (int j = S->ss[k]; j < S->ss[k + 1]; j++) {
                const int c = P->topidx[j]; double u = 0;
                for (int tk = 0; tk < P->ntask; tk++) u += P->bm[((size_t)tk * ntc + c) * nb + b];
                xv[j] = x[(size_t)j * nb + b] - u;
            }
        }
        for (int a = 0; a < P->ntop; a++) sp_fwd(S, P->top[a], xv, t, NULL, NULL);
        if (S->sgn) for (int a = 0; a < P->ntop; a++) { const int k = P->top[a]; for (int j = S->ss[k]; j < S->ss[k + 1]; j++) if (S->sgn[j] < 0) xv[j] = -xv[j]; }
        for (int a = P->ntop - 1; a >= 0; a--) sp_bwd(S, P->top[a], xv, t);
        for (int a = 0; a < P->ntop; a++) { const int k = P->top[a]; for (int j = S->ss[k]; j < S->ss[k + 1]; j++) x[(size_t)j * nb + b] = xv[j]; }
    }
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
    for (int a = 0; a < P->ntask; a++) {
        const int tk = P->order[a];
#ifdef _OPENMP
        const int me = omp_get_thread_num();
#else
        const int me = 0;
#endif
        double *ta = P->tm + (size_t)(nb + me) * tsz;
        if (S->sgn) for (int k = P->tlo[tk]; k <= P->thi[tk]; k++) for (int j = S->ss[k]; j < S->ss[k + 1]; j++) if (S->sgn[j] < 0) { double *xj = x + (size_t)j * nb; for (int b = 0; b < nb; b++) xj[b] = -xj[b]; }
        spb_bwd_range(S, P->tlo[tk], P->thi[tk], x, nb, ta);
    }
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1 && m >= 65536)
    for (int i = 0; i < m; i++) { const size_t o = (size_t)S->perm[i]; const double *xi = x + (size_t)i * nb; for (int b = 0; b < nb; b++) B[o + (size_t)b * m] = xi[b]; }
    return 0;
}


/* 5.12: M Y = B for many right-hand sides held as rows: T is nrow x m (column-major, leading
 * dimension ldt) and its column i is row i of B (original indexing); on return column i of T
 * is row i of Y. The rows of T go in fixed chunks of SR_CB through a permuted copy that stays
 * in the core's cache, and every operation is an axpy over the SR_CB entries of a chunk, so
 * the result does not depend on the thread count or the chunking. The factor is read entry by
 * entry (the panels of a graph pattern are narrow: a BLAS call per supernode costs more than
 * its work). For Z^{-1} times a dense matrix on a sparse Z: 4 nnz(L) nrow flops against the
 * 2 m^2 nrow of a product with a dense Z^{-1}. */
#define SR_CB 64
/* one chunk of CB lanes (CB a constant after inlining: the lane loops stay in registers) */
/* (SR_MAXT, the chunks per thread sr_buf and sr_cap: in the factor object's work buffers, S->wk, ISSUES 526) */
static int g_sr_wb = 0;      /* supernodes at least this wide go through BLAS (dtrsm, dgemm on the chunk) */
/* a > 0 (the inverse): entries below a are zero on entry and not wanted on exit, so the work
 * starts at a's supernode, inside it at column a; mk != NULL: the forward visits only the
 * supernodes marked stamp (the ancestors of the chunk's indices: L^{-1} e_j lives on the
 * path from j to the root) */
/* kt < kt2: the supernodes kt..kt2-1 (the top, solved in panels: sr_top) are skipped; dir: 1
 * the forward solve only, 2 the backward only, 3 both */
static inline __attribute__((always_inline)) void sr_chunk(const SChol *S, double *restrict Wc, double *restrict A, const int CB,
                                                           const int a, const int *mk, const int stamp, const int kt, const int kt2, const int dir) {
    const int k0 = a ? S->snof[a] : 0, ns = S->ns;
    const double one = 1.0, zero = 0.0, mone = -1.0;
    if (dir & 1)
    for (int k = k0; k < ns; k++) {                             /* forward: L x = b */
        if (k == kt) { k = kt2 - 1; continue; }
        if (mk && mk[k] != stamp) continue;
        const int c0 = k == k0 ? a - S->ss[k] : 0;
        const int j0 = S->ss[k] + c0, w = S->ss[k + 1] - j0, nr = S->pnr[k] - c0;
        const int *rw = S->prow + S->prp[k] + c0;
        const double *Pk = S->pan + S->pbase[k] + c0 + (size_t)c0 * S->pnr[k];
        const int ld = S->pnr[k];
        double *restrict X0 = Wc + (size_t)j0 * CB;
        if (w >= g_sr_wb) {
            /* the chunk's columns of the supernode as a CB x w matrix X (ld CB): X <- X L11^{-T}, U = X L21' */
            const int rest = nr - w;
            BL(dtrsm_)("R", "L", "T", "N", &CB, &w, &one, Pk, &ld, X0, &CB);
            if (rest > 0) {
                BL(dgemm_)("N", "T", &CB, &rest, &w, &one, X0, &CB, Pk + w, &ld, &zero, A, &CB);
                for (int q = 0; q < rest; q++) {
                    double *restrict xt = Wc + (size_t)rw[w + q] * CB;
                    const double *restrict u = A + (size_t)q * CB;
                    for (int r = 0; r < CB; r++) xt[r] -= u[r];
                }
            }
            continue;
        }
        for (int cc = 0; cc < w; cc++) {                        /* the diagonal block */
            const double *col = Pk + (size_t)cc * ld;
            double *restrict xc = X0 + (size_t)cc * CB;
            const double d = col[cc];
            for (int r = 0; r < CB; r++) xc[r] /= d;
            for (int q = cc + 1; q < w; q++) {
                double *restrict xt = X0 + (size_t)q * CB;
                const double l = col[q];
                for (int r = 0; r < CB; r++) xt[r] -= l * xc[r];
            }
        }
        if (w == 1)                                             /* (most of a sparse forest) */
            for (int q = 1; q < nr; q++) {
                double *restrict xt = Wc + (size_t)rw[q] * CB;
                const double l = Pk[q];
                for (int r = 0; r < CB; r++) xt[r] -= l * X0[r];
            }
        else
        for (int q = w; q < nr; q++) {                          /* each row below: all w columns at once */
            double *restrict xt = Wc + (size_t)rw[q] * CB;
            double s[CB];
            for (int r = 0; r < CB; r++) s[r] = xt[r];
            for (int cc = 0; cc < w; cc++) {
                const double l = Pk[q + (size_t)cc * ld];
                const double *restrict xc = X0 + (size_t)cc * CB;
                for (int r = 0; r < CB; r++) s[r] -= l * xc[r];
            }
            for (int r = 0; r < CB; r++) xt[r] = s[r];
        }
    }
    if (dir & 2)
    for (int k = ns - 1; k >= k0; k--) {                        /* backward: L' y = x */
        if (k == kt2 - 1 && kt < kt2) { k = kt; continue; }
        const int c0 = k == k0 ? a - S->ss[k] : 0;              /* columns >= c0 need only columns >= c0 */
        const int j0 = S->ss[k] + c0, w = S->ss[k + 1] - j0, nr = S->pnr[k] - c0;
        const int *rw = S->prow + S->prp[k] + c0;
        const double *Pk = S->pan + S->pbase[k] + c0 + (size_t)c0 * S->pnr[k];
        const int ld = S->pnr[k];
        double *restrict X0 = Wc + (size_t)j0 * CB;
        if (w >= g_sr_wb) {                                     /* X <- (X - G L21) L11^{-1}, G = rows below */
            const int rest = nr - w;
            if (rest > 0) {
                for (int q = 0; q < rest; q++) memcpy(A + (size_t)q * CB, Wc + (size_t)rw[w + q] * CB, sizeof(double) * CB);
                BL(dgemm_)("N", "N", &CB, &w, &rest, &mone, A, &CB, Pk + w, &ld, &one, X0, &CB);
            }
            BL(dtrsm_)("R", "L", "N", "N", &CB, &w, &one, Pk, &ld, X0, &CB);
            continue;
        }
        if (w == 1) {                                           /* (most of a sparse forest; the same operations) */
            for (int q = 1; q < nr; q++) {
                const double *restrict xt = Wc + (size_t)rw[q] * CB;
                const double l = Pk[q];
                for (int r = 0; r < CB; r++) X0[r] -= l * xt[r];
            }
            const double d = Pk[0];
            for (int r = 0; r < CB; r++) X0[r] /= d;
            continue;
        }
        for (size_t i = 0; i < (size_t)w * CB; i++) A[i] = X0[i];
        for (int q = w; q < nr; q++) {                          /* each row below read once for all w columns */
            const double *restrict xt = Wc + (size_t)rw[q] * CB;
            for (int cc = 0; cc < w; cc++) {
                const double l = Pk[q + (size_t)cc * ld];
                double *restrict ac = A + (size_t)cc * CB;
                for (int r = 0; r < CB; r++) ac[r] -= l * xt[r];
            }
        }
        for (int cc = w - 1; cc >= 0; cc--) {
            const double *col = Pk + (size_t)cc * ld;
            double *restrict ac = A + (size_t)cc * CB;
            for (int q = cc + 1; q < w; q++) {
                const double l = col[q];
                const double *restrict xq = X0 + (size_t)q * CB;
                for (int r = 0; r < CB; r++) ac[r] -= l * xq[r];
            }
            const double d = col[cc];
            double *restrict xc = X0 + (size_t)cc * CB;
            for (int r = 0; r < CB; r++) xc[r] = ac[r] / d;
        }
    }
}
static void sr_chunk64(const SChol *S, double *Wc, double *A, int kt, int kt2, int dir) { sr_chunk(S, Wc, A, 64, 0, NULL, 0, kt, kt2, dir); }
static void sr_chunk32(const SChol *S, double *Wc, double *A, int kt, int kt2, int dir) { sr_chunk(S, Wc, A, 32, 0, NULL, 0, kt, kt2, dir); }
static void sr_chunk16(const SChol *S, double *Wc, double *A, int kt, int kt2, int dir) { sr_chunk(S, Wc, A, 16, 0, NULL, 0, kt, kt2, dir); }
#define SR_CHUNK(S_, Wc_, A_, kt_, kt2_, dir_) do { if (CB == 64) sr_chunk64(S_, Wc_, A_, kt_, kt2_, dir_); else if (CB == 32) sr_chunk32(S_, Wc_, A_, kt_, kt2_, dir_); \
                                                    else sr_chunk16(S_, Wc_, A_, kt_, kt2_, dir_); } while (0)
static void sr_ichunk64(const SChol *S, double *Wc, double *A, int a, const int *mk, int st, int kt, int kt2, int dir) { sr_chunk(S, Wc, A, 64, a, mk, st, kt, kt2, dir); }
static void sr_ichunk32(const SChol *S, double *Wc, double *A, int a, const int *mk, int st, int kt, int kt2, int dir) { sr_chunk(S, Wc, A, 32, a, mk, st, kt, kt2, dir); }
/* 5.12: the top of the factor: supernodes kt..kt2-1, columns m0..m1-1, the root of the tree
 * of the widest supernode and the run of wide supernodes before it in the postorder whose
 * parents are in the run (the dense separators at the root of a nested dissection; an
 * upward-closed set). Between the forward and the backward solve of the rest, the top's own
 * forward and backward solve runs for panels of PR right-hand sides at once (sr_top_solve:
 * blocks of 128 columns, dtrsm on the diagonal block and dgemm with the rows below; L_TT
 * gathered once per factorization). OpenBLAS's dtrsm on these shapes runs at 25-38 GF/s a
 * core (1427 x 1427 triangle, 32-256 right-hand sides) against 47-68 for dgemm. */
static int g_sr_top = -1, g_sr_pr = 256;
static int sr_parent(const SChol *S, int k) {
    const int w = S->ss[k + 1] - S->ss[k];
    return S->pnr[k] > w ? S->snof[S->prow[S->prp[k] + w]] : -1;
}
static int sr_top_range(const SChol *S, int *kt2) {
    if (g_sr_top < 0) { const char *e = getenv("BRISK_SRTOP"); g_sr_top = e ? atoi(e) : 256; if ((e = getenv("BRISK_SRPR"))) g_sr_pr = atoi(e); }
    const int ns = S->ns;
    *kt2 = ns;
    if (g_sr_top <= 0 || ns < 2) return ns;
    int kw = 0;
    for (int k = 1; k < ns; k++) if (S->ss[k + 1] - S->ss[k] > S->ss[kw + 1] - S->ss[kw]) kw = k;
    int r = kw;
    for (int p; (p = sr_parent(S, r)) >= 0; ) r = p;
    int kt = r;
    while (kt > 0 && S->ss[kt] - S->ss[kt - 1] >= 64) {
        const int p = sr_parent(S, kt - 1);
        if (p < kt || p > r) break;
        kt--;
    }
    for (int k = kt; k <= r; k++) if (S->ss[k + 1] - S->ss[k] < 64) return ns;   /* (a narrow one between) */
    if (S->ss[r + 1] - S->ss[kt] < g_sr_top) return ns;
    *kt2 = r + 1;
    return kt;
}
/* S->tl = L_TT (dense lower triangle, ld mt) for the top kt..kt2-1 of the current factor */
static int sr_top_factor(SChol *S, int kt, int kt2) {
    if (S->tl && S->tl_gen == S->fgen && S->tl_kt == kt && S->tl_kt2 == kt2) return 1;
    const int m0 = S->ss[kt], mt = S->ss[kt2] - m0;
    if (!S->tl || S->tl_kt != kt || S->tl_kt2 != kt2) {
        free(S->tl); S->tl = NULL;
        if (brisk_try_memalign((void **)&S->tl, 64, sizeof(double) * (size_t)mt * mt)) { S->tl = NULL; return 0; }
        S->tl_kt = kt; S->tl_kt2 = kt2;
    }
    double *Lt = S->tl;
    memset(Lt, 0, sizeof(double) * (size_t)mt * mt);
    for (int k = kt; k < kt2; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const int *rw = S->prow + S->prp[k];
        const double *Pk = S->pan + S->pbase[k];
        for (int c = 0; c < w; c++) {
            double *col = Lt + (size_t)(j0 - m0 + c) * mt;
            for (int q = c; q < nr; q++) col[rw[q] - m0] = Pk[q + (size_t)c * nr];
        }
    }
    S->tl_gen = S->fgen;
    return 1;
}
/* S->tinv = (L_TT L_TT')^{-1}: the top's own columns of the inverse (schol_inverse) */
static int sr_top_inverse(SChol *S, int kt, int kt2) {
    if (S->tinv && S->tinv_gen == S->fgen && S->tinv_kt == kt && S->tinv_kt2 == kt2) return 1;
    if (!sr_top_factor(S, kt, kt2)) return 0;
    const int mt = S->ss[kt2] - S->ss[kt];
    if (!S->tinv || S->tinv_kt != kt || S->tinv_kt2 != kt2) {
        free(S->tinv); S->tinv = NULL;
        if (brisk_try_memalign((void **)&S->tinv, 64, sizeof(double) * (size_t)mt * mt)) { S->tinv = NULL; return 0; }
        S->tinv_kt = kt; S->tinv_kt2 = kt2;
    }
    memcpy(S->tinv, S->tl, sizeof(double) * (size_t)mt * mt);
    if (brisk_dpotri_full(mt, S->tinv, mt) != 0) { S->tinv_gen = -1; return 0; }
    S->tinv_gen = S->fgen;
    return 1;
}
/* the top's forward and backward solve for a panel X (pw x mt, ld pw; the right-hand sides
 * as rows): X <- X L^{-T} L^{-1}, blocked by 128 columns: a triangular solve on the diagonal
 * block and a product with the rows below it (most of the flops in dgemm; backward stable,
 * unlike a product with the explicit inverse, which cost thetaG51 two iterations at the end) */
static int g_sr_nb = 0, g_sr_rec = -1;
/* (8 December 2026, a test: BRISK_SRREC=1) the same two solves by recursion on the columns: the left half, one product with the
 * rows of the right half (k = half the columns, where the library's product runs at its best), the right half; the leaves of
 * BRISK_SRNB columns by dtrsm. The blocked form above makes every product with k = 128 over the whole rest of the panel
 * (G55mc, SDP: 45 Gflop/s a thread in its products, 16 in its dtrsm). Fixed by the sizes: the same bits at any thread count */
static void sr_top_fwd_rec(const double *Lt, int mt, double *X, int pw, int j0, int n, int nb) {
    const double one = 1.0, mone = -1.0;
    if (n <= nb) { BL(dtrsm_)("R", "L", "T", "N", &pw, &n, &one, Lt + j0 + (size_t)j0 * mt, &mt, X + (size_t)j0 * pw, &pw); return; }
    const int n1 = ((n / nb + 1) / 2) * nb, n2 = n - n1;
    sr_top_fwd_rec(Lt, mt, X, pw, j0, n1, nb);
    BL(dgemm_)("N", "T", &pw, &n2, &n1, &mone, X + (size_t)j0 * pw, &pw, Lt + (j0 + n1) + (size_t)j0 * mt, &mt, &one, X + (size_t)(j0 + n1) * pw, &pw);
    sr_top_fwd_rec(Lt, mt, X, pw, j0 + n1, n2, nb);
}
static void sr_top_bwd_rec(const double *Lt, int mt, double *X, int pw, int j0, int n, int nb) {
    const double one = 1.0, mone = -1.0;
    if (n <= nb) { BL(dtrsm_)("R", "L", "N", "N", &pw, &n, &one, Lt + j0 + (size_t)j0 * mt, &mt, X + (size_t)j0 * pw, &pw); return; }
    const int n1 = ((n / nb + 1) / 2) * nb, n2 = n - n1;
    sr_top_bwd_rec(Lt, mt, X, pw, j0 + n1, n2, nb);
    BL(dgemm_)("N", "N", &pw, &n1, &n2, &mone, X + (size_t)(j0 + n1) * pw, &pw, Lt + (j0 + n1) + (size_t)j0 * mt, &mt, &one, X + (size_t)j0 * pw, &pw);
    sr_top_bwd_rec(Lt, mt, X, pw, j0, n1, nb);
}
static void sr_top_solve(const double *Lt, int mt, double *X, int pw) {
    if (!g_sr_nb) { const char *e = getenv("BRISK_SRNB"); g_sr_nb = e && atoi(e) > 0 ? atoi(e) : 128; }
    if (g_sr_rec < 0) { const char *e = getenv("BRISK_SRREC"); g_sr_rec = e ? atoi(e) : 0; }
    const int NB = g_sr_nb;
    if (g_sr_rec) { sr_top_fwd_rec(Lt, mt, X, pw, 0, mt, NB); sr_top_bwd_rec(Lt, mt, X, pw, 0, mt, NB); return; }
    const double one = 1.0, mone = -1.0;
    for (int j0 = 0; j0 < mt; j0 += NB) {                  /* X <- X L^{-T} */
        const int nb = j0 + NB < mt ? NB : mt - j0, rest = mt - j0 - nb;
        BL(dtrsm_)("R", "L", "T", "N", &pw, &nb, &one, Lt + j0 + (size_t)j0 * mt, &mt, X + (size_t)j0 * pw, &pw);
        if (rest > 0) BL(dgemm_)("N", "T", &pw, &rest, &nb, &mone, X + (size_t)j0 * pw, &pw, Lt + (j0 + nb) + (size_t)j0 * mt, &mt, &one, X + (size_t)(j0 + nb) * pw, &pw);
    }
    for (int j0 = (mt - 1) / NB * NB; j0 >= 0; j0 -= NB) { /* X <- X L^{-1} */
        const int nb = j0 + NB < mt ? NB : mt - j0, rest = mt - j0 - nb;
        if (rest > 0) BL(dgemm_)("N", "N", &pw, &nb, &rest, &mone, X + (size_t)(j0 + nb) * pw, &pw, Lt + (j0 + nb) + (size_t)j0 * mt, &mt, &one, X + (size_t)j0 * pw, &pw);
        BL(dtrsm_)("R", "L", "N", "N", &pw, &nb, &one, Lt + j0 + (size_t)j0 * mt, &mt, X + (size_t)j0 * pw, &pw);
    }
}
/* (the top's panels sr_xt, sr_xtcap: in S->wk, ISSUES 526) */
static double g_srti[4];
void schol_solve_rows(const SChol *S, double *T, int ldt, int nrow) {
    const int m = S->m, ns = S->ns;
    if (!S->pan) { static int w = 0; if (!w++) fprintf(stderr, "brisk: internal: sparse solve without a factor\n"); return; }
    /* lanes per chunk: the chunk (m x CB doubles) within about 1 MB of cache */
    static int cbx = -1; if (cbx < 0) { const char *e = getenv("BRISK_SRCB"); cbx = e ? atoi(e) : 0; }
    const int CB = cbx == 16 || cbx == 32 || cbx == 64 ? cbx : (size_t)m * 64 * 8 <= (1u << 20) ? 64 : 32;
    const int nch = (nrow + CB - 1) / CB;
    if (!g_sr_wb) { const char *e = getenv("BRISK_SRWB"); g_sr_wb = e ? atoi(e) : 16; if (g_sr_wb < 1) g_sr_wb = 1; }
    int wmax = 1;                       /* scratch: w x CB (narrow backward), rest x CB (BLAS updates) */
    for (int k = 0; k < ns; k++) { if (S->ss[k + 1] - S->ss[k] > wmax) wmax = S->ss[k + 1] - S->ss[k]; if (S->pnr[k] > wmax) wmax = S->pnr[k]; }
    static int dbg = -1; if (dbg < 0) dbg = getenv("BRISK_SRDBG") != NULL;
    if (dbg == 1) {
        dbg = 2;
        double h[5] = { 0 }, hd = 0, tot = 0;     /* off-diagonal entries by supernode width 1, 2-3, 4-7, 8-31, 32+ */
        for (int k = 0; k < ns; k++) {
            const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k];
            const double off = (double)w * (nr - w), dia = 0.5 * w * (w + 1);
            h[w == 1 ? 0 : w < 4 ? 1 : w < 8 ? 2 : w < 32 ? 3 : 4] += off; hd += dia; tot += off + dia;
        }
        printf("   [solve_rows: m %d, %d supernodes, wmax %d, CB %d; entries: diagonal blocks %.0f%%, below by width 1: %.0f%% 2-3: %.0f%% 4-7: %.0f%% 8-31: %.0f%% 32+: %.0f%%]\n",
               m, ns, wmax, CB, 100 * hd / tot, 100 * h[0] / tot, 100 * h[1] / tot, 100 * h[2] / tot, 100 * h[3] / tot, 100 * h[4] / tot);
        /* the top set (supernodes of width >= W and their ancestors): columns, supernodes, entries */
        char *top = malloc(ns);
        for (int W = 32; W <= 1024; W *= 2) {
            memset(top, 0, ns);
            for (int k = 0; k < ns; k++) {
                const int w = S->ss[k + 1] - S->ss[k];
                if (w >= W) top[k] = 1;
                if (top[k] && S->pnr[k] > w) top[S->snof[S->prow[S->prp[k] + w]]] = 1;
            }
            double te = 0; int tc = 0, tk = 0;
            for (int k = 0; k < ns; k++) if (top[k]) {
                const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k];
                te += (double)w * (nr - w) + 0.5 * w * (w + 1); tc += w; tk++;
            }
            printf("   [top set from width %4d: %d supernodes, %d columns, %.0f%% of the entries]\n", W, tk, tc, 100 * te / tot);
        }
        free(top);
        {   /* the rest below the top of sr_top_range: supernodes, entries, rows below that are in the top */
            int kt2, kt = sr_top_range(S, &kt2), nsf = 0, nbl = 0; double ef = 0, eb = 0, et = 0;
            for (int k = 0; k < ns; k++) {
                if (k >= kt && k < kt2) continue;
                const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k];
                nsf++; if (w >= g_sr_wb) nbl++;
                ef += 0.5 * w * (w + 1) + (double)w * (nr - w); eb += (double)w * (nr - w);
                for (int q = w; q < nr; q++) { const int r = S->prow[S->prp[k] + q]; if (kt < ns && r >= S->ss[kt] && r < S->ss[kt2]) et += w; }
            }
            printf("   [below the top (supernodes %d..%d): %d supernodes (%d through BLAS), %.0f entries, %.0f below the diagonal blocks, %.0f of them in the top's rows]\n",
                   kt, kt2 - 1, nsf, nbl, ef, eb, et);
        }
    }
    /* called from a parallel loop over blocks: one thread per call, the caller's thread
     * number names its buffer (inside the inactive inner region the number would be 0) */
    const int outer = omp_in_parallel();
#ifdef _OPENMP
    const int otid = outer ? omp_get_thread_num() : 0;
#else
    const int otid = 0;
#endif
    /* 5.12: the top (dense separators at the root) in panels of PR right-hand sides on the
     * threads, between the forward and the backward solve of the chunks below it; the panels
     * are fixed by nrow, so the bits do not depend on the thread count */
    int kt2 = ns, kt = outer || nch < 2 ? ns : sr_top_range(S, &kt2);
    if (kt < kt2 && !sr_top_factor((SChol *)S, kt, kt2)) kt = kt2 = ns;
    const int PR = g_sr_pr > CB ? g_sr_pr / CB * CB : CB;
    const int m0 = S->ss[kt], mt = S->ss[kt2] - m0, nrp = nch * CB, npan = (nrp + PR - 1) / PR;
    double *XT = NULL, *XF = NULL;       /* the top rows by panels; the other rows by chunks (contiguous) */
    if (kt < ns) {
        const size_t need = (size_t)m * nrp;
        if (need > S->wk->sr_xtcap) { free(S->wk->sr_xt); S->wk->sr_xt = NULL; S->wk->sr_xtcap = 0; if (!brisk_try_memalign((void **)&S->wk->sr_xt, 64, sizeof(double) * need)) S->wk->sr_xtcap = need; }
        if (S->wk->sr_xt) { XT = S->wk->sr_xt; XF = XT + (size_t)mt * nrp; } else kt = kt2 = ns;
    }
    const int *iperm = S->iperm;
    static int srt = -1; if (srt < 0) srt = getenv("BRISK_SRTIME") != NULL;
    double tq[4] = { omp_get_wtime(), 0, 0, 0 };
    const int pm_ = brisk_par_mark();
    #pragma omp parallel if (nch > 1 && !outer)
    {
        /* per-thread buffers kept between calls: a fresh 0.5 MB block per call and thread was
         * an mmap, page faults and an munmap with its TLB shootdown, every product */
#ifdef _OPENMP
        const int tid = outer ? otid : omp_get_thread_num();
#else
        const int tid = otid;
#endif
        double *Wc = NULL, *A = NULL;
        if (tid < SR_MAXT) {
            const size_t need = (size_t)m * CB + (size_t)wmax * CB;
            if (need > S->wk->sr_cap[tid]) {
                free(S->wk->sr_buf[tid]); S->wk->sr_buf[tid] = NULL; S->wk->sr_cap[tid] = 0;
                if (!brisk_try_memalign((void **)&S->wk->sr_buf[tid], 64, sizeof(double) * need)) S->wk->sr_cap[tid] = need;
                else S->wk->sr_buf[tid] = NULL;
            }
            if (S->wk->sr_buf[tid]) { Wc = S->wk->sr_buf[tid]; A = Wc + (size_t)m * CB; }
        }
        double *own = NULL;
        if (!Wc) { own = sx(sizeof(double) * ((size_t)m * CB + (size_t)wmax * CB)); Wc = own; A = own + (size_t)m * CB; }
        /* (8 December 2026, ISSUES 978) Wc null: an allocation failed in the region (schol_oom recorded it); this thread skips
         * its chunks, every construct still reached, and the caller's thread raises it after the region */
        #pragma omp for schedule(dynamic, 1)
        for (int c = 0; c < nch; c++) {
            if (!Wc) continue;
            const int r0 = c * CB, cb = nrow - r0 < CB ? nrow - r0 : CB;
            double ti0 = srt ? omp_get_wtime() : 0;
            for (int j = 0; j < m; j++) {                       /* (T's columns in order: its pages in order) */
                double *xi = Wc + (size_t)iperm[j] * CB;
                const double *src = T + r0 + (size_t)j * ldt;
                int r = 0;
                for (; r < cb; r++) xi[r] = src[r];
                for (; r < CB; r++) xi[r] = 0;
            }
            if (srt && omp_get_thread_num() == 0) { double t_ = omp_get_wtime(); g_srti[0] += t_ - ti0; ti0 = t_; }
            if (kt == ns) {
                SR_CHUNK(S, Wc, A, -1, -1, 3);
                for (int j = 0; j < m; j++) {
                    const double *xi = Wc + (size_t)iperm[j] * CB;
                    double *dst = T + r0 + (size_t)j * ldt;
                    for (int r = 0; r < cb; r++) dst[r] = xi[r];
                }
                continue;
            }
            /* the forward solve below the top; the top rows to their panel (lanes r0 % PR on) */
            SR_CHUNK(S, Wc, A, kt, kt2, 1);
            if (srt && omp_get_thread_num() == 0) { double t_ = omp_get_wtime(); g_srti[1] += t_ - ti0; ti0 = t_; }
            double *xf = XF + (size_t)c * (m - mt) * CB;
            memcpy(xf, Wc, sizeof(double) * (size_t)m0 * CB);
            memcpy(xf + (size_t)m0 * CB, Wc + (size_t)(m0 + mt) * CB, sizeof(double) * (size_t)(m - m0 - mt) * CB);
            const int pp = r0 / PR, pw = (pp + 1) * PR <= nrp ? PR : nrp - pp * PR, off = r0 - pp * PR;
            double *Xp = XT + (size_t)pp * PR * mt;
            for (int i = m0; i < m0 + mt; i++) memcpy(Xp + (size_t)(i - m0) * pw + off, Wc + (size_t)i * CB, sizeof(double) * CB);
            if (srt && omp_get_thread_num() == 0) { double t_ = omp_get_wtime(); g_srti[2] += t_ - ti0; g_srti[3] += 1; }
        }
        if (kt < ns) {
            #pragma omp master
            tq[1] = omp_get_wtime();
            #pragma omp for schedule(dynamic, 1)
            for (int pp = 0; pp < npan; pp++) {
                const int pw = (pp + 1) * PR <= nrp ? PR : nrp - pp * PR;
                sr_top_solve(S->tl, mt, XT + (size_t)pp * PR * mt, pw);
            }
            #pragma omp master
            tq[2] = omp_get_wtime();
            #pragma omp for schedule(dynamic, 1)
            for (int c = 0; c < nch; c++) {                     /* the backward solve below the top */
                if (!Wc) continue;
                const int r0 = c * CB, cb = nrow - r0 < CB ? nrow - r0 : CB;
                const double *xf = XF + (size_t)c * (m - mt) * CB;
                memcpy(Wc, xf, sizeof(double) * (size_t)m0 * CB);
                memcpy(Wc + (size_t)(m0 + mt) * CB, xf + (size_t)m0 * CB, sizeof(double) * (size_t)(m - m0 - mt) * CB);
                const int pp = r0 / PR, pw = (pp + 1) * PR <= nrp ? PR : nrp - pp * PR, off = r0 - pp * PR;
                const double *Xp = XT + (size_t)pp * PR * mt;
                for (int i = m0; i < m0 + mt; i++) memcpy(Wc + (size_t)i * CB, Xp + (size_t)(i - m0) * pw + off, sizeof(double) * CB);
                SR_CHUNK(S, Wc, A, kt, kt2, 2);
                for (int j = 0; j < m; j++) {
                    const double *xi = Wc + (size_t)iperm[j] * CB;
                    double *dst = T + r0 + (size_t)j * ldt;
                    for (int r = 0; r < cb; r++) dst[r] = xi[r];
                }
            }
        }
        free(own);
    }
    if (brisk_par_failed(pm_)) schol_oom();     /* (8 December 2026, ISSUES 978: on this thread, after the region) */
    if (srt && kt < ns) { fprintf(stderr, "   [solve_rows top %d of %d: forward %.1f ms, top %.1f ms, backward %.1f ms; thread 0 forward: gather %.1f, solve %.1f, store %.1f ms, %.0f chunks]\n", mt, m, 1e3 * (tq[1] - tq[0]), 1e3 * (tq[2] - tq[1]), 1e3 * (omp_get_wtime() - tq[2]), 1e3 * g_srti[0], 1e3 * g_srti[1], 1e3 * g_srti[2], g_srti[3]); memset(g_srti, 0, sizeof g_srti); }
}

/* M^{-1} (full, symmetric, original indexing) into Zi (ld ldz). The columns of the identity go
 * in chunks of consecutive permuted indices [a, a + CB): the forward solve of e_j touches only
 * the ancestors of j (L^{-1} e_j lives on the path from j to the root), and of the result only
 * the entries at permuted indices >= j are kept (the others are the mirror of an entry found
 * from a smaller index), so the backward stops at a's supernode. For one dense supernode this
 * is (1/3 + 1/3) n^3 flops against 2 n^3 for the solve with the identity. The upper half is
 * then filled by a tiled transpose. The chunks are fixed, so the bits do not depend on the
 * thread count. */
static int parent_sn(const SChol *S, int k) {
    const int w = S->ss[k + 1] - S->ss[k];
    return S->pnr[k] > w ? S->snof[S->prow[S->prp[k] + w]] : -1;
}
void schol_inverse(const SChol *S, double *Zi, int ldz) {
    const int m = S->m, ns = S->ns;
    if (!S->pan) { static int w = 0; if (!w++) fprintf(stderr, "brisk: internal: sparse inverse without a factor\n"); return; }
    const int CB = (size_t)m * 64 * 8 <= (1u << 20) ? 64 : 32;
    if (!g_sr_wb) { const char *e = getenv("BRISK_SRWB"); g_sr_wb = e ? atoi(e) : 16; if (g_sr_wb < 1) g_sr_wb = 1; }
    int wmax = 1;
    for (int k = 0; k < ns; k++) { if (S->ss[k + 1] - S->ss[k] > wmax) wmax = S->ss[k + 1] - S->ss[k]; if (S->pnr[k] > wmax) wmax = S->pnr[k]; }
    int *par = sx(sizeof(int) * (size_t)ns);
    if (!par) return;            /* (8 December 2026, ISSUES 978: inside an enclosing parallel region a failure returns, schol_oom; that region's thread raises it) */
    for (int k = 0; k < ns; k++) par[k] = parent_sn(S, k);
    const int *perm = S->perm, *iperm = S->iperm;
    const int outer = omp_in_parallel();
#ifdef _OPENMP
    const int otid = outer ? omp_get_thread_num() : 0;
#else
    const int otid = 0;
#endif
    /* the top (sr_top_range): its own columns are the inverse of its Schur complement (S->tinv);
     * the columns below it take the top's part of the solve as a product with S->tinv in
     * panels of PR (as schol_solve_rows); the chunks: [0, m0) and [m1, m) in steps of CB */
    int kt2 = ns, kt = outer ? ns : sr_top_range(S, &kt2);
    if (kt < kt2 && !sr_top_inverse((SChol *)S, kt, kt2)) kt = kt2 = ns;
    if (kt < ns) {
        const size_t need = (size_t)m * (((size_t)S->ss[kt] + CB - 1) / CB * CB);
        if (need > S->wk->sr_xtcap) { free(S->wk->sr_xt); S->wk->sr_xt = NULL; S->wk->sr_xtcap = 0; if (!brisk_try_memalign((void **)&S->wk->sr_xt, 64, sizeof(double) * need)) S->wk->sr_xtcap = need; }
        if (!S->wk->sr_xt) kt = kt2 = ns;
    }
    const int top = kt < ns, m0 = S->ss[kt], m1 = S->ss[kt2], mt = m1 - m0;
    const int nf = (m0 + CB - 1) / CB, nch = nf + (m - m1 + CB - 1) / CB;
    const int PR = g_sr_pr > CB ? g_sr_pr / CB * CB : CB, nrp = nf * CB, npan = (nrp + PR - 1) / PR;
    double *XT = top ? S->wk->sr_xt : NULL, *XF = top ? S->wk->sr_xt + (size_t)mt * nrp : NULL;
    const int pm_ = brisk_par_mark();
    #pragma omp parallel if (nch > 1 && !outer)
    {
#ifdef _OPENMP
        const int tid = outer ? otid : omp_get_thread_num();
#else
        const int tid = otid;
#endif
        double *Wc = NULL, *A = NULL;
        if (tid < SR_MAXT) {
            const size_t need = (size_t)m * CB + (size_t)wmax * CB;
            if (need > S->wk->sr_cap[tid]) {
                free(S->wk->sr_buf[tid]); S->wk->sr_buf[tid] = NULL; S->wk->sr_cap[tid] = 0;
                if (!brisk_try_memalign((void **)&S->wk->sr_buf[tid], 64, sizeof(double) * need)) S->wk->sr_cap[tid] = need;
                else S->wk->sr_buf[tid] = NULL;
            }
            if (S->wk->sr_buf[tid]) { Wc = S->wk->sr_buf[tid]; A = Wc + (size_t)m * CB; }
        }
        double *own = NULL;
        if (!Wc) { own = sx(sizeof(double) * ((size_t)m * CB + (size_t)wmax * CB)); Wc = own; A = own + (size_t)m * CB; }
        int *mk = sx(sizeof(int) * (size_t)ns);
        if (mk) for (int k = 0; k < ns; k++) mk[k] = -1;
        const int ok_ = Wc && mk;     /* (8 December 2026, ISSUES 978: as schol_solve_rows, the thread skips its chunks) */
        #pragma omp for schedule(dynamic, 1)
        for (int c = 0; c < nch; c++) {
            if (!ok_) continue;
            const int a = c < nf ? c * CB : m1 + (c - nf) * CB, e = c < nf ? (a + CB < m0 ? a + CB : m0) : (a + CB < m ? a + CB : m);
            const int cb = e - a, i0 = S->ss[S->snof[a]];
            for (int i = a; i < e; i++)                         /* the ancestors of the chunk's indices */
                for (int k = S->snof[i]; k >= 0 && mk[k] != c; k = par[k]) mk[k] = c;
            memset(Wc + (size_t)i0 * CB, 0, sizeof(double) * (size_t)(m - i0) * CB);
            for (int r = 0; r < cb; r++) Wc[(size_t)(a + r) * CB + r] = 1.0;
            if (top && c < nf) {                                /* forward below the top; the top's rows to their panel */
                if (CB == 64) sr_ichunk64(S, Wc, A, a, mk, c, kt, kt2, 1); else sr_ichunk32(S, Wc, A, a, mk, c, kt, kt2, 1);
                double *xf = XF + (size_t)c * (m - mt) * CB;
                memcpy(xf, Wc, sizeof(double) * (size_t)m0 * CB);
                memcpy(xf + (size_t)m0 * CB, Wc + (size_t)m1 * CB, sizeof(double) * (size_t)(m - m1) * CB);
                const int r0 = c * CB, pp = r0 / PR, pw = (pp + 1) * PR <= nrp ? PR : nrp - pp * PR, off = r0 - pp * PR;
                double *Xp = XT + (size_t)pp * PR * mt;
                for (int i = m0; i < m1; i++) memcpy(Xp + (size_t)(i - m0) * pw + off, Wc + (size_t)i * CB, sizeof(double) * CB);
                continue;
            }
            if (CB == 64) sr_ichunk64(S, Wc, A, a, mk, c, -1, -1, 3); else sr_ichunk32(S, Wc, A, a, mk, c, -1, -1, 3);
            for (int r = 0; r < cb; r++) {                      /* column perm[j], rows perm[i] for i >= j */
                const int j = a + r;
                double *restrict col = Zi + (size_t)perm[j] * ldz;
                for (int i = j; i < m; i++) col[perm[i]] = Wc[(size_t)i * CB + r];
            }
        }
        if (top) {
            #pragma omp for schedule(dynamic, 1)
            for (int pp = 0; pp < npan; pp++) {
                const int pw = (pp + 1) * PR <= nrp ? PR : nrp - pp * PR;
                sr_top_solve(S->tl, mt, XT + (size_t)pp * PR * mt, pw);
            }
            #pragma omp for schedule(dynamic, 1)
            for (int c = 0; c < nf; c++) {                      /* backward below the top */
                if (!ok_) continue;
                const int a = c * CB, e = a + CB < m0 ? a + CB : m0, cb = e - a;
                const double *xf = XF + (size_t)c * (m - mt) * CB;
                memcpy(Wc, xf, sizeof(double) * (size_t)m0 * CB);
                memcpy(Wc + (size_t)m1 * CB, xf + (size_t)m0 * CB, sizeof(double) * (size_t)(m - m1) * CB);
                const int r0 = c * CB, pp = r0 / PR, pw = (pp + 1) * PR <= nrp ? PR : nrp - pp * PR, off = r0 - pp * PR;
                const double *Xp = XT + (size_t)pp * PR * mt;
                for (int i = m0; i < m1; i++) memcpy(Wc + (size_t)i * CB, Xp + (size_t)(i - m0) * pw + off, sizeof(double) * CB);
                if (CB == 64) sr_ichunk64(S, Wc, A, a, NULL, 0, kt, kt2, 2); else sr_ichunk32(S, Wc, A, a, NULL, 0, kt, kt2, 2);
                for (int r = 0; r < cb; r++) {
                    const int j = a + r;
                    double *restrict col = Zi + (size_t)perm[j] * ldz;
                    for (int i = j; i < m; i++) col[perm[i]] = Wc[(size_t)i * CB + r];
                }
            }
            #pragma omp for schedule(static)
            for (int j = m0; j < m1; j++) {                     /* the top's own columns */
                double *restrict col = Zi + (size_t)perm[j] * ldz;
                const double *tj = S->tinv + (size_t)(j - m0) * mt;
                for (int i = j; i < m1; i++) col[perm[i]] = tj[i - m0];
                for (int i = m1; i < m; i++) col[perm[i]] = 0.0;
            }
        }
        free(mk);
        free(own);
    }
    free(par);
    if (brisk_par_failed(pm_)) { schol_oom(); return; }     /* (8 December 2026, ISSUES 978: on this thread, after the region) */
    /* the other half: entry (r, c) is set iff iperm[r] >= iperm[c]; tiles of 64 x 64 */
    const int TB = 64, nt = (m + TB - 1) / TB;
    #pragma omp parallel for schedule(dynamic, 1) if (nt > 4 && !outer)
    for (int tj = 0; tj < nt; tj++) {
        const int c0 = tj * TB, c1 = c0 + TB < m ? c0 + TB : m;
        for (int ti = 0; ti <= tj; ti++) {
            const int r0 = ti * TB, r1 = r0 + TB < m ? r0 + TB : m;
            for (int c = c0; c < c1; c++) {
                const int pc = iperm[c], re = ti == tj ? c : r1;
                double *restrict zc = Zi + (size_t)c * ldz;
                for (int r = r0; r < re; r++) {
                    double *zr = Zi + (size_t)r * ldz + c;     /* (c, r) */
                    if (iperm[r] >= pc) *zr = zc[r]; else zc[r] = *zr;
                }
            }
        }
    }
}

/* 5.12: the halves of a solve, in the permuted ordering (x[i] belongs to original index
 * perm[i]): L x = b and L' x = b in place. With M = P' L L' P the eigenvalues of
 * L^{-1} P D P' L^{-T} are those of M^{-1} D (the dual step lengths on a sparse Z). */
void schol_lsolve(const SChol *S, double *x) {
    for (int k = 0; k < S->ns; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const int *rw = S->prow + S->prp[k];
        const double *Pk = S->pan + S->pbase[k];
        for (int cc = 0; cc < w; cc++) {
            const double *col = Pk + (size_t)cc * nr;
            const double xc = x[j0 + cc] / col[cc];
            x[j0 + cc] = xc;
            for (int q = cc + 1; q < nr; q++) x[rw[q]] -= col[q] * xc;
        }
    }
}
/* (22 October 2026, the dense columns of lpsolve.c) the forward solve L w = P b for a sparse b (original rows bi, values
 * bv, nb entries): only the supernodes on the paths from b's entries to the roots of the supernodal elimination tree (a
 * supernode's parent: the supernode of its first row below the diagonal block), in increasing order, a child before its
 * parent. x: a full-length array of zeros in the permuted ordering that receives w; mark (ns, zeros) and sn (ns): work.
 * Returns the number of supernodes reached, listed in sn in increasing order (w is zero outside their columns); the
 * caller clears x on those columns and mark on those supernodes. */
static int cmp_int_asc(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return x < y ? -1 : x > y; }
int schol_lsolve_sparse(const SChol *S, const int *bi, const double *bv, int nb, double *x, int *sn, char *mark) {
    int n = 0;
    for (int t = 0; t < nb; t++) {
        const int c = S->iperm[bi[t]];
        x[c] += bv[t];
        int k = S->snof[c];
        while (k >= 0 && !mark[k]) {
            mark[k] = 1; sn[n++] = k;
            const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k];
            k = nr > w ? S->snof[S->prow[S->prp[k] + w]] : -1;
        }
    }
    qsort(sn, (size_t)n, sizeof(int), cmp_int_asc);
    for (int t = 0; t < n; t++) {
        const int k = sn[t];
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const int *rw = S->prow + S->prp[k];
        const double *Pk = S->pan + S->pbase[k];
        for (int cc = 0; cc < w; cc++) {
            const double *col = Pk + (size_t)cc * nr;
            const double xc = x[j0 + cc] / col[cc];
            x[j0 + cc] = xc;
            if (xc != 0.0) for (int q = cc + 1; q < nr; q++) x[rw[q]] -= col[q] * xc;
        }
    }
    return n;
}
/* (1 November 2026) the multiplications of schol_lsolve_sparse for a right-hand side with entries in rows bi (nb of them),
 * from the structure alone: the supernodes on the paths from those entries to the roots, each one's solve; sn (ns) and mark
 * (ns, zeros) work, mark left zero. The dense columns of lpsolve.c count their sparse solves with it before choosing them or
 * the blocks, instead of making them once to count them */
double schol_lsolve_sparse_flops(const SChol *S, const int *bi, int nb, int *sn, char *mark) {
    int n = 0; double f = 0;
    for (int t = 0; t < nb; t++) {
        int k = S->snof[S->iperm[bi[t]]];
        while (k >= 0 && !mark[k]) {
            mark[k] = 1; sn[n++] = k;
            const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k];
            f += (double)w * nr - 0.5 * (double)w * (w - 1);
            k = nr > w ? S->snof[S->prow[S->prp[k] + w]] : -1;
        }
    }
    for (int t = 0; t < n; t++) mark[sn[t]] = 0;
    return f;
}
void schol_sn_cols(const SChol *S, int k, int *j0, int *w) { *j0 = S->ss[k]; *w = S->ss[k + 1] - S->ss[k]; }
/* (31 October 2026, the dense columns of lpsolve.c) the forward solve X' <- X' L^-T for a block of right-hand sides held
 * transposed (Xt: m rows of nrhs, row i the permuted index i), over every supernode: one dtrsm and one dgemm per supernode
 * instead of a scalar sweep per right-hand side; acc: scratch of schol_lsolve_block_scratch(S, nrhs) doubles. The rows of
 * a right-hand side never reached stay exactly zero. Each right-hand side's arithmetic depends on the block's width only,
 * so callers keep the width fixed (the same bits at any thread count). sn_flops: the solve's multiplications per
 * right-hand side (the cost model of the caller) */
size_t schol_lsolve_block_scratch(const SChol *S, int nrhs) {
    size_t need = 1;
    for (int k = 0; k < S->ns; k++) { const size_t r = (size_t)(S->pnr[k] - (S->ss[k + 1] - S->ss[k])) * (size_t)nrhs; if (r > need) need = r; }
    return need;
}
double schol_lsolve_flops(const SChol *S) {
    double f = 0;
    for (int k = 0; k < S->ns; k++) { const double w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k]; f += w * nr - 0.5 * w * (w - 1); }
    return f;
}
double schol_sn_solve_flops(const SChol *S, int k) { const double w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k]; return w * nr - 0.5 * w * (w - 1); }
const int *schol_iperm(const SChol *S) { return S->iperm; }
/* (31 October 2026) the backward solve X' <- X' L^-1 of a block held transposed as in schol_lsolve_block (acc: the same
 * scratch); with it, L^-T L^-1 = M^-1 on the permuted ordering */
void schol_ltsolve_block(const SChol *S, double *Xt, int nrhs, double *acc) {
    const double DONE_ = 1.0, DMONE_ = -1.0;
    const size_t R = (size_t)nrhs;
    for (int k = S->ns - 1; k >= 0; k--) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
        const int *rw = S->prow + S->prp[k];
        const double *Pk = S->pan + S->pbase[k];
        double *Xj = Xt + (size_t)j0 * R;
        if (rest > 0) {
            for (int q = 0; q < rest; q++) memcpy(acc + (size_t)q * R, Xt + (size_t)rw[w + q] * R, sizeof(double) * R);
            BL(dgemm_)("N", "N", &nrhs, &w, &rest, &DMONE_, acc, &nrhs, Pk + w, &nr, &DONE_, Xj, &nrhs);
        }
        BL(dtrsm_)("R", "L", "N", "N", &nrhs, &w, &DONE_, Pk, &nr, Xj, &nrhs);
    }
}
void schol_lsolve_block(const SChol *S, double *Xt, int nrhs, double *acc) {
    const double DONE_ = 1.0, DZERO_ = 0.0;
    const size_t R = (size_t)nrhs;
    for (int k = 0; k < S->ns; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
        const int *rw = S->prow + S->prp[k];
        const double *Pk = S->pan + S->pbase[k];
        double *Xj = Xt + (size_t)j0 * R;
        int any = 0;                                          /* (a supernode no right-hand side has reached: nothing to do) */
        for (size_t q = 0; q < (size_t)w * R && !any; q++) any = Xj[q] != 0.0;
        if (!any) continue;
        BL(dtrsm_)("R", "L", "T", "N", &nrhs, &w, &DONE_, Pk, &nr, Xj, &nrhs);
        if (rest > 0) {
            BL(dgemm_)("N", "T", &nrhs, &rest, &w, &DONE_, Xj, &nrhs, Pk + w, &nr, &DZERO_, acc, &nrhs);
            for (int q = 0; q < rest; q++) {
                double *dst = Xt + (size_t)rw[w + q] * R;
                const double *src = acc + (size_t)q * R;
                for (int c = 0; c < nrhs; c++) dst[c] -= src[c];
            }
        }
    }
}
void schol_perm_vec(const SChol *S, const double *b, double *x) { for (int i = 0; i < S->m; i++) x[i] = b[S->perm[i]]; }      /* x = P b */
void schol_unperm_vec(const SChol *S, const double *x, double *b) { for (int i = 0; i < S->m; i++) b[S->perm[i]] = x[i]; }    /* b = P' x */
void schol_ltsolve(const SChol *S, double *x) {
    for (int k = S->ns - 1; k >= 0; k--) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const int *rw = S->prow + S->prp[k];
        const double *Pk = S->pan + S->pbase[k];
        for (int cc = w - 1; cc >= 0; cc--) {
            const double *col = Pk + (size_t)cc * nr;
            double v = x[j0 + cc];
            for (int q = cc + 1; q < nr; q++) v -= col[q] * x[rw[q]];
            x[j0 + cc] = v / col[cc];
        }
    }
}

/* Solve M X = B for many right-hand sides at once (B is m x nrhs, column-major, original
 * ordering). One dtrsm/dgemm per supernode instead of per column: computing Z^{-1} column
 * by column paid the per-supernode call overhead n times over. */
void schol_solve_many(const SChol *S, double *Bm, int nrhs, double *work) {
    if (!S->pan) { static int w = 0; if (!w++) fprintf(stderr, "brisk: internal: sparse solve without a factor\n"); memset(Bm, 0, sizeof(double) * S->m * (size_t)nrhs); return; }
    if (g_tps < 0) g_tps = 1;
    if (g_tps && S->spar) { schol_solve_tp(S, Bm, nrhs); return; }
    /* The right-hand sides are held transposed (work = X', nrhs x m, column i = row i of
     * X), so the updates between supernodes are contiguous vectors of length nrhs instead
     * of nrhs scattered entries: with the small supernodes of a graph pattern the
     * scattered version was memory-bound (maxG/qpG: Z^{-1} 3-5x slower than this). */
    const int m = S->m;
    {
        SChol *Sm = (SChol *)S;
        size_t need = 0;
        for (int k = 0; k < S->ns; k++) {
            size_t r = (size_t)(S->pnr[k] - (S->ss[k + 1] - S->ss[k])) * nrhs;
            if (r > need) need = r;
        }
        Sm->acc2 = realloc(Sm->acc2, sizeof(double) * (need ? need : 1));
    }
    const double DONE_ = 1.0, DZERO_ = 0.0, DMONE_ = -1.0;
    const size_t R = (size_t)nrhs;
    for (int i = 0; i < m; i++) {
        const size_t oi = (size_t)S->perm[i];
        double *xi = work + (size_t)i * R;
        for (int c = 0; c < nrhs; c++) xi[c] = Bm[oi + (size_t)c * m];
    }
    for (int k = 0; k < S->ns; k++) {                       /* forward: X' <- X' L^{-T} */
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
        const int *rw = S->prow + S->prp[k];
        const double *Pk = S->pan + S->pbase[k];
        double *Xj = work + (size_t)j0 * R;
        BL(dtrsm_)("R", "L", "T", "N", &nrhs, &w, &DONE_, Pk, &nr, Xj, &nrhs);
        if (rest > 0) {
            double *T = S->acc2;                              /* T' = X'_j L21' (nrhs x rest) */
            BL(dgemm_)("N", "T", &nrhs, &rest, &w, &DONE_, Xj, &nrhs, Pk + w, &nr, &DZERO_, T, &nrhs);
            for (int q = 0; q < rest; q++) {
                double *dst = work + (size_t)rw[w + q] * R;
                const double *src = T + (size_t)q * R;
                for (int c = 0; c < nrhs; c++) dst[c] -= src[c];
            }
        }
    }
    if (S->sgn)
        for (int i = 0; i < m; i++) if (S->sgn[i] < 0) { double *xi = work + (size_t)i * R; for (int c = 0; c < nrhs; c++) xi[c] = -xi[c]; }
    for (int k = S->ns - 1; k >= 0; k--) {                  /* backward: X' <- X' L^{-1} */
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k], rest = nr - w;
        const int *rw = S->prow + S->prp[k];
        const double *Pk = S->pan + S->pbase[k];
        double *Xj = work + (size_t)j0 * R;
        if (rest > 0) {
            double *T = S->acc2;
            for (int q = 0; q < rest; q++) memcpy(T + (size_t)q * R, work + (size_t)rw[w + q] * R, sizeof(double) * R);
            BL(dgemm_)("N", "N", &nrhs, &w, &rest, &DMONE_, T, &nrhs, Pk + w, &nr, &DONE_, Xj, &nrhs);
        }
        BL(dtrsm_)("R", "L", "N", "N", &nrhs, &w, &DONE_, Pk, &nr, Xj, &nrhs);
    }
    for (int i = 0; i < m; i++) {
        const size_t oi = (size_t)S->perm[i];
        const double *xi = work + (size_t)i * R;
        for (int c = 0; c < nrhs; c++) Bm[oi + (size_t)c * m] = xi[c];
    }
}


/* Panel offsets of a clique of original indices con[0..nl) (4.20): pos[a*nl+b] (both
 * triangles) and the lower-triangle entries in increasing offset order (soff, sidx =
 * a*nl+b), computed from the supernodal layout directly instead of nl^2 hash lookups and a
 * sort (schur_pos_setup: 0.15 s on attr_vdp_d10_I). Returns 0, or 1 if an entry is
 * outside the pattern of L.                                                            */
static int cmp_pi(const void *a, const void *b) { const int *x = a, *y = b; return x[0] - y[0]; }
int schol_clique_offsets(const SChol *S, int nl, const int *con, size_t *pos, size_t *soff, int *sidx) {
    /* (8 December 2026, ISSUES 978) its allocations checked (they were not; it runs on the threads of schur_pos_setup):
     * -1 when one fails, and the caller keeps no offsets for the block */
    int *pc = brisk_try_malloc(sizeof(int) * 2 * (nl + 1));
    if (!pc) return -1;
    for (int a = 0; a < nl; a++) { pc[2 * a] = S->iperm[con[a]]; pc[2 * a + 1] = a; }
    qsort(pc, nl, 2 * sizeof(int), cmp_pi);
    /* 4.23: the row map persists (all -1 between calls; only the rows of the supernodes
     * visited are set and reset): an O(m) fill per clique cost ~1 s of setup on TSSOS
     * case6468 (20,000 cliques, m = 76,000) */
    static __thread int *pm = NULL; static __thread int pm_m = 0;
    if (pm_m < S->m) {
        int *pm2 = brisk_try_realloc(pm, sizeof(int) * (S->m + 1));
        if (!pm2) { free(pc); return -1; }
        brisk_persist(pm2);   /* (8 December 2026, ISSUES 978: kept across solves, out of the registry of the solve's allocations, alloc.h) */
        pm = pm2;
        for (int i = pm_m; i <= S->m; i++) pm[i] = -1;
        pm_m = S->m;
    }
    int cur = -1, w = 0, rc = 0;
    for (int bb = 0; bb < nl && !rc; bb++) {
        const int j = pc[2 * bb], b = pc[2 * bb + 1];
        const int k = S->snof[j];
        if (k != cur) {
            if (cur >= 0) for (int q = 0; q < S->pnr[cur]; q++) pm[S->prow[S->prp[cur] + q]] = -1;
            for (int q = 0; q < S->pnr[k]; q++) pm[S->prow[S->prp[k] + q]] = q;
            cur = k;
        }
        const size_t base = S->pbase[k] + (size_t)(j - S->ss[k]) * S->pnr[k];
        for (int aa = bb; aa < nl; aa++) {
            const int r = pc[2 * aa], a = pc[2 * aa + 1];
            const int q = pm[r];
            if (q < 0) { rc = 1; break; }
            const size_t o = base + q;
            pos[(size_t)a * nl + b] = pos[(size_t)b * nl + a] = o;
            if (soff) { soff[w] = o; sidx[w] = a >= b ? b * nl + a : a * nl + b; w++;   /* 4.23: (lo, hi) layout: a row of pairs is contiguous */ }
        }
    }
    if (cur >= 0) for (int q = 0; q < S->pnr[cur]; q++) pm[S->prow[S->prp[cur] + q]] = -1;
    free(pc);
    return rc;
}

/* 18 October 2026: the same offsets as schol_clique_offsets in O(nl x supernodes) memory instead of nl^2 (the
 * solver's per-block squares were a third of the peak memory on broyden25): the rows of a clique in a column of
 * supernode k sit at the positions of supernode k's row list, the same for every column of k, so one row of
 * positions per supernode the clique's columns fall in, and a base per column. NULL if an entry is outside the
 * pattern of L (as schol_clique_offsets's 1). */
CliqueTab *schol_clique_table(const SChol *S, int nl, const int *con) {
    /* (8 December 2026, ISSUES 978) every allocation checked (none was; it runs on the threads of schur_pos_setup): one
     * that fails gives no table, as a pattern that does not cover the block does (rc), and the block is assembled without */
    int *pc = brisk_try_malloc(sizeof(int) * 2 * (nl + 1));
    if (!pc) return NULL;
    for (int a = 0; a < nl; a++) { pc[2 * a] = S->iperm[con[a]]; pc[2 * a + 1] = a; }
    qsort(pc, nl, 2 * sizeof(int), cmp_pi);
    int ns = 0;
    for (int bb = 0; bb < nl; bb++) if (bb == 0 || S->snof[pc[2 * bb]] != S->snof[pc[2 * bb - 2]]) ns++;
    CliqueTab *T = calloc(1, sizeof(CliqueTab));
    if (!T) { free(pc); return NULL; }
    T->nl = nl; T->nslot = ns;
    T->e = brisk_try_malloc(sizeof(CliqueEnt) * (nl + 1)); T->rp = brisk_try_malloc(sizeof(int) * ((size_t)ns * nl + 1));
    static __thread int *pm = NULL; static __thread int pm_m = 0;   /* (as in schol_clique_offsets) */
    if (pm_m < S->m) {
        int *pm2 = brisk_try_realloc(pm, sizeof(int) * (S->m + 1));
        brisk_persist(pm2);   /* (8 December 2026, ISSUES 978: kept across solves, out of the registry of the solve's allocations, alloc.h) */
        if (pm2) { pm = pm2; for (int i = pm_m; i <= S->m; i++) pm[i] = -1; pm_m = S->m; }
    }
    if (!T->e || !T->rp || pm_m < S->m) { free(pc); clique_tab_free(T); return NULL; }
    int cur = -1, slot = -1, rc = 0;
    for (int bb = 0; bb < nl && !rc; bb++) {
        const int j = pc[2 * bb], b = pc[2 * bb + 1];
        const int k = S->snof[j];
        if (k != cur) {
            if (cur >= 0) for (int q = 0; q < S->pnr[cur]; q++) pm[S->prow[S->prp[cur] + q]] = -1;
            for (int q = 0; q < S->pnr[k]; q++) pm[S->prow[S->prp[k] + q]] = q;
            cur = k; slot++;
            int *rw = T->rp + (size_t)slot * nl;
            for (int aa = 0; aa < nl; aa++) {
                const int q = pm[pc[2 * aa]];
                rw[pc[2 * aa + 1]] = q;
                if (aa >= bb && q < 0) rc = 1;   /* a row at or below this column outside the pattern */
            }
        }
        T->e[b].pl = j; T->e[b].sl = slot;
        T->e[b].cb = S->pbase[k] + (size_t)(j - S->ss[k]) * S->pnr[k];
    }
    if (cur >= 0) for (int q = 0; q < S->pnr[cur]; q++) pm[S->prow[S->prp[cur] + q]] = -1;
    free(pc);
    if (rc) { clique_tab_free(T); return NULL; }
    return T;
}
void clique_tab_free(CliqueTab *T) { if (T) { free(T->e); free(T->rp); free(T); } }
double schol_flops(const SChol *S) { return S ? S->flops : 0; }
/* (25 November 2026) the entries of the updates between supernodes: the sum over the supernodes of (rows below its own
 * columns)^2, the entries its update writes into later supernodes. With the operation count it gives a cost in time: a
 * supernode of w columns and r rows below does about w r^2 operations at the rate of the dense kernels and r^2 additions
 * into its targets at the rate of memory, so narrow supernodes cost several times their operations */
double schol_upd_entries(const SChol *S) { if (!S) return 0; double u = 0; for (int k = 0; k < S->ns; k++) { const double r = (double)(S->pnr[k] - (S->ss[k + 1] - S->ss[k])); u += r * r; } return u; }

/* factorization cost in cost units: flops in wide supernodes (>= 16 columns) run as
 * dgemm/dpotrf panels (c_wide per flop), the rest at the scalar rate c_narrow */
double schol_cost(const SChol *S, double c_narrow, double c_wide) {
    if (!S) return 0;
    double c = 0;
    for (int k = 0; k < S->ns; k++) {
        const int j0 = S->ss[k], j1 = S->ss[k + 1];
        double f = 0;
        for (int j = j0; j < j1; j++) { double l = S->cp[j + 1] - S->cp[j]; f += l * l; }
        c += f * (j1 - j0 >= 16 ? c_wide : c_narrow);
    }
    return c;
}

/* (1 December 2026, the SOCP developer) the factorization's time in units of the dense kernels' flop: each supernode's own work
 * (its dense block's factorization and the update it sends, the sum of its columns' squared counts) at 1 + (g - 1) min(1, 64 / w)
 * for a width w, the rate model of the dense switch (BRISK_DENSESW): narrow supernodes update each other at about a third of
 * the dense rate (quay_loading Q020, SOCP: 39 supernodes of at most 64 columns, 22 against 58 Gflop/s a thread), wide ones run
 * at it. *nnz_out: the factor's entries */
double schol_time_cost(const SChol *S, double g, double *nnz_out) {
    if (!S) return -1;
    double c = 0, nz = 0;
    for (int k = 0; k < S->ns; k++) {
        const double w = S->ss[k + 1] - S->ss[k], r = S->pnr[k];
        const double wk = w * r * r - r * w * (w - 1) + (w - 1) * w * (2 * w - 1) / 6.0;
        c += wk * (1.0 + (g - 1.0) * fmin(1.0, 64.0 / w)); nz += w * r - 0.5 * w * (w - 1);
    }
    if (nnz_out) *nnz_out = nz;
    return c;
}

/* log det of the factored matrix = 2 sum log(diag L) */
double schol_logdet(const SChol *S) {
    if (!S->pan) return NAN;
    double ld = 0;
    for (int k = 0; k < S->ns; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const double *Pk = S->pan + S->pbase[k];
        for (int cc = 0; cc < w; cc++) ld += log(Pk[(size_t)cc * nr + cc]);
    }
    return 2.0 * ld;
}
long schol_uid(const SChol *S) { return S ? S->uid : 0; }
const int *schol_perm(const SChol *S) { return S->perm; }      /* perm[new] = old */
/* (15 November 2026, the QP developer) The updates of one supernode by another that a factorization of this analysis
 * makes: for each supernode, the supernodes that the rows below it lie in (its rows are sorted, so a count of the changes
 * of supernode along them). Read only; a property of the analysis. 0 for a dense analysis. */
double schol_nupdates(const SChol *S) {
    if (!S || !S->prow || !S->prp || !S->pnr || !S->snof || !S->ss) return 0;
    double u = 0;
    for (int k = 0; k < S->ns; k++) {
        const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k]; const int *rw = S->prow + S->prp[k];
        int last = k;
        for (int q = w; q < nr; q++) { const int t = S->snof[rw[q]]; if (t != last) { u += 1; last = t; } }
    }
    return u;
}
void schol_set_tinypiv(SChol *S, double t) { S->tinypiv = t; S->ntiny = 0; if (S->tflag) memset(S->tflag, 0, (size_t)S->m); }
/* (26 October 2026, the SOCP developer) the columns whose tiny pivots a factorization regularized (schol_set_tinyreg), for
 * a caller that corrects the factored matrix exactly: on (allocated, cleared by schol_set_tinypiv), off (freed) */
void schol_set_tinyflags(SChol *S, int on) {
    if (!on) { free(S->tflag); S->tflag = NULL; return; }
    if (!S->tflag) S->tflag = (unsigned char *)calloc((size_t)S->m + 1, 1);
}
/* rows[0 .. k-1]: the original indices of the regularized pivots of the last factorization (at most kmax); returns k */
int schol_tiny_rows(const SChol *S, int *rows, int kmax) {
    int k = 0; if (!S->tflag) return 0;
    for (int j = 0; j < S->m && k < kmax; j++) if (S->tflag[j]) rows[k++] = S->perm[j];
    return k;
}
void schol_set_tinydag(SChol *S, int on) { S->tinydag = on; }
void schol_set_lpsmall(SChol *S, int on) { S->lpsmall = on; }
void schol_set_cone_small(SChol *S, int on) { S->conesmall = on; }
void schol_set_cone_tiling(SChol *S, int on) { S->conetile = on; }
void schol_set_small_first(SChol *S, int maxwork) { S->smallfirst = maxwork; }
void schol_set_dynpiv(SChol *S, double p) { S->dynpiv = p; S->ndyn = 0; }
void schol_set_lpdyn(SChol *S, int on) { S->lpdyn = on; }
void schol_set_lpmix(SChol *S, int on) { S->lpmix = on; }
int schol_ndyn(const SChol *S) { return S->ndyn; }
int schol_ntiny(const SChol *S) { return S->ntiny; }
void schol_set_tinywide(SChol *S, double f) { S->tinywf = f; }
size_t schol_nnz(const SChol *S) { return S ? S->nnz : 0; }
int schol_nsuper(const SChol *S) { return S ? S->ns : 0; }
/* off-diagonal entries of the matrix pattern (lower triangle), as given to the analysis */
size_t schol_mpat_nnz(const SChol *S) { return S && S->mcp ? (size_t)S->mcp[S->m] - (size_t)S->m : 0; }

/* 4.24 diagnostic: parallelism in the supernodal elimination tree (BRISK_TREEDBG) */
void schol_tree_stats(const SChol *S) {
    const int ns = S->ns;
    int *par = malloc(sizeof(int) * (ns + 1));
    double *c = calloc(ns + 1, sizeof(double)), *sub = calloc(ns + 1, sizeof(double));
    int *nch = calloc(ns + 1, sizeof(int));
    double tot = 0, cmax = 0;
    for (int k = 0; k < ns; k++) {
        const int w = S->ss[k + 1] - S->ss[k], nr = S->pnr[k];
        par[k] = nr > w ? S->snof[S->prow[S->prp[k] + w]] : -1;
        c[k] = (double)nr * nr * w;      /* ~ its factor + outgoing update work */
        tot += c[k]; if (c[k] > cmax) cmax = c[k];
    }
    int nroot = 0;
    for (int k = 0; k < ns; k++) { sub[k] += c[k]; if (par[k] >= 0) { sub[par[k]] += sub[k]; nch[par[k]]++; } else nroot++; }
    /* critical path: longest root-leaf chain of c */
    double *cp = calloc(ns + 1, sizeof(double)), crit = 0;
    for (int k = ns - 1; k >= 0; k--) { cp[k] = c[k] + (par[k] >= 0 ? cp[par[k]] : 0); if (cp[k] > crit) crit = cp[k]; }
    {   /* postorder check: subtree of k = [k - size + 1, k] */
        int *sz = calloc(ns + 1, sizeof(int)), *fd = malloc(sizeof(int) * (ns + 1)), bad = 0;
        for (int k = 0; k < ns; k++) fd[k] = k;
        for (int k = 0; k < ns; k++) { sz[k]++; if (par[k] >= 0) { sz[par[k]] += sz[k]; if (fd[k] < fd[par[k]]) fd[par[k]] = fd[k]; } }
        for (int k = 0; k < ns; k++) if (k - fd[k] + 1 != sz[k]) bad++;
        printf("   [tree: postorder %s (%d violations)]\n", bad ? "NO" : "yes", bad);
        int idx[12]; double wv[12]; int ni = 0;
        for (int k = 0; k < ns; k++) {
            int pos = ni < 12 ? ni++ : 11;
            if (ni == 12 && pos == 11 && c[k] <= wv[11]) continue;
            idx[pos] = k; wv[pos] = c[k];
            for (int q = pos; q > 0 && wv[q] > wv[q - 1]; q--) { double t = wv[q]; wv[q] = wv[q - 1]; wv[q - 1] = t; int ti = idx[q]; idx[q] = idx[q - 1]; idx[q - 1] = ti; }
        }
        for (int q = 0; q < ni; q++) printf("     [node %d: w %d nr %d, %.1f%%, subtree %.1f%%]\n", idx[q], S->ss[idx[q] + 1] - S->ss[idx[q]], S->pnr[idx[q]], 100 * wv[q] / tot, 100 * sub[idx[q]] / tot);
        free(sz); free(fd);
    }
    printf("   [tree: %d supernodes, %d roots, work %.3g, largest node %.1f%%, critical path %.1f%% (max speedup %.1f)]\n",
           ns, nroot, tot, 100 * cmax / tot, 100 * crit / tot, tot / crit);
    /* Geist-Ng style split: repeatedly open the heaviest subtree; report the top fraction */
    for (int T = 2; T <= 64; T *= 2) {
        char *top = calloc(ns + 1, 1); int *heap = malloc(sizeof(int) * (ns + 1)); int nh = 0;
        for (int k = 0; k < ns; k++) if (par[k] < 0) heap[nh++] = k;
        int **ch = NULL; (void)ch;
        double topw = 0;
        for (int it = 0; it < 100000; it++) {
            int bi = -1; double bw = 0;
            for (int h = 0; h < nh; h++) if (sub[heap[h]] > bw) { bw = sub[heap[h]]; bi = h; }
            if (bi < 0 || bw <= tot / (4.0 * T)) break;
            const int k = heap[bi]; heap[bi] = heap[--nh]; top[k] = 1; topw += c[k];
            for (int j = 0; j < ns; j++) if (par[j] == k) heap[nh++] = j;   /* O(ns) per step: diagnostic only */
        }
        double big = 0; for (int h = 0; h < nh; h++) if (sub[heap[h]] > big) big = sub[heap[h]];
        /* LPT bound for the subtree phase */
        double sw = tot - topw, ph = fmax(sw / T, big);
        printf("   [tree T=%d: %d subtrees, top %.1f%% of the work, subtree phase >= %.1f%% -> speedup <= %.2f (top serial) / %.2f (top at T x BLAS)]\n",
               T, nh, 100 * topw / tot, 100 * ph / tot, tot / (ph + topw), tot / (ph + topw / T));
        free(top); free(heap);
    }
    free(par); free(c); free(sub); free(nch); free(cp);
}

/* 20 October 2026: the pivots of the last factorization (the squares of the diagonal of L), by original index; a
 * pivot replaced by the tiny-pivot rule reads 1e128 */
void schol_pivots(const SChol *S, double *d) {
    for (int k = 0; k < S->ns; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const double *Pk = S->pan + S->pbase[k];
        for (int cc = 0; cc < w; cc++) { const double l = Pk[(size_t)cc * nr + cc]; d[S->perm[j0 + cc]] = l * l; }
    }
}
/* 20 October 2026: schol_solve_many by the transposed right-hand sides, whatever the
 * default: many right-hand sides on a factor with a few large supernodes (the presolve's dependent constraints: 276 on
 * a dense factor of order 2,304, 1.0 -> 0.2 s). Single-threaded callers only (it switches the path for the call). */
void schol_solve_many_t(const SChol *S, double *Bm, int nrhs, double *work) {
    const int o = g_tps; g_tps = 0;
    schol_solve_many(S, Bm, nrhs, work);
    g_tps = o;
}

/* (26 October 2026, ISSUES 526) the factor object's work buffers */
void schol_wk_free(struct SWk *W) {
    if (!W) return;
    fscr_free(W);
    free(W->fcnt);
    for (int t = 0; t < W->nspool; t++) free(W->spool[t].pool);
    free(W->spool);
    free(W->ext); free(W->extp); free(W->scnt);
    for (int t = 0; t < SR_MAXT; t++) free(W->sr_buf[t]);
    free(W->sr_xt);
    free(W);
}

/* (7 November 2026) each positive pivot of the last factorization over the diagonal it started from (original indexing; -1
 * where not known): a pivot that the tiny-pivot rule dropped reads 1e128 over its diagonal. The LP method's bordered normal
 * equations read it (BRISK_LPBORDDEP) to order a dropped row after the dense columns. 1: no factor */
int schol_pivot_ratio(const SChol *S, double *ratio) {
    if (!S->pan) return 1;
    const int inpl = S->pan == S->pmat;
    if (inpl && !S->dg0) return 1;
    for (int k = 0; k < S->ns; k++) {
        const int j0 = S->ss[k], w = S->ss[k + 1] - j0, nr = S->pnr[k];
        const double *L = S->pan + S->pbase[k], *P0 = S->pmat + S->pbase[k];
        for (int c = 0; c < w; c++) {
            const int j = j0 + c, o = S->perm[j];
            if (S->sgn && S->sgn[j] < 0) { ratio[o] = -1; continue; }
            const double d0 = inpl ? S->dg0[j] : P0[(size_t)c * nr + c], l = L[(size_t)c * nr + c];
            ratio[o] = d0 > 0 ? l * l / d0 : -1;
        }
    }
    return 0;
}
