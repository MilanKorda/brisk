/* simplex_lu.c - the factorization of the simplex basis and its updates (simplex_int.h).
 *
 * Factorization: right-looking sparse Gaussian elimination with Markowitz pivot choice and threshold
 * partial pivoting (Suhl and Suhl 1990: columns and rows searched by increasing count, a candidate
 * accepted when |a_ij| >= u max_k |a_kj|, the search stopped after a few candidates). Logical columns
 * are pivoted first in bulk; singletons have Markowitz count 0 and are taken before the kernel without
 * a special path (no fill). Columns that cannot be pivoted (structurally or numerically singular basis)
 * are replaced by the logicals of the rows left over.
 *
 * Solves: column etas of L forward, the row etas R of the updates, U backward by columns (FTRAN);
 * U^T forward by rows, R^T backward, L^T backward by rows (BTRAN). When the right-hand side is sparse
 * and the result is expected sparse, the nonzero pattern of the result is found first by a depth-first
 * search over the graph of the factor (Gilbert and Peierls 1988), and only the reached pivots are
 * processed (hypersparse solves, Hall and McKinnon 2005).
 *
 * Updates: Forrest and Tomlin (1972). The entering column's partial FTRAN (after L and R: the spike)
 * replaces the column of the leaving position in U; that position's pivot moves to the end of the
 * order, and its row is eliminated by a row eta whose entries come from the partial BTRAN of the
 * leaving row (after U^T), which the simplex iteration computes anyway. The new diagonal entry is
 * checked against u_rr * alpha_rq (the determinant identity). */
#include "simplex_int.h"
#include <math.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__) && defined(__AVX512VL__)
#include <immintrin.h>
#endif

/* (27 October 2026) the simplex family's settings (environment variables BRISK_... and SX...) looked up in a table of
 * those entries alone, one per thread, built again when a new solve has started (simplex_solve calls sx_env_refresh):
 * getenv scans the whole environment, 166 entries in the benchmark's container, and the simplex method reads its
 * settings on every solve and every factorization; on sc205 (LP) its getenv calls were 8.6 % of the solve's
 * instructions. Changes of the environment between solves are seen (the Python tests set variables in the process);
 * other names go to getenv. */
extern char **environ;
#include <time.h>
#if defined(BRISK_LIBRARY)
/* (8 December 2026, ISSUES 978) in the library a fatal error returns to the caller (brisk_exit, main.c), as in the sources
 * that include brisk.h: exit() here ended the host process */
void brisk_exit(int code) __attribute__((noreturn));
#define exit(c) brisk_exit(c)
#endif
#include "alloc.h"      /* (8 December 2026, ISSUES 978: the registry of a solve's allocations, in the library) */
static double lu_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }   /* (as simplex.c's now) */
static atomic_long g_sx_env_gen = 1;
void sx_env_refresh(void) { atomic_fetch_add_explicit(&g_sx_env_gen, 1, memory_order_relaxed); }
static int sx_env_ours(const char *s) { return (s[0] == 'B' && !strncmp(s, "BRISK_", 6)) || (s[0] == 'S' && s[1] == 'X'); }
#define SX_ENV_MAX 64
static _Thread_local struct { long gen; int n, over; const char *ent[SX_ENV_MAX]; } g_sx_env;
const char *sx_getenv(const char *name) {
    if (!sx_env_ours(name)) return getenv(name);
    const long gen = atomic_load_explicit(&g_sx_env_gen, memory_order_relaxed);
    if (g_sx_env.gen != gen) {
        g_sx_env.gen = gen; g_sx_env.n = 0; g_sx_env.over = 0;
        for (char **e = environ; e && *e; e++) if (sx_env_ours(*e)) { if (g_sx_env.n < SX_ENV_MAX) g_sx_env.ent[g_sx_env.n++] = *e; else g_sx_env.over = 1; }
    }
    if (g_sx_env.over) return getenv(name);
    const size_t l = strlen(name);
    for (int k = 0; k < g_sx_env.n; k++) if (!strncmp(g_sx_env.ent[k], name, l) && g_sx_env.ent[k][l] == '=') return g_sx_env.ent[k] + l + 1;
    return NULL;
}
#define getenv(n) sx_getenv(n)

#define SX_TINY 1e-14          /* entries below this are dropped from solve results */
#define SX_PIVTOL 1e-11        /* absolute pivot tolerance of the factorization */
#define SX_DENSE_MIN 48        /* the dense kernel: at least this many active rows and columns ... */
#define SX_DENSE_FRAC_BLK 0.3  /* ... and this fraction of their entries nonzero (the blocked dense kernel, dense_kernel_blocked) */
#define SX_DENSE_FRAC_FEW 0.1  /* ... or this fraction, when few solves will go through the factors (SxLU.solves_hint) */
#define SX_DENSE_FEW_PER_ROW 0.03   /* few: fewer than this times the active matrix's order */

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "brisk: out of memory (simplex)\n"); exit(1); } return p; }
static void *xcalloc(size_t n, size_t s) { void *p = calloc(n ? n : 1, s ? s : 1); if (!p) { fprintf(stderr, "brisk: out of memory (simplex)\n"); exit(1); } return p; }
static void *xrealloc(void *q, size_t n) { void *p = realloc(q, n ? n : 1); if (!p) { fprintf(stderr, "brisk: out of memory (simplex)\n"); exit(1); } return p; }

/* ---------------------------------------------------------------- vectors */
void sxv_init(SxVec *v, int n) {
    v->n = n; v->cnt = 0;
    v->idx = xmalloc(sizeof(int) * ((size_t)n + 8));      /* (8: room for a whole vector block stored at the list's end) */
    v->val = xcalloc((size_t)n + 1, sizeof(double));
    v->mark = xcalloc((size_t)n + 1, 1);
}
static void sxv_prune(SxVec *v);
void sxv_free(SxVec *v) { free(v->idx); free(v->val); free(v->mark); memset(v, 0, sizeof *v); }
#ifndef SX_CLEAR_DIV
#define SX_CLEAR_DIV 8      /* a vector listed with fewer entries than its length over this is cleared by its list */
#endif
void sxv_clear(SxVec *v) {
    if (v->cnt >= 0 && v->cnt < v->n / SX_CLEAR_DIV) for (int k = 0; k < v->cnt; k++) v->val[v->idx[k]] = 0;
    else memset(v->val, 0, sizeof(double) * (size_t)v->n);
    v->cnt = 0;
}
void sxv_reindex(SxVec *v) {
    /* (24 October 2026, the night) without a branch per entry (each index written, the count advanced by whether its entry
     * is nonzero), then the tiny entries dropped from the list: the same list (as the pricing's listing pass, simplex.c).
     * (27 October 2026) One pass that lists the entries not below SX_TINY and zeroes the others, eight at a time where the
     * processor has AVX-512 (the kept positions compressed in a register and stored whole: the list has room for eight
     * more); the same list and values as the two passes (a NaN is kept, as before). The listing loop was the costliest line
     * of scfxm3's solve (LP, 8.7 % of its instructions, 2.5 calls an iteration), the dropping pass another 5 % */
    const int n = v->n; int *restrict ix = v->idx; double *restrict val = v->val;
    int c = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
    const __m512i absm = _mm512_set1_epi64(0x7fffffffffffffffLL);
    const __m512d tiny = _mm512_set1_pd(SX_TINY), zero = _mm512_setzero_pd();
    __m256i id = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); const __m256i eight = _mm256_set1_epi32(8);
    for (; i + 8 <= n; i += 8) {
        const __m512d x = _mm512_loadu_pd(val + i);
        const __m512d ax = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(x), absm));
        const __mmask8 keep = _mm512_cmp_pd_mask(ax, tiny, _CMP_NLT_UQ);
        const __mmask8 drop = _mm512_cmp_pd_mask(x, zero, _CMP_NEQ_UQ) & (__mmask8)~keep;
        if (drop) _mm512_mask_storeu_pd(val + i, drop, zero);
        _mm256_storeu_si256((__m256i *)(ix + c), _mm256_maskz_compress_epi32(keep, id));
        c += __builtin_popcount((unsigned)keep);
        id = _mm256_add_epi32(id, eight);
    }
#endif
    for (; i < n; i++) { if (fabs(val[i]) < SX_TINY) { val[i] = 0; continue; } ix[c++] = i; }
    v->cnt = c;
}
void sxv_copy(SxVec *dst, const SxVec *src) {
    sxv_clear(dst);
    if (src->cnt >= 0) { for (int k = 0; k < src->cnt; k++) { const int i = src->idx[k]; dst->val[i] = src->val[i]; dst->idx[k] = i; } dst->cnt = src->cnt; }
    else { memcpy(dst->val, src->val, sizeof(double) * (size_t)src->n); sxv_reindex(dst); }
}
/* drop tiny entries from the list of a vector solved in hypersparse mode */
static void sxv_prune(SxVec *v) {
    int c = 0;
    for (int k = 0; k < v->cnt; k++) {
        const int i = v->idx[k];
        if (fabs(v->val[i]) < SX_TINY) { v->val[i] = 0; continue; }
        v->idx[c++] = i;
    }
    v->cnt = c;
}

/* ---------------------------------------------------------------- the active matrix of the elimination */
typedef struct {
    int m;
    int *cs, *cl, *cc, *ci; double *cv; int cend, ccap;     /* columns (basis positions): rows and values */
    int *rs, *rl, *rc, *ri; int rend, rcap;                 /* rows: positions (pattern); rl: the active entries' count */
    int *rp;                                                /* (24 October 2026) the pattern's length: entries of inactive columns stay until the row is compacted */
    int *chead, *cnext, *cprev, *rhead, *rnext, *rprev;     /* count lists */
    double *cmax;                                           /* largest |entry| of a column, < 0: stale */
    char *cact, *ract;
    int *rfl; long nfl; int *cdec, step;                    /* (find_pivot's row flags) a row whose search found no acceptable entry: the step + 1 of
                                                               that search (0: none); flags set; a column's step + 1 when its largest entry last fell;
                                                               the pivot step */
    double ptol;                                            /* the absolute pivot tolerance */
    double *cmax0, canc;                                    /* largest |entry| of each column in B; a pivot below canc times it is refused */
    double *zc, *sc, ginv;                                  /* (with canc > 0) the condition estimate: the two z by row, the two sums by position, 1 / (limit * canc) */
    int nrej; long nrejnz;                                  /* columns dropped by the search (no acceptable pivot) and their entries */
    int kmax;                                               /* no count exceeds it (the count lists above it stay empty) */
    int nccomp, nrcomp;                                     /* compactions of the column and row storage (new arrays) */
} Act;

static void lst_ins(int *head, int *next, int *prev, int k, int j) { next[j] = head[k]; prev[j] = -1; if (head[k] >= 0) prev[head[k]] = j; head[k] = j; }
static void lst_del(int *head, int *next, int *prev, int k, int j) {
    if (prev[j] >= 0) next[prev[j]] = next[j]; else head[k] = next[j];
    if (next[j] >= 0) prev[next[j]] = prev[j];
}
static void col_compact(Act *A, int extra) {
    long tot = 0;
    for (int j = 0; j < A->m; j++) if (A->cact[j]) tot += A->cl[j] + 2;
    long cap = 2 * tot + extra + 4 * (long)A->m + 16;
    if (cap < A->ccap) cap = A->ccap;
    int *ni = xmalloc(sizeof(int) * cap); double *nv = xmalloc(sizeof(double) * cap);
    int e = 0;
    for (int j = 0; j < A->m; j++) {
        if (!A->cact[j]) { A->cs[j] = 0; A->cc[j] = 0; continue; }
        memcpy(ni + e, A->ci + A->cs[j], sizeof(int) * A->cl[j]); memcpy(nv + e, A->cv + A->cs[j], sizeof(double) * A->cl[j]);
        A->cs[j] = e; A->cc[j] = A->cl[j] + 2; e += A->cc[j];
    }
    free(A->ci); free(A->cv); A->ci = ni; A->cv = nv; A->cend = e; A->ccap = (int)cap; A->nccomp++;
}
static void col_reserve(Act *A, int j, int need) {
    if (A->cl[j] + need <= A->cc[j]) return;
    const int nc = 2 * (A->cl[j] + need) + 4;
    if ((long)A->cend + nc > A->ccap) col_compact(A, nc);
    memmove(A->ci + A->cend, A->ci + A->cs[j], sizeof(int) * A->cl[j]);
    memmove(A->cv + A->cend, A->cv + A->cs[j], sizeof(double) * A->cl[j]);
    A->cs[j] = A->cend; A->cc[j] = nc; A->cend += nc;
}
static void row_compact(Act *A, int extra) {
    long tot = 0;
    for (int i = 0; i < A->m; i++) if (A->ract[i]) tot += A->rl[i] + 2;
    long cap = 2 * tot + extra + 4 * (long)A->m + 16;
    if (cap < A->rcap) cap = A->rcap;
    int *ni = xmalloc(sizeof(int) * cap);
    int e = 0;
    for (int i = 0; i < A->m; i++) {
        if (!A->ract[i]) { A->rs[i] = 0; A->rc[i] = 0; A->rp[i] = 0; continue; }
        int k = 0;
        for (int p = A->rs[i]; p < A->rs[i] + A->rp[i]; p++) if (A->cact[A->ri[p]]) ni[e + k++] = A->ri[p];
        A->rp[i] = k; A->rs[i] = e; A->rc[i] = k + 2; e += A->rc[i];
    }
    free(A->ri); A->ri = ni; A->rend = e; A->rcap = (int)cap; A->nrcomp++;
}
static void row_reserve(Act *A, int i, int need) {
    if (A->rp[i] + need <= A->rc[i]) return;
    if (A->rp[i] > A->rl[i]) {      /* the entries of inactive columns out first, in place */
        int k = A->rs[i];
        for (int p = A->rs[i]; p < A->rs[i] + A->rp[i]; p++) if (A->cact[A->ri[p]]) A->ri[k++] = A->ri[p];
        A->rp[i] = k - A->rs[i];
        if (A->rp[i] + need <= A->rc[i]) return;
    }
    const int nc = 2 * (A->rp[i] + need) + 4;
    if ((long)A->rend + nc > A->rcap) row_compact(A, nc);
    memmove(A->ri + A->rend, A->ri + A->rs[i], sizeof(int) * A->rp[i]);
    A->rs[i] = A->rend; A->rc[i] = nc; A->rend += nc;
}
#ifdef SXLU_PROF     /* (a diagnostic build: counts of the pivot search's work, printed after each factorization that takes over a second) */
static long pf_calls, pf_colscan, pf_rowscan, pf_find, pf_cmax, pf_held, pf_upd, pf_rej;
#define PF(x) (x)
#else
#define PF(x) ((void)0)
#endif
static double col_max(Act *A, int j) {
    if (A->cmax[j] >= 0) return A->cmax[j];
    PF(pf_cmax += A->cl[j]);
    double mx = 0; const int s = A->cs[j], e = s + A->cl[j];
    for (int p = s; p < e; p++) { const double a = fabs(A->cv[p]); if (a > mx) mx = a; }
    return A->cmax[j] = mx;
}
static int col_find(const Act *A, int j, int i) {
    const int s = A->cs[j], e = s + A->cl[j];
    for (int p = s; p < e; p++) if (A->ci[p] == i) { PF(pf_find += p - s + 1); return p; }
    return -1;
}
/* column j (made inactive by the caller, for good) out of row i: by its count only, the entry staying in the pattern until
 * the row is compacted, and the readers skipping inactive columns (24 October 2026: the search of the row for j was half of
 * square41's time, LP, rows of thousands of entries after its dense columns) */
static void row_remove(Act *A, int i, int j) {
    A->rl[i]--;
}

/* Markowitz search: returns 1 and (r, c) or 0 when no acceptable pivot remains */
static int find_pivot(Act *A, double u, int *pr, int *pc) {
    long best = -1; double bestv = 0; int br = -1, bc = -1, nsearch = 0;
    const int lim = 4;
    PF(pf_calls++);
    /* (23 October 2026) at most 8 rows of a count examined without an acceptable entry (all of them below the threshold of
     * their column), then the next count: on a singular or nearly singular basis such rows stay in the lists and were
     * searched again at every pivot, each entry with a search of its column (chromaticindex1024-7, LP: the crossover's
     * start basis, 12,451 columns replaced, 121 million column maxima, 6.7 s; with the cap 0.8 s, the problem 8.9 -> 2.7
     * s; chromaticindex512-7 2.2 -> 1.1 s; the dual simplex method on dfl001, pilot87, sing44 the same). A column always
     * has an acceptable entry (its largest), so the search still ends. BRISK_SXLUROWLIM: the cap (0: none) */
    static int rowlim = -1; if (rowlim < 0) { const char *e = getenv("BRISK_SXLUROWLIM"); rowlim = e ? atoi(e) : 8; }
    /* (17 November 2026) a row whose search found no acceptable entry is not searched again while that stays so: its flag
     * is cleared when the row changes (an elimination updates it, a column leaves it or comes back: where it re-enters the
     * count lists), and it lapses when the largest entry of one of its columns has fallen since (the elimination's column
     * update finds the new largest entry in its own pass and stamps the column with the step; the flag holds the step of the
     * failed search, and a check of the row's columns' stamps, one lookup an entry, replaces the search of each column;
     * clearing the rows of a column at each fall cost qap15 and nug08-3rd, LP, a quarter of their time). A flagged row takes the same steps of the search as its failed scan, so the pivots and the factors
     * are those of before, bit for bit. Each entry of a row is found in its column by a search of the column, so such a row
     * cost its length times its columns' at every pivot: the crossover's start basis on Linf_520c (LP), 11,153 active rows
     * for 5,000 columns, the rows left over all small against their columns' largest entries, 1e9 entries searched a pivot,
     * the factorization 52 s. (A first version kept the flag when a column's largest entry fell: other pivots, worse factors,
     * datt256 (LP) 14.6 s -> beyond 600 s.) BRISK_SXLUROWSKIP=0: every row scanned */
    static int rowskip = -1; if (rowskip < 0) { const char *e = getenv("BRISK_SXLUROWSKIP"); rowskip = !(e && atoi(e) == 0); }
    for (int k = 1; k <= A->kmax; k++) {
        for (int j = A->chead[k], jn; j >= 0; j = jn) {
            jn = A->cnext[j];
            const double cm = col_max(A, j);
            const int s = A->cs[j], e = s + A->cl[j];
            if (cm < A->ptol || cm < A->canc * A->cmax0[j]) {
                /* (22 October 2026) no entry can ever be its pivot (eliminations only shrink what is left of it): out of
                 * the active matrix at once; a logical takes its position at the end. Left in, it was searched again at
                 * every pivot: qap15's crossover start (1,781 such columns of 6,330) took 0.9 s to factorize */
                lst_del(A->chead, A->cnext, A->cprev, A->cl[j], j);
                for (int p = s; p < e; p++) {
                    const int i = A->ci[p];
                    lst_del(A->rhead, A->rnext, A->rprev, A->rl[i], i);
                    row_remove(A, i, j);
                    lst_ins(A->rhead, A->rnext, A->rprev, A->rl[i], i); A->rfl[i] = 0;
                }
                A->nrej++; A->nrejnz += A->cl[j]; PF(pf_rej++);
                A->cact[j] = 0; A->cl[j] = 0;
                continue;
            }
            PF(pf_colscan += e - s);
            for (int p = s; p < e; p++) {
                const double a = fabs(A->cv[p]);
                if (a < u * cm || a < A->ptol || a < A->canc * A->cmax0[j]) continue;
                const long mer = (long)(k - 1) * (A->rl[A->ci[p]] - 1);
                if (best < 0 || mer < best || (mer == best && a > bestv)) { best = mer; bestv = a; br = A->ci[p]; bc = j; }
            }
            if (best >= 0 && (best <= (long)(k - 1) * (k - 1) || ++nsearch >= lim)) goto done;
        }
        int nfail = 0;
        for (int i = A->rhead[k]; i >= 0; i = A->rnext[i]) {
            if (A->rfl[i]) {
                /* (the flag holds while no column of the row has had its largest entry fall since: then no acceptable entry, as
                 * its scan would find, and the same steps as a failed scan) */
                int held = 1; PF(pf_held += A->rp[i]);
                for (int p = A->rs[i], e = p + A->rp[i]; p < e; p++) { const int j = A->ri[p]; if (A->cact[j] && A->cdec[j] >= A->rfl[i]) { held = 0; break; } }
                if (!held) A->rfl[i] = 0;
            }
            if (A->rfl[i]) {
                if (rowlim > 0 && ++nfail >= rowlim) break;
                if (best >= 0 && (best <= (long)k * (k - 1) || ++nsearch >= lim)) goto done;
                continue;
            }
            const int s = A->rs[i], e = s + A->rp[i];
            int ok = 0; PF(pf_rowscan += e - s);
            for (int p = s; p < e; p++) {
                const int j = A->ri[p];
                if (!A->cact[j]) continue;
                const int q = col_find(A, j, i);
                const double a = fabs(A->cv[q]);
                if (a < u * col_max(A, j) || a < A->ptol || a < A->canc * A->cmax0[j]) continue;
                ok = 1;
                const long mer = (long)(k - 1) * (A->cl[j] - 1);
                if (best < 0 || mer < best || (mer == best && a > bestv)) { best = mer; bestv = a; br = i; bc = j; }
            }
            if (!ok && rowskip) { A->rfl[i] = A->step + 1; A->nfl++; }
            if (!ok && rowlim > 0 && ++nfail >= rowlim) break;
            if (best >= 0 && (best <= (long)k * (k - 1) || ++nsearch >= lim)) goto done;
        }
        if (best >= 0 && best <= (long)k * k) goto done;
    }
done:
    if (best < 0) return 0;
    *pr = br; *pc = bc; return 1;
}

/* the U entries recorded during the elimination: (row r pivoted, position j, value) */
typedef struct { int *r, *j; double *v; int n, cap; } Trip;
/* (the condition estimate of a factorization with the test of dependent columns: see sxlu_factor) the entries +-1 of the two
 * probe vectors for row i, fixed by the row's number, and the largest of a position's two sums */
#define ZC_C1(i) ((((unsigned)(i) * 2654435761u) >> 15 & 1u) ? 1.0 : -1.0)
#define ZC_C2(i) ((((unsigned)(i) * 2246822519u + 374761393u) >> 13 & 1u) ? 1.0 : -1.0)
#define ZC_S(sc, j) fmax(fabs((sc)[2 * (j)]), fabs((sc)[2 * (j) + 1]))
static void __attribute__((noinline)) trip_grow(Trip *T, long need) {
    long cap = 2 * (long)T->cap + 1024; if (cap < need) cap = need;
    T->cap = (int)cap; T->r = xrealloc(T->r, sizeof(int) * T->cap); T->j = xrealloc(T->j, sizeof(int) * T->cap); T->v = xrealloc(T->v, sizeof(double) * T->cap);
}
static inline void trip_add(Trip *T, int r, int j, double v) {
    if (T->n == T->cap) trip_grow(T, 0);
    T->r[T->n] = r; T->j[T->n] = j; T->v[T->n] = v; T->n++;
}
static void l_add(SxLU *F, int i, double v) {   /* to the column being built: lstart[nl] its start, lstart[nl + 1] its end */
    if (F->lstart[F->nl + 1] + 1 > F->lcap) { F->lcap = 2 * F->lcap + 1024; F->lidx = xrealloc(F->lidx, sizeof(int) * F->lcap); F->lval = xrealloc(F->lval, sizeof(double) * F->lcap); }
    const int p = F->lstart[F->nl + 1]++;
    F->lidx[p] = i; F->lval[p] = v;
}

/* (22 October 2026) a copy of a factorization with its updates (lpmodel.c: the state before a trial of bound changes,
 * restored without a new factorization); dst's arrays are freed first */
struct SxFws; static void fws_free(struct SxFws *W);
static void *dup_arr(const void *p, size_t bytes) { if (!p) return NULL; void *q = xmalloc(bytes); memcpy(q, p, bytes); return q; }
void sxlu_copy(SxLU *dst, const SxLU *src) {
    sxlu_free(dst);
    *dst = *src;
    dst->fws = NULL;      /* (the factorization's work arrays: its own, made at its first factorization) */
    const size_t m = (size_t)src->m, I = sizeof(int), D = sizeof(double);
    dst->stack = dup_arr(src->stack, I * (2 * m + 2)); dst->wmark = dup_arr(src->wmark, I * (m + 1)); dst->wlist = dup_arr(src->wlist, I * (m + 1));
    dst->wval = dup_arr(src->wval, D * (m + 1)); dst->dfs_pos = dup_arr(src->dfs_pos, I * (m + 1)); dst->dmark = dup_arr(src->dmark, m + 1);
    dst->lpos = dup_arr(src->lpos, I * (m + 1)); dst->lcs_row = dup_arr(src->lcs_row, I * (m + 1)); dst->lcl_row = dup_arr(src->lcl_row, I * (m + 1));
    dst->lrstart = dup_arr(src->lrstart, I * (m + 2)); dst->lrlen = dup_arr(src->lrlen, I * (m + 1)); dst->lrorder = dup_arr(src->lrorder, I * (m + 1));
    dst->dk_row = dup_arr(src->dk_row, I * (size_t)src->dk_n); dst->dk_lrpre = dup_arr(src->dk_lrpre, I * (size_t)src->dk_n); dst->dk_L = dup_arr(src->dk_L, D * (size_t)src->dk_n * (size_t)src->dk_n);
    dst->dk_upos = dup_arr(src->dk_upos, I * (m + 1)); dst->dk_ucpre = dup_arr(src->dk_ucpre, I * ((size_t)src->dk_n + 1)); dst->dk_urin = dup_arr(src->dk_urin, I * ((size_t)src->dk_n + 1));
    dst->lrow = dup_arr(src->lrow, I * (m + 1)); dst->lstart = dup_arr(src->lstart, I * (m + 2));
    dst->uordpos = dup_arr(src->uordpos, I * (m + 1)); dst->udiag = dup_arr(src->udiag, D * (m + 1)); dst->urecip = dup_arr(src->urecip, D * (m + 1)); dst->uzpos = dup_arr(src->uzpos, I * (m + 1));
    dst->ucs = dup_arr(src->ucs, I * (m + 1)); dst->ucl = dup_arr(src->ucl, I * (m + 1)); dst->ucc = dup_arr(src->ucc, I * (m + 1));
    dst->urs = dup_arr(src->urs, I * (m + 1)); dst->url = dup_arr(src->url, I * (m + 1)); dst->urc = dup_arr(src->urc, I * (m + 1));
    dst->lidx = dup_arr(src->lidx, I * (size_t)src->lcap); dst->lval = dup_arr(src->lval, D * (size_t)src->lcap);
    const size_t nlz = src->lstart ? (size_t)src->lstart[src->nl] + 1 : 0;
    dst->lridx = dup_arr(src->lridx, I * nlz); dst->lrval = dup_arr(src->lrval, D * nlz);
    dst->uord = dup_arr(src->uord, I * (size_t)src->ordcap); dst->uz = dup_arr(src->uz, I * (size_t)src->uzcap);
    dst->uci = dup_arr(src->uci, I * (size_t)src->ucap); dst->ucv = dup_arr(src->ucv, D * (size_t)src->ucap); dst->ucp = dup_arr(src->ucp, I * (size_t)src->ucap);
    dst->uri = dup_arr(src->uri, I * (size_t)src->urcap); dst->urv = dup_arr(src->urv, D * (size_t)src->urcap);
    dst->rpiv = dup_arr(src->rpiv, I * (size_t)src->rcapn); dst->rstart = dup_arr(src->rstart, I * ((size_t)src->rcapn + 1));
    dst->ridx = dup_arr(src->ridx, I * (size_t)src->rcap); dst->rval = dup_arr(src->rval, D * (size_t)src->rcap);
    dst->rthead = dup_arr(src->rthead, I * (m + 1)); dst->rtcnt = dup_arr(src->rtcnt, I * (m + 1));
    dst->rnext = dup_arr(src->rnext, I * (size_t)src->rcap); dst->reta = dup_arr(src->reta, I * (size_t)src->rcap);
    /* (1 November 2026) the sweep's bitmaps (kept zero between solves): fresh ones, not the source's (shared, they were freed
     * twice: lpmodel.c's trials, a saved factorization restored and freed; the re-solve interface's test aborted) */
    dst->ubm = src->ubm ? xcalloc(2 * m / 64 + 2, sizeof(unsigned long long)) : NULL;
    dst->ubs = src->ubs ? xcalloc(2 * m / 4096 + 2, sizeof(unsigned long long)) : NULL;
}
void sxlu_free(SxLU *F) {
    free(F->lrow); free(F->lstart); free(F->lidx); free(F->lval); free(F->lrstart); free(F->lridx); free(F->lrval); free(F->lpos);
    free(F->uord); free(F->uordpos); free(F->uz); free(F->uzpos); free(F->udiag); free(F->urecip); free(F->ucs); free(F->ucl); free(F->ucc); free(F->uci); free(F->ucp); free(F->ucv);
    free(F->urs); free(F->url); free(F->urc); free(F->uri); free(F->urv);
    free(F->rpiv); free(F->rstart); free(F->ridx); free(F->rval); free(F->rthead); free(F->rtcnt); free(F->rnext); free(F->reta);
    free(F->stack); free(F->wmark); free(F->wlist); free(F->wval); free(F->dfs_pos); free(F->dmark); free(F->ubm); free(F->ubs);
    free(F->lcs_row); free(F->lcl_row); free(F->lrorder); free(F->lrlen); fws_free(F->fws);
    free(F->dk_row); free(F->dk_lrpre); free(F->dk_L); free(F->dk_upos); free(F->dk_ucpre); free(F->dk_urin);
    memset(F, 0, sizeof *F);
}

/* the dense kernel: once the active matrix is dense, it is copied into a dense array (row-major) and factorized by
 * LU with partial pivoting, column by column; the pivots, the L columns and the U entries are recorded as in the
 * sparse elimination. A column without an entry above the absolute pivot tolerance is left (its position gets a
 * logical at the end, as in the sparse case). */
/* (25 October 2026) the dense kernel by blocks: LU with partial pivoting (the largest entry of the column, as below) on a
 * column-major copy, panels of SX_DENSE_NB columns factored column by column, then the block row by a triangular solve
 * and the trailing block by one product. The pivots, the L columns (the multipliers) and the U rows are recorded as by
 * the column kernel. Square active matrices only, and every pivot must pass the column kernel's tests (the absolute
 * tolerance, the cancellation test); otherwise 0 is returned and the column kernel factorizes, skipping the columns
 * without a pivot as before. The column kernel's rank-one updates of a row-major array cost n^3/3 multiply-adds without
 * blocking: 31 ms for qap15's active matrix of 638 (LP, the crossover), which kept the switch to it late. */
#ifndef BLAS_PREFIX
#define BLAS_PREFIX
#endif
#define SXL_CAT2(a, b) a##b
#define SXL_CAT(a, b) SXL_CAT2(a, b)
#define SXL_BL(name) SXL_CAT(BLAS_PREFIX, name)
void SXL_BL(dgemm_)(const char *, const char *, const int *, const int *, const int *, const double *, const double *, const int *,
                    const double *, const int *, const double *, double *, const int *);
void SXL_BL(dtrsm_)(const char *, const char *, const char *, const char *, const int *, const int *, const double *, const double *,
                    const int *, double *, const int *);
void SXL_BL(dtrsv_)(const char *, const char *, const char *, const int *, const double *, const int *, double *, const int *);
void SXL_BL(dgemv_)(const char *, const int *, const int *, const double *, const double *, const int *, const double *, const int *,
                    const double *, double *, const int *);
/* (24 November 2026) The dense block of L solved as a dense triangle. The blocked dense kernel factorizes the remainder of
 * the elimination in a dense array and then records its multipliers as columns of L like any others; the solves that
 * sweep all of L (a right-hand side expected dense) then go through that block entry by entry with an indirect address
 * each, 1.6 ns an entry. Kept as the dense array it was computed in, the block is solved by one triangular solve on a
 * gathered vector (dtrsv, and a product for the rows without a pivot), several times faster for the same operations. The
 * columns of L before the block do not touch its pivots' columns, and its rows are the last in the elimination, so the
 * sweep is: the columns before the block, the block, the columns after it (none in general); backward: the block
 * first, then each of its rows' entries before the block, then the earlier rows as before. The searches from a sparse
 * right-hand side use the sparse lists, which stay complete. a2864-99blp (LP: a dense block of several thousand in the
 * crossover's bases, every solve a full sweep): see TRICKS. BRISK_SXLUDKL=0: without; =n: from a block of n (default 256) */
static double dk_fl_, dk_n_; static long dk_calls_;      /* (a diagnostic, printed with BRISK_SXFTPARTS: the dense block's solves, their operations, the blocks' orders) */
/* (24 November 2026) The same for U, whose block the dense array holds above its diagonal. U changes with the basis: the update
 * takes the leaving pivot's column and row out of U and appends the entering column as the last pivot. For a pivot of the block
 * that is one row and one column of the array set to zero (and a unit diagonal); nothing is ever added to the block. The
 * block's pivots stay next to each other in the order, after the pivots that were there before it and before those the updates
 * append, so a sweep solves the block in one triangular solve when it reaches it, and for each of its pivots sweeps only the
 * entries outside the block: of its column those in rows before the block (kept at the head of the column's list), of its row
 * those in appended columns (kept at the tail of the row's list); the lists of the block's pivots lose entries in place, the
 * order of the rest kept. BRISK_SXLUDKU=0: without */
static int dku_on(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_SXLUDKU"); v = e_ ? atoi(e_) : 1; } return v; }
static int dku_in_; static double dku_maxd_; static long dku_nchk_;   /* (test, BRISK_SXLUDKU=2, one thread: every sweep with the block compared with the solve without) */
static int dkh_on(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_SXLUDKH"); v = e_ ? atoi(e_) : 1; } return v; }     /* (a test switch: 0, the searches go through the dense block entry by entry) */
static int dkl_min(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_SXLUDKL"); v = e_ ? atoi(e_) : 256; if (v <= 0) v = 2000000000; } return v; }
#define SX_DENSE_NB 128      /* (10 November 2026) the panel's columns: 128 from 2,048 active (a rank-48 update of a large trailing
                                matrix is bound by memory), 48 below (a block narrower than the panel is factored by the panel's
                                unblocked loop alone: supportcase34, LP, 1.11 -> 1.27 s with 128 throughout) */
/* (10 November 2026) the dense kernel's parallel blocks: not inside another parallel region (the race's jobs run the simplex
 * method on one thread of their own) */
static int dense_par(void) {
#ifdef _OPENMP
    return !omp_in_parallel() && omp_get_max_threads() > 1;
#else
    return 0;
#endif
}
static int dense_kernel_blocked(SxLU *F, Act *A, Trip *T, int *rowof, int *prow, double *pval, int *np) {
    const int m = A->m;
    int n = 0, nc = 0;
    /* (1 December 2026) only the active rows that have an entry in an active column: the crossover's start basis from more
     * inside columns than rows is factorized with empty rows added (sxlu_factor's caller in crossover_push), and those
     * rows have no part in the dense array; they stay active, as rows left without a pivot do */
    char *rhas = xcalloc((size_t)m + 1, 1);
    for (int j = 0; j < m; j++) if (A->cact[j]) { nc++; for (int p = A->cs[j]; p < A->cs[j] + A->cl[j]; p++) rhas[A->ci[p]] = 1; }
    for (int i = 0; i < m; i++) n += A->ract[i] != 0 && rhas[i];
    /* (25 November 2026) n rows and nc columns, not only a square active matrix: the array has n rows and max(n, nc)
     * columns; the columns left without a pivot go to the end as in a singular square one (with fewer columns than rows
     * the rows left over stay active for their logicals, with more the columns left over do). The crossover's first
     * basis of bdry2 (LP) left 6,501 rows and 6,499 columns: the kernel declined, and the column kernel took 33.8 s
     * of a factorization of 60 s. */
    if (n == 0 || nc == 0) { if (getenv("SXDBG") && atoi(getenv("SXDBG")) > 1) printf("    [the blocked dense kernel declined: %d active rows, %d columns]\n", n, nc); free(rhas); return 0; }
    const int ncd = nc > n ? nc : n;
    int *rid = xmalloc(sizeof(int) * (n + 1)), *cid = xmalloc(sizeof(int) * ((size_t)ncd + 1)), *rmap = xmalloc(sizeof(int) * (m + 1)), *perm = xmalloc(sizeof(int) * (n + 1));
    int k = 0;
    for (int i = 0; i < m; i++) { rmap[i] = -1; if (A->ract[i] && rhas[i]) { rmap[i] = k; rid[k++] = i; } }
    free(rhas);
    k = 0; for (int j = 0; j < m; j++) if (A->cact[j]) cid[k++] = j;
    struct timespec tdk0_; clock_gettime(CLOCK_MONOTONIC, &tdk0_);
    double *D = brisk_try_calloc((size_t)n * ncd > 0 ? (size_t)n * ncd : 1, sizeof(double));
    if (!D) { free(rid); free(cid); free(rmap); free(perm); return -1; }      /* (the array does not fit in memory: the caller goes on with the sparse elimination) */
    #define DE(i, j) D[(size_t)(j) * n + (i)]
    for (int jj = 0; jj < nc; jj++) { const int j = cid[jj]; for (int p = A->cs[j]; p < A->cs[j] + A->cl[j]; p++) DE(rmap[A->ci[p]], jj) = A->cv[p]; }
    for (int i = 0; i < n; i++) perm[i] = i;
    int ok = 1, nce = nc;      /* (nce: the columns still active; a column without a pivot goes to the end, as the column kernel
                                * skips it: left active, its position a logical later) */
    const double mone = -1.0, one = 1.0;
    int piv_rows[SX_DENSE_NB];
    const int NB = n >= 2048 ? SX_DENSE_NB : 48;
    for (int k0 = 0; k0 < nce && ok; k0 += NB) {
        int kb = nce - k0 < NB ? nce - k0 : NB, k1 = k0 + kb;
        for (int j = k0; j < k1; j++) {
            int pr = -1; double best = 0;
            if (j >= n) { nce = j; k1 = j; kb = k1 - k0; break; }      /* (every row has its pivot: the columns left stay without one) */
            for (;;) {
                pr = -1; best = 0;
                for (int i = j; i < n; i++) { const double a = fabs(DE(i, j)); if (a > best) { best = a; pr = i; } }
                if (!(pr < 0 || best < A->ptol || best < A->canc * A->cmax0[cid[j]])) break;
                /* (10 November 2026) no pivot in this column (a singular active matrix: the crossover's start basis of the
                 * outside LP benchmark's regression LP E0000_5, 5,642 active, the column kernel took 18 s): it goes to the end
                 * and the last active column takes its place, after the panel's swaps and eliminations so far (the earlier
                 * panels' updates it has, from the trailing part); declined only when that column is inside the panel */
                const int last = nce - 1;
                if (last < k1) {
                    /* (the last active column inside the panel: it has the panel's swaps and eliminations already; the panel
                     * ends there) */
                    for (int i = 0; i < n; i++) { const double t = DE(i, j); DE(i, j) = DE(i, last); DE(i, last) = t; }
                    { const int t = cid[j]; cid[j] = cid[last]; cid[last] = t; }
                    nce--; k1 = nce; kb = k1 - k0;
                    if (j >= k1) break;
                    continue;
                }
                for (int i = 0; i < n; i++) { const double t = DE(i, j); DE(i, j) = DE(i, last); DE(i, last) = t; }
                { const int t = cid[j]; cid[j] = cid[last]; cid[last] = t; }
                nce--;
                double *col = &DE(0, j);
                for (int t = k0; t < j; t++) { const int a = t, b = piv_rows[t - k0]; if (a != b) { const double v = col[a]; col[a] = col[b]; col[b] = v; } }
                for (int t = k0; t < j; t++) { const double xt = col[t]; if (xt != 0) for (int i = t + 1; i < n; i++) col[i] -= DE(i, t) * xt; }
            }
            if (j >= k1) break;            /* (no active column left) */
            /* (10 November 2026) the swap within the panel's columns only; the other columns take the panel's swaps once
             * after it (below), column by column: a swap across all n columns of the column-major array was a strided pass
             * per pivot */
            if (pr != j) { for (int c = k0; c < k1; c++) { const double t = DE(j, c); DE(j, c) = DE(pr, c); DE(pr, c) = t; } const int t = perm[j]; perm[j] = perm[pr]; perm[pr] = t; }
            piv_rows[j - k0] = pr;
            const double rp = 1.0 / DE(j, j);
            for (int i = j + 1; i < n; i++) DE(i, j) *= rp;
            for (int c = j + 1; c < k1; c++) { const double ujc = DE(j, c); if (ujc != 0) for (int i = j + 1; i < n; i++) DE(i, c) -= DE(i, j) * ujc; }
        }
        if (!ok) break;
        {   /* the panel's swaps to the active columns before it and after it, in the panel's order */
            const int kbn = k1 - k0;
            #pragma omp parallel for schedule(static) if (n >= 1024 && dense_par())
            for (int c = 0; c < nce; c++) {
                if (c >= k0 && c < k1) continue;
                double *col = &DE(0, c);
                for (int t = 0; t < kbn; t++) { const int a = k0 + t, b = piv_rows[t]; if (a != b) { const double v = col[a]; col[a] = col[b]; col[b] = v; } }
            }
        }
        if (k1 >= nce) break;
        const int nr2 = n - k1, wc = nce - k1;
        /* (10 November 2026) the block row's solve and the trailing update by chunks of columns on the threads: each column's
         * arithmetic is that of one call (the same operations in the same order), so the result does not depend on the thread
         * count. A dense active matrix of 5,000 on one thread took 7.6 s (the outside LP benchmark's regression LP E0000_5,
         * its crossover's first factorization) */
        const int CH = 256, nch = (wc + CH - 1) / CH;
        #pragma omp parallel for schedule(static) if (wc >= 1024 && dense_par())
        for (int ch = 0; ch < nch; ch++) {
            const int c0 = k1 + ch * CH, w = nce - c0 < CH ? nce - c0 : CH;
            SXL_BL(dtrsm_)("L", "L", "N", "U", &kb, &w, &one, &DE(k0, k0), &n, &DE(k0, c0), &n);
            SXL_BL(dgemm_)("N", "N", &nr2, &w, &kb, &mone, &DE(k1, k0), &n, &DE(k0, c0), &n, &one, &DE(k1, c0), &n);
        }
    }
    if (!ok) { free(rid); free(cid); free(rmap); free(perm); free(D); return 0; }
    struct timespec tdk1_; clock_gettime(CLOCK_MONOTONIC, &tdk1_);
    const int dk_nl0_ = F->nl;
    for (int kk = 0; kk < nce; kk++) {      /* (the rows and columns left without a pivot stay active, as the column kernel leaves them) */
        const int r = rid[perm[kk]], c = cid[kk];
        const double piv = DE(kk, kk);
        int nl = 0;
        for (int i = kk + 1; i < n; i++) if (DE(i, kk) != 0) nl++;
        if (nl) {
            F->lrow[F->nl] = r; F->lstart[F->nl + 1] = F->lstart[F->nl];
            for (int i = kk + 1; i < n; i++) if (DE(i, kk) != 0) l_add(F, rid[perm[i]], DE(i, kk));
            F->nl++;
        }
        for (int jj = kk + 1; jj < nce; jj++) if (DE(kk, jj) != 0) trip_add(T, r, cid[jj], DE(kk, jj));
        F->factor_work += (double)(n - kk - 1) * (n - kk); F->factor_wd += (double)(n - kk - 1) * (n - kk);
        A->ract[r] = 0; A->cact[c] = 0;
        rowof[c] = r; prow[*np] = r; pval[*np] = piv; (*np)++;
    }
    #undef DE
    if (getenv("SXDBG") && atoi(getenv("SXDBG")) > 1) { struct timespec t2_; clock_gettime(CLOCK_MONOTONIC, &t2_);
        printf("    [the blocked dense kernel, wall: the copy and the factorization %.3f s, the factors recorded %.3f s]\n",
               (tdk1_.tv_sec - tdk0_.tv_sec) + 1e-9 * (tdk1_.tv_nsec - tdk0_.tv_nsec), (t2_.tv_sec - tdk1_.tv_sec) + 1e-9 * (t2_.tv_nsec - tdk1_.tv_nsec)); }
    if (n >= dkl_min() && nce > 0) {     /* (the array kept for the solves with L: see dkl_min) */
        F->dk_n = n; F->dk_nce = nce; F->dk_nl0 = dk_nl0_; F->dk_nl1 = F->nl; F->dk_nro = 0;
        F->dk_row = xmalloc(sizeof(int) * ((size_t)n + 1)); for (int i = 0; i < n; i++) F->dk_row[i] = rid[perm[i]];
        F->dk_L = D; D = NULL;
    }
    free(rid); free(cid); free(rmap); free(perm); free(D);
    return 1;
}
/* returns 1 when the active matrix was eliminated, 0 when its dense array does not fit in memory (nothing changed) */
static int dense_kernel(SxLU *F, Act *A, Trip *T, double u, int *rowof, int *prow, double *pval, int *np) {
    (void)u;
    { const int rb_ = dense_kernel_blocked(F, A, T, rowof, prow, pval, np); if (rb_ > 0) return 1; if (rb_ < 0) return 0; }
    const int m = A->m;
    int nr = 0, nc = 0;
    int *rid = xmalloc(sizeof(int) * (m + 1)), *cid = xmalloc(sizeof(int) * (m + 1)), *rmap = xmalloc(sizeof(int) * (m + 1));
    for (int i = 0; i < m; i++) { rmap[i] = -1; if (A->ract[i]) { rmap[i] = nr; rid[nr++] = i; } }
    for (int j = 0; j < m; j++) if (A->cact[j]) cid[nc++] = j;
    double *D = brisk_try_calloc((size_t)nr * nc > 0 ? (size_t)nr * nc : 1, sizeof(double));
    if (!D) { free(rid); free(cid); free(rmap); return 0; }
    for (int jj = 0; jj < nc; jj++) { const int j = cid[jj]; for (int p = A->cs[j]; p < A->cs[j] + A->cl[j]; p++) D[(size_t)rmap[A->ci[p]] * nc + jj] = A->cv[p]; }
    int *left = xmalloc(sizeof(int) * (nr + 1)); int nleft = nr;
    for (int k = 0; k < nr; k++) left[k] = k;
    int *lr = xmalloc(sizeof(int) * (nr + 1)); double *lv = xmalloc(sizeof(double) * (nr + 1));
    for (int jj = 0; jj < nc && nleft > 0; jj++) {
        int kb = -1; double best = 0;
        for (int k = 0; k < nleft; k++) { const double a = fabs(D[(size_t)left[k] * nc + jj]); if (a > best) { best = a; kb = k; } }
        if (kb < 0 || best < A->ptol || best < A->canc * A->cmax0[cid[jj]]) continue;
        const int ii = left[kb]; left[kb] = left[--nleft];
        const double *prw = D + (size_t)ii * nc;
        const double piv = prw[jj];
        /* L column */
        int nl = 0;
        for (int k = 0; k < nleft; k++) { const int i = left[k]; const double a = D[(size_t)i * nc + jj]; if (a != 0) { lr[nl] = i; lv[nl] = a / piv; nl++; } }
        if (nl) {
            F->lrow[F->nl] = rid[ii]; F->lstart[F->nl + 1] = F->lstart[F->nl];
            for (int k = 0; k < nl; k++) l_add(F, rid[lr[k]], lv[k]);
            F->nl++;
        }
        /* U row: the later columns */
        for (int kk = jj + 1; kk < nc; kk++) if (prw[kk] != 0) trip_add(T, rid[ii], cid[kk], prw[kk]);
        /* the update of the rows left */
        for (int k = 0; k < nl; k++) {
            double *row = D + (size_t)lr[k] * nc; const double l = lv[k];
            for (int kk = jj + 1; kk < nc; kk++) row[kk] -= l * prw[kk];
        }
        F->factor_work += (double)nl * (nc - jj); F->factor_wd += (double)nl * (nc - jj);
        const int r = rid[ii], c = cid[jj];
        A->ract[r] = 0; A->cact[c] = 0;
        rowof[c] = r; prow[*np] = r; pval[*np] = piv; (*np)++;
    }
    free(rid); free(cid); free(rmap); free(D); free(left); free(lr); free(lv);
    return 1;
}

/* ---------------------------------------------------------------- the block factorization of a large active matrix
 * (2 December 2026) The elimination above chooses each pivot by its counts (Markowitz) and updates sparse columns entry
 * by entry. On an active matrix that is large and not nearly triangular this costs far more than the factors need: the
 * crossover's start basis of bdry2 (LP of Mittelmann's set; active matrix 156,745) took 15 s and gave 41 million entries
 * of L and U, where an order found on the pattern alone needs 3.6e9 multiply-adds in dense blocks and 23 million entries.
 * The block factorization (a multifrontal method; Duff and Reid, "The multifrontal solution of unsymmetric sets of linear
 * equations", SIAM J. Sci. Stat. Comput. 5 (1984); the row matching first as in Duff and Koster, SIAM J. Matrix Anal.
 * Appl. 20 (1999), and the delayed pivots of Amestoy, Duff, L'Excellent and Koster's MUMPS, SIAM J. Matrix Anal. Appl. 23
 * (2001)):
 *  1. rows and columns are paired by a maximum matching that takes each column's large entries first; pair k is index k;
 *  2. the indices are ordered by AMD on the pattern of K + K' (K the active matrix with its rows in the columns' order),
 *     the elimination tree of that order is postordered, and consecutive indices with nested patterns form a block
 *     (supernode) with its list of later indices (the update list);
 *  3. each block is eliminated in a dense array (its front) whose rows and columns are the block's own and those of its
 *     update list: the entries of the active matrix that belong to it, plus what the blocks below it left for it. Pivots
 *     are taken in the block's columns among the block's rows with the usual tests (the absolute tolerance, the test of
 *     dependent columns, and the threshold u against the whole column of the front); the rest of the front goes to the
 *     block's parent in the tree;
 *  4. a column with no acceptable pivot among the block's rows goes to the parent with the rest (delayed), where more
 *     rows are complete; a column with no acceptable entry at all is left without a pivot, as the elimination above
 *     leaves it; a row of the block not used goes up as well and can serve any later column.
 * The factors are recorded in the same form as the elimination's (L columns, U triplets), in the order of the pivots.
 * The same arithmetic at any thread count: the threads only share columns of one block update among them. */
#ifdef HAVE_AMD
#include "amd/amd.h"
typedef struct {
    int N;                      /* the indices (row and column pairs), in elimination order */
    int *rw, *cl;               /* each index's row and basis position (-1: none) */
    int *cp, *ci; double *cx;   /* the active matrix by columns in these labels */
    int *rp, *rj, *rq;          /* by rows: the columns' labels and the places in cx */
    int ns, *sf, *sp, *sl, *snc; char *root;    /* the blocks: first index (ns + 1), update lists, children, no parent */
    double flops, lunz; int maxfront;
    int nun;                    /* pairs made without an entry on their diagonal */
} FkSym;
static void fk_free(FkSym *S) { free(S->rw); free(S->cl); free(S->cp); free(S->ci); free(S->cx); free(S->rp); free(S->rj); free(S->rq); free(S->sf); free(S->sp); free(S->sl); free(S->snc); free(S->root); memset(S, 0, sizeof *S); }
/* the matching: each unmatched column looks for a free row along alternating paths (depth first, with a look-ahead for
 * a free row among a column's own entries; the rows met by a search that failed can reach no free row later either and
 * are not visited again). mrow: the column of each row (-1: none). Returns the matched columns */
static int fk_match(int nc, int nr, const int *cp, const int *ci, int *mrow) {
    int *la = xmalloc(sizeof(int) * ((size_t)nc + 1)), *pos = xmalloc(sizeof(int) * ((size_t)nc + 1)), *stk = xmalloc(sizeof(int) * ((size_t)nc + 2)), *via = xmalloc(sizeof(int) * ((size_t)nc + 2));
    int *vis = xcalloc((size_t)nr + 1, sizeof(int)), *vl = xmalloc(sizeof(int) * ((size_t)nr + 1));
    char *cm = xcalloc((size_t)nc + 1, 1);
    int nm = 0;
    for (int r = 0; r < nr; r++) mrow[r] = -1;
    for (int c = 0; c < nc; c++) { la[c] = cp[c]; for (; la[c] < cp[c + 1]; la[c]++) if (mrow[ci[la[c]]] < 0) { mrow[ci[la[c]]] = c; cm[c] = 1; nm++; la[c]++; break; } }
    for (int c0 = 0; c0 < nc; c0++) {
        if (cm[c0]) continue;
        const int stamp = c0 + 1; int top = 0, nv = 0, done = 0;
        stk[0] = c0; pos[c0] = cp[c0];
        while (top >= 0) {
            const int c = stk[top]; int fr = -1;
            for (; la[c] < cp[c + 1]; la[c]++) if (mrow[ci[la[c]]] < 0) { fr = ci[la[c]++]; break; }
            if (fr >= 0) { mrow[fr] = c; for (int t = top; t >= 1; t--) mrow[via[t]] = stk[t - 1]; done = 1; break; }
            int adv = 0;
            for (; pos[c] < cp[c + 1]; pos[c]++) {
                const int r = ci[pos[c]];
                if (vis[r] == stamp || vis[r] < 0) continue;
                vis[r] = stamp; vl[nv++] = r;
                const int c2 = mrow[r]; pos[c]++; stk[++top] = c2; via[top] = r; pos[c2] = cp[c2]; adv = 1; break;
            }
            if (!adv) top--;
        }
        if (done) nm++; else for (int t = 0; t < nv; t++) vis[vl[t]] = -1;
    }
    free(la); free(pos); free(stk); free(via); free(vis); free(vl); free(cm);
    return nm;
}
/* the analysis. The active matrix: nkc columns (basis positions kpos, entries kp, ki (rows of the basis), kx; the entries
 * of each column are reordered here) and the nkr rows krow. Returns 0 when no order was found (AMD's error) */
static int fk_analyze(FkSym *S, int m, int nkc, const int *kpos, const int *kp, int *ki, double *kx, int nkr, const int *krow) {
    memset(S, 0, sizeof *S);
    const int nz = kp[nkc];
    int *rloc = xmalloc(sizeof(int) * ((size_t)m + 1));
    for (int i = 0; i < m; i++) rloc[i] = -1;
    for (int t = 0; t < nkr; t++) rloc[krow[t]] = t;
    /* each column's entries by decreasing size (Shell's sort; the order of equal sizes is fixed by the input) */
    for (int c = 0; c < nkc; c++) {
        const int s = kp[c], len = kp[c + 1] - s;
        for (int gap = len / 2; gap > 0; gap = gap == 2 ? 1 : (int)(gap / 2.2))
            for (int a = gap; a < len; a++) { const int r = ki[s + a]; const double v = kx[s + a], av = fabs(v); int b = a; while (b >= gap && fabs(kx[s + b - gap]) < av) { ki[s + b] = ki[s + b - gap]; kx[s + b] = kx[s + b - gap]; b -= gap; } ki[s + b] = r; kx[s + b] = v; }
    }
    int *li = xmalloc(sizeof(int) * ((size_t)nz + 1));      /* the rows as local numbers */
    char *rhas = xcalloc((size_t)nkr + 1, 1);
    for (int p = 0; p < nz; p++) { li[p] = rloc[ki[p]]; rhas[li[p]] = 1; }
    free(rloc);
    int *mrow = xmalloc(sizeof(int) * ((size_t)nkr + 1));
    const int nm = fk_match(nkc, nkr, kp, li, mrow);
    /* the indices before the order: the matched pairs by column, then the columns and the nonempty rows left, paired as
     * they come (such a pair has no entry on its diagonal: its column is delayed or left without a pivot) */
    int *oc = xmalloc(sizeof(int) * ((size_t)nkc + 1)), *orr = xmalloc(sizeof(int) * ((size_t)nkr + 1));
    for (int c = 0; c < nkc; c++) oc[c] = -1;
    for (int r = 0; r < nkr; r++) orr[r] = -1;
    int N = 0;
    { int *mc = xmalloc(sizeof(int) * ((size_t)nkc + 1)); for (int c = 0; c < nkc; c++) mc[c] = -1;
      for (int r = 0; r < nkr; r++) if (mrow[r] >= 0) mc[mrow[r]] = r;
      for (int c = 0; c < nkc; c++) if (mc[c] >= 0) { oc[c] = N; orr[mc[c]] = N; N++; }
      int c = 0, r = 0;
      for (;;) {
          while (c < nkc && oc[c] >= 0) c++;
          while (r < nkr && (orr[r] >= 0 || !rhas[r])) r++;
          if (c >= nkc && r >= nkr) break;
          if (c < nkc) oc[c++] = N;
          if (r < nkr) orr[r++] = N;
          N++;
      }
      free(mc); }
    const int nun_ = N - nm; free(mrow); free(rhas);
    /* more than a hundredth of the pairs without a matched entry (a structurally singular matrix): not for the fronts,
     * whose order assumes pivots on the pairs */
    if (nun_ > 0.01 * N) { free(li); free(oc); free(orr); return 0; }
    int *orw = xmalloc(sizeof(int) * ((size_t)N + 1)), *ocl = xmalloc(sizeof(int) * ((size_t)N + 1));      /* index -> local row, local column */
    for (int k = 0; k < N; k++) orw[k] = ocl[k] = -1;
    for (int c = 0; c < nkc; c++) ocl[oc[c]] = c;
    for (int r = 0; r < nkr; r++) if (orr[r] >= 0) orw[orr[r]] = r;
    /* AMD on the pattern in these indices (it orders the pattern of the matrix plus its transpose) */
    int *bp = xcalloc((size_t)N + 2, sizeof(int)), *bi = xmalloc(sizeof(int) * ((size_t)nz + 1)), *P = xmalloc(sizeof(int) * ((size_t)N + 1));
    { int e = 0; for (int k = 0; k < N; k++) { const int c = ocl[k]; if (c >= 0) for (int p = kp[c]; p < kp[c + 1]; p++) bi[e++] = orr[li[p]]; bp[k + 1] = e; } }
    double Control[AMD_CONTROL], Info[AMD_INFO]; amd_defaults(Control);
    const int st = amd_order(N, bp, bi, P, Control, Info);
    if (st != AMD_OK && st != AMD_OK_BUT_JUMBLED) { free(li); free(oc); free(orr); free(orw); free(ocl); free(bp); free(bi); free(P); return 0; }
    int *l1 = xmalloc(sizeof(int) * ((size_t)N + 1));       /* index -> its place in AMD's order */
    for (int k = 0; k < N; k++) l1[P[k]] = k;
    /* the elimination tree of that order (Liu's algorithm with path compression), from each place's smaller neighbours */
    int *lp = xcalloc((size_t)N + 2, sizeof(int)), *ll = xmalloc(sizeof(int) * ((size_t)nz + 1));
    for (int k = 0; k < N; k++) for (int p = bp[k]; p < bp[k + 1]; p++) { const int a = l1[k], b = l1[bi[p]]; if (a != b) lp[(a > b ? a : b) + 1]++; }
    for (int k = 0; k < N; k++) lp[k + 1] += lp[k];
    { int *w = xmalloc(sizeof(int) * ((size_t)N + 1)); memcpy(w, lp, sizeof(int) * (size_t)N);
      for (int k = 0; k < N; k++) for (int p = bp[k]; p < bp[k + 1]; p++) { const int a = l1[k], b = l1[bi[p]]; if (a != b) { if (a > b) ll[w[a]++] = b; else ll[w[b]++] = a; } }
      free(w); }
    int *par = xmalloc(sizeof(int) * ((size_t)N + 1)), *anc = xmalloc(sizeof(int) * ((size_t)N + 1));
    for (int j = 0; j < N; j++) {
        par[j] = -1; anc[j] = -1;
        for (int p = lp[j]; p < lp[j + 1]; p++) {
            int r = ll[p];
            while (anc[r] != -1 && anc[r] != j) { const int t = anc[r]; anc[r] = j; r = t; }
            if (anc[r] == -1) { anc[r] = j; par[r] = j; }
        }
    }
    free(lp); free(ll);
    /* its postorder (the children of a node in increasing order) */
    int *head = xmalloc(sizeof(int) * ((size_t)N + 1)), *next = xmalloc(sizeof(int) * ((size_t)N + 1)), *l2 = xmalloc(sizeof(int) * ((size_t)N + 1));
    for (int j = 0; j < N; j++) head[j] = -1;
    for (int j = N - 1; j >= 0; j--) if (par[j] >= 0) { next[j] = head[par[j]]; head[par[j]] = j; }
    { int k = 0, top; int *stk = anc;
      for (int rt = 0; rt < N; rt++) {
          if (par[rt] >= 0) continue;
          top = 0; stk[0] = rt;
          while (top >= 0) { const int j = stk[top], c = head[j]; if (c >= 0) { head[j] = next[c]; stk[++top] = c; } else { l2[j] = k++; top--; } }
      } }
    /* the final labels */
    S->N = N; S->nun = nun_;
    S->rw = xmalloc(sizeof(int) * ((size_t)N + 1)); S->cl = xmalloc(sizeof(int) * ((size_t)N + 1));
    int *lab = P;       /* index -> final label (P is free now) */
    for (int k = 0; k < N; k++) lab[k] = l2[l1[k]];
    int *parent = xmalloc(sizeof(int) * ((size_t)N + 1));
    for (int j = 0; j < N; j++) parent[l2[j]] = par[j] < 0 ? -1 : l2[par[j]];
    for (int k = 0; k < N; k++) { S->rw[lab[k]] = orw[k] >= 0 ? krow[orw[k]] : -1; S->cl[lab[k]] = ocl[k] >= 0 ? kpos[ocl[k]] : -1; }
    S->cp = xcalloc((size_t)N + 2, sizeof(int)); S->ci = xmalloc(sizeof(int) * ((size_t)nz + 1)); S->cx = xmalloc(sizeof(double) * ((size_t)nz + 1));
    S->rp = xcalloc((size_t)N + 2, sizeof(int)); S->rj = xmalloc(sizeof(int) * ((size_t)nz + 1)); S->rq = xmalloc(sizeof(int) * ((size_t)nz + 1));
    for (int k = 0; k < N; k++) if (ocl[k] >= 0) S->cp[lab[k] + 1] = kp[ocl[k] + 1] - kp[ocl[k]];
    for (int k = 0; k < N; k++) S->cp[k + 1] += S->cp[k];
    for (int k = 0; k < N; k++) { const int c = ocl[k]; if (c < 0) continue; int e = S->cp[lab[k]]; for (int p = kp[c]; p < kp[c + 1]; p++) { const int i = lab[orr[li[p]]]; S->ci[e] = i; S->cx[e] = kx[p]; e++; S->rp[i + 1]++; } }
    for (int k = 0; k < N; k++) S->rp[k + 1] += S->rp[k];
    { int *w = l1; memcpy(w, S->rp, sizeof(int) * (size_t)N);
      for (int j = 0; j < N; j++) for (int p = S->cp[j]; p < S->cp[j + 1]; p++) { const int q = w[S->ci[p]]++; S->rj[q] = j; S->rq[q] = p; } }
    free(li); free(oc); free(orr); free(orw); free(ocl); free(bp); free(bi); free(l1); free(l2); free(par);
    /* the blocks and their update lists: the pattern of column j of the factor is its later neighbours and the patterns
     * of its children in the tree; j joins the block of j - 1 when j is the parent of j - 1 and adds nothing to its pattern */
    for (int j = 0; j < N; j++) head[j] = -1;
    for (int j = N - 1; j >= 0; j--) if (parent[j] >= 0) { next[j] = head[parent[j]]; head[parent[j]] = j; }
    int *mark = anc, *tmp = xmalloc(sizeof(int) * ((size_t)N + 1)), *snof = xmalloc(sizeof(int) * ((size_t)N + 1));
    for (int j = 0; j < N; j++) mark[j] = -1;
    S->sf = xmalloc(sizeof(int) * ((size_t)N + 2)); S->sp = xmalloc(sizeof(int) * ((size_t)N + 2));
    int slcap = 4 * N + 1024; S->sl = xmalloc(sizeof(int) * (size_t)slcap);
    int ns = 0; S->sp[0] = 0;
    for (int j = 0; j < N; j++) {
        int cnt = 0;
        mark[j] = j;
        for (int p = S->cp[j]; p < S->cp[j + 1]; p++) { const int i = S->ci[p]; if (i > j && mark[i] != j) { mark[i] = j; tmp[cnt++] = i; } }
        for (int p = S->rp[j]; p < S->rp[j + 1]; p++) { const int i = S->rj[p]; if (i > j && mark[i] != j) { mark[i] = j; tmp[cnt++] = i; } }
        for (int c = head[j]; c >= 0; c = next[c]) { const int s = snof[c]; for (int t = S->sp[s]; t < S->sp[s + 1]; t++) { const int i = S->sl[t]; if (mark[i] != j) { mark[i] = j; tmp[cnt++] = i; } } }
        if (j > 0 && parent[j - 1] == j && cnt == S->sp[ns] - S->sp[ns - 1] - 1) {
            memcpy(S->sl + S->sp[ns - 1], tmp, sizeof(int) * (size_t)cnt); S->sp[ns] = S->sp[ns - 1] + cnt; snof[j] = ns - 1;
        } else {
            if ((long)S->sp[ns] + cnt > slcap) { slcap = (int)fmin(2.0e9, 2.0 * slcap + cnt); S->sl = xrealloc(S->sl, sizeof(int) * (size_t)slcap); }
            memcpy(S->sl + S->sp[ns], tmp, sizeof(int) * (size_t)cnt); S->sf[ns] = j; S->sp[ns + 1] = S->sp[ns] + cnt; snof[j] = ns; ns++;
        }
    }
    S->sf[ns] = N; S->ns = ns;
    S->snc = xcalloc((size_t)ns + 1, sizeof(int)); S->root = xcalloc((size_t)ns + 1, 1);
    for (int s = 0; s < ns; s++) {
        const int pj = parent[S->sf[s + 1] - 1];
        if (pj >= 0) S->snc[snof[pj]]++; else S->root[s] = 1;
        const int n1 = S->sf[s + 1] - S->sf[s], n2 = S->sp[s + 1] - S->sp[s];
        if (n1 + n2 > S->maxfront) S->maxfront = n1 + n2;
        for (int k = 0; k < n1; k++) { const double rem = n1 + n2 - k - 1; S->flops += rem * rem; S->lunz += 2 * rem + 1; }
    }
    free(head); free(next); free(anc); free(tmp); free(snof); free(parent); free(P);
    return 1;
}
/* the factorization. Returns 1; the columns it leaves without a pivot keep rowof < 0 and the rows it leaves stay active
 * (the caller gives them logicals), also after a stop request or the deadline (the blocks not reached are left) */
static int fk_numeric(SxLU *F, Act *A, Trip *T, const FkSym *S, double u, double ulow, int *rowof, int *prow, double *pval, int *np) {
    const int N = S->N;
    int *pos = xmalloc(sizeof(int) * ((size_t)N + 1));
    size_t wcap = 0; double *W = NULL; int icap = 0, *rowid = NULL, *colid = NULL, *rmp = NULL; char *ctype = NULL;
    size_t dcap = 0, dtop = 0, zcap = 0, ztop = 0; double *ds = NULL; int *zs = NULL;      /* the stack of what the blocks leave to their parents: values; sizes and labels */
    int nblk = 0, bcap = 0; size_t *bd = NULL, *bz = NULL;
    const double one = 1.0, mone = -1.0;
    unsigned chk = 0; int ndelay = 0, nrejc = 0;
    double wpred = 0, wact = 0;     /* the multiply-adds the order promised for the blocks done, and those made */
    int piv_rows[SX_DENSE_NB];
    for (int s = 0; s < S->ns; s++) {
        if ((F->stopf || F->deadline > 0) && (++chk & 15) == 0 && ((F->stopf && __atomic_load_n(F->stopf, __ATOMIC_ACQUIRE)) || (F->deadline > 0 && lu_now() > F->deadline))) break;
        const int f = S->sf[s], n1 = S->sf[s + 1] - f, n2 = S->sp[s + 1] - S->sp[s], nch = S->snc[s], isroot = S->root[s];
        const int *ul = S->sl + S->sp[s];
        int nor = 0, nd = 0;
        for (int b = nblk - nch; b < nblk; b++) { const int *h = zs + bz[b]; nor += h[2]; nd += h[3]; }
        const int nfc = n1 + nd, nc = nfc + n2, nfr = n1 + nor, nr = nfr + n2;
        if ((size_t)nr * nc > wcap) { wcap = (size_t)nr * nc + (wcap >> 1); free(W); W = brisk_try_malloc(sizeof(double) * wcap); if (!W) { wcap = 0; break; } }
        if (nr + nc > icap) { icap = 2 * (nr + nc) + 64; rowid = xrealloc(rowid, sizeof(int) * (size_t)icap); colid = xrealloc(colid, sizeof(int) * (size_t)icap); rmp = xrealloc(rmp, sizeof(int) * (size_t)icap); ctype = xrealloc(ctype, (size_t)icap); }
        memset(W, 0, sizeof(double) * (size_t)nr * nc);
        #define FE(i, j) W[(size_t)(j) * nr + (i)]
        for (int t = 0; t < n1; t++) { pos[f + t] = t; rowid[t] = colid[t] = f + t; }
        for (int t = 0; t < n2; t++) { pos[ul[t]] = n1 + t; rowid[nfr + t] = colid[nfc + t] = ul[t]; }
        memset(ctype, 0, (size_t)nfc + 1);
        /* the block's entries of the active matrix: its columns from the block's first row on, its rows beyond the block */
        for (int t = 0; t < n1; t++) {
            const int k = f + t;
            for (int p = S->cp[k]; p < S->cp[k + 1]; p++) { const int i = S->ci[p]; if (i >= f) { const int q = pos[i]; FE(q < n1 ? q : q + nor, t) += S->cx[p]; } }
            for (int p = S->rp[k]; p < S->rp[k + 1]; p++) { const int j = S->rj[p]; if (j >= f + n1) FE(t, pos[j] + nd) += S->cx[S->rq[p]]; }
        }
        /* what the children left: their unused rows and delayed columns join the block's, the rest goes by label */
        { int no_ = n1, nd_ = n1;
          for (int b = nblk - nch; b < nblk; b++) {
              const int *h = zs + bz[b]; const int cr = h[0], cc = h[1], co = h[2], cd = h[3]; const int *rl = h + 4, *cl_ = rl + cr; const double *V = ds + bd[b];
              for (int i = 0; i < cr; i++) { if (i < co) { rowid[no_] = rl[i]; rmp[i] = no_++; } else { const int q = pos[rl[i]]; rmp[i] = q < n1 ? q : q + nor; } }
              for (int j = 0; j < cc; j++) {
                  int pc; if (j < cd) { colid[nd_] = cl_[j]; pc = nd_++; } else { const int q = pos[cl_[j]]; pc = q < n1 ? q : q + nd; }
                  double *dst = &FE(0, pc); const double *src = V + (size_t)j * cr;
                  for (int i = 0; i < cr; i++) dst[rmp[i]] += src[i];
              }
          }
          if (nch) { dtop = bd[nblk - nch]; ztop = bz[nblk - nch]; nblk -= nch; } }
        /* the elimination by panels: columns [npiv, nfcl) are still to try, [nfcl, nfc) are without a pivot here
         * (ctype 1: delayed to the parent, 2: left without a pivot) */
        int npiv = 0, nfcl = nfc;
        const int NB = nr >= 2048 ? SX_DENSE_NB : 48;
        while (npiv < nfcl && npiv < nfr) {
            const int k0 = npiv, kend = k0 + NB < nfcl ? k0 + NB : nfcl;
            int j = k0, pend = kend;
            while (j < pend && j < nfr) {
                double *col = &FE(0, j);
                int pr = -1, ty = 0; double best = 0, s1 = 0, s2 = 0;
                for (int i = j; i < nfr; i++) { const double a = fabs(col[i]); if (a > best) { best = a; pr = i; } }
                double call = best; for (int i = nfr; i < nr; i++) { const double a = fabs(col[i]); if (a > call) call = a; }
                const int c = S->cl[colid[j]];
                if (c < 0) ty = 2;
                else {
                    if (A->zc) {    /* (the condition estimate: this column's entries of U so far, those of this block included) */
                        s1 = A->sc[2 * c]; s2 = A->sc[2 * c + 1];
                        for (int i = 0; i < j; i++) if (col[i] != 0) { const int r_ = S->rw[rowid[i]]; s1 += col[i] * A->zc[2 * r_]; s2 += col[i] * A->zc[2 * r_ + 1]; }
                        A->cmax0[c] = fmax(A->cmax0[c], (1 + fmax(fabs(s1), fabs(s2))) * A->ginv);
                    }
                    const double cm0 = A->canc * A->cmax0[c];
                    if (call < A->ptol || call < cm0) ty = 2;
                    else if (pr < 0 || best < u * call || best < A->ptol || best < cm0) ty = isroot ? 2 : 1;
                }
                if (ty) {       /* no pivot: the column to the end of the panel (it has the panel's eliminations, as that end has) */
                    const int last = pend - 1;
                    if (j != last) { double *c2 = &FE(0, last); for (int i = 0; i < nr; i++) { const double t = col[i]; col[i] = c2[i]; c2[i] = t; } const int t = colid[j]; colid[j] = colid[last]; colid[last] = t; }
                    ctype[last] = (char)ty; pend--; continue;
                }
                if (pr != j) { for (int c2 = k0; c2 < kend; c2++) { const double t = FE(j, c2); FE(j, c2) = FE(pr, c2); FE(pr, c2) = t; } const int t = rowid[j]; rowid[j] = rowid[pr]; rowid[pr] = t; }
                piv_rows[j - k0] = pr;
                const double piv = col[j];
                if (A->zc) { const int r_ = S->rw[rowid[j]]; A->zc[2 * r_] = (ZC_C1(r_) - s1) / piv; A->zc[2 * r_ + 1] = (ZC_C2(r_) - s2) / piv; }
                for (int i = j + 1; i < nr; i++) col[i] /= piv;
                for (int c2 = j + 1; c2 < kend; c2++) { double *cc = &FE(0, c2); const double ujc = cc[j]; if (ujc != 0) for (int i = j + 1; i < nr; i++) cc[i] -= col[i] * ujc; }
                j++;
            }
            const int k1 = j, kb = k1 - k0;
            if (kb > 0) {
                /* the panel's row exchanges in the other columns, then their block row and the rest of them */
                const int wc = nc - kend, nr2 = nr - k1;
                const int big = (double)kb * wc * nr >= 32768.0;
                #pragma omp parallel for schedule(static) if (big && nr >= 1024 && dense_par())
                for (int c2 = 0; c2 < nc; c2++) {
                    if (c2 >= k0 && c2 < kend) continue;
                    double *cc = &FE(0, c2);
                    for (int t = 0; t < kb; t++) { const int a = k0 + t, b = piv_rows[t]; if (a != b) { const double v = cc[a]; cc[a] = cc[b]; cc[b] = v; } }
                }
                if (wc > 0 && !big) {
                    for (int c2 = kend; c2 < nc; c2++) { double *cc = &FE(0, c2); for (int t = k0; t < k1; t++) { const double x = cc[t]; if (x != 0) { const double *lc = &FE(0, t); for (int i = t + 1; i < nr; i++) cc[i] -= lc[i] * x; } } }
                } else if (wc > 0) {
                    const int CH = 256, nchk = (wc + CH - 1) / CH;
                    #pragma omp parallel for schedule(static) if (wc >= 1024 && dense_par())
                    for (int ch = 0; ch < nchk; ch++) {
                        const int c0 = kend + ch * CH, w = nc - c0 < CH ? nc - c0 : CH;
                        SXL_BL(dtrsm_)("L", "L", "N", "U", &kb, &w, &one, &FE(k0, k0), &nr, &FE(k0, c0), &nr);
                        if (nr2 > 0) SXL_BL(dgemm_)("N", "N", &nr2, &w, &kb, &mone, &FE(k1, k0), &nr, &FE(k0, c0), &nr, &one, &FE(k1, c0), &nr);
                    }
                }
            }
            /* the columns the panel left without a pivot: to the end of the columns still to try (every column has all
             * the eliminations now) */
            for (int q = kend - 1; q >= pend; q--) {
                nfcl--;
                if (q != nfcl) { double *a = &FE(0, q), *b = &FE(0, nfcl); for (int i = 0; i < nr; i++) { const double t = a[i]; a[i] = b[i]; b[i] = t; } const int t = colid[q]; colid[q] = colid[nfcl]; colid[nfcl] = t; ctype[nfcl] = ctype[q]; ctype[q] = 0; }
            }
            npiv = k1;
        }
        for (int q = npiv; q < nfcl; q++) ctype[q] = isroot || nr == npiv ? 2 : 1;       /* (no row of the block left for them) */
        /* the factors of the block: L by columns in pivot order, then U by columns (each row's entries in the same order) */
        for (int kk = 0; kk < npiv; kk++) {
            const int r = S->rw[rowid[kk]], c = S->cl[colid[kk]]; const double *col = &FE(0, kk);
            int nl = 0; for (int i = kk + 1; i < nr; i++) nl += col[i] != 0;
            if (nl) { F->lrow[F->nl] = r; F->lstart[F->nl + 1] = F->lstart[F->nl]; for (int i = kk + 1; i < nr; i++) if (col[i] != 0) l_add(F, S->rw[rowid[i]], col[i]); F->nl++; }
            F->factor_work += (double)(nr - kk - 1) * (nc - kk - 1); F->factor_wf += (double)(nr - kk - 1) * (nc - kk - 1); wact += (double)(nr - kk - 1) * (nc - kk - 1);
            A->ract[r] = 0; A->cact[c] = 0;
            rowof[c] = r; prow[*np] = r; pval[*np] = col[kk]; (*np)++;
        }
        for (int jj = 1; jj < nc; jj++) {
            if (jj >= npiv && jj < nfc && ctype[jj] == 2) continue;
            const int cj = S->cl[colid[jj]], ke = jj < npiv ? jj : npiv; const double *col = &FE(0, jj);
            int any = 0;
            for (int kk = 0; kk < ke; kk++) { const double v = col[kk]; if (v == 0) continue; const int r = S->rw[rowid[kk]]; trip_add(T, r, cj, v); if (A->zc) { A->sc[2 * cj] += v * A->zc[2 * r]; A->sc[2 * cj + 1] += v * A->zc[2 * r + 1]; any = 1; } }
            if (any) A->cmax0[cj] = fmax(A->cmax0[cj], (1 + ZC_S(A->sc, cj)) * A->ginv);
        }
        for (int k = 0; k < n1; k++) { const double rem = n1 + n2 - k - 1; wpred += rem * rem; }
        if (u > ulow && wact > 2.0 * wpred + 1.0e6) u = ulow;
        for (int q = npiv; q < nfc; q++) if (ctype[q] == 2) { nrejc++; if (S->cl[colid[q]] >= 0) A->cact[S->cl[colid[q]]] = 0; } else ndelay++;
        /* the rest to the parent: the block's unused rows (those of the active matrix), then the update rows; the delayed
         * columns, then the update columns */
        if (!isroot) {
            int cr = 0, cc = 0, co = 0, cd = 0;
            for (int i = npiv; i < nfr; i++) if (S->rw[rowid[i]] >= 0) rmp[co++] = i;
            cr = co; for (int i = nfr; i < nr; i++) rmp[cr++] = i;
            for (int q = npiv; q < nfc; q++) cd += ctype[q] == 1;
            cc = cd + n2;
            if (ztop + 4 + cr + cc > zcap) { zcap = 2 * zcap + 4 + cr + cc + 1024; zs = xrealloc(zs, sizeof(int) * zcap); }
            if (dtop + (size_t)cr * cc > dcap) { dcap = dcap + (dcap >> 1) + (size_t)cr * cc + 4096; double *nds = brisk_try_realloc(ds, sizeof(double) * dcap); if (!nds) break; ds = nds; }
            if (nblk == bcap) { bcap = 2 * bcap + 64; bd = xrealloc(bd, sizeof(size_t) * (size_t)bcap); bz = xrealloc(bz, sizeof(size_t) * (size_t)bcap); }
            bd[nblk] = dtop; bz[nblk] = ztop; nblk++;
            int *h = zs + ztop; h[0] = cr; h[1] = cc; h[2] = co; h[3] = cd;
            for (int i = 0; i < cr; i++) h[4 + i] = rowid[rmp[i]];
            double *V = ds + dtop; int e = 0;
            for (int q = npiv; q < nc; q++) {
                if (q < nfc && ctype[q] != 1) continue;
                h[4 + cr + e] = colid[q];
                const double *col = &FE(0, q); double *dst = V + (size_t)e * cr;
                for (int i = 0; i < cr; i++) dst[i] = col[rmp[i]];
                e++;
            }
            ztop += 4 + cr + cc; dtop += (size_t)cr * cc;
        }
        #undef FE
    }
    if (getenv("SXDBG") && atoi(getenv("SXDBG")) > 1) printf("    [block factorization: %d blocks, %d columns delayed to a parent (counted at each), %d left without a pivot; %.3g multiply-adds for %.3g promised%s]\n", S->ns, ndelay, nrejc, wact, wpred, u > ulow ? "" : ", the threshold lowered");
    free(pos); free(W); free(rowid); free(colid); free(rmp); free(ctype); free(ds); free(zs); free(bd); free(bz);
    return 1;
}
/* the switches and the model of the times (seconds on one thread; only modelled times decide, never measured ones) */
static int fk_on(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_SXLUFRONT"); v = e_ ? atoi(e_) : 1; } return v; }
static int fk_min(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_SXLUFRONTMIN"); v = e_ ? atoi(e_) : 2000; } return v; }
/* the sparse elimination: a column update, and each entry it passes: 2.5 ns while the active matrix is small, 6 ns
 * above a million entries (12 MB of lists: every column comes from memory). Measured on bases of degme, bdry2, cont1
 * and cont11 (LPs): 1.8 to 3 ns an entry over whole eliminations, 9 ns (degme) and 4 ns (bdry2) in their first seconds */
#define FK_T_COL 5.0e-8
#define FK_T_SPARSE 2.5e-9
#define FK_T_SPARSE_BIG 6.0e-9
#define FK_BIG 1000000
#define FK_T_DENSE 4.0e-11      /* of the dense kernel */
#define FK_T_FRONT 1.0e-10      /* of the fronts */
#define FK_T_NZ 2.0e-8          /* an entry of L and U recorded from a front */
#define FK_T_IDX 5.0e-7         /* an index (the fronts' set-up) */
/* the threshold of the fronts' pivots: the elimination's (0.1 of the front's column) while the delays cost little, 0.01
 * (the value MUMPS uses with the same matching) from the block at which the fronts' multiply-adds have passed twice what
 * the order promised for the blocks done. A pivot refused in a front is not lost but delayed, which enlarges the
 * parent's front: at 0.1 throughout, a basis of dlr1 (LP; active matrix 425,890) had 47,814 delays and six times the
 * multiply-adds promised (3.8 s), at 0.01 seven delays (1.7 s). But 0.01 throughout costs accuracy where 0.1 costs
 * nothing: on a basis of cont11 (LP) the solves' error was 3e-6 at 0.01 against 7e-10 at 0.1, with 18 % more
 * multiply-adds than promised at 0.1 (bdry2: 6 %, degme: 27 %) */
#define FK_U 0.01
#define FK_T_AN(n, nz) (2.0e-7 * (n) + 1.0e-7 * (nz))      /* the analysis */
#endif
/* the columns set aside at the start of the elimination (positions defj) back into the active matrix: each column is
 * taken from A without its entries in the rows of logicals and singletons (in U already), updated by the L columns of the
 * elimination in their order (x_i -= l_ik x_r for the pivot row r of L column k); its entry in an eliminated row r is
 * then its U entry, those in the rows still active its active column */
static void defer_back(SxLU *F, Act *A, Trip *T, int m, const int *Ap, const int *Ai, const double *Ax, const int *var,
                       const char *rdone, const int *defj, int ndef, int *nca, long *nzact) {
    double *x = xcalloc((size_t)m + 1, sizeof(double));
    for (int t = 0; t < ndef; t++) {
        const int j = defj[t], v = var[j];
        for (int p = Ap[v]; p < Ap[v + 1]; p++) if (Ax[p] != 0 && !rdone[Ai[p]]) x[Ai[p]] = Ax[p];
        for (int k = 0; k < F->nl; k++) {
            const double xr = x[F->lrow[k]];
            if (xr == 0) continue;
            for (int q = F->lstart[k]; q < F->lstart[k + 1]; q++) x[F->lidx[q]] -= F->lval[q] * xr;
        }
        F->factor_work += m + F->lstart[F->nl];
        int cnt = 0;
        for (int i = 0; i < m; i++) if (x[i] != 0 && A->ract[i]) cnt++;
        /* (24 November 2026) active before its entries go into the rows: a compaction of the row file (row_reserve) keeps only the
         * entries of active columns, so one that came while the column was still marked inactive dropped the entries just
         * added to the rows before, and the rows' and the column's lists disagreed from then on (ISSUES 931) */
        A->cact[j] = 1;
        A->cl[j] = 0; col_reserve(A, j, cnt);
        for (int i = 0; i < m; i++) {
            if (x[i] == 0) continue;
            if (A->ract[i]) {
                const int q = A->cs[j] + A->cl[j]++;
                A->ci[q] = i; A->cv[q] = x[i];
                lst_del(A->rhead, A->rnext, A->rprev, A->rl[i], i);
                row_reserve(A, i, 1); A->ri[A->rs[i] + A->rp[i]++] = j; A->rl[i]++;
                lst_ins(A->rhead, A->rnext, A->rprev, A->rl[i], i); A->rfl[i] = 0;
            } else if (!rdone[i]) { trip_add(T, i, j, x[i]); if (A->zc) { A->sc[2 * j] += x[i] * A->zc[2 * i]; A->sc[2 * j + 1] += x[i] * A->zc[2 * i + 1]; } }
            x[i] = 0;
        }
        if (A->zc) A->cmax0[j] = fmax(A->cmax0[j], (1 + ZC_S(A->sc, j)) * A->ginv);
        A->cact[j] = 1; A->cmax[j] = -1;
        lst_ins(A->chead, A->cnext, A->cprev, A->cl[j], j);
        (*nca)++; *nzact += A->cl[j];
    }
    free(x);
}
/* (23 November 2026) the choice of a basis among many more candidate columns than rows (SxLU.lazy_rows > 0: the crossover's
 * start basis from all the variables inside their bounds, the rows beyond lazy_rows empty). With every candidate in the
 * active matrix, each pivot updates every candidate of its row, the dependent ones among them at every pivot until
 * nothing is left of them: datt256 (LP), 151,141 candidates for 9,860 rows, 5.7 s. Instead the candidates enter in
 * batches, the sparsest first: a batch of about twice the rows still to pivot is eliminated as a basis is; when it
 * has no pivot left, the next candidates are brought to the state of the elimination by a solve with the L columns
 * made so far (only the L columns their entries reach, in pivot order: a heap of column numbers), a candidate with
 * nothing left in the rows still to pivot (below the pivot tolerances, as find_pivot judges it) is dependent on the
 * columns pivoted and is dropped at once, and the others join the active matrix. When no row of the matrix is left
 * to pivot, the candidates not yet looked at need no work at all.
 * lazy_back brings candidates defj[*dpos..] back until `want` of them joined the active matrix; returns that number */
static inline void lz_push(int *h, int *nh, int k) { int c = (*nh)++; while (c > 0) { const int q = (c - 1) / 2; if (h[q] <= k) break; h[c] = h[q]; c = q; } h[c] = k; }
static inline int lz_pop(int *h, int *nh) {
    const int top = h[0], k = h[--(*nh)]; int c = 0;
    for (;;) { int q = 2 * c + 1; if (q >= *nh) break; if (q + 1 < *nh && h[q + 1] < h[q]) q++; if (h[q] >= k) break; h[c] = h[q]; c = q; }
    if (*nh > 0) h[c] = k;
    return top;
}
static int lazy_back(SxLU *F, Act *A, Trip *T, const int *Ap, const int *Ai, const double *Ax, const int *var, const char *rdone,
                     const int *defj, int *dpos, int ndef, int want, int *lcol, int *lsync, double *x, char *xm, int *tl, int *heap,
                     int *nca, long *nzact) {
    for (int k = *lsync; k < F->nl; k++) lcol[F->lrow[k]] = k;
    *lsync = F->nl;
    int live = 0;
    while (*dpos < ndef && live < want) {
        const int j = defj[(*dpos)++], v = var[j];
        int nt = 0, nh = 0; long work = 0;
        for (int p = Ap[v]; p < Ap[v + 1]; p++) {
            const int i = Ai[p];
            if (Ax[p] == 0 || rdone[i] || xm[i]) continue;
            x[i] = Ax[p]; xm[i] = 1; tl[nt++] = i;
            if (lcol[i] >= 0) lz_push(heap, &nh, lcol[i]);
        }
        while (nh > 0) {
            const int k = lz_pop(heap, &nh);
            const double xr = x[F->lrow[k]];
            if (xr == 0) continue;
            for (int q = F->lstart[k]; q < F->lstart[k + 1]; q++) {
                const int i = F->lidx[q];
                if (!xm[i]) { xm[i] = 1; tl[nt++] = i; if (lcol[i] >= 0) lz_push(heap, &nh, lcol[i]); }
                x[i] -= F->lval[q] * xr;
            }
            work += F->lstart[k + 1] - F->lstart[k];
        }
        F->factor_work += (double)(work + 2 * nt);
        int cnt = 0; double cm = 0;
        for (int z = 0; z < nt; z++) { const int i = tl[z]; if (x[i] != 0 && A->ract[i]) { cnt++; const double a = fabs(x[i]); if (a > cm) cm = a; } }
        if (A->zc) {    /* (the condition estimate: the column's entries in the rows pivoted by the elimination) */
            double s1 = A->sc[2 * j], s2 = A->sc[2 * j + 1];
            for (int z = 0; z < nt; z++) { const int i = tl[z]; if (!A->ract[i] && !rdone[i]) { s1 += x[i] * A->zc[2 * i]; s2 += x[i] * A->zc[2 * i + 1]; } }
            A->sc[2 * j] = s1; A->sc[2 * j + 1] = s2; A->cmax0[j] = fmax(A->cmax0[j], (1 + ZC_S(A->sc, j)) * A->ginv);
        }
        if (cm < A->ptol || cm < A->canc * A->cmax0[j]) {     /* dependent on the columns pivoted: never a pivot */
            for (int z = 0; z < nt; z++) { x[tl[z]] = 0; xm[tl[z]] = 0; }
            continue;
        }
        A->cact[j] = 1;        /* (before its entries go into the rows: see defer_back, ISSUES 931) */
        A->cl[j] = 0; col_reserve(A, j, cnt);
        for (int z = 0; z < nt; z++) {
            const int i = tl[z];
            if (x[i] != 0) {
                if (A->ract[i]) {
                    const int q = A->cs[j] + A->cl[j]++;
                    A->ci[q] = i; A->cv[q] = x[i];
                    lst_del(A->rhead, A->rnext, A->rprev, A->rl[i], i);
                    row_reserve(A, i, 1); A->ri[A->rs[i] + A->rp[i]++] = j; A->rl[i]++;
                    lst_ins(A->rhead, A->rnext, A->rprev, A->rl[i], i); A->rfl[i] = 0;
                } else if (!rdone[i]) trip_add(T, i, j, x[i]);
            }
            x[i] = 0; xm[i] = 0;
        }
        A->cact[j] = 1; A->cmax[j] = -1;
        lst_ins(A->chead, A->cnext, A->cprev, A->cl[j], j);
        (*nca)++; *nzact += A->cl[j]; live++;
    }
    return live;
}
/* (5 November 2026) the factorization's work arrays, kept between factorizations of the same dimension (SxLU.fws): the
 * arrays of the rows and positions, the active matrix's lists and storage, the U entries recorded. They were allocated,
 * zeroed and freed at every factorization, and most passes over them ran over all m rows and positions; on savsched1's
 * dual (LP, 247,801 rows) a factorization of the logicals' basis took 6-8 ms, more than half of it in allocation and
 * passes over rows that the logicals had already pivoted. Now the passes after the logicals run over the structural
 * positions and the rows left, and the passes over all rows that remain are plain fills. The same pivots, factors and
 * order of entries as before */
struct SxFws {
    int m;
    int *rowof, *sj, *apos, *arow, *cnt, *rptr, *rcnt, *rfill, *stk, *upos;
    double *pval;
    char *rdone, *umk;
    unsigned long long *bits;
    int *rj; long rjcap;
    int *bp, *bi, *apt; double *bx; long bcap;
    Trip T;
    /* the active matrix's arrays (Act), kept with their storage */
    int *cs, *cl, *cc, *rs, *rl, *rc, *rp, *chead, *cnext, *cprev, *rhead, *rnext, *rprev;
    double *cmax, *cmax0;
    char *cact, *ract; int *rfl, *cdec;
    int *ci, *ri; double *cv; long cicap, ricap;
};
static void fws_free(struct SxFws *W) {
    if (!W) return;
    free(W->rcnt); free(W->rfill); free(W->rowof); free(W->sj); free(W->apos); free(W->arow); free(W->cnt); free(W->rptr); free(W->stk); free(W->upos);
    free(W->pval); free(W->rdone); free(W->umk); free(W->bits); free(W->rj); free(W->bp); free(W->bi); free(W->bx); free(W->apt); free(W->T.r); free(W->T.j); free(W->T.v);
    free(W->cs); free(W->cl); free(W->cc); free(W->rs); free(W->rl); free(W->rc); free(W->rp); free(W->chead); free(W->cnext); free(W->cprev);
    free(W->rhead); free(W->rnext); free(W->rprev); free(W->cmax); free(W->cmax0); free(W->cact); free(W->ract); free(W->rfl); free(W->cdec); free(W->ci); free(W->ri); free(W->cv);
    free(W);
}
static struct SxFws *fws_get(SxLU *F, int m) {
    if (F->fws && F->fws->m == m) return F->fws;
    fws_free(F->fws);
    struct SxFws *W = xcalloc(1, sizeof *W);
    const size_t M = (size_t)m + 2;
    W->m = m;
    W->rcnt = xmalloc(sizeof(int) * M); W->rfill = xmalloc(sizeof(int) * M); W->rowof = xmalloc(sizeof(int) * M); W->sj = xmalloc(sizeof(int) * M);
    W->apos = xmalloc(sizeof(int) * M); W->arow = xmalloc(sizeof(int) * M); W->cnt = xmalloc(sizeof(int) * M); W->rptr = xmalloc(sizeof(int) * M);
    W->stk = xmalloc(sizeof(int) * M); W->upos = xmalloc(sizeof(int) * M); W->bp = xmalloc(sizeof(int) * M); W->apt = xmalloc(sizeof(int) * M);
    W->pval = xmalloc(sizeof(double) * M); W->rdone = xcalloc(M, 1); W->umk = xcalloc(M, 1);
    W->bits = xcalloc(M / 64 + 2, sizeof(unsigned long long));
    W->cs = xmalloc(sizeof(int) * M); W->cl = xmalloc(sizeof(int) * M); W->cc = xmalloc(sizeof(int) * M);
    W->rs = xmalloc(sizeof(int) * M); W->rl = xmalloc(sizeof(int) * M); W->rc = xmalloc(sizeof(int) * M); W->rp = xmalloc(sizeof(int) * M);
    W->chead = xmalloc(sizeof(int) * M); W->cnext = xmalloc(sizeof(int) * M); W->cprev = xmalloc(sizeof(int) * M);
    W->rhead = xmalloc(sizeof(int) * M); W->rnext = xmalloc(sizeof(int) * M); W->rprev = xmalloc(sizeof(int) * M);
    W->cmax = xmalloc(sizeof(double) * M); W->cmax0 = xmalloc(sizeof(double) * M); W->cact = xcalloc(M, 1); W->ract = xcalloc(M, 1); W->rfl = xcalloc(M, sizeof(int)); W->cdec = xcalloc(M, sizeof(int));
    F->fws = W;
    return W;
}
/* (a check for the tests, BRISK_SXUCPCHK=1) every kept position against the order, after a factorization and after each update */
static int ucp_chk_on(void) { static int v = -1; if (v < 0) v = getenv("BRISK_SXUCPCHK") != NULL; return v; }
static void ucp_check(const SxLU *F, const char *where) {
    for (int k = 0; k < F->nord; k++) { const int r = F->uord[k]; if (r < 0 || r >= F->m) continue;
        if (F->uordpos[r] != k) { fprintf(stderr, "[ucp] %s: row %d at position %d of the order, %d kept\n", where, r, k, F->uordpos[r]); exit(1); }
        for (int p = F->ucs[r]; p < F->ucs[r] + F->ucl[r]; p++) if (F->ucp[p] != F->uordpos[F->uci[p]] || F->ucp[p] >= k) { fprintf(stderr, "[ucp] %s: entry %d of the column of row %d (position %d): position %d kept, %d in the order\n", where, p - F->ucs[r], r, k, F->ucp[p], F->uordpos[F->uci[p]]); exit(1); } }
}
/* every entry's position again, after the order was renumbered */
static void ucp_rebuild(SxLU *F) {
    if (!F->ucp) return;
    /* (over the rows, not over the order: during an update the row whose column was just replaced is out of the order) */
    for (int r = 0; r < F->m; r++) for (int p = F->ucs[r]; p < F->ucs[r] + F->ucl[r]; p++) F->ucp[p] = F->uordpos[F->uci[p]];
}
/* (25 November 2026) A factorization made on the matrix with empty rows added (the rows from m on: each is pivoted by its
 * own logical and has no entry in L or U) becomes the factorization of the first m rows: those pivots leave the order.
 * Everything else is keyed by the pivot rows and holds none of them; the arrays keep their larger size. */
void sxlu_drop_empty_rows(SxLU *F, int m) {
    if (m >= F->m) return;
    int e = 0;
    for (int k = 0; k < F->nord; k++) { const int r = F->uord[k]; if (r >= m) continue; F->uord[e] = r; if (r >= 0) F->uordpos[r] = e; e++; }
    F->nord = e; F->m = m;
    ucp_rebuild(F);
}
#define SX_LU_GIVEBACK ((size_t)4 << 20)      /* (entries: arrays above it are given back before a new factorization) */
int sxlu_factor(SxLU *F, int m, int n, const int *Ap, const int *Ai, const double *Ax, int *var, int *out) {
    if (F->m != m) { const double pt = F->pivthr, pc = F->pivcanc, dl = F->deadline, sh = F->solves_hint; const volatile int *sf = F->stopf; const int lz = F->lazy_rows; sxlu_free(F); F->m = m; F->pivthr = pt; F->pivcanc = pc; F->solves_hint = sh; F->deadline = dl; F->stopf = sf; F->lazy_rows = lz; }   /* (the settings kept, the stop and the deadline too: ISSUES 884) */
    const double u = F->pivthr > 0 ? F->pivthr : 0.1, ptol = SX_PIVTOL;
    /* work arrays kept between factorizations */
    {   /* (a diagnostic: BRISK_SXLUDUMP=<file>) the basis of a factorization of 100,000 rows or more written as triplets
         * (row, basis position, value; the logicals as unit columns), the last one kept: for comparing the pivot order's fill
         * with other orders outside the solver */
        const char *df_ = getenv("BRISK_SXLUDUMP");
        /* (BRISK_SXLUDUMPMIN=rows: from that many rows, 100,000 by default; BRISK_SXLUDUMPMOST=1: not the last one but the
         * one with the most structural columns so far, the crossover's start basis as a rule) */
        static int dmin_ = -1, dmost_ = -1, dbest_ = -1; if (dmin_ < 0) { const char *e_ = getenv("BRISK_SXLUDUMPMIN"); dmin_ = e_ ? atoi(e_) : 100000; e_ = getenv("BRISK_SXLUDUMPMOST"); dmost_ = e_ ? atoi(e_) : 0; }
        int dns_ = 0; if (df_ && dmost_ && m >= dmin_) { for (int j = 0; j < m; j++) dns_ += var[j] < n; if (dns_ <= dbest_) df_ = NULL; else dbest_ = dns_; }
        if (df_ && m >= dmin_) { FILE *fp_ = fopen(df_, "w");
            if (fp_) { fprintf(fp_, "%d\n", m);
                for (int j = 0; j < m; j++) { const int v = var[j];
                    if (v >= n) fprintf(fp_, "%d %d 1\n", v - n, j);
                    else for (int p = Ap[v]; p < Ap[v + 1]; p++) fprintf(fp_, "%d %d %.17g\n", Ai[p], j, Ax[p]); }
                fclose(fp_); } }
    }
    if (!F->stack) {
        F->stack = xmalloc(sizeof(int) * (2 * (size_t)m + 2)); F->wmark = xcalloc((size_t)m + 1, sizeof(int));
        F->wlist = xmalloc(sizeof(int) * ((size_t)m + 1)); F->wval = xcalloc((size_t)m + 1, sizeof(double)); F->dfs_pos = xmalloc(sizeof(int) * ((size_t)m + 1));
        F->dmark = xcalloc((size_t)m + 1, 1);
        F->ubm = xcalloc(2 * (size_t)m / 64 + 2, sizeof(unsigned long long)); F->ubs = xcalloc(2 * (size_t)m / 4096 + 2, sizeof(unsigned long long));
        F->lpos = xmalloc(sizeof(int) * ((size_t)m + 1)); F->lcs_row = xmalloc(sizeof(int) * ((size_t)m + 1)); F->lcl_row = xmalloc(sizeof(int) * ((size_t)m + 1));
        F->lrstart = xmalloc(sizeof(int) * ((size_t)m + 2)); F->lrlen = xmalloc(sizeof(int) * ((size_t)m + 1)); F->lrorder = xmalloc(sizeof(int) * ((size_t)m + 1));
        F->lrow = xmalloc(sizeof(int) * ((size_t)m + 1)); F->lstart = xmalloc(sizeof(int) * ((size_t)m + 2));
        F->uordpos = xmalloc(sizeof(int) * ((size_t)m + 1)); F->udiag = xmalloc(sizeof(double) * ((size_t)m + 1)); F->urecip = xmalloc(sizeof(double) * ((size_t)m + 1));
        F->ucs = xmalloc(sizeof(int) * ((size_t)m + 1)); F->ucl = xmalloc(sizeof(int) * ((size_t)m + 1)); F->ucc = xmalloc(sizeof(int) * ((size_t)m + 1));
        F->urs = xmalloc(sizeof(int) * ((size_t)m + 1)); F->url = xmalloc(sizeof(int) * ((size_t)m + 1)); F->urc = xmalloc(sizeof(int) * ((size_t)m + 1));
    }
    struct SxFws *W = fws_get(F, m);
    /* the pivot rows in pivot order (prow) are stored as U's order at once */
    if (F->ordcap < 2 * m + 16) { F->ordcap = 2 * m + 16; F->uord = xrealloc(F->uord, sizeof(int) * F->ordcap); }
    int *prow = F->uord, *rowof = W->rowof; double *pval = W->pval;
    char *rdone = W->rdone;
    int *sj = W->sj, *apos = W->apos, *arow = W->arow;   /* the structural positions, the positions left to the elimination, its rows */
    int np = 0, ns = 0, nap = 0, nar = 0;
    /* (2 December 2026) the factors of the basis before are dead from here on, and their arrays of U (by columns and by
     * rows) and of L by rows are written again only at the end. Where they are large they are given back first, so that a
     * factorization holds one set of factors beside its work arrays, not two: on an LP whose basis has a dense block of
     * 18,500 rows (23,337 rows; an LP of the owner's outside benchmark) the old factors were 3.6 GB of the 11.5 GB held at
     * the peak of a refactorization, which ended the solve for memory on a 15 GB host. Small arrays are kept and reused. */
    if ((size_t)F->ucap > SX_LU_GIVEBACK) { free(F->uci); free(F->ucv); free(F->ucp); F->uci = NULL; F->ucv = NULL; F->ucp = NULL; F->ucap = 0; }
    if ((size_t)F->urcap > SX_LU_GIVEBACK) { free(F->uri); free(F->urv); F->uri = NULL; F->urv = NULL; F->urcap = 0; }
    if (F->lridx && (size_t)F->lstart[F->nl] > SX_LU_GIVEBACK) { free(F->lridx); free(F->lrval); F->lridx = NULL; F->lrval = NULL; }
    F->nl = 0; F->lstart[0] = 0; F->nr = 0; F->nupd = 0; F->rank_deficient = 0; F->factor_work = 0; F->factor_wd = F->factor_wf = 0;
    free(F->dk_row); free(F->dk_lrpre); free(F->dk_L); F->dk_row = F->dk_lrpre = NULL; F->dk_L = NULL; F->dk_n = 0; F->dk_leaf = 0;
    free(F->dk_upos); free(F->dk_ucpre); free(F->dk_urin); F->dk_upos = F->dk_ucpre = F->dk_urin = NULL; F->dk_un = 0;
    Trip T = W->T; T.n = 0;
    memset(rowof, 0xff, sizeof(int) * (size_t)m);       /* pivot row of each position (-1: none yet) */
    memset(rdone, 0, (size_t)m);
    /* 1. logicals first (bulk): their rows leave the active matrix; entries of other columns there go to U. A second
     * logical of the same row (singular) is left to the elimination as an empty column (apos, merged below) */
    int *dupl = W->upos, ndup = 0;     /* (upos is free until the elimination) */
    for (int j = 0; j < m; j++) {
        if (var[j] < n) { sj[ns++] = j; continue; }
        const int i = var[j] - n;
        if (rdone[i]) { dupl[ndup++] = j; continue; }
        rdone[i] = 1; rowof[j] = i; prow[np] = i; np++;     /* (its pivot 1: pval is not set for the first nlog) */
    }
    const int nlog = np;
    /* (23 November 2026) with the test of dependent columns (pivcanc > 0: the crossover's start basis) a condition estimate
     * kept as the pivots are made. For a vector c, z = U^{-T} c has for the pivot a of a column the entry (c_r - s) / a, s the
     * sum of the column's entries in the rows pivoted before it against their entries of z: the product of c with that
     * pivot's column of U^{-1}, which later pivots do not change. With entries +-1 of c that do not follow the matrix (fixed
     * by the row's number; two vectors), it is of the size of that column of the inverse (the estimators of this kind:
     * Cline, Moler, Stewart and Wilkinson, SIAM J. Numer. Anal. 16, 1979; kept incrementally: Bischof, SIAM J. Matrix
     * Anal. Appl. 11, 1990; signs chosen at each pivot to make z grow, or all equal, were of no use here: the logicals'
     * rows all got +1 and the inverse's large entries, of both signs, cancelled in the sums). A pivot that would make it
     * larger than the limit is refused, as a pivot lost to cancellation is. The tests relative to a column's largest
     * entry do not see this: on peg-solitaire-a3 (LP) the independent set chosen among 7,643 variables inside their
     * bounds was triangular with every pivot at least a quarter of its column, and its condition estimate was 1.6e44
     * (basic values of 1e27, the crossover lost). BRISK_SXLUGLIM: the limit (a test switch) */
    static double glim = -1; if (glim < 0) { const char *e_ = getenv("BRISK_SXLUGLIM"); glim = e_ ? atof(e_) : 1e5; }
    double *zc = NULL, *sc = NULL;
    if (F->pivcanc > 0 && glim > 0) {
        zc = xcalloc(2 * (size_t)m + 2, sizeof(double)); sc = xcalloc(2 * (size_t)m + 2, sizeof(double));
        for (int k = 0; k < nlog; k++) { const int i = prow[k]; zc[2 * i] = ZC_C1(i); zc[2 * i + 1] = ZC_C2(i); }
    }
    /* 1b. column singletons (structural columns with one entry in the rows left), in bulk like the logicals: no
     * elimination, their rows leave the active matrix (entries of other columns there go to U, the column's own entries
     * in rows pivoted before it too), and the counts of the columns with an entry in such a row drop, which can make
     * more singletons. Counts and a row-wise copy of the structural entries in the rows left make it linear in the
     * basis' entries. */
    /* (5 November 2026) the basis' structural columns first copied together, without explicit zeros (bp, bi, bx: column t
     * is position sj[t]): the passes below read them in one block instead of the columns of A scattered over its storage */
    long nzs = 0;
    int *bp = W->bp, *bi; double *bx;
    {
        for (int t = 0; t < ns; t++) { const int v = var[sj[t]]; nzs += Ap[v + 1] - Ap[v]; }
        if (W->bcap < nzs + 1) { W->bcap = nzs + 1 + nzs / 4; free(W->bi); free(W->bx); W->bi = xmalloc(sizeof(int) * W->bcap); W->bx = xmalloc(sizeof(double) * W->bcap); }
        bi = W->bi; bx = W->bx;
    }
    {
        int *cnt = W->cnt, *stk = W->stk; int nst = 0;     /* cnt by t */
        /* the rows left after the logicals, in increasing order (a word of eight rows skipped at once when all are done);
         * their counts, starts and fill pointers in the row-wise copy (rcnt, rbeg, fill: set for these rows only) */
        {
            const unsigned long long all = 0x0101010101010101ULL;
            int i = 0;
            for (; i + 8 <= m; i += 8) {
                unsigned long long w; memcpy(&w, rdone + i, 8);
                if (w == all) continue;
                for (int k = i; k < i + 8; k++) if (!rdone[k]) arow[nar++] = k;
            }
            for (; i < m; i++) if (!rdone[i]) arow[nar++] = i;
        }
        int *rcnt = W->rcnt, *rbeg = W->rptr, *fill = W->rfill;
        for (int t = 0; t < nar; t++) rcnt[arow[t]] = 0;
        long nzb = 0; int q = 0;
        bp[0] = 0;
        for (int t = 0; t < ns; t++) {
            const int v = var[sj[t]]; int c = 0;
            for (int p = Ap[v]; p < Ap[v + 1]; p++) {
                if (Ax[p] == 0) continue;
                const int i = Ai[p];
                bi[q] = i; bx[q] = Ax[p]; q++;
                if (!rdone[i]) { rcnt[i]++; c++; }
            }
            bp[t + 1] = q; cnt[t] = c; nzb += c;
        }
        { int run = 0; for (int t = 0; t < nar; t++) { const int i = arow[t]; rbeg[i] = run; fill[i] = run; run += rcnt[i]; } }
        if (W->rjcap < nzb + 1) { W->rjcap = nzb + 1 + nzb / 4; free(W->rj); W->rj = xmalloc(sizeof(int) * W->rjcap); }
        int *rj = W->rj;      /* the columns (t) of each row left */
        for (int t = 0; t < ns; t++) {
            for (int p = bp[t]; p < bp[t + 1]; p++) if (!rdone[bi[p]]) rj[fill[bi[p]]++] = t;
            if (cnt[t] == 1) stk[nst++] = t;
        }
        while (nst > 0) {
            const int t = stk[--nst], j = sj[t];
            if (rowof[j] >= 0 || cnt[t] != 1) continue;
            int i = -1; double a = 0;
            for (int p = bp[t]; p < bp[t + 1]; p++) if (!rdone[bi[p]]) { i = bi[p]; a = bx[p]; break; }
            if (i < 0 || fabs(a) < ptol) continue;    /* (left to the elimination) */
            if (F->pivcanc > 0) { double cm = 0; for (int p = bp[t]; p < bp[t + 1]; p++) cm = fmax(cm, fabs(bx[p])); if (fabs(a) < F->pivcanc * cm) continue; }
            if (zc) {
                double s1 = 0, s2 = 0; for (int p = bp[t]; p < bp[t + 1]; p++) if (bi[p] != i) { s1 += bx[p] * zc[2 * bi[p]]; s2 += bx[p] * zc[2 * bi[p] + 1]; }
                if (1 + fmax(fabs(s1), fabs(s2)) > glim * fabs(a)) continue;      /* (left to the elimination, which refuses it by the same sums) */
                zc[2 * i] = (ZC_C1(i) - s1) / a; zc[2 * i + 1] = (ZC_C2(i) - s2) / a;
            }
            if (T.n + (bp[t + 1] - bp[t]) > T.cap) trip_grow(&T, T.n + (bp[t + 1] - bp[t]));
            for (int p = bp[t]; p < bp[t + 1]; p++) if (bi[p] != i) { T.r[T.n] = bi[p]; T.j[T.n] = j; T.v[T.n] = bx[p]; T.n++; }
            rdone[i] = 1; rowof[j] = i; prow[np] = i; pval[np] = a; np++;
            for (int p = rbeg[i]; p < rbeg[i] + rcnt[i]; p++) { const int k = rj[p]; if (rowof[sj[k]] < 0 && --cnt[k] == 1) stk[nst++] = k; }
        }
        /* the positions left, in increasing order: the structural ones not pivoted (apt: their t) and the duplicate logicals
         * (apt -1) */
        int a = 0, b = 0;
        while (a < ns || b < ndup) {
            if (b >= ndup || (a < ns && sj[a] < dupl[b])) { const int j = sj[a++]; if (rowof[j] >= 0) continue; W->apt[nap] = a - 1; apos[nap++] = j; }
            else { W->apt[nap] = -1; apos[nap++] = dupl[b++]; }
        }
        /* the rows left after the singletons */
        int k = 0;
        for (int t = 0; t < nar; t++) if (!rdone[arow[t]]) arow[k++] = arow[t];
        nar = k;
    }
    /* 2. the active matrix: structural columns, entries in rows not yet pivoted */
    Act A; memset(&A, 0, sizeof A); A.m = m; A.ptol = ptol; A.canc = F->pivcanc; A.cmax0 = W->cmax0;
    A.zc = zc; A.sc = sc; A.ginv = zc ? 1.0 / (glim * F->pivcanc) : 0;
    A.ccap = (int)(2 * nzs + 4 * (long)m + 16);
    if (W->cicap < A.ccap) { free(W->ci); free(W->cv); W->cicap = A.ccap; W->ci = xmalloc(sizeof(int) * W->cicap); W->cv = xmalloc(sizeof(double) * W->cicap); }
    A.ci = W->ci; A.cv = W->cv;
    A.rcap = A.ccap;
    if (W->ricap < A.rcap) { free(W->ri); W->ricap = A.rcap; W->ri = xmalloc(sizeof(int) * W->ricap); }
    A.ri = W->ri;
    A.cs = W->cs; A.cl = W->cl; A.cc = W->cc; A.rs = W->rs; A.rl = W->rl; A.rc = W->rc; A.rp = W->rp;
    A.chead = W->chead; A.cnext = W->cnext; A.cprev = W->cprev; A.rhead = W->rhead; A.rnext = W->rnext; A.rprev = W->rprev;
    A.cmax = W->cmax; A.cact = W->cact; A.ract = W->ract; A.rfl = W->rfl; A.cdec = W->cdec;
    memset(A.cact, 0, (size_t)m); memset(A.ract, 0, (size_t)m); memset(A.rfl, 0, sizeof(int) * (size_t)m); memset(A.cdec, 0, sizeof(int) * (size_t)m);
    for (int t = 0; t < nar; t++) A.rl[arow[t]] = 0;
    int e = 0;
    for (int t = 0; t < nap; t++) {
        const int j = apos[t];
        A.cs[j] = e; A.cmax[j] = -1; A.cmax0[j] = 0; A.cl[j] = 0;
        const int bt = W->apt[t];
        /* (28 October 2026) the largest entries of the columns left to the elimination only (the searches read no other):
         * the pass over every column of the basis was 3.5 % of the dual simplex method's time on the tester's largest
         * coupled network (LP, 575,040 rows), whose columns are mostly pivoted in bulk above */
        if (bt < 0) { /* a duplicate logical: an empty active column */ A.cact[j] = 1; A.cc[j] = 2; e += 2; continue; }
        for (int p = bp[bt]; p < bp[bt + 1]; p++) A.cmax0[j] = fmax(A.cmax0[j], fabs(bx[p]));
        A.cact[j] = 1;
        if (T.n + (bp[bt + 1] - bp[bt]) > T.cap) trip_grow(&T, T.n + (bp[bt + 1] - bp[bt]));
        for (int p = bp[bt]; p < bp[bt + 1]; p++) {
            const int i = bi[p];
            if (rdone[i]) { T.r[T.n] = i; T.j[T.n] = j; T.v[T.n] = bx[p]; T.n++; if (zc) { sc[2 * j] += bx[p] * zc[2 * i]; sc[2 * j + 1] += bx[p] * zc[2 * i + 1]; } }
            else { A.ci[e] = i; A.cv[e] = bx[p]; e++; A.cl[j]++; A.rl[i]++; }
        }
        if (zc) A.cmax0[j] = fmax(A.cmax0[j], (1 + ZC_S(sc, j)) * A.ginv);
        A.cc[j] = A.cl[j] + 2; e += 2;
    }
    A.cend = e;
#ifdef HAVE_AMD
    /* the block factorization (fk_numeric) takes over when the elimination's modelled time passes its own (below): a copy
     * of the active matrix as the elimination receives it, and what a restart puts back */
    int fk_n = 0, fk_an = 0, fk_go = 0, *fk_p = NULL, *fk_i = NULL; double *fk_x = NULL, *fk_sv = NULL, fk_t = 0; FkSym fk_S;
    const int fk_np0 = np, fk_nl0 = F->nl, fk_tn0 = T.n; const double fk_fw0 = F->factor_work;
    if (F->fk_first < 0) F->fk_first++;       /* (the analysis refused a recent basis of this matrix: not asked again for eight factorizations) */
    else if (fk_on() && nap >= fk_min() && nar >= fk_min()) {
        long z = 0; for (int t = 0; t < nap; t++) z += A.cl[apos[t]];
        fk_p = xmalloc(sizeof(int) * ((size_t)nap + 1)); fk_i = xmalloc(sizeof(int) * ((size_t)z + 1)); fk_x = xmalloc(sizeof(double) * ((size_t)z + 1));
        z = 0;
        for (int t = 0; t < nap; t++) { const int j = apos[t]; fk_p[t] = (int)z; memcpy(fk_i + z, A.ci + A.cs[j], sizeof(int) * (size_t)A.cl[j]); memcpy(fk_x + z, A.cv + A.cs[j], sizeof(double) * (size_t)A.cl[j]); z += A.cl[j]; }
        fk_p[nap] = (int)z; fk_n = nap;
        if (zc) { fk_sv = xmalloc(sizeof(double) * 3 * (size_t)nap); for (int t = 0; t < nap; t++) { const int j = apos[t]; fk_sv[3 * t] = sc[2 * j]; fk_sv[3 * t + 1] = sc[2 * j + 1]; fk_sv[3 * t + 2] = A.cmax0[j]; } }
    }
    #define FK_ANALYZE() do { const double ta0_ = lu_now(); fk_an = fk_analyze(&fk_S, m, fk_n, apos, fk_p, fk_i, fk_x, nar, arow) ? 1 : -1; if (fk_an < 0) F->fk_first = -8; \
        if (fk_an > 0) fk_t = FK_T_AN(fk_n, fk_p[fk_n]) + FK_T_FRONT * fk_S.flops + FK_T_NZ * fk_S.lunz + FK_T_IDX * fk_S.N; \
        if (getenv("SXDBG") && atoi(getenv("SXDBG")) > 1) { if (fk_an > 0) printf("    [block factorization, the analysis: %d indices (%d without a matched entry), %d blocks, the largest front %d, %.3g multiply-adds, %.3g entries of L and U; modelled %.2f s; the analysis took %.3f s]\n", fk_S.N, fk_S.nun, fk_S.ns, fk_S.maxfront, fk_S.flops, fk_S.lunz, fk_t, lu_now() - ta0_); else printf("    [block factorization: not for this matrix (the analysis took %.3f s)]\n", lu_now() - ta0_); } } while (0)
#endif
    /* 2b. long columns set aside (22 October 2026): every pivot whose row meets a column updates it, at a cost of the
     * column's length, so a column of length L costs about L^2 over the elimination; set aside, it is brought back once
     * the other columns are pivoted, at the cost of one pass over L (sxlu_defer_back). A column whose L^2 exceeds the
     * active rows and entries is set aside: on lp_densecols_small (20 dense columns of 10,000 rows) the factorizations
     * took 1.2 s each, the searches and scatters of the dense columns at every pivot */
    int ndef = 0, *defj = NULL;
    /* (23 November 2026) lazy_rows > 0: the candidates in batches, the sparsest first (lazy_back): those with an entry in
     * the rows left sorted by their counts, about twice the rows of the matrix still to pivot kept, the others set aside */
    const int lazy = F->lazy_rows > 0;
    double lz_f = 2.0;
    int lz_n = 0, lz_pos = 0, lz_rows = 0, lz_sync = 0, *lz_col = NULL, *lz_tl = NULL, *lz_heap = NULL; double *lz_x = NULL; char *lz_xm = NULL;
    if (lazy) {
        for (int t = 0; t < nar; t++) lz_rows += arow[t] < F->lazy_rows;
        int maxc = 0, nc = 0;
        for (int t = 0; t < nap; t++) if (W->apt[t] >= 0 && A.cl[apos[t]] > maxc) maxc = A.cl[apos[t]];
        int *cst = xcalloc((size_t)maxc + 2, sizeof(int));
        for (int t = 0; t < nap; t++) if (W->apt[t] >= 0 && A.cl[apos[t]] > 0) { cst[A.cl[apos[t]] + 1]++; nc++; }
        for (int k = 1; k <= maxc + 1; k++) cst[k] += cst[k - 1];
        defj = xmalloc(sizeof(int) * ((size_t)nc + 1));
        for (int t = 0; t < nap; t++) if (W->apt[t] >= 0 && A.cl[apos[t]] > 0) defj[cst[A.cl[apos[t]]]++] = apos[t];
        free(cst);
        lz_f = 2.0;            /* (the batch as a multiple of the rows left) */
        { const char *e_ = getenv("BRISK_SXLULZF"); if (e_ && atof(e_) > 0) lz_f = atof(e_); }   /* (a test, 24 November 2026) */
        const int kp = (int)fmin(2e9, lz_f * lz_rows + 64); int keep = nc < kp ? nc : kp;
        /* the long columns (the rule of step 2b below: a column of length L costs about L^2 over the elimination) are never
         * among the first: with every candidate kept, chromaticindex1024-7 (LP: 73,728 candidates for 67,575 rows) made
         * 730 million entry updates in its long columns, 2 million with them set aside (0.69 -> 0.14 s) */
        {   long nza = 0; for (int t = 0; t < nc; t++) nza += A.cl[defj[t]];
            int lo = 0, hi = keep;      /* (the candidates are sorted by length: the first long one by bisection) */
            while (lo < hi) { const int md = (lo + hi) / 2, L = A.cl[defj[md]]; if (L >= SX_DENSE_MIN && (double)L * L > (double)nar + (double)nza) hi = md; else lo = md + 1; }
            keep = lo; }
        lz_n = nc; lz_pos = keep;
        if (getenv("BRISK_SXLUDBG")) fprintf(stderr, "[lu] staged: %d candidate columns for %d rows left, %d kept at the start\n", nc, lz_rows, keep);
        for (int t = keep; t < nc; t++) {
            const int j = defj[t];
            A.cact[j] = 0;
            for (int p = A.cs[j]; p < A.cs[j] + A.cl[j]; p++) A.rl[A.ci[p]]--;
            A.cl[j] = 0;
        }
        if (keep < nc) {
            lz_col = xmalloc(sizeof(int) * ((size_t)m + 1)); memset(lz_col, 0xff, sizeof(int) * (size_t)m);
            lz_tl = xmalloc(sizeof(int) * ((size_t)m + 1)); lz_heap = xmalloc(sizeof(int) * ((size_t)m + 1));
            lz_x = xcalloc((size_t)m + 1, sizeof(double)); lz_xm = xcalloc((size_t)m + 1, 1);
        }
    } else {
        long nza = 0; const int nr0 = nar;
        for (int t = 0; t < nap; t++) nza += A.cl[apos[t]];
        for (int t = 0; t < nap; t++) {
            const int j = apos[t];
            if (var[j] >= n || A.cl[j] < SX_DENSE_MIN) continue;
            if ((double)A.cl[j] * A.cl[j] <= (double)nr0 + (double)nza) continue;
            if (!defj) defj = xmalloc(sizeof(int) * m);
            defj[ndef++] = j; A.cact[j] = 0;
            for (int p = A.cs[j]; p < A.cs[j] + A.cl[j]; p++) A.rl[A.ci[p]]--;
            A.cl[j] = 0;
        }
    }
    /* no column count exceeds the rows left, no row count the positions left */
#ifdef HAVE_AMD
    /* (a choice among more candidates than rows: the block factorization only when every candidate is in the active matrix
     * from the start, as for the crossover's start basis of degme, LP: 185,520 candidates for 185,501 rows) */
    if (lazy && lz_pos < lz_n) fk_n = 0;
#endif
    A.kmax = nar > nap ? nar : nap;
    for (int k = 0; k <= A.kmax; k++) A.chead[k] = A.rhead[k] = -1;
    e = 0;
    for (int t = 0; t < nar; t++) { const int i = arow[t]; A.rs[i] = e; A.ract[i] = 1; A.rc[i] = A.rl[i] + 2; e += A.rc[i]; A.rl[i] = 0; }
    A.rend = e;
    for (int t = 0; t < nap; t++) { const int j = apos[t]; if (A.cact[j]) for (int p = A.cs[j]; p < A.cs[j] + A.cl[j]; p++) { const int i = A.ci[p]; A.ri[A.rs[i] + A.rl[i]++] = j; } }
    for (int t = 0; t < nar; t++) A.rp[arow[t]] = A.rl[arow[t]];
    /* the entries, rows and columns of the active matrix, for the switch to the dense kernel */
    long nzact = 0; int nca = 0, nra = nar;
    for (int t = 0; t < nap; t++) { const int j = apos[t]; if (A.cact[j]) { lst_ins(A.chead, A.cnext, A.cprev, A.cl[j], j); nca++; nzact += A.cl[j]; } }
    for (int t = 0; t < nar; t++) lst_ins(A.rhead, A.rnext, A.rprev, A.rl[arow[t]], arow[t]);
    /* (1 December 2026) the active rows without an entry (the rows added for a rectangular matrix, see crossover_push): they
     * never get one (a row fills only through an entry in a pivot column), and the switch to the dense kernel counts the
     * density over the other rows. Counted with them, a remainder of 2,385 full rows and 7,999 columns read as 30 % dense
     * and stayed in the sparse elimination (degenerate_cover-07, LP of the outside benchmark of 30 November 2026:
     * 11,310 inside columns for 5,696 rows, 85 s in that one factorization) */
    int nrz = 0; for (int t = 0; t < nar; t++) nrz += A.rl[arow[t]] == 0;
    /* 3. elimination */
    int *wpos = F->wmark;          /* row -> position in the column being updated (+1; 0 none) */
    int *lrows = F->wlist; double *lmul = F->wval; int *ucols = F->lrorder;   /* (lrorder is rebuilt after the elimination) */
    /* (25 October 2026) the column updates in one pass over each column: wpos holds the pivot column's rows
     * (k + 1 for lrows[k]) for the whole pivot step, umk marks the rows of the column met, upos the positions to update */
    static int rskip = -1; if (rskip < 0) { const char *e = getenv("BRISK_SXLUROWSKIP"); rskip = !(e && atoi(e) == 0); }   /* (find_pivot's row flags; read once as there) */
    char *umk = W->umk; int *upos = W->upos;     /* (umk is kept zero) */
    int r, c;
    const char *de = getenv("SXDENSE");      /* (experiments; read at each factorization: no static, ISSUES 422) */
    unsigned lu_chk = 0; int lu_stopped = 0, dense_off = 0;
    double mkw_ = 0, mkc_ = 0, mkt_ = 0; const double mkt0_ = lu_now();    /* (... their modelled time) */      /* (the elimination's work: the entries its column updates pass, and its start) */
    double dnext = de ? atof(de) : F->solves_hint > 0 ? SX_DENSE_FRAC_FEW : SX_DENSE_FRAC_BLK;     /* (the density at which the switch to the dense kernel is next considered) */
    for (;;) {
        /* (25 October 2026) with the blocked dense kernel the switch at 30 % instead of 70 %: a blocked step costs about a tenth
         * of a sparse elimination step per multiply-add, and the sparse work falls with the square of the density, so the
         * two meet near sqrt(0.1); pilot87's crossover (LP) 1.12 -> 0.84 s at 20 %, qap15's 4.62 -> 4.48 s */
#ifdef HAVE_AMD
        /* (2 December 2026) the switch to the block factorization. The elimination runs as long as its modelled time (its
         * column updates and the entries they pass, at the rates above) is below the block factorization's (the analysis, the multiply-adds of the
         * fronts and the entries recorded, known once the analysis is made, which is when the elimination has cost twice
         * the analysis's modelled time): the work lost at the switch is at most what the block factorization costs,
         * and a basis that the elimination factorizes cheaply never sees the other. The switch comes earlier when the
         * rest of the elimination at its pace so far would already cost more than the block factorization. After a switch the next
         * factorizations of this basis matrix's successors start with the block factorization while its modelled time
         * stays within twice that of the switch. All by modelled times, so the same factors on every run */
        if (fk_n && fk_an >= 0) {
            const double ts_ = mkt_;
            if (!fk_an && (fk_on() > 1 || F->fk_first > 0 || ts_ >= 2.0 * FK_T_AN(fk_n, fk_p[fk_n]))) FK_ANALYZE();
            if (fk_an > 0 && F->fk_first > 0 && np == fk_np0 && fk_t > 2.0 * F->fk_t0) F->fk_first = 0;
            /* (the rest of the elimination at the pace so far, which is the least it can cost: its pivots grow dearer as the
             * active matrix fills) */
            const double tr_ = np > fk_np0 ? ts_ * (double)(fk_n - (np - fk_np0)) / (double)(np - fk_np0) : 0;
            if (fk_an > 0 && (fk_go || fk_on() > 1 || F->fk_first > 0 || ts_ >= fk_t || tr_ >= fk_t)) {
                const double tk0_ = lu_now();
                for (int t = 0; t < nap; t++) rowof[apos[t]] = -1;
                for (int t = 0; t < nar; t++) A.ract[arow[t]] = 1;
                np = fk_np0; F->nl = fk_nl0; T.n = fk_tn0; ndef = 0;
                if (fk_sv) for (int t = 0; t < nap; t++) { const int j = apos[t]; sc[2 * j] = fk_sv[3 * t]; sc[2 * j + 1] = fk_sv[3 * t + 1]; A.cmax0[j] = fk_sv[3 * t + 2]; }
                { static double uf_ = -1; if (uf_ < 0) { const char *e_ = getenv("BRISK_SXLUFRONTU"); uf_ = e_ ? atof(e_) : FK_U; }
                  fk_numeric(F, &A, &T, &fk_S, u, uf_ < u ? uf_ : u, rowof, prow, pval, &np); }
                if (F->fk_first <= 0) { F->fk_first = 1; F->fk_t0 = fk_t; }
                if (getenv("SXDBG") && atoi(getenv("SXDBG")) > 1) printf("    [block factorization: %d pivots, L %d entries, U %d, %.3f s (after %.3g multiply-adds of the elimination, modelled %.2f s)]\n", np - fk_np0, F->lstart[F->nl] - F->lstart[fk_nl0], T.n - fk_tn0, lu_now() - tk0_, F->factor_work - fk_fw0, ts_);
                break;
            }
        }
#endif
        const int nre = nra - nrz > 0 ? nra - nrz : 0;      /* (the active rows that have entries) */
        /* (1 December 2026) at 30 % whatever the size. A cap on the dense array (a twentieth of the physical memory) sent
         * larger active matrices on by the sparse elimination until 70 %; but at a density d the sparse lists hold 16 d bytes
         * per position (and up to twice that with their spare room) against the dense array's 8, so the cap postponed the
         * switch to a point that needs more memory and far more time: the crossover's first basis of degenerate_cover-20
         * (an LP of the owner's outside benchmark, 23,337 rows, every column inside its bounds) held 12.8 GB of lists and the
         * solve ended "out of memory". When the dense array cannot be allocated the sparse elimination goes on (dense_off) */
        /* (1 December 2026, later) at 10 % when few solves will go through the factors. Measured on the crossover's start
         * basis of bdry2 (LP of Mittelmann's set, the active matrix 10,000 at 7.5 %): the sparse elimination makes 2.8e8
         * updates of an entry a second (about 3 ns each, at any density from 10 to 25 %), the blocked kernel 2.7e10
         * multiply-adds a second on one thread: one sparse update costs about 50 dense ones, and a pivot step of the sparse
         * elimination touches d^2 of the positions the dense one touches, so the two meet near d = 1 / sqrt(50) = 14 % on one
         * thread and lower on several. That factorization: 29.7 s at 30 %, 18.1 s at 15 %, 15.7 s at 10 %, 15.9 s at 7.5 %
         * (4 threads); 30.0, 21.0 and 19.8 s at 30, 15 and 10 % on one. But the dense block is larger at 10 % than what the
         * sparse elimination leaves, and every later solve goes through it: the dual simplex method alone, whose factors
         * serve thousands of solves, loses at 10 % (pilot87 4.5 -> 6.1 s, pilot 0.95 -> 1.76 s, nug08-3rd 2.1 -> 2.8 s, pds-100
         * 12.0 -> 13.4 s). The gain grows with the cube of the active matrix's order n and the loss with its square times
         * the number of solves K: at bdry2's sizes they meet near K = 0.03 n (5.5 s gained on one thread at n = 9,000, about
         * 20 ms more a solve). So: at 10 % when the caller expects fewer solves than 0.03 n through these factors
         * (solves_hint; the crossover's start basis when few pushes follow), at 30 % otherwise. One rule for every thread
         * count (the factors, and so the results, do not depend on the threads). Below 30 % the dense array (8 bytes a
         * position, 5 times the lists at 10 %) must also be at most a quarter of the memory left (lp_mem_left, lpsolve.c);
         * when the answer is no, the question comes again at 1.5 times the density */
        { static int dbg2 = -1; static _Thread_local int lastp; static _Thread_local double t0p; if (dbg2 < 0) dbg2 = getenv("SXDBG") && atoi(getenv("SXDBG")) > 1;     /* (a diagnostic: the active matrix as the elimination goes) */
          if (dbg2) { struct timespec ts_; clock_gettime(CLOCK_MONOTONIC, &ts_); const double tn = ts_.tv_sec + 1e-9 * ts_.tv_nsec;
              if (lastp == 0 || nra > lastp) { lastp = nra + 1; t0p = tn; }
              const int stp = nra > 40000 ? 20000 : nra > 16000 ? 4000 : 1000;
              if (nra / stp < (lastp - 1) / stp || lastp == nra + 1) { printf("    [lu: %d x %d active, %ld entries (%.1f %%), %.2f s]\n", nra, nca, nzact, 100.0 * (double)nzact / fmax(1.0, (double)nca * nra), tn - t0p); lastp = nra + 1; }
              else lastp = nra + 1; } }
        if (!dense_off && (!lazy || lz_pos >= lz_n) && nca >= SX_DENSE_MIN && nre >= SX_DENSE_MIN && (double)nzact >= dnext * (double)nca * nre) {
            extern double lp_mem_left(void);
            const double dens = (double)nzact / ((double)nca * nre);
            if (!de && dens < SX_DENSE_FRAC_BLK && (!(F->solves_hint < SX_DENSE_FEW_PER_ROW * nre) || 8.0 * (double)nca * nre > 0.25 * lp_mem_left())) { dnext = fmin(1.5 * dens, SX_DENSE_FRAC_BLK); goto dense_later; }
#ifdef HAVE_AMD
            if (fk_n && fk_an >= 0) {       /* (the dense kernel's modelled time against the block factorization's) */
                const double mn_ = nca < nre ? nca : nre, td_ = FK_T_DENSE * (2.0 / 3.0) * mn_ * (double)nca * nre;
                if (!fk_an && td_ >= 2.0 * FK_T_AN(fk_n, fk_p[fk_n])) FK_ANALYZE();
                if (fk_an > 0 && fk_t < td_) { fk_go = 1; continue; }
            }
#endif
            if (ndef) { defer_back(F, &A, &T, m, Ap, Ai, Ax, var, rdone, defj, ndef, &nca, &nzact); ndef = 0; }
            { const double td = (double)clock() / CLOCKS_PER_SEC;
              const int dk_ = dense_kernel(F, &A, &T, u, rowof, prow, pval, &np);
              if (getenv("SXDBG") && atoi(getenv("SXDBG")) > 1) printf("    [dense kernel: %d x %d active, %.3f s%s]\n", nra, nca, (double)clock() / CLOCKS_PER_SEC - td, dk_ ? "" : ": its array does not fit in memory, the sparse elimination goes on");
              if (dk_) break; }
            dense_off = 1;
            dense_later: ;
        }
        /* (14 November 2026, ISSUES 884) the stop request and the deadline, every 4 pivots: the crossover's start basis on
         * highschool1-aigio (LP, 72,004 rows from a list ahead of 192,975 candidates) was factorized for over 70 s past the
         * time limit, which the crossover checks only between its pushes; stopped, the columns left are replaced by logicals */
        if (!lu_stopped && (F->stopf || F->deadline > 0) && (++lu_chk & 3) == 0) {
            if ((F->stopf && __atomic_load_n(F->stopf, __ATOMIC_ACQUIRE)) || (F->deadline > 0 && lu_now() > F->deadline)) lu_stopped = 1;
        }
        A.step = np;
        const int fp = lu_stopped ? 0 : find_pivot(&A, u, &r, &c);
        nca -= A.nrej; nzact -= A.nrejnz; A.nrej = 0; A.nrejnz = 0;
        if (!fp) {
            if (lazy) {     /* the next candidates, while a row of the matrix is left to pivot */
                if (lu_stopped || lz_rows <= 0 || lz_pos >= lz_n) break;
                if (!lazy_back(F, &A, &T, Ap, Ai, Ax, var, rdone, defj, &lz_pos, lz_n, (int)fmin(2e9, lz_f * lz_rows + 64), lz_col, &lz_sync, lz_x, lz_xm, lz_tl, lz_heap, &nca, &nzact)) break;
                continue;
            }
            if (ndef) {     /* the columns set aside come back, updated by L, for the rest of the elimination */
                defer_back(F, &A, &T, m, Ap, Ai, Ax, var, rdone, defj, ndef, &nca, &nzact);
                ndef = 0; continue;
            }
            break;
        }
        nca--; nra--; nzact -= A.cl[c];
        const int pp = col_find(&A, c, r);
        const double piv = A.cv[pp];
        if (zc) { zc[2 * r] = (ZC_C1(r) - sc[2 * c]) / piv; zc[2 * r + 1] = (ZC_C2(r) - sc[2 * c + 1]) / piv; }
        if (lazy && r < F->lazy_rows) lz_rows--;
        /* out of the count lists: the pivot row and column, the rows of column c, the columns of row r */
        lst_del(A.chead, A.cnext, A.cprev, A.cl[c], c); lst_del(A.rhead, A.rnext, A.rprev, A.rl[r], r);
        int nlr = 0;
        for (int p = A.cs[c]; p < A.cs[c] + A.cl[c]; p++) {
            const int i = A.ci[p];
            if (i == r) continue;
            lst_del(A.rhead, A.rnext, A.rprev, A.rl[i], i);
            lrows[nlr] = i; lmul[nlr] = A.cv[p] / piv; nlr++;
            row_remove(&A, i, c);
        }
        A.cact[c] = 0;            /* (row r stays active until its pattern has been used: a compaction keeps it) */
        /* L column */
        if (nlr) {
            F->lrow[F->nl] = r; F->lstart[F->nl + 1] = F->lstart[F->nl];
            for (int k = 0; k < nlr; k++) l_add(F, lrows[k], lmul[k]);
            F->nl++;
        }
        /* U row and the update of the columns of row r (its pattern copied: compactions move the row file) */
        int nur = 0;
        for (int p = A.rs[r]; p < A.rs[r] + A.rp[r]; p++) if (A.ri[p] != c && A.cact[A.ri[p]]) ucols[nur++] = A.ri[p];
        {
            /* (25 October 2026) each column of row r in one pass: its entry in row r found and its entries in the pivot
             * column's rows collected together; then those updated, the row-r entry removed (the last entry in its
             * place), the fill appended in the order of the pivot column. The same entries, values and order as the
             * three passes before (the search for row r, the positions scattered, cleared again), so the same factors:
             * on pilot87 (LP) the three passes over long columns were 2.0e9 of the crossover's 5.5e9 instructions */
            for (int k = 0; k < nlr; k++) wpos[lrows[k]] = k + 1;
            for (int t0 = 0; t0 < nur; t0++) {
                const int j = ucols[t0];
                lst_del(A.chead, A.cnext, A.cprev, A.cl[j], j);
                const int s = A.cs[j], e = s + A.cl[j];
                int q = -1, nu = 0;
                /* (the row flags: column j's new largest entry when a flag may rest on its old one, found in this pass: the
                 * entries left as they are here, the updated ones and the fill below) */
                const double om = A.cmax[j]; const int track = rskip && om >= 0 && A.nfl > 0; double mu = 0;
                if (track) for (int t = s; t < e; t++) { const int i = A.ci[t]; if (i == r) q = t; else if (wpos[i]) { upos[nu++] = t; umk[i] = 1; } else { const double a = fabs(A.cv[t]); if (a > mu) mu = a; } }
                else for (int t = s; t < e; t++) { const int i = A.ci[t]; if (i == r) q = t; else if (wpos[i]) { upos[nu++] = t; umk[i] = 1; } }
                const double urv = A.cv[q];
                for (int z = 0; z < nu; z++) { const int t = upos[z]; A.cv[t] -= lmul[wpos[A.ci[t]] - 1] * urv; }
                if (track) for (int z = 0; z < nu; z++) { const double a = fabs(A.cv[upos[z]]); if (a > mu) mu = a; }
                A.ci[q] = A.ci[e - 1]; A.cv[q] = A.cv[e - 1]; A.cl[j]--; nzact--;
                trip_add(&T, r, j, urv);
                F->factor_work += nlr; mkw_ += e - s + nlr; mkc_ += 1; mkt_ += FK_T_COL + (e - s + nlr) * (nzact > FK_BIG ? FK_T_SPARSE_BIG : FK_T_SPARSE); PF(pf_upd += e - s + nlr);
                if (nlr > nu) {
                    col_reserve(&A, j, nlr - nu);
                    for (int k = 0; k < nlr; k++) {
                        const int i = lrows[k];
                        if (umk[i]) { umk[i] = 0; continue; }
                        const int t = A.cs[j] + A.cl[j]++; nzact++;
                        A.ci[t] = i; A.cv[t] = -(lmul[k] * urv);
                        if (track) { const double a = fabs(A.cv[t]); if (a > mu) mu = a; }
                        row_reserve(&A, i, 1); A.ri[A.rs[i] + A.rp[i]++] = j; A.rl[i]++;
                    }
                } else for (int k = 0; k < nlr; k++) umk[lrows[k]] = 0;
                if (A.zc) { A.sc[2 * j] += urv * A.zc[2 * r]; A.sc[2 * j + 1] += urv * A.zc[2 * r + 1]; A.cmax0[j] = fmax(A.cmax0[j], (1 + ZC_S(A.sc, j)) * A.ginv); }
                A.cmax[j] = -1;
                if (track) {   /* (a flag set against column j's largest entry: cleared when it falls) */
                    A.cmax[j] = mu;
                    if (mu < om) A.cdec[j] = A.step + 1;
                }
                lst_ins(A.chead, A.cnext, A.cprev, A.cl[j], j);
            }
            for (int k = 0; k < nlr; k++) wpos[lrows[k]] = 0;
        }
        A.ract[r] = 0;
        for (int k = 0; k < nlr; k++) { lst_ins(A.rhead, A.rnext, A.rprev, A.rl[lrows[k]], lrows[k]); A.rfl[lrows[k]] = 0; }
        rowof[c] = r; prow[np] = r; pval[np] = piv; np++;
    }
#ifdef HAVE_AMD
    free(fk_p); free(fk_i); free(fk_x); free(fk_sv); if (fk_an > 0) fk_free(&fk_S);
#endif
    if (getenv("SXDBG") && atoi(getenv("SXDBG")) > 2) printf("    [the elimination: %.3g column updates, %.3g entries passed by them, %.3g multiply-adds, %.3f s]\n", mkc_, mkw_, F->factor_work, lu_now() - mkt0_);
#ifdef SXLU_PROF
    { static double pt0 = 0; const double pt1 = lu_now();
      if (pf_colscan + pf_rowscan + pf_find + pf_cmax + pf_held + pf_upd > 200000000L)
          fprintf(stderr, "[lu profile] m %d, %d pivots, lazy %d: %ld searches; entries: %ld in column scans, %ld in row scans, %ld in searches of a column for a row, %ld in column maxima, %ld in flagged rows' checks, %ld in the updates; %ld columns rejected (%.2f s since the last)\n",
                  m, np, F->lazy_rows, pf_calls, pf_colscan, pf_rowscan, pf_find, pf_cmax, pf_held, pf_upd, pf_rej, pt1 - pt0);
      pt0 = pt1; pf_calls = pf_colscan = pf_rowscan = pf_find = pf_cmax = pf_held = pf_upd = pf_rej = 0; }
#endif
    /* 4. a singular basis: the positions left get the logicals of the rows left */
    int nout = 0;
    char *repl = NULL;
    if (np < m) {
        /* rows left: neither a logical's row (rdone) nor pivoted in the elimination (inactive) */
        repl = xcalloc(m, 1);
        int ir = 0;
        for (int j = 0; j < m; j++) {
            if (rowof[j] >= 0) continue;
            while (ir < m && (rdone[ir] || !A.ract[ir])) ir++;
            if (ir == m) break;
            const int i = ir++;
            out[nout++] = var[j]; repl[j] = 1;
            var[j] = n + i; rowof[j] = i; A.ract[i] = 0;
            prow[np] = i; pval[np] = 1.0; np++;
        }
        F->rank_deficient = nout;
    }
    /* 6. U: columns and rows keyed by the pivot rows; its order and diagonal (the rows of L below need the order) */
    if (F->uzcap < 2 * m + 16) { F->uzcap = 2 * m + 16; F->uz = xrealloc(F->uz, sizeof(int) * F->uzcap); }
    if (!F->uzpos) F->uzpos = xmalloc(sizeof(int) * ((size_t)m + 1));
    int nu = 0;
    memset(F->ucl, 0, sizeof(int) * (size_t)m); memset(F->url, 0, sizeof(int) * (size_t)m);
    /* drop the entries of replaced positions; translate positions to their pivot rows; count */
    if (!repl) {
        for (int t = 0; t < T.n; t++) { const int rc = rowof[T.j[t]]; T.j[t] = rc; F->ucl[rc]++; F->url[T.r[t]]++; }
        nu = T.n;
    } else
        for (int t = 0; t < T.n; t++) {
            const int j = T.j[t];
            if (repl[j]) continue;      /* a replaced column: the logical has no entries in other rows */
            const int rc = rowof[j];
            T.j[nu] = rc; T.r[nu] = T.r[t]; T.v[nu] = T.v[t]; F->ucl[rc]++; F->url[T.r[nu]]++; nu++;
        }
    /* (2 December 2026) the active matrix is dead once the elimination has ended: its lists are given back before the arrays
     * of U are built when they are large (the same LP as above: 3.2 GB of lists beside the dense block's array of 2.75 GB,
     * the triplets and L, 11.5 GB in all when U's arrays of 3 GB were asked for) */
    if ((size_t)A.ccap > SX_LU_GIVEBACK) { free(A.ci); free(A.cv); A.ci = NULL; A.cv = NULL; A.ccap = 0; A.nccomp = 1; }
    if ((size_t)A.rcap > SX_LU_GIVEBACK) { free(A.ri); A.ri = NULL; A.rcap = 0; A.nrcomp = 1; }
    const int need = 2 * nu + 8 * m + 64;
    if (F->ucap < need) { F->ucap = need; F->uci = xrealloc(F->uci, sizeof(int) * need); F->ucv = xrealloc(F->ucv, sizeof(double) * need); F->ucp = xrealloc(F->ucp, sizeof(int) * need); }
    if (F->urcap < need) { F->urcap = need; F->uri = xrealloc(F->uri, sizeof(int) * need); F->urv = xrealloc(F->urv, sizeof(double) * need); }
    /* (3 November 2026) the columns stored in pivot order and without spare room: an update never adds to a column (its
     * spike is a new column, stored at the end of the storage, which is also the end of the order), so the forward
     * solve with U reads the columns in one backward sweep through memory. The row lists keep their room (the spikes
     * add to them). satellites2-25 (LP), dual simplex method: the forward solves 3.27 -> 2.88 s, the same bits */
    /* the pivots that do something in the forward solve with U (a column or a diagonal other than 1), in pivot order */
    F->nord = np; F->nuz = 0;
    if (np < m) memset(F->uzpos, 0xff, sizeof(int) * (size_t)m);
    {
        int ec = 0;
        for (int k = 0; k < np; k++) {
            const int i = prow[k], c0 = F->ucl[i];
            const double d = k < nlog ? 1.0 : pval[k];
            F->uordpos[i] = k; F->udiag[i] = d; F->urecip[i] = 1.0 / d;
            F->ucs[i] = ec; F->ucc[i] = c0; ec += c0; F->ucl[i] = 0;
            if (c0 > 0 || d != 1.0) { F->uzpos[i] = F->nuz; F->uz[F->nuz++] = i; } else F->uzpos[i] = -1;
        }
        F->ucend = ec;
    }
    /* 5. L by rows, and the per-row access of L columns (for the searches) */
    memset(F->lpos, 0xff, sizeof(int) * (size_t)m); memset(F->lcs_row, 0, sizeof(int) * (size_t)m); memset(F->lcl_row, 0, sizeof(int) * (size_t)m);
    for (int k = 0; k < F->nl; k++) { const int rr = F->lrow[k]; F->lpos[rr] = k; F->lcs_row[rr] = F->lstart[k]; F->lcl_row[rr] = F->lstart[k + 1] - F->lstart[k]; }
    const int nlz = F->lstart[F->nl];
    F->lridx = xrealloc(F->lridx, sizeof(int) * (nlz + 1)); F->lrval = xrealloc(F->lrval, sizeof(double) * (nlz + 1));
    {
        int *cnt = F->dfs_pos, *lrr = W->sj, nlrr = 0;     /* lrr: the rows with entries in L (sj is free now) */
        memset(F->lrstart, 0, sizeof(int) * ((size_t)m + 1));
        for (int p = 0; p < nlz; p++) { const int i = F->lidx[p]; if (F->lrstart[i + 1]++ == 0) lrr[nlrr++] = i; }
        { int run = 0; for (int i = 0; i < m; i++) { const int c0 = F->lrstart[i + 1]; F->lrlen[i] = c0; cnt[i] = run; run += c0; F->lrstart[i + 1] = run; } }
        for (int k = 0; k < F->nl; k++)
            for (int p = F->lstart[k]; p < F->lstart[k + 1]; p++) { const int i = F->lidx[p]; F->lridx[cnt[i]] = F->lrow[k]; F->lrval[cnt[i]] = F->lval[p]; cnt[i]++; }
        /* rows with entries in L, by decreasing pivot step: their steps marked in a bitmap, read from the top */
        int nro = 0;
        if (np == m) {
            unsigned long long *bits = W->bits;
            for (int t = 0; t < nlrr; t++) { const int k = F->uordpos[lrr[t]]; bits[k >> 6] |= 1ULL << (k & 63); }
            for (int w = (np - 1) >> 6; w >= 0; w--) {
                unsigned long long b = bits[w];
                if (!b) continue;
                bits[w] = 0;
                while (b) { const int h = 63 - __builtin_clzll(b); F->lrorder[nro++] = prow[(w << 6) + h]; b &= ~(1ULL << h); }
            }
        } else
            for (int k = np - 1; k >= 0; k--) { const int rr = prow[k]; if (F->lrstart[rr + 1] > F->lrstart[rr]) F->lrorder[nro++] = rr; }
        F->nlrorder = nro;
        if (F->dk_n) {
            /* the block's rows are the last in the elimination: the head of lrorder; each row's entries before the block
             * come first in its list (the list is filled by columns in their order). Checked; if not so, no dense block */
            /* (3 December 2026) A row outside the block can stand among the block's rows in that order: a singular basis
             * gets the logicals of the rows left as its last pivots, and a row left that had no entry in the active matrix
             * is not a row of the block. Such a row is the pivot of no column of L, so no row's step of the backward solve
             * changes its value, and it changes only pivots of columns before the block: its step can be made anywhere
             * after the block's rows and before the rows it stood ahead of. The block's rows are moved to the head, the
             * others keep their order. woodlands09 (LP): the basis the crossover's primal pushes start from is singular
             * by a dozen columns; its dense block of 1,526 rows was dropped for one such row, and 4,400 solves went
             * through its two million entries one by one. A row with a column of L among them: no dense block, as before */
            const int n = F->dk_n; int ok = 1, k = 0, last = -1;
            unsigned char *mk_ = xcalloc((size_t)m + 1, 1);
            for (int i = 0; i < n; i++) mk_[F->dk_row[i]] = 1;
            for (int t = 0; t < nro; t++) if (mk_[F->lrorder[t]]) { k++; last = t; }
            if (last + 1 > k) {
                for (int t = 0; t <= last && ok; t++) if (!mk_[F->lrorder[t]] && F->lpos[F->lrorder[t]] >= 0) ok = 0;
                if (ok) {
                    int *tmp_ = xmalloc(sizeof(int) * ((size_t)last + 2)), a_ = 0, b_ = k;
                    for (int t = 0; t <= last; t++) { const int r = F->lrorder[t]; if (mk_[r]) tmp_[a_++] = r; else tmp_[b_++] = r; }
                    memcpy(F->lrorder, tmp_, sizeof(int) * ((size_t)last + 1)); free(tmp_);
                }
            }
            free(mk_);
            F->dk_nro = k;
            F->dk_lrpre = xmalloc(sizeof(int) * ((size_t)n + 1));
            for (int i = 0; i < n && ok; i++) {
                const int r = F->dk_row[i]; int c = 0, p = F->lrstart[r];
                for (; p < F->lrstart[r + 1] && F->lpos[F->lridx[p]] < F->dk_nl0; p++) c++;
                for (; p < F->lrstart[r + 1] && ok; p++) { const int l = F->lpos[F->lridx[p]]; if (l < F->dk_nl0 || l >= F->dk_nl1) ok = 0; }
                F->dk_lrpre[i] = c;
            }
            if (!ok) { free(F->dk_row); free(F->dk_lrpre); free(F->dk_L); F->dk_row = F->dk_lrpre = NULL; F->dk_L = NULL; F->dk_n = 0; }
            /* (3 December 2026) the searches of the forward solves stop at the block's pivots (their columns get length
             * zero in the search's arrays): the solve then does the block as the dense triangle (ftran_l). Only when no
             * column of L follows the block, so that nothing is left to do after it */
            F->dk_leaf = 0;
            if (F->dk_n && F->dk_nl1 == F->nl && dkh_on()) { for (int i = 0; i < F->dk_nce; i++) F->lcl_row[F->dk_row[i]] = 0; F->dk_leaf = 1; }
        }
    }
    /* 6b. U's rows; the entries into the columns and rows */
    {
        int er = 0;
        for (int i = 0; i < m; i++) {
            F->urs[i] = er; F->urc[i] = F->url[i] + 4; er += F->urc[i]; F->url[i] = 0;
        }
        F->urend = er;
        for (int t = 0; t < nu; t++) {
            const int rc = T.j[t], rr = T.r[t];
            int p = F->ucs[rc] + F->ucl[rc]++; F->uci[p] = rr; F->ucv[p] = T.v[t]; F->ucp[p] = F->uordpos[rr];
            p = F->urs[rr] + F->url[rr]++; F->uri[p] = rc; F->urv[p] = T.v[t];
        }
    }
    if (F->dk_n && dku_on()) {
        /* the dense block of U (see dku_on): the block's columns' lists with the rows before the block first, its rows' lists
         * with the block's columns first; the block's part of the lists checked against the dense array, entry by entry
         * (a column of the block replaced by a logical, or any other difference: no dense block of U) */
        const int n = F->dk_n, nce = F->dk_nce; const double *Dd = F->dk_L; const int *row = F->dk_row; int ok = 1;
        F->dk_upos = xmalloc(sizeof(int) * ((size_t)m + 1)); memset(F->dk_upos, 0xff, sizeof(int) * ((size_t)m + 1));
        F->dk_ucpre = xmalloc(sizeof(int) * ((size_t)n + 1)); F->dk_urin = xmalloc(sizeof(int) * ((size_t)n + 1));
        for (int t = 0; t < nce; t++) F->dk_upos[row[t]] = t;
        for (int t = 0; t < nce && ok; t++) {
            const int r = row[t];
            int s0 = F->ucs[r], e = s0 + F->ucl[r], i = s0;
            for (int p = s0; p < e; p++) if (F->dk_upos[F->uci[p]] < 0) {
                const int ti = F->uci[p], tp = F->ucp[p]; const double tv = F->ucv[p]; F->uci[p] = F->uci[i]; F->ucv[p] = F->ucv[i]; F->ucp[p] = F->ucp[i]; F->uci[i] = ti; F->ucv[i] = tv; F->ucp[i] = tp; i++; }
            F->dk_ucpre[t] = i - s0;
            int cd = 0; for (int q = 0; q < t; q++) cd += Dd[(size_t)t * n + q] != 0;
            if (cd != e - i) ok = 0;
            for (int p = i; p < e && ok; p++) { const int q = F->dk_upos[F->uci[p]]; if (q >= t || F->ucv[p] != Dd[(size_t)t * n + q]) ok = 0; }
            if (F->udiag[r] != Dd[(size_t)t * n + t]) ok = 0;
            s0 = F->urs[r]; e = s0 + F->url[r]; i = s0;
            for (int p = s0; p < e; p++) if (F->dk_upos[F->uri[p]] >= 0) {
                const int ti = F->uri[p]; const double tv = F->urv[p]; F->uri[p] = F->uri[i]; F->urv[p] = F->urv[i]; F->uri[i] = ti; F->urv[i] = tv; i++; }
            F->dk_urin[t] = i - s0;
            cd = 0; for (int q = t + 1; q < nce; q++) cd += Dd[(size_t)q * n + t] != 0;
            if (cd != i - s0) ok = 0;
        }
        if (ok) F->dk_un = 1;
        else { free(F->dk_upos); free(F->dk_ucpre); free(F->dk_urin); F->dk_upos = F->dk_ucpre = F->dk_urin = NULL; F->dk_un = 0; }
    }
    /* 7. the basis reordered: the position of each column is its pivot row */
    {
        int *nv = F->dfs_pos;
        for (int j = 0; j < m; j++) nv[rowof[j]] = var[j];
        memcpy(var, nv, sizeof(int) * m);
    }
    F->nnz_l = nlz; F->nnz_u0 = nu; F->nnz_u = nu; F->nnz_r = 0;
    if (ucp_chk_on()) ucp_check(F, "after a factorization");
    /* the work of the factorization in entries touched: the elimination's updates (counted above), and the passes
     * over the basis' entries and over the rows that every factorization makes (setting up the active matrix and the
     * count lists, the transposes of L and U, the reordering: about a dozen per row and four per entry) */
    F->factor_work += 4.0 * (nzs + nlz + nu) + 12.0 * m;
    if (!F->rstart) { F->rcapn = 256; F->rpiv = xmalloc(sizeof(int) * F->rcapn); F->rstart = xmalloc(sizeof(int) * (F->rcapn + 1)); }
    F->rstart[0] = 0;
    if (!F->ridx) { F->rcap = 4 * m + 1024; F->ridx = xmalloc(sizeof(int) * F->rcap); F->rval = xmalloc(sizeof(double) * F->rcap); }
    if (!F->rnext) { F->rnext = xmalloc(sizeof(int) * F->rcap); F->reta = xmalloc(sizeof(int) * F->rcap); }
    if (!F->rthead) { F->rthead = xmalloc(sizeof(int) * ((size_t)m + 1)); F->rtcnt = xmalloc(sizeof(int) * ((size_t)m + 1)); }
    memset(F->rthead, 0xff, sizeof(int) * (size_t)m); memset(F->rtcnt, 0, sizeof(int) * (size_t)m);
    memset(F->wmark, 0, sizeof(int) * (size_t)m);
    /* the work arrays back to the store (the recorded entries and the active matrix's storage may have moved) */
    W->T = T;
    if (A.nccomp) { W->ci = A.ci; W->cv = A.cv; W->cicap = A.ccap; }
    if (A.nrcomp) { W->ri = A.ri; W->ricap = A.rcap; }
    free(defj); free(repl); free(lz_col); free(lz_tl); free(lz_heap); free(lz_x); free(lz_xm);
    double zmx_ = 0; if (zc) for (int i = 0; i < 2 * m; i++) zmx_ = fmax(zmx_, fabs(zc[i]));
    free(zc); free(sc);
    {   /* (a diagnostic: BRISK_SXLUDBG=1) the sizes of the factors' entries */
        static int dbg = -1; if (dbg < 0) dbg = getenv("BRISK_SXLUDBG") != NULL;
        if (dbg) {
            double lmx = 0, umx = 0, dmn = 1e300, dmx = 0; int nd1 = 0;
            for (int q = 0; q < F->lstart[F->nl]; q++) lmx = fmax(lmx, fabs(F->lval[q]));
            for (int i = 0; i < m; i++) { for (int q = F->ucs[i]; q < F->ucs[i] + F->ucl[i]; q++) umx = fmax(umx, fabs(F->ucv[q])); const double d = fabs(F->udiag[i]); if (d < dmn) dmn = d; if (d > dmx) dmx = d; nd1 += d != 1.0; }
            fprintf(stderr, "[lu] m %d: %d logicals, %d pivots in all, %d replaced; L: %d columns, largest entry %.2e; U: largest off-diagonal entry %.2e, diagonal %.2e .. %.2e (%d not 1); the condition estimate's largest entry %.2e\n", m, nlog, np, nout, F->nl, lmx, umx, dmn, dmx, nd1, zmx_);
        }
    }
    return nout;
}

/* the last factorization's time by a model of its parts, in seconds: the dense kernel's work at 1.24e-10 s a unit, the
 * fronts' at 1e-10 s, the rest of the elimination at 2.5e-9 s, and 2.6e-8 s for each entry of L and U (their lists by
 * columns and by rows, the order of U, the dense block's entries recorded one by one). The dense kernel's and the entries'
 * rates are fitted to the measured times of 156 factorizations of the crossover's bases of eight LPs (4 threads; the
 * factorization with the basic values computed after it), the other two taken from the block factorization's switch; the
 * fit is within 0.7 to 1.4 of the measured time on each LP, where the work alone (the first form, 3 December 2026) gave
 * 0.2 to 0.7. A modelled time, never a measured one: what is decided by it is the same on every run. */
double sxlu_factor_time(const SxLU *F) {
    const double ws = F->factor_work - F->factor_wd - F->factor_wf;
    return 1.24e-10 * F->factor_wd + 1.0e-10 * F->factor_wf + 2.5e-9 * (ws > 0 ? ws : 0) + 2.6e-8 * ((double)F->lstart[F->nl] + (double)F->ucend);
}
/* ---------------------------------------------------------------- solves */
/* the density below which a solve is hypersparse (a depth-first search for the reach, then the work on it alone); the
 * switch BRISK_SXHYPER: an experiment (23 October 2026) */
/* (read once: called for every solve, its getenv was 3 % of ken-18's instructions, LP, 24 October 2026) */
static double trk_thr(double ht) { static double t = -1; if (t < 0) { const char *e = getenv("BRISK_SXTRACKD"); t = e ? atof(e) : 0; } return t > 0 ? t : ht; }
static double hyper_thr(void) { static double t = -1; if (t < 0) { const char *e = getenv("BRISK_SXHYPER"); t = e ? atof(e) : 0.1; } return t; }
/* (24 October 2026, the night) the hypersparse solve costs its searches' edges, the sweep a pass over the pivots (the
 * columns of L, the pivots of U with work, the rows); the numeric work is the same. A direction whose recent hypersparse
 * solves examined more edges than a quarter of that pass sweeps instead, with a hypersparse trial every 32 solves (to
 * follow the basis). Only the solves with the factorization's own scratch space (one at a time, so the same choice on
 * every run). sing44 (LP): the searches were more than half the dual method's time. */
static int hy_allow(SxLU *F, int d) {
    const double pass = (double)F->nl + F->nuz + F->m;
    if (F->hy_e[d] <= 0.25 * pass) return 1;
    if (--F->hy_p[d] <= 0) { F->hy_p[d] = 32; return 1; }
    return 0;
}
static void hy_note(SxLU *F, int d, long edges) { F->hy_e[d] = F->hy_e[d] > 0 ? 0.9 * F->hy_e[d] + 0.1 * (double)edges : (double)edges + 1e-9; }
/* depth-first search from the nonzeros of x over the graph (start/len/adj keyed by row id); the reached
 * rows in postorder in F->wlist (count returned); F->wmark used and cleared by the caller */
static int dfs(SxWs *W, const SxVec *x, const int *start, const int *len, const int *adj) {
    unsigned char *mark = W->dmark; int *stk = W->stack, *pos = W->dfs_pos, *outl = W->wlist;
    int nout = 0; long ed = 0;
    for (int k = 0; k < x->cnt; k++) {
        const int r0 = x->idx[k];
        if (mark[r0]) continue;
        int top = 0; stk[0] = r0; pos[0] = 0; mark[r0] = 1; ed += len[r0];
        while (top >= 0) {
            const int r = stk[top];
            const int s = start[r], l = len[r];
            int p = pos[top];
            while (p < l && mark[adj[s + p]]) p++;
            if (p < l) {
                const int nx = adj[s + p];
                pos[top] = p + 1;
                /* (31 October 2026) the next candidate's start and length fetched ahead: each row reached costs two cache
                 * misses there, and the search was 31 % of a multicommodity flow's dual simplex method (S_mc2, LP) */
                if (p + 1 < l) { const int nn = adj[s + p + 1]; __builtin_prefetch(start + nn); __builtin_prefetch(len + nn); }
                mark[nx] = 1; top++; stk[top] = nx; pos[top] = 0; ed += len[nx];
            } else { outl[nout++] = r; top--; }
        }
    }
    W->nedges += ed;
    return nout;
}
static void unmark(SxWs *W, int nout) { for (int k = 0; k < nout; k++) W->dmark[W->wlist[k]] = 0; }
/* the factorization's own scratch space, as a workspace */
static SxWs own_ws(SxLU *F) { SxWs W; W.m = F->m; W.stack = F->stack; W.wmark = F->wmark; W.wlist = F->wlist; W.dfs_pos = F->dfs_pos; W.dmark = F->dmark; W.nflops = 0; W.nedges = 0; W.ndk = 0; W.ubm = F->ubm; W.ubs = F->ubs; return W; }
void sxws_init(SxWs *W, int m) {
    W->m = m; W->stack = malloc(sizeof(int) * (2 * (size_t)m + 2)); W->wmark = calloc((size_t)m + 1, sizeof(int));
    W->wlist = malloc(sizeof(int) * ((size_t)m + 1)); W->dfs_pos = malloc(sizeof(int) * ((size_t)m + 1)); W->dmark = calloc((size_t)m + 1, 1); W->nflops = 0; W->nedges = 0; W->ndk = 0;
    W->ubm = calloc(2 * (size_t)m / 64 + 2, sizeof(unsigned long long)); W->ubs = calloc(2 * (size_t)m / 4096 + 2, sizeof(unsigned long long));
    if (!W->stack || !W->wmark || !W->wlist || !W->dfs_pos || !W->dmark) { fprintf(stderr, "brisk: out of memory (simplex)\n"); exit(1); }
}
void sxws_free(SxWs *W) { free(W->stack); free(W->wmark); free(W->wlist); free(W->dfs_pos); free(W->dmark); free(W->ubm); free(W->ubs); memset(W, 0, sizeof *W); }

/* the forward solve keeps its list of nonzeros as it goes when the pivots of U with work are fewer than half the rows
 * (a basis mostly of logicals: a pass over all rows to find the nonzeros would cost more than the solve); otherwise
 * one pass at the end (cheaper than a test per update) */
#define TRACK(F) ((F)->nuz < (F)->m / 2)
/* x <- L^{-1} x */
/* (24 November 2026) The dense block's four triangular solves, written here instead of calls of the BLAS: by blocks of DKK_NB
 * columns, the part of a block inside its own rows by one thread, the part outside by all (the rows below or above the block
 * in chunks for the two solves that subtract a column at a time; the block's columns' sums against the part of the solution
 * already known for the two transposed ones). Each entry's operations and their order are fixed by the code and do not depend
 * on the number of threads or on where a chunk ends (a sum over a column is taken in eight partial sums by position, added in
 * a fixed order), so the result is the same bits at any thread count. One right-hand side through a triangle of order 3,234 is
 * 42 MB of memory traffic and nothing else: on one thread 3.8 ms. BRISK_SXLUDKP=0: the BLAS calls of before (a test) */
#define DKK_NB 64
#define DKK_MIN 1024        /* (the order from which the threads are used) */
static int dkp_on(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_SXLUDKP"); v = !(e_ && atoi(e_) == 0); } return v; }
static int dkk_threads(int k) {
    static int mn_ = -1; if (mn_ < 0) { const char *e_ = getenv("BRISK_SXLUDKPMIN"); mn_ = e_ ? atoi(e_) : DKK_MIN; }   /* (a test switch: the order from which the threads are used) */
    if (k < mn_ || omp_in_parallel()) return 1;
    const int t = omp_get_max_threads();
    return t < 1 ? 1 : t;
}
/* the sum of a[i] * y[i] over i in [i0, i1), in eight partial sums by the position i modulo 8 (the position in the block, not
 * the place in the range), added in a fixed order: a stretch of zeros of y left out of the range at either end does not change
 * the result, so the same vector gives the same bits wherever its first and last nonzeros were found */
static inline double dkk_dot(const double *restrict a, const double *restrict y, int i0, int i1) {
    double s[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }; int i = i0;
    for (; i < i1 && (i & 7); i++) s[i & 7] += a[i] * y[i];
    for (; i + 8 <= i1; i += 8) for (int t = 0; t < 8; t++) s[t] += a[i + t] * y[i + t];
    for (; i < i1; i++) s[i & 7] += a[i] * y[i];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}
/* rows [r0, r1) of w, less the block's columns [jb, je) of A times the block's solution xb (the columns in increasing order, or
 * in decreasing order: down) */
static inline void dkk_rows(const double *restrict A, int lda, double *restrict w, const double *restrict xb, int r0, int r1, int jb, int je, int down) {
    for (int a = r0; a < r1; a += 2048) {
        const int b = a + 2048 < r1 ? a + 2048 : r1;
        if (!down) for (int j = jb; j < je; j++) { const double xj = xb[j - jb]; if (xj == 0) continue; const double *restrict c = A + (size_t)j * lda; for (int i = a; i < b; i++) w[i] -= c[i] * xj; }
        else for (int j = je - 1; j >= jb; j--) { const double xj = xb[j - jb]; if (xj == 0) continue; const double *restrict c = A + (size_t)j * lda; for (int i = a; i < b; i++) w[i] -= c[i] * xj; }
    }
}
/* w <- L^{-1} w for the unit lower trapezoid A (nrow rows, k columns): column by column, forward */
static void dkk_low_fwd(const double *A, int lda, int nrow, int k, double *w) {
    const int nt = dkk_threads(k);
    double xb_[DKK_NB];
    #pragma omp parallel num_threads(nt) if (nt > 1)
    for (int jb = 0; jb < k; jb += DKK_NB) {
        const int je = jb + DKK_NB < k ? jb + DKK_NB : k;
        #pragma omp single
        {   for (int j = jb; j < je; j++) { const double xj = w[j]; if (xj == 0) continue; const double *c = A + (size_t)j * lda; for (int i = j + 1; i < je; i++) w[i] -= c[i] * xj; }
            for (int j = jb; j < je; j++) xb_[j - jb] = w[j]; }
        const int nr = nrow - je, tn = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int t = 0; t < tn; t++) {
            const int r0 = je + (int)((long)nr * t / tn), r1 = je + (int)((long)nr * (t + 1) / tn);
            dkk_rows(A, lda, w, xb_, r0, r1, jb, je, 0);
        }
    }
}
/* w <- L^{-T} w for the same trapezoid: column by column, backward, each column's sum against the rows below it. The blocks
 * end at multiples of DKK_NB (the last one at k), so that a row is inside or outside its column's block by its position alone */
static void dkk_low_bwd(const double *A, int lda, int nrow, int k, double *w) {
    const int nt = dkk_threads(k);
    double sb_[DKK_NB];
    #pragma omp parallel num_threads(nt) if (nt > 1)
    for (int je = k; je > 0; je = (je - 1) & ~(DKK_NB - 1)) {
        const int jb = (je - 1) & ~(DKK_NB - 1);
        #pragma omp for schedule(static)
        for (int j = jb; j < je; j++) sb_[j - jb] = nrow > je ? dkk_dot(A + (size_t)j * lda, w, je, nrow) : 0.0;
        #pragma omp single
        for (int j = je - 1; j >= jb; j--) { const double *c = A + (size_t)j * lda; double t = w[j] - sb_[j - jb]; for (int i = j + 1; i < je; i++) t -= c[i] * w[i]; w[j] = t; }
    }
}
/* w <- U^{-1} w for the upper triangle A of order k: column by column, backward */
static void dkk_up_bwd(const double *A, int lda, int k, double *w) {
    const int nt = dkk_threads(k);
    double xb_[DKK_NB];
    #pragma omp parallel num_threads(nt) if (nt > 1)
    for (int je = k; je > 0; je -= DKK_NB) {
        const int jb = je - DKK_NB > 0 ? je - DKK_NB : 0;
        #pragma omp single
        {   for (int j = je - 1; j >= jb; j--) { const double *c = A + (size_t)j * lda; const double xj = w[j] / c[j]; w[j] = xj; if (xj == 0) continue; for (int i = jb; i < j; i++) w[i] -= c[i] * xj; }
            for (int j = jb; j < je; j++) xb_[j - jb] = w[j]; }
        const int tn = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int t = 0; t < tn; t++) {
            const int r0 = (int)((long)jb * t / tn), r1 = (int)((long)jb * (t + 1) / tn);
            dkk_rows(A, lda, w, xb_, r0, r1, jb, je, 1);
        }
    }
}
/* w <- U^{-T} w, the entries before t0 being zero: column by column, forward from t0, each column's sum against the rows above
 * it; the blocks start at multiples of DKK_NB */
static void dkk_up_fwd(const double *A, int lda, int t0, int k, double *w) {
    const int nt = dkk_threads(k - t0);
    double sb_[DKK_NB];
    #pragma omp parallel num_threads(nt) if (nt > 1)
    for (int jb = t0 & ~(DKK_NB - 1); jb < k; jb += DKK_NB) {
        const int je = jb + DKK_NB < k ? jb + DKK_NB : k, j0 = jb > t0 ? jb : t0;
        #pragma omp for schedule(static)
        for (int j = j0; j < je; j++) sb_[j - jb] = jb > t0 ? dkk_dot(A + (size_t)j * lda, w, t0, jb) : 0.0;
        #pragma omp single
        for (int j = j0; j < je; j++) { const double *c = A + (size_t)j * lda; double t = w[j] - sb_[j - jb]; for (int i = j0; i < j; i++) t -= c[i] * w[i]; w[j] = t / c[j]; }
    }
}
/* (25 November 2026) The two forward solves of the dense block for nb right-hand sides at once (W: nb vectors of ldw entries,
 * one after the other). One right-hand side through the triangle is all memory traffic (the comment above); here a piece of
 * the triangle (DKK_NB columns by DKK_MR rows, a quarter of a megabyte) is read once and applied to every right-hand side
 * while it is in the cache, four of the block's columns at a time (dkk_rows4). Each entry of each right-hand side gets the
 * same operations in the same order whatever the pieces and the threads: the same bits at any thread count (not the bits of
 * dkk_low_fwd and dkk_up_bwd, which take the columns one at a time). */
#define DKK_MR 512
/* dkk_rows for the solves of several right-hand sides: four columns of the block at a time (one read and one write of w for
 * four columns; a fixed order of the four products' sum), the columns in increasing or decreasing order */
static inline void dkk_rows4(const double *restrict A, int lda, double *restrict w, const double *restrict xb, int r0, int r1, int jb, int je, int down) {
    const int nc = je - jb;
    for (int q = 0; q < nc; ) {
        const int left = nc - q;
        if (left >= 4) {
            const int j0 = down ? je - 1 - q : jb + q, st = down ? -1 : 1;
            const double x0 = xb[j0 - jb], x1 = xb[j0 + st - jb], x2 = xb[j0 + 2 * st - jb], x3 = xb[j0 + 3 * st - jb];
            q += 4;
            if (x0 == 0 && x1 == 0 && x2 == 0 && x3 == 0) continue;
            const double *restrict c0 = A + (size_t)j0 * lda, *restrict c1 = A + (size_t)(j0 + st) * lda, *restrict c2 = A + (size_t)(j0 + 2 * st) * lda, *restrict c3 = A + (size_t)(j0 + 3 * st) * lda;
            for (int i = r0; i < r1; i++) w[i] -= (c0[i] * x0 + c1[i] * x1) + (c2[i] * x2 + c3[i] * x3);
        } else {
            const int j = down ? je - 1 - q : jb + q; const double xj = xb[j - jb];
            q++;
            if (xj == 0) continue;
            const double *restrict c = A + (size_t)j * lda;
            for (int i = r0; i < r1; i++) w[i] -= c[i] * xj;
        }
    }
}
static void dkk_low_fwd_multi(const double *A, int lda, int nrow, int k, double *W, int ldw, int nb) {
    const int nt = dkk_threads(k);
    double *xb = xmalloc(sizeof(double) * DKK_NB * (size_t)nb);
    #pragma omp parallel num_threads(nt) if (nt > 1)
    for (int jb = 0; jb < k; jb += DKK_NB) {
        const int je = jb + DKK_NB < k ? jb + DKK_NB : k;
        #pragma omp for schedule(static)
        for (int r = 0; r < nb; r++) {
            double *w = W + (size_t)r * ldw;
            for (int j = jb; j < je; j++) { const double xj = w[j]; if (xj == 0) continue; const double *c = A + (size_t)j * lda; for (int i = j + 1; i < je; i++) w[i] -= c[i] * xj; }
            for (int j = jb; j < je; j++) xb[(size_t)r * DKK_NB + j - jb] = w[j];
        }
        const int nch = (nrow - je + DKK_MR - 1) / DKK_MR;
        #pragma omp for schedule(static)
        for (int ch = 0; ch < nch; ch++) {
            const int r0 = je + ch * DKK_MR, r1 = r0 + DKK_MR < nrow ? r0 + DKK_MR : nrow;
            for (int r = 0; r < nb; r++) dkk_rows4(A, lda, W + (size_t)r * ldw, xb + (size_t)r * DKK_NB, r0, r1, jb, je, 0);
        }
    }
    free(xb);
}
static void dkk_up_bwd_multi(const double *A, int lda, int k, double *W, int ldw, int nb) {
    const int nt = dkk_threads(k);
    double *xb = xmalloc(sizeof(double) * DKK_NB * (size_t)nb);
    #pragma omp parallel num_threads(nt) if (nt > 1)
    for (int je = k; je > 0; je -= DKK_NB) {
        const int jb = je - DKK_NB > 0 ? je - DKK_NB : 0;
        #pragma omp for schedule(static)
        for (int r = 0; r < nb; r++) {
            double *w = W + (size_t)r * ldw;
            for (int j = je - 1; j >= jb; j--) { const double *c = A + (size_t)j * lda; const double xj = w[j] / c[j]; w[j] = xj; if (xj == 0) continue; for (int i = jb; i < j; i++) w[i] -= c[i] * xj; }
            for (int j = jb; j < je; j++) xb[(size_t)r * DKK_NB + j - jb] = w[j];
        }
        const int nch = (jb + DKK_MR - 1) / DKK_MR;
        #pragma omp for schedule(static)
        for (int ch = 0; ch < nch; ch++) {
            const int r0 = ch * DKK_MR, r1 = r0 + DKK_MR < jb ? r0 + DKK_MR : jb;
            for (int r = 0; r < nb; r++) dkk_rows4(A, lda, W + (size_t)r * ldw, xb + (size_t)r * DKK_NB, r0, r1, jb, je, 1);
        }
    }
    free(xb);
}
/* (25 November 2026) nb forward solves at once, x[r] <- B^{-1} x[r] (dense vectors of m entries), through factors that have
 * not been updated since their factorization and have a dense block: each right-hand side takes the steps of the plain
 * forward solve (L's columns before the block, the block of L, U's pivots after the block, the block of U, the rest of U),
 * the two dense blocks for all of them together. Returns 0, nothing done, when the factors are not in that state. */
int sxlu_ftran_multi(SxLU *F, int nb, double **x) {
    if (!F->dk_n || !F->dk_un || F->nr || F->nupd || F->dk_nl1 != F->nl) return 0;
    const int n = F->dk_n, nce = F->dk_nce; const int *row = F->dk_row, *pos = F->dk_upos;
    for (int t = 0; t < nce; t++) if (pos[row[t]] != t) return 0;
    int kf = -1; for (int k = F->nuz - 1; k >= 0 && kf < 0; k--) { const int r = F->uz[k]; if (r >= 0 && pos[r] >= 0) kf = k; }
    if (kf < 0) return 0;
    const int par = !omp_in_parallel() && nb > 1;
    double *WW = xmalloc(sizeof(double) * (size_t)n * (size_t)nb);
    #pragma omp parallel for schedule(static) if (par)
    for (int q = 0; q < nb; q++) {
        double *v = x[q], *w = WW + (size_t)q * n;
        for (int l = 0; l < F->dk_nl0; l++) {
            const double xr = v[F->lrow[l]];
            if (xr == 0) continue;
            for (int p = F->lstart[l]; p < F->lstart[l + 1]; p++) v[F->lidx[p]] -= F->lval[p] * xr;
        }
        for (int i = 0; i < n; i++) w[i] = v[row[i]];
    }
    dkk_low_fwd_multi(F->dk_L, n, n, nce, WW, n, nb);
    #pragma omp parallel for schedule(static) if (par)
    for (int q = 0; q < nb; q++) {
        double *v = x[q], *w = WW + (size_t)q * n;
        for (int i = 0; i < n; i++) v[row[i]] = w[i];
        for (int k = F->nuz - 1; k > kf; k--) {
            const int r = F->uz[k];
            if (r < 0 || v[r] == 0) continue;
            const double xr = v[r] * F->urecip[r];
            v[r] = xr;
            for (int p = F->ucs[r]; p < F->ucs[r] + F->ucl[r]; p++) v[F->uci[p]] -= F->ucv[p] * xr;
        }
        for (int t = 0; t < nce; t++) w[t] = v[row[t]];
    }
    dkk_up_bwd_multi(F->dk_L, n, nce, WW, n, nb);
    #pragma omp parallel for schedule(static) if (par)
    for (int q = 0; q < nb; q++) {
        double *v = x[q]; const double *w = WW + (size_t)q * n;
        for (int t = 0; t < nce; t++) v[row[t]] = w[t];
        for (int k = kf; k >= 0; k--) {
            const int r = F->uz[k];
            if (r < 0) continue;
            if (pos[r] >= 0) {
                const double xb = v[r];
                if (xb == 0) continue;
                const int e_ = F->ucs[r] + F->dk_ucpre[pos[r]];
                for (int p = F->ucs[r]; p < e_; p++) v[F->uci[p]] -= F->ucv[p] * xb;
                continue;
            }
            if (v[r] == 0) continue;
            const double xr = v[r] * F->urecip[r];
            v[r] = xr;
            for (int p = F->ucs[r]; p < F->ucs[r] + F->ucl[r]; p++) v[F->uci[p]] -= F->ucv[p] * xr;
        }
    }
    free(WW);
    F->nflops += (long)nb * ((long)nce * nce + (long)(n - nce) * nce + F->m); F->nflops_dk += (long)nb * ((long)nce * nce + (long)(n - nce) * nce);
    return 1;
}
/* (3 December 2026) The two backward solves of the dense block for nb right-hand sides at once. A column of the block is
 * read once and its sum taken against every right-hand side while it is in the cache (dkk_dot, the sums of the single
 * solves); each right-hand side gets the operations of dkk_low_bwd and dkk_up_fwd on it alone, in the same order: the same
 * bits as those, whatever its first and last nonzeros, at any thread count. */
static void dkk_low_bwd_multi(const double *A, int lda, int nrow, int k, double *W, int ldw, int nb) {
    const int nt = dkk_threads(k);
    double *sb = xmalloc(sizeof(double) * DKK_NB * (size_t)nb);
    #pragma omp parallel num_threads(nt) if (nt > 1)
    for (int je = k; je > 0; je = (je - 1) & ~(DKK_NB - 1)) {
        const int jb = (je - 1) & ~(DKK_NB - 1);
        #pragma omp for schedule(static)
        for (int j = jb; j < je; j++) {
            const double *c = A + (size_t)j * lda;
            for (int r = 0; r < nb; r++) sb[(size_t)r * DKK_NB + j - jb] = nrow > je ? dkk_dot(c, W + (size_t)r * ldw, je, nrow) : 0.0;
        }
        #pragma omp for schedule(static)
        for (int r = 0; r < nb; r++) {
            double *w = W + (size_t)r * ldw; const double *sr = sb + (size_t)r * DKK_NB;
            for (int j = je - 1; j >= jb; j--) { const double *c = A + (size_t)j * lda; double t = w[j] - sr[j - jb]; for (int i = j + 1; i < je; i++) t -= c[i] * w[i]; w[j] = t; }
        }
    }
    free(sb);
}
static void dkk_up_fwd_multi(const double *A, int lda, int k, double *W, int ldw, int nb) {
    const int nt = dkk_threads(k);
    double *sb = xmalloc(sizeof(double) * DKK_NB * (size_t)nb);
    #pragma omp parallel num_threads(nt) if (nt > 1)
    for (int jb = 0; jb < k; jb += DKK_NB) {
        const int je = jb + DKK_NB < k ? jb + DKK_NB : k;
        #pragma omp for schedule(static)
        for (int j = jb; j < je; j++) {
            const double *c = A + (size_t)j * lda;
            for (int r = 0; r < nb; r++) sb[(size_t)r * DKK_NB + j - jb] = jb > 0 ? dkk_dot(c, W + (size_t)r * ldw, 0, jb) : 0.0;
        }
        #pragma omp for schedule(static)
        for (int r = 0; r < nb; r++) {
            double *w = W + (size_t)r * ldw; const double *sr = sb + (size_t)r * DKK_NB;
            for (int j = jb; j < je; j++) { const double *c = A + (size_t)j * lda; double t = w[j] - sr[j - jb]; for (int i = jb; i < j; i++) t -= c[i] * w[i]; w[j] = t / c[j]; }
        }
    }
    free(sb);
}
/* (3 December 2026) nb backward solves at once, y[q] <- B^{-T} y[q] (dense vectors of m entries), through factors with a dense
 * block of L, updated since their factorization or not: each right-hand side takes the steps of the plain backward solve
 * without its searches (U's pivots in their order with the block of U at its first pivot, when that block is in use; the
 * row etas; the block of L, its rows' entries before the block, the earlier rows), the dense blocks for all of them
 * together. One right-hand side through a dense triangle is all memory traffic; here the triangle is read once for all
 * of them. Returns 0, nothing done, when the factors have no dense block of L. */
int sxlu_btran_multi(SxLU *F, int nb, double **y) {
    if (!F->dk_n || nb < 1) return 0;
    const int n = F->dk_n, nce = F->dk_nce; const int *row = F->dk_row, *pos = F->dk_upos;
    int kb = -1;
    if (F->dk_un) for (int k = 0; k < F->nord && kb < 0; k++) { const int r = F->uord[k]; if (r >= 0 && pos[r] >= 0) kb = k; }
    const int par = !omp_in_parallel() && nb > 1;
    double *WW = xmalloc(sizeof(double) * (size_t)n * (size_t)nb);
    #pragma omp parallel for schedule(static) if (par)
    for (int q = 0; q < nb; q++) {
        double *v = y[q], *w = WW + (size_t)q * n;
        const int ke = kb >= 0 ? kb : F->nord;
        for (int k = 0; k < ke; k++) {
            const int r = F->uord[k];
            if (r < 0 || v[r] == 0) continue;
            const double yr = v[r] * F->urecip[r];
            v[r] = yr;
            for (int p = F->urs[r]; p < F->urs[r] + F->url[r]; p++) v[F->uri[p]] -= F->urv[p] * yr;
        }
        if (kb >= 0) for (int t = 0; t < nce; t++) { const int r = row[t]; w[t] = pos[r] == t ? v[r] : 0; }
    }
    if (kb >= 0) {
        dkk_up_fwd_multi(F->dk_L, n, nce, WW, n, nb);
        #pragma omp parallel for schedule(static) if (par)
        for (int q = 0; q < nb; q++) {
            double *v = y[q]; const double *w = WW + (size_t)q * n;
            for (int t = 0; t < nce; t++) { const int r = row[t]; if (pos[r] == t) v[r] = w[t]; }
            for (int k = kb; k < F->nord; k++) {
                const int r = F->uord[k];
                if (r < 0) continue;
                if (pos[r] >= 0) {      /* (a pivot of the block: its row's entries in appended columns) */
                    const double yb = v[r];
                    if (yb == 0) continue;
                    const int e_ = F->urs[r] + F->url[r];
                    for (int p = F->urs[r] + F->dk_urin[pos[r]]; p < e_; p++) v[F->uri[p]] -= F->urv[p] * yb;
                    continue;
                }
                if (v[r] == 0) continue;
                const double yr = v[r] * F->urecip[r];
                v[r] = yr;
                for (int p = F->urs[r]; p < F->urs[r] + F->url[r]; p++) v[F->uri[p]] -= F->urv[p] * yr;
            }
        }
    }
    #pragma omp parallel for schedule(static) if (par)
    for (int q = 0; q < nb; q++) {
        double *v = y[q], *w = WW + (size_t)q * n;
        for (int e = F->nr - 1; e >= 0; e--) {
            const double yr = v[F->rpiv[e]];
            if (yr == 0) continue;
            for (int p = F->rstart[e]; p < F->rstart[e + 1]; p++) v[F->ridx[p]] -= F->rval[p] * yr;
        }
        for (int i = 0; i < n; i++) w[i] = v[row[i]];
    }
    dkk_low_bwd_multi(F->dk_L, n, n, nce, WW, n, nb);
    #pragma omp parallel for schedule(static) if (par)
    for (int q = 0; q < nb; q++) {
        double *v = y[q]; const double *w = WW + (size_t)q * n;
        for (int i = 0; i < nce; i++) v[row[i]] = w[i];
        for (int i = 0; i < n; i++) {
            const int r = row[i]; const double yr = v[r];
            if (yr == 0) continue;
            const int e = F->lrstart[r] + F->dk_lrpre[i];
            for (int p = F->lrstart[r]; p < e; p++) v[F->lridx[p]] -= F->lrval[p] * yr;
        }
        for (int k = F->dk_nro; k < F->nlrorder; k++) {
            const int r = F->lrorder[k]; const double yr = v[r];
            if (yr == 0) continue;
            for (int p = F->lrstart[r]; p < F->lrstart[r + 1]; p++) v[F->lridx[p]] -= F->lrval[p] * yr;
        }
    }
    free(WW);
    F->nflops += (long)nb * ((long)nce * nce + (long)(n - nce) * nce + F->m); F->nflops_dk += (long)nb * ((long)nce * nce + (long)(n - nce) * nce);
    return 1;
}
/* the dense block of U in a forward solve: the block's pivots that are still in the basis, solved together (x_b <- U_bb^{-1}
 * x_b; a pivot that left has a unit diagonal and nothing else in the array, and is not read or written) */
static void dk_ftran_u(SxLU *F, SxWs *W, SxVec *x, int track) {
    const int n = F->dk_n, nce = F->dk_nce; double *v = x->val; const double *D = F->dk_L; const int *row = F->dk_row, *pos = F->dk_upos;
    double *w = xmalloc(sizeof(double) * ((size_t)nce + 1));
    int t1 = -1;
    for (int t = 0; t < nce; t++) { const int r = row[t]; if (pos[r] == t) { w[t] = v[r]; if (w[t] != 0) t1 = t; } else w[t] = 0; }
    if (t1 >= 0) {            /* (the pivots after the last nonzero stay zero) */
        const int k = t1 + 1, one = 1;
        if (dkp_on()) dkk_up_bwd(D, n, k, w); else SXL_BL(dtrsv_)("U", "N", "N", &k, D, &n, w, &one);
        if (track) {
            int *idx = x->idx, cnt = x->cnt;
            for (int t = 0; t < k; t++) { const int r = row[t]; if (pos[r] != t) continue; if (v[r] == 0) { if (w[t] != 0) { idx[cnt++] = r; v[r] = w[t]; } } else v[r] = w[t] != 0 ? w[t] : 1e-300; }
            x->cnt = cnt;
        } else for (int t = 0; t < k; t++) { const int r = row[t]; if (pos[r] == t) v[r] = w[t]; }
        W->nflops += (long)k * (k + 1) / 2 + nce;
        W->ndk += (long)k * (k + 1) / 2;
        dk_fl_ += (double)k * (k + 1) / 2; dk_n_ += nce; dk_calls_++;
    }
    free(w);
}
/* the same in a backward solve (y_b <- U_bb^{-T} y_b) */
static void dk_btran_u(SxLU *F, SxWs *W, double *v) {
    const int n = F->dk_n, nce = F->dk_nce; const double *D = F->dk_L; const int *row = F->dk_row, *pos = F->dk_upos;
    double *w = xmalloc(sizeof(double) * ((size_t)nce + 1));
    int t0 = -1;
    for (int t = 0; t < nce; t++) { const int r = row[t]; if (pos[r] == t) { w[t] = v[r]; if (t0 < 0 && w[t] != 0) t0 = t; } else w[t] = 0; }
    if (t0 >= 0) {            /* (the pivots before the first nonzero stay zero) */
        const int k = nce - t0, one = 1;
        if (dkp_on()) dkk_up_fwd(D, n, t0, nce, w); else SXL_BL(dtrsv_)("U", "T", "N", &k, D + (size_t)t0 * n + t0, &n, w + t0, &one);
        for (int t = t0; t < nce; t++) { const int r = row[t]; if (pos[r] == t) v[r] = w[t]; }
        W->nflops += (long)k * (k + 1) / 2 + nce;
        W->ndk += (long)k * (k + 1) / 2;
        dk_fl_ += (double)k * (k + 1) / 2; dk_n_ += nce; dk_calls_++;
    }
    free(w);
}
/* the dense block of L in a forward solve (x <- L_block^{-1} x on the block's rows; track: the list of x's nonzeros kept) */
static void dk_ftran_l(SxLU *F, SxWs *W, SxVec *x, int track) {
    const int n = F->dk_n, nce = F->dk_nce; double *v = x->val; const double *L = F->dk_L; const int *row = F->dk_row;
    double *w = xmalloc(sizeof(double) * ((size_t)n + 1));
    int i0 = -1;
    for (int i = 0; i < n; i++) { w[i] = v[row[i]]; if (i0 < 0 && w[i] != 0) i0 = i; }
    if (i0 >= 0 && i0 < nce) {      /* (the columns before the first nonzero change nothing) */
        const int k = nce - i0, n2 = n - nce, one = 1; const double mone = -1.0, pone = 1.0;
        if (dkp_on()) dkk_low_fwd(L + (size_t)i0 * n + i0, n, n - i0, k, w + i0);
        else {
        SXL_BL(dtrsv_)("L", "N", "U", &k, L + (size_t)i0 * n + i0, &n, w + i0, &one);
        if (n2 > 0) SXL_BL(dgemv_)("N", &n2, &k, &mone, L + (size_t)i0 * n + nce, &n, w + i0, &one, &pone, w + nce, &one);
        }
        if (track == 2) {      /* (after a search: the rows it reached are listed and marked, whatever their values) */
            int *idx = x->idx, cnt = x->cnt; const unsigned char *mk = W->dmark;
            for (int i = i0 + 1; i < n; i++) { const int r = row[i]; if (mk[r]) v[r] = w[i]; else if (w[i] != 0) { idx[cnt++] = r; v[r] = w[i]; } }
            x->cnt = cnt;
        } else if (track) {
            int *idx = x->idx, cnt = x->cnt;
            for (int i = i0 + 1; i < n; i++) { const int r = row[i]; if (v[r] == 0) { if (w[i] != 0) { idx[cnt++] = r; v[r] = w[i]; } } else v[r] = w[i] != 0 ? w[i] : 1e-300; }
            x->cnt = cnt;
        } else for (int i = i0 + 1; i < n; i++) v[row[i]] = w[i];
        W->nflops += (long)k * (k - 1) / 2 + (long)n2 * k + n;
        W->ndk += (long)k * (k - 1) / 2 + (long)n2 * k;
        dk_fl_ += (double)k * (k - 1) / 2 + (double)n2 * k; dk_n_ += n; dk_calls_++;
    }
    free(w);
}
/* the same in a backward solve (y <- L^{-T} y): the block, then its rows' entries before the block */
static void dk_btran_l(SxLU *F, SxWs *W, double *v) {
    const int n = F->dk_n, nce = F->dk_nce; const double *L = F->dk_L; const int *row = F->dk_row;
    double *w = xmalloc(sizeof(double) * ((size_t)n + 1));
    int i1 = -1;
    for (int i = 0; i < n; i++) { w[i] = v[row[i]]; if (w[i] != 0) i1 = i; }
    if (i1 >= 0) {
        const int one = 1; const double mone = -1.0, pone = 1.0;
        int k = nce;
        if (dkp_on()) { if (i1 < nce) k = i1 + 1; else { W->nflops += (long)(i1 + 1 - nce) * nce; W->ndk += (long)(i1 + 1 - nce) * nce; } dkk_low_bwd(L, n, i1 + 1, k, w); }
        else {
        if (i1 >= nce) { const int n2 = i1 + 1 - nce; SXL_BL(dgemv_)("T", &n2, &nce, &mone, L + nce, &n, w + nce, &one, &pone, w, &one); W->nflops += (long)n2 * nce; W->ndk += (long)n2 * nce; }
        else k = i1 + 1;            /* (the rows after the last nonzero change nothing) */
        SXL_BL(dtrsv_)("L", "T", "U", &k, L, &n, w, &one);
        }
        W->nflops += (long)k * (k - 1) / 2 + n;
        W->ndk += (long)k * (k - 1) / 2;
        dk_fl_ += (double)k * (k - 1) / 2; dk_n_ += n; dk_calls_++;
        for (int i = 0; i < k; i++) v[row[i]] = w[i];
        for (int i = 0; i <= i1; i++) {
            const int r = row[i]; const double yr = v[r];
            if (yr == 0) continue;
            const int e = F->lrstart[r] + F->dk_lrpre[i];
            W->nflops += F->dk_lrpre[i];
            for (int p = F->lrstart[r]; p < e; p++) v[F->lridx[p]] -= F->lrval[p] * yr;
        }
    }
    free(w);
}
static void ftran_l(SxLU *F, SxWs *W, SxVec *x, int hyper) {
    double *v = x->val;
    if (hyper) {
        /* (3 December 2026) With a dense block kept, the search stops at the block's pivots (dk_leaf): the columns before the
         * block are applied along the search's order, then the block is solved as the dense triangle from its first
         * nonzero, as the sweep does it. Before, the search went on through the block and its columns were applied entry
         * by entry: on a block of order 1,500 a million indexed operations, 1.5 ms, for the same arithmetic that the
         * triangle does in 0.3 ms (woodlands09, LP: the crossover's 5,077 entering columns) */
        const int nr = dfs(W, x, F->lcs_row, F->lcl_row, F->lidx);
        const int leaf = F->dk_leaf, b0 = F->dk_nl0; int blk = 0;
        for (int k = nr - 1; k >= 0; k--) {
            const int r = W->wlist[k];
            const double xr = v[r];
            if (xr != 0 && F->lpos[r] >= 0) {
                const int l = F->lpos[r];
                if (leaf && l >= b0) { blk = 1; continue; }
                W->nflops += F->lstart[l + 1] - F->lstart[l];
            for (int p = F->lstart[l]; p < F->lstart[l + 1]; p++) v[F->lidx[p]] -= F->lval[p] * xr;
            }
        }
        for (int k = 0; k < nr; k++) x->idx[k] = W->wlist[k];
        x->cnt = nr;
        if (blk) dk_ftran_l(F, W, x, 2);
        unmark(W, nr);
        W->nflops += nr;
    } else if (TRACK(F)) {
        /* (the list of nonzeros kept as entries appear; one that cancels keeps 1e-300 and is pruned afterwards) */
        int *idx = x->idx, cnt = x->cnt;
        for (int l = 0; l < F->nl; l++) {
            if (F->dk_n && l == F->dk_nl0) { x->cnt = cnt; dk_ftran_l(F, W, x, 1); cnt = x->cnt; l = F->dk_nl1 - 1; continue; }
            const double xr = v[F->lrow[l]];
            if (xr == 0) continue;
            W->nflops += F->lstart[l + 1] - F->lstart[l];
            for (int p = F->lstart[l]; p < F->lstart[l + 1]; p++) {
                const int i = F->lidx[p];
                if (v[i] == 0) idx[cnt++] = i;
                v[i] -= F->lval[p] * xr;
                if (v[i] == 0) v[i] = 1e-300;
            }
        }
        x->cnt = cnt;
        W->nflops += F->nl;
    } else {
        for (int l = 0; l < F->nl; l++) {
            if (F->dk_n && l == F->dk_nl0) { dk_ftran_l(F, W, x, 0); l = F->dk_nl1 - 1; continue; }
            const double xr = v[F->lrow[l]];
            if (xr == 0) continue;
            W->nflops += F->lstart[l + 1] - F->lstart[l];
            for (int p = F->lstart[l]; p < F->lstart[l + 1]; p++) v[F->lidx[p]] -= F->lval[p] * xr;
        }
        x->cnt = -1;
        W->nflops += F->nl;
    }
}
/* x <- R_k ... R_1 x. (24 October 2026, the night) With a sparse x, only the etas that read its nonzeros: from each
 * nonzero's list of readers, in the order of the etas (a heap), an eta that makes a new nonzero bringing in that row's later
 * readers; the others would add zero. The same etas with a nonzero sum, in the same order, so the same bits. The pass over
 * every eta was 45 microseconds a solve on lp_beckmann_300's crossover (LP, a basis of 90,000 rows), 12 % of ken-18's dual
 * method. Used when the readers of x's nonzeros are fewer than a quarter of the file's entries; the heap in W->stack, the
 * marks in W->dmark, the etas taken in W->wlist (all free between the solves with L and with U; at most m etas). */
static void ftran_r_hyper(SxLU *F, SxWs *W, SxVec *x) {
    double *v = x->val;
    int *heap = W->stack, *took = W->wlist, nh = 0, nt = 0;
    unsigned char *seen = W->dmark;
    long work = 0;
#define RH_PUSH(e0) do { int q_ = nh++; const int e_ = (e0); while (q_ > 0 && heap[(q_ - 1) / 2] > e_) { heap[q_] = heap[(q_ - 1) / 2]; q_ = (q_ - 1) / 2; } heap[q_] = e_; } while (0)
    const int c0 = x->cnt;
    for (int k = 0; k < c0; k++) {
        const int i = x->idx[k];
        for (int p = F->rthead[i]; p >= 0; p = F->rnext[p]) { const int e = F->reta[p]; work++; if (!seen[e]) { seen[e] = 1; RH_PUSH(e); } }
    }
    while (nh > 0) {
        const int e = heap[0];
        {   /* pop */
            const int last = heap[--nh]; int q = 0;
            for (;;) { int c = 2 * q + 1; if (c >= nh) break; if (c + 1 < nh && heap[c + 1] < heap[c]) c++; if (heap[c] >= last) break; heap[q] = heap[c]; q = c; }
            if (nh > 0) heap[q] = last;
        }
        took[nt++] = e;
        double s = 0;
        for (int p = F->rstart[e]; p < F->rstart[e + 1]; p++) s += F->rval[p] * v[F->ridx[p]];
        work += F->rstart[e + 1] - F->rstart[e];
        if (s != 0) {
            const int r = F->rpiv[e];
            if (v[r] == 0) {
                x->idx[x->cnt++] = r;
                for (int p = F->rthead[r]; p >= 0 && F->reta[p] > e; p = F->rnext[p]) { const int e2 = F->reta[p]; work++; if (!seen[e2]) { seen[e2] = 1; RH_PUSH(e2); } }
            }
            v[r] -= s;
            if (v[r] == 0) v[r] = 1e-300;   /* keeps the index valid; pruned at the end */
        }
    }
#undef RH_PUSH
    for (int k = 0; k < nt; k++) seen[took[k]] = 0;
    W->nflops += work;
}
static void ftran_r(SxLU *F, SxWs *W, SxVec *x) {
    double *v = x->val;
    if (x->cnt >= 0 && F->nr <= F->m && F->rthead) {
        long est = 0; const long tot = F->rstart[F->nr];
        for (int k = 0; k < x->cnt && 4 * est < tot; k++) est += F->rtcnt[x->idx[k]];
        if (4 * est < tot) { ftran_r_hyper(F, W, x); return; }
    }
    for (int e = 0; e < F->nr; e++) {
        double s = 0;
        for (int p = F->rstart[e]; p < F->rstart[e + 1]; p++) s += F->rval[p] * v[F->ridx[p]];
        if (s != 0) {
            const int r = F->rpiv[e];
            if (x->cnt >= 0 && v[r] == 0) x->idx[x->cnt++] = r;
            v[r] -= s;
            if (v[r] == 0) v[r] = 1e-300;   /* keeps the index valid; pruned at the end */
        }
    }
    W->nflops += F->rstart[F->nr];
}
/* (2 December 2026) what a pass over U's pivots found: the share of the recent passes whose result had fewer entries
 * than one per UA_ROWS pivots of the pass, the sparse sweep's budget of rows (a running mean over about ten). A basis whose solves are of two kinds, most results a few
 * hundred entries and some a third of the rows, keeps the callers' running estimate of the density above the sparse limit
 * for some fifteen solves after each dense one, and all of them took the pass (savsched1, LP, the dual simplex method on a
 * basis of 213,000 rows: 1,600 of 4,100 passes with a result below a hundredth of the rows, half a millisecond each where
 * the sparse solve takes microseconds). While the share is a fifth or more, a solve expected dense whose vector is short
 * when it reaches U starts as the sparse sweep, which goes over to the pass once its work shows that the result is not
 * of the sparse kind (ftran_u_bits). savsched1 over four pivot paths (the refactorization weight 9 to 12): 12.6, 15.4,
 * 11.2, 15.2 s -> 12.3, 12.5, 11.1, 14.1 s. BRISK_SXUADAPT=0: off (a test). */
#define UA_ROWS 256L
#define UA_ENTS 128L
static int uadapt_on(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_SXUADAPT"); v = e_ ? atoi(e_) : 1; } return v; }
static inline void pass_note(SxLU *F, long cnt) { F->pass_sp = 0.9 * F->pass_sp + (cnt >= 0 && UA_ROWS * cnt < F->nuz ? 0.1 : 0.0); }
/* (31 October 2026) x <- U^{-1} x by a sweep over the positions of U's order, downward, through a bitmap of the rows reached
 * (and a bitmap of its nonzero words): a row is taken once every later pivot has added to it (the rows a column reaches lie
 * before it, so one downward sweep serves), and its column is applied only when its value is not zero, so a part of the
 * reach where the contributions cancel exactly is not entered. A heap in place of the bitmap cost more than the search it
 * saved (S_mc2's solves 19.6 -> 26.5 s). On a network basis (entries of one size and both signs) the
 * solve for an arc reaches the paths from its two ends to the root of the spanning tree, and above the point where they
 * meet the two contributions cancel: the depth-first search visited about twice the nonzeros it produced (S_mc2, a
 * multicommodity flow, LP: 1,900-2,900 rows reached, 890 nonzero), at about 20 ns an edge, 31 % of the dual simplex
 * method's time. Each row's sum is taken in the order of the positions, the same on every run. */
/* (2 December 2026) adapt: the sweep for a solve that was expected dense (pass_note above). Once it has visited more
 * than one row per UA_ROWS pivots of the pass, or one entry per UA_ENTS, the result is not one of the sparse kind: the marks
 * are dropped and the pivots below the current one are finished by the pass, in the same order, so every sum is the one
 * either route alone would form. What a failed attempt costs is bounded by the budget: about 22 ns a row and 9 ns an
 * entry against the pass's 2 to 3 ns a pivot, so below a tenth of the cheapest pass. Returns 1 when it switched (the
 * result is then not listed: x->cnt < 0), 0 when the sweep ended by itself. */
static int ftran_u_bits(SxLU *F, SxWs *W, SxVec *x, int adapt) {
    double *v = x->val; unsigned long long *bm = W->ubm, *bs = W->ubs; int *out = W->wlist;
    int nout = 0, shi = -1; long work = 0;
    static int ub_chk_ = -1; if (ub_chk_ < 0) ub_chk_ = getenv("BRISK_SXUCPCHK") != NULL;   /* (a check for the tests: every kept position against the order) */
    static int ub_pf_ = -1; if (ub_pf_ < 0) { const char *e_ = getenv("BRISK_SXUBPF"); ub_pf_ = e_ ? atoi(e_) : 2; }   /* (the next row's data fetched ahead, below; tests: 0 off, 1 without its column's head) */
    static int ub_old_ = -1; if (ub_old_ < 0) ub_old_ = getenv("BRISK_SXUCPOFF") != NULL;   /* (a test: the positions looked up per entry, as before 2 December 2026) */
#define UB_SET(pos_) do { const int p_ = (pos_), w_ = p_ >> 6; const unsigned long long b_ = 1ULL << (p_ & 63); \
        if (!(bm[w_] & b_)) { if (!bm[w_]) { bs[w_ >> 6] |= 1ULL << (w_ & 63); if ((w_ >> 6) > shi) shi = w_ >> 6; } bm[w_] |= b_; } } while (0)
    for (int k = 0; k < x->cnt; k++) UB_SET(F->uordpos[x->idx[k]]);
    for (int sw = shi; sw >= 0; sw--)
        while (bs[sw]) {
            const int wb = 63 - __builtin_clzll(bs[sw]), w = (sw << 6) | wb;
            while (bm[w]) {
                const int b = 63 - __builtin_clzll(bm[w]);
                bm[w] &= ~(1ULL << b);
                const int r = F->uord[(w << 6) | b];
                /* (2 December 2026) the next row of the sweep, as far as the marks of this word tell, fetched ahead: its value, its
                 * reciprocal, its column's length and the head of its column (tpl-tub-ws1617, LP: the sweeps 26.3 -> 21.8 s) */
                if (ub_pf_ && bm[w]) {
                    const int r2 = F->uord[(w << 6) | (63 - __builtin_clzll(bm[w]))];
                    __builtin_prefetch(&v[r2]); __builtin_prefetch(&F->urecip[r2]); __builtin_prefetch(&F->ucl[r2]);
                    if (ub_pf_ > 1) { const int s2 = F->ucs[r2]; __builtin_prefetch(&F->uci[s2]); __builtin_prefetch(&F->ucp[s2]); __builtin_prefetch(&F->ucv[s2]); }
                    else __builtin_prefetch(&F->ucs[r2]);
                }
                out[nout++] = r;
                if (v[r] == 0) continue;
                const double xr = v[r] * F->urecip[r];
                v[r] = xr;
                const int s0 = F->ucs[r], l = F->ucl[r];
                work += l;
                if (ub_chk_) for (int p = s0; p < s0 + l; p++) if (F->ucp[p] != F->uordpos[F->uci[p]]) { fprintf(stderr, "[ucp] entry %d of the column of row %d: position %d kept, %d in the order\n", p - s0, r, F->ucp[p], F->uordpos[F->uci[p]]); exit(1); }
                /* (2 December 2026) each entry's place in the pivot order read from ucp, beside the entry, in sequence, where
                 * uordpos[row] was a read at a random place per entry (a basis of 317,389 rows, tpl-tub-ws1617, LP: 2.85e9
                 * entries in 125,157 sweeps, 34.5 -> 26.5 s; an entry of a full pass costs a third of an entry here) */
                if (ub_old_) for (int p = s0; p < s0 + l; p++) { const int i = F->uci[p]; UB_SET(F->uordpos[i]); v[i] -= F->ucv[p] * xr; }
                else for (int p = s0; p < s0 + l; p++) { const int i = F->uci[p]; UB_SET(F->ucp[p]); v[i] -= F->ucv[p] * xr; }
                if (adapt && UA_ROWS * nout + UA_ENTS * work > F->nuz && F->uzpos[r] >= 0) {
                    for (int s2 = sw; s2 >= 0; s2--) { unsigned long long q_ = bs[s2]; while (q_) { const int b2 = 63 - __builtin_clzll(q_); q_ &= ~(1ULL << b2); bm[(s2 << 6) | b2] = 0; } bs[s2] = 0; }
                    const int k0 = F->uzpos[r];
                    for (int k = k0 - 1; k >= 0; k--) {
                        const int r2 = F->uz[k];
                        if (r2 < 0 || v[r2] == 0) continue;
                        const double x2 = v[r2] * F->urecip[r2];
                        v[r2] = x2;
                        const int s2 = F->ucs[r2], l2 = F->ucl[r2];
                        work += l2;
                        for (int p = s2; p < s2 + l2; p++) v[F->uci[p]] -= F->ucv[p] * x2;
                    }
                    x->cnt = -1;
                    W->nflops += work + nout + k0;
                    return 1;
                }
            }
            bs[sw] &= ~(1ULL << wb);
        }
#undef UB_SET
    for (int k = 0; k < nout; k++) x->idx[k] = out[k];
    x->cnt = nout; sxv_prune(x);
    W->nflops += work + nout;
    return 0;
}
static double uv_t[4]; static long uv_n[4]; static double uv_w[4]; static long uv_why[4]; static double uv_ed; static long uv_pout, uv_pm, uv_psp, uv_psp2; static int uv_lw = 5; static long uv_pw[6], uv_pws[6], uv_ad[2], uv_pp; static double uv_adt[2], uv_ppt;
static void uv_print2(void);
static void uv_print(void) { fprintf(stderr, "[uvar] solves with U by the bit sweep: %ld, %.3f s, work %.3g; by the depth-first search: %ld, the searches %.3f s; whole: %ld, %.3f s, work %.3g; passes over the pivots: %ld, %.3f s, work %.3g\n", uv_n[0], uv_t[0], uv_w[0], uv_n[1], uv_t[1], uv_n[2], uv_t[2], uv_w[2], uv_n[3], uv_t[3], uv_w[3]); fprintf(stderr, "[uvar] not hypersparse because: the right-hand side long %ld, the expected density %ld (mean %.3f), the searches' edges %ld, long after L and the row etas %ld\n", uv_why[0], uv_why[1], uv_why[1] ? uv_ed / uv_why[1] : 0.0, uv_why[2], uv_why[3]); }
static int uv_on(void) { static int c = -1; if (c < 0) { c = getenv("BRISK_SXFTPARTS") != NULL; if (c) { atexit(uv_print2); atexit(uv_print); } } return c; }
/* x <- U^{-1} x */
static void ftran_u_(SxLU *F, SxWs *W, SxVec *x, int hyper, int track);
static void ftran_u(SxLU *F, SxWs *W, SxVec *x, int hyper, int track) {
    if (!uv_on()) { ftran_u_(F, W, x, hyper, track); return; }
    const double t_ = lu_now(), n0_ = uv_n[0] + uv_n[1]; const long f0_ = W->nflops; ftran_u_(F, W, x, hyper, track);
    const int k_ = uv_n[0] + uv_n[1] > n0_ ? 2 : 3; uv_t[k_] += lu_now() - t_; uv_n[k_]++;
    if (k_ == 3) { long c_ = 0; if (x->cnt >= 0) c_ = x->cnt; else for (int i = 0; i < F->m; i++) c_ += x->val[i] != 0; uv_pout += c_; uv_pm += F->m; if (10 * c_ < F->m) uv_psp++; if (100 * c_ < F->m) uv_psp2++; uv_pw[uv_lw]++; uv_pws[uv_lw] += 100 * c_ < F->m; uv_lw = 5; } uv_w[k_] += (double)(W->nflops - f0_); if (uv_n[0] > 0 && k_ == 2) uv_w[0] = uv_w[2];
}
static void ftran_u_(SxLU *F, SxWs *W, SxVec *x, int hyper, int track) {
    double *v = x->val;
    if (F->dk_un && !dku_in_ && dku_on() == 2) {
        dku_in_ = 1; SxVec c; sxv_init(&c, F->m); sxv_copy(&c, x);
        F->dk_un = 0; ftran_u(F, W, &c, hyper, track); F->dk_un = 1; ftran_u(F, W, x, 0, track);
        double d = 0, sc = 0; for (int i = 0; i < F->m; i++) { const double a_ = fabs(c.val[i] - v[i]); if (a_ > d) d = a_; if (fabs(c.val[i]) > sc) sc = fabs(c.val[i]); }
        d /= 1e-300 + sc; if (d > dku_maxd_) { dku_maxd_ = d; if (d > 1e-6) fprintf(stderr, "[dku] forward solve: difference %.2e (scale %.2e)\n", d, sc); } dku_nchk_++;
        sxv_free(&c); dku_in_ = 0; return;
    }
    /* (31 October 2026) the sweep while the depth-first solves find a third or more of their reach ending zero;
     * every 16th solve by the depth-first search, to follow the basis */
    if (hyper && x->cnt >= 0 && W->ubm && F->nord <= 2 * F->m && F->hy_canc >= 0.3 && --F->hy_cp > 0) { const double t_ = uv_on() ? lu_now() : 0; ftran_u_bits(F, W, x, 0); if (uv_on()) { uv_t[0] += lu_now() - t_; uv_n[0]++; } return; }
    if (hyper) {
        const double t_ = uv_on() ? lu_now() : 0;
        const int nr = dfs(W, x, F->ucs, F->ucl, F->uci);
        if (uv_on()) { uv_t[1] += lu_now() - t_; uv_n[1]++; }
        for (int k = nr - 1; k >= 0; k--) {
            const int r = W->wlist[k];
            if (v[r] == 0) continue;
            const double xr = v[r] * F->urecip[r];
            v[r] = xr;
            W->nflops += F->ucl[r];
            for (int p = F->ucs[r]; p < F->ucs[r] + F->ucl[r]; p++) v[F->uci[p]] -= F->ucv[p] * xr;
        }
        for (int k = 0; k < nr; k++) x->idx[k] = W->wlist[k];
        x->cnt = nr; unmark(W, nr); sxv_prune(x);
        W->nflops += nr;
        if (nr >= 64) { F->hy_canc = 0.9 * F->hy_canc + 0.1 * (double)(nr - x->cnt) / nr; F->hy_cp = 16; }
    } else if (track && TRACK(F) && x->cnt >= 0) {
        /* the pivots with an empty column and a unit diagonal (the logicals) change nothing: only the others (uz) */
        int *idx = x->idx, cnt = x->cnt, dkdone = 0;
        for (int k = F->nuz - 1; k >= 0; k--) {
            const int r = F->uz[k];
            if (r < 0) continue;
            if (F->dk_un && F->dk_upos[r] >= 0) {      /* (a pivot of the dense block: the block at its first, then the column's entries before the block) */
                if (!dkdone) { x->cnt = cnt; dk_ftran_u(F, W, x, 1); cnt = x->cnt; dkdone = 1; }
                const double xb = v[r];
                if (xb == 0) continue;
                const int e_ = F->ucs[r] + F->dk_ucpre[F->dk_upos[r]];
                W->nflops += e_ - F->ucs[r];
                for (int p = F->ucs[r]; p < e_; p++) { const int i = F->uci[p]; if (v[i] == 0) idx[cnt++] = i; v[i] -= F->ucv[p] * xb; if (v[i] == 0) v[i] = 1e-300; }
                continue;
            }
            if (v[r] == 0) continue;
            const double xr = v[r] * F->urecip[r];
            v[r] = xr;
            W->nflops += F->ucl[r];
            for (int p = F->ucs[r]; p < F->ucs[r] + F->ucl[r]; p++) {
                const int i = F->uci[p];
                if (v[i] == 0) idx[cnt++] = i;
                v[i] -= F->ucv[p] * xr;
                if (v[i] == 0) v[i] = 1e-300;
            }
        }
        x->cnt = cnt; sxv_prune(x);
        W->nflops += F->nuz;
        if (W->stack == F->stack) pass_note(F, x->cnt);
    } else {
        int dkdone = 0;
        for (int k = F->nuz - 1; k >= 0; k--) {
            const int r = F->uz[k];
            if (r < 0) continue;
            if (F->dk_un && F->dk_upos[r] >= 0) {
                if (!dkdone) { dk_ftran_u(F, W, x, 0); dkdone = 1; }
                const double xb = v[r];
                if (xb == 0) continue;
                const int e_ = F->ucs[r] + F->dk_ucpre[F->dk_upos[r]];
                W->nflops += e_ - F->ucs[r];
                for (int p = F->ucs[r]; p < e_; p++) v[F->uci[p]] -= F->ucv[p] * xb;
                continue;
            }
            if (v[r] == 0) continue;
            const double xr = v[r] * F->urecip[r];
            v[r] = xr;
            W->nflops += F->ucl[r];
            for (int p = F->ucs[r]; p < F->ucs[r] + F->ucl[r]; p++) v[F->uci[p]] -= F->ucv[p] * xr;
        }
        sxv_reindex(x);
        W->nflops += F->nuz;
        if (W->stack == F->stack) pass_note(F, x->cnt);
    }
}
/* (8 November 2026, a diagnostic: BRISK_SXFTPARTS=1) the forward solves' work and time by part (L, the row etas, U), at exit */
static double ftp_w[3], ftp_t[3], ftp_in[3], ftp_out[3]; static long ftp_n, ftp_hyp;
static void ftp_print(void) { fprintf(stderr, "[ftparts] %ld solves (%ld hypersparse): L work %.3g time %.3f s, in %.3g; R work %.3g time %.3f s, in %.3g; U work %.3g time %.3f s, in %.3g out %.3g\n",
    ftp_n, ftp_hyp, ftp_w[0], ftp_t[0], ftp_in[0], ftp_w[1], ftp_t[1], ftp_in[1], ftp_w[2], ftp_t[2], ftp_in[2], ftp_out[2]);
    if (dku_nchk_) fprintf(stderr, "[dku] %ld sweeps compared, largest relative difference %.2e\n", dku_nchk_, dku_maxd_);
    fprintf(stderr, "[ftparts] the dense blocks of L and U: %ld solves (forward and backward), %.3g operations, average order %.0f\n", dk_calls_, dk_fl_, dk_calls_ ? dk_n_ / dk_calls_ : 0.0); }
static int ftp_on(void) { static int c = -1; if (c < 0) { c = getenv("BRISK_SXFTPARTS") != NULL; if (c) atexit(ftp_print); } return c; }
/* (the diagnostic's prints for an exit that skips the exit handlers: the race's, when a job is left running) */
static void uv_print2(void) { fprintf(stderr, "[uvar] the passes' results: %.3g entries on average of %.3g rows; %ld passes with a result below a tenth of the rows, %ld below a hundredth; passes (of them below a hundredth) by reason: the right-hand side long %ld (%ld), the expected density %ld (%ld), the searches' cost %ld (%ld), long after L and the row transformations %ld (%ld), asked sparse %ld (%ld), other callers %ld (%ld); solves expected dense started as the sparse sweep: %ld, %ld of them switched to the pass (%.3f s ended sparse, %.3f s switched); paired passes %ld, %.3f s\n", uv_n[3] ? (double)uv_pout / uv_n[3] : 0.0, uv_n[3] ? (double)uv_pm / uv_n[3] : 0.0, uv_psp, uv_psp2, uv_pw[0], uv_pws[0], uv_pw[1], uv_pws[1], uv_pw[2], uv_pws[2], uv_pw[3], uv_pws[3], uv_pw[4], uv_pws[4], uv_pw[5], uv_pws[5], uv_ad[0], uv_ad[1], uv_adt[0], uv_adt[1], uv_pp, uv_ppt); }
void sxlu_diag_print(void) { if (getenv("BRISK_SXFTPARTS")) { ftp_print(); uv_print(); uv_print2(); } }
static double ftp_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
void sxlu_ftran_ws(SxLU *F, SxWs *W, SxVec *x, double expdens, SxVec *spike) {
    const int m = F->m;
    if (x->cnt < 0) sxv_reindex(x);
    const double ht = hyper_thr();
    const int own = W->stack == F->stack;
    const int c1_ = x->cnt < ht * m, c2_ = expdens < ht, c3_ = c1_ && c2_ ? (!own || hy_allow(F, 0)) : 1;
    const int hyper = c1_ && c2_ && c3_;
    if (uv_on()) { uv_why[0] += !c1_; uv_why[1] += c1_ && !c2_; uv_why[2] += c1_ && c2_ && !c3_; if (c1_ && !c2_) uv_ed += expdens; }
    if (uv_on()) uv_lw = !c1_ ? 0 : !c2_ ? 1 : !c3_ ? 2 : 4;
    const long e0 = W->nedges;
    const int fp = ftp_on(); double t_ = 0; long w_ = 0;
    if (fp) { ftp_n++; ftp_hyp += hyper; t_ = ftp_now(); w_ = W->nflops + W->nedges; ftp_in[0] += x->cnt; }
    ftran_l(F, W, x, hyper);
    if (x->cnt >= 0) sxv_prune(x);
    if (F->nr && x->cnt < 0) sxv_reindex(x);
    if (fp) { const double t2 = ftp_now(); const long w2 = W->nflops + W->nedges; ftp_t[0] += t2 - t_; ftp_w[0] += w2 - w_; t_ = t2; w_ = w2; ftp_in[1] += x->cnt >= 0 ? x->cnt : m; }
    if (F->nr) ftran_r(F, W, x);
    if (x->cnt < 0) sxv_reindex(x);
    else sxv_prune(x);
    if (fp) { const double t2 = ftp_now(); const long w2 = W->nflops + W->nedges; ftp_t[1] += t2 - t_; ftp_w[1] += w2 - w_; t_ = t2; w_ = w2; ftp_in[2] += x->cnt; }
    if (spike) sxv_copy(spike, x);
    /* (22 October 2026) the result's nonzeros tracked during the solve only when it is expected sparse; a dense one (the
     * entering columns of lp_setcover_5k, LP: 59 % of the rows) takes the plain loop and one pass to list it */
    /* (25 November 2026) "sparse" is below the hypersparse threshold (it was 0.3): the pass over the pivots tracks the
     * nonzeros only when the solve was expected sparse and the searches' cost sent it to the pass. Tracking costs two
     * tests on every entry touched, at scattered places; a result of a tenth of the rows touches more entries than
     * there are rows, and listing it afterwards is one pass in order. graph40-40-1rand (LP), the crossover's last
     * 2,900 pushes (results of 12 % of 342,600 rows): 2.2 -> 1.4 ms a solve. BRISK_SXTRACKD: the threshold */
    if (uv_on()) uv_why[3] += hyper && !(x->cnt < ht * m);
    if (uv_on() && hyper && !(x->cnt < ht * m)) uv_lw = 3;
    if (!hyper && own && x->cnt >= 0 && UA_ROWS * x->cnt < F->nuz && F->pass_sp >= 0.2 && W->ubm && F->nord <= 2 * F->m && !F->dk_un && uadapt_on()) {
        const double ta_ = uv_on() ? lu_now() : 0;
        const int sw_ = ftran_u_bits(F, W, x, 1);      /* (expected dense, short on reaching U, and recent passes were sparse: see pass_note) */
        if (sw_) sxv_reindex(x);
        F->pass_sp = 0.9 * F->pass_sp + (sw_ ? 0.0 : 0.1);
        if (uv_on()) { uv_ad[0]++; uv_ad[1] += sw_; uv_adt[sw_] += lu_now() - ta_; }
    } else
    ftran_u(F, W, x, hyper && x->cnt < ht * m, expdens < trk_thr(ht));
    if (fp) { ftp_t[2] += ftp_now() - t_; ftp_w[2] += W->nflops + W->nedges - w_; ftp_out[2] += x->cnt >= 0 ? x->cnt : m; }
    if (own && hyper) hy_note(F, 0, W->nedges - e0);
}

/* (17 November 2026) the forward solve's first part only, through L and the row etas: x becomes the spike that sxlu_update
 * takes. For a basis change whose pivot is known from the row (the crossover's dual push, a step of zero in the primal),
 * the solve through U is not needed: on dlr1 (LP) it was most of 87 s of the dual pushes' 248,000 column solves */
void sxlu_ftran_spike(SxLU *F, SxVec *x, double expdens) {
    SxWs W = own_ws(F);
    const int m = F->m;
    if (x->cnt < 0) sxv_reindex(x);
    const double ht = hyper_thr();
    const int hyper = x->cnt < ht * m && expdens < ht && hy_allow(F, 0);
    ftran_l(F, &W, x, hyper);
    if (x->cnt >= 0) sxv_prune(x);
    if (F->nr && x->cnt < 0) sxv_reindex(x);
    if (F->nr) ftran_r(F, &W, x);
    if (x->cnt < 0) sxv_reindex(x);
    else sxv_prune(x);
    F->nflops += W.nflops; F->nedges += W.nedges; F->nflops_dk += W.ndk;
}
void sxlu_ftran(SxLU *F, SxVec *x, double expdens, SxVec *spike) {
    SxWs W = own_ws(F);
    sxlu_ftran_ws(F, &W, x, expdens, spike);
    F->nflops += W.nflops; F->nedges += W.nedges; F->nflops_dk += W.ndk;
}
/* (3 November 2026) two forward solves through the factor in one pass over L and one over U, for the dual simplex method's
 * entering column and the steepest-edge weights' vector, when neither solve is hypersparse. Each vector goes through the
 * same operations in the same order as in its own solve (sxlu_ftran_ws: L, then the row etas R, then U), so the results
 * and the counted work are the same bits; what is shared is the pass over the factor: its indices and values are read
 * once, and the pivot loop's bookkeeping is done once. On satellites2-25 (LP) both vectors are dense (the entering column
 * a third of the rows, the weights' vector three quarters) and the two forward solves were 43 % of the dual method's time,
 * most of it in the loops over U's pivots, about two entries a column. */
static void ftran_l_pair(SxLU *F, SxWs *W, SxVec *x1, SxVec *x2) {
    double *v1 = x1->val, *v2 = x2->val;
    const int *lrow = F->lrow, *lstart = F->lstart, *lidx = F->lidx; const double *lval = F->lval;
    long fl = 0;
    if (TRACK(F)) {
        int *i1 = x1->idx, *i2 = x2->idx, c1 = x1->cnt, c2 = x2->cnt;
        for (int l = 0; l < F->nl; l++) {
            const double a = v1[lrow[l]], b = v2[lrow[l]];
            const int s = lstart[l], e = lstart[l + 1];
            if (a != 0 && b != 0) {
                fl += 2L * (e - s);
                for (int p = s; p < e; p++) {
                    const int i = lidx[p]; const double lv = lval[p];
                    if (v1[i] == 0) i1[c1++] = i;
                    v1[i] -= lv * a; if (v1[i] == 0) v1[i] = 1e-300;
                    if (v2[i] == 0) i2[c2++] = i;
                    v2[i] -= lv * b; if (v2[i] == 0) v2[i] = 1e-300;
                }
            } else if (a != 0) {
                fl += e - s;
                for (int p = s; p < e; p++) { const int i = lidx[p]; if (v1[i] == 0) i1[c1++] = i; v1[i] -= lval[p] * a; if (v1[i] == 0) v1[i] = 1e-300; }
            } else if (b != 0) {
                fl += e - s;
                for (int p = s; p < e; p++) { const int i = lidx[p]; if (v2[i] == 0) i2[c2++] = i; v2[i] -= lval[p] * b; if (v2[i] == 0) v2[i] = 1e-300; }
            }
        }
        x1->cnt = c1; x2->cnt = c2;
    } else {
        for (int l = 0; l < F->nl; l++) {
            const double a = v1[lrow[l]], b = v2[lrow[l]];
            const int s = lstart[l], e = lstart[l + 1];
            if (a != 0 && b != 0) {
                fl += 2L * (e - s);
                for (int p = s; p < e; p++) { const int i = lidx[p]; const double lv = lval[p]; v1[i] -= lv * a; v2[i] -= lv * b; }
            } else if (a != 0) {
                fl += e - s;
                for (int p = s; p < e; p++) v1[lidx[p]] -= lval[p] * a;
            } else if (b != 0) {
                fl += e - s;
                for (int p = s; p < e; p++) v2[lidx[p]] -= lval[p] * b;
            }
        }
        x1->cnt = -1; x2->cnt = -1;
    }
    W->nflops += fl + 2L * F->nl;
}
/* U for both vectors, the plain sweep (track 0) or the sweep that keeps the lists (track 1), as ftran_u does for each */
static void ftran_u_pair(SxLU *F, SxWs *W, SxVec *x1, SxVec *x2, int track) {
    double *v1 = x1->val, *v2 = x2->val;
    const int *uz = F->uz, *ucs = F->ucs, *ucl = F->ucl, *uci = F->uci; const double *ucv = F->ucv, *urc = F->urecip;
    long fl = 0;
    if (track) {
        int *i1 = x1->idx, *i2 = x2->idx, c1 = x1->cnt, c2 = x2->cnt;
        for (int k = F->nuz - 1; k >= 0; k--) {
            const int r = uz[k];
            if (r < 0) continue;
            double a = v1[r], b = v2[r];
            if (a == 0 && b == 0) continue;
            const int s = ucs[r], e = s + ucl[r];
            if (a != 0) { a *= urc[r]; v1[r] = a; fl += e - s; }
            if (b != 0) { b *= urc[r]; v2[r] = b; fl += e - s; }
            if (a != 0 && b != 0) {
                for (int p = s; p < e; p++) {
                    const int i = uci[p]; const double uv = ucv[p];
                    if (v1[i] == 0) i1[c1++] = i;
                    v1[i] -= uv * a; if (v1[i] == 0) v1[i] = 1e-300;
                    if (v2[i] == 0) i2[c2++] = i;
                    v2[i] -= uv * b; if (v2[i] == 0) v2[i] = 1e-300;
                }
            } else if (a != 0) {
                for (int p = s; p < e; p++) { const int i = uci[p]; if (v1[i] == 0) i1[c1++] = i; v1[i] -= ucv[p] * a; if (v1[i] == 0) v1[i] = 1e-300; }
            } else {
                for (int p = s; p < e; p++) { const int i = uci[p]; if (v2[i] == 0) i2[c2++] = i; v2[i] -= ucv[p] * b; if (v2[i] == 0) v2[i] = 1e-300; }
            }
        }
        x1->cnt = c1; x2->cnt = c2; sxv_prune(x1); sxv_prune(x2);
    } else {
        for (int k = F->nuz - 1; k >= 0; k--) {
            const int r = uz[k];
            if (r < 0) continue;
            double a = v1[r], b = v2[r];
            if (a == 0 && b == 0) continue;
            const int s = ucs[r], e = s + ucl[r];
            if (a != 0 && b != 0) {
                a *= urc[r]; b *= urc[r]; v1[r] = a; v2[r] = b; fl += 2L * (e - s);
                for (int p = s; p < e; p++) { const int i = uci[p]; const double uv = ucv[p]; v1[i] -= uv * a; v2[i] -= uv * b; }
            } else if (a != 0) {
                a *= urc[r]; v1[r] = a; fl += e - s;
                for (int p = s; p < e; p++) v1[uci[p]] -= ucv[p] * a;
            } else {
                b *= urc[r]; v2[r] = b; fl += e - s;
                for (int p = s; p < e; p++) v2[uci[p]] -= ucv[p] * b;
            }
        }
        sxv_reindex(x1); sxv_reindex(x2);
    }
    W->nflops += fl + 2L * F->nuz;
    if (W->stack == F->stack) { pass_note(F, x1->cnt); pass_note(F, x2->cnt); }
}
/* both vectors as sxlu_ftran(x1, d1, spike1) then sxlu_ftran(x2, d2, NULL) would solve them; in one pass when neither is
 * hypersparse */
void sxlu_ftran_pair(SxLU *F, SxVec *x1, double d1, SxVec *spike1, SxVec *x2, double d2) {
    const int m = F->m; const double ht = hyper_thr();
    if (x1->cnt < 0) sxv_reindex(x1);
    if (x2->cnt < 0) sxv_reindex(x2);
    /* (the hypersparse test of sxlu_ftran_ws, its cheap part first, so that its cost rule is not consulted: when it is
     * false for both, neither solve would be hypersparse, and the rule's counters are left as the two solves leave them) */
    /* (24 November 2026) nor in one pass when the factors have a dense block: the block is solved as a dense triangle, one
     * vector at a time, by the sweeps of the single solve (the paired sweeps would subtract its columns one by one: the same
     * solution, other rounding, and a path of the method that depended on the number of threads: pilot87, LP, 9,497
     * iterations on one thread and 10,775 on four) */
    /* (2 December 2026) nor while the recent passes found sparse results and a vector is short: each solve then starts as the
     * sparse sweep (sxlu_ftran_ws, pass_note) */
    if ((x1->cnt < ht * m && d1 < ht) || (x2->cnt < ht * m && d2 < ht) || F->dk_n || F->dk_un || (F->pass_sp >= 0.2 && uadapt_on() && (UA_ROWS * x1->cnt < F->nuz || UA_ROWS * x2->cnt < F->nuz))) {
        sxlu_ftran(F, x1, d1, spike1); sxlu_ftran(F, x2, d2, NULL); return;
    }
    SxWs W = own_ws(F);
    ftran_l_pair(F, &W, x1, x2);
    SxVec *xs[2] = { x1, x2 };
    for (int t = 0; t < 2; t++) {
        SxVec *x = xs[t];
        if (x->cnt >= 0) sxv_prune(x);
        if (F->nr && x->cnt < 0) sxv_reindex(x);
        if (F->nr) ftran_r(F, &W, x);
        if (x->cnt < 0) sxv_reindex(x); else sxv_prune(x);
    }
    if (spike1) sxv_copy(spike1, x1);
    const int tr1 = d1 < 0.3 && TRACK(F) && x1->cnt >= 0, tr2 = d2 < 0.3 && TRACK(F) && x2->cnt >= 0;
    if (tr1 == tr2) { const double tp_ = uv_on() ? lu_now() : 0; ftran_u_pair(F, &W, x1, x2, tr1); if (uv_on()) { uv_pp++; uv_ppt += lu_now() - tp_; } }
    else { ftran_u(F, &W, x1, 0, d1 < 0.3); ftran_u(F, &W, x2, 0, d2 < 0.3); }
    F->nflops += W.nflops; F->nedges += W.nedges; F->nflops_dk += W.ndk;
}
/* a depth-first search that can be advanced by steps (sxlu_ftran_part runs two at the same pace) */
typedef struct {
    const int *start, *len, *adj, *seed;
    int nseed, k, top, nout;
    unsigned char *mark; int *stk, *pos, *out;
    long edges;
} Dfs;
static void dfs_init(Dfs *D, SxWs *W, const int *start, const int *len, const int *adj, const int *seed, int nseed) {
    D->start = start; D->len = len; D->adj = adj; D->seed = seed; D->nseed = nseed; D->k = 0; D->top = -1; D->nout = 0;
    D->mark = W->dmark; D->stk = W->stack; D->pos = W->dfs_pos; D->out = W->wlist; D->edges = 0;
}
/* advances by about `steps` entries examined; returns 1 when the search is complete (the reached nodes in postorder in
 * out[0..nout-1]) */
static int dfs_step(Dfs *D, long steps) {
    unsigned char *mark = D->mark; int *stk = D->stk, *pos = D->pos;
    const int *adj = D->adj;
    long budget = D->edges + steps;
    for (;;) {
        if (D->top < 0) {
            while (D->k < D->nseed && mark[D->seed[D->k]]) D->k++;
            if (D->k == D->nseed) return 1;
            const int r0 = D->seed[D->k++];
            D->top = 0; stk[0] = r0; pos[0] = 0; mark[r0] = 1;
        }
        while (D->top >= 0) {
            const int r = stk[D->top];
            const int s = D->start[r], l = D->len[r];
            int p = pos[D->top];
            while (p < l && mark[adj[s + p]]) p++;
            D->edges += p - pos[D->top] + 1;
            if (p < l) {
                const int nx = adj[s + p];
                pos[D->top] = p + 1;
                mark[nx] = 1; D->top++; stk[D->top] = nx; pos[D->top] = 0;
            } else { D->out[D->nout++] = r; D->top--; }
            if (D->edges >= budget) return D->top < 0 && D->k == D->nseed;
        }
    }
}
/* the marks of an unfinished search out */
static void dfs_unmark(Dfs *D) {
    for (int k = 0; k < D->nout; k++) D->mark[D->out[k]] = 0;
    for (int t = 0; t <= D->top; t++) D->mark[D->stk[t]] = 0;
}
/* a solve wanted at a few positions only (the steepest-edge weights read B^{-1} rho_r where the entering column is
 * nonzero). L and R as in the full solve; then, in U x = y, x_i = (y_i - sum_{j after i} u_ij x_j) / u_ii depends only on
 * the entries of row i of U: the wanted positions and the rows they reach through the rows of U (a depth-first search
 * over the row lists, in postorder: each row after the rows it depends on) can be computed by dot products, and nothing
 * else. Which of the two is cheaper depends on the basis: the full solve reaches the rows that y's nonzeros reach through
 * the columns of U, the restricted one the rows the wanted positions reach through the rows of U (a fifth of the rows
 * against a few hundred on buildingenergy; the other way round on the long chains of a network basis). With a sparse y
 * both searches run at the same pace and the one that ends first is used (the work is at most twice the cheaper one's);
 * with a dense y the restricted solve is used. W2: the second search's scratch space. */
int sxlu_ftran_part(SxLU *F, SxWs *W2, SxVec *x, double expdens, const int *pat, int npat) {
    SxWs W0 = own_ws(F), *W = &W0;
    const int m = F->m;
    double *v = x->val;
    if (x->cnt < 0) sxv_reindex(x);
    const double ht = hyper_thr(); const int hyper = x->cnt < ht * m && expdens < ht;
    ftran_l(F, W, x, hyper);
    if (x->cnt >= 0) sxv_prune(x);
    if (F->nr && x->cnt < 0) sxv_reindex(x);
    if (F->nr) ftran_r(F, W, x);
    if (x->cnt >= 0) sxv_prune(x);
    const int nlr = x->cnt;
    Dfs A, B;       /* A: the rows the wanted positions depend on; B: the reach of y's nonzeros (the full solve) */
    dfs_init(&A, W, F->urs, F->url, F->uri, pat, npat);
    int full = 0;
    if (x->cnt >= 0 && x->cnt < ht * m) {
        dfs_init(&B, W2, F->ucs, F->ucl, F->uci, x->idx, x->cnt);
        for (;;) {
            if (dfs_step(&A, 256)) { dfs_unmark(&B); break; }
            if (dfs_step(&B, 256)) { dfs_unmark(&A); full = 1; break; }
        }
        W->nflops += B.edges;
    } else dfs_step(&A, (long)1 << 62);
    W->nflops += A.edges;
    if (full) {
        /* the full solve on B's reach (as ftran_u's hypersparse solve) */
        const int nr = B.nout;
        long fl = nr;
        for (int k = nr - 1; k >= 0; k--) {
            const int r = B.out[k];
            if (v[r] == 0) continue;
            const double xr = v[r] * F->urecip[r];
            v[r] = xr;
            fl += F->ucl[r];
            for (int p = F->ucs[r]; p < F->ucs[r] + F->ucl[r]; p++) v[F->uci[p]] -= F->ucv[p] * xr;
        }
        for (int k = 0; k < nr; k++) { x->idx[k] = B.out[k]; B.mark[B.out[k]] = 0; }
        x->cnt = nr; sxv_prune(x);
        W->nflops += fl;
    } else {
        const int nr = A.nout;
        long fl = nr;
        for (int k = 0; k < nr; k++) {
            const int r = A.out[k];
            double sum = v[r];
            const int e = F->urs[r] + F->url[r];
            for (int p = F->urs[r]; p < e; p++) sum -= F->urv[p] * v[F->uri[p]];
            fl += F->url[r];
            v[r] = sum * F->urecip[r];
        }
        /* the other entries of y out (the marks of the search tell the computed ones) */
        if (x->cnt >= 0) { for (int k = 0; k < x->cnt; k++) { const int i = x->idx[k]; if (!A.mark[i]) v[i] = 0; } }
        else for (int i = 0; i < m; i++) if (!A.mark[i]) v[i] = 0;
        for (int k = 0; k < nr; k++) { x->idx[k] = A.out[k]; A.mark[A.out[k]] = 0; }
        x->cnt = nr;
        W->nflops += fl;
    }
    F->nflops += W0.nflops; F->nedges += W0.nedges; F->nflops_dk += W0.ndk;
    return nlr;
}

/* y <- U^{-T} y */
static void btran_u(SxLU *F, SxWs *W, SxVec *y, int hyper) {
    double *v = y->val;
    if (F->dk_un && !dku_in_ && dku_on() == 2) {
        dku_in_ = 1; SxVec c; sxv_init(&c, F->m); sxv_copy(&c, y);
        F->dk_un = 0; btran_u(F, W, &c, hyper); F->dk_un = 1; btran_u(F, W, y, 0);
        double d = 0, sc = 0; for (int i = 0; i < F->m; i++) { const double a_ = fabs(c.val[i] - v[i]); if (a_ > d) d = a_; if (fabs(c.val[i]) > sc) sc = fabs(c.val[i]); }
        d /= 1e-300 + sc; if (d > dku_maxd_) { dku_maxd_ = d; if (d > 1e-6) fprintf(stderr, "[dku] backward solve: difference %.2e (scale %.2e)\n", d, sc); } dku_nchk_++;
        sxv_free(&c); dku_in_ = 0; return;
    }
    if (hyper) {
        const int nr = dfs(W, y, F->urs, F->url, F->uri);
        for (int k = nr - 1; k >= 0; k--) {
            const int r = W->wlist[k];
            if (v[r] == 0) continue;
            const double yr = v[r] * F->urecip[r];
            v[r] = yr;
            W->nflops += F->url[r];
            for (int p = F->urs[r]; p < F->urs[r] + F->url[r]; p++) v[F->uri[p]] -= F->urv[p] * yr;
        }
        for (int k = 0; k < nr; k++) y->idx[k] = W->wlist[k];
        y->cnt = nr; unmark(W, nr); sxv_prune(y);
        W->nflops += nr;
    } else {
        int dkdone = 0;
        for (int k = 0; k < F->nord; k++) {
            const int r = F->uord[k];
            if (r < 0) continue;
            if (F->dk_un && F->dk_upos[r] >= 0) {      /* (a pivot of the dense block: the block at its first, then the row's entries in appended columns) */
                if (!dkdone) { dk_btran_u(F, W, v); dkdone = 1; }
                const double yb = v[r];
                if (yb == 0) continue;
                const int s_ = F->urs[r] + F->dk_urin[F->dk_upos[r]], e_ = F->urs[r] + F->url[r];
                W->nflops += e_ - s_;
                for (int p = s_; p < e_; p++) v[F->uri[p]] -= F->urv[p] * yb;
                continue;
            }
            if (v[r] == 0) continue;
            const double yr = v[r] * F->urecip[r];
            v[r] = yr;
            W->nflops += F->url[r];
            for (int p = F->urs[r]; p < F->urs[r] + F->url[r]; p++) v[F->uri[p]] -= F->urv[p] * yr;
        }
        sxv_reindex(y);
        W->nflops += F->nord;
    }
}
/* y <- R_1^T ... R_k^T y */
static void btran_r(SxLU *F, SxWs *W, SxVec *y) {
    double *v = y->val;
    for (int e = F->nr - 1; e >= 0; e--) {
        const double yr = v[F->rpiv[e]];
        if (yr == 0) continue;
        for (int p = F->rstart[e]; p < F->rstart[e + 1]; p++) {
            const int j = F->ridx[p];
            if (y->cnt >= 0 && v[j] == 0) y->idx[y->cnt++] = j;
            v[j] -= F->rval[p] * yr;
            if (v[j] == 0) v[j] = 1e-300;
        }
    }
    W->nflops += F->rstart[F->nr];
}
/* y <- L^{-T} y */
static void btran_l(SxLU *F, SxWs *W, SxVec *y, int hyper) {
    double *v = y->val;
    if (hyper) {
        const int nr = dfs(W, y, F->lrstart, F->lrlen, F->lridx);
        for (int k = nr - 1; k >= 0; k--) {
            const int r = W->wlist[k];
            const double yr = v[r];
            if (yr == 0) continue;
            W->nflops += F->lrstart[r + 1] - F->lrstart[r];
            for (int p = F->lrstart[r]; p < F->lrstart[r + 1]; p++) v[F->lridx[p]] -= F->lrval[p] * yr;
        }
        for (int k = 0; k < nr; k++) y->idx[k] = W->wlist[k];
        y->cnt = nr; unmark(W, nr); sxv_prune(y);
        W->nflops += nr;
    } else {
        int k = 0;
        if (F->dk_n) { dk_btran_l(F, W, v); k = F->dk_nro; }
        for (; k < F->nlrorder; k++) {
            const int r = F->lrorder[k];
            const double yr = v[r];
            if (yr == 0) continue;
            W->nflops += F->lrstart[r + 1] - F->lrstart[r];
            for (int p = F->lrstart[r]; p < F->lrstart[r + 1]; p++) v[F->lridx[p]] -= F->lrval[p] * yr;
        }
        sxv_reindex(y);
        W->nflops += F->nlrorder;
    }
}
void sxlu_btran(SxLU *F, SxVec *y, double expdens, SxVec *upart) {
    SxWs W0 = own_ws(F), *W = &W0;
    const int m = F->m;
    if (y->cnt < 0) sxv_reindex(y);
    const double ht = hyper_thr(); const int hyper = y->cnt < ht * m && expdens < ht && hy_allow(F, 1);
    btran_u(F, W, y, hyper);
    if (upart) sxv_copy(upart, y);
    if (F->nr) btran_r(F, W, y);
    if (y->cnt >= 0) sxv_prune(y);
    btran_l(F, W, y, hyper && y->cnt >= 0 && y->cnt < ht * m);
    if (hyper) hy_note(F, 1, W0.nedges);
    F->nflops += W0.nflops; F->nedges += W0.nedges; F->nflops_dk += W0.ndk;
}

/* y <- B^{-T} y with the given scratch space, the sparse or the full sweeps chosen by the expected density alone (the
 * factorization's statistics of past solves neither read nor changed: the solve can run beside another one, and it
 * does not steer that one's choices); the counts in W */
void sxlu_btran_ws(SxLU *F, SxWs *W, SxVec *y, double expdens) {
    const int m = F->m;
    if (y->cnt < 0) sxv_reindex(y);
    const double ht = hyper_thr(); const int hyper = y->cnt < ht * m && expdens < ht;
    btran_u(F, W, y, hyper);
    if (F->nr) btran_r(F, W, y);
    if (y->cnt >= 0) sxv_prune(y);
    btran_l(F, W, y, hyper && y->cnt >= 0 && y->cnt < ht * m);
}

/* only the part of y <- B^{-T} y that the Forrest-Tomlin update needs (the solve with U^T, copied to upart), when the
 * whole row of B^{-1} is not wanted (the crossover's primal pushes); y is left partly solved */
void sxlu_btran_upart(SxLU *F, SxVec *y, double expdens, SxVec *upart) {
    SxWs W0 = own_ws(F), *W = &W0;
    const int m = F->m;
    if (y->cnt < 0) sxv_reindex(y);
    const double ht = hyper_thr(); const int hyper = y->cnt < ht * m && expdens < ht;
    btran_u(F, W, y, hyper);
    sxv_copy(upart, y);
    F->nflops += W0.nflops; F->nedges += W0.nedges; F->nflops_dk += W0.ndk;
}

/* ---------------------------------------------------------------- the Forrest-Tomlin update */
/* the position of key in a[0..n), or -1 (blocks of 32 compared without a branch, so that the compiler makes them vector code:
 * the lists searched here are the dense block's columns, as long as the basis has rows) */
static inline int find_int(const int *a, int n, int key) {
    int p = 0;
    for (; p + 32 <= n; p += 32) { int any = 0; for (int q = 0; q < 32; q++) any |= a[p + q] == key; if (any) break; }
    for (; p < n; p++) if (a[p] == key) return p;
    return -1;
}
/* (1 December 2026) an entry leaves a list of the dense block by two moves, not by a shift of the list's tail: the lists keep
 * two parts (a column: the rows before the block, then the block's rows; a row: the block's columns, then the appended ones),
 * and only the parts are used, never the order inside them (the factorization makes them by swaps). The entry is replaced by
 * its part's last one, and the first part's freed place by the list's last entry; the search is in the entry's own part. With
 * the shift, a basis update whose leaving row had an entry in each of 700 columns of 14,000 entries moved about 100 MB
 * (portfolio_tail-32 of the outside benchmark, LP: 15 ms an update, two thirds of the crossover's time) */
static void ucol_del(SxLU *F, int c, int i) {   /* entry of row i out of column c */
    const int s = F->ucs[c], e = s + F->ucl[c];
    if (F->dk_un && F->dk_upos[c] >= 0) {      /* (a column of the dense block: a row before the block leaves the head) */
        int *pre = &F->dk_ucpre[F->dk_upos[c]]; const int h = s + *pre;
        if (F->dk_upos[i] < 0) {
            const int p = find_int(F->uci + s, h - s, i); if (p < 0) return;
            F->uci[s + p] = F->uci[h - 1]; F->ucv[s + p] = F->ucv[h - 1]; F->ucp[s + p] = F->ucp[h - 1]; F->uci[h - 1] = F->uci[e - 1]; F->ucv[h - 1] = F->ucv[e - 1]; F->ucp[h - 1] = F->ucp[e - 1];
            F->ucl[c]--; (*pre)--;
        } else {
            const int p = find_int(F->uci + h, e - h, i); if (p < 0) return;
            F->uci[h + p] = F->uci[e - 1]; F->ucv[h + p] = F->ucv[e - 1]; F->ucp[h + p] = F->ucp[e - 1]; F->ucl[c]--;
        }
        return;
    }
    const int p = find_int(F->uci + s, e - s, i);
    if (p >= 0) { F->uci[s + p] = F->uci[e - 1]; F->ucv[s + p] = F->ucv[e - 1]; F->ucp[s + p] = F->ucp[e - 1]; F->ucl[c]--; }
}
static void urow_del(SxLU *F, int r, int j) {
    const int s = F->urs[r], e = s + F->url[r];
    if (F->dk_un && F->dk_upos[r] >= 0) {      /* (a row of the dense block: a column of the block leaves the head) */
        int *in = &F->dk_urin[F->dk_upos[r]]; const int h = s + *in;
        if (F->dk_upos[j] >= 0) {
            const int p = find_int(F->uri + s, h - s, j); if (p < 0) return;
            F->uri[s + p] = F->uri[h - 1]; F->urv[s + p] = F->urv[h - 1]; F->uri[h - 1] = F->uri[e - 1]; F->urv[h - 1] = F->urv[e - 1];
            F->url[r]--; (*in)--;
        } else {
            const int p = find_int(F->uri + h, e - h, j); if (p < 0) return;
            F->uri[h + p] = F->uri[e - 1]; F->urv[h + p] = F->urv[e - 1]; F->url[r]--;
        }
        return;
    }
    const int p = find_int(F->uri + s, e - s, j);
    if (p >= 0) { F->uri[s + p] = F->uri[e - 1]; F->urv[s + p] = F->urv[e - 1]; F->url[r]--; }
}
static void ucompact(SxLU *F, int rows, int extra) {   /* rows: the row lists, else the column lists */
    const int m = F->m;
    int *s = rows ? F->urs : F->ucs, *l = rows ? F->url : F->ucl, *c = rows ? F->urc : F->ucc;
    int *idx = rows ? F->uri : F->uci; double *val = rows ? F->urv : F->ucv;
    /* (24 November 2026) a row keeps room for a quarter more entries (at least 4, as before), not for 4: with dense spikes every
     * update adds an entry to most rows, so after a compaction every long row was full again four updates later, each moved to
     * the end of the storage at twice its length, the storage ran out when half of them had moved, and the next compaction
     * took the room away again: the whole of U's rows copied every four or five updates (a2864-99blp, LP: a dense block of
     * order 3,234, a quarter of the crossover's time). The columns have no spare room: only the new column is appended */
    long tot = 0; for (int i = 0; i < m; i++) tot += l[i] + (rows ? l[i] / 4 : 0) + 4;
    long cap = 2 * tot + extra + 64; const int oldcap = rows ? F->urcap : F->ucap; if (cap < oldcap) cap = oldcap;
    int *ni = xmalloc(sizeof(int) * cap); double *nv = xmalloc(sizeof(double) * cap);
    int *np_ = rows ? NULL : xmalloc(sizeof(int) * cap);     /* (the columns' positions move with their entries) */
    int e = 0;
    if (rows) for (int i = 0; i < m; i++) { memcpy(ni + e, idx + s[i], sizeof(int) * l[i]); memcpy(nv + e, val + s[i], sizeof(double) * l[i]); s[i] = e; c[i] = l[i] + l[i] / 4 + 4; e += c[i]; }
    else for (int k = 0; k < F->nord; k++) {   /* (the columns in pivot order, without spare room: see the factorization) */
        const int i = F->uord[k]; if (i < 0) continue;
        memcpy(ni + e, idx + s[i], sizeof(int) * l[i]); memcpy(nv + e, val + s[i], sizeof(double) * l[i]); memcpy(np_ + e, F->ucp + s[i], sizeof(int) * l[i]); s[i] = e; c[i] = l[i]; e += c[i];
    }
    if (!rows) { free(F->ucp); F->ucp = np_; }
    free(idx); free(val);
    if (rows) { F->uri = ni; F->urv = nv; F->urend = e; F->urcap = (int)cap; } else { F->uci = ni; F->ucv = nv; F->ucend = e; F->ucap = (int)cap; }
}
static void urow_add(SxLU *F, int r, int j, double v) {
    if (F->url[r] == F->urc[r]) {
        const int nc = 2 * F->urc[r] + 4;
        if ((long)F->urend + nc > F->urcap) ucompact(F, 1, nc);
        memmove(F->uri + F->urend, F->uri + F->urs[r], sizeof(int) * F->url[r]); memmove(F->urv + F->urend, F->urv + F->urs[r], sizeof(double) * F->url[r]);
        F->urs[r] = F->urend; F->urc[r] = nc; F->urend += nc;
    }
    const int p = F->urs[r] + F->url[r]++;
    F->uri[p] = j; F->urv[p] = v;
}
int sxlu_update(SxLU *F, int r, SxVec *spike, SxVec *upart, double alpha) {
    const int m = F->m;
    const double urr = F->udiag[r];
    /* the row eta: eta_j = -u_rr z_j (z: the partial btran of e_r), j != r */
    if (F->nr == F->rcapn) { F->rcapn *= 2; F->rpiv = xrealloc(F->rpiv, sizeof(int) * F->rcapn); F->rstart = xrealloc(F->rstart, sizeof(int) * (F->rcapn + 1)); }
    if (upart->cnt < 0) sxv_reindex(upart);
    if (spike->cnt < 0) sxv_reindex(spike);
    int p0 = F->rstart[F->nr];
    if (p0 + upart->cnt + 1 > F->rcap) { F->rcap = 2 * (p0 + upart->cnt) + 1024; F->ridx = xrealloc(F->ridx, sizeof(int) * F->rcap); F->rval = xrealloc(F->rval, sizeof(double) * F->rcap);
        F->rnext = xrealloc(F->rnext, sizeof(int) * F->rcap); F->reta = xrealloc(F->reta, sizeof(int) * F->rcap); }
    double newd = spike->val[r];
    int p = p0;
    for (int k = 0; k < upart->cnt; k++) {
        const int j = upart->idx[k];
        if (j == r) continue;
        const double z = upart->val[j];
        if (fabs(z) < SX_TINY) continue;
        const double eta = -urr * z;
        F->ridx[p] = j; F->rval[p] = eta; F->reta[p] = F->nr; F->rnext[p] = F->rthead[j]; F->rthead[j] = p; F->rtcnt[j]++; p++;
        newd -= eta * spike->val[j];
    }
    F->rpiv[F->nr] = r; F->rstart[F->nr + 1] = p; F->nr++;
    F->nnz_r += p - p0;
    /* U: column r and row r out */
    F->nnz_u -= F->ucl[r] + F->url[r];
    for (int q = F->ucs[r]; q < F->ucs[r] + F->ucl[r]; q++) urow_del(F, F->uci[q], r);
    F->ucl[r] = 0;
    for (int q = F->urs[r]; q < F->urs[r] + F->url[r]; q++) ucol_del(F, F->uri[q], r);
    F->url[r] = 0;
    if (F->dk_un && F->dk_upos[r] >= 0) {      /* (a pivot of the dense block: its row and column of the array zero, a unit diagonal, and no longer the block's) */
        const int t = F->dk_upos[r], n = F->dk_n, nce = F->dk_nce; double *Dd = F->dk_L;
        for (int q = 0; q < t; q++) Dd[(size_t)t * n + q] = 0;
        for (int q = t + 1; q < nce; q++) Dd[(size_t)q * n + t] = 0;
        Dd[(size_t)t * n + t] = 1.0;
        F->dk_upos[r] = -1;
    }
    /* the spike as the new column r (the last pivot) */
    int ns = 0;
    for (int k = 0; k < spike->cnt; k++) { const int i = spike->idx[k]; if (i != r && fabs(spike->val[i]) >= SX_TINY) ns++; }
    if (F->ucc[r] < ns) {
        const int nc = 2 * ns + 4;
        if ((long)F->ucend + nc > F->ucap) ucompact(F, 0, nc);
        F->ucs[r] = F->ucend; F->ucc[r] = nc; F->ucend += nc;
    }
    for (int k = 0; k < spike->cnt; k++) {
        const int i = spike->idx[k];
        const double s = spike->val[i];
        if (i == r || fabs(s) < SX_TINY) continue;
        const int q = F->ucs[r] + F->ucl[r]++;
        F->uci[q] = i; F->ucv[q] = s; F->ucp[q] = F->uordpos[i];
        urow_add(F, i, r, s);
    }
    F->udiag[r] = newd; F->urecip[r] = 1.0 / newd;
    F->nnz_u += F->ucl[r];
    /* the order: r moves to the end */
    F->uord[F->uordpos[r]] = -1;
    if (F->nord == F->ordcap) {   /* compact the order */
        int e = 0; for (int k = 0; k < F->nord; k++) if (F->uord[k] >= 0) { F->uord[e] = F->uord[k]; F->uordpos[F->uord[e]] = e; e++; }
        F->nord = e;
        ucp_rebuild(F);
        if (F->nord == F->ordcap) { F->ordcap *= 2; F->uord = xrealloc(F->uord, sizeof(int) * F->ordcap); }
    }
    F->uord[F->nord] = r; F->uordpos[r] = F->nord; F->nord++;
    if (F->uzpos[r] >= 0) F->uz[F->uzpos[r]] = -1;
    if (F->nuz == F->uzcap) {
        int e = 0; for (int k = 0; k < F->nuz; k++) if (F->uz[k] >= 0) { F->uz[e] = F->uz[k]; F->uzpos[F->uz[e]] = e; e++; }
        F->nuz = e;
        if (F->nuz == F->uzcap) { F->uzcap *= 2; F->uz = xrealloc(F->uz, sizeof(int) * F->uzcap); }
    }
    F->uz[F->nuz] = r; F->uzpos[r] = F->nuz; F->nuz++;
    F->nupd++;
    if (ucp_chk_on()) ucp_check(F, "after an update");
    (void)m;
    /* stability: the new diagonal against u_rr alpha_rq */
    const double pred = urr * alpha;
    if (!(fabs(newd) > 0) || fabs(newd - pred) > 1e-8 * (1 + fabs(pred))) return 1;
    return 0;
}
