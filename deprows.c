/* deprows.c: the linearly dependent equality rows of an LP's or a QP's presolve, by sparse Gaussian elimination
 * (moved from lpio.c on 28 November 2026 so that the QP solver, which does not link the LP reader, uses the same search) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "deprows.h"
#if defined(BRISK_LIBRARY)
/* (8 December 2026, ISSUES 978) in the library a fatal error returns to the caller (brisk_exit, main.c), as in the sources
 * that include brisk.h: exit() here ended the host process */
void brisk_exit(int code) __attribute__((noreturn));
#define exit(c) brisk_exit(c)
#endif
#include "alloc.h"      /* (8 December 2026, ISSUES 978: the registry of a solve's allocations, in the library) */
static inline int brisk_flag_get(const volatile int *p) { return p ? __atomic_load_n(p, __ATOMIC_ACQUIRE) : 0; }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "brisk: out of memory (dependent rows)\n"); exit(1); } return p; }
static void *xz(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) { fprintf(stderr, "brisk: out of memory (dependent rows)\n"); exit(1); } return p; }
typedef struct { double p; int o, t; } DepKey;   /* a row's priority, its place in the length order, the row */
static int dep_key_cmp(const void *a, const void *b) { const DepKey *x = a, *y = b; if (x->p != y->p) return x->p < y->p ? -1 : 1; return x->o - y->o; }
/* (28 October 2026, the night; ISSUES 626) linearly dependent equality rows (Andersen and Andersen 1995, section 4.7; Gurobi's
 * and HiGHS's presolves remove them), for both LP presolves (lpio.c's and simplex_pre.c's) and the QP presolve (qpipm.c, 28 November 2026): the caller's equality rows, by rows
 * (ep, ej, ev: the active entries; eb: the sides; columns in [0, n)). Each row, the shortest first, is reduced by Gaussian
 * elimination against the pivot rows found before it; a row that reduces to zero is a combination of rows that stay, and
 * when its side reduces to zero too, dep[t] = 1 (the caller drops it: its dual 0, its logical basic, which keeps a basis
 * nonsingular). A side that does not reduce to zero is a contradiction the solve then finds; the row stays. The pivot: an
 * entry within a tenth of the row's largest, in the column of the fewest equations; among those, the column whose
 * equations are longest in total (4 November 2026, ISSUES 836: before, the first in the row's order, which made the fill,
 * and with it the outcome, follow the order of the columns as read: satellites2-25 and satellites2-40, LPs, need 0.43
 * million units of work in the order as read and 0.70 to 0.96 million on copies with rows and columns permuted, over the cap
 * of 0.46 million, so on the copies about 200 of the 589 dependent equations stayed, with 2,800 to 3,000 more columns after
 * the presolve and 1.6 to 4 times the dual simplex method's time; with this rule 0.29 to 0.33 million on the originals and on
 * every copy. The
 * rows are taken shortest first, so a column whose equations are long is needed by later rows only, and a pivot row
 * applied late spreads its fill into fewer rows still to come). Stops at a work cap (the pivot rows'
 * fill; what was found stands: each row found is a combination of pivot rows, which stay; *capped = 1) and at the stop
 * flag. Returns the number found; *ninc (when not NULL) counts the rows whose side does not reduce to zero. The robustness copies of an independent tester's LPs with a tenth more rows each the sum of two equations
 * took 5 to 12 times the original's time (the quantile regressions: the dual form's 899 free variables; the coupled
 * networks: the dependent rows joined the network's parts in the factorization, the solves 10 times dearer), where
 * Gurobi's time hardly changed */
/* prio (NULL: none; 28 November 2026, the QP presolve): the rows are taken in increasing priority, the length order above
 * deciding between equal priorities. The rows kept are then the basis of the rows' span that the greedy rule gives (each row
 * kept when it is independent of the rows kept before it), which for linear independence is the basis of least priority
 * row by row, and the rows dropped are those of the highest priority. The QP presolve's priority is a row's activity bound
 * (its terms with the columns' bounds): a dropped row is satisfied to the rounding of the kept rows it combines, small
 * against its own terms only when they are as large (QPLIB_9002, QP: with the length order the interior-point method
 * reaches no solution in 93 iterations; with the priorities it solves in 30). */
int dep_rows_elim(int me, int n, const long *ep, const int *ej, const double *ev, const double *eb, const double *prio, char *dep, const volatile int *stop, int *capped, int *ninc) {
    memset(dep, 0, (size_t)me);
    if (me < 2) return 0;
    const long nze = ep[me];
    int *rows = xm(sizeof(int) * (size_t)me), *cnt = xz(sizeof(int) * ((size_t)n + 1));
    {   int mx = 0; for (int t = 0; t < me; t++) if (ep[t + 1] - ep[t] > mx) mx = (int)(ep[t + 1] - ep[t]);
        int *b = xz(sizeof(int) * ((size_t)mx + 2));
        for (int t = 0; t < me; t++) b[ep[t + 1] - ep[t] + 1]++;
        for (int k = 0; k <= mx; k++) b[k + 1] += b[k];
        for (int t = 0; t < me; t++) rows[b[ep[t + 1] - ep[t]]++] = t;
        free(b);
    }
    if (prio) {   /* the rows in increasing priority, then shortest first (the order above, kept for equal priorities) */
        DepKey *k = xm(sizeof(DepKey) * (size_t)me);
        for (int tt = 0; tt < me; tt++) { k[tt].p = prio[rows[tt]]; k[tt].o = tt; k[tt].t = rows[tt]; }
        qsort(k, (size_t)me, sizeof(DepKey), dep_key_cmp);
        for (int tt = 0; tt < me; tt++) rows[tt] = k[tt].t;
        free(k);
    }
    for (long q = 0; q < nze; q++) if (ev[q] != 0) cnt[ej[q]]++;
    long *colw = NULL;   /* the total length of each column's equations (the pivot's tie rule above) */
    { colw = xz(sizeof(long) * ((size_t)n + 1)); for (int t = 0; t < me; t++) for (long q = ep[t]; q < ep[t + 1]; q++) if (ev[q] != 0) colw[ej[q]] += ep[t + 1] - ep[t]; }
    int *pk = xm(sizeof(int) * ((size_t)n + 1)); for (int j = 0; j < n; j++) pk[j] = -1;   /* the pivot of column j */
    int *pc = xm(sizeof(int) * (size_t)me); long *ps = xm(sizeof(long) * ((size_t)me + 1));
    double *pval = xm(sizeof(double) * (size_t)me), *pb = xm(sizeof(double) * (size_t)me), *pmx = xm(sizeof(double) * (size_t)me);
    long cap = 2 * nze + 1024, used = 0; int *pi = xm(sizeof(int) * (size_t)cap); double *pv = xm(sizeof(double) * (size_t)cap);
    double *acc = xz(sizeof(double) * ((size_t)n + 1)); int *lst = xm(sizeof(int) * ((size_t)n + 1)); char *inl = xz((size_t)n + 1);
    int *heap = xm(sizeof(int) * ((size_t)me + 1)); int *hst = xm(sizeof(int) * ((size_t)me + 1)); for (int k = 0; k < me; k++) hst[k] = -1;
    /* (the work: entries of pivot rows applied and stored; capped at 4 nnz + 50,000: the copies' dependent rows were found within
     * 1.5 nnz, while a transportation problem's rows taken by length fill until the cap, 40 nnz at first: n_transport_07, LP,
     * 0.016 -> 0.041 s for none found) */
    const long wcap = (getenv("BRISK_LPDEPCAP") ? (long)(atof(getenv("BRISK_LPDEPCAP")) * (double)nze) : 4 * nze) + 50000;   /* (BRISK_LPDEPCAP: the cap's units per entry, experiments) */
    /* (23 November 2026) and the search goes on while it finds dependent rows: each entry of a row found dependent adds 1,000 units
     * to the cap, about what the rest of the presolve spends on an entry of the problem (a microsecond), so the search's cost stays
     * of the order of the presolve's on the rows it removes, and a search that finds nothing stops where it did. A search stopped
     * short leaves dependent equations in the problem, whose logicals stay in every basis. L1_sixm1000obs (LP): the search stopped at
     * the cap with 156,431 of the 219,940 rows examined found dependent and 8,047 rows not examined, 30 % short of its end; examined,
     * all of these go, the presolved problem is 63,384 x 127,262 in place of 71,434 x 127,612, and the dual simplex method's
     * iterations take 2 s in place of 63 s. Linf_520c (LP): 17,826 dependent rows in place of 6,756, at 25 units per entry of the
     * equations; 40 s -> 13.5 s (BRISK_LPDEPCREDIT: the units per entry, tests) */
    const long wcredit = getenv("BRISK_LPDEPCREDIT") ? atol(getenv("BRISK_LPDEPCREDIT")) : 1000;
    long work = 0, dent = 0; int npiv = 0, ndep = 0, aborted = 0;
    for (int tt = 0; tt < me && !aborted; tt++) {
        if ((tt & 255) == 0 && brisk_flag_get(stop)) { aborted = 1; break; }
        const int t = rows[tt];
        int nl = 0, nh = 0; double smax = 0, rhs = eb[t], bmag = fabs(rhs);
        for (long q = ep[t]; q < ep[t + 1]; q++) {
            const int j = ej[q]; const double a = ev[q];
            if (a == 0) continue;
            if (!inl[j]) { inl[j] = 1; lst[nl++] = j; }
            acc[j] += a; if (fabs(a) > smax) smax = fabs(a);
            const int k = pk[j];
            if (k >= 0 && hst[k] != tt) { hst[k] = tt; int r = nh++; while (r > 0 && heap[(r - 1) / 2] > k) { heap[r] = heap[(r - 1) / 2]; r = (r - 1) / 2; } heap[r] = k; }
        }
        double mag = smax;
        while (nh > 0) {
            const int k = heap[0];       /* (the earliest pivot first: its row holds no column of an earlier pivot) */
            { const int last = heap[--nh]; int r = 0; for (;;) { int c = 2 * r + 1; if (c >= nh) break; if (c + 1 < nh && heap[c + 1] < heap[c]) c++; if (heap[c] >= last) break; heap[r] = heap[c]; r = c; } if (nh > 0) heap[r] = last; }
            const int jp = pc[k];
            const double f = acc[jp] / pval[k];
            if (f == 0) continue;
            rhs -= f * pb[k]; if (fabs(f * pb[k]) > bmag) bmag = fabs(f * pb[k]);
            if (fabs(f) * pmx[k] > mag) mag = fabs(f) * pmx[k];
            for (long q = ps[k]; q < ps[k + 1]; q++) {
                const int j = pi[q];
                if (!inl[j]) { inl[j] = 1; lst[nl++] = j; }
                acc[j] -= f * pv[q];
                const int k2 = pk[j];
                if (k2 > k && hst[k2] != tt) { hst[k2] = tt; int r = nh++; while (r > 0 && heap[(r - 1) / 2] > k2) { heap[r] = heap[(r - 1) / 2]; r = (r - 1) / 2; } heap[r] = k2; }
            }
            acc[jp] = 0;
            work += ps[k + 1] - ps[k];
        }
        /* what is left on the columns not yet pivots (a pivot column's entry is eliminated; its residue is rounding) */
        double rmax = 0;
        for (int q = 0; q < nl; q++) { const int j = lst[q]; if (pk[j] >= 0) acc[j] = 0; else if (fabs(acc[j]) > rmax) rmax = fabs(acc[j]); }
        if (rmax <= 1e-11 * mag) {
            if (fabs(rhs) <= 1e-9 * (1.0 + bmag)) { dep[t] = 1; ndep++; dent += ep[t + 1] - ep[t]; }
            else if (ninc) (*ninc)++;
        } else {
            int jb = -1;
            for (int q = 0; q < nl; q++) { const int j = lst[q]; if (pk[j] < 0 && fabs(acc[j]) >= 0.1 * rmax && (jb < 0 || cnt[j] < cnt[jb] || (cnt[j] == cnt[jb] && colw[j] > colw[jb]))) jb = j; }
            long need = 0; for (int q = 0; q < nl; q++) { const int j = lst[q]; if (pk[j] < 0 && j != jb && fabs(acc[j]) > 1e-14 * rmax) need++; }
            if (used + need + 1 > cap) { cap = 2 * (used + need + 1); int *pi2 = realloc(pi, sizeof(int) * (size_t)cap); double *pv2 = realloc(pv, sizeof(double) * (size_t)cap);
                if (!pi2 || !pv2) { fprintf(stderr, "brisk: out of memory (dependent rows)\n"); exit(1); } pi = pi2; pv = pv2; }
            const int k = npiv++;
            pc[k] = jb; pval[k] = acc[jb]; pb[k] = rhs; pmx[k] = rmax; ps[k] = used;
            for (int q = 0; q < nl; q++) { const int j = lst[q]; if (pk[j] < 0 && j != jb && fabs(acc[j]) > 1e-14 * rmax) { pi[used] = j; pv[used++] = acc[j]; } }
            ps[k + 1] = used; pk[jb] = k;
            work += need;
        }
        for (int q = 0; q < nl; q++) { acc[lst[q]] = 0; inl[lst[q]] = 0; }
        if (work > wcap + wcredit * dent) { aborted = 1; *capped = 1; }
    }
    if (getenv("BRISK_LPDEPDBG")) fprintf(stderr, "  [dependent rows: %d equations, %d pivots, %d dependent%s; work %ld of %ld]\n", me, npiv, ndep, aborted ? ", stopped at the work cap or the stop flag" : "", work, wcap + wcredit * dent);
    free(colw); free(rows); free(cnt); free(pk); free(pc); free(ps); free(pval); free(pb); free(pmx); free(pi); free(pv); free(acc); free(lst); free(inl); free(heap); free(hst);
    return ndep;
}
/* (5 November 2026, ISSUES 836) the search in the fixed order above. It costs least when its fill stays small, which it
 * does on 97 of 113 LPs with dependent equations (the shifted geometric mean of its time 0.6 ms, the search by Markowitz
 * pivoting 1.7 ms: its row tables and column lists cost a few times the entries); on the other 16 it reaches its cap, and
 * its result depends on the order of the input */
int lp_dependent_rows(int me, int n, const long *ep, const int *ej, const double *ev, const double *eb, char *dep, const volatile int *stop) {
    int capped = 0;
    return dep_rows_elim(me, n, ep, ej, ev, eb, NULL, dep, stop, &capped, NULL);
}
