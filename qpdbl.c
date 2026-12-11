/* qpdbl.c - doubleton equations of a QP substituted out before the interior-point method, and the solution mapped back
 * (the SOCP developer, 23 October 2026; IMPLEMENTATION 28.2).
 *
 * An equality row with two entries, a_ik x_k + a_ij x_j = b_i, gives x_k = alpha + beta x_j (alpha = b_i / a_ik,
 * beta = -a_ij / a_ik): column k and row i leave the problem (Andersen and Andersen, "Presolving in linear programming",
 * 1995). The column to eliminate is one whose H column has no entry off the diagonal, so that H keeps its pattern:
 * h_jj += h_kk beta^2, c_j += beta (c_k + h_kk alpha), c0 += h_kk alpha^2 / 2 + c_k alpha; each other row r of column k
 * gets beta a_rk in column j and its bounds shifted by a_rk alpha. Only a column whose bounds are implied by its
 * partner's through the row is eliminated (x_k implied free), so that no bound moves. One pass takes a set of such rows in which no column is both
 * eliminated and kept as another's partner; the passes repeat while they find rows (substitutions make new ones).
 *
 * Postsolve, the passes in reverse: x_k = alpha + beta x_j, z_k = 0 (x_j keeps the bound multiplier); the row's
 * multiplier from column k's dual equation as it was at its pass, a_ik y_i = h_kk x_k + c_k - sum_{r != i} a_rk y_r;
 * column j's dual equation then holds by
 * construction (its terms are those of the reduced problem). */
#include "qp.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "alloc.h"      /* (8 December 2026, ISSUES 978: the registry of a solve's allocations, in the library; the try variants of an allocation) */

static int fin_(double v) { return v > -QP_INF && v < QP_INF; }

typedef struct {
    int i, k, j;                  /* original indices: the row, the eliminated column, its partner */
    double alpha, beta, aik, hkk, ck;
    long e0, e1;                  /* column k's other entries at the pass (rows original, values) in the arrays below */
} DblStep;

struct QpDbl {
    int n0, m0, n, m;             /* the original sizes and the reduced */
    int *col0, *row0;             /* the reduced problem's columns and rows, as original indices */
    DblStep *st; int ns, cap;
    int *er; double *ev; long ne, ecap;
};
typedef struct QpDbl QpDbl;

void qpdbl_free(QpDbl *D) { if (!D) return; free(D->col0); free(D->row0); free(D->st); free(D->er); free(D->ev); free(D); }

/* the working problem: CSC A, H's lower triangle, with the original indices of its rows and columns */
typedef struct { int n, m; int *Ap, *Ai, *Hp, *Hi; double *Ax, *Hx, *c, *rl, *ru, *xl, *xu, c0; int *col0, *row0; } W;
static void w_free(W *w) { free(w->Ap); free(w->Ai); free(w->Ax); free(w->Hp); free(w->Hi); free(w->Hx); free(w->c); free(w->rl); free(w->ru); free(w->xl); free(w->xu); free(w->col0); free(w->row0); }

static int push_step(QpDbl *D, const DblStep *s) {
    if (D->ns == D->cap) { const int c2 = D->cap ? 2 * D->cap : 256; DblStep *t = brisk_try_realloc(D->st, sizeof(DblStep) * (size_t)c2); if (!t) return -1; D->st = t; D->cap = c2; }
    D->st[D->ns++] = *s; return 0;
}
static int push_entry(QpDbl *D, int r, double v) {
    if (D->ne == D->ecap) { const long c2 = D->ecap ? 2 * D->ecap : 4096; int *a = brisk_try_realloc(D->er, sizeof(int) * (size_t)c2); double *b = brisk_try_realloc(D->ev, sizeof(double) * (size_t)c2); if (!a || !b) { if (a) D->er = a; if (b) D->ev = b; return -1; } D->er = a; D->ev = b; D->ecap = c2; }
    D->er[D->ne] = r; D->ev[D->ne] = v; D->ne++; return 0;
}

/* the choice in an equality row i with the two entries a_ip, a_iq (columns p < q, with cp and cq entries): 1 and the
 * eliminated column k, its partner j, a_ik and x_k = al + be x_j when the row is taken */
static int choose(const W *w, int i, int p, int q, double ap, double aq, int cp, int cq, const int *hoff, int *ko, int *jo, double *ako, double *alo, double *beo) {
    int k = -1, j = -1; double ak = 0;
    /* the eliminated column: H diagonal there, a pivot of at least a tenth of the row's largest entry, its bounds
     * implied by the partner's through the row (x_k implied free: moving a bound of k onto j cost iterations, QSHIP12S,
     * QP: 13 -> 20, the 138 Maros-Meszaros QPs 16 more and 8 fewer, the cause not found); the shorter column first */
    double al = 0, be = 0;
    for (int o = 0; o < 2 && k < 0; o++) {
        const int first = cp <= cq ? o == 0 : o == 1;
        const int kk = first ? p : q, jj = first ? q : p; const double ak_ = first ? ap : aq, aj_ = first ? aq : ap;
        if (hoff[kk] != 0 || fabs(ak_) < 0.1 * fmax(fabs(ap), fabs(aq))) continue;
        const double a1 = w->rl[i] / ak_, b1 = -aj_ / ak_;
        double tl = -QP_INF, tu = QP_INF;      /* k's bounds on x_j */
        if (b1 > 0) { if (fin_(w->xl[kk])) tl = (w->xl[kk] - a1) / b1; if (fin_(w->xu[kk])) tu = (w->xu[kk] - a1) / b1; }
        else { if (fin_(w->xu[kk])) tl = (w->xu[kk] - a1) / b1; if (fin_(w->xl[kk])) tu = (w->xl[kk] - a1) / b1; }
        if (tl > w->xl[jj] || tu < w->xu[jj]) continue;
        k = kk; j = jj; ak = ak_; al = a1; be = b1;
    }
    if (k < 0) return 0;
    if (fin_(w->xl[j]) && fin_(w->xu[j]) && w->xu[j] - w->xl[j] <= 1e-12 * (1 + fabs(w->xl[j]))) return 0;   /* (j fixed: left to the reduction) */
    *ko = k; *jo = j; *ako = ak; *alo = al; *beo = be; return 1;
}

/* w replaced by its columns j with dead[j] != 1 (nmap) and its rows with mmap[i] >= 0: A given (Ap, Ai, Ax, n2 columns),
 * H's kept columns with each diagonal set from hd */
static void replace_w(W *w, const signed char *dead, const int *nmap, const int *mmap, int n2, int m2, int *Ap, int *Ai, double *Ax, const double *hd) {
    const int n = w->n, m = w->m;
    /* the new H: the kept columns' entries, the partners' diagonals set from hd */
    int *Hp = NULL, *Hi = NULL; double *Hx = NULL;
    {   long hz = 0; if (w->Hp) hz = w->Hp[n];
        Hp = malloc(sizeof(int) * ((size_t)n2 + 1)); Hi = malloc(sizeof(int) * ((size_t)hz + n2 + 1)); Hx = malloc(sizeof(double) * ((size_t)hz + n2 + 1));
        long h = 0; int cc = 0;
        for (int j = 0; j < n; j++) {
            if (dead[j] == 1) continue;
            Hp[cc] = (int)h; int had = 0;
            if (w->Hp) for (int p = w->Hp[j]; p < w->Hp[j + 1]; p++) {
                const int i = w->Hi[p]; if (dead[i] == 1) continue;          /* (an eliminated column's H is diagonal only: none here) */
                if (i == j) { if (!had && hd[j] != 0) { Hi[h] = cc; Hx[h] = hd[j]; h++; } had = 1; }
                else { Hi[h] = nmap[i]; Hx[h] = w->Hx[p]; h++; }
            }
            if (!had && hd[j] != 0) {      /* (a new diagonal entry: placed first, the diagonal is the column's first row in a lower triangle) */
                memmove(Hi + Hp[cc] + 1, Hi + Hp[cc], sizeof(int) * (size_t)(h - Hp[cc])); memmove(Hx + Hp[cc] + 1, Hx + Hp[cc], sizeof(double) * (size_t)(h - Hp[cc]));
                Hi[Hp[cc]] = cc; Hx[Hp[cc]] = hd[j]; h++;
            }
            cc++;
        }
        Hp[n2] = (int)h;
    }
    double *c = malloc(sizeof(double) * ((size_t)n2 + 1)), *xl = malloc(sizeof(double) * ((size_t)n2 + 1)), *xu = malloc(sizeof(double) * ((size_t)n2 + 1));
    double *rl = malloc(sizeof(double) * ((size_t)m2 + 1)), *ru = malloc(sizeof(double) * ((size_t)m2 + 1));
    int *col0 = malloc(sizeof(int) * ((size_t)n2 + 1)), *row0 = malloc(sizeof(int) * ((size_t)m2 + 1));
    for (int j = 0; j < n; j++) if (nmap[j] >= 0) { const int a = nmap[j]; c[a] = w->c[j]; xl[a] = w->xl[j]; xu[a] = w->xu[j]; col0[a] = w->col0[j]; }
    for (int i = 0; i < m; i++) if (mmap[i] >= 0) { const int a = mmap[i]; rl[a] = w->rl[i]; ru[a] = w->ru[i]; row0[a] = w->row0[i]; }
    const double c0 = w->c0;
    w_free(w);
    w->n = n2; w->m = m2; w->Ap = Ap; w->Ai = Ai; w->Ax = Ax; w->Hp = Hp; w->Hi = Hi; w->Hx = Hx; w->c = c; w->xl = xl; w->xu = xu; w->rl = rl; w->ru = ru; w->col0 = col0; w->row0 = row0; w->c0 = c0;
}

/* one pass: returns the number of rows eliminated (0: none), -1 on a failure (out of memory) */
static int pass(W *w, QpDbl *D, char **touch) {
    const int n = w->n, m = w->m;
    int *rc = brisk_try_calloc((size_t)m + 1, sizeof(int)), *rp1 = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *rp2 = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    double *rv1 = brisk_try_malloc(sizeof(double) * ((size_t)m + 1)), *rv2 = brisk_try_malloc(sizeof(double) * ((size_t)m + 1));
    int *hoff = brisk_try_calloc((size_t)n + 1, sizeof(int)), *ccnt = brisk_try_calloc((size_t)n + 1, sizeof(int));
    double *hd = brisk_try_calloc((size_t)n + 1, sizeof(double));
    signed char *mark = brisk_try_calloc((size_t)n + 1, 1);       /* 1: eliminated this pass, 2: a partner this pass */
    int *elim_row = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)), *partner = brisk_try_malloc(sizeof(int) * ((size_t)n + 1));
    char *rdead = brisk_try_calloc((size_t)m + 1, 1);
    if (!rc || !rp1 || !rp2 || !rv1 || !rv2 || !hoff || !ccnt || !hd || !mark || !elim_row || !partner || !rdead) { free(rc); free(rp1); free(rp2); free(rv1); free(rv2); free(hoff); free(ccnt); free(hd); free(mark); free(elim_row); free(partner); free(rdead); return -1; }
    for (int j = 0; j < n; j++) for (int p = w->Ap[j]; p < w->Ap[j + 1]; p++) if (w->Ax[p] != 0) {
        const int i = w->Ai[p]; if (rc[i] == 0) { rp1[i] = j; rv1[i] = w->Ax[p]; } else if (rc[i] == 1) { rp2[i] = j; rv2[i] = w->Ax[p]; }
        rc[i]++; ccnt[j]++;
    }
    if (w->Hp) for (int j = 0; j < n; j++) for (int p = w->Hp[j]; p < w->Hp[j + 1]; p++) {
        const int i = w->Hi[p]; if (w->Hx[p] == 0) continue;
        if (i == j) hd[j] += w->Hx[p]; else { hoff[i]++; hoff[j]++; }
    }
    int ne = 0;
    double *alpha = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)), *beta = brisk_try_malloc(sizeof(double) * ((size_t)n + 1));
    if (!alpha || !beta) { ne = -1; goto done; }
    for (int i = 0; i < m; i++) {
        if (rc[i] != 2 || !fin_(w->rl[i]) || w->rl[i] != w->ru[i]) continue;
        const int p = rp1[i], q = rp2[i];
        if (mark[p] || mark[q]) continue;
        int k, j; double ak, al, be;
        if (!choose(w, i, p, q, rv1[i], rv2[i], ccnt[p], ccnt[q], hoff, &k, &j, &ak, &al, &be)) continue;
        DblStep s; memset(&s, 0, sizeof s);
        s.i = w->row0[i]; s.k = w->col0[k]; s.j = w->col0[j]; s.alpha = al; s.beta = be; s.aik = ak; s.hkk = hd[k]; s.ck = w->c[k];
        s.e0 = D->ne;
        for (int p2 = w->Ap[k]; p2 < w->Ap[k + 1]; p2++) if (w->Ai[p2] != i && w->Ax[p2] != 0) if (push_entry(D, w->row0[w->Ai[p2]], w->Ax[p2])) { ne = -1; goto done; }
        s.e1 = D->ne;
        if (push_step(D, &s)) { ne = -1; goto done; }
        /* the problem's data that do not depend on the new matrix: cost, the rows' shifts */
        w->c[j] += be * (w->c[k] + hd[k] * al); w->c0 += 0.5 * hd[k] * al * al + w->c[k] * al;
        for (int p2 = w->Ap[k]; p2 < w->Ap[k + 1]; p2++) { const int r = w->Ai[p2]; if (r == i) continue; const double sh = w->Ax[p2] * al; if (fin_(w->rl[r])) w->rl[r] -= sh; if (fin_(w->ru[r])) w->ru[r] -= sh; }
        hd[j] += hd[k] * be * be;
        mark[k] = 1; mark[j] = 2; elim_row[k] = i; partner[k] = j; alpha[k] = al; beta[k] = be; rdead[i] = 1; ne++;
    }
    if (ne > 0) {
        /* the new A: each kept column's entries, a partner's merged with beta times its eliminated column's (row i left out) */
        int *nmap = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)), *mmap = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
        int *pk = brisk_try_malloc(sizeof(int) * ((size_t)n + 1));           /* the eliminated column whose partner is j (-1: none) */
        double *acc = brisk_try_calloc((size_t)m + 1, sizeof(double)), *accm = brisk_try_calloc((size_t)m + 1, sizeof(double)); int *mk = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *lst = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
        if (!nmap || !mmap || !pk || !acc || !accm || !mk || !lst) { free(nmap); free(mmap); free(pk); free(acc); free(accm); free(mk); free(lst); ne = -1; goto done; }
        int n2 = 0, m2 = 0;
        for (int j = 0; j < n; j++) { nmap[j] = mark[j] == 1 ? -1 : n2++; pk[j] = -1; }
        for (int k = 0; k < n; k++) if (mark[k] == 1) pk[partner[k]] = k;
        for (int i = 0; i < m; i++) { mmap[i] = rdead[i] ? -1 : m2++; mk[i] = -1; }
        char *tch = touch ? calloc((size_t)m2 + 1, 1) : NULL; if (touch) *touch = tch;   /* the rows of the merged columns, for the next pass */
        long nz = 0; for (int j = 0; j < n; j++) nz += w->Ap[j + 1] - w->Ap[j];
        int *Ap = malloc(sizeof(int) * ((size_t)n2 + 1)), *Ai = malloc(sizeof(int) * ((size_t)nz + 1)); double *Ax = malloc(sizeof(double) * ((size_t)nz + 1));
        long t = 0; int c2 = 0;
        for (int j = 0; j < n; j++) {
            if (mark[j] == 1) continue;
            Ap[c2] = (int)t; int nl = 0;
            /* (29 November 2026, the QP developer) a column with no eliminated column merged into it: its entries as they
             * are, the dead rows left out and the rows renumbered, the same entries in the same order as the accumulation
             * below gives when its rows increase (the CSC convention; otherwise that accumulation): the passes after the
             * first eliminate few rows, and each rebuilt every column through it (DCOPF_9241_pegase, QP: ten passes of 2.2-7
             * ms, the last eight for 271 down to 1 rows) */
            if (pk[j] < 0) {
                const long t0 = t; int ok = 1;
                for (int p = w->Ap[j]; p < w->Ap[j + 1]; p++) { const int r = w->Ai[p];
                    if (p > w->Ap[j] && r <= w->Ai[p - 1]) { ok = 0; break; }
                    const double v = w->Ax[p]; if (rdead[r] || !(v != 0 && fabs(v) > 1e-12 * fabs(v))) continue;
                    Ai[t] = mmap[r]; Ax[t] = v; t++; }
                if (ok) { c2++; continue; }
                t = t0;
            }
            for (int p = w->Ap[j]; p < w->Ap[j + 1]; p++) { const int r = w->Ai[p]; if (rdead[r]) continue; if (mk[r] != j) { mk[r] = j; acc[r] = 0; accm[r] = 0; lst[nl++] = r; } acc[r] += w->Ax[p]; accm[r] += fabs(w->Ax[p]); }
            if (pk[j] >= 0) { const int k = pk[j]; for (int p = w->Ap[k]; p < w->Ap[k + 1]; p++) { const int r = w->Ai[p]; if (rdead[r]) continue; if (mk[r] != j) { mk[r] = j; acc[r] = 0; accm[r] = 0; lst[nl++] = r; } acc[r] += beta[k] * w->Ax[p]; accm[r] += fabs(beta[k] * w->Ax[p]); } }
            if (pk[j] >= 0 && tch) { const int k = pk[j]; for (int p = w->Ap[j]; p < w->Ap[j + 1]; p++) if (!rdead[w->Ai[p]]) tch[mmap[w->Ai[p]]] = 1; for (int p = w->Ap[k]; p < w->Ap[k + 1]; p++) if (!rdead[w->Ai[p]]) tch[mmap[w->Ai[p]]] = 1; }
            /* (rows in increasing order, as the CSC convention of the readers) */
            for (int a = 1; a < nl; a++) { const int v = lst[a]; int b = a - 1; while (b >= 0 && lst[b] > v) { lst[b + 1] = lst[b]; b--; } lst[b + 1] = v; }
            /* (23 October 2026, the night) an entry that cancels to the rounding of its terms is a zero: a_rj + beta a_rk with
             * a_rj = -beta a_rk exactly in the data leaves 1e-17 of them, kept it became a row of tiny entries that the
             * scaling multiplied by 9.8e16 (DCOPF_300_ieee, QP, a DC power flow of PGLib's 300-bus grid: two lines in series
             * through a bus without load; the iteration limit in 200 iterations, then the solve without the substitutions) */
            for (int a = 0; a < nl; a++) { const int r = lst[a]; if (acc[r] != 0 && fabs(acc[r]) > 1e-12 * accm[r]) { Ai[t] = mmap[r]; Ax[t] = acc[r]; t++; } }
            c2++;
        }
        Ap[n2] = (int)t;
        replace_w(w, mark, nmap, mmap, n2, m2, Ap, Ai, Ax, hd);
        free(nmap); free(mmap); free(pk); free(acc); free(accm); free(mk); free(lst);
    }
done:
    free(rc); free(rp1); free(rp2); free(rv1); free(rv2); free(hoff); free(ccnt); free(hd); free(mark); free(elim_row); free(partner); free(rdead); free(alpha); free(beta);
    return ne;
}

/* The passes after the first, without rebuilding the problem between them (29 November 2026, the QP developer;
 * BRISK_QPDBLINC=0: each pass rebuilt as the first). A pass after the first eliminates few rows (DCOPF_9241_pegase, QP:
 * 882 rows in the first pass, then 271, 114, 48, 16, 7, 5, 2, 1 along chains of doubletons), but its scan and its rebuild
 * cost as much as the first's (1.5 ms each there, 72555 rows). The same passes are made here with work in proportion to
 * what they touch, and give the same reduced problem bit for bit:
 *  - the columns live in a pool (a merged column is appended, its old entries left), each sorted by row;
 *  - each row keeps its number of entries and the sum and the sum of squares of its columns' indices (modulo 2^64), from
 *    which a row with two entries gives its two columns: p + q and (p - q)^2 = 2 (p^2 + q^2) - (p + q)^2;
 *  - a pass looks only at the rows of the columns merged in the pass before (and, for the first of these passes, those of
 *    the first pass): every other row is as it was when a pass turned it down, and is turned down again (its entries,
 *    its bounds, its columns' bounds and entry counts are unchanged), so that the eliminations are the same, in the same
 *    order, as a full pass's;
 *  - a merge computes each entry as the rebuild does (a_rj + beta a_rk, the same cancellation rule), and the problem is
 *    compacted once at the end. touch: the first pass's merged rows (w's numbering). Returns the rows eliminated, -1 on
 *    a failure (w then still freeable). */
static int cmp_int_(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
static int two_cols(unsigned long long s, unsigned long long q2, int n, int *p, int *q) {
    const unsigned long long d2 = 2 * q2 - s * s;               /* (p - q)^2, exact: it is below 2^62 */
    unsigned long long d = (unsigned long long)sqrt((double)d2);
    while (d > 0 && d * d > d2) d--;
    while ((d + 1) * (d + 1) <= d2) d++;
    if (d * d != d2 || ((s - d) & 1ULL) || d == 0 || s + d > 2ULL * (unsigned long long)(n - 1)) return -1;
    *p = (int)((s - d) / 2); *q = (int)((s + d) / 2); return 0;
}
static long find_row(const int *pr, long a, long len, int r) {
    long lo = a, hi = a + len - 1;
    while (lo <= hi) { const long md = lo + (hi - lo) / 2; if (pr[md] == r) return md; if (pr[md] < r) lo = md + 1; else hi = md - 1; }
    return -1;
}
static int passes_more(W *w, QpDbl *D, char *touch, int npass, int *nelim) {
    const int n = w->n, m = w->m; const long nz = w->Ap[n];
    int ret = 0, tot = 0, nc = 0;
    long pcap = nz + nz / 4 + 64, ptop = nz;
    int *pr = brisk_try_malloc(sizeof(int) * (size_t)pcap); double *pv = brisk_try_malloc(sizeof(double) * (size_t)pcap);
    long *cpos = brisk_try_malloc(sizeof(long) * ((size_t)n + 1)); int *clen = brisk_try_malloc(sizeof(int) * ((size_t)n + 1));
    int *cnt = brisk_try_calloc((size_t)m + 1, sizeof(int)); unsigned long long *rs = brisk_try_calloc((size_t)m + 1, sizeof *rs), *rq = brisk_try_calloc((size_t)m + 1, sizeof *rq);
    int *hoff = brisk_try_calloc((size_t)n + 1, sizeof(int)); double *hd = brisk_try_calloc((size_t)n + 1, sizeof(double));
    signed char *mark = brisk_try_calloc((size_t)n + 1, 1), *cdead = brisk_try_calloc((size_t)n + 1, 1); char *rdead = brisk_try_calloc((size_t)m + 1, 1);
    int *cand = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    int *ei = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)), *ek = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)), *ej = brisk_try_malloc(sizeof(int) * ((size_t)n + 1));
    double *eb = brisk_try_malloc(sizeof(double) * ((size_t)n + 1));
    if (!pr || !pv || !cpos || !clen || !cnt || !rs || !rq || !hoff || !hd || !mark || !cdead || !rdead || !cand || !ei || !ek || !ej || !eb) { ret = -1; goto out; }
    memcpy(pr, w->Ai, sizeof(int) * (size_t)nz); memcpy(pv, w->Ax, sizeof(double) * (size_t)nz);
    for (int j = 0; j < n; j++) {
        cpos[j] = w->Ap[j]; clen[j] = w->Ap[j + 1] - w->Ap[j];
        for (long x = cpos[j]; x < cpos[j] + clen[j]; x++) { const int r = pr[x]; cnt[r]++; rs[r] += (unsigned long long)j; rq[r] += (unsigned long long)j * (unsigned long long)j; }
    }
    if (w->Hp) for (int j = 0; j < n; j++) for (int p = w->Hp[j]; p < w->Hp[j + 1]; p++) {
        const int i = w->Hi[p]; if (w->Hx[p] == 0) continue;
        if (i == j) hd[j] += w->Hx[p]; else { hoff[i]++; hoff[j]++; }
    }
    for (int i = 0; i < m; i++) if (touch[i]) cand[nc++] = i;
    for (int ps = 0; ps < npass && nc > 0; ps++) {
        /* (the rows in increasing order: sorted when they are few, else read from their flags) */
        if ((long)nc * 16 > (long)m) { nc = 0; for (int i = 0; i < m; i++) if (touch[i]) { touch[i] = 0; cand[nc++] = i; } }
        else { qsort(cand, (size_t)nc, sizeof(int), cmp_int_); for (int a = 0; a < nc; a++) touch[cand[a]] = 0; }
        int ne = 0;
        for (int a = 0; a < nc; a++) {
            const int i = cand[a];
            if (rdead[i] || cnt[i] != 2 || !fin_(w->rl[i]) || w->rl[i] != w->ru[i]) continue;
            int p, q; if (two_cols(rs[i], rq[i], n, &p, &q)) { ret = -1; goto out; }
            if (mark[p] || mark[q]) continue;
            const long xp = find_row(pr, cpos[p], clen[p], i), xq = find_row(pr, cpos[q], clen[q], i);
            if (xp < 0 || xq < 0 || cdead[p] || cdead[q]) { ret = -1; goto out; }
            int k, j; double ak, al, be;
            if (!choose(w, i, p, q, pv[xp], pv[xq], clen[p], clen[q], hoff, &k, &j, &ak, &al, &be)) continue;
            DblStep s; memset(&s, 0, sizeof s);
            s.i = w->row0[i]; s.k = w->col0[k]; s.j = w->col0[j]; s.alpha = al; s.beta = be; s.aik = ak; s.hkk = hd[k]; s.ck = w->c[k];
            s.e0 = D->ne;
            for (long x = cpos[k]; x < cpos[k] + clen[k]; x++) if (pr[x] != i) if (push_entry(D, w->row0[pr[x]], pv[x])) { ret = -1; goto out; }
            s.e1 = D->ne;
            if (push_step(D, &s)) { ret = -1; goto out; }
            w->c[j] += be * (w->c[k] + hd[k] * al); w->c0 += 0.5 * hd[k] * al * al + w->c[k] * al;
            for (long x = cpos[k]; x < cpos[k] + clen[k]; x++) { const int r = pr[x]; if (r == i) continue; const double sh = pv[x] * al; if (fin_(w->rl[r])) w->rl[r] -= sh; if (fin_(w->ru[r])) w->ru[r] -= sh; }
            hd[j] += hd[k] * be * be;
            mark[k] = 1; mark[j] = 2; ei[ne] = i; ek[ne] = k; ej[ne] = j; eb[ne] = be; rdead[i] = 1; ne++;
        }
        /* the merges: column j becomes a_rj + beta a_rk over the live rows, in the order of the rows */
        nc = 0;
        for (int e = 0; e < ne; e++) {
            const int k = ek[e], j = ej[e]; const double be = eb[e];
            const unsigned long long uk = (unsigned long long)k, uj = (unsigned long long)j;
            mark[k] = 0; mark[j] = 0;
            if (ptop + clen[j] + clen[k] > pcap) {
                const long c2 = 2 * pcap + clen[j] + clen[k];
                int *a2 = brisk_try_realloc(pr, sizeof(int) * (size_t)c2); if (!a2) { ret = -1; goto out; } pr = a2;
                double *b2 = brisk_try_realloc(pv, sizeof(double) * (size_t)c2); if (!b2) { ret = -1; goto out; } pv = b2;
                pcap = c2;
            }
            long a = cpos[j], b = cpos[k], t = ptop; const long ae = a + clen[j], be_ = b + clen[k];
            while (a < ae || b < be_) {
                if (a < ae && rdead[pr[a]]) { a++; continue; }
                if (b < be_ && rdead[pr[b]]) { b++; continue; }
                const int ra = a < ae ? pr[a] : m, rb = b < be_ ? pr[b] : m;
                const int r = ra < rb ? ra : rb;
                double acc = 0, accm = 0;
                if (ra == r) { acc += pv[a]; accm += fabs(pv[a]); }
                if (rb == r) { acc += be * pv[b]; accm += fabs(be * pv[b]); }
                const int keep = acc != 0 && fabs(acc) > 1e-12 * accm;
                if (keep) { pr[t] = r; pv[t] = acc; t++; }
                if (rb == r) {           /* row r loses column k; column j's entry stays, comes or cancels */
                    cnt[r]--; rs[r] -= uk; rq[r] -= uk * uk;
                    if (ra != r && keep) { cnt[r]++; rs[r] += uj; rq[r] += uj * uj; }
                    if (ra == r && !keep) { cnt[r]--; rs[r] -= uj; rq[r] -= uj * uj; }
                }
                if (!touch[r]) { touch[r] = 1; cand[nc++] = r; }
                if (ra == r) a++;
                if (rb == r) b++;
            }
            cpos[j] = ptop; clen[j] = (int)(t - ptop); ptop = t;
            cdead[k] = 1; clen[k] = 0;
        }
        tot += ne;
        if (ne == 0) break;
    }
    for (int a = 0; a < nc; a++) touch[cand[a]] = 0;
    if (tot > 0) {
        int *nmap = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)), *mmap = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
        if (!nmap || !mmap) { free(nmap); free(mmap); ret = -1; goto out; }
        int n2 = 0, m2 = 0; long nz2 = 0;
        for (int j = 0; j < n; j++) { nmap[j] = cdead[j] ? -1 : n2++; if (!cdead[j]) nz2 += clen[j]; }
        for (int i = 0; i < m; i++) mmap[i] = rdead[i] ? -1 : m2++;
        int *Ap = brisk_try_malloc(sizeof(int) * ((size_t)n2 + 1)), *Ai = brisk_try_malloc(sizeof(int) * ((size_t)nz2 + 1)); double *Ax = brisk_try_malloc(sizeof(double) * ((size_t)nz2 + 1));
        if (!Ap || !Ai || !Ax) { free(Ap); free(Ai); free(Ax); free(nmap); free(mmap); ret = -1; goto out; }
        long t = 0; int c2 = 0;
        for (int j = 0; j < n; j++) {
            if (cdead[j]) continue;
            Ap[c2++] = (int)t;
            for (long x = cpos[j]; x < cpos[j] + clen[j]; x++) if (!rdead[pr[x]]) { Ai[t] = mmap[pr[x]]; Ax[t] = pv[x]; t++; }
        }
        Ap[n2] = (int)t;
        replace_w(w, cdead, nmap, mmap, n2, m2, Ap, Ai, Ax, hd);
        free(nmap); free(mmap);
    }
    *nelim += tot; ret = tot;
out:
    free(pr); free(pv); free(cpos); free(clen); free(cnt); free(rs); free(rq); free(hoff); free(hd); free(mark); free(cdead); free(rdead);
    free(cand); free(ei); free(ek); free(ej); free(eb);
    return ret;
}

/* the reduced problem P2 (its own arrays; qp_prob_free frees them) and the record for the postsolve; NULL when no row was
 * eliminated (or on a failure) */
/* 1 when some equality row has exactly two entries (or the count cannot be made) */
const int *qp_memo_dbl_rows(const QpProb *P, int *nr);
static int dbl_any(const QpProb *P) {
    const int n = P->n, m = P->m;
    {   int nr = 0; const int *rr = qp_memo_dbl_rows(P, &nr);      /* (27 November 2026: a model's rows with two entries, counted once) */
        if (rr) { int any = 0; for (int k = 0; k < nr && !any; k++) { const int i = rr[k]; any = fin_(P->rl[i]) && P->rl[i] == P->ru[i]; } return any; } }
    int *rc0 = brisk_try_calloc((size_t)m + 1, sizeof(int)); if (!rc0) return 1;
    for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0) rc0[P->Ai[p]]++;
    int any = 0; for (int i = 0; i < m && !any; i++) any = rc0[i] == 2 && fin_(P->rl[i]) && P->rl[i] == P->ru[i];
    free(rc0);
    return any;
}
QpDbl *qpdbl_presolve(const QpProb *P, QpProb *P2, int *nelim) {
    *nelim = 0;
    if (P->nqc > 0 || P->m <= 0 || P->n <= 0) return NULL;
    /* (15 November 2026, the QP developer) first whether any row can be substituted at all: an equality row with exactly
     * two entries (the first test of pass below). Without one nothing is copied: the working copy of the problem was
     * made at every call, 17 ms of a 150 ms re-solve of a model predictive control QP with 1.9 million entries and no
     * such row. */
    if (!dbl_any(P)) return NULL;
    W w; memset(&w, 0, sizeof w);
    const int n = P->n, m = P->m; const long nz = P->Ap[n], hz = P->Hp ? P->Hp[n] : 0;
    w.n = n; w.m = m; w.c0 = P->c0;
    w.Ap = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); w.Ai = brisk_try_malloc(sizeof(int) * ((size_t)nz + 1)); w.Ax = brisk_try_malloc(sizeof(double) * ((size_t)nz + 1));
    w.Hp = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); w.Hi = brisk_try_malloc(sizeof(int) * ((size_t)hz + 1)); w.Hx = brisk_try_malloc(sizeof(double) * ((size_t)hz + 1));
    w.c = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)); w.xl = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)); w.xu = brisk_try_malloc(sizeof(double) * ((size_t)n + 1));
    w.rl = brisk_try_malloc(sizeof(double) * ((size_t)m + 1)); w.ru = brisk_try_malloc(sizeof(double) * ((size_t)m + 1));
    w.col0 = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); w.row0 = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    QpDbl *D = calloc(1, sizeof *D);
    if (!w.Ap || !w.Ai || !w.Ax || !w.Hp || !w.Hi || !w.Hx || !w.c || !w.xl || !w.xu || !w.rl || !w.ru || !w.col0 || !w.row0 || !D) { w_free(&w); free(D); return NULL; }
    memcpy(w.Ap, P->Ap, sizeof(int) * ((size_t)n + 1)); memcpy(w.Ai, P->Ai, sizeof(int) * (size_t)nz); memcpy(w.Ax, P->Ax, sizeof(double) * (size_t)nz);
    if (P->Hp) { memcpy(w.Hp, P->Hp, sizeof(int) * ((size_t)n + 1)); memcpy(w.Hi, P->Hi, sizeof(int) * (size_t)hz); memcpy(w.Hx, P->Hx, sizeof(double) * (size_t)hz); }
    else for (int j = 0; j <= n; j++) w.Hp[j] = 0;
    memcpy(w.c, P->c, sizeof(double) * (size_t)n); memcpy(w.xl, P->xl, sizeof(double) * (size_t)n); memcpy(w.xu, P->xu, sizeof(double) * (size_t)n);
    memcpy(w.rl, P->rl, sizeof(double) * (size_t)m); memcpy(w.ru, P->ru, sizeof(double) * (size_t)m);
    for (int j = 0; j < n; j++) w.col0[j] = j;
    for (int i = 0; i < m; i++) w.row0[i] = i;
    D->n0 = n; D->m0 = m;
    const char *ev_ = getenv("BRISK_QPDBLINC"); const int inc = !(ev_ && ev_[0] == '0');
    for (int ps = 0; ps < 20; ps++) {
        char *touch = NULL;
        const int e = pass(&w, D, ps == 0 && inc ? &touch : NULL);
        if (e < 0) { free(touch); w_free(&w); qpdbl_free(D); return NULL; }
        if (e == 0) { free(touch); break; }
        *nelim += e;
        if (touch) {         /* the passes after the first, without a rebuild between them */
            const int e2 = passes_more(&w, D, touch, 19, nelim); free(touch);
            if (e2 < 0) { w_free(&w); qpdbl_free(D); return NULL; }
            break;
        }
    }
    if (*nelim == 0) { w_free(&w); qpdbl_free(D); return NULL; }
    memset(P2, 0, sizeof *P2);
    P2->n = w.n; P2->m = w.m; P2->Ap = w.Ap; P2->Ai = w.Ai; P2->Ax = w.Ax; P2->Hp = w.Hp; P2->Hi = w.Hi; P2->Hx = w.Hx;
    P2->c = w.c; P2->c0 = w.c0; P2->rl = w.rl; P2->ru = w.ru; P2->xl = w.xl; P2->xu = w.xu; P2->maxim = P->maxim;
    memcpy(P2->name, P->name, sizeof P2->name);
    D->n = w.n; D->m = w.m; D->col0 = w.col0; D->row0 = w.row0;
    return D;
}

/* the reduced problem's solution (x2, y2, z2) mapped to the original problem's (x, y, z: n0, m0, n0) */
void qpdbl_postsolve(const QpDbl *D, const QpProb *P, const double *x2, const double *y2, const double *z2, double *x, double *y, double *z) {
    (void)P;
    for (int j = 0; j < D->n0; j++) { x[j] = 0; z[j] = 0; }
    for (int i = 0; i < D->m0; i++) y[i] = 0;
    for (int a = 0; a < D->n; a++) { x[D->col0[a]] = x2[a]; z[D->col0[a]] = z2[a]; }
    for (int a = 0; a < D->m; a++) y[D->row0[a]] = y2[a];
    for (int t = D->ns - 1; t >= 0; t--) {
        const DblStep *s = &D->st[t];
        x[s->k] = s->alpha + s->beta * x[s->j];
        z[s->k] = 0;                  /* (k's bounds are implied by j's: their multiplier is j's) */
        double r = s->hkk * x[s->k] + s->ck;
        for (long e = s->e0; e < s->e1; e++) r -= D->ev[e] * y[D->er[e]];
        y[s->i] = r / s->aik;
    }
}

/* ---- Parallel rows (29 November 2026, the QP developer; BRISK_QPPAR=0: off) ----
 * Rows whose entries are proportional, a_t = lambda_t a_r (the same columns, the ratios equal to 1e-12), are one row
 * a_r x in [L, U] with the intersection of their bounds (Andersen and Andersen, "Presolving in linear programming", 1995,
 * the duplicate rows). Models write a two-sided limit as two one-sided rows, a row and its negation, and limits of several
 * kinds on the same expression (the DC power flows of PGLib's grids: the thermal limit of each line both ways and its
 * angle-difference limit both ways, parallel lines: 138,816 inequality rows of two entries over 29,751 distinct rows,
 * DCOPF_19402_goc, QP). Each such row is an unknown of the interior-point method's augmented system, with its own slack
 * and multipliers. Found by hashing each row's columns and its entries over its first entry (the ratios' last 20 bits
 * dropped, so that rows equal to rounding meet), then compared entry by entry: O(nnz(A)) expected. A set whose bounds do
 * not intersect is left as it is (the method then finds the infeasibility). The multiplier of the merged row goes to the
 * row whose bound it is (y > 0 at the lower bound, divided by that row's lambda); the others get 0. */
struct QpPar { int m0, m, all; int *row0, *srl, *sru; double *lml, *lmu; };      /* (all: every parallel set merged) */
typedef struct QpPar QpPar;
int qppar_all(const QpPar *Q) { return Q && Q->all; }
void qppar_free(QpPar *Q) { if (!Q) return; free(Q->row0); free(Q->srl); free(Q->sru); free(Q->lml); free(Q->lmu); free(Q); }
int qp_memo_par_get(const QpProb *P, const int **rep, const double **lam);
void qp_memo_par_put(const QpProb *P, int np, const int *rep, const double *lam);
/* (memo: P is a persistent model's own problem, whose A is fixed: the search's outcome, each row's representative and
 * ratio, is kept in the model's memory and a re-solve merges the bounds alone; the warm re-solve of an MPC QP of 40
 * stages, mass-spring, QP: the search cost 1.2 million instructions a solve and found nothing) */
QpPar *qppar_presolve(const QpProb *P, QpProb *P3, int *nmerged, int memo) {
    *nmerged = 0;
    {   static int on = -1; if (on < 0) { const char *e = getenv("BRISK_QPPAR"); on = !(e && e[0] == '0'); } if (!on) return NULL; }
    if (P->nqc > 0 || P->m <= 1 || P->n <= 0 || !P->Ap) return NULL;
    {   /* (a set of two rows or more is merged only with an inequality row in it, below: with every row an equation, as on
         * the owner's MPC QPs, nothing can be merged, and the search's pass over A, about 0.3 ms of a solve of 9 ms on
         * B010_R_mpc_mass_spring, QP, is not made) */
        int i = 0; while (i < P->m && P->rl[i] == P->ru[i] && fin_(P->rl[i])) i++;
        if (i == P->m) return NULL; }
    const int *mrep_ = NULL; const double *mlam_ = NULL;
    const int mnp_ = memo ? qp_memo_par_get(P, &mrep_, &mlam_) : -1;
    if (mnp_ == 0) return NULL;
    const int n = P->n, m = P->m; const long nz = P->Ap[n];
    QpPar *Q = NULL;
    int *rp = NULL, *rj = NULL, *slot = NULL; double *rv = NULL; uint64_t *hs = NULL;
    int *rep = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)); double *lam = brisk_try_malloc(sizeof(double) * ((size_t)m + 1));
    double *L = NULL, *U = NULL, *ll = NULL, *lu = NULL; int *sl = NULL, *su = NULL, *mmap = NULL;
    if (!rep || !lam) goto out;
    int npar = 0;
    if (mnp_ > 0) { memcpy(rep, mrep_, sizeof(int) * (size_t)m); memcpy(lam, mlam_, sizeof(double) * (size_t)m); npar = mnp_; }
    else {
    /* (29 November 2026) first the rows' patterns alone, hashed in one pass over A's columns (a row's columns come in
     * increasing order): parallel rows have the same pattern, so when no two rows share a pattern's hash and length
     * nothing can be merged, and the row-wise copy and the values' hashes below are not built. The same rows merged as
     * before; the cost of the search on a QP with nothing to merge falls from about 33 instructions an entry of A to
     * about 5 (CTRL_40, QP: 0.42 million instructions a solve of 21) */
    {   int dup = 0; size_t cap0 = 1; while (cap0 < 2 * (size_t)m + 2) cap0 <<= 1;
        uint64_t *ph = brisk_try_malloc(sizeof(uint64_t) * ((size_t)m + 1)); int *pc = brisk_try_calloc((size_t)m + 1, sizeof(int)), *sl0 = brisk_try_malloc(sizeof(int) * cap0);
        if (ph && pc && sl0) {
            for (int i = 0; i < m; i++) ph[i] = 1469598103934665603ULL;
            for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0) { const int i = P->Ai[p]; ph[i] = (ph[i] ^ (uint64_t)(unsigned)j) * 1099511628211ULL; pc[i]++; }
            for (size_t t = 0; t < cap0; t++) sl0[t] = -1;
            for (int i = 0; i < m && !dup; i++) { if (pc[i] == 0) continue;
                const uint64_t h = (ph[i] ^ (uint64_t)(unsigned)pc[i]) * 1099511628211ULL; size_t s0 = h & (cap0 - 1);
                while (sl0[s0] >= 0) { const int r = sl0[s0]; if (pc[r] == pc[i] && ((ph[r] ^ (uint64_t)(unsigned)pc[r]) * 1099511628211ULL) == h) { dup = 1; break; } s0 = (s0 + 1) & (cap0 - 1); }
                if (!dup) sl0[s0] = i; }
        } else dup = 1;
        free(ph); free(pc); free(sl0);
        if (!dup) { for (int i = 0; i < m; i++) { rep[i] = -1; lam[i] = 1.0; } if (memo) qp_memo_par_put(P, 0, rep, lam); goto out; }
    }
    rp = brisk_try_calloc((size_t)m + 2, sizeof(int)); rj = brisk_try_malloc(sizeof(int) * ((size_t)nz + 1)); rv = brisk_try_malloc(sizeof(double) * ((size_t)nz + 1));
    size_t cap = 1; while (cap < 2 * (size_t)m + 2) cap <<= 1;
    slot = brisk_try_malloc(sizeof(int) * cap); hs = brisk_try_malloc(sizeof(uint64_t) * ((size_t)m + 1));
    if (!rp || !rj || !rv || !slot || !hs) goto out;
    for (long p = 0; p < nz; p++) if (P->Ax[p] != 0) rp[P->Ai[p] + 2]++;
    for (int i = 0; i < m; i++) rp[i + 2] += rp[i + 1];
    for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0) { const int t = rp[P->Ai[p] + 1]++; rj[t] = j; rv[t] = P->Ax[p]; }
    /* (rp[i] .. rp[i+1]: row i's nonzero entries, its columns increasing when A's are; checked below) */
    for (size_t t = 0; t < cap; t++) slot[t] = -1;
    for (int i = 0; i < m; i++) {
        rep[i] = -1; lam[i] = 1.0;
        const int a = rp[i], b = rp[i + 1]; if (b == a) continue;
        uint64_t h = 1469598103934665603ULL ^ (uint64_t)(b - a); int sorted = 1;
        for (int p = a; p < b; p++) {
            if (p > a && rj[p] <= rj[p - 1]) sorted = 0;
            const double r = rv[p] / rv[a]; uint64_t u; memcpy(&u, &r, 8); u &= ~((1ULL << 20) - 1);
            h = (h ^ (uint64_t)(unsigned)rj[p]) * 1099511628211ULL; h = (h ^ u) * 1099511628211ULL;
        }
        hs[i] = h;
        if (!sorted) continue;             /* (a row with its columns out of order or repeated: left alone) */
        size_t s = h & (cap - 1);
        while (slot[s] >= 0) {
            const int r = slot[s];
            if (hs[r] == h && rp[r + 1] - rp[r] == b - a) {
                const int c = rp[r]; const double lm = rv[a] / rv[c]; int ok = isfinite(lm) && lm != 0;
                for (int t = 0; t < b - a && ok; t++) ok = rj[a + t] == rj[c + t] && fabs(rv[a + t] - lm * rv[c + t]) <= 1e-12 * fabs(rv[a + t]);
                if (ok) { rep[i] = r; lam[i] = lm; npar++; break; }
            }
            s = (s + 1) & (cap - 1);
        }
        if (rep[i] < 0) slot[s] = i;
    }
    if (memo) qp_memo_par_put(P, npar, rep, lam);
    }
    if (npar == 0) goto out;
    /* the merged bounds, and the row each comes from (-1: the representative itself) */
    L = brisk_try_malloc(sizeof(double) * (size_t)m); U = brisk_try_malloc(sizeof(double) * (size_t)m); ll = brisk_try_malloc(sizeof(double) * (size_t)m); lu = brisk_try_malloc(sizeof(double) * (size_t)m);
    sl = brisk_try_malloc(sizeof(int) * (size_t)m); su = brisk_try_malloc(sizeof(int) * (size_t)m); mmap = brisk_try_malloc(sizeof(int) * (size_t)m);
    if (!L || !U || !ll || !lu || !sl || !su || !mmap) goto out;
    for (int i = 0; i < m; i++) { L[i] = fin_(P->rl[i]) ? P->rl[i] : -QP_INF; U[i] = fin_(P->ru[i]) ? P->ru[i] : QP_INF; ll[i] = lu[i] = 1.0; sl[i] = su[i] = -1; mmap[i] = 0; }
    for (int i = 0; i < m; i++) {
        const int r = rep[i]; if (r < 0) continue;
        const double lm = lam[i]; double lt, ut;
        if (lm > 0) { lt = fin_(P->rl[i]) ? P->rl[i] / lm : -QP_INF; ut = fin_(P->ru[i]) ? P->ru[i] / lm : QP_INF; }
        else { lt = fin_(P->ru[i]) ? P->ru[i] / lm : -QP_INF; ut = fin_(P->rl[i]) ? P->rl[i] / lm : QP_INF; }
        if (lt > L[r]) { L[r] = lt; sl[r] = i; ll[r] = lm; }
        if (ut < U[r]) { U[r] = ut; su[r] = i; lu[r] = lm; }
    }
    /* a set is left as it is when its bounds do not meet, and when two of its rows or more are equations: equations that
     * are multiples of another are the dependent-row check's (qpipm.c, with its own choice of the row kept), whose
     * elimination earns its work budget from the dependent rows it finds; without QPLIB_8602's 5,621 duplicates it stopped
     * at its cap (3,229 of 22,595 found) and the solve kept 16,590 dependent rows, 4.1 -> 12.6 s (QP) */
    int nbad = 0;
    for (int i = 0; i < m; i++) if (P->rl[i] == P->ru[i] && fin_(P->rl[i])) { const int r = rep[i] >= 0 ? rep[i] : i; mmap[r]++; }
    for (int i = 0; i < m; i++) if (rep[i] < 0 && mmap[i] >= 2) { L[i] = 1; U[i] = 0; }      /* (marked as a set left) */
    for (int i = 0; i < m; i++) if (rep[i] >= 0 && L[rep[i]] > U[rep[i]]) { rep[i] = -1; npar--; nbad++; }     /* (bounds that do not meet: left as they are) */
    for (int i = 0; i < m; i++) if (rep[i] < 0 && (L[i] > U[i] || mmap[i] >= 2)) { L[i] = P->rl[i]; U[i] = P->ru[i]; sl[i] = su[i] = -1; ll[i] = lu[i] = 1.0; }
    if (npar == 0) goto out;
    int m3 = 0; for (int i = 0; i < m; i++) mmap[i] = rep[i] >= 0 ? -1 : m3++;
    Q = calloc(1, sizeof *Q);
    QpProb T; memset(&T, 0, sizeof T);
    T.n = n; T.m = m3; T.c0 = P->c0; T.maxim = P->maxim; memcpy(T.name, P->name, sizeof T.name);
    long nz3 = 0; for (long p = 0; p < nz; p++) nz3 += mmap[P->Ai[p]] >= 0;
    T.Ap = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); T.Ai = brisk_try_malloc(sizeof(int) * ((size_t)nz3 + 1)); T.Ax = brisk_try_malloc(sizeof(double) * ((size_t)nz3 + 1));
    T.c = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)); T.xl = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)); T.xu = brisk_try_malloc(sizeof(double) * ((size_t)n + 1));
    T.rl = brisk_try_malloc(sizeof(double) * ((size_t)m3 + 1)); T.ru = brisk_try_malloc(sizeof(double) * ((size_t)m3 + 1));
    const long hz = P->Hp ? P->Hp[n] : 0;
    if (P->Hp) { T.Hp = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); T.Hi = brisk_try_malloc(sizeof(int) * ((size_t)hz + 1)); T.Hx = brisk_try_malloc(sizeof(double) * ((size_t)hz + 1)); }
    if (Q) { Q->row0 = brisk_try_malloc(sizeof(int) * ((size_t)m3 + 1)); Q->srl = brisk_try_malloc(sizeof(int) * ((size_t)m3 + 1)); Q->sru = brisk_try_malloc(sizeof(int) * ((size_t)m3 + 1));
             Q->lml = brisk_try_malloc(sizeof(double) * ((size_t)m3 + 1)); Q->lmu = brisk_try_malloc(sizeof(double) * ((size_t)m3 + 1)); }
    if (!Q || !T.Ap || !T.Ai || !T.Ax || !T.c || !T.xl || !T.xu || !T.rl || !T.ru || (P->Hp && (!T.Hp || !T.Hi || !T.Hx)) || !Q->row0 || !Q->srl || !Q->sru || !Q->lml || !Q->lmu) {
        qp_prob_free(&T); qppar_free(Q); Q = NULL; goto out; }
    long t = 0;
    for (int j = 0; j < n; j++) { T.Ap[j] = (int)t; for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int a = mmap[P->Ai[p]]; if (a >= 0) { T.Ai[t] = a; T.Ax[t] = P->Ax[p]; t++; } } }
    T.Ap[n] = (int)t;
    if (P->Hp) { memcpy(T.Hp, P->Hp, sizeof(int) * ((size_t)n + 1)); memcpy(T.Hi, P->Hi, sizeof(int) * (size_t)hz); memcpy(T.Hx, P->Hx, sizeof(double) * (size_t)hz); }
    memcpy(T.c, P->c, sizeof(double) * (size_t)n); memcpy(T.xl, P->xl, sizeof(double) * (size_t)n); memcpy(T.xu, P->xu, sizeof(double) * (size_t)n);
    for (int i = 0; i < m; i++) { const int a = mmap[i]; if (a < 0) continue;
        T.rl[a] = sl[i] >= 0 ? L[i] : P->rl[i]; T.ru[a] = su[i] >= 0 ? U[i] : P->ru[i];
        Q->row0[a] = i; Q->srl[a] = sl[i] >= 0 ? sl[i] : i; Q->sru[a] = su[i] >= 0 ? su[i] : i; Q->lml[a] = ll[i]; Q->lmu[a] = lu[i]; }
    Q->m0 = m; Q->m = m3; Q->all = nbad == 0; *P3 = T; *nmerged = npar;
out:
    free(rp); free(rj); free(rv); free(slot); free(rep); free(hs); free(lam); free(L); free(U); free(ll); free(lu); free(sl); free(su); free(mmap);
    return Q;
}
/* the reduced problem's solution (x3, y3, z3) mapped to the problem's (x, y, z: the columns are the same) */
void qppar_postsolve(const QpPar *Q, int n, const double *x3, const double *y3, const double *z3, double *x, double *y, double *z) {
    memcpy(x, x3, sizeof(double) * (size_t)n); memcpy(z, z3, sizeof(double) * (size_t)n);
    for (int i = 0; i < Q->m0; i++) y[i] = 0;
    for (int a = 0; a < Q->m; a++) {
        const double v = y3[a];
        if (v > 0) y[Q->srl[a]] = v / Q->lml[a];
        else if (v < 0) y[Q->sru[a]] = v / Q->lmu[a];
    }
}

/* (29 November 2026, the QP developer; BRISK_QPFM=0: off) Columns of cost zero, without an entry of H, in exactly two
 * inequality rows of one side each, one row bounding the column from below and the other from above, eliminated by
 * combining their two rows: one step of Fourier-Motzkin elimination (the commercial solvers' aggregators do it; E. D.
 * Andersen and K. D. Andersen, Presolving in linear programming, Math. Programming 71 (1995) 221-245, list it among the
 * reductions of an LP). With each row written as a sum >= b (a row of the form <= with its signs turned), row 1
 * a1 x_j + d1'x >= b1 (a1 > 0) and row 2 -a2 x_j + d2'x >= b2 (a2 > 0) say L(x) = (b1 - d1'x) / a1 <= x_j <=
 * U(x) = (d2'x - b2) / a2. Some x_j within its bounds [l, u] exists exactly when L <= U, L <= u and l <= U, so the rows
 * d1'x / a1 + d2'x / a2 >= b1 / a1 + b2 / a2, d2'x / a2 >= b2 / a2 + l (l finite) and d1'x / a1 >= b1 / a1 - u (u
 * finite) replace the two, in the column's own units. A new row of one entry is a bound of its column (kept when tighter, with its source).
 * Taken only where A does not grow (the new rows' entries at most the two rows'), each row in at most one elimination,
 * so the eliminations are independent. BOYD2 (QP): 62,395 of its 93,263 columns, each between two rows of two entries
 * whose other entries are the QP's two dense columns: the new rows are bounds, and 62,395 rows on those two columns
 * parallel to one another (merged next, qppar_presolve): 93,263 x 186,531 -> 30,868 x 61,742, as Gurobi's presolve.
 * Postsolve: x_j = max(L, l) (at most U up to rounding); with lc, ll, lu the multipliers of the three new rows, the two
 * rows' (in the form >=) (lc + lu) / a1 and (lc + ll) / a2, and z_j = ll - lu. */
typedef struct { uint64_t h; int t; } QpFmHT_;
static int cmpht_(const void *x, const void *y) { const QpFmHT_ *a = x, *b = y; return a->h < b->h ? -1 : a->h > b->h ? 1 : a->t - b->t; }
typedef struct { int j, i1, i2; signed char s1, s2; double a1, a2, b1, b2; int nr[3], nc[3]; double nv[3]; size_t o1, o2, o3, o4; } QpFmE;
struct QpFm { int n0, m0, n, m, ne; int *cmap, *rmap, *srcL, *srcU; double *vL, *vU; QpFmE *E; int *ri; double *rv; };
typedef struct QpFm QpFm;
void qpfm_free(QpFm *F) { if (!F) return; free(F->cmap); free(F->rmap); free(F->srcL); free(F->srcU); free(F->vL); free(F->vU); free(F->E); free(F->ri); free(F->rv); free(F); }
QpFm *qpfm_presolve(const QpProb *P, QpProb *P4, int *nelim, int *nbnd) {
    *nelim = 0; *nbnd = 0;
    {   static int on = -1; if (on < 0) { const char *e = getenv("BRISK_QPFM"); on = !(e && e[0] == '0'); } if (!on) return NULL; }
    if (P->nqc > 0 || P->m <= 1 || P->n <= 1 || !P->Ap) return NULL;
    {   /* (an elimination takes two rows with one finite side each: with fewer, the rows' transpose below is not built;
         * the owner's MPC QPs have only equations, B010_R_mpc_mass_spring, QP: 0.4 ms of a solve of 9 ms) */
        int k = 0; for (int i = 0; i < P->m && k < 2; i++) k += fin_(P->rl[i]) != fin_(P->ru[i]);
        if (k < 2) return NULL; }
    const int n = P->n, m = P->m; const long nz = P->Ap[n];
    QpFm *F = NULL; char *hc = brisk_try_calloc((size_t)n + 1, 1), *used = brisk_try_calloc((size_t)m + 1, 1);
    int *rp = brisk_try_calloc((size_t)m + 2, sizeof(int)), *rj = brisk_try_malloc(sizeof(int) * ((size_t)nz + 1)); double *rv = brisk_try_malloc(sizeof(double) * ((size_t)nz + 1));
    double *wv = brisk_try_calloc((size_t)n + 1, sizeof(double)); int *wl = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); char *wm = brisk_try_calloc((size_t)n + 1, 1);
    QpFmE *E = NULL; int ne = 0, cap = 0; int *ei = NULL; double *ev = NULL; size_t ecap = 0, eo = 0;
    if (!hc || !used || !rp || !rj || !rv || !wv || !wl || !wm) goto out;
    if (P->Hp) for (int j = 0; j < n; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) { hc[j] = 1; hc[P->Hi[p]] = 1; }
    for (long p = 0; p < nz; p++) rp[P->Ai[p] + 2]++;
    for (int i = 0; i < m; i++) rp[i + 2] += rp[i + 1];
    for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int t = rp[P->Ai[p] + 1]++; rj[t] = j; rv[t] = P->Ax[p]; }
    for (int j = 0; j < n; j++) {
        if (hc[j] || P->c[j] != 0 || P->Ap[j + 1] - P->Ap[j] != 2 || !(P->xl[j] < P->xu[j])) continue;
        int ii[2]; signed char ss[2]; double aa[2], bb[2]; int ok = 1;
        for (int t = 0; t < 2; t++) {
            const int p = P->Ap[j] + t, i = P->Ai[p]; const int lo = fin_(P->rl[i]), hi = fin_(P->ru[i]);
            if (used[i] || lo == hi || P->Ax[p] == 0) { ok = 0; break; }
            ii[t] = i; ss[t] = lo ? 1 : -1; aa[t] = ss[t] * P->Ax[p]; bb[t] = lo ? P->rl[i] : -P->ru[i];
        }
        if (!ok || (aa[0] > 0) == (aa[1] > 0)) continue;
        const int k1 = aa[0] > 0 ? 0 : 1, k2 = 1 - k1;      /* (row 1 bounds x_j from below, row 2 from above) */
        const int i1 = ii[k1], i2 = ii[k2]; const double a1 = aa[k1], a2 = -aa[k2], b1 = bb[k1], b2 = bb[k2];
        const int len1 = rp[i1 + 1] - rp[i1], len2 = rp[i2 + 1] - rp[i2];
        /* the combined row d1 / a1 + d2 / a2 in the work vector (entries that cancel dropped) */
        int nl = 0; double mx = 0;
        for (int q = 0; q < 2; q++) { const int i = q ? i2 : i1; const double f = (q ? ss[k2] / a2 : ss[k1] / a1);
            for (int t = rp[i]; t < rp[i + 1]; t++) { const int k = rj[t]; if (k == j) continue; if (!wm[k]) { wm[k] = 1; wl[nl++] = k; wv[k] = 0; }
                wv[k] += f * rv[t]; mx = fmax(mx, fabs(f * rv[t])); } }
        int nc = 0; for (int t = 0; t < nl; t++) nc += fabs(wv[wl[t]]) > 1e-12 * mx;
        const double bc = b1 / a1 + b2 / a2;
        const int lfin = fin_(P->xl[j]), ufin = fin_(P->xu[j]);
        /* the rows that bound x_j's range (row 2's other entries for its lower bound, row 1's for its upper) must be bounds */
        const int many = (lfin && len2 - 1 >= 2) || (ufin && len1 - 1 >= 2);
        const int bad = nc == 0 && bc > 1e-9 * (1 + fabs(b1 / a1) + fabs(b2 / a2));      /* (an empty row that fails: infeasible, left to the method) */
        if (bad || many) { for (int t = 0; t < nl; t++) { wm[wl[t]] = 0; wv[wl[t]] = 0; } continue; }
        if (ne == cap) { cap = cap ? 2 * cap : 1024; QpFmE *E2 = brisk_try_realloc(E, sizeof(QpFmE) * (size_t)cap); if (!E2) goto out; E = E2; }
        const size_t need = eo + (size_t)len1 + (size_t)len2 + (size_t)nl;
        if (need > ecap) { size_t c2 = ecap ? ecap : 4096; while (c2 < need) c2 *= 2; int *i2_ = brisk_try_realloc(ei, sizeof(int) * c2); double *v2_ = brisk_try_realloc(ev, sizeof(double) * c2);
            if (i2_) ei = i2_;
            if (v2_) ev = v2_;
            if (!i2_ || !v2_) goto out;
            ecap = c2; }
        QpFmE *e = &E[ne++]; e->j = j; e->i1 = i1; e->i2 = i2; e->s1 = ss[k1]; e->s2 = ss[k2]; e->a1 = a1; e->a2 = a2; e->b1 = b1; e->b2 = b2;
        /* the two rows' other entries in the form >= (row 1 at o1, row 2 at o2, the combined row at o3 .. o4) */
        e->o1 = eo; for (int t = rp[i1]; t < rp[i1 + 1]; t++) if (rj[t] != j) { ei[eo] = rj[t]; ev[eo] = e->s1 * rv[t]; eo++; }
        e->o2 = eo; for (int t = rp[i2]; t < rp[i2 + 1]; t++) if (rj[t] != j) { ei[eo] = rj[t]; ev[eo] = e->s2 * rv[t]; eo++; }
        e->o3 = eo; for (int t = 0; t < nl; t++) { const int k = wl[t]; if (fabs(wv[k]) > 1e-12 * mx) { ei[eo] = k; ev[eo] = wv[k]; eo++; } wm[k] = 0; wv[k] = 0; }
        e->o4 = eo;
        used[i1] = used[i2] = 1;
    }
    /* The combined rows of several entries: an elimination is kept only where its combined row is parallel to another one's
     * (they are merged next, so the problem gets no new distinct row). Where two rows are traded for a new distinct row, the
     * problem shrinks but the method's path changes: QSC205 (QP), 51 such eliminations, 14 -> 28 iterations, a stall at the
     * new rows' degenerate faces (Gurobi's barrier takes 19 iterations on that reduced form against 36 on the problem as
     * read: the reduction is sound, the weakness is the interior-point method's; bench/qp_r7/NOTES.md section 25). BOYD2
     * (QP): 62,395 eliminations whose combined rows fall into few classes of parallel rows. */
    if (ne > 0) {
        QpFmHT_ *ht = brisk_try_malloc(sizeof *ht * (size_t)ne); char *keep = brisk_try_calloc((size_t)ne + 1, 1);
        if (!ht || !keep) { free(ht); free(keep); goto out; }
        int nh = 0;
        for (int t = 0; t < ne; t++) { const QpFmE *e = &E[t]; const size_t len = e->o4 - e->o3;
            if (len <= 1) { keep[t] = 1; continue; }
            /* the hash of the combined row's pattern and of its values over its first column's (rounded): parallel rows agree */
            size_t q0 = e->o3; for (size_t q = e->o3 + 1; q < e->o4; q++) if (ei[q] < ei[q0]) q0 = q;
            const double v0 = ev[q0]; uint64_t h = 1469598103934665603ULL ^ (uint64_t)len;
            for (size_t q = e->o3; q < e->o4; q++) h += ((uint64_t)ei[q] * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)llround(ev[q] / v0 * 1e9) * 0xC2B2AE3D27D4EB4FULL);
            ht[nh].h = h; ht[nh].t = t; nh++; }
        qsort(ht, (size_t)nh, sizeof *ht, cmpht_);
        for (int a = 0; a < nh;) { int b = a; while (b < nh && ht[b].h == ht[a].h) b++; if (b - a >= 2) for (int c = a; c < b; c++) keep[ht[c].t] = 1; a = b; }
        int w = 0;
        for (int t = 0; t < ne; t++) { if (keep[t]) E[w++] = E[t]; else used[E[t].i1] = used[E[t].i2] = 0; }
        ne = w; free(ht); free(keep);
    }
    if (ne == 0) goto out;
    F = calloc(1, sizeof *F);
    if (!F) goto out;
    F->n0 = n; F->m0 = m; F->ne = ne; F->E = E; E = NULL; F->ri = ei; F->rv = ev; ei = NULL; ev = NULL;
    F->cmap = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); F->rmap = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
    F->srcL = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); F->srcU = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); F->vL = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)); F->vU = brisk_try_malloc(sizeof(double) * ((size_t)n + 1));
    if (!F->cmap || !F->rmap || !F->srcL || !F->srcU || !F->vL || !F->vU) { qpfm_free(F); F = NULL; goto out; }
    for (int j = 0; j < n; j++) { F->cmap[j] = 0; F->srcL[j] = F->srcU[j] = -1; F->vL[j] = F->vU[j] = 1; }
    for (int t = 0; t < ne; t++) F->cmap[F->E[t].j] = -1;
    int n4 = 0; for (int j = 0; j < n; j++) if (F->cmap[j] == 0) F->cmap[j] = n4++; else F->cmap[j] = -1;
    int m4 = 0; for (int i = 0; i < m; i++) F->rmap[i] = used[i] ? -1 : m4++;
    double *xl = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)), *xu = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)); int *cnt = brisk_try_calloc((size_t)n + 1, sizeof(int));
    if (!xl || !xu || !cnt) { free(xl); free(xu); free(cnt); qpfm_free(F); F = NULL; goto out; }
    memcpy(xl, P->xl, sizeof(double) * (size_t)n); memcpy(xu, P->xu, sizeof(double) * (size_t)n);
    /* the new rows: of two entries or more a row of the reduced problem (after the kept rows, in this order), of one a bound */
    long nnew = 0; int nb = 0;
    for (int t = 0; t < ne; t++) { QpFmE *e = &F->E[t];
        for (int k = 0; k < 3; k++) {
            size_t lo_, hi_; double rhs, sc;
            if (k == 0) { lo_ = e->o3; hi_ = e->o4; rhs = e->b1 / e->a1 + e->b2 / e->a2; sc = 1; }
            else if (k == 1) { if (!fin_(P->xl[e->j])) { e->nr[k] = -1; continue; } lo_ = e->o2; hi_ = e->o3; sc = 1 / e->a2; rhs = e->b2 / e->a2 + P->xl[e->j]; }
            else { if (!fin_(P->xu[e->j])) { e->nr[k] = -1; continue; } lo_ = e->o1; hi_ = e->o2; sc = 1 / e->a1; rhs = e->b1 / e->a1 - P->xu[e->j]; }
            const size_t len = hi_ - lo_;
            if (len == 0) { e->nr[k] = -3; continue; }
            if (len == 1) {
                const int c = F->ri[lo_]; const double v = F->rv[lo_] * sc, bd = rhs / v; e->nr[k] = -2; e->nc[k] = c; e->nv[k] = v; nb++;
                if (v > 0 && bd > xl[c]) { xl[c] = bd; F->srcL[c] = 3 * t + k; F->vL[c] = v; }
                if (v < 0 && bd < xu[c]) { xu[c] = bd; F->srcU[c] = 3 * t + k; F->vU[c] = v; }
                continue;
            }
            e->nr[k] = m4 + (int)(nnew++);
            for (size_t q = lo_; q < hi_; q++) cnt[F->ri[q]]++;
        }
    }
    for (int j = 0; j < n; j++) if (F->cmap[j] >= 0 && xl[j] > xu[j] + 1e-9 * (1 + fabs(xu[j]))) { free(xl); free(xu); free(cnt); qpfm_free(F); F = NULL; goto out; }   /* (bounds that do not meet: left to the method) */
    QpProb T; memset(&T, 0, sizeof T);
    T.n = n4; T.m = m4 + (int)nnew; T.c0 = P->c0; T.maxim = P->maxim; memcpy(T.name, P->name, sizeof T.name);
    long nz4 = 0; for (int j = 0; j < n; j++) if (F->cmap[j] >= 0) { for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) nz4 += F->rmap[P->Ai[p]] >= 0; nz4 += cnt[j]; }
    T.Ap = brisk_try_malloc(sizeof(int) * ((size_t)n4 + 1)); T.Ai = brisk_try_malloc(sizeof(int) * ((size_t)nz4 + 1)); T.Ax = brisk_try_malloc(sizeof(double) * ((size_t)nz4 + 1));
    T.c = brisk_try_malloc(sizeof(double) * ((size_t)n4 + 1)); T.xl = brisk_try_malloc(sizeof(double) * ((size_t)n4 + 1)); T.xu = brisk_try_malloc(sizeof(double) * ((size_t)n4 + 1));
    T.rl = brisk_try_malloc(sizeof(double) * ((size_t)T.m + 1)); T.ru = brisk_try_malloc(sizeof(double) * ((size_t)T.m + 1));
    const long hz = P->Hp ? P->Hp[n] : 0;
    if (P->Hp) { T.Hp = brisk_try_malloc(sizeof(int) * ((size_t)n4 + 1)); T.Hi = brisk_try_malloc(sizeof(int) * ((size_t)hz + 1)); T.Hx = brisk_try_malloc(sizeof(double) * ((size_t)hz + 1)); }
    long *pos = brisk_try_malloc(sizeof(long) * ((size_t)n4 + 1));
    if (!T.Ap || !T.Ai || !T.Ax || !T.c || !T.xl || !T.xu || !T.rl || !T.ru || !pos || (P->Hp && (!T.Hp || !T.Hi || !T.Hx))) {
        qp_prob_free(&T); free(pos); free(xl); free(xu); free(cnt); qpfm_free(F); F = NULL; goto out; }
    long t4 = 0;
    for (int j = 0; j < n; j++) { const int a = F->cmap[j]; if (a < 0) continue;
        T.Ap[a] = (int)t4; for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int r = F->rmap[P->Ai[p]]; if (r >= 0) { T.Ai[t4] = r; T.Ax[t4] = P->Ax[p]; t4++; } }
        pos[a] = t4; t4 += cnt[j]; T.c[a] = P->c[j]; T.xl[a] = xl[j]; T.xu[a] = xu[j]; }
    T.Ap[n4] = (int)t4;
    for (int i = 0; i < m; i++) if (F->rmap[i] >= 0) { T.rl[F->rmap[i]] = P->rl[i]; T.ru[F->rmap[i]] = P->ru[i]; }
    for (int t = 0; t < ne; t++) { const QpFmE *e = &F->E[t];
        for (int k = 0; k < 3; k++) { if (e->nr[k] < 0) continue;
            size_t lo_, hi_; double rhs, sc;
            if (k == 0) { lo_ = e->o3; hi_ = e->o4; rhs = e->b1 / e->a1 + e->b2 / e->a2; sc = 1; }
            else if (k == 1) { lo_ = e->o2; hi_ = e->o3; sc = 1 / e->a2; rhs = e->b2 / e->a2 + P->xl[e->j]; }
            else { lo_ = e->o1; hi_ = e->o2; sc = 1 / e->a1; rhs = e->b1 / e->a1 - P->xu[e->j]; }
            const int r = e->nr[k]; T.rl[r] = rhs; T.ru[r] = QP_INF;
            for (size_t q = lo_; q < hi_; q++) { const int a = F->cmap[F->ri[q]]; T.Ai[pos[a]] = r; T.Ax[pos[a]] = F->rv[q] * sc; pos[a]++; }
        } }
    if (P->Hp) { long h = 0; for (int j = 0; j < n; j++) { const int a = F->cmap[j]; if (a < 0) continue; T.Hp[a] = (int)h;
            for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) { T.Hi[h] = F->cmap[P->Hi[p]]; T.Hx[h] = P->Hx[p]; h++; } }
        T.Hp[n4] = (int)h; }
    free(pos); free(xl); free(xu); free(cnt);
    F->n = n4; F->m = T.m; *P4 = T; *nelim = ne; *nbnd = nb;
out:
    free(hc); free(used); free(rp); free(rj); free(rv); free(wv); free(wl); free(wm); free(E); free(ei); free(ev);
    return F;
}
/* the reduced problem's solution (x4, y4, z4) mapped to the problem's (x, z: F->n0, y: F->m0) */
void qpfm_postsolve(const QpFm *F, const QpProb *P, const double *x4, const double *y4, const double *z4, double *x, double *y, double *z) {
    const int n = F->n0, m = F->m0, ne = F->ne;
    for (int j = 0; j < n; j++) { const int a = F->cmap[j]; x[j] = a >= 0 ? x4[a] : 0; z[j] = a >= 0 ? z4[a] : 0; }
    for (int i = 0; i < m; i++) y[i] = F->rmap[i] >= 0 ? y4[F->rmap[i]] : 0;
    double *lam = brisk_try_calloc(3 * (size_t)ne + 1, sizeof(double)); if (!lam) return;
    /* a bound taken from a new row: its multiplier is that row's (z = v lambda at a lower bound from v x >= b, v > 0; at an
     * upper bound, v < 0, z = v lambda < 0), and the column's own bound is then inactive */
    for (int j = 0; j < n; j++) {
        if (F->cmap[j] < 0) continue;
        if (F->srcL[j] >= 0 && z[j] > 0) { lam[F->srcL[j]] = z[j] / F->vL[j]; z[j] = 0; }
        else if (F->srcU[j] >= 0 && z[j] < 0) { lam[F->srcU[j]] = z[j] / F->vU[j]; z[j] = 0; }
    }
    for (int t = 0; t < ne; t++) { const QpFmE *e = &F->E[t];
        for (int k = 0; k < 3; k++) if (e->nr[k] >= 0) lam[3 * t + k] = y4[e->nr[k]];
        const double lc = lam[3 * t], ll = lam[3 * t + 1], lu = lam[3 * t + 2];
        y[e->i1] = e->s1 * (lc + lu) / e->a1; y[e->i2] = e->s2 * (lc + ll) / e->a2; z[e->j] = ll - lu;
        double s1 = 0, s2 = 0;
        for (size_t q = e->o1; q < e->o2; q++) s1 += F->rv[q] * x[F->ri[q]];
        for (size_t q = e->o2; q < e->o3; q++) s2 += F->rv[q] * x[F->ri[q]];
        const double L = (e->b1 - s1) / e->a1, U = (s2 - e->b2) / e->a2;
        double lo = fmax(L, P->xl[e->j]), hi = fmin(U, P->xu[e->j]);
        x[e->j] = lo <= hi ? lo : 0.5 * (lo + hi);
    }
    free(lam);
}

/* (29 November 2026, the QP developer) Forcing rows (Andersen and Andersen, "Presolving in linear programming", 1995): a row
 * whose smallest activity over the columns' bounds, L = sum_j a_ij (a_ij > 0 ? xl_j : xu_j), equals its upper bound can only
 * hold with every column at the bound that gives L; likewise the largest activity at the lower bound. The columns are
 * fixed there and the row leaves the problem; a row whose columns are then all fixed is empty, and leaves it when its
 * constant activity lies within its bounds. The passes repeat while they fix columns. The owner's QPs with 256 nearly
 * parallel rows A x <= 0 of positive entries over 0 <= x <= 1: the first row fixes x = 0, the others are left empty, and
 * nothing is left to solve (a solve of 4 interior-point iterations, 48 ms, against Gurobi's 2.6 ms).
 * Postsolve, the forcing rows in reverse: g_j = (H x + c)_j - sum of a_ij y_i over the rows already known (the reduced
 * problem's, the empty rows' y = 0, the forcing rows found after this one); a row at its upper bound takes
 * y = min(0, min_j g_j / a_ij) over the columns it fixed with xl_j < xu_j, so that each z_j = g_j - a_ij y has the sign of
 * its bound (z >= 0 at xl, <= 0 at xu); at its lower bound y = max(0, max_j g_j / a_ij); an equality row without the cap
 * at 0. A column a forcing row fixed is in no row found before it (that row would have fixed it), so one pass in reverse
 * gives every z. BRISK_QPFRC=0: off */
struct QpFrc {
    int n0, m0, n, m;
    int *col0, *row0;              /* the reduced problem's columns and rows, as original indices */
    double *xf;                    /* the fixed columns' values (original columns) */
    int *fby;                      /* the forcing row that fixed each original column, -1 none */
    int *ford, nf; signed char *fside;      /* the forcing rows in the order found; -1 at the upper bound, +1 at the lower */
    char *rk;                      /* each original row: 0 kept, 1 forcing, 2 empty */
};
typedef struct QpFrc QpFrc;
void qpfrc_free(QpFrc *F) { if (!F) return; free(F->col0); free(F->row0); free(F->xf); free(F->fby); free(F->ford); free(F->fside); free(F->rk); free(F); }
/* (29 November 2026) whether a row is forcing at the problem as given: one pass over the columns accumulating every row's
 * activity bounds, each column whose rows are consecutive (dense ones, the condensed MPC QPs) by a vector loop. The
 * transposed copy the presolve's passes need costs 10-20 ns an entry on a dense A (its rows' segments share a few cache
 * sets): built only when a row is forcing here. The screen's tolerance is ten times the presolve's, so that the order of
 * its sums loses nothing; a wrong answer costs only time (an unsorted column read as consecutive) */
static int qpfrc_screen(const QpProb *P) {
    const int n = P->n, m = P->m;
    double wst_[3 * 129]; int nst_[129];      /* (the small QPs' arrays on the stack: no allocation a solve) */
    double *w = m <= 128 ? wst_ : malloc(sizeof(double) * 3 * ((size_t)m + 1)); int *ni = m <= 128 ? nst_ : malloc(sizeof(int) * ((size_t)m + 1));
    if (!w || !ni) { if (m > 128) { free(w); free(ni); } return 1; }
    double *restrict lmin = w, *restrict umax = w + m + 1, *restrict sc = w + 2 * ((size_t)m + 1); int *restrict nb = ni;
    memset(w, 0, sizeof(double) * 3 * ((size_t)m + 1)); memset(ni, 0, sizeof(int) * ((size_t)m + 1));
    for (int j = 0; j < n; j++) {
        const int p0 = P->Ap[j], p1 = P->Ap[j + 1]; if (p1 <= p0) continue;
        const double xl = P->xl[j], xu = P->xu[j]; const int fl = fin_(xl), fu = fin_(xu);
        if (fl && fu) {      /* (one update of each sum an entry; a column of consecutive rows by a vector loop) */
            const int i0 = P->Ai[p0];
            if (P->Ai[p1 - 1] - i0 == p1 - 1 - p0) {
                const double *restrict a = P->Ax + p0; double *restrict l_ = lmin + i0, *restrict u_ = umax + i0, *restrict s_ = sc + i0; int *restrict b_ = nb + i0;
                for (int k = 0; k < p1 - p0; k++) { const double tl = a[k] * xl, tu = a[k] * xu; l_[k] += tl < tu ? tl : tu; u_[k] += tl < tu ? tu : tl; s_[k] += fabs(tl) + fabs(tu); b_[k] |= (a[k] != 0) << 2; }
            } else
                for (int p = p0; p < p1; p++) { const int i = P->Ai[p]; const double tl = P->Ax[p] * xl, tu = P->Ax[p] * xu; lmin[i] += tl < tu ? tl : tu; umax[i] += tl < tu ? tu : tl; sc[i] += fabs(tl) + fabs(tu); nb[i] |= (P->Ax[p] != 0) << 2; }
            continue;
        }
        if (!fl && !fu) { for (int p = p0; p < p1; p++) nb[P->Ai[p]] |= 3; continue; }      /* (a free column: no row of it is forcing) */
        for (int p = p0; p < p1; p++) {
            const int i = P->Ai[p]; const double a = P->Ax[p];
            if (a == 0) continue;
            nb[i] |= 4;
            const double lo = a > 0 ? xl : xu, hi = a > 0 ? xu : xl;
            if (fin_(lo)) { lmin[i] += a * lo; sc[i] += fabs(a * lo); } else nb[i] |= 1;
            if (fin_(hi)) { umax[i] += a * hi; sc[i] += fabs(a * hi); } else nb[i] |= 2;
        }
    }
    int any = 0;
    for (int i = 0; i < m; i++) {
        if ((nb[i] & 3) == 3 || !(nb[i] & 4)) continue;     /* (no nonzero entry: an empty row, which the presolve drops as
                                                             * empty, not as forcing: e.g. LIPMWALK10's first row) */
        const double rl = P->rl[i], ru = P->ru[i];
        any |= !(nb[i] & 1) && fin_(ru) && fabs(lmin[i] - ru) <= 1e-11 * (1 + fabs(ru) + sc[i]);
        any |= !(nb[i] & 2) && fin_(rl) && fabs(umax[i] - rl) <= 1e-11 * (1 + fabs(rl) + sc[i]);
    }
    if (m > 128) { free(w); free(ni); }
    return any;
}
QpFrc *qpfrc_presolve(const QpProb *P, QpProb *P5, int *nforce, int *nfix) {
    *nforce = 0; *nfix = 0;
    /* (BRISK_QPFRC=0 turns the forcing rows off) */
    static int on = -1; if (on < 0) { const char *e = getenv("BRISK_QPFRC"); on = e ? atoi(e) : 1; } if (!on) return NULL;
    if (P->nqc > 0 || P->m < 1 || P->n < 1 || !P->Ap) return NULL;
    if (!qpfrc_screen(P)) return NULL;
    const int n = P->n, m = P->m; const long nz = P->Ap[n];
    QpFrc *F = calloc(1, sizeof *F);
    int *rp = brisk_try_calloc((size_t)m + 2, sizeof(int)), *rj = brisk_try_malloc(sizeof(int) * ((size_t)nz + 1)); double *rv = brisk_try_malloc(sizeof(double) * ((size_t)nz + 1));
    char *fx = brisk_try_calloc((size_t)n + 1, 1);
    if (!F || !rp || !rj || !rv || !fx) goto fail;
    F->n0 = n; F->m0 = m;
    F->xf = brisk_try_calloc((size_t)n + 1, sizeof(double)); F->fby = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); F->rk = brisk_try_calloc((size_t)m + 1, 1);
    F->ford = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)); F->fside = brisk_try_malloc((size_t)m + 1);
    if (!F->xf || !F->fby || !F->rk || !F->ford || !F->fside) goto fail;
    for (int j = 0; j < n; j++) F->fby[j] = -1;
    for (long p = 0; p < nz; p++) rp[P->Ai[p] + 2]++;
    for (int i = 0; i < m; i++) rp[i + 2] += rp[i + 1];
    for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int t = rp[P->Ai[p] + 1]++; rj[t] = j; rv[t] = P->Ax[p]; }
    int nfx = 0;
    for (int pass = 0, chg = 1; chg && pass < 20; pass++) {
        chg = 0;
        for (int i = 0; i < m; i++) {
            if (F->rk[i]) continue;
            double lmin = 0, umax = 0, sc = 0, cst = 0; int linf = 0, uinf = 0, nfree = 0;
            for (int t = rp[i]; t < rp[i + 1]; t++) {
                const int j = rj[t]; const double a = rv[t];
                if (a == 0) continue;
                if (fx[j]) { cst += a * F->xf[j]; sc += fabs(a * F->xf[j]); continue; }
                nfree++;
                const double lo = a > 0 ? P->xl[j] : P->xu[j], hi = a > 0 ? P->xu[j] : P->xl[j];
                if (fin_(lo)) { lmin += a * lo; sc += fabs(a * lo); } else linf = 1;
                if (fin_(hi)) { umax += a * hi; sc += fabs(a * hi); } else uinf = 1;
            }
            const double rl = P->rl[i], ru = P->ru[i];
            if (nfree == 0) {      /* (empty: dropped when its constant activity is within its bounds; otherwise left to the method) */
                const double d = 1e-9 * (1 + sc + fmax(fin_(rl) ? fabs(rl) : 0, fin_(ru) ? fabs(ru) : 0));
                if ((!fin_(rl) || cst >= rl - d) && (!fin_(ru) || cst <= ru + d)) { F->rk[i] = 2; chg = 1; }
                continue;
            }
            int side = 0; const double L = cst + lmin, U = cst + umax;
            if (!linf && fin_(ru)) { const double d = 1e-12 * (1 + fabs(ru) + sc); if (L >= ru - d && L <= ru + d) side = -1; }
            if (!side && !uinf && fin_(rl)) { const double d = 1e-12 * (1 + fabs(rl) + sc); if (U <= rl + d && U >= rl - d) side = 1; }
            if (!side) continue;
            for (int t = rp[i]; t < rp[i + 1]; t++) {
                const int j = rj[t]; const double a = rv[t];
                if (a == 0 || fx[j]) continue;
                F->xf[j] = (side < 0) == (a > 0) ? P->xl[j] : P->xu[j]; fx[j] = 1; F->fby[j] = i; nfx++;
            }
            F->rk[i] = 1; F->ford[F->nf] = i; F->fside[F->nf] = (signed char)side; F->nf++; chg = 1;
        }
    }
    if (F->nf == 0) goto fail;
    /* the reduced problem: the columns not fixed, the rows kept, their bounds shifted by the fixed columns' activity */
    {
        int *cm = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)), *rmp = brisk_try_malloc(sizeof(int) * ((size_t)m + 1));
        if (!cm || !rmp) { free(cm); free(rmp); goto fail; }
        int n2 = 0, m2 = 0;
        for (int j = 0; j < n; j++) cm[j] = fx[j] ? -1 : n2++;
        for (int i = 0; i < m; i++) rmp[i] = F->rk[i] ? -1 : m2++;
        F->n = n2; F->m = m2;
        F->col0 = brisk_try_malloc(sizeof(int) * ((size_t)n2 + 1)); F->row0 = brisk_try_malloc(sizeof(int) * ((size_t)m2 + 1));
        memset(P5, 0, sizeof *P5);
        P5->n = n2; P5->m = m2; P5->maxim = P->maxim; memcpy(P5->name, P->name, sizeof P5->name);
        P5->Ap = brisk_try_calloc((size_t)n2 + 1, sizeof(int)); P5->c = brisk_try_calloc((size_t)n2 + 1, sizeof(double));
        P5->xl = brisk_try_malloc(sizeof(double) * ((size_t)n2 + 1)); P5->xu = brisk_try_malloc(sizeof(double) * ((size_t)n2 + 1));
        P5->rl = brisk_try_malloc(sizeof(double) * ((size_t)m2 + 1)); P5->ru = brisk_try_malloc(sizeof(double) * ((size_t)m2 + 1));
        long nz2 = 0; for (int j = 0; j < n; j++) if (!fx[j]) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) nz2 += rmp[P->Ai[p]] >= 0;
        P5->Ai = brisk_try_malloc(sizeof(int) * ((size_t)nz2 + 1)); P5->Ax = brisk_try_malloc(sizeof(double) * ((size_t)nz2 + 1));
        double *sh = calloc((size_t)m + 1, sizeof(double));
        int ok = F->col0 && F->row0 && P5->Ap && P5->c && P5->xl && P5->xu && P5->rl && P5->ru && P5->Ai && P5->Ax && sh;
        if (ok && P->Hp) {
            long hz = 0; for (int j = 0; j < n; j++) if (!fx[j]) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) hz += !fx[P->Hi[p]];
            P5->Hp = brisk_try_calloc((size_t)n2 + 1, sizeof(int)); P5->Hi = brisk_try_malloc(sizeof(int) * ((size_t)hz + 1)); P5->Hx = malloc(sizeof(double) * ((size_t)hz + 1));
            ok = P5->Hp && P5->Hi && P5->Hx;
        }
        if (ok) {
            double c0 = P->c0;
            for (int j = 0; j < n; j++) if (fx[j]) c0 += P->c[j] * F->xf[j];
            for (int j = 0; j < n; j++) if (!fx[j]) { const int k = cm[j]; F->col0[k] = j; P5->c[k] = P->c[j]; P5->xl[k] = P->xl[j]; P5->xu[k] = P->xu[j]; }
            if (P->Hp) {      /* (H's lower triangle: an entry (r, j), r >= j; the fixed parts into c and c0) */
                long q = 0;
                for (int j = 0; j < n; j++) {
                    if (!fx[j]) P5->Hp[cm[j]] = (int)q;
                    for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) {
                        const int r = P->Hi[p]; const double h = P->Hx[p];
                        if (!fx[j] && !fx[r]) { P5->Hi[q] = cm[r]; P5->Hx[q] = h; q++; }
                        else if (fx[j] && fx[r]) c0 += (r == j ? 0.5 : 1.0) * h * F->xf[j] * F->xf[r];
                        else if (fx[j]) P5->c[cm[r]] += h * F->xf[j];
                        else P5->c[cm[j]] += h * F->xf[r];
                    }
                    if (!fx[j]) P5->Hp[cm[j] + 1] = (int)q;
                }
            }
            P5->c0 = c0;
            for (int j = 0; j < n; j++) if (fx[j]) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) sh[P->Ai[p]] += P->Ax[p] * F->xf[j];
            for (int i = 0; i < m; i++) if (rmp[i] >= 0) { const int r = rmp[i]; F->row0[r] = i;
                P5->rl[r] = fin_(P->rl[i]) ? P->rl[i] - sh[i] : P->rl[i]; P5->ru[r] = fin_(P->ru[i]) ? P->ru[i] - sh[i] : P->ru[i]; }
            long q = 0;
            for (int j = 0; j < n; j++) if (!fx[j]) { for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (rmp[P->Ai[p]] >= 0) { P5->Ai[q] = rmp[P->Ai[p]]; P5->Ax[q] = P->Ax[p]; q++; } P5->Ap[cm[j] + 1] = (int)q; }
        }
        free(sh); free(cm); free(rmp);
        if (!ok) { qp_prob_free(P5); goto fail; }
    }
    *nforce = F->nf; *nfix = nfx;
    free(rp); free(rj); free(rv); free(fx);
    return F;
fail:
    free(rp); free(rj); free(rv); free(fx); qpfrc_free(F);
    return NULL;
}
void qpfrc_postsolve(const QpFrc *F, const QpProb *P, const double *x5, const double *y5, const double *z5, double *x, double *y, double *z) {
    const int n = P->n, m = P->m;
    for (int j = 0; j < n; j++) { x[j] = F->xf[j]; z[j] = 0; }
    for (int k = 0; k < F->n; k++) { x[F->col0[k]] = x5[k]; z[F->col0[k]] = z5[k]; }
    for (int i = 0; i < m; i++) y[i] = 0;
    for (int r = 0; r < F->m; r++) y[F->row0[r]] = y5[r];
    /* g = H x + c - A' y over the rows kept (the forcing rows' y still 0), on the fixed columns */
    double *g = brisk_try_calloc((size_t)n + 1, sizeof(double)), *af = brisk_try_malloc(sizeof(double) * ((size_t)n + 1));
    int *pos = brisk_try_malloc(sizeof(int) * ((size_t)m + 1)), *cs = brisk_try_calloc((size_t)F->nf + 2, sizeof(int)), *cl = brisk_try_malloc(sizeof(int) * ((size_t)n + 1));
    if (!g || !af || !pos || !cs || !cl) { free(g); free(af); free(pos); free(cs); free(cl); return; }
    for (int j = 0; j < n; j++) g[j] = P->c[j];
    if (P->Hp) for (int j = 0; j < n; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) {
        const int r = P->Hi[p]; const double h = P->Hx[p];
        g[r] += h * x[j]; if (r != j) g[j] += h * x[r];
    }
    for (int j = 0; j < n; j++) if (F->fby[j] >= 0) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) g[j] -= P->Ax[p] * y[P->Ai[p]];
    /* the forcing rows in reverse order, each over the columns it fixed (listed by a counting sort). A column the row at
     * position q fixed has its other entries only in rows kept (in g already), rows dropped empty (y = 0) and forcing
     * rows found after it (their y known here) */
    for (int i = 0; i < m; i++) pos[i] = -1;
    for (int q = 0; q < F->nf; q++) pos[F->ford[q]] = q;
    for (int j = 0; j < n; j++) if (F->fby[j] >= 0) cs[pos[F->fby[j]] + 1]++;
    for (int q = 0; q < F->nf; q++) cs[q + 1] += cs[q];
    { int *nx = brisk_try_malloc(sizeof(int) * ((size_t)F->nf + 1)); if (!nx) { free(g); free(af); free(pos); free(cs); free(cl); return; }
      for (int q = 0; q < F->nf; q++) nx[q] = cs[q];
      for (int j = 0; j < n; j++) if (F->fby[j] >= 0) cl[nx[pos[F->fby[j]]]++] = j;
      free(nx); }
    for (int q = F->nf - 1; q >= 0; q--) {
        const int i = F->ford[q], side = F->fside[q]; const int eqr = P->rl[i] == P->ru[i];
        double yi = side < 0 ? HUGE_VAL : -HUGE_VAL;
        for (int t = cs[q]; t < cs[q + 1]; t++) {
            const int j = cl[t]; double gj = g[j], a = 0;
            for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) {
                const int k = P->Ai[p];
                if (pos[k] > q) gj -= P->Ax[p] * y[k]; else if (k == i) a += P->Ax[p];
            }
            g[j] = gj; af[j] = a;
            if (!(P->xl[j] < P->xu[j]) || a == 0) continue;
            const double v = gj / a;
            if (side < 0) yi = fmin(yi, v); else yi = fmax(yi, v);
        }
        if (!isfinite(yi)) yi = 0;
        if (!eqr) yi = side < 0 ? fmin(yi, 0.0) : fmax(yi, 0.0);
        y[i] = yi;
        for (int t = cs[q]; t < cs[q + 1]; t++) { const int j = cl[t]; z[j] = g[j] - af[j] * yi; }
    }
    free(af); free(pos); free(cs); free(cl);
    free(g);
}
