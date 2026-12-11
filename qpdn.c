/* qpdn.c (the QP developer, 29 November 2026): the dual Newton method for strictly convex separable QPs with equality rows,
 *
 *     min 1/2 x'Hx + c'x   s.t.   Ax = b,  l <= x <= u,     H = diag(h), h > 0.
 *
 * Why. The dual function theta(y) = min over the box of 1/2 x'Hx + c'x - y'(Ax - b) separates by columns:
 * x_j(y) = clip((A'y - c)_j / h_j, l_j, u_j), and theta is concave, piecewise quadratic and once continuously
 * differentiable, with gradient b - A x(y). Its maximizer y gives the solution x(y); the multipliers of the bounds,
 * z = Hx + c - A'y, are exact by construction (zero on a column strictly inside its bounds, of the bound's sign on a
 * clipped one), so the only error left is the primal residual, which Newton's method drives to rounding. On a piece of
 * theta the Hessian is -A D A', D = diag(1/h_j) on the unclipped columns and 0 on the clipped ones: a Newton step solves
 * one symmetric positive (semi)definite system of the order of the rows, and once the clipped set is right the next step
 * is exact. Where the interior-point method takes 8-20 iterations, each with a factorization of the same pattern and many
 * passes over the vectors, this method often needs a few steps (a QP with one row and 100,000 variables: one step).
 * References: the dual Newton strategy of qpDUNES (J. V. Frasch, S. Sager, M. Diehl, A parallel quadratic programming
 * method for dynamic optimization problems, Math. Program. Comput. 7 (2015) 289-329); the semismooth Newton method as
 * an active-set method (M. Hintermueller, K. Ito, K. Kunisch, The primal-dual active set strategy as a semismooth Newton
 * method, SIAM J. Optim. 13 (2002) 865-888).
 *
 * How. The start is the dual solution of the problem without its bounds, y0 = (A H^-1 A')^-1 (b + A H^-1 c) (one
 * factorization with every column counted). Then Newton steps (A D A') dy = b - A x(y), each followed by the exact line
 * search on theta along dy: theta's derivative along dy, phi'(s) = dy'b - sum_j d_j x_j(y + s dy), d = A'dy, is
 * decreasing and piecewise linear, and its zero is found by Newton's method on phi' itself (its slope is -sum d_j^2 / h_j
 * over the columns unclipped at s), safeguarded by a bracket and the Illinois rule of regula falsi when a step leaves it.
 * A D A' is singular where the unclipped columns do not tie the rows together (a network whose clipped edges cut off
 * nodes: A D A' is the Laplacian of the unclipped edges; a transport problem, whose rows are always dependent). A shift
 * would give steps of order 1/shift along those directions and the line search would collapse to steps of 1e-13; so the
 * factorization drops every pivot below 1e-10 of its diagonal entry (its unknown is set to zero), and for each dropped
 * pivot k the direction v = e_k - (the solve of the kept pivots) applied to column k of A D A', along which theta has no
 * curvature from the unclipped columns, gets its own exact line search after the Newton step (theta is linear along v
 * until a clipped column becomes free). Up to 128 rows A D A' is formed dense and factored by a row-by-row Cholesky
 * factorization of this file (no allocation for an analysis); beyond, by the shared sparse Cholesky factorization
 * (sparsechol.c) on the pattern of A A', analysed once, its entries written through offsets found once.
 *
 * When. The caller (qp.c) tries it first on a QP of this form of at most 128 rows, under a budget: a fraction of the
 * smaller of the active-set method's set-up and the interior-point method's estimated work (the caller's choice of
 * method); when the budget cannot pay for the set-up and two steps the method is not started. It stops, and the
 * problem is solved by the usual choice (the work spent being lost), when the budget runs out; when two line searches
 * running give steps below 1e-6; when the best primal residual has not fallen tenfold within ten steps; or, from the
 * second step, when the solution lies near a vertex: more than an eighth of the rows (and more than two) without
 * curvature. A result is returned only when BRISK's own measures (qp_errors) meet the tolerance on the problem as given.
 *
 * One thread, a fixed order of the operations: the same bits whatever the thread count. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "qp.h"
#include "alloc.h"      /* (8 December 2026, ISSUES 978: the registry of a solve's allocations, in the library; the try variants of an allocation) */

typedef struct SChol SChol;
SChol  *schol_analyze_adj(int m, int *deg, int **nbr, size_t fillcap);
SChol  *schol_analyze_dense(int m, int inplace);
void    schol_free(SChol *S);
double *schol_values(SChol *S);
size_t  schol_offset(const SChol *S, size_t r, size_t c);
void    schol_zero(SChol *S);
void    schol_set_tinypiv(SChol *S, double t);
int     schol_factor(SChol *S, double shift);
void    schol_solve(const SChol *S, double *b, double *work);
double  schol_flops(const SChol *S);
size_t  schol_nnz(const SChol *S);
int     schol_set_amd(int mode);
void    schol_pivots(const SChol *S, double *d);

static double dn_clock(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double dn_lo(double v) { return v <= -QP_INF ? -INFINITY : v; }
static double dn_hi(double v) { return v >= QP_INF ? INFINITY : v; }

/* 1 when the QP has the method's form: no quadratic constraints, H diagonal with a positive diagonal, every row an equation
 * with a finite right-hand side, and consistent bounds */
int qp_dn_applies(const QpProb *P) {
    if (P->nqc || !P->Hp || P->n <= 0) return 0;
    for (int j = 0; j < P->n; j++) {
        if (P->Hp[j + 1] - P->Hp[j] != 1 || P->Hi[P->Hp[j]] != j || !(P->Hx[P->Hp[j]] > 0) || !(P->Hx[P->Hp[j]] < INFINITY)) return 0;
        if (!(P->xl[j] <= P->xu[j])) return 0;
    }
    for (int i = 0; i < P->m; i++) if (P->rl[i] != P->ru[i] || !(fabs(P->rl[i]) < QP_INF)) return 0;
    return 1;
}


/* (a system of up to 128 rows) the dense Cholesky factorization L L' = M, row by row (M and L by rows, their lower
 * triangles); a pivot that is not above tp times its diagonal entry is dropped (its column of L zero, piv[j] = 1e128, as
 * the shared factorization's tiny-pivot rule) */
static inline double dn_dot(const double *a, const double *b, int n) {     /* (four partial sums, a fixed order) */
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0; int k = 0;
    for (; k + 4 <= n; k += 4) { s0 += a[k] * b[k]; s1 += a[k + 1] * b[k + 1]; s2 += a[k + 2] * b[k + 2]; s3 += a[k + 3] * b[k + 3]; }
    for (; k < n; k++) s0 += a[k] * b[k];
    return (s0 + s1) + (s2 + s3);
}
static void dn_chol(int m, const double *M, double *L, double *piv, double tp) {
    for (int i = 0; i < m; i++) {
        double *Li = L + (size_t)i * m;
        for (int j = 0; j <= i; j++) {
            const double *Lj = L + (size_t)j * m; const double s = M[(size_t)i * m + j] - dn_dot(Li, Lj, j);
            if (j < i) Li[j] = piv[j] >= 1e100 ? 0.0 : s / Lj[j];
            else if (!(s > tp * M[(size_t)i * m + i]) || !(s > 0)) { Li[i] = 0; piv[i] = 1e128; }
            else { Li[i] = sqrt(s); piv[i] = s; }
        }
    }
}
/* (L L' x = b: the forward substitution by the rows' inner products, the backward one by the rows of L as updates) */
static void dn_csolve(int m, const double *L, const double *piv, double *b) {
    for (int i = 0; i < m; i++) { const double *Li = L + (size_t)i * m; const double s = b[i] - dn_dot(Li, b, i); b[i] = piv[i] >= 1e100 ? 0.0 : s / Li[i]; }
    for (int i = m - 1; i >= 0; i--) {
        const double *Li = L + (size_t)i * m; const double xi = piv[i] >= 1e100 ? 0.0 : b[i] / Li[i]; b[i] = xi;
        if (xi != 0) for (int k = 0; k < i; k++) b[k] -= Li[k] * xi;
    }
}

/* the exact line search: the zero s > 0 of phi'(s) = g0 - sum_k d_k clip((t_k + s d_k) / h_k, l_k, u_k), phi'(0) > 0.
 * phi' is continuous, decreasing and linear between the points where a column's (t + s d) / h crosses one of its bounds,
 * with slope -sum d_k^2 / h_k over the columns inside their bounds. Newton's method on phi' with a bracket: on the piece
 * that holds the zero one step lands on it; a step that leaves the bracket is replaced by the secant of its ends (the
 * Illinois rule), and where phi' is flat (every moving column at a bound) the step doubles (or halves into the bracket).
 * INFINITY when phi' stays positive (theta rises without bound along the direction) */
static double dn_eval(double s, double g0, int nd, const int *jd, const double *d, const double *t, const double *h, const double *l, const double *u, double *slope) {
    double f = g0, sl = 0;
    for (int k = 0; k < nd; k++) {
        const int j = jd[k]; const double v = (t[j] + s * d[j]) / h[j];
        if (v <= l[j]) f -= d[j] * l[j]; else if (v >= u[j]) f -= d[j] * u[j]; else { f -= d[j] * v; sl -= d[j] * d[j] / h[j]; }
    }
    *slope = sl; return f;
}
static double dn_lsearch(double g0, int nd, const int *jd, const double *d, const double *t, const double *h, const double *l, const double *u, double s, int *nev) {
    double a = 0, fa = 1, bb = INFINITY, fb = -1, sl; int side = 0;
    { double f0 = g0; for (int k = 0; k < nd; k++) { const int j = jd[k]; double v = t[j] / h[j]; v = v < l[j] ? l[j] : v > u[j] ? u[j] : v; f0 -= d[j] * v; } fa = f0; }
    const double ftol = 1e-14 * fabs(fa);
    for (int k = 0; k < 100; k++) {
        const double f = dn_eval(s, g0, nd, jd, d, t, h, l, u, &sl); (*nev)++;
        if (fabs(f) <= ftol) return s;
        if (f > 0) { a = s; fa = f; if (side == 1 && bb < INFINITY) fb *= 0.5; side = 1; } else { bb = s; fb = f; if (side == -1) fa *= 0.5; side = -1; }
        if (bb < INFINITY && bb - a <= 1e-15 * bb) return fabs(fa) < fabs(fb) ? a : bb;
        double sn = sl < 0 ? s - f / sl : (bb < INFINITY ? 0.5 * (a + bb) : 2 * s);
        if (!(sn > a) || !(sn < bb)) sn = bb < INFINITY ? (a * fb - bb * fa) / (fb - fa) : 2 * s;
        if (!(sn > a && sn < bb)) sn = bb < INFINITY ? 0.5 * (a + bb) : 2 * s;
        if (bb == INFINITY && s > 1e30) return INFINITY;
        s = sn;
    }
    return bb < INFINITY ? 0.5 * (a + bb) : a;
}

/* Returns QP_OPTIMAL with R filled (x, y, z, the measures; R->iter the Newton steps), or -1 when the method stopped (R left
 * empty). The work is counted in the units of the automatic choice's estimates (qp.c, as_small: about one multiply-add
 * each); the budget is frac times the interior-point method's estimated work by the same units, with the factor's real
 * size (*wipm_out; 0 when the method stopped before its analysis); frac <= 0: no budget. *wused: the work spent */
int qp_solve_dualnewton(const QpProb *P, const QpOpts *o, QpRes *R, double frac, double *wipm_out, double *wused) {
    const int n = P->n, m = P->m, nnz = P->Ap[n];
    const int *Ap = P->Ap, *Ai = P->Ai; const double *Ax = P->Ax;
    static int dbg = -1; if (dbg < 0) dbg = qp_getenv("BRISK_QPDNDBG") != NULL;
    static int start0 = -1; if (start0 < 0) { const char *e = qp_getenv("BRISK_QPDNSTART"); start0 = e ? atoi(e) : 1; }
    static double deadsh = -1; if (deadsh < 0) { const char *e = qp_getenv("BRISK_QPDNDEAD"); deadsh = e ? atof(e) : 0.0; }
    static int nullcap = -1; if (nullcap < 0) { const char *e = qp_getenv("BRISK_QPDNNULL"); nullcap = e ? atoi(e) : 64; }
    static double tpiv = -1, tsh = -1; if (tpiv < 0) { const char *e = qp_getenv("BRISK_QPDNTPIV"); tpiv = e ? atof(e) : 1e-10; e = qp_getenv("BRISK_QPDNSHIFT"); tsh = e ? atof(e) : 0.0; }
    *wused = 0; *wipm_out = 0;
    if (frac > 0 && m <= 128) {      /* (the budget known before any allocation: nothing is tried when it cannot pay for the
                                      * set-up and two steps) */
        double s2 = 0; for (int j = 0; j < n; j++) { const double c = P->Ap[j + 1] - P->Ap[j]; s2 += c * c; }
        const double F0 = (double)m * m * m / 6.0, sz = 2.0 * n + (double)m + nnz;
        const double wi0 = 20.0 * (s2 + F0 + 20.0 * nnz) + 1000.0 * sz, wa0 = 2.0 * (double)n * n * n + 2.0 * n * ((double)nnz + n + m);
        const double ws0 = s2 + F0 + 2.0 * m * m + 6.0 * nnz + 2.0 * m;
        if (frac * fmin(wi0, wa0) < 2.0 * s2 + 4.0 * nnz + 2.0 * ws0) return -1;
    }
    const double t0 = dn_clock();     /* (after the test above: a QP the method is not tried on pays only for that test) */
    memset(R, 0, sizeof *R);
    double *h = brisk_try_malloc(sizeof(double) * (n + 1)), *l = brisk_try_malloc(sizeof(double) * (n + 1)), *u = brisk_try_malloc(sizeof(double) * (n + 1));
    double *t = brisk_try_malloc(sizeof(double) * (n + 1)), *x = brisk_try_malloc(sizeof(double) * (n + 1)), *D = brisk_try_malloc(sizeof(double) * (n + 1));
    double *d = brisk_try_malloc(sizeof(double) * (n + 1)); int *jd = brisk_try_malloc(sizeof(int) * (n + 1));
    double *b = brisk_try_malloc(sizeof(double) * (m + 1)), *y = brisk_try_calloc((size_t)m + 1, sizeof(double)), *r = brisk_try_malloc(sizeof(double) * (m + 1));
    double *dy = brisk_try_malloc(sizeof(double) * (m + 1)), *wk = brisk_try_malloc(sizeof(double) * (2 * (size_t)m + 2)), *acc = brisk_try_calloc((size_t)m + 1, sizeof(double));
    double *full = brisk_try_calloc((size_t)m + 1, sizeof(double)), *dg = brisk_try_malloc(sizeof(double) * (m + 1));
    double *piv = brisk_try_malloc(sizeof(double) * (m + 1)), *v = brisk_try_malloc(sizeof(double) * (m + 1));
    int *rp = brisk_try_calloc((size_t)m + 2, sizeof(int)), *rj = brisk_try_malloc(sizeof(int) * ((size_t)nnz + 1)); double *rv = brisk_try_malloc(sizeof(double) * ((size_t)nnz + 1));
    int *deg = NULL, **nbr = NULL, *pool = NULL, *mk = NULL; size_t *off = NULL, *doff = NULL; SChol *S = NULL;
    double *Md = NULL, *Ld = NULL; const int own = m > 0 && m <= 128;      /* (own: the dense factorization of this file) */
    int st = -1, it = 0, nsmall = 0; double rel = INFINITY, work = 0, sc2 = 0;
    const char *why = "the budget ran out";
    if (!h || !l || !u || !t || !x || !D || !d || !jd || !b || !y || !r || !dy || !wk || !acc || !full || !dg || !piv || !v || !rp || !rj || !rv) { why = "memory"; goto out; }
    for (int j = 0; j < n; j++) { h[j] = P->Hx[P->Hp[j]]; l[j] = dn_lo(P->xl[j]); u[j] = dn_hi(P->xu[j]); }
    double bn = 0; for (int i = 0; i < m; i++) { b[i] = P->rl[i]; bn = fmax(bn, fabs(b[i])); }
    bn += 1.0;
    /* A by rows, the rows' full curvature sum_j a_ij^2 / h_j */
    for (int p = 0; p < nnz; p++) rp[Ai[p] + 1]++;
    for (int i = 0; i < m; i++) rp[i + 1] += rp[i];
    { int *f = brisk_try_malloc(sizeof(int) * (m + 1)); if (!f) { why = "memory"; goto out; }
      memcpy(f, rp, sizeof(int) * m);
      for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int q = f[Ai[p]]++; rj[q] = j; rv[q] = Ax[p]; full[Ai[p]] += Ax[p] * Ax[p] / h[j]; }
      free(f); }
    for (int j = 0; j < n; j++) { const double c = Ap[j + 1] - Ap[j]; sc2 += c * c; }
    if (own) { Md = brisk_try_malloc(sizeof(double) * (size_t)m * m); Ld = brisk_try_malloc(sizeof(double) * (size_t)m * m); if (!Md || !Ld) { why = "memory"; goto out; } }
    else if (m > 0) {
        /* the pattern of A A' (rows sharing a column), its analysis once, the offsets of its entries */
        if (sc2 > 2e9 || sc2 > 50.0 * nnz + 1e6 + 4.0 * (double)m * m) { why = "the rows' products too dense"; goto out; }
        deg = brisk_try_calloc((size_t)m + 1, sizeof(int)); mk = brisk_try_malloc(sizeof(int) * (m + 1)); nbr = brisk_try_malloc(sizeof(int *) * (m + 1));
        if (!deg || !mk || !nbr) { why = "memory"; goto out; }
        for (int i = 0; i < m; i++) mk[i] = -1;
        size_t tot = 0;
        for (int i = 0; i < m; i++) { mk[i] = i; for (int p = rp[i]; p < rp[i + 1]; p++) { const int j = rj[p]; for (int q = Ap[j]; q < Ap[j + 1]; q++) { const int k = Ai[q]; if (mk[k] != i) { mk[k] = i; deg[i]++; } } } tot += (size_t)deg[i]; }
        pool = brisk_try_malloc(sizeof(int) * (tot + 1)); off = brisk_try_malloc(sizeof(size_t) * (tot + 1)); doff = brisk_try_malloc(sizeof(size_t) * (m + 1));
        if (!pool || !off || !doff) { why = "memory"; goto out; }
        { size_t q0 = 0; for (int i = 0; i < m; i++) { nbr[i] = pool + q0; q0 += (size_t)deg[i]; deg[i] = 0; mk[i] = -1; } }
        for (int i = 0; i < m; i++) { mk[i] = i; for (int p = rp[i]; p < rp[i + 1]; p++) { const int j = rj[p]; for (int q = Ap[j]; q < Ap[j + 1]; q++) { const int k = Ai[q]; if (mk[k] != i) { mk[k] = i; nbr[i][deg[i]++] = k; } } } }
        const int dense = m <= 64 || (double)tot >= 0.25 * (double)m * m;
        if (dense) S = schol_analyze_dense(m, 0);
        else { const int oamd = schol_set_amd(2); S = schol_analyze_adj(m, deg, nbr, (size_t)(sqrt(2e10 * (double)m) + m)); schol_set_amd(oamd); }
        if (!S) { why = "the analysis failed"; goto out; }
        for (int i = 0; i < m; i++) {
            doff[i] = schol_offset(S, (size_t)i, (size_t)i);
            for (int c = 0; c < deg[i]; c++) off[nbr[i] - pool + c] = nbr[i][c] > i ? schol_offset(S, (size_t)nbr[i][c], (size_t)i) : (size_t)-1;
        }
        schol_set_tinypiv(S, tpiv);
    }
    const double F = S ? schol_flops(S) : own ? (double)m * m * m / 6.0 : 0, nl = S ? (double)schol_nnz(S) : own ? 0.5 * m * m : 0;
    const double size = n + (double)m + nnz + n;
    const double wipm = 20.0 * (sc2 + F + 20.0 * nnz) + 1000.0 * size;   /* (as_small's estimate with the factor's real work) */
    *wipm_out = wipm;
    /* (the usual choice's estimate: the active-set method's set-up where it is the smaller, as for the small QPs that the
     * choice gives to that method, else the interior-point method's) */
    const double was = 2.0 * (double)n * n * n + 2.0 * n * ((double)nnz + n + m);
    const double budget = frac > 0 ? frac * fmin(was, wipm) : 0;
    const double wstep = sc2 + F + 4.0 * nl + 6.0 * nnz + 2.0 * m;        /* (a step's forming, factorization, solve, products) */
    work = 2.0 * sc2 + 4.0 * nnz;                                           /* (the pattern and the analysis, about) */
    if (dbg) fprintf(stderr, "[dual Newton: n %d m %d nnz(A) %d, the factor's work %.3g, the forming's %.3g, a step's %.3g]\n", n, m, nnz, F, sc2, wstep);
    double sprev = 1, best = INFINITY; int itbest = 0;
    for (it = 0; ; it++) {
        /* x(y), its clipped set, the residual */
        for (int j = 0; j < n; j++) t[j] = -P->c[j];
        for (int i = 0; i < m; i++) if (y[i] != 0) { const double yi = y[i]; for (int p = rp[i]; p < rp[i + 1]; p++) t[rj[p]] += rv[p] * yi; }
        int nfree = 0;
        for (int j = 0; j < n; j++) { double v = t[j] / h[j]; if (v <= l[j]) { v = l[j]; D[j] = 0; } else if (v >= u[j]) { v = u[j]; D[j] = 0; } else { D[j] = 1.0 / h[j]; nfree++; } x[j] = v; }
        for (int i = 0; i < m; i++) r[i] = b[i];
        for (int j = 0; j < n; j++) if (x[j] != 0) { const double xj = x[j]; for (int p = Ap[j]; p < Ap[j + 1]; p++) r[Ai[p]] -= Ax[p] * xj; }
        double rn = 0; for (int i = 0; i < m; i++) rn = fmax(rn, fabs(r[i]));
        rel = rn / bn;
        if (dbg) fprintf(stderr, "[dual Newton: step %d residual %.2e free %d of %d, line search %.3g, work %.3g of %.3g]\n", it, rel, nfree, n, sprev, work, budget);
        if (!(rel < INFINITY)) { why = "a value not finite"; goto out; }
        if (rel <= 1e-9 || m == 0) {
            /* the measures on the problem as given */
            double *z = brisk_try_malloc(sizeof(double) * (n + 1));
            if (!z) { why = "memory"; goto out; }
            for (int j = 0; j < n; j++) z[j] = D[j] != 0 ? 0.0 : h[j] * x[j] - t[j];   /* (Hx + c - A'y; exact 0 where x_j = t_j / h_j) */
            double e1, e2, e3; qp_errors(P, x, y, z, &e1, &e2, &e3);
            const double tol = o->tol > 0 ? o->tol : 1e-8;
            if (e1 <= tol && e2 <= tol && e3 <= tol) {
                R->x = x; R->y = y; R->z = z; x = NULL; y = NULL;
                R->status = st = QP_OPTIMAL; R->iter = it; R->pres = e1; R->dres = e2; R->gap = e3; R->obj = qp_objective(P, R->x);
                goto out;
            }
            free(z);
            if (rel <= 1e-15 || m == 0) { why = "the measures missed the tolerance at the solution of the Newton steps"; goto out; }
            /* (else the steps go on: the tolerance's measures are relative to other norms than the residual's) */
        }
        if (budget > 0 && work + wstep > budget) goto out;
        /* (slow progress: the best residual not ten times smaller within ten steps; Newton's steps settle the clipped set
         * in a few, so this is a method that wanders among clipped sets, e.g. a transport problem whose solution is nearly
         * a vertex) */
        if (it >= 2) { if (rel < 0.1 * best || best == INFINITY) { best = rel; itbest = it; } else if (it - itbest >= 10) { why = "slow progress"; goto out; } }
        if (it >= 200) { why = "the step limit"; goto out; }
        /* the Newton system: A D A' + E (the first step with every column counted: the start y0) */
        const int first = it == 0 && start0;
        double mx = 0; for (int i = 0; i < m; i++) mx = fmax(mx, full[i]);
        double *V = own ? Md : (schol_zero(S), schol_values(S)); double sc2f = 0;
        for (int i = 0; i < m; i++) {
            double di = 0;
            for (int p = rp[i]; p < rp[i + 1]; p++) {
                const int j = rj[p]; const double Dj = first ? 1.0 / h[j] : D[j];
                if (Dj == 0) continue;
                const double w = rv[p] * Dj;
                for (int q = Ap[j]; q < Ap[j + 1]; q++) acc[Ai[q]] += w * Ax[q];
                sc2f += Ap[j + 1] - Ap[j];
            }
            di = acc[i]; acc[i] = 0;
            /* (a row whose columns are all clipped has no curvature: it is given its full curvature sum_j a_ij^2 / h_j, the
             * one it would have with all its columns unclipped, so that its step is the change of its multiplier that would
             * cancel its residual if they were; the exact line search then takes the step to theta's maximum along it) */
            const double dv = di + tsh * mx + (di <= 1e-12 * full[i] ? deadsh * full[i] : 0.0);
            dg[i] = di;
            if (own) { V[(size_t)i * m + i] = dv; for (int k = i + 1; k < m; k++) { V[(size_t)k * m + i] = acc[k]; acc[k] = 0; } for (int k = 0; k < i; k++) acc[k] = 0; }
            else {
                V[doff[i]] += dv;
                const size_t o0 = (size_t)(nbr[i] - pool);
                for (int c = 0; c < deg[i]; c++) { const int k = nbr[i][c]; if (off[o0 + c] != (size_t)-1) V[off[o0 + c]] += acc[k]; acc[k] = 0; }
            }
        }
        if (own) dn_chol(m, Md, Ld, piv, tpiv);
        else if (schol_factor(S, 0.0)) { why = "the factorization failed"; goto out; }
        if (first) for (int i = 0; i < m; i++) { double v = b[i]; for (int p = rp[i]; p < rp[i + 1]; p++) v += rv[p] * P->c[rj[p]] / h[rj[p]]; dy[i] = v; }
        else memcpy(dy, r, sizeof(double) * m);
        if (own) dn_csolve(m, Ld, piv, dy); else schol_solve(S, dy, wk);
        work += wstep - sc2 + sc2f;
        if (first) { memcpy(y, dy, sizeof(double) * m); sprev = 1; continue; }      /* (y0: the bound-free problem's dual solution) */
        /* d = A'dy, the exact line search */
        int nd = 0; double g0 = 0;
        for (int i = 0; i < m; i++) g0 += dy[i] * b[i];
        for (int j = 0; j < n; j++) { double v = 0; for (int p = Ap[j]; p < Ap[j + 1]; p++) v += Ax[p] * dy[Ai[p]]; d[j] = v; if (v != 0) jd[nd++] = j; }
        double fa = g0; for (int k = 0; k < nd; k++) fa -= d[jd[k]] * x[jd[k]];
        if (!(fa > 0)) { why = "no ascent direction"; goto out; }
        int nls = 0; const double s = dn_lsearch(g0, nd, jd, d, t, h, l, u, 1.0, &nls);
        if (!(s < INFINITY)) { why = "the dual rises without bound along the step (the rows may be inconsistent)"; goto out; }
        work += 3.0 * nls * nd;
        for (int i = 0; i < m; i++) y[i] += s * dy[i];
        sprev = s;
        /* (the directions where the Newton system was singular: rows whose unclipped columns do not tie them to the others,
         * e.g. a network's nodes cut off by clipped edges. On such a direction theta is linear until a clipped column
         * reaches its bound's end, so the Newton step has no size there and the factorization drops its pivot (the
         * tiny-pivot rule); each dropped pivot k gives the direction v = e_k - M_K^-1 M e_k (M_K: the system without the
         * dropped rows, as the factorization holds it), along which only clipped columns move, and the exact line search
         * along v takes theta to its maximum there) */
        if (nullcap > 0) {
            if (!own) schol_pivots(S, piv);
            int nk = 0;
            /* (from the second step on, more than an eighth of the rows without curvature: the solution's own unclipped
             * columns leave many rows without curvature, a solution near a vertex (a transport problem's), where each step
             * would search them all and the next step finds others; the usual choice is faster there) */
            if (it >= 2) { int nz_ = 0; for (int k = 0; k < m; k++) nz_ += piv[k] >= 1e100; if (nz_ > 2 && 8 * nz_ > m) { why = "a solution near a vertex (many rows without curvature)"; goto out; } }
            for (int k = 0; k < m && nk < nullcap; k++) {
                if (piv[k] < 1e100) continue;
                if (nk == 0) {     /* (the point after the Newton step) */
                    for (int k2 = 0; k2 < nd; k2++) { const int j = jd[k2]; t[j] += s * d[j]; double xv = t[j] / h[j]; x[j] = xv < l[j] ? l[j] : xv > u[j] ? u[j] : xv; }
                }
                nk++;
                memset(v, 0, sizeof(double) * m);
                double wv = 0;
                for (int p = rp[k]; p < rp[k + 1]; p++) { const int j = rj[p]; if (D[j] == 0) continue; const double w = rv[p] * D[j]; for (int q = Ap[j]; q < Ap[j + 1]; q++) v[Ai[q]] -= w * Ax[q]; wv += Ap[j + 1] - Ap[j]; }
                v[k] = 0;
                if (own) dn_csolve(m, Ld, piv, v); else schol_solve(S, v, wk);
                v[k] = 1.0;
                int nv = 0; double gv = 0;
                for (int i = 0; i < m; i++) gv += v[i] * b[i];
                for (int j = 0; j < n; j++) { if (D[j] != 0) continue; double a2 = 0; for (int p = Ap[j]; p < Ap[j + 1]; p++) a2 += Ax[p] * v[Ai[p]]; if (a2 != 0) { d[j] = a2; jd[nv++] = j; } }
                double f0 = gv; for (int k2 = 0; k2 < nv; k2++) f0 -= d[jd[k2]] * x[jd[k2]];
                work += wv + 4.0 * nl + 2.0 * nnz;
                if (f0 < 0) { gv = -gv; f0 = -f0; for (int i = 0; i < m; i++) v[i] = -v[i]; for (int k2 = 0; k2 < nv; k2++) d[jd[k2]] = -d[jd[k2]]; }
                if (!(f0 > 1e-14 * (fabs(gv) + 1e-300)) || nv == 0) continue;
                int nl2 = 0; const double sv = dn_lsearch(gv, nv, jd, d, t, h, l, u, 1.0, &nl2);
                if (!(sv < INFINITY)) continue;        /* (theta rises without bound along v: left to the steps that follow) */
                work += 3.0 * nl2 * nv;
                for (int i = 0; i < m; i++) y[i] += sv * v[i];
                for (int k2 = 0; k2 < nv; k2++) { const int j = jd[k2]; t[j] += sv * d[j]; double xv = t[j] / h[j]; x[j] = xv < l[j] ? l[j] : xv > u[j] ? u[j] : xv; }
            }
            if (dbg && nk) fprintf(stderr, "[dual Newton:   %d directions without curvature searched]\n", nk);
        }
        if (s < 1e-6) { if (++nsmall >= 2) { why = "the steps stalled"; goto out; } } else nsmall = 0;
    }
out:
    *wused = work;
    if (st != QP_OPTIMAL) {
        if (o->verbose || dbg) qp_printf("the dual Newton method stopped after %d steps (%s; primal residual %.1e): the usual choice solves the problem\n", it, why, rel);
        memset(R, 0, sizeof *R);
    } else R->time = dn_clock() - t0;
    if (S) schol_free(S);
    free(h); free(l); free(u); free(t); free(x); free(D); free(d); free(jd); free(b); free(y); free(r); free(dy); free(wk); free(acc);
    free(full); free(dg); free(piv); free(v); free(Md); free(Ld); free(rp); free(rj); free(rv); free(deg); free(nbr); free(pool); free(mk); free(off); free(doff);
    return st;
}
