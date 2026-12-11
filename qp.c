/* qp.c - the QP solver's common parts (the SOCP developer, 22 October 2026): options, results, the objective and the
 * errors on the problem as given, the choice of the method, and the solver object for warm starts (qp.h). */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE          /* sched_getaffinity, CPU_COUNT (cpus.h) */
#endif
#include "qp.h"
#include "qpstage.h"
#include <unistd.h>
#include <sys/resource.h>
#include "brisk.h"
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "qp_fminmax.h"
#include "blas_one.h"
#ifndef BLAS_PREFIX
#define BLAS_PREFIX
#endif
#define QP_CAT2(a, b) a##b
#define QP_CAT(a, b) QP_CAT2(a, b)
void QP_CAT(BLAS_PREFIX, dpotrf_)(const char *, const int *, double *, const int *, int *);
#ifdef _OPENMP
#include <omp.h>
#include "cpus.h"
#endif
static double qp_clock(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

void qp_default_opts(QpOpts *o) { o->tol = 1e-8; o->maxit = 0; o->verbose = 1; o->timelimit = 0; o->method = QP_METHOD_AUTO; o->threads = 0; o->modelpresolve = 1; }

void qp_prob_free(QpProb *P) {
    if (!P) return;
    free(P->Hp); free(P->Hi); free(P->Hx); free(P->Ap); free(P->Ai); free(P->Ax);
    free(P->c); free(P->rl); free(P->ru); free(P->xl); free(P->xu);
    if (P->rname) { for (int i = 0; i < P->m; i++) free(P->rname[i]); free(P->rname); }
    if (P->cname) { for (int j = 0; j < P->n; j++) free(P->cname[j]); free(P->cname); }
    free(P->qrow); free(P->qs); free(P->qi); free(P->qj); free(P->qv);
    memset(P, 0, sizeof(*P));
}
int (*qp_printf)(const char *fmt, ...) = printf;
void qp_res_free(QpRes *R) { if (!R) return; free(R->x); free(R->y); free(R->z); memset(R, 0, sizeof(*R)); }

const char *qp_status_name(int st) {
    switch (st) {
        case QP_OPTIMAL: return "OPTIMAL";
        case QP_PRIMAL_INFEASIBLE: return "PRIMAL INFEASIBLE";
        case QP_DUAL_INFEASIBLE: return "DUAL INFEASIBLE (unbounded)";
        case QP_MAXIT: return "ITERATION LIMIT";
        case QP_NUMERICAL: return "NUMERICAL DIFFICULTIES";
        case QP_TIME: return "TIME LIMIT";
        case QP_REDUCED: return "SOLVED TO REDUCED ACCURACY";
        case QP_INPUT: return "INPUT ERROR";
    }
    return "UNKNOWN";
}

/* y = H x with H given by its lower triangle */
void qp_hmul(const QpProb *P, const double *x, double *y) {
    for (int j = 0; j < P->n; j++) y[j] = 0;
    if (!P->Hp) return;
    for (int j = 0; j < P->n; j++)
        for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) {
            const int i = P->Hi[p]; const double v = P->Hx[p];
            y[i] += v * x[j];
            if (i != j) y[j] += v * x[i];
        }
}

double qp_objective(const QpProb *P, const double *x) {
    double *hx = malloc(sizeof(double) * ((size_t)P->n + 1));
    qp_hmul(P, x, hx);
    double f = P->c0;
    for (int j = 0; j < P->n; j++) f += x[j] * (0.5 * hx[j] + P->c[j]);
    free(hx);
    return P->maxim ? -f : f;
}

static int fin(double v) { return fabs(v) < QP_INF; }

/* (8 December 2026, ISSUES 978: the C library's QP results gave the objective as the dual objective) qp.h */
double qp_dual_value(const QpProb *P, const double *x, const double *y, const double *z) {
    const int n = P->n, m = P->m;
    double *hx = brisk_try_malloc(sizeof(double) * ((size_t)n + 1));
    if (!hx) return NAN;
    qp_hmul(P, x, hx);
    double d = P->c0;
    for (int j = 0; j < n; j++) d -= 0.5 * x[j] * hx[j];
    free(hx);
    for (int k = 0; k < P->nqc; k++) {          /* 1/2 y_k x'Q_k x (Q_k's lower triangle) */
        double xq = 0;
        for (int e = P->qs[k]; e < P->qs[k + 1]; e++) { const int a = P->qi[e], b = P->qj[e]; xq += (a == b ? 0.5 : 1.0) * P->qv[e] * x[a] * x[b]; }
        d += y[P->qrow[k]] * xq;
    }
    for (int i = 0; i < m; i++) {
        if (y[i] > 0) d += y[i] * (fin(P->rl[i]) ? P->rl[i] : fin(P->ru[i]) ? P->ru[i] : 0.0);
        else if (y[i] < 0) d += y[i] * (fin(P->ru[i]) ? P->ru[i] : fin(P->rl[i]) ? P->rl[i] : 0.0);
    }
    for (int j = 0; j < n; j++) {
        if (z[j] > 0) d += z[j] * (fin(P->xl[j]) ? P->xl[j] : fin(P->xu[j]) ? P->xu[j] : 0.0);
        else if (z[j] < 0) d += z[j] * (fin(P->xu[j]) ? P->xu[j] : fin(P->xl[j]) ? P->xl[j] : 0.0);
    }
    return d;
}

/* the errors of (x, y, z) on P (the internal minimization):
 *   primal: max over rows and bounds of the violation / (1 + |bound|)
 *   dual:   || H x + c - A'y - z ||_inf / (1 + ||c||_inf), with y, z of the right sign at the bounds they belong to
 *   gap:    |f - d| / (1 + |f|), f the primal objective, d the dual objective
 *           d = -1/2 x'Hx + sum_rows (y+ rl - y- ru) + sum_cols (z+ xl - z- xu) + c0 (an infinite bound's term: 0, and its
 *           multiplier is counted as a dual violation) */
int qp_errors_pabs(void) { static int pabs = -1; if (pabs < 0) { const char *e = qp_getenv("BRISK_QPPABS"); pabs = e ? atoi(e) : 0; } return pabs; }
static int qp_errdbg(void) { static int d = -1; if (d < 0) d = qp_getenv("BRISK_QPERRDBG") ? 1 + (qp_getenv("BRISK_QPERRDBG")[0] == '2') : 0; return d; }
/* (28 October 2026, the SOCP developer) the errors from the products: ax = A x (with the quadratic rows' parts), at the sums
 * |a_ij x_j| of a row (needed only at a violated row; NULL with BRISK_QPPABS=1), nt the rows' numbers of terms (NULL unless
 * BRISK_QPPABS=0), r = H x (overwritten), aty = A'y (with y_k Q_k x), dq; fobj (if not NULL) the objective f of the internal
 * minimization. The active-set method passes its own products (dense ones by dgemv): one definition of the measure */
void qp_errors_core(const QpProb *P, const double *x, const double *y, const double *z, const double *ax, const double *at,
                    const int *nt, double *r, const double *aty, double dq, double *epri, double *edual, double *egap, double *fobj) {
    const int n = P->n, m = P->m;
    double ep = 0;
    const double uu = 1.1102230246251565e-16;      /* (the unit roundoff of double precision, 2^-53) */
    for (int i = 0; i < m; i++) {
        if (nt) {          /* (the violation beyond the rounding floor of the row's sum, against 1 + |b|; the floor, a division,
                              made only at a violated row: 9 December 2026, the same bits) */
            const int lo = fin(P->rl[i]) && ax[i] < P->rl[i], hi = fin(P->ru[i]) && ax[i] > P->ru[i];
            if (lo || hi) {
                const double ku = (nt[i] + 1) * uu, fl = (ku < 1 ? ku / (1 - ku) : 1.0) * at[i];
                if (lo) ep = fmax(ep, fmax(0.0, P->rl[i] - ax[i] - fl) / (1 + fabs(P->rl[i])));
                if (hi) ep = fmax(ep, fmax(0.0, ax[i] - P->ru[i] - fl) / (1 + fabs(P->ru[i])));
            }
            continue;
        }
        const double ts = at ? at[i] : 0;
        if (fin(P->rl[i]) && ax[i] < P->rl[i]) ep = fmax(ep, (P->rl[i] - ax[i]) / (1 + fmax(fabs(P->rl[i]), ts)));
        if (fin(P->ru[i]) && ax[i] > P->ru[i]) ep = fmax(ep, (ax[i] - P->ru[i]) / (1 + fmax(fabs(P->ru[i]), ts)));
    }
    if (qp_errdbg()) { double er = 0, eb = 0; int ir = -1, jb = -1;
        for (int i = 0; i < m; i++) { const double ts = at ? at[i] : 0; double v = 0;
            if (fin(P->rl[i]) && ax[i] < P->rl[i]) v = (P->rl[i] - ax[i]) / (1 + fmax(fabs(P->rl[i]), ts));
            if (fin(P->ru[i]) && ax[i] > P->ru[i]) v = (ax[i] - P->ru[i]) / (1 + fmax(fabs(P->ru[i]), ts));
            if (v > er) { er = v; ir = i; } }
        for (int j = 0; j < n; j++) { double v = 0;
            if (fin(P->xl[j]) && x[j] < P->xl[j]) v = (P->xl[j] - x[j]) / (1 + fabs(P->xl[j]));
            if (fin(P->xu[j]) && x[j] > P->xu[j]) v = (x[j] - P->xu[j]) / (1 + fabs(P->xu[j]));
            if (v > eb) { eb = v; jb = j; } }
        if (ir >= 0 && qp_errdbg() == 2) for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ai[p] == ir) fprintf(stderr, "        [column %d: a %g, x %.6e, bounds %.3e %.3e]\n", j, P->Ax[p], x[j], P->xl[j], P->xu[j]);
        fprintf(stderr, "     [primal: row %d %.1e (activity %.6e, bounds %.6e %.6e, terms %.3e); column %d %.1e (x %.9e, bounds %.9e %.9e)]\n", ir, er, ir >= 0 ? ax[ir] : 0, ir >= 0 ? P->rl[ir] : 0, ir >= 0 ? P->ru[ir] : 0, ir >= 0 && at ? at[ir] : 0, jb, eb, jb >= 0 ? x[jb] : 0, jb >= 0 ? P->xl[jb] : 0, jb >= 0 ? P->xu[jb] : 0); }
    double xhx = 0, cn = 0;
    for (int j = 0; j < n; j++) {
        if (fin(P->xl[j]) && x[j] < P->xl[j]) ep = fmax(ep, (P->xl[j] - x[j]) / (1 + fabs(P->xl[j])));
        if (fin(P->xu[j]) && x[j] > P->xu[j]) ep = fmax(ep, (x[j] - P->xu[j]) / (1 + fabs(P->xu[j])));
        xhx += x[j] * r[j]; cn = fmax(cn, fabs(P->c[j]));
    }
    /* the dual residual relative to the size of its terms, |Hx + c - A'y - z| / (1 + max(|Hx|, |c|, |A'y|, |z|)), the
     * definition of MOSEK, Gurobi, OSQP and PIQP: where the optimal multipliers are unbounded (a variable forced to its
     * bound by the constraints) the iterates' multipliers grow, 1e9 on QSCFXM2, and their rounding alone is 1e-7.
     * (28 November 2026) The passes over the columns in one and those over the rows in one: each sum takes its terms in
     * the same order as before and the maxima do not depend on the order, so the same bits (9 passes -> 2) */
    double tn = cn, dsum = P->c0 - 0.5 * xhx + dq, dviol = 0, ed = 0, f = P->c0 + 0.5 * xhx; int jed = -1, bad = 0;
    for (int j = 0; j < n; j++) {
        const double r0 = r[j], zj = z[j], a = aty[j];
        tn = fmax(tn, fabs(r0)); tn = fmax(tn, fabs(zj));
        double rj = r0 + P->c[j]; rj -= a; tn = fmax(tn, fabs(a)); rj -= zj; r[j] = rj;
        if (zj > 0) { if (fin(P->xl[j])) dsum += zj * P->xl[j]; else dviol = fmax(dviol, zj); }
        if (zj < 0) { if (fin(P->xu[j])) dsum += zj * P->xu[j]; else dviol = fmax(dviol, -zj); }
        if (fabs(rj) > ed) { ed = fabs(rj); jed = j; }
        f += P->c[j] * x[j];
        bad |= !isfinite(x[j]) || !isfinite(zj) || !isfinite(rj);
    }
    for (int i = 0; i < m; i++) {
        if (y[i] > 0) { if (fin(P->rl[i])) dsum += y[i] * P->rl[i]; else dviol = fmax(dviol, y[i]); }
        if (y[i] < 0) { if (fin(P->ru[i])) dsum += y[i] * P->ru[i]; else dviol = fmax(dviol, -y[i]); }
        bad |= !isfinite(y[i]) || !isfinite(ax[i]);
    }
    if (qp_errdbg() && jed >= 0) qp_printf("     [errors] the largest dual residual %.3e at column %d (z %.3e)\n", ed, jed, z[jed]);
    ed = fmax(ed, dviol) / (1 + tn);
    *epri = ep; *edual = ed; *egap = fabs(f - dsum) / (1 + fabs(f));
    if (fobj) *fobj = f;
    /* (1 November 2026, the SOCP developer; the owner's QP benchmark, audit A1) a point or a product that is not finite has
     * infinite errors here, in the one definition every method uses: the maxima above take fmax, which drops a NaN, and
     * the active-set method, which calls this core with its own products, returned OPTIMAL with a NaN x for a NaN cost */
    {   bad = bad || !isfinite(f) || !isfinite(dsum) || isnan(ep) || isnan(ed);
        if (bad) { *epri = *edual = *egap = INFINITY; } }
    if (qp_errdbg()) {
        double zb = 0, yb = 0, zfree = 0;
        for (int j = 0; j < n; j++) { if (z[j] > 0 && fin(P->xl[j])) zb += z[j] * P->xl[j]; if (z[j] < 0 && fin(P->xu[j])) zb += z[j] * P->xu[j]; if (fin(P->xl[j]) && fin(P->xu[j]) && P->xl[j] == P->xu[j]) zfree += z[j] * P->xl[j]; }
        for (int i = 0; i < m; i++) { if (y[i] > 0 && fin(P->rl[i])) yb += y[i] * P->rl[i]; if (y[i] < 0 && fin(P->ru[i])) yb += y[i] * P->ru[i]; }
        qp_printf("     [errors] f %.10e d %.10e: c0 %.4e, -1/2 x'Hx %.10e, bounds %.10e (fixed %.4e), rows %.10e\n", f, dsum, P->c0, -0.5 * xhx, zb, zfree, yb);
    }
}
void qp_errors(const QpProb *P, const double *x, const double *y, const double *z, double *epri, double *edual, double *egap) {
    const int n = P->n, m = P->m;
    /* (22 October 2026) a point with a non-finite entry has infinite errors: the maxima below take fmax, which drops a
     * NaN, and a NaN step of the QCQP polishing (QPLIB_2456) read as errors 0, 0, NaN and was returned as OPTIMAL */
    {   int bad = 0;
        for (int j = 0; j < n && !bad; j++) bad = !isfinite(x[j]) || !isfinite(z[j]);
        for (int i = 0; i < m && !bad; i++) bad = !isfinite(y[i]);
        if (bad) { *epri = *edual = *egap = INFINITY; return; } }
    double *ax = calloc((size_t)m + 1, sizeof(double)), *r = malloc(sizeof(double) * ((size_t)n + 1));
    /* (24 October 2026, the SOCP developer) a row's violation against 1 + |b|, as the measure is defined, less what the
     * rounding of the row's own sum can produce: a computed sum of k terms is wrong by at most gamma_k sum |terms|,
     * gamma_k = k u / (1 - k u) (u the unit roundoff; Higham, Accuracy and Stability of Numerical Algorithms, 3.1). So
     * max(0, |a'x - b| - gamma_k sum |a_j x_j|) / (1 + |b|). QPLIB_9002 (QP: a network, right-hand sides 0, flows up to 8e9)
     * cannot get below 1e-6 against 1 + |b| alone (137 iterations, numerical difficulties); the measure of 23 October,
     * |a'x - b| / (1 + max(|b|, sum |a_j x_j|)), let QSCFXM3 (QP) stop with violations of 4.5e-6 against 1 + |b| (two
     * iterations early). BRISK_QPPABS=1: against 1 + |b| alone; 2: the measure of 23 October */
    const int pabs = qp_errors_pabs();
    double *at = pabs == 1 ? NULL : calloc((size_t)m + 1, sizeof(double));
    int *nt = pabs == 0 ? calloc((size_t)m + 1, sizeof(int)) : NULL;      /* (the rows' numbers of terms) */
    for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { ax[P->Ai[p]] += P->Ax[p] * x[j]; if (at) at[P->Ai[p]] += fabs(P->Ax[p] * x[j]); if (nt) nt[P->Ai[p]]++; }
    /* the quadratic constraints' parts: 1/2 x'Q_k x in the row's activity, y_k Q_k x in the gradient of y'(row) */
    double *qx = P->nqc ? calloc((size_t)n + 1, sizeof(double)) : NULL, dq = 0;   /* dq: 1/2 sum_k y_k x'Q_k x, in the dual value */
    for (int k = 0; k < P->nqc; k++) {
        const int i = P->qrow[k]; double xq = 0;
        for (int e = P->qs[k]; e < P->qs[k + 1]; e++) {
            const int a = P->qi[e], b = P->qj[e]; const double v = P->qv[e];
            xq += (a == b ? 0.5 : 1.0) * v * x[a] * x[b];
            if (at) at[i] += fabs((a == b ? 0.5 : 1.0) * v * x[a] * x[b]);
            if (nt) nt[i]++;
            qx[a] += y[i] * v * x[b]; if (a != b) qx[b] += y[i] * v * x[a];
        }
        ax[i] += xq; dq += y[i] * xq;
    }
    qp_hmul(P, x, r);
    double *aty = malloc(sizeof(double) * ((size_t)n + 1));
    for (int j = 0; j < n; j++) { double a = qx ? qx[j] : 0; for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) a += P->Ax[p] * y[P->Ai[p]]; aty[j] = a; }
    qp_errors_core(P, x, y, z, ax, at, nt, r, aty, dq, epri, edual, egap, NULL);
    free(ax); free(at); free(nt); free(r); free(qx); free(aty);
}

/* (9 December 2026, the QP developer) qp_errors and qp_objective in one call for a QP without quadratic rows, from H x given
 * (hx, as qp_hmul makes it) and the caller's work (w: 2 n + 2 m + 2 doubles, iw: m + 1 ints): the same sums in the same order,
 * so the same bits, without the two products with H and the eight allocations of the two calls (a warm re-solve of a
 * sparse MPC QP through the elimination of its equality rows: a third of its time in them). With A by rows (Rp, Ri, Rx: each
 * row's entries in the order of the columns, as a pass over A's columns meets them), A x by rows (each sum's terms in the
 * same order), the rows' numbers of terms from Rp, and the sums |a_ij x_j| only at the violated rows (the only ones the
 * measure reads); a point that is not finite is found by the core (its errors infinite, as qp_errors gives them) */
void qp_errors_hx(const QpProb *P, const double *x, const double *y, const double *z, const double *hx, const int *Rp, const int *Ri,
                  const double *Rx, double *w, int *iw, double *epri, double *edual, double *egap, double *obj) {
    const int n = P->n, m = P->m;
    if (P->nqc) { qp_errors(P, x, y, z, epri, edual, egap); *obj = qp_objective(P, x); return; }
    {   double f = P->c0;
        for (int j = 0; j < n; j++) f += x[j] * (0.5 * hx[j] + P->c[j]);
        *obj = P->maxim ? -f : f; }
    const int pabs = qp_errors_pabs();
    double *ax = w, *at = pabs == 1 ? NULL : ax + m, *r = ax + 2 * (size_t)m, *aty = r + n;
    int *nt = pabs == 0 ? iw : NULL;
    if (Rp) {
        for (int i = 0; i < m; i++) {
            double sum = 0; for (int p = Rp[i]; p < Rp[i + 1]; p++) sum += Rx[p] * x[Ri[p]];
            ax[i] = sum;
            if (nt) nt[i] = Rp[i + 1] - Rp[i];
            if (at) { double t = 0;
                if ((fin(P->rl[i]) && sum < P->rl[i]) || (fin(P->ru[i]) && sum > P->ru[i])) for (int p = Rp[i]; p < Rp[i + 1]; p++) t += fabs(Rx[p] * x[Ri[p]]);
                at[i] = t; }
        }
    } else {
        {   int bad = 0;
            for (int j = 0; j < n && !bad; j++) bad = !isfinite(x[j]) || !isfinite(z[j]);
            for (int i = 0; i < m && !bad; i++) bad = !isfinite(y[i]);
            if (bad) { *epri = *edual = *egap = INFINITY; return; } }
        memset(ax, 0, sizeof(double) * (size_t)m); if (at) memset(at, 0, sizeof(double) * (size_t)m); if (nt) memset(nt, 0, sizeof(int) * (size_t)m);
        /* (10 December 2026) A x, the rows' sums and A'y in one pass over A's columns: the same sums in the same order (a row's
         * terms in the order of the columns, as by rows), A read once (the route of a QP in MPC form through the MPC model:
         * 1.0 -> 0.6 ms of a 6 ms step on the owner's vehicle QP of 6,400 variables and 312,000 entries) */
        for (int j = 0; j < n; j++) { const double xj = x[j]; double a = 0;
            for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int i = P->Ai[p]; const double v = P->Ax[p];
                ax[i] += v * xj; if (at) at[i] += fabs(v * xj); if (nt) nt[i]++; a += v * y[i]; }
            aty[j] = a; }
    }
    memcpy(r, hx, sizeof(double) * (size_t)n);
    if (Rp) for (int j = 0; j < n; j++) { double a = 0; for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) a += P->Ax[p] * y[P->Ai[p]]; aty[j] = a; }
    qp_errors_core(P, x, y, z, ax, at, nt, r, aty, 0, epri, edual, egap, NULL);
}

/* (23 October 2026) the doubleton equations substituted out first (qpdbl.c), the reduced QP solved by the interior-point
 * method and its solution mapped back; the errors and the objective are those of the problem as given. When the reduced
 * solve is not optimal, or the errors of the mapped point miss the tolerance, the problem as given is solved instead
 * (certificates of infeasibility come from it). BRISK_QPNODBL=1: off */
typedef struct QpDbl QpDbl;
QpDbl *qpdbl_presolve(const QpProb *P, QpProb *P2, int *nelim);
void qp_ipm_own(int on);
int qp_ipm_memo_scan_skip(const QpProb *P, uint64_t *key, int mode); void qp_ipm_memo_scan_done(uint64_t key, int none); int qp_ipm_own_ok(const QpProb *P);
void qpdbl_postsolve(const QpDbl *D, const QpProb *P, const double *x2, const double *y2, const double *z2, double *x, double *y, double *z);
void qpdbl_free(QpDbl *D);
/* (1 November 2026, the owner's QP benchmark, audit A14) also the persistent model's interior-point route (qpas.c), which
 * had called qp_solve_ipm directly and so solved a problem with doubleton rows differently from the one-shot call; the
 * time is the whole call's (it was the reduced problem's solve alone) */
typedef struct QpPar QpPar;
QpPar *qppar_presolve(const QpProb *P, QpProb *P3, int *nmerged, int memo);
void qppar_postsolve(const QpPar *Q, int n, const double *x3, const double *y3, const double *z3, double *x, double *y, double *z);
void qppar_free(QpPar *Q);
int qppar_all(const QpPar *Q);
/* (29 November 2026) then the columns of cost zero between two inequality rows eliminated (qpdbl.c, qpfm_presolve), and
 * the parallel rows merged (qppar_presolve) on the problem the substitutions left */
typedef struct QpFm QpFm;
QpFm *qpfm_presolve(const QpProb *P, QpProb *P4, int *nelim, int *nbnd);
void qpfm_postsolve(const QpFm *F, const QpProb *P, const double *x4, const double *y4, const double *z4, double *x, double *y, double *z);
void qpfm_free(QpFm *F);
int qp_solve_ipm_dbl(const QpProb *P, const QpOpts *o, QpRes *R) {
    const double t0d = qp_clock();
    static int off0 = -1; if (off0 < 0) { const char *e = qp_getenv("BRISK_QPNODBL"); off0 = e && atoi(e) == 1; }
    uint64_t skey = 0; const int off = off0 || qp_ipm_memo_scan_skip(P, &skey, o->modelpresolve);
    const double tdb_ = qp_clock();
    QpProb P2; int ne = 0; QpDbl *D = off ? NULL : qpdbl_presolve(P, &P2, &ne);
    if (qp_getenv("BRISK_QPSTAMP")) fprintf(stderr, "[qp stamp: the doubleton presolve %.4f s]\n", qp_clock() - tdb_);
    const QpProb *Pa = D ? &P2 : P;
    const double tfm_ = qp_clock();
    QpProb P4; int nfm = 0, nfb = 0; QpFm *Fm = off ? NULL : qpfm_presolve(Pa, &P4, &nfm, &nfb);
    if (qp_getenv("BRISK_QPSTAMP")) fprintf(stderr, "[qp stamp: the columns between two rows %.4f s]\n", qp_clock() - tfm_);
    const QpProb *Pf = Fm ? &P4 : Pa;
    const double tpr_ = qp_clock();
    QpProb P3; int npr = 0; QpPar *Q = off ? NULL : qppar_presolve(Pf, &P3, &npr, D == NULL && Fm == NULL);
    if (qp_getenv("BRISK_QPSTAMP")) fprintf(stderr, "[qp stamp: the parallel rows %.4f s]\n", qp_clock() - tpr_);
    if (!off) qp_ipm_memo_scan_done(skey, !D && !Fm && !Q);
    if (!D && !Fm && !Q) { qp_ipm_own(qp_ipm_own_ok(P)); const int st0 = qp_solve_ipm(P, o, R); qp_ipm_own(0); return st0; }      /* (the caller's own problem: a model's memory may keep its reduction) */
    if (o->verbose && D) qp_printf("presolve: %d doubleton equality rows substituted out (columns %d -> %d, rows %d -> %d)\n", ne, P->n, P2.n, P->m, P2.m);
    if (o->verbose && Fm) qp_printf("presolve: %d columns of cost zero between two inequality rows eliminated by combining the rows (columns %d -> %d, rows %d -> %d; %d of the new rows are bounds)\n", nfm, Pa->n, P4.n, Pa->m, P4.m, nfb);
    if (o->verbose && Q) qp_printf("presolve: %d parallel rows merged into others (rows %d -> %d)\n", npr, Pf->m, P3.m);
    const QpProb *Pb = Q ? &P3 : Pf;
    QpRes R2; memset(&R2, 0, sizeof R2);
    /* (a model's reduced problem keeps the model's memory when its matrices are those the memory was built for: the
     * reductions depend on the model's matrices, so they repeat from solve to solve; 9 December 2026, was: only when the
     * parallel rows alone were merged, every set of them) */
    static int ownred = -1; if (ownred < 0) { const char *e = qp_getenv("BRISK_QPOWNRED"); ownred = !(e && atoi(e) == 0); }
    const int own3 = ownred ? qp_ipm_own_ok(Pb) : !D && !Fm && qppar_all(Q);
    if (own3) qp_ipm_own(1);
    const int st = qp_solve_ipm(Pb, o, &R2);
    if (own3) qp_ipm_own(0);
    int ok = 0;
    memset(R, 0, sizeof *R);
    if (st == QP_OPTIMAL && R2.x && R2.y && R2.z) {
        R->x = brisk_try_calloc((size_t)P->n + 1, sizeof(double)); R->y = brisk_try_calloc((size_t)P->m + 1, sizeof(double)); R->z = calloc((size_t)P->n + 1, sizeof(double));
        /* the solution mapped back level by level: the parallel rows (to Pf), the columns between two rows (to Pa), the
         * doubleton rows (to P); a level's buffers are the result's when it is the last */
        double *fx = NULL, *fy = NULL, *fz = NULL, *ax = NULL, *ay = NULL, *az = NULL; int mem = R->x && R->y && R->z;
        if (Q && (Fm || D)) { fx = brisk_try_malloc(sizeof(double) * ((size_t)Pf->n + 1)); fy = brisk_try_malloc(sizeof(double) * ((size_t)Pf->m + 1)); fz = malloc(sizeof(double) * ((size_t)Pf->n + 1)); mem = mem && fx && fy && fz; }
        if (Fm && D) { ax = brisk_try_malloc(sizeof(double) * ((size_t)Pa->n + 1)); ay = brisk_try_malloc(sizeof(double) * ((size_t)Pa->m + 1)); az = malloc(sizeof(double) * ((size_t)Pa->n + 1)); mem = mem && ax && ay && az; }
        if (mem) {
            const double *cx = R2.x, *cy = R2.y, *cz = R2.z;
            if (Q) { double *tx = (Fm || D) ? fx : R->x, *ty = (Fm || D) ? fy : R->y, *tz = (Fm || D) ? fz : R->z;
                     qppar_postsolve(Q, Pf->n, cx, cy, cz, tx, ty, tz); cx = tx; cy = ty; cz = tz; }
            if (Fm) { double *tx = D ? ax : R->x, *ty = D ? ay : R->y, *tz = D ? az : R->z;
                      qpfm_postsolve(Fm, Pa, cx, cy, cz, tx, ty, tz); cx = tx; cy = ty; cz = tz; }
            if (D) qpdbl_postsolve(D, P, cx, cy, cz, R->x, R->y, R->z);
            double e1, e2, e3; qp_errors(P, R->x, R->y, R->z, &e1, &e2, &e3);
            const double tol = o->tol > 0 ? o->tol : 1e-8;
            if (e1 <= tol && e2 <= tol && e3 <= tol) {
                ok = 1; R->status = QP_OPTIMAL; R->pres = e1; R->dres = e2; R->gap = e3; R->obj = qp_objective(P, R->x);
                R->iter = R2.iter; R->time = qp_clock() - t0d; R->resolves = R2.resolves; R->t_first = R2.t_first;
            } else if (o->verbose) qp_printf("presolve: the mapped point misses the tolerance on the problem as given (primal %.1e, dual %.1e, gap %.1e): solved as given\n", e1, e2, e3);
        }
        free(fx); free(fy); free(fz); free(ax); free(ay); free(az);
    }
    qp_res_free(&R2);
    if (Q) { qp_prob_free(&P3); qppar_free(Q); }
    if (Fm) { qp_prob_free(&P4); qpfm_free(Fm); }
    if (D) { qp_prob_free(&P2); qpdbl_free(D); }
    if (!ok) { qp_res_free(R); return qp_solve_ipm(P, o, R); }
    return R->status;
}
/* (23 October 2026, the SOCP developer) the default method for a small strictly convex QP: the dense active-set method
 * when H is positive definite (its own Cholesky test) and its work is small: 2 n^3 (the Cholesky factor of H and J =
 * L^-T, the updates of J and R as constraints enter, at most about n of them) plus 2 n (nnz(A) + n + m) (each entry's
 * search for a violated constraint) at most 4e6 flops (2e6 until 24 October 2026). Below that the interior-point method's own cost (the analysis of
 * its system, a dozen factorizations and their solves) is the larger; on the QPs of n <= 300 of the five QP sets the
 * active-set method's time over the interior-point method's, both in C on one thread, was 0.01-0.9 on every QP within
 * the bound (LIPMWALK 0.04, WHLIPBAL 0.3, DUALC 0.02-0.05, KSIP 0.03, the HS problems 0.01-0.07; all QPs) and above 1
 * beyond it from 2e6 on (CVXQP2_S 1.4 at 2.0e6, QISRAEL 1.9 at 6.5e6, DPKLO1 4.0 at 5.2e6). A positive semidefinite H
 * stays with the interior-point method (the active-set method needs its proximal-point loop for it, with no bound on
 * its solves). When the active-set method does not end optimal, the interior-point method solves the problem (the
 * Summary says so). -qpipm or -qpas: that method */
static int as_small(const QpProb *P, double *wipm_out, double *wel_out);
/* (10 December 2026) 1 when dense arrays of this many bytes are within an eighth of the machine's memory: the bound of the
 * active-set method's attempts (the one-shot choice's, as_small, and the model's elimination, qp_as_stream), a step the
 * interior-point method can always take over, so that it never needs memory the solve may not have */
/* The memory the process may use: the least of the machine's memory, the process's address-space limit (a benchmark
 * harness's limit, ulimit -v) and, on Linux, its container's limit (cgroup v2 memory.max, v1 memory.limit_in_bytes), which
 * the machine's count does not show */
static double qp_mem_avail(void) {
    static double mem = -1;
    if (mem >= 0) return mem;
    const long pg = sysconf(_SC_PHYS_PAGES), ps = sysconf(_SC_PAGESIZE); double m = pg > 0 && ps > 0 ? (double)pg * (double)ps : 8e9;
    struct rlimit rl; if (!getrlimit(RLIMIT_AS, &rl) && rl.rlim_cur != RLIM_INFINITY && (double)rl.rlim_cur < m) m = (double)rl.rlim_cur;
#ifdef __linux__
    {   const char *fs[2] = { "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes" };
        for (int i = 0; i < 2; i++) { FILE *f = fopen(fs[i], "r"); if (!f) continue; double v = 0; if (fscanf(f, "%lf", &v) == 1 && v > 0 && v < m) m = v; fclose(f); break; } }
#endif
    mem = m; return mem;
}
static int qp_dense_fits(double bytes) { return bytes <= qp_mem_avail() / 8.0; }
int qp_dense_fits_bytes(double bytes) { return qp_dense_fits(bytes); }      /* (the MPC model's choice, mpc.c) */
/* the default's size bound alone (the QP model's automatic choice, qpas.c, which has no work budget): within the bound, not
 * by the cost model's budgeted attempt */
/* (29 November 2026) 1 when the default choice tries the active-set method first, within the fixed bound or by the cost
 * model (the test qp_solve_body makes): the command line's and the library's Method line. It answered for the fixed bound
 * alone, so the header named the interior-point method above an active-set solve the cost model had chosen
 * (B000_R_mpc_mass_spring of the owner's QP benchmark: "Method: QP interior-point method", then the active-set method's
 * iterations and its Summary) */
int qp_as_small(const QpProb *P) { double w = 0; return as_small(P, &w, NULL); }
/* (*wel_out, when not NULL: qp_elim_setup_work(P) when it was evaluated, -1 when the elimination does not apply, else -2,
 * so that qp_as_stream does not evaluate it twice) */
static int as_small(const QpProb *P, double *wipm_out, double *wel_out) {
    const double n = P->n, w = 2 * n * n * n + 2 * n * ((double)P->Ap[P->n] + n + P->m);
    *wipm_out = 0; if (wel_out) *wel_out = -2;
    /* (24 October 2026) 4e6 instead of 2e6: measured again after the active-set method's J = L^-T was made three times
     * cheaper (bench/qp/small/small_ab2.txt, 129 QPs of n <= 300, both methods in C): the rule's choice is the faster
     * method on 123 of them at 4e6 against 117 at 2e6, the sum of the chosen times 293 against 301 ms; between the two
     * bounds the active-set method takes EQQP_100 (0.79 against 2.4 ms) and DUAL3 (0.65 against 3.8 ms; QPs), the
     * others there have H only semidefinite. No status changed on the 288 QPs */
    static double cap = -1; if (cap < 0) { const char *e = qp_getenv("BRISK_QPASAUTO"); cap = e ? atof(e) : 4e6; }   /* (0: off) */
    if (P->n <= 0) return 0;
    if (w <= cap) return 1;
    /* (28 October 2026, the SOCP developer, after the owner's independent QP benchmark: B005_A_mpc_long_condensed, a dense
     * condensed MPC QP of n = 1,920 and 7,704 rows, 48.6 s by the interior-point method (14 iterations, each factoring a
     * system of 9,600 unknowns) against 3.2 s by the active-set method) beyond the bound, a cost model in operations: the
     * interior-point method about 15 iterations, each factoring at least the denser of the rows' cliques and H's pattern,
     * W_ipm = 100 max(sum_i r_i^2, sum_j h_j^2) + 1000 size (r_i the entries of row i of A, h_j those of column j of H; the
     * factors measured, below; 5 max(...) until the night of 28 October); the active-set
     * method's setup (the factor of H and J = L^-T, the rows' products) W_as = 2 n^3 / 3 + 2 n nnz(A). When W_as <= W_ipm the
     * active-set method is tried with W_ipm as its budget, counted in its iterations as they run (qp_solve_activeset_budget:
     * the iterations a budget of W_ipm - W_as allows, each charged its own work); when they run out, the interior-point
     * method solves the problem. (A first form predicted the iterations from the constraints the unconstrained minimum
     * violates: hundreds on condensed MPC QPs that the method solves in one or two, B010_R_mpc_integrator 22.6 ms by the
     * interior-point method against 1.8 ms.)
     * BRISK_QPASAUTOIPM=0: the bound alone */
    static int ipmr = -1; if (ipmr < 0) { const char *e = qp_getenv("BRISK_QPASAUTOIPM"); ipmr = !(e && atoi(e) == 0); }
    if (!ipmr || cap <= 0 || n * n > 4e8) return 0;
    double sr = 0, sh = 0;
    { int *rc = brisk_try_calloc((size_t)P->m + 1, sizeof(int));
      if (!rc) return 0;
      for (int p = 0; p < P->Ap[P->n]; p++) rc[P->Ai[p]]++;
      for (int i = 0; i < P->m; i++) sr += (double)rc[i] * rc[i];
      free(rc); }
    if (P->Hp) {      /* (the columns of the whole H, both triangles, from its lower triangle) */
        int *hc = brisk_try_calloc((size_t)P->n + 1, sizeof(int));
        if (!hc) return 0;
        for (int j = 0; j < P->n; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) { hc[j]++; if (P->Hi[p] != j) hc[P->Hi[p]]++; }
        for (int j = 0; j < P->n; j++) sh += (double)hc[j] * hc[j];
        free(hc);
    }
    /* (28 October 2026, the night) the estimate calibrated on the owner's benchmark: both methods measured on its 534 QPs of
     * n <= 2,000 (one thread, the medians of 3-9 solves; bench/qp_ext/ab2.py): the interior-point method's iteration costs
     * 0.24-1.1 ns per unit of max(sum r_i^2, sum h_j^2) and a fixed part per unit of size, against about 0.4 ns per counted
     * operation of the active-set method; 100 max(...) + 1000 (n + m + nnz(A) + nnz(H)) for its 6-15 iterations. Simulated
     * on the 534 QPs with the budget below: the chosen method's time over the faster one's, geometric mean, 1.219 with
     * 5 max(...) (B010_R_mpc_integrator: 10.0 ms by the interior-point method against 1.1 ms) -> 1.048, six attempts of the
     * active-set method abandoned to the interior-point method */
    const double size = n + (double)P->m + (double)P->Ap[P->n] + (P->Hp ? (double)P->Hp[P->n] : 0.0);
    double wipm = 100.0 * fmax(sr, sh) + 1000.0 * size;
    /* (29 November 2026, the QP developer) with H diagonal (or none) the interior-point method takes the normal equations
     * M = A D A' where they are smaller than the augmented system, and those never form the rows' cliques that the estimate
     * above prices: an iteration forms M by sum_j c_j^2 multiply-adds (c_j the entries of column j of A), factors it in at
     * most m^3 / 3 and solves with it in about 20 nnz(A); 20 times that for its iterations, in the active-set method's
     * units, plus the fixed part. PRIMALC8 (QP: 520 variables, 8 dense rows): the cliques' estimate 2.2e8 against this one's
     * 7.5e6 (3 ms at the active-set method's 0.4 ns a unit; the interior-point method takes 2.4 ms), and the active-set
     * method's attempt with the larger budget, abandoned after 10 iterations, cost 11 of the default's 13.8 ms.
     * BRISK_QPASNE=0: off */
    { static int ne_ = -1; if (ne_ < 0) { const char *e = qp_getenv("BRISK_QPASNE"); ne_ = !(e && atoi(e) == 0); }
      int hd_ = 1;
      if (ne_ && P->Hp) for (int j = 0; j < P->n && hd_; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) if (P->Hi[p] != j) { hd_ = 0; break; }
      if (ne_ && hd_) {
          double sc = 0; const double mm = P->m;
          for (int j = 0; j < P->n; j++) { const double c = P->Ap[j + 1] - P->Ap[j]; sc += c * c; }
          const double wne = 20.0 * (sc + mm * mm * mm / 3.0 + 20.0 * (double)P->Ap[P->n]) + 1000.0 * size;
          if (wne < wipm) wipm = wne;
      } }
    /* (2 November 2026, the SOCP developer) a dense H (its pattern a quarter of the pairs or more): the interior-point method
     * factors a dense system at the dense kernels' rate, which the fit above (on sparse factorizations) overstates by 1.2-4
     * times, more with n; measured on the owner's benchmark's dense-H QPs (bench/run_1101n/choice_1102.jsonl) and the SVM
     * dual of 3,000 variables (QP: the active-set method 4,541 iterations, 27.6 s, against the interior-point method's 7.1 s),
     * its time in the active-set method's units is about 25 (n+m)^3 + 8500 (n+m)^2 (n = 128: 2.1e8, 3,000: 7.5e11), the
     * estimate's upper end taken; so the active-set method's budget, a failed attempt included, stays near the interior-point
     * method's own time. BRISK_QPDENSEEST=0: off */
    { static int dest = -1; if (dest < 0) { const char *e = qp_getenv("BRISK_QPDENSEEST"); dest = !(e && atoi(e) == 0); }
      if (dest && sh >= 0.25 * n * n * n) { const double N = n + (double)P->m, wd = 25.0 * N * N * N + 8500.0 * N * N; if (wd < wipm) wipm = wd; } }
    double was = 2.0 * n * n * n / 3.0 + 2.0 * n * (double)P->Ap[P->n];
    /* (the equality rows eliminated: the sparse form of an MPC QP. 27 November 2026: the set-up's work evaluated only where
     * its lower bound does not already exceed W_ipm, qp_elim_setup_lb; the same answers.
     * 29 November 2026, the QP developer; BRISK_QPASELIMCOST=0: as before: where the elimination applies, the attempt takes it
     * (as_solve_body), so its set-up is the attempt's cost, also where the dense method's on all variables is smaller; the
     * rule priced the dense method and the attempt ran the elimination: Q25FV47 and QPLIB_8845 (QPs), the dense set-up
     * 2.6e9 against W_ipm 4.0e9, the elimination's 5.1e9 left the floor's 10 iterations, abandoned after 0.31 s of the
     * default's 0.50 s, the interior-point method alone 0.19 s; QFORPLAN and LASSO_10 likewise) */
    const int ec_ = qp_elim_cost_on();
    if (ec_ || was > wipm) {
        const double lb = qp_elim_setup_lb(P);
        if (lb < 0) { if (wel_out) *wel_out = -1; }
        else if (lb > wipm) { if (ec_) was = lb; }
        else { const double wel = qp_elim_setup_work(P); if (wel_out) *wel_out = wel; if (wel >= 0 && (ec_ || wel < was)) was = wel; }
    }
    /* (29 November 2026, the QP developer; BRISK_QPASSTAGE: the cold solve's iterations K, 0: off) Where the interior-point
     * method takes the stage-wise path (an MPC QP with H diagonal, qpstage.c: the levels pass the three conditions of its
     * automatic rule that their sizes decide), its solve is priced by that path's own work: K iterations of the forming,
     * the factorization and two solves, one unit an operation, and the solve's set-up, BRISK_QPASSTAGEC units an entry of
     * the problem and BRISK_QPASSTAGE0 units. The fit above prices a sparse factorization and was 10 to 30 times the stage
     * path's measured time on the owner's mass-spring MPC QPs: B038_R (QP: 624 variables, 504 equality rows) W_ipm 6.3e7
     * against the elimination's set-up 3.8e7, so the active-set attempt was made, 4.05 ms against the interior-point
     * method's 1.86. (10 December 2026, bench/qp_r11/NOTES.md section 5) The first form, a quarter of a unit an operation,
     * 100 an entry and 4e5, priced the path 4 times too low against W_as's units (the active-set method ran at 6,000 to
     * 10,600 units of W_as a microsecond on these QPs, the stage path at 1,400 to 2,500 of its estimate: blocks of 6 to 24
     * states run well below the dense kernels' peak) and turned 18 QPs where the active set is faster; times 4 it picks
     * the faster method on 58 of 59 QPs (the 37 where it is evaluated in the twelve QP sets and 24 new instances of the
     * two families at other horizons), 0.45 to 0.71 where it turns the answer. Evaluated only where it can turn the answer
     * (W_as <= W_ipm, and the set-up part alone below W_as) */
    {   static double stk = -1, stc = -1, st0 = -1;
        if (stk < 0) { const char *e = qp_getenv("BRISK_QPASSTAGE"), *f = qp_getenv("BRISK_QPASSTAGEC"), *g = qp_getenv("BRISK_QPASSTAGE0");
                       stk = e ? atof(e) : 10.0; stc = f ? atof(f) : 400.0; st0 = g ? atof(g) : 1.6e6; }
        if (stk > 0 && was <= wipm && P->m > 0 && stc * size + st0 < was) {   /* (the set-up's part alone above W_as: no turn, no estimate) */
            int hd_ = 1;
            if (P->Hp) for (int j = 0; j < P->n && hd_; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) if (P->Hi[p] != j) { hd_ = 0; break; }
            double inf_[5] = {0, 0, 0, 0, 0};
            if (hd_ && qp_stagene_estimate(P->n, P->m, P->Ap, P->Ai, size, inf_)) {
                const double wst = stk * (inf_[3] + inf_[2] + 2.0 * inf_[4]) + stc * size + st0;
                if (qp_getenv("BRISK_QPASCHOICEDBG")) fprintf(stderr, "[active-set choice: the stage path's estimate %.4g against the fit's %.4g]\n", wst, wipm);
                if (wst < wipm) wipm = wst;
            }
        } }
    *wipm_out = wipm;                          /* (the estimate is returned with either answer: qp_as_stream reads it) */
    if (qp_getenv("BRISK_QPASCHOICEDBG")) { double inf_[5] = {0, 0, 0, 0, 0}; const int sok_ = qp_stagene_estimate(P->n, P->m, P->Ap, P->Ai, size, inf_);
        fprintf(stderr, "[active-set choice: the stage path %s: factor entries %.4g, its factorization %.4g, forming %.4g, a solve %.4g]\n", sok_ ? "applies" : "does not apply", inf_[0], inf_[2], inf_[3], inf_[4]); }
    if (qp_getenv("BRISK_QPASCHOICEDBG")) { int k_ = 0; for (int i = 0; i < P->m; i++) k_ += P->rl[i] == P->ru[i]; fprintf(stderr, "[active-set choice: n %d, m %d, equality rows %d, nnz(A) %d, nnz(H) %d; W_ipm %.4g (rows' cliques %.4g, H's %.4g, size %.4g), W_as %.4g]\n", P->n, P->m, k_, P->Ap[P->n], P->Hp ? P->Hp[P->n] : 0, wipm, sr, sh, size, was); }
    if (was > wipm) return 0;
    /* (10 December 2026) the attempt's dense arrays within an eighth of the memory the process may use (qp_dense_fits): the
     * dense method's four n x n arrays (H, its factor, J and R), or the equality rows' elimination's (k r for the eliminated
     * rows' solution operator and about 3 r^2, r = n - k, as qp_as_stream counts them). The bound n^2 <= 4e8 alone let the
     * attempt take up to 12.8 GB: Q217-0299 of the owner's QP benchmark (a sector portfolio of 15,800 variables, H dense)
     * reached the benchmark's memory limit in the attempt's set-up (8 GB), which the interior-point method alone does not
     * (133 s, 6.9 GB here). Tested after the estimates, which qp_as_stream reads. BRISK_QPASMEM=0: off */
    {   static int mm_ = -1; if (mm_ < 0) { const char *e = qp_getenv("BRISK_QPASMEM"); mm_ = !(e && atoi(e) == 0); }
        if (mm_) {
            double k_ = 0; for (int i = 0; i < P->m; i++) k_ += fabs(P->rl[i]) < QP_INF && P->rl[i] == P->ru[i];
            const double r_ = n - fmin(k_, n), mem_ = qp_as_elim_wanted(P) ? 8.0 * (k_ * r_ + 3.0 * r_ * r_) : 32.0 * n * n;
            if (!qp_dense_fits(mem_)) { if (qp_getenv("BRISK_QPASCHOICEDBG")) fprintf(stderr, "[active-set choice: not tried, its dense arrays %.3g GB beyond an eighth of the memory]\n", mem_ * 1e-9); return 0; }
        } }
    /* (29 November 2026, the QP developer; BRISK_QPASEQONLY=0: off) beyond the small problems' bound, a QP whose rows are
     * all equations and whose variables are all free is one linear system: the interior-point method solves it in one
     * iteration (its start and one factorization of the same size), while the active-set method has no change of its active
     * set to make and only adds its set-up, the dense factor of H and the equality rows' elimination or updates. The
     * estimate W_ipm prices 6-15 iterations of the sparse fit: EQQP_1000 (QP: 1,000 free variables, 500 equations) W_ipm
     * 1.0e11 against the elimination's 8.3e8; the attempt 0.80 s against the interior-point method's 0.12 s (EQQP_600 0.17
     * against 0.050, EQQP_300 0.021 against 0.012). A model's stream (qp_as_stream) weighs the set-up against its re-solves
     * itself, from W_ipm returned above */
    {   static int eqo = -1; if (eqo < 0) { const char *e = qp_getenv("BRISK_QPASEQONLY"); eqo = !(e && atoi(e) == 0); }
        if (eqo && P->m > 0) {
            int only = 1;
            for (int i = 0; i < P->m && only; i++) if (!(P->rl[i] == P->ru[i] && fin(P->rl[i]))) only = 0;
            for (int j = 0; j < P->n && only; j++) if (fin(P->xl[j]) || fin(P->xu[j])) only = 0;
            if (only) return 0;
        } }
    return 1;
}
/* (14 November 2026, the QP developer; BRISK_QPSTREAM=0: the one-shot rule) The choice of a persistent model that was not
 * told its method: 1 when the active-set method is taken, with *wstep (when not NULL) the work one solve may use before
 * the interior-point method takes that solve over (0: no limit, the one-shot rule's own budget applies).
 *
 * A model is made to be solved again with new costs and bounds (a receding horizon: a solve at every sampling instant for
 * as long as the controller runs), so the setup of the active-set method with the equality rows eliminated
 * (qp_elim_setup_work: the states removed, a dense problem in the r variables left, the inputs) is weighed against a
 * stream of solves, not against one as qp_solve does. It is taken when, in the cost model's units, (1) the setup costs
 * at most what 32 solves by the interior-point method cost (W_ipm, as_small's estimate; the setup's level-3 operations
 * count a quarter each, and its dense arrays must fit in an eighth of the memory), and (2) a solve of the reduced
 * problem with one change of the active set costs at most one solve by the interior-point method. A solve of the
 * reduced problem from the last active set costs 2 r^2 + 2 r m_r (the products with the factor of the reduced Hessian
 * and the search over the m_r rows) and about 10 r^2 a change (the products and the rotations that update the factors);
 * the one-shot rule's 64 n^2 a change was fitted on cold solves of dense QPs and is five to ten times the measured cost
 * of a step of a stream (thermal MPC, 40 stages, 320 variables left: 0.29 ms a step with one change). The 32 is an
 * assumption about a stream's length; (2) is checked as the stream runs: a solve whose changes cost more than one
 * interior-point solve is handed to the interior-point method (the budget, wstep), and qpas.c gives the active-set
 * method up for the model after three such solves in a row. On the benchmark's sparse MPC streams of 40 stages (this
 * host, one thread, a step): mass-spring 0.59 ms against the interior-point model's 4.9, quadrotor 0.11 against 1.7,
 * thermal 0.30 against 1.0; with 200 stages and 64 states (6,400 variables left) the setup is 700 interior-point
 * solves' worth and the interior-point method keeps the model. */
/* 1 when the dense active-set method on every variable is within the default's fixed bound (as_small's first test) */
int qp_as_dense_small(const QpProb *P) {
    static double cap = -1; if (cap < 0) { const char *e = qp_getenv("BRISK_QPASAUTO"); cap = e ? atof(e) : 4e6; }
    const double n = P->n, w = 2 * n * n * n + 2 * n * ((double)P->Ap[P->n] + n + P->m);
    return P->n > 0 && w <= cap;
}
int qp_as_stream(const QpProb *P, double *wstep) {
    double wipm = 0; const int stq_ = qp_getenv("BRISK_QPSTAMP") != NULL; double tq_ = stq_ ? qp_clock() : 0;
    if (wstep) *wstep = 0;
    double wel = -2;
    if (as_small(P, &wipm, &wel)) return 1;
    if (stq_) { fprintf(stderr, "[qp stamp: choice: the fit's estimate %.4f s]\n", qp_clock() - tq_); tq_ = qp_clock(); }
    static int on = -1; if (on < 0) { const char *e = qp_getenv("BRISK_QPSTREAM"); on = !(e && atoi(e) == 0); }
    if (!on || !(wipm > 0)) return 0;
    /* (27 November 2026) the elimination's set-up work, which needs the peeling test, last: the conditions below that do
     * not depend on it first (the same answers; on the MPC QPs of 6,448 variables the re-solve's condition decides) */
    if (wel == -2 && qp_elim_setup_lb(P) < 0) wel = -1;
    if (wel != -2 && wel < 0) return 0;
    /* (27 November 2026, the QP developer; BRISK_QPSTREAMSTAGE=0: as before) Where the interior-point method takes the
     * stage-wise path (an MPC QP, qpstage.c), its re-solve is estimated from that path's own work. as_small's estimate is
     * a fit on sparse factorizations in cold solves of QPs of at most 2,000 variables; on the benchmark's vehicle MPC of
     * 6,448 variables it was 2.4e9 units (about 1 s) against 31 ms measured cold and 10 ms a re-solve, and the model took
     * the active-set method with the equality rows eliminated: 1.95 s its first solve and 28 ms a re-solve; at 1,944
     * variables 52-72 ms against 3-5 ms cold and no faster a re-solve (the four families, bench/qp_r3/choice). Where the
     * levels pass the conditions of the automatic rule that they decide, a re-solve is two iterations (a warm re-solve's,
     * bench/qp_r3/warm) of the forming, the factorization and two solves at the dense kernels' rate, a quarter of a unit
     * an operation (as the setup's level-3 operations below), and the set-up a re-solve repeats, 37 units an entry of the
     * problem and 4e5: within a factor of two of the re-solves measured on the four families at 158 to 6,448 variables. */
    {   static int sst = -1; if (sst < 0) { const char *e = qp_getenv("BRISK_QPSTREAMSTAGE"); sst = !(e && atoi(e) == 0); }
        const double size = P->n + (double)P->m + (double)P->Ap[P->n] + (P->Hp ? (double)P->Hp[P->n] : 0.0);
        double inf[5];
        if (sst && qp_stagene_estimate(P->n, P->m, P->Ap, P->Ai, size, inf)) {
            const double ws = 0.25 * 2.0 * (inf[3] + inf[2] + 2.0 * inf[4]) + 37.0 * size + 4e5;
            if (qp_getenv("BRISK_QPSTREAMDBG")) fprintf(stderr, "[stream: the interior-point re-solve by stages %.3g units, the fit's %.3g; the elimination's setup %.3g]\n", ws, wipm, wel);
            if (ws < wipm) wipm = ws;
        }
        if (stq_) { fprintf(stderr, "[qp stamp: choice: the stage estimate %.4f s]\n", qp_clock() - tq_); tq_ = qp_clock(); }
    }
    double k = 0; for (int i = 0; i < P->m; i++) k += fabs(P->rl[i]) < QP_INF && P->rl[i] == P->ru[i];
    const double n = P->n, r = n - k, mr = ((double)P->m - k) + fmin(k, n), wbase = 2.0 * r * r + 2.0 * r * mr, wchg = 10.0 * r * r;
    /* (the setup's operations are level-3 products on dense blocks, which run at about four times the rate the cost
     * model's unit stands for: a quarter each; and its dense arrays, k r for the eliminated rows' solution operator and
     * about 3 r^2 for the reduced problem's factors, within an eighth of the machine's memory) */
    if (!qp_dense_fits(8.0 * (k * r + 3.0 * r * r))) return 0;
    if (!(wbase + wchg <= wipm) || r * r > 4e8) return 0;
    if (wel == -2) wel = qp_elim_setup_work(P);
    if (stq_) { fprintf(stderr, "[qp stamp: choice: the elimination's setup work %.4f s]\n", qp_clock() - tq_); tq_ = qp_clock(); }
    if (wel < 0 || !(wel / 4.0 <= 32.0 * wipm)) return 0;
    if (wstep) *wstep = wipm;
    return 1;
}
/* (24 October 2026, the SOCP developer) the exact part of the test for a positive semidefinite matrix sg M, M symmetric
 * given by ne entries (qi[e], qj[e], qv[e]) of its lower triangle (duplicates summed): such a matrix has no negative
 * diagonal entry, and a zero diagonal entry only in a zero row (its 2 x 2 principal minors are not negative). Returns 0
 * when M passes, 1 for a negative diagonal entry (*j1 its column), 2 for a zero diagonal entry *j1 whose row holds the
 * entry of column *j2. No tolerance: the matrix as read; a positive diagonal with off-diagonal entries too large for it
 * is left to the methods (the QCQP's factorization tests its matrices) */
static int cmp_int_qp(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
/* (24 October 2026, the SOCP developer) the test on a workspace: d (n, zero) and part (n, -1) on entry and on return, only
 * the matrix's own entries touched; the touched columns checked in ascending order, as a scan of all n would (the same first
 * column reported). A scan of all n for each quadratic row was 4e9 steps on a QCQP of 44,700 rows over 91,650 variables
 * (5 s of a 17 s run, LOSSFLOW_150) */
static int psd_exact_ws(int ne, const int *qi, const int *qj, const double *qv, double sg, int *j1, int *j2, double *d, int *part, int *tl) {
    int nt = 0;
    for (int e = 0; e < ne; e++) {
        const int i = qi[e], j = qj[e];
        if (d[i] == 0 && part[i] < 0) tl[nt++] = i;
        if (j != i && d[j] == 0 && part[j] < 0) tl[nt++] = j;
        if (i == j) d[j] += sg * qv[e];
        else if (qv[e] != 0) { if (part[i] < 0) part[i] = j; if (part[j] < 0) part[j] = i; }
    }
    /* (a column whose diagonal sums to exactly 0 and has no product may appear twice: harmless) */
    qsort(tl, (size_t)nt, sizeof(int), cmp_int_qp);
    int rc = 0;
    for (int t = 0; t < nt && !rc; t++) {
        const int j = tl[t];
        if (d[j] < 0) { rc = 1; *j1 = j; *j2 = -1; }
        else if (d[j] == 0 && part[j] >= 0) { rc = 2; *j1 = j; *j2 = part[j]; }
    }
    for (int t = 0; t < nt; t++) { d[tl[t]] = 0; part[tl[t]] = -1; }
    return rc;
}
int qp_psd_exact(int n, int ne, const int *qi, const int *qj, const double *qv, double sg, int *j1, int *j2) {
    /* (15 November 2026, the QP developer) one matrix over all n columns: the columns scanned in order, which reports the
     * same first column as the sorted list of the touched ones (psd_exact_ws, made for many small matrices over the same
     * columns) without the list and its sort, 3 % of the instructions of a solve of a QP of 512 variables */
    double *d = brisk_try_calloc((size_t)n + 1, sizeof(double)); int *part = brisk_try_malloc(sizeof(int) * ((size_t)n + 1));
    if (!d || !part) { free(d); free(part); return 0; }
    for (int j = 0; j < n; j++) part[j] = -1;
    for (int e = 0; e < ne; e++) {
        const int i = qi[e], j = qj[e];
        if (i == j) d[j] += sg * qv[e];
        else if (qv[e] != 0) { if (part[i] < 0) part[i] = j; if (part[j] < 0) part[j] = i; }
    }
    int rc = 0;
    for (int j = 0; j < n && !rc; j++) {
        if (d[j] < 0) { rc = 1; *j1 = j; *j2 = -1; }
        else if (d[j] == 0 && part[j] >= 0) { rc = 2; *j1 = j; *j2 = part[j]; }
    }
    free(d); free(part);
    return rc;
}
/* (1 November 2026, the SOCP developer; the owner's QP benchmark, audit A3) the sufficient part of the test: the Cholesky
 * factorization of H + 1e-9 diag(|H|) (each diagonal entry raised by 1e-9 of itself: the test of the unit-diagonal scaling
 * D^-1/2 H D^-1/2 for its smallest eigenvalue >= -1e-9, whatever the units of the variables; the rounding of the
 * factorization is about n u of the scaled matrix, far below the margin). Only for an H with products (the necessary
 * part decides a diagonal H exactly) and within 1e11 flops of the factor (a few seconds; one factorization of the
 * interior-point method's system costs at least as much); beyond that the test is not made and said so under -v. H =
 * [1 2; 2 1] (eigenvalues -1 and 3) had passed the necessary part and been solved to a saddle point reported OPTIMAL.
 * 0 positive semidefinite within the margin, 1 not, -1 not tested */
/* (15 November 2026, the QP developer) The same test without a factorization, for an H whose factor is far more work
 * than products with H (H = X'X + D with a sparse X: the factor is dense). With d the diagonal of H (positive wherever a
 * column has entries: the necessary part above), let G = D^-1/2 H D^-1/2 + 1e-9 I, the matrix whose Cholesky
 * factorization the test below attempts. The conjugate gradients are run on G x = b from x = 0, for a fixed
 * pseudo-random b:
 *   - a direction p with p'G p <= 0 proves that G is not positive definite (1 is returned);
 *   - if the residual falls to eps |b| with every p'G p > 0, G is positive definite unless b is nearly orthogonal to
 *     every eigenvector of a negative eigenvalue. Proof: the residual is r_k = q_k(G) b, where q_k is the polynomial
 *     of degree k with q_k(0) = 1 whose roots are the Ritz values t_1, ..., t_k, the eigenvalues of the method's
 *     tridiagonal matrix, positive when every p'G p was. At an eigenvalue -s < 0 of G, q_k(-s) = prod (1 + s / t_i) >
 *     1, so the component of r_k along its eigenvector v is larger than that of b: |r_k| >= |v'b|. Hence |r_k| <=
 *     eps |b| needs |v'b| <= eps |b|, which for a b uniform on the sphere has probability at most eps sqrt(2 n / pi)
 *     (eps = 1e-8, n = 1e5: 2.5e-6). 0 is returned;
 *   - neither within cap iterations (G close to singular: the iterations grow as the square root of its condition
 *     number): -1, and the caller goes on to the factorization.
 * The products are sequential and b is fixed: the same verdict on every run. */
static _Thread_local int g_psd_cg_its;
static int qp_psd_cg_proj(int n, const int *Hp, const int *Hi, const double *Hx, int cap, int proj);
static int qp_psd_cg(int n, const int *Hp, const int *Hi, const double *Hx, int cap) { return qp_psd_cg_proj(n, Hp, Hi, Hx, cap, 0); }
/* proj: stop (-1) once the iterations' own progress says the cap will not be reached: from the 8th iteration, every 4th,
 * the count needed to reach the tolerance projected from the smallest residual so far, at the rate seen since the start */
static int qp_psd_cg_proj(int n, const int *Hp, const int *Hi, const double *Hx, int cap, int proj) {
    g_psd_cg_its = 0;
    double *w = brisk_try_calloc(5 * (size_t)n + 5, sizeof(double)); if (!w) return -1;
    double *sc = w, *x = w + n, *r = x + n, *pv = r + n, *q = pv + n;      /* (x is not needed: its place holds a scratch vector) */
    for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) if (Hi[p] == j) sc[j] += Hx[p];
    for (int j = 0; j < n; j++) sc[j] = sc[j] > 0 ? 1.0 / sqrt(sc[j]) : 0.0;
    uint64_t st = 0x9E3779B97F4A7C15ull; double bn = 0;
    for (int j = 0; j < n; j++) { st = st * 6364136223846793005ull + 1442695040888963407ull; r[j] = sc[j] > 0 ? (double)(st >> 11) / 9007199254740992.0 * 2.0 - 1.0 : 0.0; pv[j] = r[j]; bn += r[j] * r[j]; }
    int rc = -1;
    double rr = bn, rrmin = bn;
    /* (10 December 2026, the QP developer; BRISK_QPPSDBLK=0: one block, as before) the products with H in 8 blocks of
     * columns of about equal entries, each block scattering into a vector of its own and the vectors summed in the
     * blocks' order: the blocks run on the threads and the sums do not depend on their number (the same bits at any
     * thread count); the lower triangle is read once for both of its terms, as before. When H has at least 8 n entries
     * (the vectors cost less than the entries). On one thread the product ran at about a flop a cycle (Q217-0140, QP,
     * 617,033 entries: 49 iterations, 84 ms) */
    enum { NB_ = 8 };
    int cb[NB_ + 1]; double *yb = NULL;
    {   static int blk_ = -1; if (blk_ < 0) { const char *e = qp_getenv("BRISK_QPPSDBLK"); blk_ = !(e && atoi(e) == 0); }
        if (blk_ && cap > 0 && Hp[n] >= 8L * n && Hp[n] >= 100000) yb = brisk_try_malloc(sizeof(double) * NB_ * (size_t)n + 1);
        if (yb) { cb[0] = 0; int j = 0; for (int b = 1; b < NB_; b++) { const double t = (double)Hp[n] * b / NB_; while (j < n && Hp[j] < t) j++; cb[b] = j; } cb[NB_] = n; }
    }
    for (int it = 0; it < cap && bn > 0; it++) {
        double pq = 0;
        for (int j = 0; j < n; j++) { x[j] = sc[j] * pv[j]; q[j] = 0; }
        if (yb) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static, 1) if (!omp_in_parallel())
#endif
            for (int b = 0; b < NB_; b++) {
                double *y = yb + (size_t)b * n; const int c0 = cb[b], c1 = cb[b + 1];
                for (int i = c0; i < n; i++) y[i] = 0;
                for (int j = c0; j < c1; j++) { const double xj = x[j]; double t = 0;
                    for (int p = Hp[j]; p < Hp[j + 1]; p++) { const int i = Hi[p]; const double v = Hx[p]; y[i] += v * xj; if (i != j) t += v * x[i]; }
                    y[j] += t; }
            }
            for (int b = 0; b < NB_; b++) { const double *y = yb + (size_t)b * n; for (int i = cb[b]; i < n; i++) q[i] += y[i]; }
        } else
        for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) { const int i = Hi[p]; const double v = Hx[p]; if (i == j) q[j] += v * x[j]; else { q[i] += v * x[j]; q[j] += v * x[i]; } }
        for (int j = 0; j < n; j++) { q[j] = sc[j] * q[j] + 1e-9 * pv[j]; pq += pv[j] * q[j]; }
        if (!(pq > 0)) { rc = 1; break; }
        const double a = rr / pq; double rr2 = 0;
        for (int j = 0; j < n; j++) { r[j] -= a * q[j]; rr2 += r[j] * r[j]; }
        if (rr2 <= 1e-16 * bn) { rc = 0; break; }
        if (rr2 < rrmin) rrmin = rr2;
        if (proj && it + 1 >= 8 && (it + 1) % 4 == 0) {
            const double lr = log(rrmin / bn);
            if (!(lr < 0) || (it + 1) * (log(1e-16) / lr) > cap) { g_psd_cg_its = it + 1; break; }
        }
        const double be = rr2 / rr; rr = rr2;
        for (int j = 0; j < n; j++) pv[j] = r[j] + be * pv[j];
        g_psd_cg_its = it + 1;
    }
    if (qp_getenv("BRISK_QPPSDCGDBG")) fprintf(stderr, "[convexity by conjugate gradients: n %d, %d entries, cap %d: %d iterations, verdict %d]\n", n, Hp[n], cap, g_psd_cg_its, rc);
    free(yb);
    free(w);
    return rc;
}
int brisk_dpotrf(int n, double *A, int lda);       /* (sparsechol.c: the dense Cholesky factorization by fixed tiles) */
static int qp_psd_chol(int n, const int *Hp, const int *Hi, const double *Hx) {
    int *deg = brisk_try_calloc((size_t)n + 1, sizeof(int)), *mk = brisk_try_malloc(sizeof(int) * ((size_t)n + 1));
    if (!deg || !mk) { free(deg); free(mk); return -1; }
    long off = 0;
    for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) if (Hi[p] != j && Hx[p] != 0) { deg[j]++; deg[Hi[p]]++; off++; }
    if (off == 0) { free(deg); free(mk); return 0; }
    /* (15 November 2026, the QP developer; BRISK_QPPSDDOM=0: never) A symmetric matrix whose diagonal entries are at least
     * the sums of the absolute values of the other entries of their rows is positive semidefinite (its eigenvalues lie in
     * Gershgorin's discs, which then lie in the right half-line): one pass over the entries decides it, and the
     * factorization below (an ordering, an analysis and a factorization of H) is not made. A difference matrix, a
     * Laplacian, a ridge term on either: on a banded QP of 8,192 variables with a tridiagonal H the factorization test
     * was 7 % of the solve. The sums are rounded like any sum: a matrix that passes is within n rounding errors of
     * dominance, far inside the margin of 1e-9 of the test below. */
    {   static int dom = -1; if (dom < 0) { const char *e = qp_getenv("BRISK_QPPSDDOM"); dom = !(e && atoi(e) == 0); }
        double *dg = dom ? calloc(2 * (size_t)n + 2, sizeof(double)) : NULL;
        if (dg) {
            double *rs = dg + n + 1; int ok = 1;
            for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) {
                const int i = Hi[p]; const double v = Hx[p];
                if (i == j) dg[j] += v; else { const double a = fabs(v); rs[i] += a; rs[j] += a; }
            }
            for (int j = 0; j < n && ok; j++) ok = dg[j] >= rs[j];
            free(dg);
            if (ok) { free(deg); free(mk); return 0; }
        }
    }
    /* (1 November 2026, the SOCP developer; the owner's QP benchmark, the small MPC QPs) up to 128 columns the same test on a
     * dense array (the same shift, a pivot that is not positive fails): through the sparse factorization's pattern, analysis
     * and scatter it took a fifth of the solve of a quadrotor MPC QP of 92 variables (its reduced Hessian: 20 x 20). Positive
     * semidefiniteness does not depend on the order; only the rounding at the margin can differ */
    /* (1 November 2026, 00:10) and a dense H of up to 2,048 columns (its products a quarter of the pairs or more) by LAPACK's
     * blocked Cholesky factorization (OpenBLAS on one thread, blas_one.h: the verdict at the margin independent of the host's
     * thread count; info > 0, a leading minor not positive definite, is the failure of a pivot): the sparse route's minimum-
     * degree ordering and analysis of the complete graph cost 4.5 times its factorization (the benchmark's portfolio QP of
     * 512 variables, a dense H: 107 million instructions, a fifth of the interior-point solve) */
    /* (10 December 2026, the QP developer) the dense route for a dense H of any order whose n x n array fits in an eighth of
     * the memory (it was up to 2,048 columns), factored by the library's own dense Cholesky factorization on the solve's
     * threads (brisk_dpotrf, sparsechol.c: fixed tiles, the same tasks in the same order at any thread count, so the
     * verdict at the margin does not depend on the thread count either; LAPACK on one thread before). The sparse route on
     * a dense H orders and analyses a complete graph: random dense H with n/4 sparse rows, 4 threads, the test 438 -> 198
     * ms at n = 2,133 with LAPACK on one thread, 920 -> 349 at 3,000, 1,746 -> 615 at 4,000; Q217-0335 (QP, radiotherapy,
     * 2,133 variables) took 434 ms of a 1.9 s solve in it. BRISK_QPPSDDENSE=0: the bound of 2,048 columns and LAPACK */
    static int dnew_ = -1; if (dnew_ < 0) { const char *e = qp_getenv("BRISK_QPPSDDENSE"); dnew_ = !(e && atoi(e) == 0); }
    const int dense_ = n <= 128 || ((dnew_ ? qp_dense_fits(8.0 * (double)n * (double)n) : n <= 2048) && 2.0 * (double)off >= 0.25 * (double)n * (n - 1));
    if (dense_ && !qp_getenv("BRISK_QPPSDSPARSE")) {
        free(deg); free(mk);
        double *L = brisk_try_calloc((size_t)n * n + 1, sizeof(double)); if (!L) return -1;
        for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) { const int i = Hi[p]; if (i >= j) L[i + (size_t)j * n] += Hx[p]; else L[j + (size_t)i * n] += Hx[p]; }
        for (int j = 0; j < n; j++) { double *d = &L[j + (size_t)j * n]; *d += 1e-9 * (fabs(*d) > 0 ? fabs(*d) : 1.0); }
        int rc = 0;
        if (n > 128) {
            int info = 0;
            blas_one_begin();
            if (dnew_ && n >= 512) info = brisk_dpotrf(n, L, n);    /* (the threaded route from the order where the library takes it, FB_DENSE_MIN: below it the threads' start is not repaid; benchmarker 3, 256-320 variables 1.05-1.17) */ else QP_CAT(BLAS_PREFIX, dpotrf_)("L", &n, L, &n, &info);
            blas_one_end();
            free(L);
            return info > 0 ? 1 : info < 0 ? -1 : 0;
        }
        for (int j = 0; j < n && !rc; j++) {
            double *cj = L + (size_t)j * n;
            for (int k = 0; k < j; k++) { const double f = L[j + (size_t)k * n]; if (f == 0) continue; const double *ck = L + (size_t)k * n; for (int i = j; i < n; i++) cj[i] -= f * ck[i]; }
            const double d = cj[j];
            if (!(d > 0)) { rc = 1; break; }
            const double s = sqrt(d), is = 1.0 / s; cj[j] = s;
            for (int i = j + 1; i < n; i++) cj[i] *= is;
        }
        free(L);
        return rc;
    }
    /* (15 November 2026, the QP developer; BRISK_QPPSDCOMP=0: off) H by the connected components of its pattern when each
     * has at most 128 columns: a matrix is positive semidefinite exactly when each of its diagonal blocks is, and a block
     * of a few columns is tested by the dense loop above (the same shift, a pivot that is not positive fails) without an
     * ordering, an analysis or a sparse factorization of the whole. A portfolio QP with sector factors (8,192 variables,
     * H = V V' + D with one exposure per asset: 512 dense blocks of 16 columns): the test was 9.6 ms of a solve of 28.9. */
    {   static int cmp_ = -1; if (cmp_ < 0) { const char *e = qp_getenv("BRISK_QPPSDCOMP"); cmp_ = !(e && atoi(e) == 0); }
        int *uf = cmp_ ? malloc(sizeof(int) * (4 * (size_t)n + 4)) : NULL;
        if (uf) {
            int *cnt = uf + n + 1, *st = cnt + n + 1, *loc = st + n + 1;
            for (int j = 0; j < n; j++) { uf[j] = j; cnt[j] = 0; }
            for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) if (Hi[p] != j && Hx[p] != 0) {
                int a = j, b = Hi[p];
                while (uf[a] != a) { uf[a] = uf[uf[a]]; a = uf[a]; }
                while (uf[b] != b) { uf[b] = uf[uf[b]]; b = uf[b]; }
                if (a != b) uf[a < b ? b : a] = a < b ? a : b;
            }
            int mx = 0;
            for (int j = 0; j < n; j++) { int a = j; while (uf[a] != a) { uf[a] = uf[uf[a]]; a = uf[a]; } uf[j] = a; if (++cnt[a] > mx) mx = cnt[a]; }
            if (mx <= 128 && mx < n) {
                /* the columns by component (st: a component's start in the order ord, kept in mk), loc: a column's place in its component */
                int o = 0; for (int j = 0; j < n; j++) { st[j] = o; o += cnt[j]; cnt[j] = 0; }
                for (int j = 0; j < n; j++) { const int r = uf[j]; loc[j] = cnt[r]; mk[st[r] + cnt[r]++] = j; }
                double *Bm = brisk_try_malloc(sizeof(double) * (size_t)mx * (size_t)mx);
                int rc = Bm ? 0 : -1;
                for (int r = 0; r < n && rc == 0; r++) {
                    const int sz = cnt[r]; if (uf[r] != r || sz < 2) continue;
                    memset(Bm, 0, sizeof(double) * (size_t)sz * (size_t)sz);
                    for (int t = 0; t < sz; t++) { const int j = mk[st[r] + t];
                        for (int p = Hp[j]; p < Hp[j + 1]; p++) { const int li = loc[Hi[p]]; if (li >= t) Bm[li + (size_t)t * sz] += Hx[p]; else Bm[t + (size_t)li * sz] += Hx[p]; } }
                    for (int t = 0; t < sz; t++) { double *d = &Bm[t + (size_t)t * sz]; *d += 1e-9 * (fabs(*d) > 0 ? fabs(*d) : 1.0); }
                    for (int j = 0; j < sz && rc == 0; j++) {
                        double *cj = Bm + (size_t)j * sz;
                        for (int k = 0; k < j; k++) { const double f = Bm[j + (size_t)k * sz]; if (f == 0) continue; const double *ck = Bm + (size_t)k * sz; for (int i = j; i < sz; i++) cj[i] -= f * ck[i]; }
                        const double d = cj[j];
                        if (!(d > 0)) { rc = 1; break; }
                        const double sq = sqrt(d), is = 1.0 / sq; cj[j] = sq;
                        for (int i = j + 1; i < sz; i++) cj[i] *= is;
                    }
                }
                free(Bm); free(uf); free(deg); free(mk);
                return rc;
            }
            free(uf);
        }
    }
    /* (10 December 2026) the conjugate gradients first, at most 64 iterations and stopped once their own rate of progress
     * says the cap will not be reached; the ordering's estimate and the factorization only when they give no verdict. The
     * estimate alone was half the test on large sparse H (Q217-0140: 8,532 columns, 244 ms of a 457 ms solve; the gradients
     * decide in 49 iterations). 304 QPs of the nine sets: the test's total 2,182 -> 1,542 ms, every verdict unchanged
     * (QPUNB_20000 508 -> 122 ms; the largest loss EXDATA 147 -> 159 ms, 8 stopped iterations on a singular H; NOTES §9).
     * BRISK_QPPSDCGFIRST=k: the cap (0: off) */
    {   static int cf_ = -1; if (cf_ < 0) { const char *e_ = qp_getenv("BRISK_QPPSDCGFIRST"); cf_ = e_ ? atoi(e_) : 64; if (cf_ < 0) cf_ = 0; }
        if (cf_ > 0) { const int c_ = qp_psd_cg_proj(n, Hp, Hi, Hx, cf_, 1); if (c_ >= 0) { free(deg); free(mk); return c_ ? 3 : 0; } } }
    int **nbr = brisk_try_malloc(sizeof(int *) * ((size_t)n + 1)), *pool = brisk_try_malloc(sizeof(int) * (2 * (size_t)off + 1));
    if (!nbr || !pool) { free(deg); free(mk); free(nbr); free(pool); return -1; }
    { long o = 0; for (int j = 0; j < n; j++) { nbr[j] = pool + o; o += deg[j]; deg[j] = 0; } }
    for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) if (Hi[p] != j && Hx[p] != 0) { const int i = Hi[p]; nbr[j][deg[j]++] = i; nbr[i][deg[i]++] = j; }
    /* (duplicate entries of a column give a repeated neighbour: removed, the analysis expects a set) */
    for (int j = 0; j < n; j++) mk[j] = -1;
    for (int j = 0; j < n; j++) { int d = 0; for (int c = 0; c < deg[j]; c++) { const int i = nbr[j][c]; if (mk[i] != j) { mk[i] = j; nbr[j][d++] = i; } } deg[j] = d; }
    /* first the minimum-degree ordering alone, stopped once its running count of the work passes the budget (its count is
     * that of an LU factorization, about twice the Cholesky factorization's): beyond it no analysis is made (QPUNB_20000,
     * QP: 20,000 columns, 1.3 million entries in H, the analysis 6 s to learn that the factor exceeds the budget) */
    {   int schol_amd_estimate_cap(int m, const int *deg, int *const *nbr, const volatile double *cap, double *flops_out, double *nnz_out);
        const volatile double acap = 2e11; double afl = 0, anz = 0;
        const int e_ = schol_amd_estimate_cap(n, deg, nbr, &acap, &afl, &anz);
        /* (15 November 2026; BRISK_QPPSDCG=0: never) the test by conjugate gradients (qp_psd_cg) when the factorization
         * is beyond the budget (no test was made there before), or when 600 of its iterations cost less than the
         * factorization (an iteration touches 2 off + 6 n entries, each at the cost of 75 flops of the dense kernels;
         * the ordering's count is about twice the Cholesky factorization's), and at least 1e9 flops are at stake; its
         * verdict when it has one, otherwise the factorization as before */
        static int pcg_ = -1; if (pcg_ < 0) { const char *e = qp_getenv("BRISK_QPPSDCG"); pcg_ = !(e && atoi(e) == 0); }
        const int over_ = e_ == 2 || (e_ == 0 && afl > 2e11);
        if (pcg_ && (over_ || (e_ == 0 && 0.5 * afl >= 1e9 && 600.0 * (2.0 * (double)off + 6.0 * n) * 75.0 <= 0.5 * afl))) {
            const int c_ = qp_psd_cg(n, Hp, Hi, Hx, 400);
            if (c_ >= 0) { free(deg); free(mk); free(nbr); free(pool); return c_ ? 3 : 0; }
        }
        if (over_) { free(deg); free(mk); free(nbr); free(pool); return -1; } }
    const int oamd = schol_set_amd(2);
    SChol *S = schol_analyze_adj(n, deg, nbr, (size_t)(sqrt(1e11 * (double)n) + n));
    schol_set_amd(oamd);
    int rc = -1;
    if (S && schol_flops(S) <= 1e11) {
        schol_zero(S);
        for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) if (Hx[p] != 0 || Hi[p] == j) schol_add(S, (size_t)Hi[p], (size_t)j, Hx[p]);
        rc = schol_factor(S, 1e-9) ? 1 : 0;
    }
    if (S) schol_free(S);
    free(deg); free(mk); free(nbr); free(pool);
    return rc;
}
/* the objective's H and the constraints' Q_k (on the side each row bounds) by that test: 0, or QP_INPUT with the message */
int qp_convex_exact(const QpProb *P) {
    const int n = P->n;
    int j1 = -1, j2 = -1, rc = 0;
    const char *what = "the objective's quadratic part";
    char row[96] = "";
    if (P->Hp && P->Hp[n] > 0) {
        const int ne = P->Hp[n];
        int *hj = brisk_try_malloc(sizeof(int) * ((size_t)ne + 1));
        if (hj) { for (int j = 0; j < n; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) hj[p] = j; rc = qp_psd_exact(n, ne, P->Hi, hj, P->Hx, 1.0, &j1, &j2); free(hj); }
        if (!rc) {
            const int c_ = qp_psd_chol(n, P->Hp, P->Hi, P->Hx);
            if (c_ == 1) { fprintf(stderr, "brisk: the problem is not convex: the objective's quadratic part is not positive semidefinite (its Cholesky factorization fails)\n"); return QP_INPUT; }
            if (c_ == 3) { fprintf(stderr, "brisk: the problem is not convex: the objective's quadratic part is not positive semidefinite (a direction of negative curvature was found)\n"); return QP_INPUT; }
            if (c_ < 0 && qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[convexity: the Cholesky test of H not made (beyond 1e11 flops)]\n");
        }
    }
    double *dw = NULL; int *pw = NULL, *tw = NULL;
    if (P->nqc > 0 && !rc) {
        int mx = 0; for (int k = 0; k < P->nqc; k++) if (P->qs[k + 1] - P->qs[k] > mx) mx = P->qs[k + 1] - P->qs[k];
        dw = brisk_try_calloc((size_t)n + 1, sizeof(double)); pw = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)); tw = brisk_try_malloc(sizeof(int) * (2 * (size_t)mx + 1));
        if (!dw || !pw || !tw) { free(dw); free(pw); free(tw); return 0; }
        for (int j = 0; j < n; j++) pw[j] = -1;
    }
    for (int k = 0; k < P->nqc && !rc; k++) {
        const int i = P->qrow[k];
        if (fin(P->rl[i]) == fin(P->ru[i])) continue;        /* (a free row; two finite sides: the QCQP refuses it itself) */
        rc = psd_exact_ws(P->qs[k + 1] - P->qs[k], P->qi + P->qs[k], P->qj + P->qs[k], P->qv + P->qs[k], fin(P->ru[i]) ? 1.0 : -1.0, &j1, &j2, dw, pw, tw);
        if (rc) { what = "the quadratic part of row"; snprintf(row, sizeof row, " %s%s", P->rname && P->rname[i] ? P->rname[i] : "?", fin(P->ru[i]) ? "" : " (its lower side, negated)"); }
    }
    free(dw); free(pw); free(tw);
    if (!rc) return 0;
    /* (the columns by name, or by their index from 0 for a problem given without names) */
    char c1[80], c2[80];
    if (P->cname && P->cname[j1]) snprintf(c1, sizeof c1, "%s", P->cname[j1]); else snprintf(c1, sizeof c1, "%d (from 0)", j1);
    if (j2 >= 0 && P->cname && P->cname[j2]) snprintf(c2, sizeof c2, "%s", P->cname[j2]); else snprintf(c2, sizeof c2, "%d (from 0)", j2);
    if (rc == 1) fprintf(stderr, "brisk: the problem is not convex: %s%s has a negative square term (column %s)\n", what, row, c1);
    else fprintf(stderr, "brisk: the problem is not convex: %s%s has no square term of column %s but a product of it with column %s\n",
                 what, row, c1, c2);
    return QP_INPUT;
}

/* (1 November 2026, the SOCP developer; the owner's QP benchmark, audits A2 and A6) one deadline for a whole QP solve: the
 * outermost entry (qp_solve, qp_resolve, a method called directly) sets it from its time limit, the inner solves (the
 * active-set method tried first, the doubleton presolve's reduced problem and its fallback, the interior-point method's
 * re-solve with other dependent rows dropped, the QCQP's rounds) only read it, so that their own clocks no longer each
 * start the full limit again; the methods test it inside their iterations (the active-set method's inner loop too,
 * which had tested its limit only between proximal-point solves: a 500-variable box QP ran 0.41 s at a limit of 1 ms) */
static _Thread_local double g_qp_deadline = 0; static _Thread_local int g_qp_dl_depth = 0;
/* (1 November 2026, the SOCP developer; the owner's QP benchmark, the mass-spring MPC plants) the processor flushes subnormal
 * results to zero and reads subnormal operands as zero (x86: MXCSR's FTZ and DAZ bits) for the whole solve, on the calling
 * thread and on the OpenMP threads, the mode before restored at the end. A product of two tiny normal numbers (the exact
 * zero-order hold of a stiff spring chain has entries down to 1e-300) is a subnormal number, and arithmetic on those takes a
 * microcode assist of about a hundred cycles: the 128-mass plant (QP, 51,456 variables) factored at 3.5 GFlop/s against 9.4
 * on the 96-mass plant. Values below 2.2e-308 are zero for every quantity of the solve (the tolerances are relative and
 * above 1e-16). The mode is the same at every thread count, so the same bits at any thread count still hold. BRISK_QPFTZ=0:
 * off */
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#define QP_FTZ_BITS 0x8040u
static _Thread_local unsigned g_qp_csr0 = 0;
static int qp_ftz_on(void) { static int v = -1; if (v < 0) { const char *e = qp_getenv("BRISK_QPFTZ"); v = e ? atoi(e) : 1; } return v; }
static void qp_ftz_enter(void) {
    if (!qp_ftz_on()) return;
    g_qp_csr0 = _mm_getcsr();
    if ((g_qp_csr0 & QP_FTZ_BITS) == QP_FTZ_BITS) return;
    _mm_setcsr(g_qp_csr0 | QP_FTZ_BITS);
#ifdef _OPENMP
    if (!omp_in_parallel()) {
        #pragma omp parallel
        { _mm_setcsr(_mm_getcsr() | QP_FTZ_BITS); }
    }
#endif
}
static void qp_ftz_leave(void) {
    if (!qp_ftz_on() || (g_qp_csr0 & QP_FTZ_BITS) == QP_FTZ_BITS) return;
    const unsigned clr = QP_FTZ_BITS & ~g_qp_csr0;
#ifdef _OPENMP
    if (!omp_in_parallel()) {
        #pragma omp parallel
        { _mm_setcsr(_mm_getcsr() & ~clr); }
    }
#endif
    _mm_setcsr(_mm_getcsr() & ~clr);
}
#else
static void qp_ftz_enter(void) {}
static void qp_ftz_leave(void) {}
#endif
/* (1 November 2026) the subnormal results flushed only for a problem of 1e5 entries or more (A's, H's, the rows and the
 * columns): the mode is set on every OpenMP thread, two parallel regions a call, which woke the thread pool at every solve of
 * a QP of tens of variables solved in tens of microseconds (the owner's QP benchmark's small MPC, regression and portfolio
 * QPs); a rule by size alone, so that the mode is the same at any thread count */
static _Thread_local int g_qp_ftz_set = 0;
/* (15 November 2026, the QP developer) The QP solver's environment variables are switches for tests and diagnoses, read
 * where they are used, most of them at every solve so that a test can change them between two solves. Each reading scans
 * the whole environment: 17 readings a solve were 14 % of the instructions of a QP of two variables (TAME, 150,000
 * instructions a solve), 2 to 3 microseconds on solves of 10 to 25. The outermost entry of a solve now looks once whether
 * the environment holds any variable beginning with BRISK_; when it holds none, which is every run that is not a test,
 * qp_getenv answers at once for the rest of that solve on that thread. With such a variable present, and on the threads
 * of a parallel region, it is getenv. */
#ifdef __APPLE__
#include <crt_externs.h>
#define QP_ENVIRON (*_NSGetEnviron())
#else
extern char **environ;
#define QP_ENVIRON environ
#endif
/* (9 December 2026, the QP developer) the scan of the environment for BRISK_ variables made at a solve's first qp_getenv
 * that is not cached, not at every entry: 0 outside a solve (getenv), 2 inside a solve and not yet scanned, 1 none, 3 some.
 * The scan at every entry was 12 % of a warm re-solve of a QP of 7 variables, which reads no variable */
static _Thread_local int g_qp_env_none = 0;
const char *qp_getenv(const char *name) {
    if (g_qp_env_none == 2) {
        int any = 0; char **ev = QP_ENVIRON;
        for (; ev && *ev; ev++) if ((*ev)[0] == 'B' && !strncmp(*ev, "BRISK_", 6)) { any = 1; break; }
        g_qp_env_none = any ? 3 : 1;
    }
    return g_qp_env_none == 1 ? NULL : getenv(name);
}
/* (10 December 2026, the QP developer) The thread count asked in the options (QpOpts.threads, "-threads k" of the C
 * library and the interfaces) is set for the call and given back at its end, at the outermost entry as the deadline: it
 * had been applied by the command-line tool only (qpmain.c), so the library's QP solves, and the benchmark driver's
 * "-t 1", ran on OpenMP's default count (QPLIB_8547, a QP of 180 s: the solves' large blocks on 4 threads at "-t 1",
 * ISSUES 950). At most the CPUs the process can keep busy (cpus.h), as the command line */
static _Thread_local int g_qp_nt_old = 0;
void qp_deadline_enter(const QpOpts *o, const QpProb *P) {
    if (g_qp_dl_depth++ == 0) {
#ifdef _OPENMP
        g_qp_nt_old = 0;
        if (o && o->threads > 0 && !omp_in_parallel()) {
            int k = o->threads; const int a = cpus_avail();
            if (a > 0 && k > a && !getenv("BRISK_NOTHREADCAP")) k = a;
            g_qp_nt_old = omp_get_max_threads(); omp_set_num_threads(k);
        }
#endif
        g_qp_env_none = 2;
        g_qp_deadline = o && o->timelimit > 0 ? qp_clock() + o->timelimit : 0;
        const double sz = P ? (double)P->n + P->m + (P->Ap ? P->Ap[P->n] : 0) + (P->Hp ? P->Hp[P->n] : 0) : 0;
        g_qp_ftz_set = sz >= 1e5;
        if (g_qp_ftz_set) qp_ftz_enter();
    }
}
void qp_deadline_leave(void) {
    if (g_qp_dl_depth > 0 && --g_qp_dl_depth == 0) {
        g_qp_env_none = 0; g_qp_deadline = 0; if (g_qp_ftz_set) qp_ftz_leave(); g_qp_ftz_set = 0;
#ifdef _OPENMP
        if (g_qp_nt_old > 0) omp_set_num_threads(g_qp_nt_old);
        g_qp_nt_old = 0;
#endif
    }
}
int qp_time_up(void) { return g_qp_deadline > 0 && qp_clock() > g_qp_deadline; }
/* (1 November 2026, the SOCP developer; the owner's QP benchmark, audit A1 and A15) the data of a QP or QCQP checked once
 * at each entry (the one-shot call, the persistent model, the lean route; the file reader's numbers by qpio.c): the
 * sizes, the column structures (pointers from 0, nondecreasing, row indices in range; a triangle's entries on or below
 * the diagonal), every coefficient finite (H, A, c, c0, the quadratic rows' entries), and no bound NaN (an infinite bound
 * is a missing side). 0, or QP_INPUT with the reason in msg. A NaN cost had given OPTIMAL with a NaN x */
static int qp_csc_ok(int n, int m, const int *p, const int *ix, const double *v, int lower, const char *what, char *msg, size_t nmsg, long *nsub) {
    long ns = 0;         /* (27 November 2026) the entries below the smallest normal number counted in the same pass (qp_solve_body0) */
    /* (10 December 2026) a first pass without a branch an entry (|v| <= DBL_MAX: finite), the pass below, which names the
     * fault, only when it finds one (a dense lower triangle of 64 variables: 2.3 against 0.7 microseconds) */
    if (p[0] == 0) {
        int bad = 0;
        for (int j = 0; j < n && !bad; j++) {
            const int q0 = p[j], q1 = p[j + 1], lo = lower ? j : 0; bad |= q1 < q0;
            for (int q = q0; q < q1; q++) { const int r = ix[q]; const double a = fabs(v[q]);
                bad |= (r < lo) | (r >= m) | !(a <= 1.7976931348623157e308); ns += (a != 0) & (a < 2.2250738585072014e-308); }
        }
        if (!bad) { *nsub = ns; return 1; }
        ns = 0;
    }
    if (p[0] != 0) { snprintf(msg, nmsg, "%s: the column pointers do not start at 0", what); return 0; }
    for (int j = 0; j < n; j++) {
        if (p[j + 1] < p[j]) { snprintf(msg, nmsg, "%s: the column pointers decrease at column %d", what, j + 1); return 0; }
        for (int q = p[j]; q < p[j + 1]; q++) {
            if (ix[q] < 0 || ix[q] >= m || (lower && ix[q] < j)) { snprintf(msg, nmsg, "%s: the entry %d of column %d has row index %d %s", what, q, j + 1, ix[q], lower && ix[q] >= 0 && ix[q] < j ? "(above the diagonal: the lower triangle is expected)" : "(out of range)"); return 0; }
            if (!isfinite(v[q])) { snprintf(msg, nmsg, "%s: the entry in row %d, column %d is %s", what, ix[q] + 1, j + 1, isnan(v[q]) ? "NaN" : "infinite"); return 0; }
            ns += v[q] != 0 && fabs(v[q]) < 2.2250738585072014e-308;
        }
    }
    *nsub = ns;
    return 1;
}
static int qp_input_check_sub(const QpProb *P, char *msg, size_t nmsg, long *sa, long *sh) {
    *sa = *sh = 0;
    const int n = P->n, m = P->m;
    if (n < 0 || m < 0) { snprintf(msg, nmsg, "negative sizes (n = %d, m = %d)", n, m); return QP_INPUT; }
    if (P->Hp && !qp_csc_ok(n, n, P->Hp, P->Hi, P->Hx, 1, "the objective's quadratic part H", msg, nmsg, sh)) return QP_INPUT;
    if (m > 0 && !P->Ap) { snprintf(msg, nmsg, "%d rows but no constraint matrix", m); return QP_INPUT; }
    if (P->Ap && !qp_csc_ok(n, m, P->Ap, P->Ai, P->Ax, 0, "the constraint matrix A", msg, nmsg, sa)) return QP_INPUT;
    if (!isfinite(P->c0)) { snprintf(msg, nmsg, "the objective's constant is %s", isnan(P->c0) ? "NaN" : "infinite"); return QP_INPUT; }
    for (int j = 0; j < n; j++) {
        if (P->c && !isfinite(P->c[j])) { snprintf(msg, nmsg, "the cost of variable %d is %s", j + 1, isnan(P->c[j]) ? "NaN" : "infinite"); return QP_INPUT; }
        if ((P->xl && isnan(P->xl[j])) || (P->xu && isnan(P->xu[j]))) { snprintf(msg, nmsg, "a bound of variable %d is NaN", j + 1); return QP_INPUT; }
    }
    for (int i = 0; i < m; i++)
        if ((P->rl && isnan(P->rl[i])) || (P->ru && isnan(P->ru[i]))) { snprintf(msg, nmsg, "a bound of row %d is NaN", i + 1); return QP_INPUT; }
    for (int k = 0; k < P->nqc; k++) {
        if (P->qrow[k] < 0 || P->qrow[k] >= m) { snprintf(msg, nmsg, "quadratic constraint %d names row %d (out of range)", k + 1, P->qrow[k] + 1); return QP_INPUT; }
        for (int q = P->qs[k]; q < P->qs[k + 1]; q++) {
            if (P->qi[q] < 0 || P->qi[q] >= n || P->qj[q] < 0 || P->qj[q] >= n) { snprintf(msg, nmsg, "quadratic constraint %d: an entry's index is out of range", k + 1); return QP_INPUT; }
            if (!isfinite(P->qv[q])) { snprintf(msg, nmsg, "quadratic constraint %d: the entry (%d, %d) is %s", k + 1, P->qi[q] + 1, P->qj[q] + 1, isnan(P->qv[q]) ? "NaN" : "infinite"); return QP_INPUT; }
        }
    }
    return 0;
}
int qp_input_check(const QpProb *P, char *msg, size_t nmsg) { long sa, sh; return qp_input_check_sub(P, msg, nmsg, &sa, &sh); }
static int qp_input_refuse(const QpProb *P, QpRes *R, const char *msg) {
    memset(R, 0, sizeof(*R));
    R->x = calloc((size_t)(P->n > 0 ? P->n : 0) + 1, sizeof(double)); R->y = calloc((size_t)(P->m > 0 ? P->m : 0) + 1, sizeof(double)); R->z = calloc((size_t)(P->n > 0 ? P->n : 0) + 1, sizeof(double));
    fprintf(stderr, "brisk: invalid problem data: %s\n", msg);
    R->status = QP_INPUT; return R->status;
}
/* (1 November 2026, the SOCP developer; the owner's QP benchmark, the large mass-spring MPC plants) entries of H and A below
 * the smallest normal double (2.2e-308, subnormal numbers) are zero for every purpose: their product with any variable
 * within the bounds' range (1e20) is below 1e-287, far below the rounding of any row or column with a normal entry; but
 * arithmetic on them is slow (each operation a microcode assist on x86) and the factorizations' fill spreads them. The
 * exact zero-order hold of a stiff spring chain gives them (the 128-mass plant: 276,960 in its dynamics matrix; BRISK's
 * solve 80 s, 31 s with the processor flushing them to zero). Dropped in place from a column structure; returns the count */
long qp_csc_drop_subnormal(int n, int *p, int *ix, double *v) {
    long nd = 0, w = 0;
    for (int j = 0; j < n; j++) {
        const int a = p[j], b = p[j + 1]; p[j] = (int)w;
        for (int q = a; q < b; q++) { if (v[q] != 0 && fabs(v[q]) < 2.2250738585072014e-308) { nd++; continue; } ix[w] = ix[q]; v[w] = v[q]; w++; }
    }
    p[n] = (int)w;
    return nd;
}
static int qp_solve_body(const QpProb *P, const QpOpts *o, QpRes *R, int pre);
/* sa, sh: the entries of A and H below the smallest normal number, counted by the data check (qp_input_check_sub) */
static int qp_solve_body0(const QpProb *P, const QpOpts *o, QpRes *R, long sa, long sh) {
    if (sa == 0 && sh == 0) return qp_solve_body(P, o, R, 1);
    QpProb C = *P; int *ap = NULL, *ai = NULL, *hp = NULL, *hi = NULL; double *ax = NULL, *hx = NULL;
    if (sa) {
        const long nz = P->Ap[P->n];
        ap = brisk_try_malloc(sizeof(int) * ((size_t)P->n + 1)); ai = brisk_try_malloc(sizeof(int) * ((size_t)nz + 1)); ax = brisk_try_malloc(sizeof(double) * ((size_t)nz + 1));
        if (ap && ai && ax) { memcpy(ap, P->Ap, sizeof(int) * ((size_t)P->n + 1)); memcpy(ai, P->Ai, sizeof(int) * (size_t)nz); memcpy(ax, P->Ax, sizeof(double) * (size_t)nz); qp_csc_drop_subnormal(P->n, ap, ai, ax); C.Ap = ap; C.Ai = ai; C.Ax = ax; }
    }
    if (sh) {
        const long nz = P->Hp[P->n];
        hp = brisk_try_malloc(sizeof(int) * ((size_t)P->n + 1)); hi = brisk_try_malloc(sizeof(int) * ((size_t)nz + 1)); hx = brisk_try_malloc(sizeof(double) * ((size_t)nz + 1));
        if (hp && hi && hx) { memcpy(hp, P->Hp, sizeof(int) * ((size_t)P->n + 1)); memcpy(hi, P->Hi, sizeof(int) * (size_t)nz); memcpy(hx, P->Hx, sizeof(double) * (size_t)nz); qp_csc_drop_subnormal(P->n, hp, hi, hx); C.Hp = hp; C.Hi = hi; C.Hx = hx; }
    }
    if (o->verbose > 1) qp_printf("%ld entries of A and %ld of H below the smallest normal number (2.2e-308) dropped\n", sa, sh);
    const int st = qp_solve_body(&C, o, R, 1);
    free(ap); free(ai); free(ax); free(hp); free(hi); free(hx);
    return st;
}
int qp_solve(const QpProb *P, const QpOpts *o, QpRes *R) {
    long sa, sh;
    { char msg[200]; if (qp_input_check_sub(P, msg, sizeof msg, &sa, &sh)) return qp_input_refuse(P, R, msg); }
    QpOpts od; if (!o) { qp_default_opts(&od); o = &od; }
    qp_deadline_enter(o, P);
    const int st = qp_solve_body0(P, o, R, sa, sh);
    qp_deadline_leave();
    return st;
}
int qp_dn_applies(const QpProb *P);
int qp_solve_dualnewton(const QpProb *P, const QpOpts *o, QpRes *R, double frac, double *wipm_out, double *wused);
typedef struct QpFrc QpFrc;
QpFrc *qpfrc_presolve(const QpProb *P, QpProb *P5, int *nforce, int *nfix);
void qpfrc_postsolve(const QpFrc *F, const QpProb *P, const double *x5, const double *y5, const double *z5, double *x, double *y, double *z);
void qpfrc_free(QpFrc *F);
/* (29 November 2026) set by the command line's default log: its Method line, printed where the method is chosen, after the
 * presolve, so that it names the method that runs on the problem it is given */
int g_qpmeth = 0;
static void qp_meth_line(int m) {
    if (g_qpmeth) printf("Method:   %s\n", m == QP_METHOD_PRESOLVE ? "presolve (forcing rows fix every variable at a bound)"
                         : m == QP_METHOD_DUALNEWTON ? "QP dual Newton method (Newton's method on the dual of the equality rows)"
                         : m == QP_METHOD_ACTIVESET ? "QP active-set method (the dual method of Goldfarb and Idnani)" : "QP interior-point method");
}
static int qp_solve_body(const QpProb *P, const QpOpts *o, QpRes *R, int pre) {
    /* (29 November 2026, the QP developer) the forcing rows first (qpdbl.c, qpfrc_presolve: a row whose activity bound over
     * the columns' bounds meets its own bound fixes its columns), before the method is chosen: the reduced problem is solved
     * by the same choice, and nothing is solved when no column is left. When the reduced solve is not optimal, or the
     * mapped point misses the tolerance on the problem as given, the problem as given is solved */
    if (pre && P->nqc == 0) {
        static int stf_ = -1; if (stf_ < 0) stf_ = qp_getenv("BRISK_QPSTAMP") != NULL;
        const double tq0_ = qp_clock(); QpProb P5; int nfr = 0, nfx = 0; QpFrc *F = qpfrc_presolve(P, &P5, &nfr, &nfx);
        if (stf_) fprintf(stderr, "[qp stamp: the forcing rows %.4f s]\n", qp_clock() - tq0_);
        if (F && P->Hp && P->Hp[P->n] > 0 && qp_convex_exact(P)) {
            /* (a forcing row may fix a column of H's non-convex part, so that the reduced QP is convex: the problem as given
             * is tested first, and refused as without the presolve; a convex H has convex principal parts, so the reduced
             * solve then never refuses) */
            qp_prob_free(&P5); qpfrc_free(F); memset(R, 0, sizeof(*R));
            R->x = brisk_try_calloc((size_t)P->n + 1, sizeof(double)); R->y = brisk_try_calloc((size_t)P->m + 1, sizeof(double)); R->z = brisk_try_calloc((size_t)P->n + 1, sizeof(double));
            R->status = QP_INPUT; return R->status;
        }
        if (F) {
            const double t0f = tq0_;
            if (o->verbose) qp_printf("presolve: %d forcing rows fix %d columns at their bounds (columns %d -> %d, rows %d -> %d)\n", nfr, nfx, P->n, P5.n, P->m, P5.m);
            QpRes R5; memset(&R5, 0, sizeof R5); int st5;
            if (P5.n == 0) { st5 = R5.status = QP_OPTIMAL; R5.x = calloc(1, sizeof(double)); R5.y = brisk_try_calloc((size_t)P5.m + 1, sizeof(double)); R5.z = calloc(1, sizeof(double)); }
            else st5 = qp_solve_body(&P5, o, &R5, 0);   /* (the presolve ran to its fixed point: not again) */
            int ok = 0;
            memset(R, 0, sizeof *R);
            if (st5 == QP_OPTIMAL && R5.x && R5.y && R5.z) {
                R->x = brisk_try_calloc((size_t)P->n + 1, sizeof(double)); R->y = brisk_try_calloc((size_t)P->m + 1, sizeof(double)); R->z = brisk_try_calloc((size_t)P->n + 1, sizeof(double));
                if (R->x && R->y && R->z) {
                    const double tq1_ = qp_clock(); qpfrc_postsolve(F, P, R5.x, R5.y, R5.z, R->x, R->y, R->z);
                    const double tq2_ = qp_clock(); double e1, e2, e3; qp_errors(P, R->x, R->y, R->z, &e1, &e2, &e3);
                    if (qp_getenv("BRISK_QPSTAMP")) fprintf(stderr, "[qp stamp: the forcing rows' postsolve %.4f s, the errors %.4f s]\n", tq2_ - tq1_, qp_clock() - tq2_);
                    const double tol = o->tol > 0 ? o->tol : 1e-8;
                    if (e1 <= tol && e2 <= tol && e3 <= tol) {
                        ok = 1; R->status = QP_OPTIMAL; R->pres = e1; R->dres = e2; R->gap = e3; R->obj = qp_objective(P, R->x);
                        R->iter = R5.iter; R->time = qp_clock() - t0f; R->resolves = R5.resolves; R->t_first = R5.t_first;
                        R->method = P5.n == 0 ? QP_METHOD_PRESOLVE : R5.method; R->t_as = R5.t_as;
                        if (P5.n == 0) qp_meth_line(QP_METHOD_PRESOLVE);
                    } else if (o->verbose) qp_printf("presolve: the mapped point misses the tolerance on the problem as given (primal %.1e, dual %.1e, gap %.1e): solved as given\n", e1, e2, e3);
                }
            }
            if (!ok) qp_res_free(R);
            qp_res_free(&R5); qp_prob_free(&P5); qpfrc_free(F);
            if (ok) return R->status;
        }
    }
    /* (28 October 2026, the SOCP developer) the default choice's active-set method first, before the exact test of
     * convexity: when H's Cholesky factor exists (positive definite, eps = 0) it proves the convexity the test checks (a
     * positive definite H has a positive diagonal); the test, which allocates and sorts H's entries, was a part of the solve
     * of a small QP (the owner's independent QP benchmark: QPs of 10 to 64 variables solved in tens of microseconds). For a
     * semidefinite H the active-set method runs the test itself before its proximal-point loop (as_solve_body), and a model
     * that eliminates equality rows runs it when it is made; so a result (st >= 0) has passed it. Every other route takes the
     * test first, as before */
    /* (29 November 2026, the QP developer) a strictly convex separable QP with equality rows (H diagonal and positive, every
     * row an equation): the dual Newton method first (qpdn.c), within a budget, a fraction of the interior-point method's
     * estimated work; when it stops, the usual choice below solves the problem. BRISK_QPDN: that fraction (0: off; below 0:
     * no budget, a test) */
    if (P->nqc == 0 && o->method == QP_METHOD_AUTO) {
        static double dnf = -1e300; if (dnf == -1e300) { const char *e = qp_getenv("BRISK_QPDN"); dnf = e ? atof(e) : 0.5; }
        static int big_ = -1; if (big_ < 0) { const char *e = qp_getenv("BRISK_QPDNBIG"); big_ = e ? atoi(e) : 0; }
        /* (beyond 128 rows the steps' factorization is the interior-point method's own, and the method is not tried: it
         * pays when it needs fewer steps than that method's iterations, which is not known before; BRISK_QPDNBIG=1: a test) */
        if (dnf != 0 && (P->m <= 128 || big_) && qp_dn_applies(P)) {
            static int dbg_ = -1; if (dbg_ < 0) dbg_ = qp_getenv("BRISK_QPDNDBG") != NULL;
            double wi_ = 0, wu_ = 0; const double td0_ = dbg_ ? qp_clock() : 0;
            const int st = qp_solve_dualnewton(P, o, R, dnf, &wi_, &wu_);
            if (dbg_) fprintf(stderr, "[dual Newton: %s, %d steps, work %.3g, the interior-point estimate %.3g, %.3f ms]\n", st == QP_OPTIMAL ? "optimal" : "stopped", R->iter, wu_, wi_, 1e3 * (qp_clock() - td0_));
            if (st == QP_OPTIMAL) { qp_meth_line(QP_METHOD_DUALNEWTON); R->method = QP_METHOD_DUALNEWTON; return st; }
        }
    }
    int proven = 0; double t_as = 0;
    if (P->nqc == 0 && o->method == QP_METHOD_AUTO) {
        double wipm = 0;
        if (as_small(P, &wipm, NULL)) {
            qp_meth_line(QP_METHOD_ACTIVESET);
            const int st = qp_solve_activeset_budget(P, o, R, wipm);
            if (st == QP_OPTIMAL) { R->method = QP_METHOD_ACTIVESET; return st; }
            if (st >= 0) {
                proven = 1;
                t_as = R->time > 0 ? R->time : 1e-9;
                if (o->verbose) qp_printf("the active-set method ended %s: the interior-point method solves the problem\n", qp_status_name(st));
                qp_res_free(R);
            }
        }
    }
    struct timespec tcv0_; const int cvdbg_ = qp_getenv("BRISK_QPSTAMP") != NULL; if (cvdbg_) clock_gettime(CLOCK_MONOTONIC, &tcv0_);
    const int notcvx_ = !proven && qp_convex_exact(P);
    if (cvdbg_) { struct timespec t1_; clock_gettime(CLOCK_MONOTONIC, &t1_); fprintf(stderr, "[qp stamp: the convexity test %.3f ms]\n", 1e3 * (t1_.tv_sec - tcv0_.tv_sec) + 1e-6 * (t1_.tv_nsec - tcv0_.tv_nsec)); }
    if (notcvx_) {
        memset(R, 0, sizeof(*R));
        R->x = calloc((size_t)P->n + 1, sizeof(double)); R->y = calloc((size_t)P->m + 1, sizeof(double)); R->z = calloc((size_t)P->n + 1, sizeof(double));
        R->status = QP_INPUT; return R->status;
    }
    if (P->nqc > 0) return qcqp_solve(P, o, R);
    if (o->method == QP_METHOD_ACTIVESET) { qp_meth_line(QP_METHOD_ACTIVESET); const int st = qp_solve_activeset(P, o, R); R->method = QP_METHOD_ACTIVESET; return st; }
    if (!proven) qp_meth_line(QP_METHOD_IPM);
    const int st = qp_solve_ipm_dbl(P, o, R);
    R->method = QP_METHOD_IPM; R->t_as = t_as;
    return st;
}

/* (22 October 2026) certificates of infeasibility read off a point, for an iteration whose iterates diverge.
 * Primal infeasibility (Farkas): multipliers (y, z) with A'y + z = 0, the right sign at each finite bound and zero at an
 * infinite one, and the bound value sum_i y_i (rl_i or ru_i) + sum_j z_j (xl_j or xu_j) > 0; returned: that value over
 * the size of (y, z), and the residual |A'y + z| (plus the wrong-sign parts) over the same size (pinf_val, pinf_res).
 * Dual infeasibility (unboundedness): a direction d = x / |x| with H d = 0, c'd < 0 and d in the recession cone of the
 * constraints (A d >= 0 where only rl is finite, <= 0 where only ru is, = 0 where both are; likewise for the bounds);
 * returned: -c'd and the largest violation of those conditions (|H d| included), each relative (dinf_val, dinf_res). */
/* (24 October 2026, the SOCP developer) a proof of primal infeasibility from multipliers (y, z) of any size: with the
 * multipliers of sides that have no finite bound set to 0 (still multipliers), every x with rl <= Ax <= ru and
 * xl <= x <= xu gives r'x >= val for r = A'y + z and val = sum of y_i times the side it bounds (rl_i for y_i > 0, ru_i for
 * y_i < 0) plus the same for z; and r'x <= sum_j max(r_j xl_j, r_j xu_j) over the box. A value above that maximum (by more
 * than the rounding of the sums) proves that no such x exists. Exact where the bounds that r needs are finite (every
 * column of r_j != 0); no threshold on the multipliers' growth (the iterates of an infeasible QP whose variables are all
 * bounded grow slowly: BCTRLI_200, QP, 130 iterations to the growth test, MOSEK 7). 1: proven */
int qp_farkas_proof(const QpProb *P, const double *y, const double *z) {
    const int n = P->n, m = P->m;
    double *r = brisk_try_calloc((size_t)n + 1, sizeof(double));
    if (!r) return 0;
    double val = 0, mag = 0;
    for (int j = 0; j < n; j++) {
        double zj = z[j];
        if (zj > 0 && !fin(P->xl[j])) zj = 0;
        if (zj < 0 && !fin(P->xu[j])) zj = 0;
        if (zj > 0) { val += zj * P->xl[j]; mag += fabs(zj * P->xl[j]); }
        if (zj < 0) { val += zj * P->xu[j]; mag += fabs(zj * P->xu[j]); }
        r[j] = zj;
    }
    for (int i = 0; i < m; i++) {
        double yi = y[i];
        if (yi > 0 && !fin(P->rl[i])) yi = 0;
        if (yi < 0 && !fin(P->ru[i])) yi = 0;
        if (yi == 0) continue;
        const double side = yi > 0 ? P->rl[i] : P->ru[i];
        val += yi * side; mag += fabs(yi * side);
    }
    double smax = 0; int box0 = 1;
    for (int j = 0; j < n && box0; j++) box0 = !(P->xl[j] > 0) && !(P->xu[j] < 0);
    for (int j = 0; j < n; j++) {
        double a = 0, aa = 0;
        for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) {
            const int i = P->Ai[p]; double yi = y[i];
            if (yi > 0 && !fin(P->rl[i])) yi = 0;
            if (yi < 0 && !fin(P->ru[i])) yi = 0;
            a += P->Ax[p] * yi; aa += fabs(P->Ax[p] * yi);
        }
        r[j] += a;
        /* (27 November 2026) r_j is final here, and smax, the largest r'x over the box, takes its term in the order it
         * did after the loop: a sign that needs an infinite bound fails the test at once, and so does a sum that has
         * reached val where every box contains 0 (each term is then at least 0), without the products of the columns
         * left (an iterate of a feasible problem: the common case) */
        if (r[j] > 0) { if (!fin(P->xu[j])) { free(r); return 0; } smax += r[j] * P->xu[j]; }
        else if (r[j] < 0) { if (!fin(P->xl[j])) { free(r); return 0; } smax += r[j] * P->xl[j]; }
        if (box0 && smax >= val) { free(r); return 0; }
        const double bnd = fmax(fin(P->xl[j]) ? fabs(P->xl[j]) : 0, fin(P->xu[j]) ? fabs(P->xu[j]) : 0);
        mag += (aa + fabs(z[j])) * bnd;
    }
    const int ok = 1;
    free(r);
    /* (the margin: the sums' rounding, at most a few units in the last place of their terms' magnitude per term; taken
     * as 1e-10 of it, far above that and far below a certificate's value) */
    return ok && val - smax > 1e-10 * (mag + fabs(val) + fabs(smax)) && val - smax > 0;
}

void qp_infeas_measures(const QpProb *P, const double *x, const double *y, const double *z,
                        double *pinf_val, double *pinf_res, double *dinf_val, double *dinf_res) {
    const int n = P->n, m = P->m;
    double sy = 0; for (int i = 0; i < m; i++) sy = fmax(sy, fabs(y[i])); for (int j = 0; j < n; j++) sy = fmax(sy, fabs(z[j]));
    double val = 0, res = 0;
    if (sy > 0) {
        for (int i = 0; i < m; i++) {
            if (y[i] > 0) { if (fin(P->rl[i])) val += y[i] * P->rl[i]; else res = fmax(res, y[i]); }
            if (y[i] < 0) { if (fin(P->ru[i])) val += y[i] * P->ru[i]; else res = fmax(res, -y[i]); }
        }
        for (int j = 0; j < n; j++) {
            if (z[j] > 0) { if (fin(P->xl[j])) val += z[j] * P->xl[j]; else res = fmax(res, z[j]); }
            if (z[j] < 0) { if (fin(P->xu[j])) val += z[j] * P->xu[j]; else res = fmax(res, -z[j]); }
        }
        for (int j = 0; j < n; j++) { double a = z[j]; for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) a += P->Ax[p] * y[P->Ai[p]]; res = fmax(res, fabs(a)); }
        val /= sy; res /= sy;
    }
    *pinf_val = val; *pinf_res = res;
    double sx = 0; for (int j = 0; j < n; j++) sx = fmax(sx, fabs(x[j]));
    double dv = 0, dr = 0;
    if (sx > 0) {
        double *hd = calloc((size_t)n + 1, sizeof(double)), *ad = calloc((size_t)m + 1, sizeof(double));
        qp_hmul(P, x, hd);
        for (int j = 0; j < n; j++) { dv -= P->c[j] * x[j] / sx; dr = fmax(dr, fabs(hd[j]) / sx); }
        for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) ad[P->Ai[p]] += P->Ax[p] * x[j];
        for (int i = 0; i < m; i++) {
            const double a = ad[i] / sx;
            if (fin(P->rl[i]) && a < 0) dr = fmax(dr, -a);
            if (fin(P->ru[i]) && a > 0) dr = fmax(dr, a);
        }
        for (int j = 0; j < n; j++) {
            const double a = x[j] / sx;
            if (fin(P->xl[j]) && a < 0) dr = fmax(dr, -a);
            if (fin(P->xu[j]) && a > 0) dr = fmax(dr, a);
        }
        free(hd); free(ad);
    }
    *dinf_val = dv; *dinf_res = dr;
}
/* the size of the data (bounds, right-hand sides, cost): for the certificates' test of divergence */
double qp_scale_of(const QpProb *P) {
    double s = 0;
    for (int i = 0; i < P->m; i++) { if (fin(P->rl[i])) s = fmax(s, fabs(P->rl[i])); if (fin(P->ru[i])) s = fmax(s, fabs(P->ru[i])); }
    for (int j = 0; j < P->n; j++) { s = fmax(s, fabs(P->c[j])); if (fin(P->xl[j])) s = fmax(s, fabs(P->xl[j])); if (fin(P->xu[j])) s = fmax(s, fabs(P->xu[j])); }
    return s;
}
/* the cost's size, max |c_j| */
double qp_cost_scale(const QpProb *P) { double s = 0; for (int j = 0; j < P->n; j++) s = fmax(s, fabs(P->c[j])); return s; }
/* (8 December 2026, the C library's audit, ISSUES 978) after a solve ended by an abort (main.c, abort_reset): the deadline's
 * depth and the call's settings put back as qp_deadline_leave leaves them (a depth left above zero kept the next solve's time
 * limit unset), and OpenBLAS's count given back (blas_one.h) */
void qp_abort_reset(void) { g_qp_dl_depth = 0; g_qp_env_none = 0; g_qp_deadline = 0; g_qp_ftz_set = 0; blas_one_abort(); }
