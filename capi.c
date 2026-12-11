/* capi.c - BRISK 4.37: a flat C interface for foreign-function callers (Julia's ccall,
 * Python's ctypes, ...), built into the shared library libbrisk (make libbrisk).
 *
 * Only plain C types cross the boundary: the problem is the numbers of an SDPA sparse file
 * (brisk_solve_data) or a file name (brisk_solve_file), options are command-line strings,
 * and the result is an opaque handle read through accessor functions, so a caller never
 * depends on the layout of BriskResult.
 *
 *   BriskResult *r = brisk_result_new();
 *   const char *opts[] = { "-acc", "high" };
 *   int rc = brisk_solve_data(m, nblk, bs, c, nnz, mat, blk, i, j, v, 2, opts, r);
 *   brisk_result_status(r), brisk_result_y(r), brisk_result_X(r, k), ...
 *   brisk_result_delete(r);
 *
 * Conventions are those of the command line (brisk.h): (P) min <C,X> s.t. <A_i,X> = b_i,
 * X in K; (D) max b'y s.t. C - sum y_i A_i = Z in K, with C = -F0, A_i = F_i, b = c. The SDPA
 * primal variable is x = -y. X and Z blocks are n x n column-major (SDP) or n (LP).
 *
 * Threads: the solver has process-wide state, so one solve runs at a time in a process; every entry point that runs the
 * solver takes a process-wide lock and a call from another thread waits (parallel solves need separate processes). The
 * result accessors and brisk_result_delete take no lock; brisk_interrupt reaches a running solve from any thread.
 * Failures: no call ends the host process. A solve that fails (out of memory, on any thread) returns an error code and
 * gives back the memory and files it held; a model whose call failed refuses later calls and is freed by its destroy.
 * What a result holds: brisk_result_primal_kind (0 none, 1 a point, 2 a ray) and brisk_result_dual_kind (0 none, 1 a
 * dual point, 2 a Farkas certificate). The solution accessors (sx, X, y, sz, Z) give points only, NULL otherwise; a ray
 * through brisk_result_ray_sx / ray_X, a Farkas certificate through brisk_result_farkas_y / farkas_sz / farkas_Z, each
 * checked on the data before it is returned. brisk_result_dobj is measured from the dual point, NaN without one.
 * Arguments: code 1 for invalid options (NULL with nopt > 0), 2 for invalid data (NULL arrays with entries, bad sizes). */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define BRISK_NO_IO_MACROS
#include "brisk.h"
#include "sedumi.h"
#include "qp.h"
#include "socpmodel.h"
#include "lpio.h"
int brisk_run_qp(const QpProb *P, int argc, char **argv, BriskResult *res);
int brisk_run_lp(const LpProb *P, int argc, char **argv, BriskResult *res);

#if defined(__GNUC__)
#define BRISK_API __attribute__((visibility("default")))
#else
#define BRISK_API
#endif

/* ---- output ------------------------------------------------------------------------ */
static int g_out_mode = 0;                                  /* 0 stdout/stderr, 1 silent (errors only), 2 callback */
static int (*g_out_cb)(const char *s, int is_err) = NULL;
static pthread_t g_caller;                                  /* the thread inside brisk_solve_* */

static int capi_print(const char *s, int is_err) {
    /* the callback only on the caller's thread (a runtime such as Julia's must not be
     * entered from a solver worker thread); anything else goes to stdout/stderr */
    if (g_out_mode == 2 && g_out_cb && pthread_equal(pthread_self(), g_caller)) return g_out_cb(s, is_err);
    if (g_out_mode == 1 && !is_err) return 0;
    FILE *f = is_err ? stderr : stdout;
    fputs(s, f);
    return 0;
}

/* mode 0: printed output to the C stdout/stderr (flushed after each solve); 1: nothing but
 * error messages; 2: every piece of output to cb(s, is_err), called only from the thread
 * that called brisk_solve_* (output from any other thread goes to stdout/stderr) */
BRISK_API void brisk_set_output(int mode, int (*cb)(const char *s, int is_err)) { BRISK_API_GUARD();
    g_out_mode = mode;
    g_out_cb = cb;
}

BRISK_API const char *brisk_version(void) { return BRISK_VERSION; }

/* ---- results ----------------------------------------------------------------------- */
BRISK_API BriskResult *brisk_result_new(void) {
    BriskResult *r = calloc(1, sizeof(BriskResult));
    if (r) r->status = -1;
    return r;
}
BRISK_API void brisk_result_delete(BriskResult *r) {
    if (!r) return;
    brisk_result_free(r);
    free(r);
}
BRISK_API int brisk_result_status(const BriskResult *r) { return r ? r->status : -1; }
BRISK_API const char *brisk_result_status_str(const BriskResult *r) { return r && r->status >= 0 ? r->status_str : "NOT SOLVED"; }
BRISK_API int brisk_result_exit_code(const BriskResult *r) { return r ? r->exit_code : -1; }
BRISK_API int brisk_result_iterations(const BriskResult *r) { return r ? r->iters : 0; }
BRISK_API int brisk_result_m(const BriskResult *r) { return r ? r->m : 0; }
BRISK_API int brisk_result_nblk(const BriskResult *r) { return r ? r->nblk : 0; }
BRISK_API int brisk_result_blocksize(const BriskResult *r, int k) { return r && r->bs && k >= 0 && k < r->nblk ? r->bs[k] : 0; }
BRISK_API double brisk_result_pobj(const BriskResult *r) { return r ? r->pobj : 0; }
BRISK_API double brisk_result_dobj(const BriskResult *r) { return r ? r->dobj : 0; }
BRISK_API double brisk_result_time(const BriskResult *r) { return r ? r->time : 0; }
BRISK_API int brisk_result_have_x(const BriskResult *r) { return r ? r->have_x : 0; }
/* DIMACS errors 1..6 on the data as given (err[0..5]) */
BRISK_API void brisk_result_dimacs(const BriskResult *r, double *err) {
    for (int e = 0; e < 6; e++) err[e] = r ? r->err[e + 1] : 0;
}
/* 4.37 bound mode (-bound p|d): out = { value, resid, lammin, valid, certified, rigorous }
 * (6 doubles; rigorous: the -certify bound, NaN when not run); returns the side (0 none,
 * 1 p: an upper bound <C,X>, 2 d: a lower bound b'y) */
BRISK_API int brisk_result_bound(const BriskResult *r, double *out) {
    if (!r) return 0;
    if (out) { out[0] = r->bound_value; out[1] = r->bound_resid; out[2] = r->bound_lammin; out[3] = r->bound_valid; out[4] = r->bound_certified; out[5] = r->bound_rigorous; }
    return r->bound_side;
}
BRISK_API int brisk_result_bound_side(const BriskResult *r) { return r ? r->bound_side : 0; }
/* bound mode per side (-bound p|d|pd; side 1 p: an upper bound <C,X>, 2 d: a lower bound b'y):
 * out = { value, resid, lammin, valid, certified, rigorous } (6 doubles; only a certified one is a
 * bound, rigorous is NaN otherwise); returns 2 when the side was asked for and has a certificate,
 * 1 when it was asked for without one, 0 when it was not asked for */
BRISK_API int brisk_result_bound_of(const BriskResult *r, int side, double *out) {
    if (!r || side < 1 || side > 2) return 0;
    const int s = side - 1;
    if (out) { out[0] = r->bnd[s].value; out[1] = r->bnd[s].resid; out[2] = r->bnd[s].lammin; out[3] = r->bnd[s].valid; out[4] = r->bnd[s].certified; out[5] = r->bnd[s].rigorous; }
    return r->bnd[s].asked ? 1 + r->bnd[s].have : 0;
}
BRISK_API const char *brisk_result_bound_src(const BriskResult *r, int side) { return r && side >= 1 && side <= 2 ? r->bnd[side - 1].src : ""; }
/* the certificates (pointers into the result): block k of the X of side p (as X; NULL when
 * absent), the y of side d (m), and for a problem in SeDuMi format the x of side p (sn) */
BRISK_API const double *brisk_result_bound_X(const BriskResult *r, int k) {
    return r && r->bnd[0].X && k >= 0 && k < r->nblk ? r->bnd[0].X[k] : NULL;
}
BRISK_API const double *brisk_result_bound_y(const BriskResult *r) { return r ? r->bnd[1].y : NULL; }
BRISK_API const double *brisk_result_bound_sx(const BriskResult *r) { return r ? r->bnd[0].sx : NULL; }
/* 4.37: re-solves run and their time (s) */
BRISK_API int brisk_result_resolves(const BriskResult *r, double *t) { if (t) *t = r ? r->t_resolves : 0; return r ? r->n_resolves : 0; }
/* 4.37: the likely cause of a result that misses the tolerance ("" when none) */
BRISK_API const char *brisk_result_cause(const BriskResult *r) { return r ? r->cause : ""; }

/* (8 December 2026, ISSUES 978: rays and Farkas certificates went out through the solution's accessors, with have_x = 1, some
 * of them wrong, and dobj was a copy of pobj on the LP and QP routes) What a result holds, and its accessors. The primal part
 * (brisk_result_primal_kind): 0 nothing, 1 a point (brisk_result_sx, brisk_result_X), 2 a ray (brisk_result_ray_sx,
 * brisk_result_ray_X): the certificate of dual infeasibility. The dual part (brisk_result_dual_kind): 0 nothing, 1 a dual point
 * (brisk_result_y, brisk_result_sz, brisk_result_Z; brisk_result_have_dual), 2 a Farkas certificate of primal infeasibility
 * (brisk_result_farkas_y, brisk_result_farkas_sz, brisk_result_farkas_Z). Each accessor returns NULL unless the result holds
 * its kind. A certificate is returned only after it was checked on the data as given; a verdict whose certificate fails the
 * check keeps its status, with no certificate. The checks: normalized as below, each violation at most 1e-6 (a row's, and a
 * free or nonnegative entry of -A'y, relative to 1 + the size of its terms; a cone's or a semidefinite block's absolutely).
 *
 * A ray, in the sense of each form:
 *   SDPA form (brisk_solve_data, an SDPA file):   X in K (each block positive semidefinite), <A_i, X> = 0, <C, X> < 0;
 *   SeDuMi form (brisk_solve_sedumi, a MAT-file):  x in K, A x = 0, c'x < 0;
 *   general form (brisk_solve_lp, brisk_solve_qp, brisk_solve_socp, an MPS or QPS file: min c'x + c0 (+ 1/2 x'Hx) s.t.
 *     rl <= A x <= ru, xl <= x <= xu, the cones): c'd < 0 (> 0 for a maximized file: a direction that improves the objective),
 *     H d = 0, (A d)_i >= 0 where rl_i is finite and <= 0 where ru_i is, d_j >= 0 where xl_j is finite and <= 0 where xu_j is,
 *     d in the cones; normalized to |c'd| = 1.
 *   It proves that the problem has no dual point (unbounded when it has a feasible point).
 * A Farkas certificate y, in the sense of each form (independent of the objective's sense):
 *   SDPA form: b'y > 0 and Z = -sum_i y_i A_i positive semidefinite (brisk_result_farkas_Z);
 *   SeDuMi form: b'y > 0 and z = -A'y in K* (brisk_result_farkas_sz);
 *   general form: z = -A'y (brisk_result_farkas_sz), y_i > 0 only where rl_i is finite and < 0 only where ru_i is, z_j > 0 only
 *     where xl_j is finite and < 0 only where xu_j is (on a variable of a cone: the part of z_j that is its bounds' multiplier;
 *     the rest, on each cone, in the dual cone), and the support value sum_i y_i (rl_i if y_i > 0, ru_i if < 0) + sum_j z_j
 *     (xl_j if z_j > 0, xu_j if < 0) > 0; normalized to b'y = 1 or a support value of 1.
 *   It proves that the problem has no feasible point.
 * The SOCP model (brisk_socp_resolve) is the SeDuMi form with bounds on its columns: its Farkas z is the dual cone's part, in
 * K*, and the bounds' multipliers are -A'y - z (column by column), whose support value added to b'y is positive.
 *
 * dobj: the dual objective of the dual point, measured from it (b'y in the SDPA and SeDuMi forms; in the general form
 * c0 + sum_i y_i (rl_i or ru_i) + sum_j z_j (xl_j or xu_j) by the multiplier's sign, with z = c - A'y, less 1/2 x'Hx for a QP;
 * a maximized file's dual point is in the file's sense: c - A'y = z, the signs reversed); NaN when the result holds no dual
 * point. pobj stays the objective of the point (or of the iterate where the status says so). */
BRISK_API int brisk_result_primal_kind(const BriskResult *r) { return r && r->pkind > 0 ? r->pkind : 0; }
BRISK_API int brisk_result_dual_kind(const BriskResult *r) { return r && r->dkind > 0 ? r->dkind : 0; }
BRISK_API int brisk_result_have_dual(const BriskResult *r) { return r && r->dkind == 1; }

/* a problem in SeDuMi format (brisk_solve_sedumi, brisk_solve_file on a MAT-file) and the general forms (brisk_solve_lp,
 * brisk_solve_qp, brisk_solve_socp): n, x (n) and z (n): c - A'y in the SeDuMi form, the bounds' multipliers in the general
 * forms (H x + c - A'y for a QP); y is brisk_result_y. A point only (above) */
BRISK_API int brisk_result_sn(const BriskResult *r) { return r ? r->sn : 0; }
BRISK_API const double *brisk_result_sx(const BriskResult *r) { return r && r->pkind == 1 ? r->sx : NULL; }
BRISK_API const double *brisk_result_sz(const BriskResult *r) { return r && r->dkind == 1 ? r->sz : NULL; }
/* the certificates in these forms: the ray (n), the Farkas y (m) and its z = -A'y (n) (above) */
BRISK_API const double *brisk_result_ray_sx(const BriskResult *r) { return r && r->pkind == 2 ? r->sx : NULL; }
BRISK_API const double *brisk_result_farkas_y(const BriskResult *r) { return r && r->dkind == 2 ? r->y : NULL; }
BRISK_API const double *brisk_result_farkas_sz(const BriskResult *r) { return r && r->dkind == 2 ? r->sz : NULL; }

/* pointers into the result (valid until brisk_result_delete or the next solve with r):
 * y (m), X and Z block k (0-based; n*n column-major or n for LP); NULL when absent. Points only (above) */
BRISK_API const double *brisk_result_y(const BriskResult *r) { return r && r->dkind == 1 ? r->y : NULL; }
BRISK_API const double *brisk_result_X(const BriskResult *r, int k) {
    return r && r->pkind == 1 && r->X && k >= 0 && k < r->nblk ? r->X[k] : NULL;
}
BRISK_API const double *brisk_result_Z(const BriskResult *r, int k) {
    return r && r->dkind == 1 && r->Z && k >= 0 && k < r->nblk ? r->Z[k] : NULL;
}
/* the certificates of the SDPA form: the ray X block k, the Farkas certificate's Z = -sum_i y_i A_i block k (its y:
 * brisk_result_farkas_y) */
BRISK_API const double *brisk_result_ray_X(const BriskResult *r, int k) {
    return r && r->pkind == 2 && r->X && k >= 0 && k < r->nblk ? r->X[k] : NULL;
}
BRISK_API const double *brisk_result_farkas_Z(const BriskResult *r, int k) {
    return r && r->dkind == 2 && r->Z && k >= 0 && k < r->nblk ? r->Z[k] : NULL;
}

/* ---- solving ----------------------------------------------------------------------- */
static char **make_argv(const char *first, int nopt, const char *const *opts, int *argc) {
    char **av = malloc(sizeof(char *) * ((size_t)(nopt > 0 ? nopt : 0) + 3));
    if (!av) return NULL;
    int n = 0;
    av[n++] = "brisk";
    if (first) av[n++] = (char *)first;
    for (int i = 0; i < nopt; i++) av[n++] = (char *)opts[i];
    av[n] = NULL;
    *argc = n;
    return av;
}

/* (8 December 2026, the outside audit, ISSUES 978) the arguments checked at every entry point. The options: nopt >= 0,
 * opts given when nopt > 0, no NULL among them (the code 1, bad options, as the command line's). A matrix by columns: the
 * n + 1 column starts p given, p[0] = 0, nondecreasing, and the rows and values given when there are entries (the rows'
 * range is checked where the matrix is read). */
static int opts_bad(int nopt, const char *const *opts) {
    if (nopt < 0 || (nopt > 0 && !opts)) return 1;
    for (int i = 0; i < nopt; i++) if (!opts[i]) return 1;
    return 0;
}
static int csc_bad(int n, const int *p, const int *i, const double *x) {
    if (!p || p[0] != 0) return 1;
    for (int j = 0; j < n; j++) if (p[j + 1] < p[j]) return 1;
    return p[n] > 0 && (!i || !x);
}

static void finish(void) { fflush(stdout); fflush(stderr); brisk_print_hook = NULL; }

/* 4.37: stop the running solve as if its time limit were reached now: the solve returns the
 * current iterate with status TIME LIMIT (6) and brisk_interrupted() = 1. Async-signal-safe
 * and callable from any thread (a signal handler, a watcher thread); the flag is cleared when
 * the next brisk_solve_* starts.
 * (24 October 2026, the SOCP developer; ISSUES 272) A caller that starts the solve in another thread clears the flag
 * itself before it hands the solve over (brisk_clear_interrupt) and asks the entry points to leave it alone
 * (brisk_set_interrupt_owner(1)): otherwise an interrupt that arrives after the hand-off and before the entry point
 * runs is cleared by it, and the solve runs to its end (Python's test of Ctrl-C hung so, twice on 24 October). */
static int g_stop_owner = 0;          /* 1: the caller clears the flag (brisk_clear_interrupt), the entry points do not */
BRISK_API void brisk_interrupt(void) { brisk_stop_flag = 1; }
BRISK_API int brisk_interrupted(void) { return brisk_stop_flag != 0; }
BRISK_API void brisk_clear_interrupt(void) { brisk_stop_flag = 0; }
BRISK_API void brisk_set_interrupt_owner(int caller) { g_stop_owner = caller != 0; }
#define STOP_RESET() do { if (!g_stop_owner) brisk_stop_flag = 0; } while (0)

/* The return value is the command line's exit code (0 optimal, 10 reduced accuracy, 11/12
 * primal/dual infeasible, 13 iteration limit, 14 numerical difficulties, 15 time limit;
 * 1 bad options, 2 unreadable problem) or, when negative, an abort (out of memory, an
 * invalid option found late): the result is then empty. */
BRISK_API int brisk_solve_data(int m, int nblk, const int *bs, const double *c,
                               int64_t nnz, const int *mat, const int *blk, const int *i, const int *j, const double *v,
                               int nopt, const char *const *opts, BriskResult *res) { BRISK_API_GUARD();
    if (!res) return -1;
    brisk_result_free(res);
    if (opts_bad(nopt, opts)) return 1;
    if (nnz < 0 || m < 0 || nblk < 0 || (nblk > 0 && !bs) || (m > 0 && !c) || (nnz > 0 && (!mat || !blk || !i || !j || !v))) return 2;
    BriskData d = { m, nblk, bs, c, (size_t)nnz, mat, blk, i, j, v };
    int argc;
    char **av = make_argv(NULL, nopt, opts, &argc);
    if (!av) return -1;
    g_caller = pthread_self();
    STOP_RESET();
    brisk_print_hook = capi_print;
    const int rc = brisk_run_data(&d, argc, av, res);
    finish();
    free(av);
    brisk_result_kinds(res);     /* (8 December 2026: what the result holds; the semidefinite solver's certificates are checked there) */
    return rc;
}

/* (22 October 2026) A convex QP:  min 1/2 x'Hx + c'x + c0  s.t.  rl <= A x <= ru,  xl <= x <= xu.
 * H: its lower triangle by columns (Hp: n + 1 column starts, Hi: rows >= the column, 0-based, Hx; Hp NULL: H = 0); A: m x n
 * by columns (Ap, Ai, Ax); a bound of magnitude 1e20 or more (or infinite) is absent. Options as on the command line for a
 * QP file (-qpas -qpipm -tol -maxit -timelimit -threads -q -v -vv; by default the active-set method for a small QP
 * with H positive definite, the interior-point method otherwise). The result: brisk_result_sx (x, n), brisk_result_y
 * (the rows' multipliers, m), brisk_result_sz (the bounds', n), status (0 optimal, 1 primal infeasible, 2 dual
 * infeasible, 3 the iteration limit, 4 numerical difficulties, 5 reduced accuracy, 6 the time limit), pobj (the
 * objective), brisk_result_dimacs: [0] the primal, [2] the dual, [4] the gap error on the problem as given. The
 * multipliers satisfy H x + c - A'y - z = 0, y_i > 0 at rl and < 0 at ru, z_j > 0 at xl and < 0 at xu. */
BRISK_API int brisk_solve_qp(int n, int m, const int *Hp, const int *Hi, const double *Hx, const double *c, double c0,
                             const int *Ap, const int *Ai, const double *Ax, const double *rl, const double *ru,
                             const double *xl, const double *xu, int nopt, const char *const *opts, BriskResult *res) { BRISK_API_GUARD();
    if (!res) return -1;
    brisk_result_free(res);
    if (opts_bad(nopt, opts)) return 1;
    if (n < 0 || m < 0 || !Ap || !c || csc_bad(n, Ap, Ai, Ax) || (Hp && csc_bad(n, Hp, Hi, Hx))) return 2;
    QpProb P; memset(&P, 0, sizeof P);
    P.n = n; P.m = m; P.Hp = (int *)Hp; P.Hi = (int *)Hi; P.Hx = (double *)Hx; P.Ap = (int *)Ap; P.Ai = (int *)Ai; P.Ax = (double *)Ax;
    P.c = (double *)c; P.c0 = c0;
    double *b = malloc(sizeof(double) * (2 * (size_t)m + 2 * (size_t)n + 1));
    if (!b) return -1;
    P.rl = b; P.ru = b + m; P.xl = b + 2 * m; P.xu = b + 2 * m + n;
    for (int i = 0; i < m; i++) { const double l = rl ? rl[i] : -QP_INF, u = ru ? ru[i] : QP_INF; P.rl[i] = l <= -QP_INF ? -QP_INF : l; P.ru[i] = u >= QP_INF ? QP_INF : u; }
    for (int j = 0; j < n; j++) { const double l = xl ? xl[j] : -QP_INF, u = xu ? xu[j] : QP_INF; P.xl[j] = l <= -QP_INF ? -QP_INF : l; P.xu[j] = u >= QP_INF ? QP_INF : u; }
    int argc;
    char **av = make_argv(NULL, nopt, opts, &argc);
    if (!av) { free(b); return -1; }
    g_caller = pthread_self();
    STOP_RESET();
    brisk_print_hook = capi_print;
    const int rc = brisk_run_qp(&P, argc, av, res);
    finish();
    free(av); free(b);
    brisk_result_kinds(res);     /* (8 December 2026: the QP route set them, its certificates checked: brisk_qp_result_kinds) */
    return rc;
}

/* (23 October 2026, the SOCP developer) H's lower triangle for brisk_solve_qp from a CSC matrix with sorted rows and no
 * duplicates in each column (n columns: Hp, Hi, Hx): H symmetric (both triangles, the strictly lower entries equal to the
 * strictly upper ones transposed within 1e-14 of max(1, max |H|)), lower or upper triangular. The lower triangle is written
 * to Lp (n + 1), Li and Lx (room for Hp[n] entries each); returns its number of entries, or -1 when H is none of the three.
 * The interfaces' check in O(nnz) (Python's numpy version took 37 microseconds on a QP of 16 variables). */
static long qp_lower_general(int n, const int *Hp, const int *Hi, const double *Hx, int *Lp, int *Li, double *Lx) {
    long nlo = 0, nup = 0; double hmax = 0;
    for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) { const int i = Hi[p]; if (i > j) nlo++; else if (i < j) nup++; hmax = fmax(hmax, fabs(Hx[p])); }
    Lp[0] = 0;
    if (nup == 0) {                                   /* lower triangular: as it is */
        for (int j = 0; j < n; j++) Lp[j + 1] = Hp[j + 1];
        for (int p = 0; p < Hp[n]; p++) { Li[p] = Hi[p]; Lx[p] = Hx[p]; }
        return Hp[n];
    }
    /* the transpose of the upper triangle with the diagonal (column i of it: the entries (i, j) of H with i <= j, in
     * increasing j, since the columns are read in order) */
    for (int j = 0; j <= n; j++) Lp[j] = 0;
    for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) if (Hi[p] <= j) Lp[Hi[p] + 1]++;
    for (int j = 0; j < n; j++) Lp[j + 1] += Lp[j];
    int *f = malloc(sizeof(int) * ((size_t)n + 1)); if (!f) return -1;
    for (int j = 0; j < n; j++) f[j] = Lp[j];
    for (int j = 0; j < n; j++) for (int p = Hp[j]; p < Hp[j + 1]; p++) if (Hi[p] <= j) { const int t = f[Hi[p]]++; Li[t] = j; Lx[t] = Hx[p]; }
    free(f);
    if (nlo == 0) return Lp[n];                       /* upper triangular: its transpose */
    /* symmetric: the strictly lower part of each column against the transposed upper part's (which holds the diagonal
     * first, then the rows below it) */
    const double tol = 1e-14 * fmax(1.0, hmax);
    for (int j = 0; j < n; j++) {
        int p = Hp[j]; while (p < Hp[j + 1] && Hi[p] <= j) p++;      /* (the strictly lower entries of column j) */
        int q = Lp[j]; if (q < Lp[j + 1] && Li[q] == j) q++;          /* (past the diagonal) */
        if (Hp[j + 1] - p != Lp[j + 1] - q) return -1;
        for (; p < Hp[j + 1]; p++, q++) if (Hi[p] != Li[q] || fabs(Hx[p] - Lx[q]) > tol) return -1;
    }
    return Lp[n];
}
BRISK_API long brisk_qp_lower(int n, const int *Hp, const int *Hi, const double *Hx, int *Lp, int *Li, double *Lx) {
    if (n < 0 || !Hp || !Lp) return -1;
    /* (10 December 2026) one pass for the usual inputs, symmetric or lower triangular, with the same result as the general
     * way below: column j's entries on and below the diagonal are copied to column j of the result, and each entry (i, j)
     * above it is matched with the next row of column i (i < j, and the columns come in increasing j, so column i's rows
     * below the diagonal are met in order), whose value it replaces (the transposed upper triangle), the largest difference
     * kept for the symmetry check; any other input goes the general way. The maxima by comparisons, not fmax, which is a
     * call to the C library here (a dense QP of 32 variables: 5.3 microseconds the general way, 1.4 this one). */
    int fs[257], *f = n <= 256 ? fs : malloc(sizeof(int) * ((size_t)n + 1));
    if (!f) return -1;
    double hmax = 0, dmax = 0; long nup = 0; int ok = 1;
    Lp[0] = 0;
    for (int j = 0; j < n && ok; j++) {
        int q = Lp[j];
        for (int p = Hp[j]; p < Hp[j + 1]; p++) {
            const int i = Hi[p]; const double v = Hx[p], a = fabs(v);
            if (a > hmax) hmax = a;
            if (i >= j) { Li[q] = i; Lx[q] = v; q++; continue; }
            nup++;
            const int t = f[i];
            if (t >= Lp[i + 1] || Li[t] != j) { ok = 0; break; }
            const double d = fabs(v - Lx[t]); if (d > dmax) dmax = d;
            Lx[t] = v; f[i] = t + 1;
        }
        Lp[j + 1] = q; f[j] = Lp[j] + (Lp[j] < q && Li[Lp[j]] == j);
    }
    if (ok && nup) for (int i = 0; i < n; i++) if (f[i] != Lp[i + 1]) { ok = 0; break; }
    if (f != fs) free(f);
    if (!ok) return qp_lower_general(n, Hp, Hi, Hx, Lp, Li, Lx);
    if (nup && dmax > 1e-14 * fmax(1.0, hmax)) return -1;
    return Lp[n];
}

/* (28 October 2026, the SOCP developer) a QP from the arrays of CSC matrices as an interface holds them, solved without the
 * general route, with the results written to the caller's arrays (brisk_qp_run_lean: x n, y m, z n, info 9: its 8 and
 * info[8] = 1 when the solve was interrupted; no output but error messages, the interrupt flag cleared first: one call
 * from an interface, 28 October 2026, in place of five around it). P: n columns
 * with sorted, distinct rows in each, the whole symmetric matrix or one triangle; A: m x n in the same form; l, u, lb, ub:
 * NULL for none. Returns -3 when a matrix is not in that form and -2 for an option outside the QP's (nothing done: the
 * caller takes brisk_solve_qp), else brisk_solve_qp's code. For small QPs (the interfaces' wrappers, whose own work and the
 * general route cost more than the solve). On status 1 and 2 the arrays hold the certificates checked on the data, or zeros
 * (qp_lean_certs, 8 December 2026) */
int brisk_qp_run_lean(const QpProb *P, int nopt, const char *const *opts, double *x, double *y, double *z, double *info);
void brisk_qp_result_kinds(BriskResult *res, const QpProb *P);
/* (8 December 2026, ISSUES 978) the lean routes' arrays on an infeasible verdict, where they hold no point: status 1, y and z
 * the Farkas certificate (z = -A'y) when it passes the check on P (brisk_qp_result_kinds), else zeros, and x zeros; status 2,
 * x the ray when it passes, else zeros, and y and z zeros. A certificate is never zero: zeros say that none was returned.
 * (The arrays had held whatever the method left, unchecked: a point, a certificate or neither.) */
static void qp_lean_certs(const QpProb *P, int st, double *x, double *y, double *z) {
    if (st != 1 && st != 2) return;
    const int n = P->n, m = P->m;
    BriskResult t; memset(&t, 0, sizeof t);
    t.status = st; t.sn = n; t.m = m;
    t.sx = malloc(sizeof(double) * ((size_t)n + 1)); t.y = calloc((size_t)m + 1, sizeof(double)); t.sz = malloc(sizeof(double) * ((size_t)n + 1));
    int ok = 0;
    if (t.sx && t.y && t.sz) {
        memcpy(t.sx, x, sizeof(double) * (size_t)n); if (y) memcpy(t.y, y, sizeof(double) * (size_t)m); memcpy(t.sz, z, sizeof(double) * (size_t)n);
        brisk_qp_result_kinds(&t, P);
        ok = st == 1 ? t.dkind == 2 : t.pkind == 2;
    }
    memset(x, 0, sizeof(double) * (size_t)n); memset(z, 0, sizeof(double) * (size_t)n); if (y) memset(y, 0, sizeof(double) * (size_t)m);
    if (ok && st == 2) memcpy(x, t.sx, sizeof(double) * (size_t)n);
    if (ok && st == 1) { if (y) memcpy(y, t.y, sizeof(double) * (size_t)m); memcpy(z, t.sz, sizeof(double) * (size_t)n); }
    free(t.sx); free(t.y); free(t.sz);
}
/* (10 December 2026) rows strictly increasing in each column and in range: the first and the last row of a column against
 * the range, the order without a branch an entry (a dense QP of 32 variables: 0.8 against 0.25 microseconds) */
static int csc_canonical(int n, const int *p, const int *i, int nr) {
    if (p[0] != 0) return 0;
    int bad = 0;
    for (int j = 0; j < n && !bad; j++) {
        const int k0 = p[j], k1 = p[j + 1]; if (k1 < k0) return 0;
        if (k1 > k0) bad |= (i[k0] < 0) | (i[k1 - 1] >= nr);
        for (int k = k0 + 1; k < k1; k++) bad |= i[k] <= i[k - 1];
    }
    return !bad;
}
BRISK_API int brisk_solve_qp_lean(int n, int m, const int *Pp, const int *Pi, const double *Px, const double *c, double c0,
                                  const int *Ap, const int *Ai, const double *Ax, const double *rl, const double *ru,
                                  const double *xl, const double *xu, int nopt, const char *const *opts,
                                  double *x, double *y, double *z, double *info) { BRISK_API_GUARD();
    if (opts_bad(nopt, opts)) return 1;
    if (n < 0 || m < 0 || !Ap || !c || !x || !info || (m > 0 && !y) || !z || csc_bad(n, Ap, Ai, Ax) || (Pp && csc_bad(n, Pp, Pi, Px))) return 2;
    if ((Pp && !csc_canonical(n, Pp, Pi, n)) || !csc_canonical(n, Ap, Ai, m)) return -3;
    const long hz = Pp ? Pp[n] : 0;
    char *mem = malloc(sizeof(int) * ((size_t)n + 1 + (size_t)hz + 1) + sizeof(double) * ((size_t)hz + 1 + 2 * (size_t)m + 2 * (size_t)n + 1));
    if (!mem) return -1;
    double *Lx = (double *)mem, *b = Lx + hz + 1; int *Lp = (int *)(b + 2 * (size_t)m + 2 * (size_t)n + 1), *Li = Lp + n + 1;
    QpProb P; memset(&P, 0, sizeof P);
    if (Pp) { if (brisk_qp_lower(n, Pp, Pi, Px, Lp, Li, Lx) < 0) { free(mem); return -3; } P.Hp = Lp; P.Hi = Li; P.Hx = Lx; }
    P.n = n; P.m = m; P.Ap = (int *)Ap; P.Ai = (int *)Ai; P.Ax = (double *)Ax; P.c = (double *)c; P.c0 = c0;
    P.rl = b; P.ru = b + m; P.xl = b + 2 * m; P.xu = b + 2 * m + n;
    for (int i = 0; i < m; i++) { const double l = rl ? rl[i] : -QP_INF, u = ru ? ru[i] : QP_INF; P.rl[i] = l <= -QP_INF ? -QP_INF : l; P.ru[i] = u >= QP_INF ? QP_INF : u; }
    for (int j = 0; j < n; j++) { const double l = xl ? xl[j] : -QP_INF, u = xu ? xu[j] : QP_INF; P.xl[j] = l <= -QP_INF ? -QP_INF : l; P.xu[j] = u >= QP_INF ? QP_INF : u; }
    g_caller = pthread_self();
    brisk_stop_flag = 0;
    const int mode0 = g_out_mode; int (*cb0)(const char *, int) = g_out_cb;
    g_out_mode = 1;
    brisk_print_hook = capi_print;
    const int rc = brisk_qp_run_lean(&P, nopt, opts, x, y, z, info);
    if (rc >= 0) qp_lean_certs(&P, (int)info[0], x, y, z);
    info[8] = brisk_stop_flag != 0;
    brisk_print_hook = NULL;
    g_out_mode = mode0; g_out_cb = cb0;
    free(mem);
    return rc;
}

/* (22 October 2026) the QP solver object for warm starts (mixed-integer QPs by branch and bound): created on the data of
 * brisk_solve_qp, then bounds, row bounds and the cost changed and the problem re-solved from the previous active set.
 * Options: -qpas (the active-set method, the default here: it carries the active set from solve to solve), -qpipm (the
 * interior-point method: it keeps its setup between solves and starts from the last solution), -qpauto (the model's own
 * choice, qp.c's qp_as_stream: the active-set method for a small QP with H positive definite and where eliminating the
 * equality rows leaves a problem that a stream of solves pays for, else the interior-point method; used by JuMP and by
 * Python's QpModel), -tol, -maxit, -timelimit, -q, -v, -vv. NULL on bad data or an unknown option. */
void brisk_qp_fill_result(BriskResult *res, int n, int m, QpRes *R, double t);
void brisk_qp_result_kinds(BriskResult *res, const QpProb *P);
typedef struct QpMpc QpMpc;
QpMpc *qpmpc_detect(const QpProb *P, const QpOpts *o, int ipm);
int qpmpc_solve(QpMpc *W, const QpProb *P, const QpOpts *o, QpRes *R);
void qpmpc_free(QpMpc *W);
int qp_model_auto_as(QpSolver *Q);                         /* (qpas.c) */
typedef struct { QpSolver *S; int n, m, brief, nsolve, bad; double *kx, *ky, *kz;
                 QpOpts o; QpMpc *mpc; int mst, mfail, mroute; } BriskQp;   /* (10 December 2026) o: the options; mpc: the route through the MPC
    model (qpmpc.c), mst 0 not yet tried, 1 in use, -1 not used; mfail: the solves in a row it did not end; mroute: the MPC model's method
    of the last solve (0: the general method) */   /* brief: the default log, one line a solve (2 November 2026);
    kx, ky, kz: the lean re-solve's result arrays, kept from one call to the next (9 December 2026: they were allocated and
    freed at every call) */
/* (8 December 2026, the outside audit, ISSUES 978) the models' calls that can abort (an allocation that fails) run under a jump
 * point of their own (brisk_guarded, main.c): an abort returned through no jump point and ended the host process. A model
 * whose re-solve aborted is left in an unknown state: it is marked bad, every later call on it is refused (-1, 1 or NULL),
 * and its destroy frees the handle only (the solver's memory is not reclaimed). */
typedef struct { const QpProb *P; const QpOpts *o; QpSolver *S; QpSolver *Sx; QpRes *R; BriskQp *h; } QpCall;
static int qp_create_fn(void *a) { QpCall *c = a; c->S = qp_create(c->P, c->o); return 0; }
/* (10 December 2026, the QP developer; plan items 8 and 9) a QP in the form of a linear MPC problem (the initial state fixed by
 * rows of one entry, the dynamics as equality rows, the cost and the inequality rows stage by stage; qpmpc.c) is solved through
 * the MPC model: its methods for that form (the condensed active-set method and the stage-wise interior-point method of the
 * Riccati recursion, chosen by their work) and its warm start, no presolve and no symbolic analysis at a re-solve. Under the
 * model's own choice of method (-qpauto) and the interior-point method (-qpipm: the stage-wise one); -qpmpc 0: never. A solve
 * it does not end within the tolerance goes to the general method; after three in a row, or a failure, the route is left */
static int qp_mpc_step(BriskQp *h, QpRes *R) {
    const QpProb *P = qp_problem(h->S);
    h->mroute = 0;
    /* (10 December 2026) under the model's own choice of method, a model whose choice is the active-set method on the QP as
     * given keeps it: the route would run the same active-set iterations on the condensed problem plus the condensing and
     * the read-out (310 MPC QPs of the owner's benchmark, the route in every case: 128 slower by over 5 %, 4-34 % a step on
     * those of 14-397 variables; with this rule none; bench/qp_r11/route_price) */
    if (h->mst == 0 && h->o.method == QP_METHOD_AUTO && !(getenv("BRISK_QPMPCAS") && atoi(getenv("BRISK_QPMPCAS")) == 1) && qp_model_auto_as(h->S)) { h->mst = -1; return 0; }   /* (test: BRISK_QPMPCAS=1, the route also under the active-set choice) */
    if (h->mst == 0) { h->mpc = qpmpc_detect(P, &h->o, h->o.method == QP_METHOD_IPM); h->mst = h->mpc ? 1 : -1;
                       if (h->o.verbose > 1 && h->mpc) qp_printf("  [the QP has the form of a linear MPC problem: solved through the MPC model]\n"); }
    if (h->mst <= 0) return 0;
    /* (the MPC model's own calls set the printer, the output mode and the interrupt flag: given back) */
    int (*hook0)(const char *, int) = brisk_print_hook; const int mode0 = g_out_mode; int (*cb0)(const char *, int) = g_out_cb;
    const sig_atomic_t stop0 = brisk_stop_flag;
    const double t0 = wtime();
    const int r = qpmpc_solve(h->mpc, P, &h->o, R);
    brisk_print_hook = hook0; g_out_mode = mode0; g_out_cb = cb0; if (stop0) brisk_stop_flag = stop0;
    if (r > 0) { h->mfail = 0; h->mroute = r; R->time = wtime() - t0; return 1; }
    if (r < 0 || ++h->mfail >= 3) { qpmpc_free(h->mpc); h->mpc = NULL; h->mst = -1; }
    if (h->o.verbose > 1) qp_printf("  [MPC model: this solve %s; the general method solves it%s]\n", r < 0 ? "failed" : "did not end within the tolerance", h->mst < 0 ? ", and the model from here on" : "");
    double *x = R->x, *y = R->y, *z = R->z; memset(R, 0, sizeof *R); R->x = x; R->y = y; R->z = z;
    return 0;
}
static int qp_resolve_fn(void *a) { QpCall *c = a; if (c->h && c->h->mst >= 0 && qp_mpc_step(c->h, c->R)) return 0; qp_resolve(c->Sx, c->R); return 0; }
static double qp_bnd(const double v, const int lo) { return lo ? (v <= -QP_INF ? -QP_INF : v) : (v >= QP_INF ? QP_INF : v); }
BRISK_API void *brisk_qp_create(int n, int m, const int *Hp, const int *Hi, const double *Hx, const double *c, double c0,
                                const int *Ap, const int *Ai, const double *Ax, const double *rl, const double *ru,
                                const double *xl, const double *xu, int nopt, const char *const *opts) { BRISK_API_GUARD();
    if (n < 0 || m < 0 || opts_bad(nopt, opts)) return NULL;
    if (n > 0 && (!Ap || !c || csc_bad(n, Ap, Ai, Ax) || (Hp && csc_bad(n, Hp, Hi, Hx)))) return NULL;
    QpOpts o; qp_default_opts(&o); o.method = QP_METHOD_ACTIVESET; o.verbose = 1;
    int mpcon = 1;
    for (int i = 0; i < nopt; i++) {
        const char *a = opts[i];
        if (!strcmp(a, "-qpas")) o.method = QP_METHOD_ACTIVESET;
        else if (!strcmp(a, "-qpipm")) o.method = QP_METHOD_IPM;
        else if (!strcmp(a, "-qpauto")) o.method = QP_METHOD_AUTO;
        else if (!strcmp(a, "-qpmpc") && i + 1 < nopt) mpcon = atoi(opts[++i]);       /* (10 December 2026) the route through the MPC model: 0 never, 1 where the QP has its form (default) */
        else if (!strcmp(a, "-qpmodelpresolve") && i + 1 < nopt) o.modelpresolve = atoi(opts[++i]);   /* (9 December 2026) the presolve on the model's re-solves: 0 off, 1 automatic, 2 always */
        else if (!strcmp(a, "-caller") && i + 1 < nopt) i++;    /* (the interfaces' tag, as every entry point takes it; the model gives no advice) */
        else if (!strcmp(a, "-tol") && i + 1 < nopt) o.tol = atof(opts[++i]);
        else if (!strcmp(a, "-maxit") && i + 1 < nopt) o.maxit = atoi(opts[++i]);
        else if (!strcmp(a, "-timelimit") && i + 1 < nopt) o.timelimit = atof(opts[++i]);
        else if (!strcmp(a, "-threads") && i + 1 < nopt) o.threads = atoi(opts[++i]);   /* (1 November 2026, the owner's QP benchmark, audit A4: as the one-shot call) */
        else if (!strcmp(a, "-q")) o.verbose = 0;
        else if (!strcmp(a, "-v")) o.verbose = 2;
        else if (!strcmp(a, "-vv")) o.verbose = 3;
        else return NULL;
    }
    if (n > 0 && (!Ap || !c)) return NULL;
    QpProb P; memset(&P, 0, sizeof P);
    P.n = n; P.m = m; P.Hp = (int *)Hp; P.Hi = (int *)Hi; P.Hx = (double *)Hx; P.Ap = (int *)Ap; P.Ai = (int *)Ai; P.Ax = (double *)Ax;
    P.c = (double *)c; P.c0 = c0;
    double *b = malloc(sizeof(double) * (2 * (size_t)m + 2 * (size_t)n + 1));
    if (!b) return NULL;
    P.rl = b; P.ru = b + m; P.xl = b + 2 * m; P.xu = b + 2 * m + n;
    for (int i = 0; i < m; i++) { P.rl[i] = rl ? qp_bnd(rl[i], 1) : -QP_INF; P.ru[i] = ru ? qp_bnd(ru[i], 0) : QP_INF; }
    for (int j = 0; j < n; j++) { P.xl[j] = xl ? qp_bnd(xl[j], 1) : -QP_INF; P.xu[j] = xu ? qp_bnd(xu[j], 0) : QP_INF; }
    /* (1 November 2026, the owner's QP benchmark, audit A1 and A15) the data checked before they are copied: no model of
     * invalid data (the reason on stderr) */
    { char msg[200]; if (qp_input_check(&P, msg, sizeof msg)) { fprintf(stderr, "brisk: invalid problem data: %s\n", msg); free(b); return NULL; } }
    BriskQp *h = malloc(sizeof *h);
    if (!h) { free(b); return NULL; }
    /* 2 November 2026: by default (no -v, no -q) the solver's own lines are the diagnosis; each re-solve prints one line
     * (brisk_qp_resolve), as a model solved many times (MPC) wants */
    h->brief = o.verbose == 1; if (h->brief) o.verbose = 0; h->nsolve = 0;
    { QpCall call = { &P, &o, NULL, NULL, NULL, NULL }; int ab = 0; brisk_guarded(qp_create_fn, &call, &ab, 1); h->S = ab ? NULL : call.S; }
    h->n = n; h->m = m; h->bad = 0; h->kx = h->ky = h->kz = NULL;          /* (the data copied) */
    h->o = o; h->mpc = NULL; h->mfail = h->mroute = 0;
    {   const char *e = getenv("BRISK_QPMPC"); if (e) mpcon = atoi(e); }
    h->mst = mpcon && (o.method == QP_METHOD_AUTO || o.method == QP_METHOD_IPM) ? 0 : -1;
    free(b);
    if (!h->S) { free(h); return NULL; }
    return h;
}
BRISK_API int brisk_qp_set_var_bounds(void *h, int j, double lo, double hi) { BRISK_API_GUARD(); return h && !((BriskQp *)h)->bad ? qp_set_var_bounds(((BriskQp *)h)->S, j, qp_bnd(lo, 1), qp_bnd(hi, 0)) : 1; }
BRISK_API int brisk_qp_set_row_bounds(void *h, int i, double lo, double hi) { BRISK_API_GUARD(); return h && !((BriskQp *)h)->bad ? qp_set_row_bounds(((BriskQp *)h)->S, i, qp_bnd(lo, 1), qp_bnd(hi, 0)) : 1; }
BRISK_API int brisk_qp_set_cost(void *h, const double *c) { BRISK_API_GUARD(); return h && !((BriskQp *)h)->bad && c ? qp_set_cost(((BriskQp *)h)->S, c) : 1; }
/* the re-solve: the result as brisk_solve_qp's (the status code returned as well) */
BRISK_API int brisk_qp_resolve(void *hv, BriskResult *res) { BRISK_API_GUARD();
    if (!hv || !res) return -1;
    BriskQp *h = hv;
    brisk_result_free(res);
    if (h->bad) return -1;
    g_caller = pthread_self();
    STOP_RESET();
    brisk_print_hook = capi_print;
#if !defined(BRISK_NO_IO_MACROS)
    qp_printf = brisk_printf;
#endif
    const double t0 = wtime();
    QpRes R; memset(&R, 0, sizeof R);
    /* (3 November 2026, the owner on JuMP's QP: "That wrote almost nothing") the first solve prints the default log of the
     * other solvers (the problem, the iteration table, the Summary); each re-solve after it one line, as a model solved many
     * times (model predictive control) wants */
    const int full = h->brief && h->nsolve == 0;
    /* (printf is the C library's here: the model's lines go through BRISK's printer, as the table's rows, so that a host's
     * output callback, Julia's, gets them in order) */
int brisk_printf(const char *fmt, ...);
#define QP_LOG(...) do { g_log_user++; brisk_printf(__VA_ARGS__); g_log_user--; } while (0)
    if (full) QP_LOG("Problem:  %d row%s, %d variables (convex QP, minimized)\n", h->m, h->m == 1 ? "" : "s", h->n);
    extern int g_stab;
    const int itab0 = g_itab, stab0 = g_stab; g_itab = full; g_stab = full;
    { QpCall call = { NULL, NULL, NULL, h->S, &R, h }; int ab = 0; brisk_guarded(qp_resolve_fn, &call, &ab, 0);
      if (ab) { g_itab = itab0; g_stab = stab0; h->bad = 1; finish(); return -1; } }    /* (R's memory not reclaimed) */
    g_itab = itab0; g_stab = stab0;
    const char *mname = h->mroute == 5 ? "the MPC form's stage-wise interior-point method (Riccati recursion)" : h->mroute == 1 ? "the MPC form's active-set method on the condensed problem"
                      : h->mroute ? "the MPC form's interior-point method" : R.method == QP_METHOD_IPM ? "QP interior-point method" : "QP active-set method (the dual method of Goldfarb and Idnani)";
    if (full) {
        QP_LOG("------------------------------------------------------------------------------------------\n");
        QP_LOG("Summary\n  Problem as read:   %d row%s, %d variables (convex QP)\n", h->m, h->m == 1 ? "" : "s", h->n);
        QP_LOG("  Solve:             %s, %d iterations\n", mname, R.iter);
        QP_LOG("  Time:              %.2f s\n", wtime() - t0);
        QP_LOG("  Status:            %s\n", qp_status_name(R.status));
        QP_LOG("  Objective:         %.10e\n", R.obj);
    } else if (h->brief)
        QP_LOG("QP solve %d: %s, objective %.10e, %d iterations of the %s, %.3f s\n", h->nsolve + 1, qp_status_name(R.status), R.obj, R.iter,
              h->mroute == 5 ? "MPC form's stage-wise interior-point method" : h->mroute == 1 ? "MPC form's condensed active-set method" : R.method == QP_METHOD_IPM ? "interior-point method" : "active-set method", wtime() - t0);
#undef QP_LOG
    h->nsolve++;
    brisk_qp_fill_result(res, h->n, h->m, &R, wtime() - t0);
    brisk_qp_result_kinds(res, qp_problem(h->S));     /* (8 December 2026, ISSUES 978: certificates checked, dobj measured) */
    brisk_result_kinds(res);
    qp_res_free(&R);
    finish();
    return res->status;
}
/* (28 October 2026, the SOCP developer) every bound at once (NULL: that kind unchanged): one call where a re-solve of a
 * receding-horizon controller changed hundreds of bounds, each one a call through the per-bound setters (Python: 2.5 ms
 * of a 4 ms step of a condensed MPC QP of the owner's independent benchmark, 120 variables) */
BRISK_API int brisk_qp_set_bounds(void *hv, const double *xl, const double *xu, const double *rl, const double *ru) { BRISK_API_GUARD();
    if (!hv) return 1;
    BriskQp *h = hv; int rc = 0;
    const QpProb *P = qp_problem(h->S);
    for (int j = 0; j < h->n && (xl || xu); j++) {
        const double lo = xl ? qp_bnd(xl[j], 1) : P->xl[j], hi = xu ? qp_bnd(xu[j], 0) : P->xu[j];
        if (lo != P->xl[j] || hi != P->xu[j]) rc |= qp_set_var_bounds(h->S, j, lo, hi);
    }
    for (int i = 0; i < h->m && (rl || ru); i++) {
        const double lo = rl ? qp_bnd(rl[i], 1) : P->rl[i], hi = ru ? qp_bnd(ru[i], 0) : P->ru[i];
        if (lo != P->rl[i] || hi != P->ru[i]) rc |= qp_set_row_bounds(h->S, i, lo, hi);
    }
    return rc;
}
/* (28 October 2026, the SOCP developer) the re-solve with its results written to the caller's arrays, without the result
 * object, in one call: no output but error messages, the interrupt flag cleared first; x n, y m, z n, info 9: as
 * brisk_solve_qp_lean's 8 (status code, iterations, objective, the primal and dual residuals, the gap, the time, the method:
 * 1 active-set, 2 interior-point, 5 the stage-wise interior-point method of a QP in the form of an MPC problem) and info[8] = 1
 * when the solve was interrupted; returns 0 solved, 1 not, < 0 failure.
 * (Python's five calls around brisk_qp_resolve cost 10 us of a 21 us re-solve of a QP of 20 variables) */
BRISK_API int brisk_qp_resolve_lean(void *hv, double *x, double *y, double *z, double *info) { BRISK_API_GUARD();
    if (!hv || !x || !z || !info || ((BriskQp *)hv)->bad) return -1;
    BriskQp *h = hv;
    g_caller = pthread_self();
    brisk_stop_flag = 0;
    const int mode0 = g_out_mode; int (*cb0)(const char *, int) = g_out_cb;
    g_out_mode = 1;
    brisk_print_hook = capi_print;
#if !defined(BRISK_NO_IO_MACROS)
    qp_printf = brisk_printf;
#endif
    const double t0 = wtime();
    QpRes R; memset(&R, 0, sizeof R);
    R.x = h->kx; R.y = h->ky; R.z = h->kz; h->kx = h->ky = h->kz = NULL;       /* (the solve owns them while it runs) */
    { QpCall call = { NULL, NULL, NULL, h->S, &R, h }; int ab = 0; brisk_guarded(qp_resolve_fn, &call, &ab, 0);
      if (ab) { h->bad = 1; finish(); g_out_mode = mode0; g_out_cb = cb0; return -1; } }
    const int st = R.status;
    info[0] = st == QP_OPTIMAL ? 0 : st == QP_PRIMAL_INFEASIBLE ? 1 : st == QP_DUAL_INFEASIBLE ? 2 : st == QP_MAXIT ? 3 : st == QP_REDUCED ? 5 : st == QP_TIME ? 6 : st == QP_INPUT ? -1 : 4;
    info[1] = R.iter; info[2] = R.obj; info[3] = R.pres; info[4] = R.dres; info[5] = R.gap; info[6] = wtime() - t0;
    info[7] = h->mroute == 5 ? 5 : R.method == QP_METHOD_IPM ? 2 : 1;     /* (5: the stage-wise interior-point method of a QP in MPC form, qpmpc.c) */
    if (R.x) memcpy(x, R.x, sizeof(double) * (size_t)h->n); else memset(x, 0, sizeof(double) * (size_t)h->n);
    if (y) { if (R.y) memcpy(y, R.y, sizeof(double) * (size_t)h->m); else memset(y, 0, sizeof(double) * (size_t)h->m); }
    if (R.z) memcpy(z, R.z, sizeof(double) * (size_t)h->n); else memset(z, 0, sizeof(double) * (size_t)h->n);
    qp_lean_certs(qp_problem(h->S), (int)info[0], x, y, z);
    info[8] = brisk_stop_flag != 0;
    /* the arrays kept for the next call when the active-set method made them (its sizes n + 1, m + 1, n + 1; the
     * interior-point method's are its own and are freed) */
    if (R.method != QP_METHOD_IPM && R.x && R.y && R.z) { h->kx = R.x; h->ky = R.y; h->kz = R.z; R.x = R.y = R.z = NULL; }
    qp_res_free(&R);
    finish();
    g_out_mode = mode0; g_out_cb = cb0;
    return st == QP_OPTIMAL || st == QP_REDUCED ? 0 : 1;
}
/* (9 December 2026, the QP developer; plan item 2) the new vectors of a step in one call: the cost c (n) and the bounds xl,
 * xu (n) and rl, ru (m), each NULL when unchanged; as brisk_qp_set_cost and brisk_qp_set_bounds together. Returns 0, or
 * nonzero when a vector was refused (a cost that is not finite, a lower bound above an upper one) */
BRISK_API int brisk_qp_update(void *hv, const double *c, const double *xl, const double *xu, const double *rl, const double *ru) {
    int rc = 0;
    if (c) rc |= brisk_qp_set_cost(hv, c);
    if (xl || xu || rl || ru) rc |= brisk_qp_set_bounds(hv, xl, xu, rl, ru);
    return rc;
}
/* (9 December 2026, the QP developer; plan item 2) a step of a receding-horizon controller in one call: brisk_qp_update with
 * the vectors given (NULL: unchanged), then brisk_qp_resolve_lean into x, y, z, info; returns as brisk_qp_resolve_lean, and
 * -2 when a vector was refused (nothing solved). One call from an interpreted language in place of three */
/* (10 December 2026) internal, for the MPC model's condensed route (mpc.c): the iteration limit of the next re-solves */
int brisk_qp_set_maxit(void *hv, int maxit) { BriskQp *b = hv; if (!b || b->bad) return -1; qp_set_maxit(b->S, maxit); return 0; }
BRISK_API int brisk_qp_update_resolve(void *hv, const double *c, const double *xl, const double *xu, const double *rl, const double *ru,
                                      double *x, double *y, double *z, double *info) {
    if (!hv) return -1;
    if (brisk_qp_update(hv, c, xl, xu, rl, ru)) return -2;
    return brisk_qp_resolve_lean(hv, x, y, z, info);
}
BRISK_API void brisk_qp_destroy(void *h) { BRISK_API_GUARD(); if (h) { BriskQp *b = h; if (!b->bad) { qp_destroy(b->S); qpmpc_free(b->mpc); } free(b->kx); free(b->ky); free(b->kz); free(h); } }

/* (23 October 2026, the SOCP developer) the SOCP model for warm starts (mixed-integer SOCPs by branch and bound): SeDuMi's
 * primal form min c'x, A x = b, x in K (nf free, nl nonnegative, second-order cones q, rotated cones r, in this order), kept
 * for re-solves after bound changes on any column; each solve after an optimal one starts from it (socpmodel.c). Options:
 * -tol, -maxit, -timelimit, -q, -v; NULL on bad data or an unknown option. The result: brisk_result_sx (x), _y, _sz (z) over
 * the problem as given, status as brisk_solve_sedumi's (and 9: stopped by the cutoff) */
static void socp_fill_result(BriskResult *res, int n, int m, SocpRes *R, double t) {
    const int st = R->status;
    res->status = st == SOCP_OPTIMAL ? 0 : st == SOCP_PINF ? 1 : st == SOCP_DINF ? 2 : st == SOCP_MAXIT ? 3 : st == SOCP_REDUCED ? 5 : st == SOCP_TIME ? 6 : st == SOCP_CUTOFF ? 9 : 4;
    snprintf(res->status_str, sizeof res->status_str, "%s", st == SOCP_CUTOFF ? "STOPPED BY THE CUTOFF" : socp_status_str(st));
    res->exit_code = st == SOCP_OPTIMAL || st == SOCP_REDUCED ? 0 : 1; res->iters = R->iters; res->m = m; res->pobj = R->pobj; res->dobj = R->dobj; res->time = t;
    for (int k = 0; k < 4 && k + 1 < 7; k++) res->err[k + 1] = R->err[k];
    res->sn = n; res->have_x = R->x != NULL; res->sx = R->x; R->x = NULL; res->y = R->y; R->y = NULL; res->sz = R->z; R->z = NULL;
}
typedef struct { SocpModel *M; int n, m, bad; } BriskSocp;     /* (bad: as BriskQp's, 8 December 2026) */
typedef struct { const SocpProb *P; const SocpOpts *o; SocpModel *M; SocpRes *R; } SocpCall;
static int socp_create_fn(void *a) { SocpCall *c = a; c->M = socpm_create(c->P, c->o); return 0; }
static int socp_solve_fn(void *a) { SocpCall *c = a; socpm_solve(c->M, c->R); return 0; }
#define SOCP_OK(h) ((h) && !((BriskSocp *)(h))->bad)
BRISK_API void *brisk_socp_create(int m, int n, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c,
                                  int nf, int nl, int nq, const int *q, int nr, const int *r, int nopt, const char *const *opts) { BRISK_API_GUARD();
    if (m < 0 || n < 1 || !Ap || !c || nf < 0 || nl < 0 || nq < 0 || nr < 0 || opts_bad(nopt, opts) || (m > 0 && !b) ||
        (nq > 0 && !q) || (nr > 0 && !r) || csc_bad(n, Ap, Ai, Ax)) return NULL;
    long tot = (long)nf + nl; for (int k = 0; k < nq; k++) tot += q[k]; for (int k = 0; k < nr; k++) tot += r[k];
    if (tot != n) return NULL;
    SocpOpts o; socp_default_opts(&o); o.verbose = 0;
    for (int i = 0; i < nopt; i++) {
        const char *a = opts[i];
        if (!strcmp(a, "-tol") && i + 1 < nopt) { o.tol = atof(opts[++i]); o.ddrelax = 1.0; }     /* (a tolerance given is reached as given) */
        else if (!strcmp(a, "-maxit") && i + 1 < nopt) o.maxit = atoi(opts[++i]);
        else if (!strcmp(a, "-timelimit") && i + 1 < nopt) o.timelimit = atof(opts[++i]);
        else if (!strcmp(a, "-q")) o.verbose = 0;
        else if (!strcmp(a, "-v")) o.verbose = 1;
        else return NULL;
    }
    SocpProb P; memset(&P, 0, sizeof P);
    P.m = m; P.n = n; P.Ap = Ap; P.Ai = Ai; P.Ax = Ax; P.b = b; P.c = c; P.nf = nf; P.nl = nl; P.nq = nq; P.q = q; P.nr = nr; P.r = r;
    BriskSocp *h = malloc(sizeof *h);
    if (!h) return NULL;
    { SocpCall call = { &P, &o, NULL, NULL }; int ab = 0; brisk_guarded(socp_create_fn, &call, &ab, 1); h->M = ab ? NULL : call.M; }
    h->n = n; h->m = m; h->bad = 0;                          /* (the data copied) */
    if (!h->M) { free(h); return NULL; }
    return h;
}
BRISK_API int brisk_socp_set_var_bounds(void *h, int j, double lo, double hi) { BRISK_API_GUARD(); return SOCP_OK(h) ? socpm_set_var_bounds(((BriskSocp *)h)->M, j, lo, hi) : 1; }
BRISK_API int brisk_socp_set_cost(void *h, const double *c) { BRISK_API_GUARD(); return SOCP_OK(h) && c ? socpm_set_cost(((BriskSocp *)h)->M, c) : 1; }
BRISK_API void brisk_socp_set_cutoff(void *h, double v) { BRISK_API_GUARD(); if (SOCP_OK(h)) socpm_set_cutoff(((BriskSocp *)h)->M, v); }
BRISK_API int brisk_socp_resolve(void *hv, BriskResult *res) { BRISK_API_GUARD();
    if (!hv || !res) return -1;
    BriskSocp *h = hv;
    brisk_result_free(res);
    if (h->bad) return -1;
    g_caller = pthread_self();
    STOP_RESET();
    brisk_print_hook = capi_print;
    const double t0 = wtime();
    SocpRes R; memset(&R, 0, sizeof R);
    { SocpCall call = { NULL, NULL, h->M, &R }; int ab = 0; brisk_guarded(socp_solve_fn, &call, &ab, 0);
      if (ab) { h->bad = 1; finish(); return -1; } }        /* (R's memory not reclaimed) */
    socp_fill_result(res, h->n, h->m, &R, wtime() - t0);
    brisk_result_kinds(res);     /* (8 December 2026: the model returns a certificate only when it passed its check, socpm_solve) */
    socp_result_free(&R);
    finish();
    return res->status;
}
BRISK_API void brisk_socp_destroy(void *h) { BRISK_API_GUARD(); if (h) { if (!((BriskSocp *)h)->bad) socpm_destroy(((BriskSocp *)h)->M); free(h); } }
/* the model's warm-start point saved and put back (for example the parent's before each child; NULL: none kept yet) */
BRISK_API void *brisk_socp_save_point(void *h) { BRISK_API_GUARD(); return SOCP_OK(h) ? (void *)socpm_save_point(((BriskSocp *)h)->M) : NULL; }
BRISK_API int brisk_socp_restore_point(void *h, void *p) { BRISK_API_GUARD(); return SOCP_OK(h) && p ? socpm_restore_point(((BriskSocp *)h)->M, (SocpmPoint *)p) : 1; }   /* (0 restored, 1 refused: another model's point) */
BRISK_API void brisk_socp_point_free(void *p) { BRISK_API_GUARD(); socpm_point_free((SocpmPoint *)p); }

BRISK_API int brisk_solve_file(const char *fname, int nopt, const char *const *opts, BriskResult *res) { BRISK_API_GUARD();
    if (!res) return -1;
    brisk_result_free(res);
    if (!fname) return 2;
    if (opts_bad(nopt, opts)) return 1;
    int argc;
    char **av = make_argv(fname, nopt, opts, &argc);
    if (!av) return -1;
    g_caller = pthread_self();
    STOP_RESET();
    brisk_print_hook = capi_print;
    const int rc = brisk_run(argc, av, res);
    finish();
    free(av);
    brisk_result_kinds(res);     /* (8 December 2026: what the result holds; each file route checks its certificates) */
    return rc;
}

/* A problem in SeDuMi format:  min c'x  s.t.  A x = b,  x in K;  max b'y  s.t.  c - A'y = z in K*.
 * A is m x n by columns (Ap: n + 1 column starts, Ai: rows, 0-based, Ax); K = nf free variables,
 * nl nonnegative ones, second-order cones q[0..nq-1] (x0 >= |x(1:)|), rotated cones r[0..nr-1]
 * (2 x0 x1 >= |x(2:)|^2), semidefinite blocks s[0..ns-1] (each as its d*d entries by columns),
 * in this order. Without semidefinite blocks the problem goes to the SOCP solver (socp.c), with
 * them to the semidefinite solver. The result: brisk_result_sx (x), brisk_result_y, brisk_result_sz
 * (z), status, values (pobj = c'x, dobj = b'y) and errors as for the other calls. */
BRISK_API int brisk_solve_sedumi(int m, int n, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c,
                                 int nf, int nl, int nq, const int *q, int nr, const int *r, int ns, const int *s,
                                 int nopt, const char *const *opts, BriskResult *res) { BRISK_API_GUARD();
    if (!res) return -1;
    brisk_result_free(res);
    if (opts_bad(nopt, opts)) return 1;
    if (m < 0 || n < 0 || nf < 0 || nl < 0 || nq < 0 || nr < 0 || ns < 0 || (nq > 0 && !q) || (nr > 0 && !r) || (ns > 0 && !s) ||
        (m > 0 && !b) || (n > 0 && !c) || csc_bad(n, Ap, Ai, Ax)) return 2;
    long tot = (long)nf + nl;
    for (int k = 0; k < nq; k++) { if (q[k] < 1) return 2; tot += q[k]; }
    for (int k = 0; k < nr; k++) { if (r[k] < 2) return 2; tot += r[k]; }
    for (int k = 0; k < ns; k++) { if (s[k] < 1) return 2; tot += (long)s[k] * s[k]; }
    if (tot != n) return 2;
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) if (Ai[p] < 0 || Ai[p] >= m) return 2;
    SedumiProb P = { m, n, (int *)Ap, (int *)Ai, (double *)Ax, (double *)b, (double *)c, nf, nl, nq, (int *)q, nr, (int *)r, ns, (int *)s };
    SedumiRes R;
    g_caller = pthread_self();
    STOP_RESET();
    brisk_print_hook = capi_print;
    const int rc = brisk_run_sedumi(&P, nopt, (char **)opts, &R);
    finish();
    if (R.status >= 0) {
        res->status = R.status; snprintf(res->status_str, sizeof res->status_str, "%s", R.status_str);
        res->exit_code = rc; res->iters = R.iters; res->m = m; res->pobj = R.pobj; res->dobj = R.dobj; res->time = R.time;
        for (int i = 0; i < 6; i++) res->err[i + 1] = R.err[i];
        res->y = R.y; res->sn = n; res->sx = R.x; res->sz = R.z; res->have_x = ns == 0 || R.have_x;
        R.x = R.y = R.z = NULL;
        /* (8 December 2026, ISSUES 978) what the arrays hold, a certificate checked on the data as given (z then -A'y) */
        sedumi_kinds(&P, res->status, res->have_x, res->sx, res->y, res->sz, &res->pkind, &res->dkind);
    }
    sedumi_result_free(&R);
    brisk_result_kinds(res);
    return rc;
}

/* (10 November 2026, the LP developer, at the owner's request) An LP in general form:
 *     min c'x + c0  s.t.  rl <= A x <= ru,  xl <= x <= xu.
 * A: m x n by columns (Ap: n + 1 column starts, Ai: rows, 0-based, Ax), the shape of brisk_solve_qp's and brisk_solve_socp's
 * rows and bounds; a bound of magnitude 1e20 or more (or infinite) is absent, and a NULL array means no bounds of that kind (as
 * for the QP and SOCP calls; note that an MPS file's default lower bound is 0, here it is absent unless xl gives it). The LP
 * goes to the same path as an MPS file of the same LP (brisk_solve_file): the default race of the interior-point method and
 * the dual simplex method, the presolves, -lpmethod 1-5, the crossover, the log and the Summary, with the same options. The
 * result: status (0 optimal, 1 primal infeasible, 2 dual infeasible, 3 the iteration limit, 4 numerical difficulties, 5 reduced
 * accuracy, 6 the time limit), pobj and dobj (the objective with c0), brisk_result_sx (x, n) when a point is returned
 * (brisk_result_have_x), brisk_result_y (the rows' multipliers, m: >= 0 at rl, <= 0 at ru) and brisk_result_sz (z = c - A'y, n:
 * >= 0 at xl, <= 0 at xu) when the route gives exact duals (the simplex methods and the crossover always; the interior-point
 * method's point when its duals, carried through the presolves (11 November 2026), pass the measure of optimality on the
 * problem as given: the multipliers' signs and a duality gap within 1e-6; NULL otherwise: -lpmethod 4 gives them), iterations
 * and time; as for an MPS file. Returns as brisk_solve_file (2: bad data: a value not
 * finite, an index out of range or columns out of order, rl > ru or xl > xu, a lower bound of +inf or an upper bound of -inf). */
static int lpg_inf(double v) { return !(fabs(v) < 1e20); }
BRISK_API int brisk_solve_lp(int n, int m, const int *Ap, const int *Ai, const double *Ax, const double *c, double c0,
                             const double *rl, const double *ru, const double *xl, const double *xu,
                             int nopt, const char *const *opts, BriskResult *res) { BRISK_API_GUARD();
    if (!res) return -1;
    brisk_result_free(res);
    if (opts_bad(nopt, opts)) return 1;
    if (n < 1 || m < 0 || !Ap || !c || (Ap[n] > 0 && (!Ai || !Ax))) return 2;
    if (Ap[0] != 0) return 2;
    for (int j = 0; j < n; j++) { if (Ap[j + 1] < Ap[j]) return 2; if (!isfinite(c[j])) return 2; }
    for (int p = 0; p < Ap[n]; p++) if (Ai[p] < 0 || Ai[p] >= m || !isfinite(Ax[p])) return 2;
    if (!isfinite(c0)) return 2;
    LpProb L; memset(&L, 0, sizeof L);
    L.m = m; L.n = n; L.Ap = (int *)Ap; L.Ai = (int *)Ai; L.Ax = (double *)Ax; L.c = (double *)c; L.c0 = c0; L.maxim = 0;
    snprintf(L.name, sizeof L.name, "LP");
    double *b = malloc(sizeof(double) * (2 * (size_t)m + 2 * (size_t)n + 1));
    if (!b) return -1;
    L.rl = b; L.ru = b + m; L.l = b + 2 * (size_t)m; L.u = b + 2 * (size_t)m + n;
    for (int i = 0; i < m; i++) {
        const double a = rl ? rl[i] : -INFINITY, u = ru ? ru[i] : INFINITY;
        if (isnan(a) || isnan(u) || a >= 1e20 || u <= -1e20 || (!lpg_inf(a) && !lpg_inf(u) && a > u)) { free(b); return 2; }
        L.rl[i] = lpg_inf(a) ? -LP_INF : a; L.ru[i] = lpg_inf(u) ? LP_INF : u;
    }
    for (int j = 0; j < n; j++) {
        const double a = xl ? xl[j] : -INFINITY, u = xu ? xu[j] : INFINITY;
        if (isnan(a) || isnan(u) || a >= 1e20 || u <= -1e20 || (!lpg_inf(a) && !lpg_inf(u) && a > u)) { free(b); return 2; }
        L.l[j] = lpg_inf(a) ? -LP_INF : a; L.u[j] = lpg_inf(u) ? LP_INF : u;
    }
    int argc;
    char **av = make_argv(NULL, nopt, opts, &argc);
    if (!av) { free(b); return -1; }
    g_caller = pthread_self();
    STOP_RESET();
    brisk_print_hook = capi_print;
    const int rc = brisk_run_lp(&L, argc, av, res);
    finish();
    free(av); free(b);
    brisk_result_kinds(res);     /* (8 December 2026: the LP route set them, its certificates checked on L: lp_result_kinds) */
    return rc;
}

/* (10 November 2026, the SOCP developer, at the owner's request) An SOCP in general form:
 *     min c'x + c0  s.t.  rl <= A x <= ru,  xl <= x <= xu,  x_{Q_k} in a second-order cone (k < nq),  x_{R_k} in a rotated cone (k < nr).
 * A: m x n by columns (Ap: n + 1 column starts, Ai: rows, 0-based, Ax), the shape of brisk_solve_qp's and brisk_solve_lp's rows and
 * bounds; a bound of magnitude 1e20 or more (or infinite) is absent. The cones are lists of variables: second-order cone k is the
 * variables qi[qp[k]], ..., qi[qp[k+1]-1], the first one the cone's head (x_0 >= |x_rest|); rotated cone k is ri[rp[k]], ...,
 * ri[rp[k+1]-1], the first two its heads (2 x_0 x_1 >= |x_rest|^2, x_0, x_1 >= 0). A variable is in at most one cone; a cone's
 * variables may have bounds too. Options as for brisk_solve_sedumi. The problem goes to the SOCP solver in SeDuMi's form: a
 * variable with a finite lower bound is shifted to a nonnegative one, one with only an upper bound is mirrored, a box adds a row,
 * a fixed variable is substituted, an inequality or ranged row gets a slack, a row with no finite bound is dropped. The result:
 * brisk_result_sx (x, n), brisk_result_y (the rows' multipliers, m; 0 on a dropped row), brisk_result_sz (z = c - A'y, n: in the
 * dual cone on each cone, > 0 at a lower bound and < 0 at an upper bound on the other variables), status as brisk_solve_sedumi's,
 * pobj and dobj including c0; brisk_result_dimacs: the errors of the solve in SeDuMi's form. For a dual infeasible problem x is a
 * direction of unbounded descent, for a primal infeasible one y a certificate of infeasibility. Returns as brisk_solve_sedumi
 * (2: bad data: a value not finite, an index out of range, rl > ru or xl > xu, a variable in two cones, a cone too short). */
static int socpg_inf(double v) { return !(fabs(v) < 1e20); }
BRISK_API int brisk_solve_socp(int n, int m, const int *Ap, const int *Ai, const double *Ax, const double *c, double c0,
                               const double *rl, const double *ru, const double *xl, const double *xu,
                               int nq, const int *qp, const int *qi, int nr, const int *rp, const int *ri,
                               int nopt, const char *const *opts, BriskResult *res) { BRISK_API_GUARD();
    if (!res) return -1;
    brisk_result_free(res);
    if (opts_bad(nopt, opts)) return 1;
    if (n < 1 || m < 0 || nq < 0 || nr < 0 || !c || csc_bad(n, Ap, Ai, Ax) || (nq > 0 && (!qp || !qi)) || (nr > 0 && (!rp || !ri))) return 2;
    if (Ap[0] != 0) return 2;
    for (int j = 0; j < n; j++) { if (Ap[j + 1] < Ap[j]) return 2; if (!isfinite(c[j])) return 2; }
    for (int p = 0; p < Ap[n]; p++) if (Ai[p] < 0 || Ai[p] >= m || !isfinite(Ax[p])) return 2;
    if (!isfinite(c0)) return 2;
    #define RL(i) (rl ? rl[i] : -INFINITY)
    #define RU(i) (ru ? ru[i] : INFINITY)
    #define XL(j) (xl ? xl[j] : -INFINITY)
    #define XU(j) (xu ? xu[j] : INFINITY)
    for (int i = 0; i < m; i++) { const double a = RL(i), b = RU(i); if (isnan(a) || isnan(b) || (!socpg_inf(a) && !socpg_inf(b) && a > b) || (a >= 1e20) || (b <= -1e20)) return 2; }
    for (int j = 0; j < n; j++) { const double a = XL(j), b = XU(j); if (isnan(a) || isnan(b) || (!socpg_inf(a) && !socpg_inf(b) && a > b) || (a >= 1e20) || (b <= -1e20)) return 2; }
    int *cone = (int *)malloc(sizeof(int) * (size_t)n); if (!cone) return -1;      /* (the cone of each variable, -1: none) */
    for (int j = 0; j < n; j++) cone[j] = -1;
    if ((nq > 0 && qp[0] != 0) || (nr > 0 && rp[0] != 0)) { free(cone); return 2; }
    for (int k = 0; k < nq + nr; k++) {
        const int *pp = k < nq ? qp : rp, *ii = k < nq ? qi : ri; const int kk = k < nq ? k : k - nq;
        const int len = pp[kk + 1] - pp[kk];
        if (len < (k < nq ? 1 : 2)) { free(cone); return 2; }
        for (int t = pp[kk]; t < pp[kk + 1]; t++) { const int j = ii[t]; if (j < 0 || j >= n || cone[j] >= 0) { free(cone); return 2; } cone[j] = k; }
    }
    /* the variables' kinds: 0 free, 1 shifted (x = l + s), 2 mirrored (x = u - s), 3 fixed, 4 in a cone; a box (kind 1 with a finite
     * upper bound) adds a row s + t = u - l */
    int *kind = (int *)malloc(sizeof(int) * (size_t)n), *col = (int *)malloc(sizeof(int) * (size_t)n), *rowof = (int *)malloc(sizeof(int) * (size_t)(m + 1));
    double *shift = (double *)calloc((size_t)n, sizeof(double));
    if (!kind || !col || !rowof || !shift) { free(cone); free(kind); free(col); free(rowof); free(shift); return -1; }
    int nfree = 0, nnn = 0, nbox = 0, ncb = 0;         /* (ncb: bound rows of cone variables) */
    for (int j = 0; j < n; j++) {
        const double l = XL(j), u = XU(j);
        if (cone[j] >= 0) { kind[j] = 4; ncb += !socpg_inf(l) + !socpg_inf(u) - (!socpg_inf(l) && !socpg_inf(u) && l == u); continue; }
        if (!socpg_inf(l) && !socpg_inf(u) && l == u) { kind[j] = 3; shift[j] = l; }
        else if (!socpg_inf(l)) { kind[j] = 1; shift[j] = l; nnn++; if (!socpg_inf(u)) nbox++; }
        else if (!socpg_inf(u)) { kind[j] = 2; shift[j] = u; nnn++; }
        else { kind[j] = 0; nfree++; }
    }
    /* rows: kept (a finite bound) in order; a one-sided row gets a slack, a ranged one a slack and a row s + t = ru - rl */
    int mk = 0, nslk = 0, nrng = 0;
    for (int i = 0; i < m; i++) {
        const double a = RL(i), b = RU(i);
        if (socpg_inf(a) && socpg_inf(b)) { rowof[i] = -1; continue; }
        rowof[i] = mk++;
        if (!(a == b)) { nslk++; if (!socpg_inf(a) && !socpg_inf(b)) nrng++; }
    }
    /* the SeDuMi form's columns: [free | nonnegative: shifted or mirrored variables, the boxes' second slacks, the rows' slacks, the
     * ranged rows' second slacks, the cone variables' bound slacks | the second-order cones | the rotated cones]; rows: [the kept rows
     * | the boxes' rows | the ranged rows' rows | the cone variables' bound rows] */
    long nqv = 0, nrv = 0; for (int k = 0; k < nq; k++) nqv += qp[k + 1] - qp[k]; for (int k = 0; k < nr; k++) nrv += rp[k + 1] - rp[k];
    const int Nl = nnn + nbox + nslk + nrng + ncb, Nn = nfree + Nl + (int)nqv + (int)nrv, Mm = mk + nbox + nrng + ncb;
    int *q = (int *)malloc(sizeof(int) * (size_t)(nq + 1)), *r = (int *)malloc(sizeof(int) * (size_t)(nr + 1));
    long nzmax = (long)Ap[n] + 2L * nbox + 2L * nslk + 2L * nrng + 2L * ncb + 1;
    int *Bp = (int *)calloc((size_t)Nn + 1, sizeof(int)), *Bi = (int *)malloc(sizeof(int) * (size_t)nzmax);
    double *Bx = (double *)malloc(sizeof(double) * (size_t)nzmax), *bb = (double *)calloc((size_t)Mm + 1, sizeof(double)), *cc = (double *)calloc((size_t)Nn + 1, sizeof(double));
    int *map = (int *)malloc(sizeof(int) * (size_t)n);      /* (the SeDuMi column of each variable, -1: fixed) */
    if (!q || !r || !Bp || !Bi || !Bx || !bb || !cc || !map) { free(cone); free(kind); free(col); free(rowof); free(shift); free(q); free(r); free(Bp); free(Bi); free(Bx); free(bb); free(cc); free(map); return -1; }
    for (int k = 0; k < nq; k++) q[k] = qp[k + 1] - qp[k];
    for (int k = 0; k < nr; k++) r[k] = rp[k + 1] - rp[k];
    /* column positions */
    int pf = 0, pl = nfree, pq = nfree + Nl, pr = pq + (int)nqv;
    for (int j = 0; j < n; j++) { map[j] = -1; if (kind[j] == 0) map[j] = pf++; else if (kind[j] == 1 || kind[j] == 2) map[j] = pl++; }
    for (int k = 0; k < nq; k++) for (int t = qp[k]; t < qp[k + 1]; t++) map[qi[t]] = pq++;
    for (int k = 0; k < nr; k++) for (int t = rp[k]; t < rp[k + 1]; t++) map[ri[t]] = pr++;
    /* the entries by SeDuMi column: first count, then fill (each column's entries in increasing row order: the kept rows' entries come
     * from A by columns in A's order, which is sorted when A is; extra rows follow them) */
    typedef struct { int row; double v; } Ent;
    long ne = 0; Ent *E = (Ent *)malloc(sizeof(Ent) * (size_t)nzmax); int *ecol = (int *)malloc(sizeof(int) * (size_t)nzmax);
    if (!E || !ecol) { free(E); free(ecol); free(cone); free(kind); free(col); free(rowof); free(shift); free(q); free(r); free(Bp); free(Bi); free(Bx); free(bb); free(cc); free(map); return -1; }
    double off = c0;                 /* (the objective's constant: c0 and the shifted and fixed variables' parts) */
    for (int i = 0; i < m; i++) if (rowof[i] >= 0) bb[rowof[i]] = !socpg_inf(RL(i)) ? RL(i) : RU(i);
    for (int j = 0; j < n; j++) {
        const double sg = kind[j] == 2 ? -1.0 : 1.0;
        if (kind[j] != 4 && kind[j] != 0) off += c[j] * shift[j];
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            const int i = Ai[p], rr = rowof[i]; if (rr < 0) continue;
            if (kind[j] != 0 && kind[j] != 4) bb[rr] -= Ax[p] * shift[j];
            if (kind[j] == 3) continue;
            E[ne].row = rr; E[ne].v = sg * Ax[p]; ecol[ne] = map[j]; ne++;
        }
        if (map[j] >= 0) cc[map[j]] = sg * c[j];
    }
    int xr = mk, xc = nfree + nnn;     /* (the next extra row and the next nonnegative slack column) */
    for (int j = 0; j < n; j++) if (kind[j] == 1 && !socpg_inf(XU(j))) {      /* a box: s + t = u - l */
        E[ne].row = xr; E[ne].v = 1.0; ecol[ne] = map[j]; ne++;
        E[ne].row = xr; E[ne].v = 1.0; ecol[ne] = xc++; ne++;
        bb[xr++] = XU(j) - XL(j);
    }
    int *slk = (int *)malloc(sizeof(int) * (size_t)(m + 1)), *pos = (int *)malloc(sizeof(int) * (size_t)(Nn + 1));
    if (!slk || !pos) { free(slk); free(pos); free(E); free(ecol); free(cone); free(kind); free(col); free(rowof); free(shift); free(q); free(r); free(Bp); free(Bi); free(Bx); free(bb); free(cc); free(map); return -1; }
    for (int i = 0; i < m; i++) slk[i] = -1;
    for (int i = 0; i < m; i++) {
        if (rowof[i] < 0) continue;
        const double a = RL(i), b = RU(i);
        if (a == b) continue;
        slk[i] = xc;
        E[ne].row = rowof[i]; E[ne].v = !socpg_inf(a) ? -1.0 : 1.0; ecol[ne] = xc++; ne++;     /* (a x - s = rl, or a x + s = ru) */
    }
    for (int i = 0; i < m; i++) {
        if (rowof[i] < 0 || slk[i] < 0 || socpg_inf(RL(i)) || socpg_inf(RU(i))) continue;
        E[ne].row = xr; E[ne].v = 1.0; ecol[ne] = slk[i]; ne++;            /* a ranged row: s + t = ru - rl */
        E[ne].row = xr; E[ne].v = 1.0; ecol[ne] = xc++; ne++;
        bb[xr++] = RU(i) - RL(i);
    }
    /* (8 December 2026) cbr: a cone variable's bound rows, [2 j] its lower (or fixing) row, [2 j + 1] its upper row (-1: none),
     * whose multipliers are its bounds' part of a Farkas certificate (below) */
    int *cbr = (int *)malloc(sizeof(int) * (2 * (size_t)n + 1));
    if (!cbr) { free(slk); free(E); free(ecol); free(cone); free(kind); free(col); free(rowof); free(shift); free(q); free(r); free(Bp); free(Bi); free(Bx); free(bb); free(cc); free(map); return -1; }
    for (int j = 0; j < 2 * n; j++) cbr[j] = -1;
    for (int j = 0; j < n; j++) {                                          /* a cone variable's bounds: x - s = l, x + t = u, x = l */
        if (kind[j] != 4) continue;
        const double l = XL(j), u = XU(j);
        if (!socpg_inf(l) && !socpg_inf(u) && l == u) { cbr[2 * j] = xr; E[ne].row = xr; E[ne].v = 1.0; ecol[ne] = map[j]; ne++; bb[xr++] = l; continue; }
        if (!socpg_inf(l)) { cbr[2 * j] = xr; E[ne].row = xr; E[ne].v = 1.0; ecol[ne] = map[j]; ne++; E[ne].row = xr; E[ne].v = -1.0; ecol[ne] = xc++; ne++; bb[xr++] = l; }
        if (!socpg_inf(u)) { cbr[2 * j + 1] = xr; E[ne].row = xr; E[ne].v = 1.0; ecol[ne] = map[j]; ne++; E[ne].row = xr; E[ne].v = 1.0; ecol[ne] = xc++; ne++; bb[xr++] = u; }
    }
    /* by columns (counting sort; within a column the entries keep their order: A's rows, then the extra rows in increasing order) */
    for (long e = 0; e < ne; e++) Bp[ecol[e] + 1]++;
    for (int j = 0; j < Nn; j++) Bp[j + 1] += Bp[j];
    memcpy(pos, Bp, sizeof(int) * (size_t)(Nn + 1));
    for (long e = 0; e < ne; e++) { const int k = pos[ecol[e]]++; Bi[k] = E[e].row; Bx[k] = E[e].v; }
    free(pos);
    free(E); free(ecol);
    const int rc = brisk_solve_sedumi(Mm, Nn, Bp, Bi, Bx, bb, cc, nfree, Nl, nq, q, nr, r, 0, NULL, nopt, opts, res);
    /* back to the problem as given. (8 December 2026, ISSUES 978) By what the result holds (brisk_solve_sedumi checked its
     * certificates on the SeDuMi form): a point with the shifts, a ray without them (the shift vector had been returned as x
     * of a primal infeasible problem); the rows' multipliers, z = c - A'y for a dual point and -A'y for a Farkas certificate
     * (c had been returned as z of a dual infeasible problem); each certificate checked again on the problem as given, the
     * multipliers of the boxes' and ranges' rows folded into z and y (a box's or a range's two rows give one multiplier whose
     * support value is at least theirs: the certificate stays one), those of a cone variable's bound rows kept apart as its
     * bounds' part w */
    if (res->status >= 0) {
        const int pk = res->pkind, dk = res->dkind;
        double *x = pk > 0 && res->sx ? (double *)malloc(sizeof(double) * (size_t)n) : NULL;
        double *y = dk > 0 && res->y ? (double *)calloc((size_t)m + 1, sizeof(double)) : NULL;
        double *z = dk > 0 && res->y ? (double *)malloc(sizeof(double) * (size_t)n) : NULL;
        double *w = dk == 2 && res->y && nq + nr > 0 ? (double *)calloc((size_t)n + 1, sizeof(double)) : NULL;
        if (x) for (int j = 0; j < n; j++) {
            const int ray = pk == 2;      /* (a direction: no shifts) */
            const double v = map[j] >= 0 ? res->sx[map[j]] : 0.0;
            x[j] = kind[j] == 1 ? (ray ? 0.0 : shift[j]) + v : kind[j] == 2 ? (ray ? 0.0 : shift[j]) - v : kind[j] == 3 ? (ray ? 0.0 : shift[j]) : v;
        }
        if (y && z) {
            for (int i = 0; i < m; i++) y[i] = rowof[i] >= 0 ? res->y[rowof[i]] : 0.0;
            for (int j = 0; j < n; j++) { double v = dk == 2 ? 0.0 : c[j]; for (int p = Ap[j]; p < Ap[j + 1]; p++) v -= Ax[p] * y[Ai[p]]; z[j] = v; }
            if (w) for (int j = 0; j < n; j++) w[j] = (cbr[2 * j] >= 0 ? res->y[cbr[2 * j]] : 0.0) + (cbr[2 * j + 1] >= 0 ? res->y[cbr[2 * j + 1]] : 0.0);
        } else { free(y); free(z); y = z = NULL; }
        int npk = x ? pk : 0, ndk = y ? dk : 0;
        if (npk == 2 || ndk == 2) {
            LpgForm F; memset(&F, 0, sizeof F);
            F.n = n; F.m = m; F.Ap = Ap; F.Ai = Ai; F.Ax = Ax; F.c = c; F.rl = rl; F.ru = ru; F.xl = xl; F.xu = xu; F.sg = 1; F.binf = 1e20;
            F.nq = nq; F.qp = qp; F.qi = qi; F.nr = nr; F.rp = rp; F.ri = ri;
            if (npk == 2 && !lpg_ray_check(&F, x, NULL)) npk = 0;
            if (ndk == 2 && !lpg_farkas_check(&F, y, w, NULL, NULL)) ndk = 0;
        }
        free(w);
        free(res->sx); free(res->sz); free(res->y);
        res->sx = x; res->sz = z; res->y = y; res->sn = n; res->m = m;
        res->pkind = npk; res->dkind = ndk; res->have_x = npk == 1;
        if (res->status != 1 && res->status != 2) { res->pobj += off; res->dobj += off; }
        brisk_result_kinds(res);
    }
    #undef RL
    #undef RU
    #undef XL
    #undef XU
    free(slk); free(cbr); free(cone); free(kind); free(col); free(rowof); free(shift); free(q); free(r); free(Bp); free(Bi); free(Bx); free(bb); free(cc); free(map);
    return rc;
}
