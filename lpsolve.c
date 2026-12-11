/* lpsolve.c - a primal-dual interior-point method for linear programs in bounded standard form
 *
 *     min c'x,   A x = b,   0 <= x_j <= u_j   (u_j = +inf: no upper bound; the first nfree
 *                                              columns are free: a proximal term)
 *
 * Mehrotra's predictor-corrector from an infeasible start, with
 *   - upper bounds kept as bounds (x + s = u, multipliers w): the normal equations are
 *     A Theta A' dy = r with Theta_j = 1 / (z_j / x_j + w_j / s_j): no rows for the bounds;
 *   - the normal equations factored by the supernodal sparse Cholesky code (sparsechol.c: AMD
 *     order, BLAS panels, dependent rows by tiny-pivot replacement), assembled row by row into
 *     the pattern of A A' of the sparse columns;
 *   - dense columns (long against the others) left out of the factored matrix and brought back
 *     by the Schur complement of the Sherman-Morrison-Woodbury formula;
 *   - every solve refined by preconditioned CG on the true matrix A Theta A' (one or two steps
 *     in the regular case, more when pivots were replaced or dense columns are ill-conditioned);
 *   - separate primal and dual step lengths, Gondzio's multiple centrality correctors (their
 *     number from the cost of a factorization against a solve, by flop counts);
 *   - Ruiz equilibration of A; termination on the residuals and the gap of the problem as given.
 * The method has no certificate of infeasibility: when the iteration diverges or stalls the
 * caller hands the problem to the SOCP solver (homogeneous self-dual model).                   */
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#define LP_FTZ_NT 256
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>
#include "brisk.h"
#include "lpsolve.h"
#include "blas_one.h"
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct SChol SChol;
SChol *schol_analyze_adj(int m, int *deg, int **nbr, size_t fillcap);
int    schol_amd_estimate(int m, const int *deg, int *const *nbr, double *flops_out, double *nnz_out);
int    schol_amd_estimate_cap(int m, const int *deg, int *const *nbr, const volatile double *cap, double *flops_out, double *nnz_out);
void   schol_free(SChol *S);
double *schol_values(SChol *S);
size_t schol_offset(const SChol *S, size_t r, size_t c);
void   schol_set_tinypiv(SChol *S, double t);
void   schol_set_tinywide(SChol *S, double f);
void   schol_set_tinydag(SChol *S, int on);
void   schol_set_lpsmall(SChol *S, int on);
int    schol_factor(SChol *S, double shift);
void   schol_set_inplace_nomv(SChol *S, int on);
void   schol_set_stop(SChol *S, const volatile int *f, double deadline);
int    schol_stopped(const SChol *S);
void   schol_set_analysis_stop(const volatile int *f, double deadline);
size_t schol_lsolve_block_scratch(const SChol *S, int nrhs);
double schol_lsolve_flops(const SChol *S);
double schol_sn_solve_flops(const SChol *S, int k);
const int *schol_iperm(const SChol *S);
void   schol_lsolve_block(const SChol *S, double *Xt, int nrhs, double *acc);
void   schol_ltsolve_block(const SChol *S, double *Xt, int nrhs, double *acc);
void   schol_solve(const SChol *S, double *b, double *work);
double schol_lsolve_sparse_flops(const SChol *S, const int *bi, int nb, int *sn, char *mark);
size_t schol_nnz(const SChol *S);
int    schol_set_amd(int mode);
void   schol_zero(SChol *S);
double schol_flops(const SChol *S);
int    schol_ntiny(const SChol *S);
void   schol_set_solve_seq(int on);
void   schol_set_perm(const int *perm);
void   schol_set_nd(int on);
double schol_set_amalg(double f);
int schol_set_amalg_siblings(int on);
void schol_set_amalg_wide_width(int w, double f);

static double lp_time(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
/* (26 October 2026) the solve's deadline (lp_time seconds, 0: none) and stop flag, for the analysis before the iterations:
 * the estimates of the forms and of the dense columns' choices (AMD's counts) looked at neither, and the estimate of a
 * large LP's primal form took 23 s past a time limit of 10 s (opm2-z12-s8, the mixed-integer developer's first LP).
 * Set by lpipm_solve on its thread, taken over by the threads of the dense-column choice, handed to AMD (amd_2.c) */
static __thread double ne_dl = 0;
static __thread const volatile int *ne_stopf = NULL;
#define LP_PCG_W 100.0    /* (the speed of a factorization's flops against a product with A Theta A' per entry: the budget of the solves without a factorization, below) */
#ifdef HAVE_AMD
extern __thread double brisk_amd_deadline;
extern __thread const volatile int *brisk_amd_stop;
#endif
static int ne_expired(void) { return (brisk_flag_get(ne_stopf)) || (ne_dl > 0 && lp_time() > ne_dl); }
/* (8 December 2026, the C library's audit, ISSUES 978) xm and xz inside a parallel region under BRISK_PAR_GUARD (the estimates of the dense
 * columns' choices, ne_dense_choice_len): a failure ends that estimate and is raised after the region (brisk.h,
 * brisk_par_fatal); everywhere else exit, as before. pxm and pxz, for the allocations on the threads of a region whose
 * callers test for NULL: the failure is recorded and NULL returned (brisk_par_fail), the thread skips its share, and the
 * thread that started the region raises it after; outside a region, and on the command line, as xm */
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "brisk: out of memory (LP solver)\n"); brisk_par_fatal(1); } return p; }
static void *xz(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) { fprintf(stderr, "brisk: out of memory (LP solver)\n"); brisk_par_fatal(1); } return p; }
static void *pxm(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "brisk: out of memory (LP solver)\n"); brisk_par_fail(1); } return p; }
static void *pxz(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) { fprintf(stderr, "brisk: out of memory (LP solver)\n"); brisk_par_fail(1); } return p; }
static double dot(int n, const double *a, const double *b) { double s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
static double nrminf(int n, const double *a) { double s = 0; for (int i = 0; i < n; i++) { const double v = fabs(a[i]); if (v > s) s = v; } return s; }

typedef struct {
    int m, n;
    int *Ap, *Ai; double *Ax;          /* scaled A by columns (rows ascending in a column) */
    int *Rp, *Rj, *Rq; double *Rx;     /* the sparse columns by rows; Rq: the position of the entry in its column */
    double *b, *c, *u; char *bd, *fr, *ufar;  /* scaled data; bd[j]: x_j has an upper bound; fr[j]: x_j is free */
    double *rs, *cs;                   /* row and column scales: A_scaled = diag(rs) A diag(cs) */
    int nd, *dcol; char *isd;          /* dense columns */
    double worstrow;                   /* (25 November 2026) the largest row residual (inf-norm, the solve's units) of the iteration's bordered solves */
    int bord, noborder, nbw, bwtried, qdgm, mixed, nomix, dregop, *bwk; double *qdres, *dwk; size_t *Bo; double *bw;   /* (nbw, bwk: the weak rows ordered after the border) */  /* (2 November 2026, BRISK_LPBORDER, an experiment) the dense columns as border rows of a
                                          quasidefinite matrix [M_s A_d; A_d' -Theta_d^-1] ordered last: their count, the offsets of their
                                          entries (per dense column: its rows, then its diagonal), the solves' work (2 (m + nd) + 2) */
    char *djoin; int njoin;            /* (1 November 2026) long columns kept in the factored part after a loss of the correction's accuracy */
    int nfree, qdloop;                 /* the free columns (the first nfree); qdloop: the iterations under way (the start uses the
                                        * free columns' weight 1) */
    double qtgt;                       /* (4 November 2026, BRISK_LPFREEQDTGT) a free column's diagonal in the bordered system that the
                                        * refinement solves, in the iterations (kkt_solve_qd) */
    double *qv;                        /* (work: m + n + nd values) */
    SChol *sc; int *Mp, *Mi; size_t *Mo;   /* the lower pattern of A_s A_s' by columns: rows Mi >= the column, offsets Mo */
    double *V, *G, *gw;                /* dense columns: V = M_s^-1 A_d (m x nd), G = Theta_d^-1 + A_d' V = L L' */
    /* (22 October 2026) the rows the dense columns alone cover: their diagonal (from the dense columns) put into the
     * factored matrix and taken out again as the last nE columns of the correction, which is then indefinite: V has
     * nd + nE columns, G = C^-1 + U' V with U = [A_d, e_E], C = diag(Theta_d, -Edel), factored by Bunch-Kaufman */
    int nE, *Erow, *Gpiv; double *Edel, *Gwork, *Glam; int lGwork; int dbg_prec;
    int ntcap, Ecap;                 /* (1 November 2026) the capacities of G, gw, Wp, Gpiv, Gwork, Glam (nd + nE) and of Erow, Edel */
    int bdyn;                        /* (7 November 2026) a factorization failed on a dense column's pivot: those replaced from here */
    int andon, nweak;                /* (1 November 2026) the weak rows taken out (after a loss of the correction); their number at the last factorization */
    /* (22 October 2026) W = L^-1 P U, sparse (the forward solves of U's columns reach few supernodes), by columns:
     * G = C^-1 + W'W, and a solve P' L^-T (L^-1 P r - W G^-1 W' L^-1 P r): one solve and two passes over W. xw (m,
     * zeros), wmark (supernodes, zeros), wsn: the sparse solves' work */
    int *Wp, *Wi, Wcap; double *Wx, *xw; char *wmark; int *wsn;
    size_t *Wrp; int *Wrc; double *Wrv; int Wrok;   /* (1 November 2026) W by rows (permuted rows; columns increasing), for the solves' correction on the threads */
    int nthw; double **xw_t; char **wmark_t; int **wsn_t;   /* (23 October 2026) per-thread work of the dense columns' solves */
    double *Vw;                        /* (22 October 2026) the work of the solve of V's columns at once (m x nd) */
    double *theta;
    double *w1, *w2, *w3, *w4, *wn, *acc; long nref; double worst;   /* work: m, m, m, n, m */
    double *pr, *pz, *pp, *pq;         /* CG work (m) */
    double jac_step;                   /* (2 December 2026) the shorter step length of the last iteration without a factorization, -1 none */
    long jac_cg0, jac_cap;             /* (10 November 2026) the conjugate gradients' steps at the start of an iteration without a
                                          factorization, and the steps its solves may take (their counted work within half a
                                          factorization's) */
    volatile int *fact_ms;              /* (LpIpmOpts.fact_ms) where the last factorization's time is published */
    double res_inf;                    /* (the same limit for the bordered system's row block, largest entry; 0: none) */
    double jac_atol;                   /* (2 December 2026) a solve of an iteration without a factorization may stop at this residual norm: a tenth of the primal residual's */
    int jac, jac_off; double *jd; long njac;   /* (10 November 2026) this iteration without a factorization: the
                                          conjugate gradients preconditioned by the normal equations' diagonal (jd its
                                          inverse); jac_off once such a solve failed; njac the iterations so solved */
    double reg;
    double pdreg;                      /* (22 October 2026, BRISK_LPPDREG, an experiment, 0 off) the primal-dual regularization
                                          delta: Theta = 1 / (z/x + w/s + delta), A Theta A' + delta I, the proximal centres at
                                          the iterate (the right-hand sides unchanged) */
    double pdd;                        /* (the same night) the dual part when on (BRISK_LPPDDUAL; by default the same as pdreg) */
    int relon;                         /* (2 December 2026) the columns kept apart by structure: the relative dual shift of the factor switched on (at the first loss of the solves' accuracy, see the iteration's check) */
    double pdrel, *dreg;               /* (the same night, BRISK_LPPDREL=eps, an experiment) with the regularization on, the dual
                                          part also eps M_ii per row, scaled to the matrix: dreg[i] at each factorization */
    double tinyth;                   /* the tiny-pivot threshold of the factorizations */
    int tinyup_tried;                /* (4 November 2026) the threshold raised once after failed solves (tried; kept or undone) */
    long nfact, nsolve, ncg, nprec; int ntiny;
    /* (8 December 2026, a test: BRISK_LPSPREC) the factor in single precision: Ff the scaled matrix and then its factor (m x m,
     * lower), Fd the scaling, Fw a work vector; fsp: the present factor is that one; fsp_off: no more (a solve missed its
     * target, or the factorization failed); nfsp: their number; fsp_cg0, fsp_ns0: the counts at the last factorization */
    float *Ff, *Fw; double *Fd; int fsp, fsp_off; long nfsp, fsp_cg0, fsp_ns0;
    double t_fact, t_solve, t_asm, t_dense;
    double w_sp_flops;              /* the sparse forward solves of W's columns: their counted multiplications (0: not yet) */
    double *Z; size_t Zcap; int zok;  /* Z = M_s^-1 U with the blocks (chunks of 32 columns, each m rows of 32 in the permuted ordering): the correction around the full solve */
    int znot;                         /* (31 October 2026) the correction around the full solve lost its accuracy: the two sweeps with W from here */
    int fstop;                      /* the last factorization was stopped (the stop flag or the deadline), not failed */
    double **acc_t; int nacc_t;          /* 17 October 2026: per-thread accumulators of the assembly */
    int *Fp, *Fj; double *Fx;          /* 18 October 2026: all of A by rows (columns ascending), for A x on the threads */
    double asmw;                       /* the assembly's work: the products of A_s Theta A_s', sum over the sparse columns of len (len + 1) / 2 */
    int dasm, nsc, *scol; double *Md, *Wd; int wdc;   /* 18 October 2026 (LP/SOCP): A_s Theta A_s' by dsyrk (dense; scol: the sparse columns, Wd: m x wdc) */
    int est;                           /* ne_setup for a cost estimate only (AMD, no offsets) */
    int est_nd;                        /* (2 November 2026) an estimate with the ordering the factorization uses (the nested dissection), not AMD's count */
    double dthr;                       /* > 0: the length above which a column is dense (the cost-based choice, ne_dense_choice) */
    long *sepsz; int sepsz_own;        /* (25 November 2026) dthr <= -2: each column's subtree size (ne_sep_sizes), the columns of -dthr or more kept apart; owned or the caller's */
    int *seppos;                       /* ... and each row's and column's position in the dissection's order (m + n; with sepsz, owned or the caller's) */
    double est_budget, est_lb; long est_w;   /* the estimate's budget; its lower bound on the flops when it is exceeded */
    int est_pat;                            /* (the lower bound from the sparse columns' pattern alone: it holds for any choice that keeps more of them) */
    int est_full;                           /* (24 November 2026) the pattern of the normal equations is full (every entry) */
    int est_stop;                           /* (24 November 2026) the estimate was stopped (a bound above its budget or cap, the clock, the flag): est_lb is then a lower bound, not AMD's complete count */
    int est_ndb;                            /* (15 November 2026) the lower bound from the dense columns' part alone: it says nothing of a choice with fewer apart */
    const volatile double *est_cap;         /* (may be NULL) a cap on the estimate's AMD count, lowered while it runs */
    double *vpart;                     /* (the partial sums of the O(n) passes, one per chunk of LPV_CH columns) */
} LpS;

/* 18 October 2026: with four threads and A of 1e5 entries or more the products run on the threads: A'y by columns
 * (each x_j its own sum), A x as a gather by rows from a row copy whose entries are in ascending column order - the
 * order in which the scatter by columns adds into y_i, so the same sums */
static int lp_apar(const LpS *S) {
    return S->Fp && S->Ap[S->n] >= 100000 && omp_get_max_threads() > 1 && !omp_in_parallel();
}
static void A_mul(const LpS *S, const double *x, double *y) {           /* y = A x */
    if (lp_apar(S)) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < S->m; i++) { double v = 0; for (int q = S->Fp[i]; q < S->Fp[i + 1]; q++) { const double xj = x[S->Fj[q]]; if (xj != 0.0) v += S->Fx[q] * xj; } y[i] = v; }
        return;
    }
    for (int i = 0; i < S->m; i++) y[i] = 0;
    for (int j = 0; j < S->n; j++) { const double xj = x[j]; if (xj != 0.0) for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) y[S->Ai[p]] += S->Ax[p] * xj; }
}
static void At_mul(const LpS *S, const double *y, double *x) {          /* x = A' y */
    #pragma omp parallel for schedule(static) if (lp_apar(S))
    for (int j = 0; j < S->n; j++) { double s = 0; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) s += S->Ax[p] * y[S->Ai[p]]; x[j] = s; }
}
/* 21 October 2026 (LP/SOCP): the O(n) passes of the iteration on the threads for LPs of at least LPV_MIN columns (the
 * residuals, mu, Theta, the right-hand sides, the step lengths, the updates; transport_1000, a million columns: 8.2 of the
 * 18.6 s of its iterations were these passes, sequential). The elementwise passes and the minima and maxima give the same
 * bits at any thread count; the sums run over fixed chunks of LPV_CH columns whose partial sums are added in order, so
 * they too are the same at any thread count (and below LPV_MIN columns everything is as before). */
#define LP_NDMAX 2048       /* the most columns kept apart from the factor when the cost model chooses them */
/* (25 November 2026) the columns kept apart by structure with the primal and dual shifts on (BRISK_LPSEPREG, 1; 0: without
 * them, and then at most LP_NDMAX columns): rho = delta = 1e-8 and a dual shift of 1e-12 of each row's whole weight (its
 * kept columns' part included) in the factor only. With the shifts the bordered matrix is quasi-definite at every pivot, in
 * any order, so the number of kept columns needs no cap (rail02, LP: 6,482 columns; physiciansched3-3, LP: 8,011) */
/* (25 November 2026) set around the pricing of a candidate (ne_cost_nd): METIS's dissection and AMD only, without nd.c's
 * dissection, whose budget is that of a set-up (dlr1, LP: 11.4 s for a candidate that was then not taken) */
static _Thread_local int g_price_metis = 0;
static int lp_relfirst(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_LPRELFIRST"); v = e_ ? atoi(e_) : 0; } return v; }     /* (a test: 1, the relative shift of the factor from the first iteration) */
static int lp_sepreg(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_LPSEPREG"); v = e_ ? atoi(e_) : 1; } return v; }
/* the absolute floor of the refinement of a step's rows (A dx = rb): below it the residual is not refined further.
 * BRISK_LPREFFL (a test) */
static double lp_reffl(void) { static double v = -1; if (v < 0) { const char *e_ = getenv("BRISK_LPREFFL"); v = e_ ? atof(e_) : 1e-13; } return v; }
static _Thread_local int g_sep_skip = 0;     /* (set around a choice of the dense columns that must not keep columns apart by structure) */
/* (3 December 2026) while the primal and the dual form are priced one after the other (g_sep_forms), a dissection of the
 * first form's graph of rows and columns that promises nothing (its own order at half the target or more) is not
 * repeated on the second form: the two graphs are the same matrix's, rows and columns exchanged, so a separator of one is
 * a separator of the other, and without small separators the most the second form gains from columns apart is the first
 * form's cost. robust_regression-27 (LP of the outside benchmark): the dual form 1.75e10 operations an iteration, nothing
 * found; the primal form 3.4e11, dissected again (0.18 s of a 3.5 s solve) for 3,750 columns apart at 1.74e10, the dual's
 * cost, which is then the form used */
static _Thread_local int g_sep_forms = 0, g_sep_none = 0;
/* (25 November 2026) The factorization's cost in time, measured on eight LPs with and without columns kept apart (ex10,
 * triptim1, neos-5044663-wairoa, Linf_520c, rail02, physiciansched3-3, degme, neos-5104907-jarama; four threads): a
 * factorization takes operations / 1.7e11 seconds and 3.7e-10 s for each entry of the updates between supernodes
 * (schol_upd_entries), within 25 % on both forms: an update entry weighs LP_UPDW = 63 operations of the dense kernels.
 * Used where two analysed factors are compared (the confirmation of the columns kept apart by structure, after the set-up).
 * g_sep_cy, g_sep_ythr: the cost in time and the threshold of the choice by length that the selection by structure was
 * taken against, set by ne_dense_choice and read once, right after it, by the solve's first set-up. */
#define LP_UPDW 63.0
static _Thread_local double g_sep_cy = 0, g_sep_ythr = 0;
/* (27 October 2026) from 20,000 columns, before 100,000: the interior-point method alone 4-10 % faster on LPs of 20,000 to
 * 100,000 columns (pds-20, LP: 2.87 -> 2.57 s; pds-10, ken-18, cre-b, pilot87 alike), the race of the methods unchanged
 * (Kennington 0.98 and 0.99 in two runs; 1.004 on the 237 MIPLIB relaxations, 0.999 on the 26 it touches).
 * BRISK_LPVMIN=k: from k columns */
static int lpv_min(void) { static int v = -1; if (v < 0) { const char *e = getenv("BRISK_LPVMIN"); v = e ? atoi(e) : 20000; } return v; }
#define LPV_MIN lpv_min()
#define LPV_CH 16384
static int lpv_par(const LpS *S) {
    return S->n >= LPV_MIN && omp_get_max_threads() > 1 && !omp_in_parallel();
}
#define LPV_FOR _Pragma("omp parallel for schedule(static) if (lpv_par(S))")
/* res += the sum over the columns j of what the body adds to v */
#define LPV_SUM(res, ...) do { const int n_ = S->n; \
    if (n_ >= LPV_MIN) { const int nch_ = (n_ + LPV_CH - 1) / LPV_CH; double *pt_ = S->vpart; \
        _Pragma("omp parallel for schedule(static) if (lpv_par(S))") \
        for (int c_ = 0; c_ < nch_; c_++) { double v = 0; const int j1_ = (c_ + 1) * LPV_CH < n_ ? (c_ + 1) * LPV_CH : n_; \
            for (int j = c_ * LPV_CH; j < j1_; j++) { __VA_ARGS__; } pt_[c_] = v; } \
        for (int c_ = 0; c_ < nch_; c_++) (res) += pt_[c_]; \
    } else { double v = 0; for (int j = 0; j < n_; j++) { __VA_ARGS__; } (res) += v; } } while (0)
/* q = A Theta A' v (the true matrix: the regularization is in the factor, the preconditioner, only) */
static void M_mul(LpS *S, const double *v, double *q) {
    At_mul(S, v, S->wn);
    LPV_FOR for (int j = 0; j < S->n; j++) S->wn[j] *= S->theta[j];
    A_mul(S, S->wn, q);
    if (S->pdreg > 0) for (int i = 0; i < S->m; i++) q[i] += (S->pdd + (S->dregop ? S->dreg[i] : 0.0)) * v[i];
}
static void ne_prec(LpS *S, const double *r, double *z);
/* (8 December 2026, a test: BRISK_LPJACBORD=1) the iterations without a factorization also when dense columns are kept apart
 * as rows of the factorized matrix */
static int lp_jacbord(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_LPJACBORD"); v = e_ ? atoi(e_) : 0; } return v; }
/* (31 October 2026) the width of the blocks of right-hand sides of the dense columns' solves (W, Z): fixed, so that each
 * column's arithmetic is the same at any thread count */
#ifndef LP_ZCB
#define LP_ZCB 64     /* (energy Q017, LP: 64 columns 0.37 s of blocked solves a factorization, 32 columns 0.53 s) */
#endif
/* the columns a0..a1-1 of a block held transposed (Xt: m rows of cb, row i the permuted index i) as sparse columns, rows
 * increasing: two passes along the rows (the block read in its own order, not column by column at a stride of cb) */
static void lp_chunk_extract(const double *Xt, int m, int cb, int a0, int a1, int **ci, double **cv, int *cn) {
    const int w = a1 - a0;
    int cnt[LP_ZCB]; for (int c = 0; c < w; c++) cnt[c] = 0;
    for (int i = 0; i < m; i++) { const double *r = Xt + (size_t)i * cb; for (int c = 0; c < w; c++) cnt[c] += r[c] != 0.0; }
    int pos[LP_ZCB];
    int ok = 1;     /* (8 December 2026, the C library's audit, ISSUES 978) on the threads of a region: a failed allocation leaves the chunk empty */
    for (int c = 0; c < w; c++) { ci[a0 + c] = pxm(sizeof(int) * ((size_t)cnt[c] + 1)); cv[a0 + c] = pxm(sizeof(double) * ((size_t)cnt[c] + 1)); cn[a0 + c] = cnt[c]; pos[c] = 0; ok &= ci[a0 + c] && cv[a0 + c]; }
    if (!ok) { for (int c = 0; c < w; c++) cn[a0 + c] = 0; return; }
    for (int i = 0; i < m; i++) {
        const double *r = Xt + (size_t)i * cb;
        for (int c = 0; c < w; c++) { const double v = r[c]; if (v != 0.0) { const int q = pos[c]++; ci[a0 + c][q] = i; cv[a0 + c][q] = v; } }
    }
}
/* the factorization of A_s Theta A_s' + reg (and the Schur complement of the dense columns); 0: done */
static int ne_factor(LpS *S) {
    const double t0 = lp_time();
    const int m = S->m;
    /* (31 October 2026) past the deadline or stopped: no factorization (zeroing a large factor is itself seconds of page
     * faults: 1.7 GB on degenerate_cover scale 4, LP) */
    S->fstop = 0;
    if (ne_expired()) { S->fstop = 1; return 1; }
    /* (25 November 2026, a test with BRISK_LPPDREL) the relative dual shift with columns kept as a border: of the row's whole
     * weight, the kept columns' part (S->dwk) included. A row whose weight is in the kept columns has a small diagonal in
     * the sparse part, and a shift relative to that alone protects nothing */
    if (S->dreg && S->pdreg > 0 && S->bord && S->nd > 0) {
        if (!S->dwk) S->dwk = xm(sizeof(double) * ((size_t)m + 1));
        memset(S->dwk, 0, sizeof(double) * (size_t)m);
        for (int k = 0; k < S->nd; k++) { const int j = S->dcol[k]; const double tj = S->theta[j]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) S->dwk[S->Ai[p]] += tj * S->Ax[p] * S->Ax[p]; }
    } else if (S->dwk) { free(S->dwk); S->dwk = NULL; }
    schol_set_stop(S->sc, ne_stopf, ne_dl > 0 ? omp_get_wtime() + (ne_dl - lp_time()) : 0.0);
    schol_zero(S->sc);
    /* (10 November 2026) and again after the zeroing, seconds on a large factor (2.4 GB on the network LP of 60,000 nodes, E0005_3):
     * the race's dual simplex job may have won meanwhile */
    if (ne_expired()) { S->fstop = 1; return 1; }
    double *pm = schol_values(S->sc);
    /* 17 October 2026: the columns of M on the threads (each its own accumulator; a column's entries are summed in
     * the same order, so the same results): the assembly was two thirds of the factorizations' time on osa-30. */
    int nt = 1;
#ifdef _OPENMP
    /* (24 November 2026) on the threads also when the assembly's work is large while M is small: an LP of few rows and many columns
     * (eilA101-2, LP: 100 rows, 65,832 columns, M of 5,050 entries, 7.8e6 products an assembly: 0.86 s of the iterations' 1.57 s on
     * one thread). BRISK_LPASMTHR: the work from which the threads are used (a test) */
    static double asmthr = -1; if (asmthr < 0) asmthr = getenv("BRISK_LPASMTHR") ? atof(getenv("BRISK_LPASMTHR")) : 5e5;
    if ((S->Mp[m] >= 100000 || S->asmw >= asmthr) && !omp_in_parallel()) nt = omp_get_max_threads();
#endif
    if (nt > 1 && !S->acc_t) { S->acc_t = xm(sizeof(double *) * (size_t)nt); S->nacc_t = nt; for (int t = 0; t < nt; t++) S->acc_t[t] = xm(sizeof(double) * (size_t)(m + 1)); }
    if (nt > S->nacc_t) nt = S->nacc_t > 0 ? S->nacc_t : 1;
    if (S->dasm) {
        /* 18 October 2026 (LP/SOCP): A_s Theta A_s' as dsyrk products of blocks of columns of A_s Theta^1/2, made
         * dense (m x wdc), then the pattern's entries copied into the factor (see ne_setup for the choice) */
        const double one = 1.0; double beta = 0.0;
        for (int c0 = 0; c0 < S->nsc; c0 += S->wdc) {
            if (ne_expired()) { S->fstop = 1; return 1; }      /* (10 November 2026: block by block, the stop or the deadline) */
            const int kk = S->nsc - c0 < S->wdc ? S->nsc - c0 : S->wdc;
            memset(S->Wd, 0, sizeof(double) * (size_t)m * (size_t)kk);
            for (int t = 0; t < kk; t++) {
                const int j = S->scol[c0 + t]; const double f = sqrt(S->theta[j]); double *wc = S->Wd + (size_t)t * m;
                for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) wc[S->Ai[p]] = f * S->Ax[p];
            }
            /* (28 October 2026) the product by strips of 128 output columns on the threads: one BLAS call ran on one
             * core (BLAS is held to one thread during a solve), most of the factorizations' time on dense normal
             * equations (a_near_parallel_05, LP: 0.99 of 1.08 s). Each strip: dsyrk on its diagonal block, dgemm on the
             * rows below. The strips depend on m only, so the arithmetic is the same at any thread count */
            const int TB = 128, nb = (m + TB - 1) / TB;
            const double bt = beta;
            int ntd = 1;     /* (the threads by the product's own work, about m^2 kk / 2 multiplications) */
#ifdef _OPENMP
            if (0.5 * (double)m * m * kk >= 2e7 && !omp_in_parallel()) ntd = omp_get_max_threads();
#endif
            #pragma omp parallel for schedule(dynamic, 1) num_threads(ntd) if (ntd > 1)
            for (int b = 0; b < nb; b++) {
                const int r0 = b * TB, rb = m - r0 < TB ? m - r0 : TB, rest = m - r0 - rb;
                double *Wr = S->Wd + r0, *Mb = S->Md + (size_t)r0 * m + r0;
                BL(dsyrk_)("L", "N", &rb, &kk, &one, Wr, &m, &bt, Mb, &m);
                if (rest > 0) BL(dgemm_)("N", "T", &rest, &rb, &kk, &one, Wr + rb, &m, Wr, &m, &bt, Mb + rb, &m);
            }
            beta = 1.0;
        }
        if (beta == 0.0) for (int i = 0; i < m; i++) memset(S->Md + (size_t)i * m + i, 0, sizeof(double) * (size_t)(m - i));
        for (int i = 0; i < m; i++) {
            const double *col = S->Md + (size_t)i * m;
            for (int e = S->Mp[i]; e < S->Mp[i + 1]; e++) pm[S->Mo[e]] = col[S->Mi[e]];
            if (S->dreg && S->pdreg > 0) { S->dreg[i] = S->pdrel * (pm[S->Mo[S->Mp[i]]] + (S->dwk ? S->dwk[i] : 0.0)); pm[S->Mo[S->Mp[i]]] += S->dreg[i]; }
            pm[S->Mo[S->Mp[i]]] += S->reg;
        }
    } else {
    /* (10 November 2026) the stop flag seen column by column (the flag's pointer is the calling thread's: read here, before the
     * threads); a stopped assembly is never factorized (the factorization checks the flag on entry) */
    const volatile int *const sf_ = ne_stopf;
    const int achk = m >= 64 * 8 * nt ? 64 : m >= 8 * nt ? m / (8 * nt) : 1;      /* (the columns of M in pieces of 64, smaller when M has few columns) */
    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
#ifdef _OPENMP
        double *acc = nt > 1 ? S->acc_t[omp_get_thread_num()] : S->acc;
#else
        double *acc = S->acc;
#endif
        #pragma omp for schedule(dynamic, achk)
        for (int i = 0; i < m; i++) {
            if (brisk_flag_get(sf_)) continue;
            for (int e = S->Mp[i]; e < S->Mp[i + 1]; e++) acc[S->Mi[e]] = 0.0;
            for (int q = S->Rp[i]; q < S->Rp[i + 1]; q++) {
                const int j = S->Rj[q]; const double t = S->Rx[q] * S->theta[j];
                for (int p = S->Rq[q]; p < S->Ap[j + 1]; p++) acc[S->Ai[p]] += t * S->Ax[p];
            }
            for (int e = S->Mp[i]; e < S->Mp[i + 1]; e++) pm[S->Mo[e]] = acc[S->Mi[e]];
            if (S->dreg && S->pdreg > 0) { S->dreg[i] = S->pdrel * (pm[S->Mo[S->Mp[i]]] + (S->dwk ? S->dwk[i] : 0.0)); pm[S->Mo[S->Mp[i]]] += S->dreg[i]; }
            pm[S->Mo[S->Mp[i]]] += S->reg;                    /* (the diagonal is the first entry of the column) */
        }
    }
    }
    /* (20 October 2026, LP/SOCP: 1e-16 instead of 1e-20. qap15's normal equations (folded or not) have 240-344 dependent
     * rows of 2,121; the pivots between 1e-20 and 1e-16 were kept as information and the direction was garbage: the gap
     * reached 5e-6, then the primal residual grew and the method gave up after 40 iterations. At 1e-16 (the rounding
     * level of a pivot of order one) 17 iterations, 0.9 s; the other 141 LPs of the sets the same status lines and
     * iterations within one. ISSUES 226.) */
    /* the rows the dense columns alone cover: their diagonal in A Theta A' (sum over the dense columns of theta a^2), or 1
     * when it is zero, put into the factored matrix (taken out again by the correction) */
    /* (1 November 2026, ISSUES 813) the rows where the sparse part is weak against the dense columns join the rows they
     * alone cover: when the sparse diagonal of a row covered by the dense columns falls below eps times theirs, the sparse
     * factor is nearly singular there and the correction cancels large terms (k1mushroom, LP: 80 dense columns over all
     * 12,982 rows, 392 rows below 1e-10 at the iteration where the correction was lost). Their diagonal from the dense
     * columns goes into the factored matrix and comes out again as further unit columns of the correction (Andersen's
     * modified Schur complement). BRISK_LPANDEPS: eps (0: off) */
    static double andeps = -1; if (andeps < 0) { const char *e_ = getenv("BRISK_LPANDEPS"); andeps = e_ ? atof(e_) : 1e-10; }
    S->nweak = 0;
    if (S->bord) {      /* (BRISK_LPBORDER) the border: the dense columns' entries and -1/theta on their diagonal */
        size_t q = 0;
        for (int k = 0; k < S->bord; k++) { const int j = S->dcol[k];
            for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) pm[S->Bo[q++]] = S->Ax[p];
            pm[S->Bo[q++]] = -1.0 / S->theta[j]; }
    }
    if (S->nd > 0 && !S->bord && !S->est && andeps > 0 && S->andon && S->Rp) {
        double *dd = xz(sizeof(double) * (size_t)m);
        for (int d = 0; d < S->nd; d++) { const int j = S->dcol[d]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) dd[S->Ai[p]] += S->theta[j] * S->Ax[p] * S->Ax[p]; }
        int ne = 0, ne0 = 0;
        for (int i = 0; i < m; i++) { if (S->Rp[i + 1] == S->Rp[i]) ne0++; else if (dd[i] > 0 && pm[S->Mo[S->Mp[i]]] <= andeps * dd[i]) ne++; }
        /* (the cost of the correction with them against the budget of the rule that joins the dense columns, ten times the
         * factorization with them apart: a sparse solve with each further column, G's entries and its eigen-decomposition with
         * its vectors, about 9 nt^3; above it only the rows of no sparse entry, as before, and the rules after a loss decide) */
        {   const double nt_ = (double)S->nd + ne0 + ne, nnzl = (double)schol_nnz(S->sc);
            const double fs = schol_flops(S->sc) + S->nd * (4.0 * nnzl + 2.0 * S->nd * m);
            const double fe = ne * 4.0 * nnzl + 2.0 * nt_ * nt_ * fmin((double)m, nnzl / fmax(1.0, (double)m) * 8.0) + 9.0 * nt_ * nt_ * nt_;
            if (ne > 0 && fe > 10.0 * fs) { if (getenv("BRISK_LPDBG")) printf("     [dense columns: %d weak rows left in, their correction %.1e flops against %.1e]\n", ne, fe, 10.0 * fs); ne = 0; }
        }
        const int weak = ne > 0; S->nweak = ne; ne += ne0;
        if (ne > S->Ecap) { free(S->Erow); free(S->Edel); S->Ecap = ne + ne / 2 + 16 < m ? ne + ne / 2 + 16 : m; S->Erow = xm(sizeof(int) * (size_t)S->Ecap); S->Edel = xm(sizeof(double) * (size_t)S->Ecap); }
        int k = 0; for (int i = 0; i < m; i++) if (S->Rp[i + 1] == S->Rp[i] || (weak && dd[i] > 0 && pm[S->Mo[S->Mp[i]]] <= andeps * dd[i])) S->Erow[k++] = i;
        free(dd);
        if (getenv("BRISK_LPDBG") && ne != S->nE) printf("     [dense columns: %d rows taken out by unit columns (were %d)]\n", ne, S->nE);
        S->nE = ne;
        const int nt = S->nd + ne;
        if (ne > 0 && nt > S->ntcap) {
            const int c = nt + nt / 4 + 8;
            free(S->G); free(S->gw); free(S->Gpiv); free(S->Gwork); free(S->Glam);
            S->G = xm(sizeof(double) * (size_t)c * c); S->gw = xm(sizeof(double) * ((size_t)c + 1));
            S->Wp = realloc(S->Wp, sizeof(int) * ((size_t)c + 1));
            S->Gpiv = xm(sizeof(int) * ((size_t)c + 1)); S->lGwork = 64 * c + 64; S->Gwork = xm(sizeof(double) * (size_t)S->lGwork); S->Glam = xm(sizeof(double) * (2 * (size_t)c + 1));
            S->ntcap = c;
        }
    }
    if (S->nE > 0) {
        for (int k = 0; k < S->nE; k++) S->Edel[k] = 0.0;
        for (int d = 0; d < S->nd; d++) { const int j = S->dcol[d];
            for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { const int i = S->Ai[p];
                /* (Erow ascending: a binary search) */
                int lo = 0, hi = S->nE - 1; while (lo < hi) { const int mid = (lo + hi) / 2; if (S->Erow[mid] < i) lo = mid + 1; else hi = mid; }
                if (S->Erow[lo] == i) S->Edel[lo] += S->theta[j] * S->Ax[p] * S->Ax[p]; } }
        for (int k = 0; k < S->nE; k++) { if (!(S->Edel[k] > 0)) S->Edel[k] = 1.0; pm[S->Mo[S->Mp[S->Erow[k]]]] += S->Edel[k]; }
    }
    S->t_asm += lp_time() - t0;
    schol_set_tinypiv(S->sc, S->tinyth > 0 ? S->tinyth : 1e-16);
    /* (3 December 2026) the same threshold in the blocked routes (they took ten times it: the pivots replaced depended on
     * the supernodes' widths, and a merge of supernodes changed them). BRISK_TINYW=10: as before */
    schol_set_tinywide(S->sc, 1.0);
    /* (7 November 2026) a dense column's pivot that has lost its sign is replaced by -1e128 (its column of the factor ~ 0, its
     * step 0, as a dependent row's in the normal equations) once a factorization has failed on one: the border's block is the negative of a positive semidefinite Schur complement,
     * Theta_d^-1 + A_d' M_s^-1 A_d, whose pivot loses its sign only by rounding where the dense column depends on the others
     * at this point (zeil, LP, at iteration 72 once its dependent rows were after the border: "factorization failed"). Not
     * from the start: the replacement switches the factorization's fast paths off (rmine13, LP: 5.2 -> 9.8 s of
     * factorizations) */
    if (S->bord && S->bdyn) { extern void schol_set_dynpiv(SChol *, double); schol_set_dynpiv(S->sc, 1e128); }
    /* 18 October 2026 (LP/SOCP): the large nodes by the tile task graph of sparsechol.c (fnode_dag), the tiny-pivot rule
     * in its diagonal tiles; it was skipped with tiny pivots */
    schol_set_tinydag(S->sc, 1);
    /* (26 October 2026, the merge for 1.6) the LP method's small sources straight into the target (sparsechol.c,
     * BRISK_LPSMALL): a mode of its own, since the tiny-pivot rule is also used by the SDP solver and the QP method,
     * whose factorizations must keep their rounding */
    schol_set_lpsmall(S->sc, 1);
    /* 17 October 2026: the factorization by the tree code of sparsechol.c on the threads, the solves
     * sequential (23 October 2026: on the threads too for large factors, below). The left-looking code (schol_set_solve_seq) was 25-30 % faster at one thread in 5.7; with
     * the kernels of since the two are even at one thread (Kennington 13.3 against 13.0 s) and the tree code
     * uses the threads (four: 11.8 s; pds-20 5.1 -> 3.6 s), with the same results at any thread count; its
     * solves stay slower (osa-60: 1.2 -> 3.3 s if they go with it). */
    schol_set_solve_seq(0);
    /* (31 October 2026) the solve's stop flag and deadline handed to the factorization, which checks them at every
     * supernode on every thread: the first factorization of a large LP's normal equations took 29-40 s past a time limit
     * of 2.6 s (degenerate_cover scale 4, LP), and the simplex method beside it could not stop it once it had won.
     * omp_get_wtime's clock: the deadline moved over from lp_time's by the difference of the two clocks now */
    /* (the stop flag and deadline handed over at the start of ne_factor, before the zeroing: see there) */
    /* (8 December 2026, a test: BRISK_LPSPREC=1; 2: on any factor of at most 30,000 rows) a nearly dense factor in single
     * precision while it serves. The dense Cholesky factorization runs twice as fast in single precision (at 15,324 rows 2.0
     * against 4.3 s), and the solve already checks every solution against the matrix and corrects it by conjugate
     * gradients with the factor as the preconditioner (ne_solve): a factor of seven digits costs a step or two there while
     * the matrix is not too ill-conditioned, as in the method's first iterations. The matrix is scaled to a unit diagonal
     * first. When the single-precision factorization fails, or a solve with it misses its target, the factorization is made
     * in double precision from then on (the solve that missed is made again with it). Only without columns kept apart. */
    /* The steps of the conjugate gradients under one such factor grew about threefold from one factorization to the next
     * (a water treatment LP of 15,324 rows: 0.25, 1, 1.8 and 4.1 steps a solve, and the fifth factor missed its target):
     * above two steps a solve under the last one, the factorizations are made in double precision from here (a miss
     * costs a factorization and its solves). */
    if (S->fsp && !S->fsp_off && S->nsolve - S->fsp_ns0 >= 2 && (double)(S->ncg - S->fsp_cg0) > 2.0 * (double)(S->nsolve - S->fsp_ns0)) S->fsp_off = 1;
    S->fsp = 0;
    {
        static int sprec = -1; if (sprec < 0) { const char *e_ = getenv("BRISK_LPSPREC"); sprec = e_ ? atoi(e_) : 0; }
        const double full_ = 0.5 * (double)m * ((double)m + 1.0);
        if (sprec > 0 && !S->fsp_off && S->nd == 0 && !S->bord && !S->jac && m <= 30000
            && (sprec > 1 || (m >= 2000 && (double)schol_nnz(S->sc) >= 0.7 * full_))) {
            const size_t mm_ = (size_t)m * (size_t)m;
            if (!S->Ff) {
                if (4.0 * (double)mm_ < 0.5 * lp_mem_left()) { S->Ff = brisk_try_malloc(sizeof(float) * mm_); S->Fw = brisk_try_malloc(sizeof(float) * ((size_t)m + 1)); S->Fd = brisk_try_malloc(sizeof(double) * ((size_t)m + 1)); }
                if (!S->Ff || !S->Fw || !S->Fd) { free(S->Ff); free(S->Fw); free(S->Fd); S->Ff = NULL; S->Fw = NULL; S->Fd = NULL; S->fsp_off = 1; }
            }
            if (S->Ff) {
                int okd = 1;
                for (int i = 0; i < m && okd; i++) {
                    double d = 0; for (int e = S->Mp[i]; e < S->Mp[i + 1]; e++) if (S->Mi[e] == i) d = pm[S->Mo[e]];
                    if (d > 0 && isfinite(d)) S->Fd[i] = 1.0 / sqrt(d); else okd = 0;
                }
                if (okd) {
                    #pragma omp parallel for schedule(static) if (m >= 2000 && !omp_in_parallel())
                    for (int i = 0; i < m; i++) {
                        float *col = S->Ff + (size_t)i * (size_t)m;
                        memset(col, 0, sizeof(float) * (size_t)m);
                        const double di = S->Fd[i];
                        for (int e = S->Mp[i]; e < S->Mp[i + 1]; e++) col[S->Mi[e]] = (float)(pm[S->Mo[e]] * di * S->Fd[S->Mi[e]]);
                    }
                    /* Results below the single precision's range (about 1e-38: products of small entries of a matrix whose
                     * entries spread over many orders, as the method's do) are computed many times slower than the others
                     * (measured: this factorization 3.5 to 5.2 s, and 12 to 20 s on a second run, against 2.07 s without
                     * them): for the factorization they are rounded to zero, the mode set on every thread of the team and
                     * given back after it. On x86 only; elsewhere the factorization is made as it is. */
                    static int ftz_ = -1; if (ftz_ < 0) { const char *e_ = getenv("BRISK_LPSPFTZ"); ftz_ = e_ ? atoi(e_) : 1; }
#if defined(__x86_64__) || defined(_M_X64)
                    unsigned csr0_[LP_FTZ_NT]; for (int t_ = 0; t_ < LP_FTZ_NT; t_++) csr0_[t_] = 0;
                    if (ftz_) {
                        #pragma omp parallel
                        { const int t_ = omp_get_thread_num(); if (t_ < LP_FTZ_NT) { csr0_[t_] = _mm_getcsr(); _mm_setcsr(csr0_[t_] | 0x8040); } }
                    }
#endif
                    const double tf0_ = lp_time();
                    const int spbad_ = brisk_spotrf(m, S->Ff, m);
                    const double tf1_ = lp_time();
#if defined(__x86_64__) || defined(_M_X64)
                    if (ftz_) {
                        #pragma omp parallel
                        { const int t_ = omp_get_thread_num(); if (t_ < LP_FTZ_NT) _mm_setcsr(csr0_[t_]); }
                    }
#endif
                    if (getenv("BRISK_LPDBG")) fprintf(stderr, "     [single precision: the factorization alone %.3f s; under the last one %ld solves, %ld steps]\n", tf1_ - tf0_, S->nsolve - S->fsp_ns0, S->ncg - S->fsp_cg0);
                    if (spbad_ == 0) {
                        S->fsp = 1; S->nfsp++; S->nfact++; S->fsp_cg0 = S->ncg; S->fsp_ns0 = S->nsolve; S->fstop = 0;
                        if (getenv("BRISK_LPDBG")) fprintf(stderr, "     [the factorization in single precision: %.3f s]\n", lp_time() - t0);
                        S->t_fact += lp_time() - t0;
                        return 0;
                    }
                }
                S->fsp_off = 1;
                if (getenv("BRISK_LPDBG")) fprintf(stderr, "     [the factorization in single precision failed: in double precision from here]\n");
            }
        }
    }
    schol_set_inplace_nomv(S->sc, 1);
    const int bad = schol_factor(S->sc, 0.0);
    if (bad && !schol_stopped(S->sc) && S->bord && !S->bdyn) {      /* (see above) */
        if (getenv("BRISK_LPDBG")) printf("     [bordered: the factorization failed: dense columns' pivots of the wrong sign replaced from here]\n");
        S->bdyn = 1; S->t_fact += lp_time() - t0; return ne_factor(S);
    }
    S->fstop = schol_stopped(S->sc);
    {   /* (23 October 2026) the solves on the threads too (the tree code's) for a factor of at least 500,000 entries: each
         * solve is a pass through the factor, 3.1 of opm2-z10-s4's 10 s with 17.8 million entries. Four threads, total
         * time (LPs): osa-60 1.37 -> 1.21 s, ken-18 2.03 -> 1.76, s100 22.1 -> 19.7, physiciansched3-3 71.1 -> 60.8,
         * opm2-z10-s4 19.3 -> 18.3; rail01 23.1 -> 24.4, supportcase10 6.7 -> 7.3, pds-20 2.85 -> 2.91 (the regression
         * that made them sequential, osa-60 1.2 -> 3.3 s, is gone with the tree code's present solves). BRISK_LPSOLVEPAR:
         * the threshold (0: sequential always) */
        static double spar = -1; if (spar < 0) { const char *e = getenv("BRISK_LPSOLVEPAR"); spar = e ? atof(e) : 5e5; }
        schol_set_solve_seq(!(spar > 0 && (double)schol_nnz(S->sc) >= spar));
    }
    S->ntiny += schol_ntiny(S->sc);
    S->nfact++;
    if (bad) { S->t_fact += lp_time() - t0; return 1; }
    if (S->nd > 0 && !S->bord) {
        /* the correction (the Sherman-Morrison-Woodbury formula) over U = [A_d, e_E], C = diag(Theta_d, -Edel):
         * G = C^-1 + U' M~^-1 U, its column a from v = M~^-1 u_a (kept in V, or one work vector), its lower part */
        const int nd = S->nd, nE = S->nE, nt = nd + nE;
        const double tg0 = lp_time();
        /* W's columns: the sparse forward solves of U's columns. (23 October 2026) On the threads when there are several
         * columns: each column's solve into a buffer of its own (the same arithmetic on any thread: the same W at any
         * thread count), then the buffers in column order; on ex9 (LP; 94 dense columns, W 497,151 entries) the solves
         * took 0.5-0.75 s of each factorization one after another */
        int nw = 0; S->Wp[0] = 0;
        S->Wrok = 0;
        int one_i = 0; double one_v = 1.0;
        int nthw = 1;
#ifdef _OPENMP
        if (nt >= 8 && !omp_in_parallel()) nthw = omp_get_max_threads();
        if (nthw > nt) nthw = nt;
#endif
        /* (31 October 2026) W by blocks of right-hand sides (schol_lsolve_block: a dtrsm and a dgemm per supernode, 32
         * columns of W at a time, the chunks on the threads; the width fixed, so the same bits at any thread count) when it
         * costs less than the sparse solves: their multiplications are counted at the first factorization (W's pattern is
         * the same at every one), the blocks' are nt times those of a forward solve, at a rate WRATE times higher (dtrsm and
         * dgemm on 32 columns against the scalar sweep; measured on energy Q017, LP: below). BRISK_LPWBLOCK=0 never, 1
         * always */
        static int wblock = -2; if (wblock == -2) { const char *e = getenv("BRISK_LPWBLOCK"); wblock = e ? atoi(e) : -1; }
        const double WRATE = 2.5;     /* (measured: 2.8 on energy Q017, LP: blocks 3.05e9 multiplications in 0.287 s, sparse solves 2.43e9 in 0.649 s, 3 threads each) */
        /* (1 November 2026) at the first factorization the sparse solves' multiplications are counted from the structure
         * (the supernodes each column's solve reaches), so the blocks are taken from the start when they cost less: before,
         * the first factorization made the sparse solves to count them (Q006_energy_a0, LP: 10.4 s against 1.1 s by blocks) */
        if (S->w_sp_flops <= 0 && nt >= 8 && wblock != 0) {
            double f = 0; int oi = 0;
            for (int a = 0; a < nt; a++) {
                if (a < nd) { const int j = S->dcol[a]; f += schol_lsolve_sparse_flops(S->sc, S->Ai + S->Ap[j], S->Ap[j + 1] - S->Ap[j], S->wsn, S->wmark); }
                else { oi = S->Erow[a - nd]; f += schol_lsolve_sparse_flops(S->sc, &oi, 1, S->wsn, S->wmark); }
            }
            S->w_sp_flops = f;
        }
        const int useblk = nt >= 8 && (wblock == 1 || (wblock != 0 && S->w_sp_flops > 0 && (double)nt * schol_lsolve_flops(S->sc) < WRATE * S->w_sp_flops));
        S->zok = 0;
        if (useblk) {
            const int CB = LP_ZCB, nch = (nt + CB - 1) / CB;
            const int *ip = schol_iperm(S->sc);
            /* (31 October 2026) and Z = M_s^-1 U = L^-T W by the blocked backward solve on the same chunks, when it fits in
             * 1 GB (BRISK_LPZMEM, MB; 0: never): each solve is then the factor's full solve on the threads, U' y (U sparse)
             * and y - Z g, instead of the two sweeps one after the other with W between them. energy Q017 (LP): the full
             * solve 7.2 ms, the sweeps 40.5 ms, the corrected solve 55.2 ms on its factor of 12 million entries */
            static double zmem = -1; if (zmem < 0) { const char *e = getenv("BRISK_LPZMEM"); zmem = e ? atof(e) : 0.0; }     /* (1 November 2026: off by default; the correction between the halves of the solve, ne_mid, costs less) */
            const size_t zsz = (size_t)nch * CB * (size_t)m;
            /* (only when the factor's solves run on the threads, from BRISK_LPSOLVEPAR's 500,000 entries: on a smaller factor
             * the full solve is the same sweeps one after the other, and y - Z g, dense, only adds to them: umts, LP, 0.08 ->
             * 0.12 s) */
            static double zpar = -1; if (zpar < 0) { const char *e = getenv("BRISK_LPSOLVEPAR"); zpar = e ? atof(e) : 5e5; }
            const int wantz = !S->znot && zmem > 0 && 8.0 * (double)zsz <= zmem * 1048576.0 && zpar > 0 && (double)schol_nnz(S->sc) >= zpar;
            if (wantz && S->Zcap < zsz) { free(S->Z); S->Z = xm(sizeof(double) * zsz); S->Zcap = zsz; }
            if (wantz) {
                /* the chunks in Z's own memory: the forward and backward solves in place; W itself is not needed (G = C^-1 +
                 * U'Z below, U sparse) */
                const size_t scr2 = schol_lsolve_block_scratch(S->sc, CB);
                int nthz = 1;
#ifdef _OPENMP
                if (!omp_in_parallel()) nthz = omp_get_max_threads();
                if (nthz > nch) nthz = nch;
#endif
                double **Az = xm(sizeof(double *) * nthz);
                for (int t = 0; t < nthz; t++) Az[t] = xm(sizeof(double) * scr2);
                /* (W's columns kept too, from the chunk between the two solves: G = C^-1 + W'W, the Gram form, stays positive
                 * semidefinite in floating point; formed as U'Z it lost that on neos-829552, LP, and its factorization failed) */
                int **zci = xz(sizeof(int *) * nt); double **zcv = xz(sizeof(double *) * nt); int *zcn = xz(sizeof(int) * (nt + 1));
                const int pm_ = brisk_par_mark();
                #pragma omp parallel for num_threads(nthz) schedule(dynamic, 1) if (nthz > 1)
                for (int ch = 0; ch < nch; ch++) {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
#else
                    const int tid = 0;
#endif
                    double *Xt = S->Z + (size_t)ch * CB * m;
                    memset(Xt, 0, sizeof(double) * (size_t)m * CB);
                    const int a0 = ch * CB, a1 = a0 + CB < nt ? a0 + CB : nt;
                    for (int a = a0; a < a1; a++) {
                        if (a < nd) { const int j = S->dcol[a]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) Xt[(size_t)ip[S->Ai[p]] * CB + (a - a0)] += S->Ax[p]; }
                        else Xt[(size_t)ip[S->Erow[a - nd]] * CB + (a - a0)] += 1.0;
                    }
                    schol_lsolve_block(S->sc, Xt, CB, Az[tid]);
                    lp_chunk_extract(Xt, m, CB, a0, a1, zci, zcv, zcn);
                    schol_ltsolve_block(S->sc, Xt, CB, Az[tid]);
                }
                for (int t = 0; t < nthz; t++) free(Az[t]);
                free(Az);
                if (brisk_par_failed(pm_)) {    /* (8 December 2026, the C library's audit, ISSUES 978) */
                    for (int a = 0; a < nt; a++) { free(zci[a]); free(zcv[a]); }
                    free(zci); free(zcv); free(zcn);
                    brisk_par_raise(pm_); return 1;
                }
                long tot = 0; for (int a = 0; a < nt; a++) tot += zcn[a];
                if (tot > S->Wcap) { S->Wcap = (int)(tot + 1024); S->Wi = realloc(S->Wi, sizeof(int) * (size_t)S->Wcap); S->Wx = realloc(S->Wx, sizeof(double) * (size_t)S->Wcap); }
                for (int a = 0; a < nt; a++) {
                    memcpy(S->Wi + nw, zci[a], sizeof(int) * (size_t)zcn[a]); memcpy(S->Wx + nw, zcv[a], sizeof(double) * (size_t)zcn[a]);
                    nw += zcn[a]; S->Wp[a + 1] = nw; free(zci[a]); free(zcv[a]);
                }
                free(zci); free(zcv); free(zcn);
                S->zok = 1;
            }
        }
        if (useblk && !S->zok) {
            const int CB = LP_ZCB, nch = (nt + CB - 1) / CB;
            const int *ip = schol_iperm(S->sc);
            const size_t scr = schol_lsolve_block_scratch(S->sc, CB);
            int nthb = 1;
#ifdef _OPENMP
            if (!omp_in_parallel()) nthb = omp_get_max_threads();
            if (nthb > nch) nthb = nch;
#endif
            double **Xb = xm(sizeof(double *) * nthb), **Ab = xm(sizeof(double *) * nthb);
            for (int t = 0; t < nthb; t++) { Xb[t] = xm(sizeof(double) * (size_t)m * CB); Ab[t] = xm(sizeof(double) * scr); }
            int **ci = xz(sizeof(int *) * nt); double **cv = xz(sizeof(double *) * nt); int *cn = xz(sizeof(int) * (nt + 1));
            const int pm_ = brisk_par_mark();
            #pragma omp parallel for num_threads(nthb) schedule(dynamic, 1) if (nthb > 1)
            for (int ch = 0; ch < nch; ch++) {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                double *Xt = Xb[tid];
                memset(Xt, 0, sizeof(double) * (size_t)m * CB);
                const int a0 = ch * CB, a1 = a0 + CB < nt ? a0 + CB : nt;
                for (int a = a0; a < a1; a++) {
                    if (a < nd) { const int j = S->dcol[a]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) Xt[(size_t)ip[S->Ai[p]] * CB + (a - a0)] += S->Ax[p]; }
                    else Xt[(size_t)ip[S->Erow[a - nd]] * CB + (a - a0)] += 1.0;
                }
                schol_lsolve_block(S->sc, Xt, CB, Ab[tid]);
                lp_chunk_extract(Xt, m, CB, a0, a1, ci, cv, cn);
            }
            for (int t = 0; t < nthb; t++) { free(Xb[t]); free(Ab[t]); }
            free(Xb); free(Ab);
            if (brisk_par_failed(pm_)) {    /* (8 December 2026, the C library's audit, ISSUES 978) */
                for (int a = 0; a < nt; a++) { free(ci[a]); free(cv[a]); }
                free(ci); free(cv); free(cn);
                brisk_par_raise(pm_); return 1;
            }
            long tot = 0; for (int a = 0; a < nt; a++) tot += cn[a];
            if (tot > S->Wcap) { S->Wcap = (int)(tot + 1024); S->Wi = realloc(S->Wi, sizeof(int) * (size_t)S->Wcap); S->Wx = realloc(S->Wx, sizeof(double) * (size_t)S->Wcap); }
            for (int a = 0; a < nt; a++) {
                memcpy(S->Wi + nw, ci[a], sizeof(int) * (size_t)cn[a]); memcpy(S->Wx + nw, cv[a], sizeof(double) * (size_t)cn[a]);
                nw += cn[a]; S->Wp[a + 1] = nw; free(ci[a]); free(cv[a]);
            }
            free(ci); free(cv); free(cn);
        } else if (S->zok) {
        } else if (nthw > 1) {
            const int nsup = schol_nsuper(S->sc);
            if (S->nthw < nthw) {
                for (int t = 0; t < S->nthw; t++) { free(S->xw_t[t]); free(S->wmark_t[t]); free(S->wsn_t[t]); }
                free(S->xw_t); free(S->wmark_t); free(S->wsn_t);
                S->xw_t = xm(sizeof(double *) * nthw); S->wmark_t = xm(sizeof(char *) * nthw); S->wsn_t = xm(sizeof(int *) * nthw);
                for (int t = 0; t < nthw; t++) { S->xw_t[t] = xz(sizeof(double) * ((size_t)m + 1)); S->wmark_t[t] = xz((size_t)nsup + 1); S->wsn_t[t] = xm(sizeof(int) * ((size_t)nsup + 1)); }
                S->nthw = nthw;
            }
            int **ci = xz(sizeof(int *) * nt); double **cv = xz(sizeof(double *) * nt); int *cn = xz(sizeof(int) * (nt + 1));
            double *cfl = xz(sizeof(double) * (nt + 1));
            const int pm_ = brisk_par_mark();
            #pragma omp parallel for num_threads(nthw) schedule(dynamic, 1)
            for (int a = 0; a < nt; a++) {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                double *xw = S->xw_t[tid]; char *wmk = S->wmark_t[tid]; int *wsn = S->wsn_t[tid];
                int oi = 0; const double ov = 1.0; int ns_r;
                if (a < nd) { const int j = S->dcol[a]; ns_r = schol_lsolve_sparse(S->sc, S->Ai + S->Ap[j], S->Ax + S->Ap[j], S->Ap[j + 1] - S->Ap[j], xw, wsn, wmk); }
                else { oi = S->Erow[a - nd]; ns_r = schol_lsolve_sparse(S->sc, &oi, &ov, 1, xw, wsn, wmk); }
                long cap = 0; double fl = 0; for (int t = 0; t < ns_r; t++) { int j0, w; schol_sn_cols(S->sc, wsn[t], &j0, &w); cap += w; fl += schol_sn_solve_flops(S->sc, wsn[t]); }
                cfl[a] = fl;
                int *ii = pxm(sizeof(int) * ((size_t)cap + 1)); double *vv = pxm(sizeof(double) * ((size_t)cap + 1)); int c = 0;
                if (!ii || !vv) {     /* (8 December 2026, the C library's audit, ISSUES 978) the thread's work arrays cleared, the column not kept */
                    free(ii); free(vv);
                    for (int t = 0; t < ns_r; t++) { int j0, w; schol_sn_cols(S->sc, wsn[t], &j0, &w); memset(xw + j0, 0, sizeof(double) * (size_t)w); wmk[wsn[t]] = 0; }
                    continue;
                }
                for (int t = 0; t < ns_r; t++) {
                    int j0, w; schol_sn_cols(S->sc, wsn[t], &j0, &w);
                    for (int q = j0; q < j0 + w; q++) { if (xw[q] != 0.0) { ii[c] = q; vv[c] = xw[q]; c++; } xw[q] = 0.0; }
                    wmk[wsn[t]] = 0;
                }
                ci[a] = ii; cv[a] = vv; cn[a] = c;
            }
            if (brisk_par_failed(pm_)) {    /* (8 December 2026, the C library's audit, ISSUES 978) */
                for (int a = 0; a < nt; a++) { free(ci[a]); free(cv[a]); }
                free(ci); free(cv); free(cn); free(cfl);
                brisk_par_raise(pm_); return 1;
            }
            long tot = 0; for (int a = 0; a < nt; a++) tot += cn[a];
            if (tot > S->Wcap) { S->Wcap = (int)(tot + 1024); S->Wi = realloc(S->Wi, sizeof(int) * (size_t)S->Wcap); S->Wx = realloc(S->Wx, sizeof(double) * (size_t)S->Wcap); }
            for (int a = 0; a < nt; a++) {
                memcpy(S->Wi + nw, ci[a], sizeof(int) * (size_t)cn[a]); memcpy(S->Wx + nw, cv[a], sizeof(double) * (size_t)cn[a]);
                nw += cn[a]; S->Wp[a + 1] = nw; free(ci[a]); free(cv[a]);
            }
            { double f = 0; for (int a = 0; a < nt; a++) f += cfl[a]; S->w_sp_flops = f; }     /* (in column order: the same sum at any thread count) */
            free(ci); free(cv); free(cn); free(cfl);
        } else {
        double fl_seq = 0;
        for (int a = 0; a < nt; a++) {
            int ns_r;
            if (a < nd) { const int j = S->dcol[a]; ns_r = schol_lsolve_sparse(S->sc, S->Ai + S->Ap[j], S->Ax + S->Ap[j], S->Ap[j + 1] - S->Ap[j], S->xw, S->wsn, S->wmark); }
            else { one_i = S->Erow[a - nd]; ns_r = schol_lsolve_sparse(S->sc, &one_i, &one_v, 1, S->xw, S->wsn, S->wmark); }
            for (int t = 0; t < ns_r; t++) {
                int j0, w; schol_sn_cols(S->sc, S->wsn[t], &j0, &w);
                fl_seq += schol_sn_solve_flops(S->sc, S->wsn[t]);
                if (nw + w > S->Wcap) { S->Wcap = 2 * S->Wcap + w; S->Wi = realloc(S->Wi, sizeof(int) * (size_t)S->Wcap); S->Wx = realloc(S->Wx, sizeof(double) * (size_t)S->Wcap); }
                for (int c = j0; c < j0 + w; c++) { if (S->xw[c] != 0.0) { S->Wi[nw] = c; S->Wx[nw] = S->xw[c]; nw++; } S->xw[c] = 0.0; }
                S->wmark[S->wsn[t]] = 0;
            }
            S->Wp[a + 1] = nw;
        }
        S->w_sp_flops = fl_seq;
        }
        const double tgW = lp_time();
        static double t_wpart = 0, t_gpart = 0; const double tgw = lp_time(); t_wpart += tgw - tg0;
        if (getenv("BRISK_LPDBG") && (S->nfact % 10 == 0)) fprintf(stderr, "   [dense correction so far: W %.3fs, G and its factorization %.3fs]\n", t_wpart, t_gpart);
        /* G = C^-1 + W'W (lower part). (31 October 2026) W'W by the cheaper of two forms, by their counted products: the
         * column form (column a of W scattered, the dots with the later columns: sum over b of (b + 1) nnz(W_b) products) or
         * the row form (each row of W with r entries adds its outer product, r (r + 1) / 2 products), the rows in strips
         * fixed by m and nt on the threads, each strip's sum its own, the strips added in their order: the same bits at
         * any thread count. energy Q017 (LP; 242 dense columns of 160 entries, W 4.5 million entries over 116,160 rows):
         * the column form 0.46-0.64 s of each factorization's 1.0-1.2 s of correction */
        double fl_col = 0; for (int b = 0; b < nt; b++) fl_col += (double)(b + 1) * (S->Wp[b + 1] - S->Wp[b]);
        int *rc = xz(sizeof(int) * ((size_t)m + 1));
        /* (1 November 2026) W's transposition into rows on the threads: each thread counts, then places, the entries of its
         * own range of columns (ranges of equal entries), the ranges in column order, so each row lists its columns in
         * increasing order whatever the thread count; serial, it took 0.19-0.27 s of G's 0.5 s on genus-sym-g62-2 (LP; W
         * 10 million entries over 78,095 rows) */
        int wT = 1;
#ifdef _OPENMP
        if (nw >= 200000 && !omp_in_parallel()) wT = omp_get_max_threads();
#endif
        if (wT > nt) wT = nt;
        int *wa = xm(sizeof(int) * ((size_t)wT + 1));
        { int a = 0; wa[0] = 0; for (int t = 1; t < wT; t++) { const long tgt = (long)nw * t / wT; while (a < nt && S->Wp[a] < tgt) a++; wa[t] = a; } wa[wT] = nt; }
        int *wcnt = xz(sizeof(int) * (size_t)wT * ((size_t)m + 1));
        #pragma omp parallel for schedule(static, 1) num_threads(wT) if (wT > 1)
        for (int t = 0; t < wT; t++) { int *c = wcnt + (size_t)t * m; for (int p = S->Wp[wa[t]]; p < S->Wp[wa[t + 1]]; p++) c[S->Wi[p]]++; }
        #pragma omp parallel for schedule(static) num_threads(wT) if (wT > 1)
        for (int i = 0; i < m; i++) { int c = 0; for (int t = 0; t < wT; t++) c += wcnt[(size_t)t * m + i]; rc[i] = c; }
        double fl_row = 0; for (int i = 0; i < m; i++) fl_row += 0.5 * (double)rc[i] * (rc[i] + 1);
        /* (1 November 2026) the rows of at least rdmin entries go by dsyrk in the row form (below): their products counted
         * apart (fl_rd), at an eighth of a scattered update's cost */
        const int rdmin = nt / 4 > 8 ? nt / 4 : 8;
        double fl_rd = 0; int nrd = 0; for (int i = 0; i < m; i++) if (rc[i] >= rdmin) { fl_rd += 0.5 * (double)rc[i] * (rc[i] + 1); nrd++; }
        /* (the strips' partial sums, nt (nt + 1) / 2 each, zeroed and added: as many strips as keep them within an eighth of
         * the products, at most 64 and within 64 MB; counted with the row form. Without that count the row form was taken
         * where 64 strips of partial sums cost more than the products: r4l4-02-tree-bounds-50, LP, 0.46 -> 1.1 s) */
        const double half = 0.5 * (double)nt * (nt + 1);
        int gns = (int)fmin(64.0, fmax(1.0, floor(fl_row / (8.0 * half))));
        { const int cap = (int)fmax(1.0, floor((64.0 * 1048576.0) / (8.0 * (double)nt * nt))); if (gns > cap) gns = cap; if (gns > m) gns = m > 0 ? m : 1; }
        /* (1 November 2026: when the long rows hold most of the products, at most as many strips as give each 128 long rows,
         * so that each dsyrk has a block of 64 rows: r4l4-02-tree-bounds-50, LP, 22 strips of about 21 long rows each took
         * G 0.023 -> 0.055 s) */
        if (fl_rd > 0.5 * fl_row && gns > nrd / 128) gns = nrd / 128 > 1 ? nrd / 128 : 1;
        static int gform = -1; if (gform < 0) { const char *e = getenv("BRISK_LPGFORM"); gform = e ? atoi(e) : -1; }     /* (1 column, 2 row: forced) */
        /* (and only while a strip's partial sum, nt^2 doubles, fits in a core's cache, 512 KB: its updates go to scattered
         * places of it; with 491 dense columns, 1.9 MB, r4l4-02-tree-bounds-50, LP, ran at 66 million updates a second and
         * its counted 8-fold saving was a loss, 0.46 -> 0.89 s; energy Q017, LP, 242 columns: 0.46 -> 0.18 s) */
        /* (1 November 2026) the scattered updates of the short rows at 16 times their count when a strip's partial sum does
         * not fit in 512 KB (r4l4-02-tree-bounds-50: a counted 8-fold saving, a 2-fold loss), the dense rows' dsyrk at an
         * eighth: genus-sym-g62-2 (LP; 800 dense columns, W 10 million entries over 78,095 rows) G 4.8 -> 0.48 s a
         * factorization in the row form, 38 -> 13 s in all */
        const double gpen = 8.0 * (double)nt * nt <= 524288.0 ? 1.0 : 16.0;
        const double fl_rowc = gpen * (fl_row - fl_rd) + fl_rd / 8.0 + 2.0 * gns * half;
        const int byrow = gform == 2 || (gform != 1 && nt >= 8 && fl_rowc < fl_col);
        /* rows of W (permuted indices) as lists of (column, value), columns increasing; kept for the solves (ne_mid) */
        S->Wrp = realloc(S->Wrp, sizeof(size_t) * ((size_t)m + 1)); S->Wrc = realloc(S->Wrc, sizeof(int) * ((size_t)nw + 1)); S->Wrv = realloc(S->Wrv, sizeof(double) * ((size_t)nw + 1));
        {
            size_t *rp = S->Wrp; int *rcol = S->Wrc; double *rval = S->Wrv;
            rp[0] = 0;
            for (int i = 0; i < m; i++) rp[i + 1] = rp[i] + (size_t)rc[i];
            #pragma omp parallel for schedule(static) num_threads(wT) if (wT > 1)
            for (int i = 0; i < m; i++) { int o = (int)rp[i]; for (int t = 0; t < wT; t++) { const int c = wcnt[(size_t)t * m + i]; wcnt[(size_t)t * m + i] = o; o += c; } }
            #pragma omp parallel for schedule(static, 1) num_threads(wT) if (wT > 1)
            for (int t = 0; t < wT; t++) { int *o = wcnt + (size_t)t * m;
                for (int a = wa[t]; a < wa[t + 1]; a++) for (int p = S->Wp[a]; p < S->Wp[a + 1]; p++) { const int q = o[S->Wi[p]]++; rcol[q] = a; rval[q] = S->Wx[p]; } }
        }
        free(wcnt); free(wa);
        size_t *rp = S->Wrp; int *rcol = S->Wrc; double *rval = S->Wrv;
        S->Wrok = 1;
        const double tgr = lp_time();
        if (byrow) {
            const int ns = gns;
            /* (1 November 2026) the rows of at least nt / 4 entries of a strip by blocks of GDB rows gathered dense and one
             * dsyrk each (one thread per call, the strips fixed: the same bits at any thread count); the scattered updates
             * of the outer products only for the shorter rows. Q083_energy (LP; 242 dense columns, W 4.3 million entries
             * over 113,256 rows): below */
            const int GDB = 64;     /* (256 measured the same on genus-sym-g62-2, LP) */
            double *Gs = xz(sizeof(double) * (size_t)ns * nt * nt);
            int nth = 1;
#ifdef _OPENMP
            if (!omp_in_parallel() && fl_row >= 1e6) nth = omp_get_max_threads();
#endif
            const int pm_ = brisk_par_mark();
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1)
            for (int st = 0; st < ns; st++) {
                double *g = Gs + (size_t)st * nt * nt;
                const int i0 = (int)((long long)m * st / ns), i1 = (int)((long long)m * (st + 1) / ns);
                double *D = NULL; int kb = 0;
                for (int i = i0; i < i1; i++) {
                    const int *cc = rcol + rp[i]; const double *vv = rval + rp[i]; const int r = (int)(rp[i + 1] - rp[i]);
                    if (r >= rdmin) {
                        if (!D) { D = pxz(sizeof(double) * (size_t)GDB * nt); if (!D) break; }     /* (8 December 2026, the C library's audit, ISSUES 978) */
                        for (int u = 0; u < r; u++) D[(size_t)cc[u] * GDB + kb] = vv[u];
                        if (++kb == GDB) {
                            const double one_ = 1.0; const int ldd = GDB;
                            BL(dsyrk_)("L", "T", &nt, &kb, &one_, D, &ldd, &one_, g, &nt);
                            memset(D, 0, sizeof(double) * (size_t)GDB * nt); kb = 0;
                        }
                        continue;
                    }
                    for (int u = 0; u < r; u++) { const double vu = vv[u]; double *gc = g + (size_t)cc[u] * nt; for (int v = u; v < r; v++) gc[cc[v]] += vu * vv[v]; }
                }
                if (kb > 0) { const double one_ = 1.0; const int ldd = GDB; BL(dsyrk_)("L", "T", &nt, &kb, &one_, D, &ldd, &one_, g, &nt); }
                free(D);
            }
            if (brisk_par_failed(pm_)) { free(Gs); brisk_par_raise(pm_); return 1; }     /* (8 December 2026, the C library's audit, ISSUES 978) */
            const double tgs = lp_time();
            #pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1)
            for (int a = 0; a < nt; a++)
                for (int b = a; b < nt; b++) { double t = 0; for (int st = 0; st < ns; st++) t += Gs[(size_t)st * nt * nt + (size_t)a * nt + b]; S->G[b + (size_t)a * nt] = t; }
            if (getenv("BRISK_LPDBG") && S->nfact <= 3) printf("     [G by rows: W by rows %.3fs, %d strips on %d threads %.3fs, their sum %.3fs]\n", tgr - tgW, ns, nth, tgs - tgr, lp_time() - tgs);
            free(Gs);
        } else
            for (int a = 0; a < nt; a++) {
                for (int p = S->Wp[a]; p < S->Wp[a + 1]; p++) S->xw[S->Wi[p]] = S->Wx[p];
                for (int b = a; b < nt; b++) { double s = 0; for (int p = S->Wp[b]; p < S->Wp[b + 1]; p++) s += S->Wx[p] * S->xw[S->Wi[p]]; S->G[b + (size_t)a * nt] = s; }
                for (int p = S->Wp[a]; p < S->Wp[a + 1]; p++) S->xw[S->Wi[p]] = 0.0;
            }
        free(rc);
        for (int a = 0; a < nt; a++) {
            const double ci = a < nd ? 1.0 / S->theta[S->dcol[a]] : -1.0 / S->Edel[a - nd];
            if (nE) S->Glam[nt + a] = 1.0 / sqrt(fabs(ci) + S->G[a + (size_t)a * nt]);    /* (the scaling of G for its eigenvalues) */
            S->G[a + (size_t)a * nt] += ci;
        }
        if (nE) for (int a = 0; a < nt; a++) for (int b = a; b < nt; b++) S->G[b + (size_t)a * nt] *= S->Glam[nt + a] * S->Glam[nt + b];
        if (getenv("BRISK_LPDBG") && S->nfact <= 3) printf("     [dense correction: %d columns, W %d entries (%.1f per column of %d rows), %.3fs (W %.3fs by %s, G %.3fs by %s: products by columns %.2e, by rows %.2e of which %.2e in long rows); sparse solves %.2e, blocks %.2e multiplications]\n", nt, nw, (double)nw / nt, m, lp_time() - tg0, tgW - tg0, useblk ? "blocks" : "sparse solves", lp_time() - tgW, byrow ? "rows" : "columns", fl_col, fl_row, fl_rd, S->w_sp_flops, (double)nt * schol_lsolve_flops(S->sc));
        int info = 0;
        /* with rows of no sparse entry the dense columns alone cover them, and when they are more than those columns the
         * normal equations are singular (lp_densecols: 139 such rows, 20 columns; the joined factorization replaces the
         * tiny pivots, here G is singular): G by its eigenvalues, the directions of eigenvalues below 1e-12 of the
         * largest dropped. For consistent equations (b in the range of A) any solution z of G z = h gives a solution of
         * the normal equations: M (M_s^-1 r - M_s^-1 U z) = r + U C (h - G z) with M = M_s + U C U' (22 October 2026) */
        if (nE == 0) BL(dpotrf_)("L", &nt, S->G, &nt, &info);
        else BL(dsyev_)("V", "L", &nt, S->G, &nt, S->Glam, S->Gwork, &S->lGwork, &info);
        if (info) { S->t_fact += lp_time() - t0; return 1; }
        if (getenv("BRISK_LPDBG") && S->nfact <= 3) S->dbg_prec = 1;
        if (nE && getenv("BRISK_LPDBG") && S->nfact <= 3) {
            double lmax = 0; for (int a = 0; a < nt; a++) lmax = fmax(lmax, fabs(S->Glam[a]));
            int nz = 0, nneg = 0; for (int a = 0; a < nt; a++) { if (fabs(S->Glam[a]) <= 1e-12 * lmax) nz++; else if (S->Glam[a] < 0) nneg++; }
            printf("     [G: eigenvalues %.1e .. %.1e (largest |.| %.1e), %d dropped, %d negative; sparse factor: %d tiny pivots]\n", S->Glam[0], S->Glam[nt - 1], lmax, nz, nneg, schol_ntiny(S->sc));
        }

        S->t_dense += lp_time() - tg0; t_gpart += lp_time() - tgw;
    }
    S->t_fact += lp_time() - t0;
    if (S->fact_ms) brisk_flag_set(S->fact_ms, (int)fmin(2e9, 1e3 * (lp_time() - t0)) + 1);
    return 0;
}
/* gw <- G^-1 gw (the dense columns' small matrix, factored by ne_factor) */
static void ne_gsolve(LpS *S) {
    const int nt = S->nd + S->nE, one = 1; int info = 0;
    if (S->nE == 0) { BL(dpotrs_)("L", &nt, &one, S->G, &nt, S->gw, &nt, &info); return; }
    /* G = D^-1 Gs D^-1 (D the scaling, Glam[nt..]), Gs = V diag(lambda) V': z = D V diag(1 / lambda, 0 below 1e-12 of the largest) V' D h */
    const double *sc = S->Glam + nt;
    double lmax = 0; for (int a = 0; a < nt; a++) lmax = fmax(lmax, fabs(S->Glam[a]));
    double *t = S->Gwork;
    for (int b = 0; b < nt; b++) S->gw[b] *= sc[b];
    for (int a = 0; a < nt; a++) { double v = 0; const double *va = S->G + (size_t)a * nt; for (int b = 0; b < nt; b++) v += va[b] * S->gw[b]; t[a] = fabs(S->Glam[a]) > 1e-12 * lmax ? v / S->Glam[a] : 0.0; }
    for (int b = 0; b < nt; b++) S->gw[b] = 0;
    for (int a = 0; a < nt; a++) { const double ta = t[a]; if (ta != 0.0) { const double *va = S->G + (size_t)a * nt; for (int b = 0; b < nt; b++) S->gw[b] += ta * va[b]; } }
    for (int b = 0; b < nt; b++) S->gw[b] *= sc[b];
}
/* the correction between the halves of the solve: x <- x - W G^-1 W' x on x = L^-1 P r (permuted ordering) */
static void ne_mid(void *ctx, double *x) {
    LpS *S = ctx;
    const int nt = S->nd + S->nE, m = S->m;
    /* (W' x by columns, W g by rows: each sum in a fixed order, on the threads from 200,000 entries of W) */
    int nth = 1;
#ifdef _OPENMP
    if (!omp_in_parallel() && S->Wp[nt] >= 200000) nth = omp_get_max_threads();
#endif
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if (nth > 1)
    for (int a = 0; a < nt; a++) { double s = 0; for (int p = S->Wp[a]; p < S->Wp[a + 1]; p++) s += S->Wx[p] * x[S->Wi[p]]; S->gw[a] = s; }
    ne_gsolve(S);
    if (S->Wrok) {
        const size_t *rp = S->Wrp; const int *rc = S->Wrc; const double *rv = S->Wrv; const double *g = S->gw;
        #pragma omp parallel for schedule(static, 4096) num_threads(nth) if (nth > 1)
        for (int i = 0; i < m; i++) { double t = 0; for (size_t q = rp[i]; q < rp[i + 1]; q++) t += rv[q] * g[rc[q]]; x[i] -= t; }
    } else
        for (int a = 0; a < nt; a++) { const double g = S->gw[a]; if (g != 0.0) for (int p = S->Wp[a]; p < S->Wp[a + 1]; p++) x[S->Wi[p]] -= g * S->Wx[p]; }
}
int schol_solve_mid(const SChol *S, double *b, void (*mid)(void *, double *), void *ctx);
/* z = P^-1 r: the factored sparse part and the dense columns by the Woodbury formula */
/* (8 December 2026, with the factor in single precision) L y = b, then L' x = y, for a dense lower factor L of order m, in
 * place in x. By blocks of 256 columns: the diagonal block by a triangular solve, the block's other entries by products on
 * the threads over pieces of fixed size (1,024 rows forward, 32 columns backward), so that the result does not depend on the
 * number of threads. One library solve of the whole triangle runs on one thread at the speed of the memory. */
static void fsp_solve(const float *L, int m, float *x) {
    extern void BL(strsm_)(const char *, const char *, const char *, const char *, const int *, const int *, const float *, const float *, const int *, float *, const int *);
    extern void BL(sgemv_)(const char *, const int *, const int *, const float *, const float *, const int *, const float *, const int *, const float *, float *, const int *);
    const int nb = 256, one = 1; const float fo = 1.0f, fm = -1.0f;
    const int par = m >= 2048 && !omp_in_parallel();
    for (int j = 0; j < m; j += nb) {
        const int b = m - j < nb ? m - j : nb, rest = m - j - b;
        BL(strsm_)("L", "L", "N", "N", &b, &one, &fo, L + j + (size_t)j * (size_t)m, &m, x + j, &b);
        const int npc = (rest + 1023) / 1024;
        #pragma omp parallel for schedule(static) if (par && npc > 1)
        for (int c = 0; c < npc; c++) {
            const int r0 = c * 1024, rr = rest - r0 < 1024 ? rest - r0 : 1024;
            BL(sgemv_)("N", &rr, &b, &fm, L + (j + b + r0) + (size_t)j * (size_t)m, &m, x + j, &one, &fo, x + j + b + r0, &one);
        }
    }
    for (int j = ((m - 1) / nb) * nb; j >= 0; j -= nb) {
        const int b = m - j < nb ? m - j : nb, rest = m - j - b;
        if (rest > 0) {
            const int npc = (b + 31) / 32;
            #pragma omp parallel for schedule(static) if (par && rest >= 1024)
            for (int c = 0; c < npc; c++) {
                const int c0 = c * 32, bc = b - c0 < 32 ? b - c0 : 32;
                BL(sgemv_)("T", &rest, &bc, &fm, L + (j + b) + (size_t)(j + c0) * (size_t)m, &m, x + j + b, &one, &fo, x + j + c0, &one);
            }
        }
        BL(strsm_)("L", "L", "T", "N", &b, &one, &fo, L + j + (size_t)j * (size_t)m, &m, x + j, &b);
    }
}
static void ne_prec(LpS *S, const double *r, double *z) {
    const int m = S->m;
    S->nprec++;
    if (S->jac) { for (int i = 0; i < m; i++) z[i] = r[i] * S->jd[i]; return; }
    if (S->fsp) {      /* (the factor in single precision, of the matrix scaled to a unit diagonal) */
        float *zf = S->Fw;
        for (int i = 0; i < m; i++) zf[i] = (float)(r[i] * S->Fd[i]);
        fsp_solve(S->Ff, m, zf);
        for (int i = 0; i < m; i++) z[i] = (double)zf[i] * S->Fd[i];
        return;
    }
    if (S->nd == 0) { memcpy(z, r, sizeof(double) * (size_t)m); schol_solve(S->sc, z, S->w3); return; }
    if (S->bord) {      /* (BRISK_LPBORDER) [M_s A_d; A_d' -Theta_d^-1] [z; t] = [r; 0] */
        double *zb = S->bw, *wk = S->bw + m + S->bord + 1;
        memcpy(zb, r, sizeof(double) * (size_t)m); memset(zb + m, 0, sizeof(double) * (size_t)S->bord);
        schol_solve(S->sc, zb, wk); memcpy(z, zb, sizeof(double) * (size_t)m); return;
    }
    /* the dense columns: z = P' L^-T (x - W G^-1 W' x), x = L^-1 P r */
    const int nd = S->nd, nt = nd + S->nE;
    double *x = S->w3;
    const int withz = S->zok;     /* (31 October 2026: y = M_s^-1 r by the full solve, then y - Z G^-1 U'y) */
    if (withz) {
        memcpy(z, r, sizeof(double) * (size_t)m);
        schol_solve(S->sc, z, x);
        for (int a = 0; a < nt; a++) {
            double s = 0;
            if (a < nd) { const int j = S->dcol[a]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) s += S->Ax[p] * z[S->Ai[p]]; }
            else s = z[S->Erow[a - nd]];
            S->gw[a] = s;
        }
    } else {
        /* (1 November 2026) the factor's solve on the threads with the correction between its halves (ne_mid): the
         * two-sweep form at the cost of the full solve, without Z */
        memcpy(z, r, sizeof(double) * (size_t)m);
        if (schol_solve_mid(S->sc, z, ne_mid, S)) return;
        schol_perm_vec(S->sc, r, x);
        schol_lsolve(S->sc, x);
        ne_mid(S, x);
        schol_ltsolve(S->sc, x);
        schol_unperm_vec(S->sc, x, z);
        return;
    }
    ne_gsolve(S);
    {
        /* z -= Z g, Z in chunks of 32 columns, each m rows of 32 in the permuted ordering: row i of the permuted vector
         * takes its sum over the columns in their order, the rows in strips on the threads (any thread count) */
        const int CB = LP_ZCB, nch = (nt + CB - 1) / CB; const int *ip = schol_iperm(S->sc);
        double *yp = x;                                       /* (w3: 2m + 2 doubles) */
        for (int i = 0; i < m; i++) yp[ip[i]] = z[i];
        double *gc = xm(sizeof(double) * (size_t)nch * CB);
        for (int a = 0; a < nch * CB; a++) gc[a] = a < nt ? S->gw[a] : 0.0;
        const int nst = (m + 4095) / 4096;
        int nth = 1;
#ifdef _OPENMP
        if (!omp_in_parallel() && (double)m * nt >= 2e6) nth = omp_get_max_threads();
#endif
        #pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1)
        for (int st = 0; st < nst; st++) {
            const int r0 = st * 4096, r1 = r0 + 4096 < m ? r0 + 4096 : m;
            for (int ch = 0; ch < nch; ch++) {
                const double *Zc = S->Z + (size_t)ch * CB * m; const double *g = gc + (size_t)ch * CB;
                for (int i = r0; i < r1; i++) { const double *zr = Zc + (size_t)i * CB; double t = 0; for (int c = 0; c < CB; c++) t += zr[c] * g[c]; yp[i] -= t; }
            }
        }
        free(gc);
        for (int i = 0; i < m; i++) z[i] = yp[ip[i]];
    }
}
/* (A Theta A') x = r: the preconditioner, then CG on the true matrix until the residual is below
 * rtol |r| (at most maxcg steps); returns the relative residual */
static double ne_cg(LpS *S, double *x, double nr, double rn, double rtol, int maxcg);
static void M_mul(LpS *S, const double *x, double *y);
static double ne_solve(LpS *S, const double *r, double *x, double rtol, int maxcg) {
    const double t0 = lp_time();
    if (S->dbg_prec) {      /* (debugging) the preconditioner on a consistent right-hand side M y, y random */
        S->dbg_prec = 0;
        const int mm = S->m; double *yy = xm(sizeof(double) * mm), *rr = xm(sizeof(double) * mm), *zz = xm(sizeof(double) * mm), *qq = xm(sizeof(double) * mm);
        unsigned sd = 7; for (int i = 0; i < mm; i++) { sd = sd * 1103515245u + 12345u; yy[i] = ((sd >> 16) & 1023) / 512.0 - 1; }
        M_mul(S, yy, rr); ne_prec(S, rr, zz); M_mul(S, zz, qq);
        double e = 0, nn = 0, eE = 0; for (int i = 0; i < mm; i++) { e += (qq[i] - rr[i]) * (qq[i] - rr[i]); nn += rr[i] * rr[i]; }
        for (int k = 0; k < S->nE; k++) { const int i = S->Erow[k]; eE += (qq[i] - rr[i]) * (qq[i] - rr[i]); }
        printf("     [preconditioner on M y: relative residual %.1e (in the rows of no sparse entry %.1e)]\n", sqrt(e / nn), sqrt(eE / nn));
        {   /* the sparse part alone: M_s y = A_s Theta A_s' y + Edel y_E + reg y, solved by the factor */
            memset(rr, 0, sizeof(double) * mm);
            for (int j = 0; j < S->n; j++) { if (S->isd && S->isd[j]) continue; double t = 0; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) t += S->Ax[p] * yy[S->Ai[p]]; t *= S->theta[j]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) rr[S->Ai[p]] += t * S->Ax[p]; }
            for (int k = 0; k < S->nE; k++) rr[S->Erow[k]] += S->Edel[k] * yy[S->Erow[k]];
            for (int i = 0; i < mm; i++) rr[i] += S->reg * yy[i];
            memcpy(zz, rr, sizeof(double) * mm); schol_solve(S->sc, zz, S->w3);
            double e2 = 0, n2 = 0; for (int i = 0; i < mm; i++) { e2 += (zz[i] - yy[i]) * (zz[i] - yy[i]); n2 += yy[i] * yy[i]; }
            printf("     [the sparse factor on M_s y: relative error %.1e; %d dense columns flagged]\n", sqrt(e2 / n2), S->isd ? 1 : 0);
        }
        free(yy); free(rr); free(zz); free(qq);
    }
    const int m = S->m;
    double *res = S->pr, *q = S->pq;
    const double nr = sqrt(dot(m, r, r));
    S->nsolve++;
    if (nr == 0) { memset(x, 0, sizeof(double) * (size_t)m); S->t_solve += lp_time() - t0; return 0; }
    ne_prec(S, r, x);
    M_mul(S, x, q);
    for (int i = 0; i < m; i++) res[i] = r[i] - q[i];
    const double rn0 = sqrt(dot(m, res, res));
    if (rn0 <= rtol * nr || (maxcg <= 0 && !S->fsp) || (S->jac_atol > 0 && rn0 <= S->jac_atol)) { S->t_solve += lp_time() - t0; return rn0 / nr; }
    if (S->fsp) {      /* (the factor in single precision: the conjugate gradients always allowed; a miss ends its use) */
        const double w0_ = S->worst; const long cg0_ = S->ncg;
        const double o_ = ne_cg(S, x, nr, rn0, rtol, maxcg > 8 ? maxcg : 8);
        if (o_ <= rtol || o_ <= 1e-12) {
            S->t_solve += lp_time() - t0; return o_;
        }
        if (getenv("BRISK_LPDBG")) fprintf(stderr, "     [the factor in single precision: a solve ended at %.1e (target %.1e, %ld steps): the factorization in double precision]\n", o_, rtol, S->ncg - cg0_);
        S->worst = w0_; S->fsp_off = 1; S->fsp = 0;
        S->t_solve += lp_time() - t0;
        if (ne_factor(S)) return o_;
        const double t1 = lp_time();
        ne_prec(S, r, x);
        M_mul(S, x, q);
        for (int i = 0; i < m; i++) res[i] = r[i] - q[i];
        const double rn1 = sqrt(dot(m, res, res));
        if (rn1 <= rtol * nr || maxcg <= 0 || (S->jac_atol > 0 && rn1 <= S->jac_atol)) { S->t_solve += lp_time() - t1; return rn1 / nr; }
        const double o2_ = ne_cg(S, x, nr, rn1, rtol, maxcg);
        S->t_solve += lp_time() - t1;
        return o2_;
    }
    const double out = ne_cg(S, x, nr, rn0, rtol, maxcg);
    S->t_solve += lp_time() - t0;
    return out;
}
/* CG on A Theta A' from x with the residual in S->pr (norm rn; the right-hand side's norm nr):
 * the best iterate is left in x; returns its relative residual */
static double ne_cg(LpS *S, double *x, double nr, double rn, double rtol, int maxcg) {
    const int m = S->m;
    double *res = S->pr, *z = S->pz, *p = S->pp, *q = S->pq;
    ne_prec(S, res, z);
    memcpy(p, z, sizeof(double) * (size_t)m);
    double rz = dot(m, res, z), best = rn;
    double rprev2 = rn, rprev1 = rn;
    double *xb = S->w2; memcpy(xb, x, sizeof(double) * (size_t)m);
    for (int k = 0; k < maxcg; k++) {
        M_mul(S, p, q);
        const double pq = dot(m, p, q);
        if (!(pq > 0) || !isfinite(pq)) break;
        const double al = rz / pq;
        for (int i = 0; i < m; i++) { x[i] += al * p[i]; res[i] -= al * q[i]; }
        S->ncg++;
        rn = sqrt(dot(m, res, res));
        if (rn < best) { best = rn; memcpy(xb, x, sizeof(double) * (size_t)m); }
        if (rn <= rtol * nr) break;
        if (S->jac_atol > 0 && rn <= S->jac_atol) break;
        if (rn > 1e3 * best) break;
        /* no progress in two steps (replaced pivots: the preconditioner is singular there): the direct solve stands */
        if (k >= 1 && rn > 0.5 * rprev2 && !S->jac) break;   /* (the diagonal preconditioner's residual may stall a few steps) */
        /* (without a factorization: the iteration's solves within their budget of counted work (jac_cap); a
         * budget of steps per solve at a twentieth of the factorization's flops was ten times too generous on dense rows:
         * heldout2_dense_border_2160, LP, 0.21 -> 0.42 s) */
        if (S->jac && S->ncg - S->jac_cg0 >= S->jac_cap) break;
        rprev2 = rprev1; rprev1 = rn;
        ne_prec(S, res, z);
        const double rz2 = dot(m, res, z), be = rz2 / rz; rz = rz2;
        for (int i = 0; i < m; i++) p[i] = z[i] + be * p[i];
    }
    memcpy(x, xb, sizeof(double) * (size_t)m);
    if (best / nr > S->worst && !(S->jac_atol > 0 && best <= S->jac_atol)) S->worst = best / nr;
    return best / nr;
}

static void lps_free(LpS *S) {
    free(S->Ff); free(S->Fw); free(S->Fd);
    free(S->Fp); free(S->Fj); free(S->Fx);
    if (S->sepsz_own) { free(S->sepsz); free(S->seppos); }
    free(S->Ap); free(S->Ai); free(S->Ax); free(S->Rp); free(S->Rj); free(S->Rq); free(S->Rx); free(S->b); free(S->c); free(S->u); free(S->bd); free(S->fr); free(S->ufar);
    free(S->rs); free(S->cs); free(S->dcol); free(S->isd); free(S->djoin); free(S->qv); free(S->Bo); free(S->bw); free(S->bwk); free(S->qdres); free(S->dwk); if (S->sc) schol_free(S->sc); free(S->Mp); free(S->Mi); free(S->Mo);
    free(S->Z); free(S->V); free(S->Vw); free(S->G); free(S->gw); free(S->Wp); free(S->Wi); free(S->Wx); free(S->Wrp); free(S->Wrc); free(S->Wrv); S->Wrp = NULL; S->Wrc = NULL; S->Wrv = NULL; S->Wrok = 0; free(S->xw); free(S->wmark); free(S->wsn); free(S->Erow); free(S->Edel); free(S->Gpiv); free(S->Gwork); free(S->Glam); free(S->dreg); free(S->theta); free(S->w1); free(S->w2); free(S->w4); free(S->w3); free(S->wn); free(S->acc); if (S->acc_t) { for (int t = 0; t < S->nacc_t; t++) free(S->acc_t[t]); free(S->acc_t); }
    free(S->pr); free(S->pz); free(S->pp); free(S->pq); free(S->jd);
    free(S->Md); free(S->Wd); free(S->scol); free(S->vpart);
}

/* 18 October 2026 (LP/SOCP): the largest factor (entries) that fits: half of the memory the process may use (the
 * physical memory, or the address-space limit when one is set), at 8 bytes an entry and twice that for the
 * analysis and the panels. Before, 2^31 entries (17 GB): a staircase LP whose factor needs 1.96e8 entries more than
 * the 7 GB of the host was killed instead of being handed to the SOCP solver. */
/* (15 November 2026, ISSUES 894) half of the memory the process has not yet used, not half of all of it: the factor
 * comes on top of what the process holds when the analysis runs (the problem, its standard form, the pattern of A A' and,
 * in the race, the simplex jobs beside the method), and the other half is left for the rest to grow. The memory in use is
 * the address space when the address-space limit is the binding one, the resident memory otherwise (Linux's
 * /proc/self/statm; elsewhere none is counted, as before). neos-2075418-temuka (LP) under a 6 GB address-space limit: 4.5 GB
 * in use at the analysis, its factor of 7.8e7 entries (1.4 GB with its copy) was allowed and its allocation then ended the
 * process ("out of memory"), with the race's dual simplex method, which gives the result in 1.1 GB, still running; now the
 * method reports that its factor does not fit and the race goes on. BRISK_LPMEMDBG=1: the numbers on stderr */
/* (17 November 2026) the factorization in place, over the assembled normal equations: the method assembles them before every
 * factorization (ne_factor) and reads only the factor, so the copy of the factor (8 bytes an entry, the half of the cap's 16
 * bytes) is not needed; the cap counts 8 bytes an entry. thk_63 (LP, 2.36 million rows after the presolve): the factor of
 * 3.35e8 entries (Gurobi's barrier: 3.06e8) was refused under a 13 GB address-space limit (cap 2.5e8 entries), and with
 * the cap lifted its copy failed at 9.2 GB */
/* the memory the process may still take, in bytes (declared in lpsolve.h; the basis factorization's dense kernel asks too) */
static double lp_mem_left_u(double *usedp);
double lp_mem_left(void) { return lp_mem_left_u(NULL); }
/* (8 December 2026) the same, and the memory the process holds now (for the race of the LP methods, simplex.c: a method
 * started beside another holds the LP in its own forms) */
double lp_mem_left_used(double *usedp) { return lp_mem_left_u(usedp); }
static double lp_mem_left_u(double *usedp) {
    double mem = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGESIZE);
    int aslim = 0;
    struct rlimit rl; if (getrlimit(RLIMIT_AS, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && (double)rl.rlim_cur < mem) { mem = (double)rl.rlim_cur; aslim = 1; }
    if (!(mem > 0)) mem = 8e9;
    /* (1 December 2026) a container's limit counts too (brisk_mem_limit, main.c: the lowest cgroup limit above the process),
     * and so does what the machine can still give (MemAvailable): the physical memory less this process's own was the whole
     * measure, so under a container's limit, or beside other processes, the factor was sized for memory that is not there */
    { extern double brisk_mem_limit(void); const double lim = brisk_mem_limit(); if (lim > 0 && lim < mem && !aslim) mem = lim; }
    double used = 0;
    {   long sz = 0, rs = 0; FILE *f_ = fopen("/proc/self/statm", "r");
        if (f_) { if (fscanf(f_, "%ld %ld", &sz, &rs) != 2) sz = rs = 0; fclose(f_); }
        used = (double)(aslim ? sz : rs) * (double)sysconf(_SC_PAGESIZE);
        if (!(used >= 0) || used > mem) used = used > mem ? mem : 0;
        if (getenv("BRISK_LPMEMDBG")) fprintf(stderr, "   [memory %.2f GB, in use %.2f GB (%s)]\n", mem / 1e9, used / 1e9, aslim ? "address space" : "resident"); }
    double left = mem - used;
    if (usedp) *usedp = used;
    {   FILE *f_ = fopen("/proc/meminfo", "r");
        if (f_) { char ln[256]; while (fgets(ln, sizeof ln, f_)) { double kb; if (sscanf(ln, "MemAvailable: %lf", &kb) == 1) { if (kb > 0 && 1024.0 * kb < left) left = 1024.0 * kb; break; } } fclose(f_); } }
    return left;
}
static size_t lp_fillcap(void) {
    double cap = 0.5 * lp_mem_left() / 8.0;
    if (cap > (double)((size_t)1 << 31)) cap = (double)((size_t)1 << 31);
    return (size_t)cap;
}
/* the dense columns, the sparse columns by rows, the pattern of A_s A_s' and its analysis
 * (again, without dense columns, when the Woodbury correction loses its accuracy); 0: done */
extern double schol_upd_entries(const SChol *S_);
typedef struct { double flops, lnz; int nd, ok; double dthr, dnz; int pat, ndb; int lb, full; int bord; double upd; } LpNeCost;   /* (lb: the estimate was stopped, flops is a lower bound; full: its pattern is full; set by ne_cost_thr) */
static void ne_cost_thr(int m, int n, const int *Ap, const int *Ai, const double *Ax, LpNeCost *C, double budget, double thr, const volatile double *cap);
static double ne_dense_choice(int m, int n, const int *Ap, const int *Ai, const double *Ax, int verbose, double budget, LpNeCost *out);
static double ne_iter_cost_of(const LpS *S);   /* (an iteration's cost by ne_iter_cost on S's analysis) */
/* (25 November 2026) Columns that link otherwise independent groups of rows, found from the structure and not from their
 * length. degme (LP, 185,501 rows): no column has more than 18 entries, and the normal equations' factor costs 2.45e11
 * operations in the best order found; Gurobi keeps 901 columns apart and its factor costs 1.06e9. The graph of rows and
 * columns (a vertex each, an edge for each entry) is ordered by nested dissection (METIS). A separator of that graph holds
 * rows and columns, and a column in a separator is one whose removal makes the two sides independent: kept apart (a vertex
 * of the bordered matrix, ordered last) it costs one row of the border, where in the normal equations its clique joins the
 * two sides. The separators are read off the order's elimination tree: a vertex of a separator of a large part has a large
 * subtree. szc[j]: the size of column j's subtree; the columns with a subtree of tau vertices or more are the selection
 * that a choice of -tau names (LpS.dthr <= -2). Rows longer than n / 20 (and 1,000) are left out of the graph: each is a
 * dense row of the normal equations, which their order puts last. The bordered matrix (the rows and the columns kept
 * apart) can be factorized in the dissection's own order, each column kept apart at its place in its separator and not
 * after all the rows (ne_setup compares the two orders by their exact counts): degme, 1.2e9 operations for every row and
 * column in that order against 3.5e9 with 917 columns after the rows. The order is the same at any number of threads (the
 * bundled METIS, metis/README.md). Returns 0 when the sizes are set. */
static int ne_sep_sizes(int m, int n, const int *Ap, const int *Ai, long *szc, double *faug, int *vpos, int seplim)
{
    if (faug) *faug = 1e300;
#ifdef HAVE_METIS
    extern int METIS_NodeND(int *nvtxs, int *xadj, int *adjncy, int *vwgt, int *options, int *perm, int *iperm);
    extern void BRISK_METIS_SetThreads(int nt);
    const long nz = Ap[n]; const double t0 = lp_time();
    if (2 * nz > 2000000000L || (long)m + n > 2000000000L) return 1;
    int *rl = xz(sizeof(int) * ((size_t)m + 1)), *rid = xm(sizeof(int) * ((size_t)m + 1));
    for (long p = 0; p < nz; p++) rl[Ai[p]]++;
    const int hub = n / 20 > 1000 ? n / 20 : 1000; int mr = 0;
    for (int i = 0; i < m; i++) rid[i] = rl[i] > hub ? -1 : mr++;
    int N = mr + n;
    int *xa = xz(sizeof(int) * ((size_t)N + 2)), *ad = xm(sizeof(int) * ((size_t)(2 * nz) + 1)), *cur = xm(sizeof(int) * ((size_t)mr + 1));
    for (int i = 0; i < m; i++) if (rid[i] >= 0) xa[rid[i] + 1] = rl[i];
    for (int j = 0; j < n; j++) { int c = 0; for (int p = Ap[j]; p < Ap[j + 1]; p++) c += rid[Ai[p]] >= 0; xa[mr + j + 1] = c; }
    for (int v = 0; v < N; v++) xa[v + 1] += xa[v];
    for (int r = 0; r < mr; r++) cur[r] = xa[r];
    for (int j = 0; j < n; j++) { int t = xa[mr + j]; for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int r = rid[Ai[p]]; if (r < 0) continue; ad[cur[r]++] = mr + j; ad[t++] = r; } }
    int *perm = xm(sizeof(int) * ((size_t)N + 1)), *ipos = xm(sizeof(int) * ((size_t)N + 1));
#ifdef _OPENMP
    BRISK_METIS_SetThreads(omp_in_parallel() ? 1 : omp_get_max_threads());
#endif
    int nv = N;
    extern int BRISK_METIS_NodeND(int *nvtxs, int *xadj, int *adjncy, int *vwgt, int *options, int *perm, int *iperm, int seplim, int *topsep, int *stopped);
    int tsep = 0, stp = 0;
    static int slon_ = -1; if (slon_ < 0) { const char *x_ = getenv("BRISK_LPSEPLIM"); slon_ = x_ ? atoi(x_) : 1; }
    const int ok = BRISK_METIS_NodeND(&nv, xa, ad, NULL, NULL, perm, ipos, slon_ ? seplim : 0, &tsep, &stp) == 1 && !stp;
    if (getenv("BRISK_LPDBG")) printf("     [the first separator: %d of %d vertices, %.3g flops as a dense block (the limit %d)%s, %.2f s]\n", tsep, N, (double)tsep * tsep * tsep / 3.0, seplim, stp ? ": the dissection stopped there" : "", lp_time() - t0);
    if (ok) {
        /* the elimination tree of the order (Liu's algorithm with path compression) and its subtrees' sizes */
        int *par = xm(sizeof(int) * ((size_t)N + 1)), *anc = xm(sizeof(int) * ((size_t)N + 1)); long *sz = xm(sizeof(long) * ((size_t)N + 1));
        for (int k = 0; k < N; k++) {
            par[k] = anc[k] = -1; sz[k] = 1; const int v = perm[k];
            for (int e = xa[v]; e < xa[v + 1]; e++) { int i = ipos[ad[e]]; while (i != -1 && i < k) { const int nx = anc[i]; anc[i] = k; if (nx == -1) par[i] = k; i = nx; } }
        }
        for (int k = 0; k < N; k++) if (par[k] >= 0) sz[par[k]] += sz[k];
        for (int j = 0; j < n; j++) szc[j] = sz[ipos[mr + j]];
        /* each vertex's position in the order (row i: vpos[i], -1 when left out; column j: vpos[m + j]) */
        if (vpos) { for (int i = 0; i < m; i++) vpos[i] = rid[i] >= 0 ? ipos[rid[i]] : -1; for (int j = 0; j < n; j++) vpos[m + j] = ipos[mr + j]; }
        free(par); free(anc); free(sz);
        /* the factor's operations when every row and column is eliminated in the dissection's order (the matrix with a
         * vertex for each column): what the structure can give, before any selection is priced */
        if (faug) {
            extern int schol_exact_counts(int m, const int *deg, int *const *nbr, const int *P, double *flops_out, double *nnz_out);
            int *dg = xm(sizeof(int) * ((size_t)N + 1)), **nb = xm(sizeof(int *) * ((size_t)N + 1)); double fl = 1e300, nn = 0;
            for (int v = 0; v < N; v++) { dg[v] = xa[v + 1] - xa[v]; nb[v] = ad + xa[v]; }
            if (schol_exact_counts(N, dg, nb, perm, &fl, &nn) == 0) *faug = fl;
            free(dg); free(nb);
        }
    }
    if (getenv("BRISK_LPDBG")) printf("     [the graph of %d rows (%d long ones left out) and %d columns, %ld entries, ordered by nested dissection: %.2f s%s]\n", mr, m - mr, n, (long)xa[N], lp_time() - t0, ok ? "" : " (failed)");
    free(rl); free(rid); free(xa); free(ad); free(cur); free(perm); free(ipos);
    return ok ? 0 : 1;
#else
    (void)m; (void)n; (void)Ap; (void)Ai; (void)szc; return 1;
#endif
}
/* (25 November 2026) the dissection of the last structural choice taken (ne_dense_choice), kept for the set-up of the solve
 * that follows, which would dissect the same graph again (degme, LP: 3.6 s): one entry, under a lock, keyed by the
 * pattern (its sizes and a hash of its arrays) and given to the first set-up that asks for that pattern; a later choice
 * replaces it, and the solve's end drops it (lp_sep_keep_drop), so that nothing outlives the solve. A miss only costs the
 * dissection again: the result is the same either way. */
static struct { int m, n; long nz; uint64_t h; long *sz; int *pos; } g_sepkeep;
static uint64_t lp_pat_hash(int n, const int *Ap, const int *Ai) {
    uint64_t h = 1469598103934665603ull; const long nz = Ap[n];
    for (int j = 0; j <= n; j++) h = (h ^ (uint64_t)(unsigned)Ap[j]) * 1099511628211ull;
    for (long p = 0; p < nz; p++) h = (h ^ (uint64_t)(unsigned)Ai[p]) * 1099511628211ull;
    return h;
}
static void lp_sep_keep_put(int m, int n, const int *Ap, const int *Ai, long *sz, int *pos) {
    const uint64_t h = lp_pat_hash(n, Ap, Ai);
    #pragma omp critical(lp_sepkeep)
    { free(g_sepkeep.sz); free(g_sepkeep.pos); g_sepkeep.m = m; g_sepkeep.n = n; g_sepkeep.nz = Ap[n]; g_sepkeep.h = h; g_sepkeep.sz = sz; g_sepkeep.pos = pos; }
}
static int lp_sep_keep_take(int m, int n, const int *Ap, const int *Ai, long **sz, int **pos) {
    int ok = 0;
    if (!g_sepkeep.sz || g_sepkeep.m != m || g_sepkeep.n != n || g_sepkeep.nz != (long)Ap[n]) return 0;
    const uint64_t h = lp_pat_hash(n, Ap, Ai);
    #pragma omp critical(lp_sepkeep)
    { if (g_sepkeep.sz && g_sepkeep.m == m && g_sepkeep.n == n && g_sepkeep.nz == (long)Ap[n] && g_sepkeep.h == h) { *sz = g_sepkeep.sz; *pos = g_sepkeep.pos; g_sepkeep.sz = NULL; g_sepkeep.pos = NULL; ok = 1; } }
    return ok;
}
static void lp_sep_keep_drop(void) {
    #pragma omp critical(lp_sepkeep)
    { free(g_sepkeep.sz); free(g_sepkeep.pos); g_sepkeep.sz = NULL; g_sepkeep.pos = NULL; }
}
/* (8 December 2026, the C library's audit, ISSUES 978) after an aborted solve (main.c, abort_reset): the dissection kept for
 * the call dropped, as the call's end drops it */
void lpsolve_abort_reset(void) { lp_sep_keep_drop(); blas_one_abort(); }
#define LP_DFAV(P) ((P).ok && (P).dthr <= -2.0 ? 1.0 : 0.5)     /* (the dual form's share of the primal's cost at which it is taken: see the choice of the form) */
#define LP_DTHR_SET(x) ((x) > 0 || (x) <= -2.0)     /* a choice of the columns kept apart was made: > 0 by length, <= -2 by structure (ne_sep_sizes) */
/* (25 November 2026) the shifts of the factorization chosen (ne_setup: S->bord, S->dthr): at the start of the solve, and again
 * when the solve leaves the form with the columns kept apart by structure for the form without them */
static void lp_reg_init(LpS *S, int nopdreg) {
    S->pdd = 0;
    S->reg = getenv("BRISK_LPREG") ? atof(getenv("BRISK_LPREG")) : 1e-14;
    S->pdreg = getenv("BRISK_LPPDREG") ? atof(getenv("BRISK_LPPDREG")) : 0.0;
    int sepreg_ = 0;        /* (the columns kept apart by structure: the shifts from the first iteration, see lp_sepreg) */
    if (lp_sepreg() && S->bord && S->dthr <= -2.0 && !getenv("BRISK_LPPDREG") && !nopdreg) { S->pdreg = getenv("BRISK_LPSEPRHO") ? atof(getenv("BRISK_LPSEPRHO")) : 1e-10; sepreg_ = 1; }
    /* (2 November 2026, BRISK_LPBORDER) the bordered quasidefinite matrix with the primal-dual regularization from the start
     * (1e-12): its factorization in a fixed order is stable for a regularized matrix (Saunders; Altman and Gondzio). Without
     * it Q083_energy_a0 (LP) lost the accuracy at its last iteration and joined 37 columns (33.4 against 22.3 s) */
    {   static int lpb = -1; if (lpb < 0) { const char *e = getenv("BRISK_LPBORDER"); lpb = e ? atoi(e) : 2; }
        if (S->bord && (lpb == 1 || lpb == 3) && !getenv("BRISK_LPPDREG") && !nopdreg) S->pdreg = 1e-12;
        if (S->pdreg > 0) S->reg = S->pdd = S->pdreg;
        /* (BRISK_LPBORDER=3, an experiment) the values of the regularization switched on after a loss (rho 1e-12 in Theta,
         * delta 1e-8 in A Theta A' + delta I), from the first iteration */
        /* (BRISK_LPBORDER=4, an experiment) rho = delta = 1e-8 from the first iteration: Theta capped at 1e8, the bordered
         * matrix kept well conditioned (Q083_energy_a0, LP: 22.8 -> 19.0 s, CG steps 282 -> 44) */
        if (S->bord && lpb == 4 && !getenv("BRISK_LPPDREG") && !nopdreg) S->pdreg = S->pdd = S->reg = 1e-8;
        if (S->bord && lpb == 3 && !getenv("BRISK_LPPDREG") && !nopdreg) { const char *e_ = getenv("BRISK_LPPDDUAL"); S->pdd = e_ ? atof(e_) : 1e-8; S->reg = fmax(S->pdd, 1e-14); } }
    S->pdrel = getenv("BRISK_LPPDREL") ? atof(getenv("BRISK_LPPDREL")) : sepreg_ && (S->relon || lp_relfirst()) ? 1e-12 : 0.0;
    if (S->pdrel > 0) { if (!S->dreg) S->dreg = xz(sizeof(double) * (size_t)(S->m + 1)); } else { free(S->dreg); S->dreg = NULL; }
    /* (25 November 2026, a test) BRISK_LPPDRELOP=0: the relative dual shift in the factor only (a preconditioner), not in the
     * operators of the refinement, of GMRES and of the residuals: the systems solved are those without it */
    S->dregop = S->dreg && (getenv("BRISK_LPPDRELOP") ? atoi(getenv("BRISK_LPPDRELOP")) != 0 : !sepreg_);
}
static int ne_setup(LpS *S, int usedense) {
    const int m = S->m, n = S->n, nz = S->Ap[n];
    free(S->qv); S->qv = NULL;
    if (ne_expired()) return 1;        /* (26 October 2026: past the time limit, or stopped: no analysis) */
    /* (25 October 2026) an estimate under a shared cap (the dense-column choice): its value now as the budget of the checks
     * on the pattern below (the bounds w^2 / m and the pattern's growth), which come before AMD's own stop at the cap:
     * savsched1's dual form (LP), the default rule's pattern alone took most of 46 s */
    if (S->est && S->est_cap && *S->est_cap > 0 && (S->est_budget <= 0 || *S->est_cap < S->est_budget)) S->est_budget = *S->est_cap;
    free(S->Rp); free(S->Rj); free(S->Rq); free(S->Rx); free(S->Mp); free(S->Mi); free(S->Mo); free(S->V); free(S->Vw); free(S->G); free(S->gw);
    free(S->Erow); free(S->Edel); free(S->Gpiv); free(S->Gwork); free(S->Glam); S->Erow = S->Gpiv = NULL; S->Edel = S->Gwork = S->Glam = NULL; S->nE = 0; S->lGwork = 0; S->ntcap = 0; S->Ecap = 0;
    for (int t = 0; t < S->nthw; t++) { free(S->xw_t[t]); free(S->wmark_t[t]); free(S->wsn_t[t]); }
    free(S->xw_t); free(S->wmark_t); free(S->wsn_t); S->xw_t = NULL; S->wmark_t = NULL; S->wsn_t = NULL; S->nthw = 0;
    free(S->Wp); free(S->Wi); free(S->Wx); free(S->Wrp); free(S->Wrc); free(S->Wrv); S->Wrp = NULL; S->Wrc = NULL; S->Wrv = NULL; S->Wrok = 0; free(S->xw); free(S->wmark); free(S->wsn); S->Wp = S->Wi = S->wsn = NULL; S->Wx = S->xw = NULL; S->wmark = NULL; S->Wcap = 0;
    S->Rp = S->Rj = S->Rq = S->Mp = S->Mi = NULL; S->Rx = S->V = S->Vw = S->G = S->gw = NULL; S->Mo = NULL;
    if (S->sc) { schol_free(S->sc); S->sc = NULL; }
    if (!S->isd) { S->isd = xz(n + 1); S->dcol = xm(sizeof(int) * (n + 1)); }
    memset(S->isd, 0, n + 1); S->nd = 0;
    /* (25 November 2026) the columns chosen by structure: those whose subtree in the nested dissection of the graph of rows
     * and columns has -dthr vertices or more (ne_sep_sizes; the sizes computed here when the caller did not give them) */
    if (usedense && m >= 500 && S->dthr <= -2.0) {
        if (!S->sepsz && !S->est && lp_sep_keep_take(m, n, S->Ap, S->Ai, &S->sepsz, &S->seppos)) S->sepsz_own = 1;
        if (!S->sepsz) {
            S->sepsz = xm(sizeof(long) * ((size_t)n + 1)); S->seppos = xm(sizeof(int) * ((size_t)m + (size_t)n + 1)); S->sepsz_own = 1;
            if (ne_sep_sizes(m, n, S->Ap, S->Ai, S->sepsz, NULL, S->seppos, 0)) { free(S->sepsz); free(S->seppos); S->sepsz = NULL; S->seppos = NULL; S->sepsz_own = 0; }
        }
        if (S->sepsz) {
            const long tau = (long)(-S->dthr); int nd = 0;
            for (int j = 0; j < n; j++) if (S->sepsz[j] >= tau && !(S->djoin && S->djoin[j])) nd++;
            static int sepmax = -1; if (sepmax < 0) { const char *e_ = getenv("BRISK_LPSEPMAX"); sepmax = e_ ? atoi(e_) : lp_sepreg() ? 1000000000 : LP_NDMAX; }     /* (a test: the most columns kept apart by structure) */
            if (nd > 0 && nd <= sepmax && (nd < n / 4 || sepmax > LP_NDMAX)) { for (int j = 0; j < n; j++) if (S->sepsz[j] >= tau && !(S->djoin && S->djoin[j])) { S->isd[j] = 1; S->dcol[S->nd++] = j; } }
        }
    }
    /* dense columns: long against the average and against the rows, and few */
    else if (usedense && m >= 500) {
        double avg = (double)nz / fmax(n, 1);
        const double thr = S->dthr > 0 ? S->dthr : fmax(fmax(50.0, 10.0 * avg), 0.1 * m);
        int nd = 0;
        for (int j = 0; j < n; j++) if (S->Ap[j + 1] - S->Ap[j] > thr && !(S->djoin && S->djoin[j])) nd++;
        if (nd > 0 && nd <= (S->dthr > 0 ? LP_NDMAX : 400) && nd < n / 4) { for (int j = 0; j < n; j++) if (S->Ap[j + 1] - S->Ap[j] > thr && !(S->djoin && S->djoin[j])) { S->isd[j] = 1; S->dcol[S->nd++] = j; } }
    }
    /* (22 October 2026, the night) an estimate against a budget: the dense columns' part of an iteration alone, above it: no
     * pattern, no analysis (neos-4532248-waihi's primal form, 290 columns over 42,907 rows). (15 November 2026) The bound is
     * ne_iter_cost's own with the factor at its least, m entries (its diagonal): nd (4 m + 2 m) for the dense columns' solves,
     * nd^3 / 3 for their Schur complement and 10 (4 m + 4 nnz) for the ten solves; before, 2 nd m alone. savsched1's dual form
     * (LP, 247,801 rows): the candidates with 1,772 and 2,036 columns apart, 3.0e9 and 2.6e9 against a budget of 2.3e9, built
     * their patterns and orderings for 0.26 s each */
    if (S->est && !S->est_nd && S->est_budget > 0 && S->nd > 0) {      /* (not ne_cost_nd's estimate, which counts the border as it is factorized) */
        const double nd = S->nd, lbd = 6.0 * nd * (double)m + nd * nd * nd / 3.0 + 40.0 * ((double)m + (double)S->Ap[S->n]);
        if (lbd > S->est_budget) { S->est_stop = 1; S->est_lb = lbd; S->est_w = 0; S->est_ndb = 1; return 0; }
    }
    /* ... and the clique of the longest sparse column: its L rows are a clique of A_s A_s', whose factorization in any
     * order costs at least 1^2 + ... + (L-1)^2 flops */
    if (S->est && S->est_budget > 0) {
        int lm = 0; for (int j = 0; j < n; j++) if (!S->isd[j] && S->Ap[j + 1] - S->Ap[j] > lm) lm = S->Ap[j + 1] - S->Ap[j];
        const double lb = (lm - 1.0) * lm * (2.0 * lm - 1.0) / 6.0;
        if (lb > S->est_budget) { S->est_stop = 1; S->est_lb = lb; S->est_w = (long)lm * (lm + 1) / 2; S->est_pat = 1; return 0; }
    }
    /* the sparse columns by rows */
    S->Rp = xz(sizeof(int) * (m + 2));
    int nzs = 0;
    for (int j = 0; j < n; j++) if (!S->isd[j]) for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { S->Rp[S->Ai[p] + 2]++; nzs++; }
    for (int i = 0; i < m; i++) S->Rp[i + 2] += S->Rp[i + 1];
    /* the rows the dense columns alone cover: no entry of the factored matrix A_s Theta A_s' (a zero pivot, which the
     * factorization would replace and the correction could not undo: neos-4763324-toguru, the row of the 231 dense
     * columns y, residual 1.7 at the first iteration) */
    if (S->nd > 0 && !S->est) {
        int ne0 = 0; for (int i = 0; i < m; i++) ne0 += S->Rp[i + 2] == S->Rp[i + 1];
        if (ne0 > 0) { S->Erow = xm(sizeof(int) * (size_t)ne0); S->Edel = xm(sizeof(double) * (size_t)ne0);
            for (int i = 0; i < m; i++) if (S->Rp[i + 2] == S->Rp[i + 1]) S->Erow[S->nE++] = i; }
        if (getenv("BRISK_LPDBG")) printf("   [dense columns apart: %d rows with no entry left]\n", ne0);
    }
    S->Rj = xm(sizeof(int) * (nzs + 1)); S->Rq = xm(sizeof(int) * (nzs + 1)); S->Rx = xm(sizeof(double) * (nzs + 1));
    for (int j = 0; j < n; j++) if (!S->isd[j]) for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { const int q = S->Rp[S->Ai[p] + 1]++; S->Rj[q] = j; S->Rq[q] = p; S->Rx[q] = S->Ax[p]; }
    S->asmw = 0; for (int j = 0; j < n; j++) if (!S->isd[j]) { const double len = S->Ap[j + 1] - S->Ap[j]; S->asmw += 0.5 * len * (len + 1.0); }
    /* 18 October 2026 (LP/SOCP): the assembly by dsyrk when it is cheaper: the scattered assembly costs
     * sum_j len_j (len_j + 1) / 2 updates of one entry each, the dense one nsc m (m + 1) / 2 flops at BLAS-3 speed,
     * about 20 times the rate of a scattered update (a dense A: 300 rows and 10,000 columns of 300 entries,
     * 0.5 s an assembly by rows). The buffer for M (m^2 entries) is bounded by 512 MB. Columns that long (a
     * fifth of the rows on average) make A A' full: its pattern is then taken as full (building it entry by entry
     * cost as much as the scattered assembly). */
    free(S->Md); free(S->Wd); free(S->scol); S->Md = S->Wd = NULL; S->scol = NULL; S->dasm = 0;
    {
        double ws = 0; int nsc = 0;
        for (int j = 0; j < n; j++) if (!S->isd[j]) { const double l = S->Ap[j + 1] - S->Ap[j]; ws += 0.5 * l * (l + 1); nsc++; }
        const double wd = 0.5 * (double)nsc * (double)m * (m + 1.0);
        int on = m <= 8192 && wd < 20.0 * ws;
        S->dasm = on; S->nsc = nsc;
    }
    const double tsu0 = lp_time();
    /* the pattern of A_s A_s' (lower, by columns; the diagonal first) */
    int *mark = xm(sizeof(int) * (m + 1)); for (int i = 0; i < m; i++) mark[i] = -1;
    long cap = 4L * nzs + m + 16, w = 0;
    int *Mi = xm(sizeof(int) * cap); S->Mp = xm(sizeof(int) * (m + 1));
    /* (22 October 2026, the night) an estimate against a budget stops as soon as the pattern alone exceeds it (the bound
     * below): sorrell3 folded, priced with its 271 columns of 50 to 2,700 entries in the factor, built a pattern of 2.7e8
     * entries in 13 s to find 2.65e12 flops against the other choice's 4.3e9 */
    double wcap = S->est && S->est_budget > 0 ? sqrt(S->est_budget * m) : 1e300;
    if (S->dasm) { cap = (long)m * (m + 1) / 2 + 1; Mi = realloc(Mi, sizeof(int) * cap); for (int i = 0; i < m; i++) { S->Mp[i] = (int)w; for (int k = i; k < m; k++) Mi[w++] = k; } }
    else for (int i = 0; i < m; i++) {
        S->Mp[i] = (int)w;
        if (w + m + 1 > cap) { cap = 2 * cap + m; Mi = realloc(Mi, sizeof(int) * cap); }
        Mi[w++] = i; mark[i] = i;
        for (int q = S->Rp[i]; q < S->Rp[i + 1]; q++) {
            const int j = S->Rj[q];
            for (int p = S->Rq[q] + 1; p < S->Ap[j + 1]; p++) { const int k = S->Ai[p]; if (mark[k] != i) { mark[k] = i; Mi[w++] = k; } }
        }
        /* (24 November 2026) the cap that the other estimates lower while this one runs, here too (the ordering's count has
         * taken it since 25 October): the pattern's bound w^2 / m is a bound on the factor, and an estimate above the cap is
         * not chosen. neos3's primal form (LP) estimated without a budget: the choice with 446 columns apart was done after
         * 0.001 s (an iteration 2.1e8 flops), while the three others, started with it on the threads, built patterns of 7 to
         * 11 million entries and ordered them for 0.9 s, each above that cost from its first 2.6 million entries */
        if (S->est && S->est_cap && (i & 255) == 255) { const double c_ = *S->est_cap; if (c_ > 0 && sqrt(c_ * m) < wcap) wcap = sqrt(c_ * m); }
        if ((double)w > wcap) { for (int r = i + 1; r <= m; r++) S->Mp[r] = (int)w; S->Mi = Mi; free(mark); S->est_stop = 1; S->est_lb = (double)w * (double)w / m; S->est_w = w; S->est_pat = 1; return 0; }
        /* (28 October 2026, the night) an estimate stopped by the caller's flag or the deadline, here too (as AMD's count is,
         * est_st 3 below): neos-5106984-jizera (LP), the dual form's pattern took seconds after the dual simplex method
         * beside it had its result, and the run waited 5.8 s for it */
        if (S->est && (i & 4095) == 4095 && ne_expired()) { for (int r = i + 1; r <= m; r++) S->Mp[r] = (int)w; S->Mi = Mi; free(mark); S->est_stop = 1; S->est_lb = 1e300; S->est_w = (long)1 << 62; return 0; }
        /* (3 November 2026, ISSUES 825) the method's own set-up stops there too (the caller reports "stopped during the
         * analysis"): neos-2974461-ibar (LP), its second attempt with 34 s left built a pattern of 343 million entries for 52 s,
         * and the run with -timelimit 120 ended at 140 s */
        if (!S->est && (i & 4095) == 4095 && ne_expired()) { for (int r = i + 1; r <= m; r++) S->Mp[r] = (int)w; S->Mi = Mi; free(mark); return 1; }
    }
    S->Mp[m] = (int)w; S->Mi = Mi;
    free(mark);
    /* (a cost estimate against a budget: the factor has at least the w entries of the pattern, so by Cauchy-Schwarz
     * its factorization costs at least w^2 / m flops; above the budget the ordering is not made) */
    S->est_full = w == (long)m * (m + 1) / 2;
    if (S->est && S->est_budget > 0 && (double)w * (double)w / m > S->est_budget) { S->est_stop = 1; S->est_lb = (double)w * (double)w / m; S->est_w = w; S->est_pat = 1; return 0; }
    /* (28 October 2026, the night) stopped meanwhile: no adjacency, no ordering (neos-5106984-jizera, LP, above) */
    if (S->est && ne_expired()) { S->est_stop = 1; S->est_lb = 1e300; S->est_w = (long)1 << 62; return 0; }
    int *deg = xz(sizeof(int) * (m + 1)), **nbr = xm(sizeof(int *) * (m + 1));
    for (int i = 0; i < m; i++) for (int e = S->Mp[i] + 1; e < S->Mp[i + 1]; e++) { deg[i]++; deg[Mi[e]]++; }
    int *pool = xm(sizeof(int) * (2 * (w - m) + 1));
    { long o = 0; for (int i = 0; i < m; i++) { nbr[i] = pool + o; o += deg[i]; deg[i] = 0; } }
    for (int i = 0; i < m; i++) for (int e = S->Mp[i] + 1; e < S->Mp[i + 1]; e++) { const int k = Mi[e]; nbr[i][deg[i]++] = k; nbr[k][deg[k]++] = i; }
    if (getenv("BRISK_LPDEGDBG")) { int mx = 0; long c[6] = {0,0,0,0,0,0}; const int th[6] = {30, 100, 300, 1000, 3000, 10000}; for (int i = 0; i < m; i++) { if (deg[i] > mx) mx = deg[i]; for (int t = 0; t < 6; t++) if (deg[i] > th[t]) c[t]++; }
        fprintf(stderr, "     [degrees of the pattern: %d rows, largest %d; above 30: %ld, 100: %ld, 300: %ld, 1000: %ld, 3000: %ld, 10000: %ld]\n", m, mx, c[0], c[1], c[2], c[3], c[4], c[5]); }
    /* (23 October 2026) an estimate: AMD's own counts of the factor's entries and flops in its order (schol_amd_estimate),
     * without the symbolic factorization, the supernodes and the pattern's offsets, which the estimate does not use; no
     * global setting is touched, so the dense-column choice runs its candidates' estimates on the threads. Before, each
     * estimate ran the analysis of a factorization: the candidates took 11.6 s of physiciansched3-3 (LP), 2.1 s of rail01,
     * 1.1 s of sing44, whose interior-point method takes 1.3 s */
    {
        double efl = 0, enz = 0;
        /* (25 October 2026) AMD stops once its count passes the cap (the budget, or the dense-column choice's shared cap):
         * the count so far is then a lower bound, as the budget's other exits give one */
        volatile double capb = S->est_budget > 0 ? S->est_budget : 0;
        const volatile double *cap = S->est_cap ? S->est_cap : S->est_budget > 0 ? &capb : NULL;
#ifdef HAVE_AMD
        brisk_amd_deadline = ne_dl; brisk_amd_stop = ne_stopf;
#endif
        const double tdbg0 = lp_time();
        const int est_st = S->est && !S->est_nd ? schol_amd_estimate_cap(m, deg, nbr, cap, &efl, &enz) : 1;
#ifdef HAVE_AMD
        brisk_amd_deadline = 0; brisk_amd_stop = NULL;
#endif
        if (getenv("BRISK_LPDBG")) printf("     [ne_setup %d: the pattern %ld entries; AMD's count %.3fs, status %d]\n", m, w, lp_time() - tdbg0, est_st);
        if (est_st != 1) {
            free(deg); free(nbr); free(pool);
            /* (26 October 2026) stopped by the clock or the stop flag (3): its count is no lower bound worth using (an
             * estimate stopped early counts few flops and was chosen: opm2-z12-s8's primal form at 7.85e8 against the
             * dual's 7.85e10, whose real analysis then took 147 s); the form or choice costs "too much" */
            S->est_stop = est_st != 0;
            S->est_lb = est_st == 3 ? 1e300 : efl; S->est_w = est_st == 3 ? (long)1 << 62 : (long)enz;
            return 0;
        }
    }
    if (getenv("BRISK_LPDUMP")) {          /* (experiments: the pattern of the normal equations, one row "i: neighbours") */
        FILE *fd = fopen(getenv("BRISK_LPDUMP"), "w");
        if (fd) { fprintf(fd, "%d\n", m); for (int i = 0; i < m; i++) { for (int e = 0; e < deg[i]; e++) fprintf(fd, "%d ", nbr[i][e]); fprintf(fd, "\n"); } fclose(fd); }
    }
    /* (an estimate under a budget: AMD alone, without the own orderings that follow when it stops at the budget, whose work
     * grows with the flops up to the same budget: neos-1122047's primal form, 1.9 s of its 3.3 s, 22 October 2026) */
    const int om = schol_set_amd(getenv("BRISK_LPAMD") ? atoi(getenv("BRISK_LPAMD")) : S->est && S->est_budget > 0 ? 3 : 2);
    /* 18 October 2026 (LP/SOCP): no nested dissection on a pattern with more than a tenth of its entries: a separator
     * of a graph that dense is most of it, and the bisection's matching and refinement cost O(edges) a level (L1
     * regression with its free columns joined: 35 s in the bisection for a factor that AMD orders at once) */
    const int dense_pat = (double)(w - m) > 0.05 * (double)m * (m - 1.0);
    schol_set_nd((S->est && !S->est_nd) || dense_pat ? 0 : S->est && g_price_metis ? 3 : 2);        /* (2, 25 November 2026: METIS's dissection tried before nd.c's, sparsechol.c) */
    const double oa = schol_set_amalg(0.3);      /* 5.7: relaxed supernodes (30 % explicit zeros at most, 64 columns) */
    const int osib = schol_set_amalg_siblings(1);   /* (21 October 2026: and siblings with the same pattern) */
    /* (3 December 2026) and wide parts up to 1,024 columns when the merged panel has at most 2 % explicit zeros: the top
     * of the tree is often a chain of nodes that form a dense block up to a few zeros, and every source below paid a
     * product and a scatter for each of them (rmine15: the factorizations 19.6 -> 16.3 s; sparsechol.c,
     * schol_set_amalg_wide_width). BRISK_AMALGWW=0: off */
    schol_set_amalg_wide_width(1024, 0.02);
    /* (22 October 2026, the night) an estimate against a budget: the analysis stops once the factorization's flops pass
     * it (the estimate is then "above the budget", as from the pattern above). sorrell3 folded: its dense-column choice
     * priced the factor with 271 columns of 50 to 2,700 entries in it, a sparse pattern whose factor is nearly full, to
     * find 2.65e12 flops against the other choice's 4.3e9: 13 s of its 14 s, the solve 0.03 s */
    if (S->est && S->est_budget > 0) schol_set_flopcap(S->est_budget);
    /* (28 October 2026) the stop flag to the dissection (nd.c): stopped, it gives way to AMD's order at once (satellites2-25,
     * LP: the dual simplex method beside it had won after 2.1 s, and this analysis ran on for 11 s) */
    /* (31 October 2026) and the deadline, to the dissection and to the symbolic analysis (sparsechol.c), which writes every
     * row index of the factor: multicommodity scale 4 (LP) spent 9 s in this call with a time limit of 2.6 s, degenerate_cover
     * scale 4 (LP) 5.7 s. Both clocks are CLOCK_MONOTONIC, as lp_time */
    extern void nd_set_stop(const volatile int *f); extern void nd_set_stop_deadline(double t);
    nd_set_stop(ne_stopf); nd_set_stop_deadline(ne_dl); schol_set_analysis_stop(ne_stopf, ne_dl);
    const double tsu1 = lp_time();
    S->bord = 0;
    int *mperm_ = NULL;
#ifdef HAVE_METIS
    /* (a test, 25 November 2026; BRISK_LPMETISCNT=1) METIS's order of every pattern of 1,000 rows or more counted and printed, not used
     * (the scan bench/lp_fable/chk/order_scan.sh). bdry2 (LP): Gurobi's factor has 1.1e7
     * entries and 3.1e9 operations against 2.5e7 and 1.2e10 here on normal equations of the same size */
    if ((!S->est || S->est_nd) && m >= 1000 && getenv("BRISK_LPMETISCNT")) {
        extern int METIS_NodeND(int *nvtxs, int *xadj, int *adjncy, int *vwgt, int *options, int *perm, int *iperm);
        extern void BRISK_METIS_SetThreads(int nt);
        extern int schol_exact_counts(int m, const int *deg, int *const *nbr, const int *P, double *flops_out, double *nnz_out);
        long tot_ = 0; for (int i = 0; i < m; i++) tot_ += deg[i];
        int *xa = xm(sizeof(int) * ((size_t)m + 1)), *ad = xm(sizeof(int) * ((size_t)tot_ + 1)), *ip_ = xm(sizeof(int) * ((size_t)m + 1));
        mperm_ = xm(sizeof(int) * ((size_t)m + 1));
        long o_ = 0; xa[0] = 0;
        for (int i = 0; i < m; i++) { for (int e = 0; e < deg[i]; e++) if (nbr[i][e] != i) ad[o_++] = nbr[i][e]; xa[i + 1] = (int)o_; }
        int nv = m; const double tm_ = lp_time();
#ifdef _OPENMP
        BRISK_METIS_SetThreads(omp_get_max_threads());
#endif
        double f2 = 1e300, n2 = 0;
        const int okm = METIS_NodeND(&nv, xa, ad, NULL, NULL, mperm_, ip_) == 1 && schol_exact_counts(m, deg, nbr, mperm_, &f2, &n2) == 0;
        fprintf(stderr, "   [METIS's order of the %d rows: %.2f s, %.3g flops, %.3g entries%s]\n", m, lp_time() - tm_, f2, n2, okm ? "" : " (failed)");
        free(mperm_); mperm_ = NULL;
        free(xa); free(ad); free(ip_);
    }
#endif
    /* (25 November 2026) the columns chosen by structure: the sparse part's rows in the dissection's order (the rows left
     * out of it last), no ordering of its own: the bordered matrix is then compared in two orders made from the one
     * dissection, the border after the rows and each column at its place (below) */
    int *rperm_ = NULL;
    /* (only when every column that the dissection places after one of its rows is kept apart: with a part of them, the rows'
     * order of the dissection is made for columns that are then back in the normal equations; physiciansched3-3, LP, 2,048
     * of 4,535: 1.4e11 operations against 2.4e10 with the sparse part's own order) */
    int sepall = 0;
    if (S->dthr <= -2.0 && S->sepsz && S->nd > 0) { int k2 = 0; for (int j = 0; j < n; j++) k2 += S->sepsz[j] >= 2; sepall = k2 == S->nd; }
    if (sepall && S->seppos && (!S->est || S->est_nd) && !S->dasm && !S->noborder && S->nbw == 0 && S->nE == 0 && !mperm_) {
        const size_t N = (size_t)m + (size_t)n; int *at = xm(sizeof(int) * (N + 1)); int q = 0;
        for (size_t t = 0; t < N; t++) at[t] = -1;
        for (int i = 0; i < m; i++) if (S->seppos[i] >= 0) at[S->seppos[i]] = i;
        rperm_ = xm(sizeof(int) * ((size_t)m + 1));
        for (size_t t = 0; t < N; t++) if (at[t] >= 0) rperm_[q++] = at[t];
        for (int i = 0; i < m; i++) if (S->seppos[i] < 0) rperm_[q++] = i;
        free(at);
        schol_set_perm(rperm_);
    }
    /* (25 November 2026) the columns chosen by structure are factorized as the bordered matrix in the dissection's own
     * order (below), the form that the choice priced: the sparse part alone is then not ordered or analysed at all. Its
     * own ordering served only the other order of the bordered matrix (the border after the rows), which lost wherever
     * it was compared, and was 5.2 s of the interior-point method's 16.9 s on rail02 and about 9 s of 23.4 s on degme
     * (LPs). When the dissection's order cannot be made, the sparse part is analysed after all (below) */
    static int premix_on = -1; if (premix_on < 0) { const char *e1 = getenv("BRISK_LPSEPMIX"), *e2 = getenv("BRISK_LPBORDER"), *e3 = getenv("BRISK_LPSEPPRE"); premix_on = (e1 ? atoi(e1) : 1) && (e2 ? atoi(e2) : 2) > 0 && (e3 ? atoi(e3) : 1); }
    const int premix = premix_on && S->dthr <= -2.0 && S->seppos && S->nd > 0 && (S->nbw == 0 || !S->nomix) && !S->noborder && (!S->est || S->est_nd) && !S->dasm && !rperm_ && !mperm_;
    S->sc = premix ? NULL : schol_analyze_adj(m, deg, nbr, lp_fillcap());
    if (rperm_) { schol_set_perm(NULL); free(rperm_); }
    if (mperm_) { schol_set_perm(NULL); free(mperm_); }
    const double tsu2 = lp_time();
    {   static int lpborder = -1; if (lpborder < 0) { const char *e = getenv("BRISK_LPBORDER"); lpborder = e ? atoi(e) : 2; }
        if ((S->sc || premix) && lpborder > 0 && !S->noborder && S->nd > 0 && (!S->est || S->est_nd) && !S->dasm) {     /* (25 November 2026: and in an estimate with the factorization's ordering, ne_cost_nd, which then counts the border as it is factorized) */
            /* (the rows that only the dense columns cover, no entry of M_s: ordered after the border from the start, as the weak
             * rows after a loss, so that their pivots hold the dense columns' contribution, their only one; genus-sym-g62-2, LP:
             * 256 such rows beside 800 dense columns kept the Woodbury correction, 9.4 s of its 13 s) */
            int own_bwk = 0;
            if (S->nE > 0 && S->nbw == 0) { free(S->bwk); S->bwk = xm(sizeof(int) * (size_t)S->nE); memcpy(S->bwk, S->Erow, sizeof(int) * (size_t)S->nE); S->nbw = S->nE; own_bwk = 1; }
            /* the bordered matrix: the dense columns as nd further vertices, each adjacent to its rows, ordered after the
             * sparse part's own ordering (the Schur complement on them is then the Woodbury matrix G, computed by the
             * factorization's block updates) */
            const int nb = S->nd, mb = m + nb; const int *ip = S->sc ? schol_iperm(S->sc) : NULL; int nob = 0;
            int *bperm = xm(sizeof(int) * ((size_t)mb + 1));
            /* (the weak rows, after a loss: rows where the sparse part's diagonal is negligible against the dense columns'
             * contribution, ordered after the border, so that their pivots include that contribution) */
            {   int *ord = xm(sizeof(int) * ((size_t)m + 1)); char *wk = xz((size_t)m + 1);
                for (int t = 0; t < S->nbw; t++) wk[S->bwk[t]] = 1;
                for (int i = 0; i < m; i++) ord[ip ? ip[i] : i] = i;
                int q = 0; for (int t = 0; t < m; t++) if (!wk[ord[t]]) bperm[q++] = ord[t];
                for (int k = 0; k < nb; k++) bperm[q++] = m + k;
                for (int t = 0; t < m; t++) if (wk[ord[t]]) bperm[q++] = ord[t];
                free(ord); free(wk); }
            int *deg2 = xz(sizeof(int) * ((size_t)mb + 1)), **nbr2 = xm(sizeof(int *) * ((size_t)mb + 1));
            long tot = 0;
            for (int i = 0; i < m; i++) deg2[i] = deg[i];
            for (int k = 0; k < nb; k++) { const int j = S->dcol[k]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { deg2[S->Ai[p]]++; deg2[m + k]++; } }
            for (int i = 0; i < mb; i++) tot += deg2[i];
            int *pool2 = xm(sizeof(int) * ((size_t)tot + 1));
            { long o = 0; for (int i = 0; i < mb; i++) { nbr2[i] = pool2 + o; o += deg2[i]; } }
            for (int i = 0; i < m; i++) { memcpy(nbr2[i], nbr[i], sizeof(int) * (size_t)deg[i]); deg2[i] = deg[i]; }
            for (int k = 0; k < nb; k++) deg2[m + k] = 0;
            for (int k = 0; k < nb; k++) { const int j = S->dcol[k]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { const int i = S->Ai[p]; nbr2[i][deg2[i]++] = m + k; nbr2[m + k][deg2[m + k]++] = i; } }
            const double fl0 = S->sc ? schol_flops(S->sc) : 0.0;
            const double tb0 = lp_time();
            signed char *sg = xm((size_t)mb + 1); for (int i = 0; i < mb; i++) sg[i] = i < m ? 1 : -1;
            /* (25 November 2026) the columns chosen by structure: the bordered matrix in the dissection's own order, each
             * column at its place among the rows (a quasi-definite matrix has its factorization in any symmetric order;
             * the analysis keeps rows and columns in separate supernodes), when its exact counts (the factorization and
             * ten solves) are below 0.95 of those with the border after the rows; the rows left out of the dissection last */
            int mixed = 0; int *bperm2 = NULL;
            static int sepmix = -1; if (sepmix < 0) { const char *e_ = getenv("BRISK_LPSEPMIX"); sepmix = e_ ? atoi(e_) : 1; }     /* (a test: 0, the border always after the rows) */
            S->mixed = 0;
            if (sepmix && S->dthr <= -2.0 && S->seppos && (S->nbw == 0 || !S->nomix)) {
                extern int schol_exact_counts(int m, const int *deg, int *const *nbr, const int *P, double *flops_out, double *nnz_out);
                const size_t N = (size_t)m + (size_t)n; int *at = xm(sizeof(int) * (N + 1)); int q = 0;
                for (size_t t = 0; t < N; t++) at[t] = -1;
                for (int i = 0; i < m; i++) if (S->seppos[i] >= 0) at[S->seppos[i]] = i;
                for (int k = 0; k < nb; k++) at[S->seppos[m + S->dcol[k]]] = m + k;
                bperm2 = xm(sizeof(int) * ((size_t)mb + 1));
                /* (the rows whose pivot was lost before the columns that support them, S->bwk: each right after the last of
                 * the kept columns it has an entry in; one that already follows them all, to the end) */
                int *hd = NULL, *nx = NULL; char *mv = xz((size_t)m + 1);
                if (S->nbw > 0) {
                    int *aft = xm(sizeof(int) * ((size_t)m + 1)); hd = xm(sizeof(int) * (N + 1)); nx = xm(sizeof(int) * ((size_t)m + 1));
                    for (int i = 0; i < m; i++) aft[i] = -1;
                    for (size_t t = 0; t < N; t++) hd[t] = -1;
                    for (int t = 0; t < S->nbw; t++) mv[S->bwk[t]] = 1;
                    for (int k = 0; k < nb; k++) { const int j = S->dcol[k], pj = S->seppos[m + j]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { const int i = S->Ai[p]; if (mv[i] && pj > aft[i]) aft[i] = pj; } }
                    for (int i = 0; i < m; i++) if (mv[i]) { if (aft[i] > S->seppos[i]) { nx[i] = hd[aft[i]]; hd[aft[i]] = i; mv[i] = 2; } }
                    free(aft);
                }
                /* (a row with no entry in the sparse columns has its pivot from the columns kept apart alone: after them) */
                for (size_t t = 0; t < N; t++) {
                    if (at[t] >= 0 && (at[t] >= m || (!mv[at[t]] && S->Rp[at[t] + 1] > S->Rp[at[t]]))) bperm2[q++] = at[t];
                    if (hd) for (int i = hd[t]; i >= 0; i = nx[i]) bperm2[q++] = i;
                }
                for (int i = 0; i < m; i++) if (!mv[i] && S->seppos[i] < 0 && S->Rp[i + 1] > S->Rp[i]) bperm2[q++] = i;
                for (int i = 0; i < m; i++) if (!mv[i] && S->Rp[i + 1] == S->Rp[i]) bperm2[q++] = i;
                for (int i = 0; i < m; i++) if (mv[i] == 1) bperm2[q++] = i;
                free(at); free(hd); free(nx); free(mv);
                double f1 = 1e300, n1 = 0, f2 = 1e300, n2 = 0;
                extern int schol_group_signs(int m, const int *deg, int *const *nbr, int *P, const signed char *sg, double *flops_out, double *nnz_out);
                /* (rows and columns of a supernode of the factor grouped, rows first: the analysis keeps them in separate supernodes) */
                if (q == mb && (!S->sc || schol_exact_counts(mb, deg2, nbr2, bperm, &f1, &n1) == 0) && schol_group_signs(mb, deg2, nbr2, bperm2, sg, &f2, &n2) == 0)
                    mixed = !S->sc || f2 + 40.0 * n2 < 0.95 * (f1 + 40.0 * n1);
                if (getenv("BRISK_LPDBG")) fprintf(stderr, "   [bordered, %d columns: the border after the rows %.3g flops, %.3g entries; in the dissection's order %.3g flops, %.3g entries%s]\n", nb, f1, n1, f2, n2, mixed ? " (taken)" : "");
            }
            S->mixed = mixed;
            if (!mixed && !S->sc) {          /* (the dissection's order could not be made: the sparse part with its own ordering, and the border after it) */
                S->sc = schol_analyze_adj(m, deg, nbr, lp_fillcap());
                if (S->sc) {
                    const int *ip2 = schol_iperm(S->sc); int *ord = xm(sizeof(int) * ((size_t)m + 1)); char *wk = xz((size_t)m + 1);
                    for (int t = 0; t < S->nbw; t++) wk[S->bwk[t]] = 1;
                    for (int i = 0; i < m; i++) ord[ip2[i]] = i;
                    int q2 = 0; for (int t = 0; t < m; t++) if (!wk[ord[t]]) bperm[q2++] = ord[t];
                    for (int k = 0; k < nb; k++) bperm[q2++] = m + k;
                    for (int t = 0; t < m; t++) if (wk[ord[t]]) bperm[q2++] = ord[t];
                    free(ord); free(wk);
                } else nob = 1;
            }
            /* (BRISK_LPSEPMIXSN=1, a test of 25 November 2026) the supernodes may hold rows and kept columns together (the
             * kernel for nodes of both signs, schol_set_lpmix): with one sign a node, the kept columns among the rows cut the
             * supernodes short (physiciansched3-3, LP: 56,998 nodes for 72,525 rows and columns) */
            static int mixsn = -1; if (mixsn < 0) { const char *e_ = getenv("BRISK_LPSEPMIXSN"); mixsn = e_ ? atoi(e_) : 2; }
            if (mixed) { extern void schol_set_snsign(const signed char *sg); extern void schol_set_snmix(const signed char *sg); if (!mixsn) schol_set_snsign(sg); else if (mixsn >= 2) schol_set_snmix(sg); schol_set_perm(bperm2); }
            else { schol_set_perm(bperm); { extern void schol_set_snbreak(int, int); schol_set_snbreak(m - S->nbw, S->nbw > 0 ? m - S->nbw + nb : -1); } }
            SChol *B = nob ? NULL : schol_analyze_adj(mb, deg2, nbr2, lp_fillcap());
            schol_set_perm(NULL); { extern void schol_set_snbreak(int, int); schol_set_snbreak(-1, -1); extern void schol_set_snsign(const signed char *sg); schol_set_snsign(NULL); extern void schol_set_snmix(const signed char *sg); schol_set_snmix(NULL); }
            free(bperm2);
            if (B) {
                schol_set_signs(B, sg);
                if (mixed && mixsn) { extern void schol_set_lpmix(SChol *S, int on); schol_set_lpmix(B, 1); }
                if (getenv("BRISK_LPDBG")) fprintf(stderr, "   [bordered: %d dense columns as rows; factor flops %.3g (the sparse part alone %.3g), entries %.3g, %d supernodes; analysis %.2fs]\n", nb, schol_flops(B), fl0, (double)schol_nnz(B), schol_nsuper(B), lp_time() - tb0);
                schol_free(S->sc); S->sc = B; S->bord = nb;
                if (S->nE > 0) { free(S->Erow); free(S->Edel); S->Erow = NULL; S->Edel = NULL; S->nE = 0; }
            } else if (own_bwk) { free(S->bwk); S->bwk = NULL; S->nbw = 0; }
            free(sg);
            free(bperm); free(deg2); free(nbr2); free(pool2);
        }
    }
    nd_set_stop(NULL); nd_set_stop_deadline(0); schol_set_analysis_stop(NULL, 0);
    if (S->est && S->est_budget > 0) schol_set_flopcap(0);
    schol_set_amalg(oa); schol_set_amalg_siblings(osib); schol_set_amalg_wide_width(0, 0.0);
    schol_set_nd(0);
    schol_set_amd(om);
    free(deg); free(nbr); free(pool);
    if (!S->sc) return 1;
    if (S->est) return 0;
    const double tsu3 = lp_time();
    S->Mo = xm(sizeof(size_t) * (w + 1));
    for (int i = 0; i < m; i++) for (int e = S->Mp[i]; e < S->Mp[i + 1]; e++) {
        S->Mo[e] = schol_offset(S->sc, (size_t)Mi[e], (size_t)i);
        if (S->Mo[e] == (size_t)-1) return 1;
    }
    free(S->Bo); S->Bo = NULL; free(S->bw); S->bw = NULL;
    if (S->bord) {
        size_t nb = 0; for (int k = 0; k < S->bord; k++) nb += (size_t)(S->Ap[S->dcol[k] + 1] - S->Ap[S->dcol[k]]) + 1;
        S->Bo = xm(sizeof(size_t) * (nb + 1)); S->bw = xm(sizeof(double) * (2 * ((size_t)m + S->bord) + 2));
        size_t q = 0;
        for (int k = 0; k < S->bord; k++) { const int j = S->dcol[k];
            for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { S->Bo[q] = schol_offset(S->sc, (size_t)(m + k), (size_t)S->Ai[p]); if (S->Bo[q++] == (size_t)-1) return 1; }
            S->Bo[q] = schol_offset(S->sc, (size_t)(m + k), (size_t)(m + k)); if (S->Bo[q++] == (size_t)-1) return 1; }
    }
    if (getenv("BRISK_LPDBG")) fprintf(stderr, "   [setup: pattern and adjacency %.3fs, analysis %.3fs, border %.3fs, offsets %.3fs]\n", tsu1 - tsu0, tsu2 - tsu1, tsu3 - tsu2, lp_time() - tsu3);
    if (S->nd && !S->bord) { const size_t nt = (size_t)S->nd + S->nE;
        S->G = xm(sizeof(double) * nt * nt); S->gw = xm(sizeof(double) * (nt + 1));
        S->Wp = xm(sizeof(int) * (nt + 1)); S->Wcap = (int)(4 * nt + 1024); S->Wi = xm(sizeof(int) * (size_t)S->Wcap); S->Wx = xm(sizeof(double) * (size_t)S->Wcap);
        S->xw = xz(sizeof(double) * ((size_t)m + 1)); S->wmark = xz((size_t)schol_nsuper(S->sc) + 1); S->wsn = xm(sizeof(int) * ((size_t)schol_nsuper(S->sc) + 1));
        if (S->nE) { S->Gpiv = xm(sizeof(int) * (nt + 1)); S->lGwork = (int)(64 * nt + 64); S->Gwork = xm(sizeof(double) * (size_t)S->lGwork); S->Glam = xm(sizeof(double) * (2 * nt + 1)); }
        S->ntcap = S->nE ? (int)nt : 0; S->Ecap = S->nE; }
    if (S->dasm && !S->est) {
        S->scol = xm(sizeof(int) * (S->nsc + 1));
        int k = 0; for (int j = 0; j < n; j++) if (!S->isd[j]) S->scol[k++] = j;
        S->wdc = (int)fmin((double)S->nsc, fmax(1.0, (double)(64 << 20) / (8.0 * m)));
        S->Md = xm(sizeof(double) * (size_t)m * m); S->Wd = xm(sizeof(double) * (size_t)m * S->wdc);
    }
    return 0;
}

static void kkt_solve(LpS *S, const double *g, const double *rb, double *dx, double *dy, double rtol, int maxcg);
/* the direction for the right-hand sides (rb, ru, rc, rxz, rsw):
 *   A dx = rb, dx + ds = ru, A'dy + dz - dw = rc, z dx + x dz = rxz, w ds + s dw = rsw */
static void direction(LpS *S, const double *x, const double *s, const double *z, const double *w,
                      const double *rb, const double *ru, const double *rc, const double *rxz, const double *rsw,
                      double *dx, double *dy, double *dz, double *ds, double *dw, double *g, double rtol, int maxcg) {
    const int n = S->n;
    /* g = rc - rxz / x + (rsw - w ru) / s;  dx = Theta (A'dy - g);  A Theta A' dy = rb + A Theta g */
    LPV_FOR for (int j = 0; j < n; j++) {
        double v = rc[j];
        if (!S->fr[j]) v -= rxz[j] / x[j];
        if (S->bd[j]) v += (rsw[j] - w[j] * ru[j]) / s[j];
        g[j] = v;
    }
    kkt_solve(S, g, rb, dx, dy, rtol, maxcg);
    LPV_FOR for (int j = 0; j < n; j++) {
        dz[j] = S->fr[j] ? 0.0 : (rxz[j] - z[j] * dx[j]) / x[j];
        if (S->bd[j]) { ds[j] = ru[j] - dx[j]; dw[j] = (rsw[j] - w[j] * ds[j]) / s[j]; } else { ds[j] = 0; dw[j] = 0; }
    }
}
/* dx = Theta (A'dy - g), A dx = rb, by the normal equations */
/* (4 November 2026) the step with the free columns (and the long columns) as unknowns t of the factored matrix.
 * The system solved, with dx_s = Theta_s (A_s'dy - g_s) for the other columns and dx_b = t:
 *     [A_s Theta_s A_s' (+ delta I)  A_f  A_d      ] [dy ]   [rb + A_s Theta_s g_s]
 *     [A_f'                          0    0        ] [t_f] = [g_f                ]
 *     [A_d'                          0    -Theta_d^-1] [t_d]   [g_d                ]
 * the free columns' equations exact (no proximal term). It is factored in the equivalent form where gamma A_f times the second
 * block row is added to the first (an augmented Lagrangian: the rows get gamma A_f A_f', gamma the free columns' weight of the
 * normal equations, so that no row pivot vanishes where only free columns cover a row), with -rho on the free columns' diagonal
 * in the factor only; iterative refinement on the residuals of the system above removes rho */
/* the operator of the system solved: v = [vy; vt] -> [A_s Theta A_s' vy + A_b vt (+ delta vy); A_b' vy - D vt] */
static void qd_op(LpS *S, const double *v, double *out) {
    const int m = S->m, n = S->n, nb = S->bord, ex = S->qdloop;
    At_mul(S, v, S->wn);
    for (int k = 0; k < nb; k++) { const int j = S->dcol[k];
        if (!S->isd[j] && !ex) { out[m + k] = -1e30 * v[m + k]; continue; }
        const double tg = j < S->nfree && ex ? S->qtgt : 1.0 / S->theta[j];
        out[m + k] = S->wn[j] - tg * v[m + k]; }
    LPV_FOR for (int j = 0; j < n; j++) S->wn[j] = S->isd[j] ? 0.0 : S->theta[j] * S->wn[j];
    for (int k = 0; k < nb; k++) { const int j = S->dcol[k]; if (S->isd[j] || ex) S->wn[j] += v[m + k]; }
    A_mul(S, S->wn, out);
    if (S->pdreg > 0) for (int i = 0; i < m; i++) out[i] += (S->pdd + (S->dregop ? S->dreg[i] : 0.0)) * v[i];
}
/* (4 November 2026) the step with the free columns (and the long columns) as unknowns t of the factored matrix.
 * The system solved, with dx_s = Theta_s (A_s'dy - g_s) for the other columns and dx_b = t:
 *     [A_s Theta_s A_s' (+ delta I)  A_f  A_d        ] [dy ]   [rb + A_s Theta_s g_s]
 *     [A_f'                          0    0          ] [t_f] = [g_f                ]
 *     [A_d'                          0    -Theta_d^-1] [t_d]   [g_d                ]
 * the free columns' equations exact (no proximal term; rho on their diagonal in the factor only). Solved by the factor and
 * iterative refinement, then, when the refinement stops short, by GMRES with the factor as the preconditioner (the system is
 * indefinite: the conjugate gradients of the normal equations do not apply), to A dx = rb within 1e-3 of rb and the free
 * columns' equations within 1e-3 of their right-hand side, as the normal equations' solves. BRISK_LPFREEQDREF=k: at most k
 * steps (30) */
/* the residual of the bordered system, r = rhs - K sol (5 November 2026, tried and dropped: computing it in
 * long double, in the form r_y = rb - A dx, dx_j = Theta_j (a_j'dy - g_j), left the rows' residual of cdma's (LP) solves where
 * it was near the end: that floor is the factor's accuracy, not the residual's rounding) */
static void qd_res(LpS *S, const double *rhs, const double *sol, double *r) {
    const int mb = S->m + S->bord;
    qd_op(S, sol, r); for (int i = 0; i < mb; i++) r[i] = rhs[i] - r[i];
}
static void kkt_solve_qd(LpS *S, const double *g, const double *rb, double *dx, double *dy, double rtol) {
    const int m = S->m, n = S->n, nb = S->bord, mb = m + nb;
    const double t0 = lp_time();
    static int kmax = -1; if (kmax < 0) { const char *e_ = getenv("BRISK_LPFREEQDREF"); kmax = e_ ? atoi(e_) : 30; }
    if (kmax < 2) kmax = 2;
    if (!S->qv) S->qv = xm(sizeof(double) * ((size_t)(kmax + 4) * (size_t)(mb + 1) + (size_t)(kmax + 2) * (kmax + 2) + 4 * (size_t)kmax + 16));
    double *sol = S->bw, *wk = S->bw + mb + 1;
    double *rhs = S->qv, *r = rhs + (mb + 1), *z = r + (mb + 1), *V = z + (mb + 1);
    double *H = V + (size_t)(kmax + 1) * (mb + 1), *cs = H + (size_t)(kmax + 2) * (kmax + 2), *sn = cs + kmax + 1, *e = sn + kmax + 1, *yk = e + kmax + 2;
    /* the right-hand side */
    LPV_FOR for (int j = 0; j < n; j++) S->wn[j] = S->isd[j] ? 0.0 : S->theta[j] * g[j];
    A_mul(S, S->wn, rhs);
    for (int i = 0; i < m; i++) rhs[i] += rb[i];
    for (int k = 0; k < nb; k++) { const int j = S->dcol[k]; rhs[m + k] = !S->isd[j] && !S->qdloop ? 0.0 : g[j]; }
    const double nrb = nrminf(m, rb), ngb = nrminf(nb, rhs + m), nrhs = fmax(nrminf(mb, rhs), 1e-300);
    memcpy(sol, rhs, sizeof(double) * (size_t)mb);
    schol_solve(S->sc, sol, wk); S->nsolve++; S->nprec++;
    /* (iterative refinement with the factor, at most kmax passes while the residual halves, to A dx = rb within 1e-3 of rb and
     * the free columns' equations within 1e-3 of their right-hand side; then GMRES with the factor as the preconditioner) */
    qd_res(S, rhs, sol, r);
    /* (GMRES only when the whole residual is above 1e-3 of the whole right-hand side; scaling the free columns' rows so that
     * one target holds each part apart was tried: cdma (LP) then ended with a row violation of 3e-5 on the problem as read) */
    /* (and not below the normal equations' own tolerance for their conjugate gradients, rtol relative to the whole right-hand
     * side: the corrector's directions, rb = 0, ran GMRES to its step limit for a target of 1e-13) */
    const double tol2 = fmax(1e-3 * sqrt(nrb * nrb + ngb * ngb), 1e-13);
    double beta = sqrt(dot(mb, r, r));
    int kk = 0, rcur = 1;       /* (rcur: r is the residual of sol; the product for it is not made again at the end, a third of a solve's time on degme, LP) */
    double rq = 0;
    const double qfloor = lp_reffl();
    /* (2 December 2026) the row block's target not below a tenth of the iteration's primal residual (S->res_inf, the rule of
     * the normal equations' solves; the centrality correctors, rb = 0, had the floor as their target) */
#define QD_RQ(r_) (fmax(nrminf(m, r_) / fmax(fmax(1e-3 * nrb, S->res_inf), qfloor), nrminf(nb, (r_) + m) / fmax(1e-3 * ngb, qfloor)))
    {
        rq = QD_RQ(r);
        for (kk = 0; kk < kmax && rq > 1.0 && isfinite(rq); kk++) {
            memcpy(z, r, sizeof(double) * (size_t)mb); schol_solve(S->sc, z, wk); S->nprec++;
            double *trial = V; for (int i = 0; i < mb; i++) trial[i] = sol[i] + z[i];
            double *r2 = V + (mb + 1); qd_res(S, rhs, trial, r2);
            const double rq2 = QD_RQ(r2);
            if (!(rq2 < 0.5 * rq)) break;
            memcpy(sol, trial, sizeof(double) * (size_t)mb); memcpy(r, r2, sizeof(double) * (size_t)mb); rq = rq2;
        }
        beta = sqrt(dot(mb, r, r));
    }
    /* (GMRES from the refined point when the refinement stopped short) */
    double tolg = tol2;
    if (rq > 1.0 && beta > tolg && isfinite(beta)) {
        kk = 0;
        if (S->bord) {      /* (the refinement with the factor alone stopped short: each row's share of what it left, for the rule that orders the rows whose pivot was lost after the columns that support them) */
            const double sc_ = nrminf(m, r);
            if (!S->qdres) S->qdres = xz(sizeof(double) * ((size_t)m + 1));
            if (sc_ > 0) for (int i = 0; i < m; i++) S->qdres[i] = fmax(S->qdres[i], fabs(r[i]) / sc_);
            S->qdgm = 1;
        }
        for (int i = 0; i < mb; i++) V[i] = r[i] / beta;
        for (int i = 0; i < kmax + 2; i++) e[i] = 0;
        e[0] = beta;
        for (kk = 0; kk < kmax; kk++) {
            double *vk = V + (size_t)kk * (mb + 1), *w = V + (size_t)(kk + 1) * (mb + 1);
            memcpy(z, vk, sizeof(double) * (size_t)mb);
            schol_solve(S->sc, z, wk); S->nprec++; S->ncg++;
            qd_op(S, z, w);
            for (int q = 0; q <= kk; q++) { const double *vq = V + (size_t)q * (mb + 1); const double h = dot(mb, w, vq); H[q + (size_t)kk * (kmax + 2)] = h; for (int i = 0; i < mb; i++) w[i] -= h * vq[i]; }
            const double hn = sqrt(dot(mb, w, w)); H[kk + 1 + (size_t)kk * (kmax + 2)] = hn;
            if (hn > 0) for (int i = 0; i < mb; i++) w[i] /= hn;
            for (int q = 0; q < kk; q++) { double *hc = H + (size_t)kk * (kmax + 2); const double a = hc[q], b = hc[q + 1]; hc[q] = cs[q] * a + sn[q] * b; hc[q + 1] = -sn[q] * a + cs[q] * b; }
            { double *hc = H + (size_t)kk * (kmax + 2); const double a = hc[kk], b = hc[kk + 1], rr = hypot(a, b);
              cs[kk] = rr > 0 ? a / rr : 1.0; sn[kk] = rr > 0 ? b / rr : 0.0; hc[kk] = rr; hc[kk + 1] = 0;
              e[kk + 1] = -sn[kk] * e[kk]; e[kk] = cs[kk] * e[kk]; }
            if (!(fabs(e[kk + 1]) > tolg) || !(hn > 0)) { kk++; break; }
        }
        /* y from the triangle, x += M^-1 V y */
        for (int q = kk - 1; q >= 0; q--) { double t = e[q]; for (int c = q + 1; c < kk; c++) t -= H[q + (size_t)c * (kmax + 2)] * yk[c]; yk[q] = H[q + (size_t)q * (kmax + 2)] != 0 ? t / H[q + (size_t)q * (kmax + 2)] : 0.0; }
        memset(z, 0, sizeof(double) * (size_t)mb);
        for (int q = 0; q < kk; q++) { const double *vq = V + (size_t)q * (mb + 1); for (int i = 0; i < mb; i++) z[i] += yk[q] * vq[i]; }
        schol_solve(S->sc, z, wk); S->nprec++;
        int ok = 1; for (int i = 0; i < mb; i++) if (!isfinite(z[i])) { ok = 0; break; }
        rcur = 0;
        if (ok) { rcur = 1;
            /* (25 November 2026) kept only when the residual is not larger than before it: with a factor that has lost
             * rows (pivots replaced before the border) the 30 steps left a residual of 1.0 for a right-hand side of
             * 1.5e-7 (degme, LP, the corrector's solves near the end) */
            for (int i = 0; i < mb; i++) sol[i] += z[i];
            qd_res(S, rhs, sol, r);
            if (!(sqrt(dot(mb, r, r)) <= beta)) { for (int i = 0; i < mb; i++) sol[i] -= z[i]; rcur = 0; }
        }
    }
    /* dx, and the residuals for the record */
    memcpy(dy, sol, sizeof(double) * (size_t)m);
    At_mul(S, dy, S->wn);
    LPV_FOR for (int j = 0; j < n; j++) dx[j] = S->isd[j] ? 0.0 : S->theta[j] * (S->wn[j] - g[j]);
    for (int k = 0; k < nb; k++) { const int j = S->dcol[k]; if (S->isd[j] || S->qdloop) dx[j] = sol[m + k]; }
    if (!rcur) qd_res(S, rhs, sol, r);
    S->worst = fmax(S->worst, nrminf(mb, r) / nrhs); S->nref += kk;
    { const double rr_ = nrminf(m, r); if (rr_ > S->worstrow) S->worstrow = rr_; }
    /* (5 November 2026) the largest of the iteration's solves, as the normal equations' solves keep it (it was the last one's:
     * a centrality corrector's small residual hid a failed predictor from the rescues that read it) */
#undef QD_RQ
    S->t_solve += lp_time() - t0;
}
static void kkt_solve(LpS *S, const double *g, const double *rb, double *dx, double *dy, double rtol, int maxcg) {
    /* (7 November 2026) the dense columns as border rows of the factored matrix
     * (BRISK_LPBORDER): the step from the bordered system itself, as for the free columns (kkt_solve_qd): the dense
     * columns' dx are its unknowns t = Theta_d (A_d'dy - g_d), and the refinement reads its residual. Through the normal
     * equations, dx_d = Theta_d (A_d'dy - g_d) is recomputed from dy, which multiplies the error of A_d'dy by Theta_d (up to
     * 1e10 and more near the end), and the residual of A Theta A' dy = r that the conjugate gradients and the rules for a
     * loss of the dense columns read is inflated the same way, while the bordered system's own residual stays at 1e-10.
     * rmine13 (LP, its dual form: 23,892 rows, 26 dense columns): the normal equations' residual grew from 1e-12 at
     * iteration 24 to 10 at iteration 36 (a sparse row's pivot cancelled to 8e-13 of its diagonal, a component of the
     * precedence rows that only the dense capacity columns hold); the method stopped near the optimum, a join of the dense
     * columns was estimated for 4.5 s and refused, the crossover took 4 s (163,430 pushes, 1,186 simplex iterations), 26.2 s
     * in all at two threads; with the bordered system's step it ends optimal after 38 iterations (Gurobi's barrier 39),
     * 172 solves instead of 516, no crossover, 14.0 s. Q083_energy_a0 and Q094_energy_a0 (LPs, 242 dense columns): the same
     * iterations, 636 -> 260 and 564 -> 289 solves */
    if (S->bord && !S->jac) { kkt_solve_qd(S, g, rb, dx, dy, rtol); return; }
    const int m = S->m, n = S->n;
    LPV_FOR for (int j = 0; j < n; j++) dx[j] = S->theta[j] * g[j];
    A_mul(S, dx, S->w1);
    for (int i = 0; i < m; i++) S->w1[i] += rb[i];
    /* the factor's solve; its residual is rb - A dx (the same vector as rhs - A Theta A'dy, and
     * dx is needed anyway: one product with A instead of two more with A and A') */
    int have_res = 0;
    {
        const double t0 = lp_time();
        const double nr = sqrt(dot(m, S->w1, S->w1));
        S->nsolve++;
        if (nr == 0) memset(dy, 0, sizeof(double) * (size_t)m); else ne_prec(S, S->w1, dy);
        At_mul(S, dy, dx);
        LPV_FOR for (int j = 0; j < n; j++) dx[j] = S->theta[j] * (dx[j] - g[j]);
        A_mul(S, dx, S->pr);
        for (int i = 0; i < m; i++) S->pr[i] = rb[i] - S->pr[i];
        if (S->pdreg > 0) for (int i = 0; i < m; i++) S->pr[i] -= (S->pdd + (S->dregop ? S->dreg[i] : 0.0)) * dy[i];
        const double rn = sqrt(dot(m, S->pr, S->pr));
        have_res = 1;
        if (nr > 0 && rn > rtol * nr && maxcg > 0 && !(S->jac_atol > 0 && rn <= S->jac_atol)) {
            ne_cg(S, dy, nr, rn, rtol, maxcg);
            At_mul(S, dy, dx);
            LPV_FOR for (int j = 0; j < n; j++) dx[j] = S->theta[j] * (dx[j] - g[j]);
            have_res = 0;
        }
        S->t_solve += lp_time() - t0;
    }
    /* A dx = rb to the accuracy the step needs (the right-hand side rb + A Theta g loses it by
     * cancellation when Theta spreads): correct dy on the residual */
    { const double nrb = nrminf(m, rb);
      for (int pass = 0; pass < 3; pass++) {
          if (have_res) { memcpy(S->w1, S->pr, sizeof(double) * (size_t)m); have_res = 0; }
          else { A_mul(S, dx, S->w1); for (int i = 0; i < m; i++) S->w1[i] = rb[i] - S->w1[i]; if (S->pdreg > 0) for (int i = 0; i < m; i++) S->w1[i] -= (S->pdd + (S->dregop ? S->dreg[i] : 0.0)) * dy[i]; }
          const double nr = nrminf(m, S->w1);
          const double reffl = lp_reffl();
          if (!(nr > fmax(1e-3 * nrb, reffl)) || !isfinite(nr)) break;
          if (S->jac_atol > 0 && sqrt(dot(m, S->w1, S->w1)) <= S->jac_atol) break;
          double *ddy = S->w4;
          ne_solve(S, S->w1, ddy, rtol, maxcg);
          At_mul(S, ddy, S->wn);
          double nn = 0;
          LPV_FOR for (int j = 0; j < n; j++) { S->wn[j] *= S->theta[j]; }
          A_mul(S, S->wn, S->acc);
          if (S->pdreg > 0) for (int i = 0; i < m; i++) S->acc[i] += (S->pdd + (S->dregop ? S->dreg[i] : 0.0)) * ddy[i];
          for (int i = 0; i < m; i++) { const double v = fabs(S->w1[i] - S->acc[i]); if (v > nn) nn = v; S->acc[i] = 0; }
          if (!(nn < 0.5 * nr)) break;                    /* (no gain: the factorization is at its limit) */
          LPV_FOR for (int j = 0; j < n; j++) dx[j] += S->wn[j];
          for (int i = 0; i < m; i++) dy[i] += ddy[i];
          S->nref++;
      } }
}
static void step_max(const LpS *S, const double *x, const double *s, const double *z, const double *w,
                     const double *dx, const double *ds, const double *dz, const double *dw, double *ap, double *ad) {
    double a = 1e300, d = 1e300;
    #pragma omp parallel for schedule(static) reduction(min:a, d) if (lpv_par(S))
    for (int j = 0; j < S->n; j++) {
        if (S->fr[j]) continue;
        if (dx[j] < 0) { const double t = -x[j] / dx[j]; if (t < a) a = t; }
        if (dz[j] < 0) { const double t = -z[j] / dz[j]; if (t < d) d = t; }
        if (S->bd[j]) {
            if (ds[j] < 0) { const double t = -s[j] / ds[j]; if (t < a) a = t; }
            if (dw[j] < 0) { const double t = -w[j] / dw[j]; if (t < d) d = t; }
        }
    }
    *ap = a; *ad = d;
}


/* (3 November 2026) a diverging iterate as a certificate of dual infeasibility. When x grows without bound its direction
 * d = x / |x| (in the scaled problem: min c'x, A x = b, 0 <= x <= u, the first nfree columns free) is checked as a ray:
 * d = 0 on the bounded columns, d >= 0 on the others but the free ones, A d = 0 to 1e-9 of each row's terms, and c'd < 0.
 * Such a d proves that no y has c - A'y >= 0 on the columns' signs (y'A d = 0 > c'd), so the problem is dual infeasible
 * (unbounded when it has a feasible point). Before, the run went on to the SOCP solver's homogeneous model for the same
 * verdict: neos-3230376-yser (LP) diverged at iteration 4 (9.5 s) and the SOCP solver took 9 s more, agout 1.3 s.
 * Returns 1 with the ray in d (the scaled problem's units), 0 when the direction is no ray */
static int lp_ray_check(const LpS *S, int n, int m, const double *x, double *d) {
    double xm = 0;
    for (int j = 0; j < n; j++) if (!S->bd[j] && fabs(x[j]) > xm) xm = fabs(x[j]);
    if (!(xm > 0) || !isfinite(xm)) return 0;
    for (int j = 0; j < n; j++) {
        double v = S->bd[j] ? 0.0 : x[j] / xm;
        if (!S->fr[j] && v < 0) v = 0;
        if (fabs(v) < 1e-12) v = 0;
        d[j] = v;
    }
    double cd = 0, cab = 0;
    for (int j = 0; j < n; j++) { cd += S->c[j] * d[j]; cab += fabs(S->c[j] * d[j]); }
    if (!(cd < -1e-9) || !(cd < -1e-6 * cab)) return 0;
    double *r = brisk_try_calloc((size_t)m + 1, sizeof(double)), *ra = brisk_try_calloc((size_t)m + 1, sizeof(double));
    if (!r || !ra) { free(r); free(ra); return 0; }
    for (int j = 0; j < n; j++) if (d[j] != 0) for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { r[S->Ai[p]] += S->Ax[p] * d[j]; ra[S->Ai[p]] += fabs(S->Ax[p] * d[j]); }
    int ok = 1;
    for (int i = 0; i < m && ok; i++) if (fabs(r[i]) > 1e-9 * (1.0 + ra[i])) ok = 0;
    free(r); free(ra);
    return ok;
}
/* ---- the scaling of A: Ruiz equilibration (passes bringing the largest |entry| of every column and row to 1), alone or after
 * geometric-mean scaling (passes dividing each column, then each row, by the geometric mean of its largest and smallest
 * |entry|, which narrows the spread of the magnitudes; the equilibration alone leaves the small entries where they are).
 * rs, cs: the factors, multiplied in (A_scaled = diag(rs) A diag(cs)). */
static void lp_scale_ruiz(int m, int n, const int *Ap, const int *Ai, double *Ax, double *rs, double *cs) {
    double *rmax = xm(sizeof(double) * (m + 1));
    for (int pass = 0; pass < 10; pass++) {
        for (int i = 0; i < m; i++) rmax[i] = 0;
        double dev = 0;
        for (int j = 0; j < n; j++) {
            double cmx = 0;
            for (int p = Ap[j]; p < Ap[j + 1]; p++) { const double v = fabs(Ax[p]); if (v > cmx) cmx = v; if (v > rmax[Ai[p]]) rmax[Ai[p]] = v; }
            if (cmx > 0) { const double f = 1.0 / sqrt(cmx); dev = fmax(dev, fabs(1.0 - cmx)); cs[j] *= f; for (int p = Ap[j]; p < Ap[j + 1]; p++) Ax[p] *= f; }
        }
        for (int i = 0; i < m; i++) rmax[i] = 0;
        for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) { const double v = fabs(Ax[p]); if (v > rmax[Ai[p]]) rmax[Ai[p]] = v; }
        for (int i = 0; i < m; i++) if (rmax[i] > 0) { dev = fmax(dev, fabs(1.0 - rmax[i])); rmax[i] = 1.0 / sqrt(rmax[i]); rs[i] *= rmax[i]; } else rmax[i] = 1.0;
        for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) Ax[p] *= rmax[Ai[p]];
        if (dev < 1e-2) break;
    }
    free(rmax);
}
static void lp_scale_geo(int m, int n, const int *Ap, const int *Ai, double *Ax, double *rs, double *cs) {
    double *rmx = xm(sizeof(double) * (m + 1)), *rmn = xm(sizeof(double) * (m + 1));
    double prev = HUGE_VAL;
    for (int pass = 0; pass < 8; pass++) {
        double spread = 1.0;
        for (int j = 0; j < n; j++) {
            double mx = 0, mn = HUGE_VAL;
            for (int p = Ap[j]; p < Ap[j + 1]; p++) { const double v = fabs(Ax[p]); if (v == 0) continue; if (v > mx) mx = v; if (v < mn) mn = v; }
            if (mx == 0) continue;
            if (mx / mn > spread) spread = mx / mn;
            const double f = 1.0 / sqrt(mx * mn);
            cs[j] *= f; for (int p = Ap[j]; p < Ap[j + 1]; p++) Ax[p] *= f;
        }
        if (pass > 0 && !(spread < 0.9 * prev)) break;     /* (the columns' spread no longer falls by a tenth a pass) */
        prev = spread;
        for (int i = 0; i < m; i++) { rmx[i] = 0; rmn[i] = HUGE_VAL; }
        for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) { const double v = fabs(Ax[p]); if (v == 0) continue; const int i = Ai[p]; if (v > rmx[i]) rmx[i] = v; if (v < rmn[i]) rmn[i] = v; }
        for (int i = 0; i < m; i++) rmx[i] = rmx[i] > 0 ? 1.0 / sqrt(rmx[i] * rmn[i]) : 1.0;
        for (int i = 0; i < m; i++) rs[i] *= rmx[i];
        for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) Ax[p] *= rmx[Ai[p]];
    }
    free(rmx); free(rmn);
}
static double lp_range(int nz, const double *Ax) {    /* largest over smallest nonzero |entry| */
    double mx = 0, mn = HUGE_VAL;
    for (int p = 0; p < nz; p++) { const double v = fabs(Ax[p]); if (v == 0) continue; if (v > mx) mx = v; if (v < mn) mn = v; }
    return mx > 0 ? mx / mn : 1.0;
}
/* (4 November 2026) the range of A after the equilibration alone over the range after the geometric-mean scaling and it (on
 * copies): whether the other scaling would change the problem the method sees */
static double lp_geo_gain(int m, int n, const int *Ap, const int *Ai, const double *Ax) {
    const int nz = Ap[n]; if (nz == 0) return 1.0;
    double *A1 = xm(sizeof(double) * ((size_t)nz + 1)), *A2 = xm(sizeof(double) * ((size_t)nz + 1));
    double *r = xm(sizeof(double) * (m + 1)), *c = xm(sizeof(double) * (n + 1));
    memcpy(A1, Ax, sizeof(double) * (size_t)nz); memcpy(A2, Ax, sizeof(double) * (size_t)nz);
    for (int i = 0; i < m; i++) r[i] = 1.0;
    for (int j = 0; j < n; j++) c[j] = 1.0;
    lp_scale_ruiz(m, n, Ap, Ai, A1, r, c);
    const double R1 = lp_range(nz, A1);
    for (int i = 0; i < m; i++) r[i] = 1.0;
    for (int j = 0; j < n; j++) c[j] = 1.0;
    lp_scale_geo(m, n, Ap, Ai, A2, r, c); lp_scale_ruiz(m, n, Ap, Ai, A2, r, c);
    const double R2 = lp_range(nz, A2);
    free(A1); free(A2); free(r); free(c);
    return R2 > 0 ? R1 / R2 : 1.0;
}
/* (3 November 2026) the equilibration alone, unless the geometric-mean scaling before it leaves a scaled matrix whose range
 * (largest over smallest |entry|) is at least ten times smaller. On badly scaled data the equilibration alone keeps a wide
 * range and the linear solves lose their accuracy near the optimum: ofi (LP, entries from 1e-8 to 1e11) has a range of
 * 7.8e7 after it and 77 after both; the method needed 151 iterations on Gurobi's presolved ofi, 32 now (Gurobi's barrier:
 * 240 iterations with its scaling off, 245 with its equilibration, 33 with its geometric scaling, ScaleFlag 2). Where the
 * data are evenly scaled both give about the same matrix, yet the other factors move the dense columns' accuracy: always
 * applied, the geometric scaling cost Q083_energy_a0 (LP, range 1.2) 14.9 -> 20.6 s, zeil 26.6 -> 31.1 s, rmine13 37.7 ->
 * 42.8 s (ranges 1.1e3 -> 490 and 87 -> 75 after the two). With the tenfold test alone it was taken on LPs that the
 * equilibration leaves at ranges of 2e2 to 4e3, and lost on five of them in the full pass of 4 November (gasprod2-2 0.9 ->
 * 21.9 s, its dense columns' correction then lost; ns1760995 8.7 -> 22.1 s; satellites2-60-fs, triptim7, s250r10), while
 * hgms62 (1.2e3) gained 11.5 -> 7.8 s: at such ranges a change of scaling is a perturbation, good or bad. So it is taken
 * only beyond a range of 1e6 after the equilibration: the normal equations hold products of two entries of A, so the range
 * of A squared, and from 1e12 on the Cholesky factor in double precision has no digits to spare once the iterates spread
 * their weights (ofi: 7.8e7) */
static _Thread_local int g_lp_geo_force = 0;     /* (4 November 2026) the retry of lpipm_core: the geometric-mean scaling forced */
static int lp_scale_choose(int m, int n, const int *Ap, const int *Ai, double *Ax, double *rs, double *cs, int verbose) {
    static int geoenv = -1; if (geoenv < 0) geoenv = getenv("BRISK_LPGEO") ? atoi(getenv("BRISK_LPGEO")) : 1;   /* (a test: 2 the geometric-mean scaling always, 0 never) */
    const int geo = g_lp_geo_force ? 2 : geoenv;
    const int nz = Ap[n];
    for (int i = 0; i < m; i++) rs[i] = 1.0;
    for (int j = 0; j < n; j++) cs[j] = 1.0;
    if (nz == 0) { lp_scale_ruiz(m, n, Ap, Ai, Ax, rs, cs); return 0; }
    if (geo >= 2) { lp_scale_geo(m, n, Ap, Ai, Ax, rs, cs); lp_scale_ruiz(m, n, Ap, Ai, Ax, rs, cs); return 1; }
    int taken = 0;
    double *A2 = xm(sizeof(double) * ((size_t)nz + 1)), *r2 = xm(sizeof(double) * (m + 1)), *c2 = xm(sizeof(double) * (n + 1));
    memcpy(A2, Ax, sizeof(double) * (size_t)nz);
    for (int i = 0; i < m; i++) r2[i] = 1.0;
    for (int j = 0; j < n; j++) c2[j] = 1.0;
    lp_scale_ruiz(m, n, Ap, Ai, Ax, rs, cs);
    const double R1 = lp_range(nz, Ax);
    if (getenv("BRISK_LPGEODBG")) { printf("     [scaling ranges: equilibration %.3g, geometric then equilibration %.3g; %d x %d]\n", R1, lp_geo_gain(m, n, Ap, Ai, A2) > 0 ? R1 / lp_geo_gain(m, n, Ap, Ai, A2) : 0.0, m, n); fflush(stdout); if (atoi(getenv("BRISK_LPGEODBG")) == 2) exit(0); }
    if (R1 > 1e6) {
        lp_scale_geo(m, n, Ap, Ai, A2, r2, c2); lp_scale_ruiz(m, n, Ap, Ai, A2, r2, c2);
        const double R2 = lp_range(nz, A2);
        if (verbose > 1) printf("     (scaling: the range of the scaled matrix %.1e with the equilibration alone, %.1e after the geometric-mean scaling: %s)\n",
                                R1, R2, R2 * 10.0 <= R1 ? "the latter taken" : "the former kept");
        if (R2 * 10.0 <= R1) { memcpy(Ax, A2, sizeof(double) * (size_t)nz); memcpy(rs, r2, sizeof(double) * m); memcpy(cs, c2, sizeof(double) * n); taken = 1; }
    }
    free(A2); free(r2); free(c2);
    return taken;
}
static int lpipm_core0(int m, int n, int nfree, const int *Ap0, const int *Ai0, const double *Ax0, const double *b0, const double *c0, const double *u0,
                const LpIpmOpts *opt, double *xout, double *yout, double *zout, LpIpmInfo *info, double *zl, double *wu);
static int lp_cmp_dbl(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
/* (2 November 2026) the free columns split, x_j = x_j+ - x_j-, both nonnegative (the negated copies appended), instead of the
 * proximal term; the multipliers of a free column come back as the mean of its two parts' */
static int lpipm_fsplit(int m, int n, int nfree, const int *Ap0, const int *Ai0, const double *Ax0, const double *b0, const double *c0, const double *u0,
                const LpIpmOpts *opt, double *xout, double *yout, double *zout, LpIpmInfo *info, double *zl, double *wu) {
        const int n2 = n + nfree; const long nz = Ap0[n], nzf = Ap0[nfree];
        int *Ap2 = xm(sizeof(int) * ((size_t)n2 + 1)), *Ai2 = xm(sizeof(int) * ((size_t)(nz + nzf) + 1)); double *Ax2 = xm(sizeof(double) * ((size_t)(nz + nzf) + 1));
        double *c2 = xm(sizeof(double) * ((size_t)n2 + 1)), *u2 = xm(sizeof(double) * ((size_t)n2 + 1));
        memcpy(Ap2, Ap0, sizeof(int) * ((size_t)n + 1)); memcpy(Ai2, Ai0, sizeof(int) * (size_t)nz); memcpy(Ax2, Ax0, sizeof(double) * (size_t)nz);
        for (int k = 0; k < nfree; k++) { Ap2[n + k + 1] = Ap2[n + k] + (Ap0[k + 1] - Ap0[k]);
            for (int p = Ap0[k], q = Ap2[n + k]; p < Ap0[k + 1]; p++, q++) { Ai2[q] = Ai0[p]; Ax2[q] = -Ax0[p]; } }
        memcpy(c2, c0, sizeof(double) * (size_t)n); for (int k = 0; k < nfree; k++) c2[n + k] = -c0[k];
        for (int j = 0; j < n2; j++) u2[j] = j < nfree || j >= n ? 1e30 : (u0 ? u0[j] : 1e30);
        double *x2 = xz(sizeof(double) * ((size_t)n2 + 1)), *z2 = xz(sizeof(double) * ((size_t)n2 + 1));
        double *zl2 = zl ? xz(sizeof(double) * ((size_t)n2 + 1)) : NULL, *wu2 = wu ? xz(sizeof(double) * ((size_t)n2 + 1)) : NULL;
        const int st = lpipm_core0(m, n2, 0, Ap2, Ai2, Ax2, b0, c2, u2, opt, x2, yout, z2, info, zl2, wu2);
        for (int j = 0; j < n; j++) {
            xout[j] = j < nfree ? x2[j] - x2[n + j] : x2[j];
            if (zout) zout[j] = j < nfree ? 0.5 * (z2[j] - z2[n + j]) : z2[j];
            if (zl) zl[j] = j < nfree ? 0.0 : zl2[j];
            if (wu) wu[j] = j < nfree ? 0.0 : wu2[j];
        }
        free(Ap2); free(Ai2); free(Ax2); free(c2); free(u2); free(x2); free(z2); free(zl2); free(wu2);
        return st;
}
/* zl, wu (may be NULL): the multipliers of the lower and the upper bounds apart (zout is their difference) */
static int lpipm_core(int m, int n, int nfree, const int *Ap0, const int *Ai0, const double *Ax0, const double *b0, const double *c0, const double *u0,
                const LpIpmOpts *opt, double *xout, double *yout, double *zout, LpIpmInfo *info, double *zl, double *wu) {
    /* (2 November 2026) the free columns split when the proximal term has failed: a stall with the free columns' weight at its
     * largest, 1e12. The proximal term leaves each step a dual residual of about rho |dx_free|; where the free columns keep
     * moving it floors the residual whatever the weight (hgms62, LP, its dual form with 5,749 free y: 73 iterations to
     * "no progress", a second attempt the same, then the SOCP solver, 60.7 s; split, 87 iterations, 9.6 s in all). Split from
     * the start it cost where the method converges (55 tall LPs 354 -> 472 s: ns1760995 12 -> 55 s, the two parts growing
     * together), so only after that failure. The split's result is kept when it is optimal or more accurate than the
     * stalled one */
    const double t0 = lp_time();
    int st = lpipm_core0(m, n, nfree, Ap0, Ai0, Ax0, b0, c0, u0, opt, xout, yout, zout, info, zl, wu);
    if (st == 4 && info->free_stalled && !(brisk_flag_get(opt->stop))) {
        LpIpmOpts o2 = *opt;
        if (opt->timelimit > 0) { o2.timelimit = opt->timelimit - (lp_time() - t0); if (o2.timelimit <= 0) return st; }
        if (opt->verbose > 1) printf("     (no progress with the free columns' weight at its largest: the %d free columns split into two nonnegative parts, solving again)\n", nfree);
        double *x2 = xz(sizeof(double) * ((size_t)n + 1)), *y2 = xz(sizeof(double) * ((size_t)m + 1)), *z2 = zout ? xz(sizeof(double) * ((size_t)n + 1)) : NULL;
        double *zl2 = zl ? xz(sizeof(double) * ((size_t)n + 1)) : NULL, *wu2 = wu ? xz(sizeof(double) * ((size_t)n + 1)) : NULL;
        LpIpmInfo i2;
        const int s2 = lpipm_fsplit(m, n, nfree, Ap0, Ai0, Ax0, b0, c0, u0, &o2, x2, y2, z2, &i2, zl2, wu2);
        const double e1 = fmax(info->pinf, fmax(info->dinf, info->gap)), e2 = fmax(i2.pinf, fmax(i2.dinf, i2.gap));
        if (s2 == 0 || (isfinite(e2) && e2 < e1)) {
            const int it1 = info->iters; *info = i2; info->iters += it1; st = s2; info->free_stalled = 0;
            memcpy(xout, x2, sizeof(double) * (size_t)n); memcpy(yout, y2, sizeof(double) * (size_t)m);
            if (zout) memcpy(zout, z2, sizeof(double) * (size_t)n);
            if (zl) memcpy(zl, zl2, sizeof(double) * (size_t)n);
            if (wu) memcpy(wu, wu2, sizeof(double) * (size_t)n);
        }
        free(x2); free(y2); free(z2); free(zl2); free(wu2);
        /* (the split stalled as well: 2, and the caller's second attempt, after the standard presolve, is skipped: its free
         * columns meet the same end, as in hgms62 and momentum2, LPs, whose second attempts stalled with the weight at 1e12) */
        if (st == 4) info->free_stalled = 2;
    }
    /* (4 November 2026) a failed attempt far from the optimum (errors above a hundred times the tolerance; near it the
     * caller's crossover takes the point) solved once more with the geometric-mean scaling before the equilibration, when
     * the equilibration alone was used and the other scaling changes the matrix (its range at least halves), within twice
     * the first attempt's time (at least a second). The scaling decides some of these failures in either direction, and no
     * test on the data alone tells which (at moderate ranges it helped highschool1-aigio, LP: the interior-point method
     * stalled after 35 iterations and the SOCP solver took over, 74.7 s; with the geometric scaling 15 iterations, 12.3 s;
     * and cost gasprod2-2 and ns1760995): the retry costs only where the method has failed. The retry's result is kept when
     * it is optimal or more accurate */
    {
        const double tol = opt->tol > 0 ? opt->tol : 1e-8, e1 = fmax(info->pinf, fmax(info->dinf, info->gap));
        /* (only after a stall, "no progress": a failed factorization is the form's, which the caller's second attempt after
         * the other presolve repairs: satellites2-60-fs, LP, failed so, and its second attempt takes 0.8 s, where the retry
         * here lost to the dual simplex method beside it, 1.7 -> 5.3 s) */
        if (st == 4 && !g_lp_geo_force && !info->geo_used && !(brisk_flag_get(opt->stop)) && !(e1 <= 100.0 * tol) && !strncmp(info->why, "no progress", 11)) {
            const double tspent = lp_time() - t0;
            LpIpmOpts o2 = *opt;
            double tl = fmax(2.0 * tspent, 1.0);
            if (opt->timelimit > 0) { const double left = opt->timelimit - tspent; if (left <= 0) return st; tl = fmin(tl, left); }
            o2.timelimit = tl;
            const double gain = lp_geo_gain(m, n, Ap0, Ai0, Ax0);
            if (gain >= 2.0) {
                if (opt->verbose > 1) printf("     (the attempt failed (%s): solving again with the geometric-mean scaling, which narrows the scaled range %.1f-fold, within %.1f s)\n", info->why, gain, tl);
                double *x2 = xz(sizeof(double) * ((size_t)n + 1)), *y2 = xz(sizeof(double) * ((size_t)m + 1)), *z2 = zout ? xz(sizeof(double) * ((size_t)n + 1)) : NULL;
                double *zl2 = zl ? xz(sizeof(double) * ((size_t)n + 1)) : NULL, *wu2 = wu ? xz(sizeof(double) * ((size_t)n + 1)) : NULL;
                LpIpmInfo i2;
                g_lp_geo_force = 1;
                const int s2 = lpipm_core(m, n, nfree, Ap0, Ai0, Ax0, b0, c0, u0, &o2, x2, y2, z2, &i2, zl2, wu2);
                g_lp_geo_force = 0;
                const double e2 = fmax(i2.pinf, fmax(i2.dinf, i2.gap));
                if (s2 == 0 || (s2 != 6 && isfinite(e2) && e2 < e1)) {
                    const int it1 = info->iters; *info = i2; info->iters += it1; st = s2;
                    memcpy(xout, x2, sizeof(double) * (size_t)n); memcpy(yout, y2, sizeof(double) * (size_t)m);
                    if (zout) memcpy(zout, z2, sizeof(double) * (size_t)n);
                    if (zl) memcpy(zl, zl2, sizeof(double) * (size_t)n);
                    if (wu) memcpy(wu, wu2, sizeof(double) * (size_t)n);
                } else if (opt->verbose > 1) printf("     (the retry with the geometric-mean scaling ended with status %d: the first attempt's result stands)\n", s2);
                free(x2); free(y2); free(z2); free(zl2); free(wu2);
            }
        } }
    return st;
}
int brisk_lpgrbtol(void) { const char *e = getenv("BRISK_LPGRBTOL"); return e ? atoi(e) & 15 : 0; }
static int lpipm_core0(int m, int n, int nfree, const int *Ap0, const int *Ai0, const double *Ax0, const double *b0, const double *c0, const double *u0,
                const LpIpmOpts *opt, double *xout, double *yout, double *zout, LpIpmInfo *info, double *zl, double *wu) {
    const double t0 = lp_time();
    const double tol = opt->tol > 0 ? opt->tol : 1e-8;
    const int maxit = opt->maxit > 0 ? opt->maxit : 200, verbose = getenv("BRISK_LPITLINE") && atoi(getenv("BRISK_LPITLINE")) > 1 ? 2 : opt->verbose;   /* (BRISK_LPITLINE=2: the iteration table whatever the route, a diagnostic) */
    memset(info, 0, sizeof(*info));
    /* (31 October 2026, ISSUES 637) the errors are unknown until an iterate is measured: a method that stopped before its
     * first iteration (the factor does not fit, the analysis stopped, a first factorization that failed) reported errors
     * of 0, and the route's rule that keeps a result within 100 times the tolerance returned the starting point as
     * "solved to reduced accuracy" (Q003_lattice_equalities, LP: a row violation of 0.69 on the problem as read; the
     * owner's benchmark of 29 October); the simplex method's interior-point route read the same zeros as "near" */
    info->pinf = info->dinf = info->gap = HUGE_VAL;
    LpS S_; LpS *S = &S_; memset(S, 0, sizeof(*S));
    S->m = m; S->n = n;
    S->fact_ms = opt ? opt->fact_ms : NULL;
    const int nz = Ap0[n];
    S->Ap = xm(sizeof(int) * (n + 1)); S->Ai = xm(sizeof(int) * (nz + 1)); S->Ax = xm(sizeof(double) * (nz + 1));
    memcpy(S->Ap, Ap0, sizeof(int) * (n + 1)); memcpy(S->Ai, Ai0, sizeof(int) * nz); memcpy(S->Ax, Ax0, sizeof(double) * nz);
    /* rows ascending within a column */
    for (int j = 0; j < n; j++) {
        const int a = S->Ap[j], e = S->Ap[j + 1];
        for (int p = a + 1; p < e; p++) { const int r = S->Ai[p]; const double v = S->Ax[p]; int q = p - 1; while (q >= a && S->Ai[q] > r) { S->Ai[q + 1] = S->Ai[q]; S->Ax[q + 1] = S->Ax[q]; q--; } S->Ai[q + 1] = r; S->Ax[q + 1] = v; }
    }
    if (ne_expired()) { lps_free(S); info->status = 6; snprintf(info->why, sizeof info->why, "stopped"); return 6; }   /* (10 November 2026: before the scaling) */
    const double tph0 = lp_time();
    /* ---- scaling: Ruiz equilibration, or geometric-mean scaling followed by it (lp_scale_choose) */
    S->rs = xm(sizeof(double) * (m + 1)); S->cs = xm(sizeof(double) * (n + 1));
    info->geo_used = lp_scale_choose(m, n, S->Ap, S->Ai, S->Ax, S->rs, S->cs, opt->verbose);
    if (getenv("BRISK_LPDBG")) {   /* (a diagnostic, 2 December 2026) the spread of the scaling factors */
        double c0_ = 1e300, c1_ = 0, r0_ = 1e300, r1_ = 0, lc_ = 0; int nc1 = 0, nr1 = 0;
        for (int j = 0; j < n; j++) { c0_ = fmin(c0_, S->cs[j]); c1_ = fmax(c1_, S->cs[j]); lc_ += log(S->cs[j]); if (fabs(S->cs[j] - 1) < 1e-9) nc1++; }
        for (int i = 0; i < m; i++) { r0_ = fmin(r0_, S->rs[i]); r1_ = fmax(r1_, S->rs[i]); if (fabs(S->rs[i] - 1) < 1e-9) nr1++; }
        printf("   [scaling factors: columns %.3e to %.3e (geometric mean %.3e, %d of %d at 1); rows %.3e to %.3e (%d of %d at 1)]\n", c0_, c1_, exp(lc_ / fmax(n, 1)), nc1, n, r0_, r1_, nr1, m); }
    S->b = xm(sizeof(double) * (m + 1)); S->c = xm(sizeof(double) * (n + 1)); S->u = xm(sizeof(double) * (n + 1)); S->bd = xz(n + 1); S->fr = xz(n + 1);
    for (int j = 0; j < nfree && j < n; j++) S->fr[j] = 1;
    S->nfree = nfree < n ? nfree : n;
    {   static double qt = -1;
        if (qt < 0) { const char *e_ = getenv("BRISK_LPFREEQDTGT"); qt = e_ ? atof(e_) : 0.0; }
        S->qtgt = qt; }
    for (int i = 0; i < m; i++) S->b[i] = b0[i] * S->rs[i];
    int nbd = 0;
    for (int j = 0; j < n; j++) { S->c[j] = c0[j] * S->cs[j]; S->bd[j] = !S->fr[j] && u0 && u0[j] < 1e29; S->u[j] = S->bd[j] ? u0[j] / S->cs[j] : 0.0; nbd += S->bd[j]; }
    /* scalar scaling of b (with u) and c: the iterates are then O(1) */
    double bsc = fmax(nrminf(m, S->b), 1e-300), csc = fmax(nrminf(n, S->c), 1e-300);
    /* (5 November 2026, ISSUES 833) upper bounds far beyond the problem's own scale, u_j > F max(max|b|, the median upper
     * bound) with F = 1000 (BRISK_LPUBIG=F; 0: off), are left out of the scalar scaling of b and u below and are treated in
     * the starting point as if the column had no upper bound (theta 1, x from the least-norm solution, s = u - x and w
     * with s w = x z). The scalar scaling made the largest bound 1: shs1014 (LP) keeps 4,078 bounds of 1e9 (placeholders
     * in the file; 8.3e9 after the equilibration) against sides of at most 821, so its sides and its other bounds were
     * scaled to about 1e-7 and the solution with them, while the starting point's shifts are of order 0.1: every column
     * started a million times beyond its own range (the primal objective 6.3e14 against an optimum of 2.2e4), the
     * iterates shrank towards the scale of the solution, and the method had to bring the complementarity to about 1e-23
     * in these units before the gap could close; the solves lost their accuracy at 1e-12 (hundreds of replaced pivots, a
     * relative residual up to 1e3, steps of 0.004-0.04) and the attempt stalled at a relative gap of 4.7 after 55
     * iterations. A bound three orders of magnitude beyond the rest (the presolve's rule for bounds far beyond what the
     * rows imply) does not set the scale of the iterates; it stays a bound of the problem solved. With it shs1014's
     * scalar scaling is 1.2e4 instead of 8.3e9 and the method follows the path to the optimum */
    static double ubig = -1; if (ubig < 0) { const char *e_ = getenv("BRISK_LPUBIG"); ubig = e_ ? atof(e_) : 1000.0; }   /* (on since 7 November 2026: the default route on 23 problem LPs, 40 development and 40 fresh held-out LPs judged with the stall measure below; the losses found are the stall measure's) */
    char *ufar = NULL; int nfar = 0;
    if (ubig > 0 && nbd > 0) {
        double *uu = xm(sizeof(double) * ((size_t)nbd + 1)); int k = 0;
        for (int j = 0; j < n; j++) if (S->bd[j]) uu[k++] = S->u[j];
        qsort(uu, (size_t)k, sizeof(double), lp_cmp_dbl);
        const double uref = ubig * fmax(bsc, uu[k / 2]); free(uu);
        for (int j = 0; j < n; j++) if (S->bd[j] && S->u[j] > uref) nfar++;
        if (nfar) { ufar = S->ufar = xz((size_t)n + 1); for (int j = 0; j < n; j++) if (S->bd[j] && S->u[j] > uref) ufar[j] = 1; }
        if (nfar && verbose > 1) printf("     (%d upper bounds above %.1e, %.0f times the larger of the largest right-hand side and the median upper bound: left out of the scaling and of the starting point)\n", nfar, uref, ubig);
    }
    { double um = 0; for (int j = 0; j < n; j++) if (S->bd[j] && !(ufar && ufar[j]) && S->u[j] > um) um = S->u[j]; if (um > bsc) bsc = um; }
    if (!(bsc > 1e-12)) bsc = 1.0;
    if (getenv("BRISK_LPDBG")) { double um = 0, bmx_ = nrminf(m, S->b); int nu = 0; for (int j = 0; j < n; j++) if (S->bd[j]) { if (S->u[j] > um) um = S->u[j]; nu += S->u[j] > 1e3 * bmx_; } double *cc_ = xm(sizeof(double) * ((size_t)n + 1)); int k_ = 0; for (int j = 0; j < n; j++) if (S->c[j] != 0) cc_[k_++] = fabs(S->c[j]);
        qsort(cc_, (size_t)k_, sizeof(double), lp_cmp_dbl); const double cmed = k_ ? cc_[k_ / 2] : 0; int cfar = 0; for (int t = 0; t < k_; t++) cfar += cc_[t] > 1e3 * cmed; free(cc_);
        printf("   [scalar scaling: max|b| %.3e, max u %.3e (%d bounds above 1e3 max|b|), max|c| %.3e (median of the nonzero %.3e, %d above 1e3 times it): bsc %.3e csc %.3e]\n", nrminf(m, S->b), um, nu, nrminf(n, S->c), cmed, cfar, bsc, csc); }
    if (!(csc > 1e-12)) csc = 1.0;
    for (int i = 0; i < m; i++) S->b[i] /= bsc;
    for (int j = 0; j < n; j++) { S->c[j] /= csc; S->u[j] /= bsc; }
    const double tph1 = lp_time();
    {   /* the row copy of A for the threaded A x (entries of a row in ascending column order) */
        const int nzz = S->Ap[n];
        if (nzz >= 100000) {
            S->Fp = xz(sizeof(int) * (m + 2)); S->Fj = xm(sizeof(int) * (nzz + 1)); S->Fx = xm(sizeof(double) * (nzz + 1));
            for (int p = 0; p < nzz; p++) S->Fp[S->Ai[p] + 2]++;
            for (int i = 0; i < m; i++) S->Fp[i + 2] += S->Fp[i + 1];
            for (int j = 0; j < n; j++) for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) { const int q = S->Fp[S->Ai[p] + 1]++; S->Fj[q] = j; S->Fx[q] = S->Ax[p]; }
        }
    }
    /* the normal equations (free variables enter with the weight of a proximal term) */
    if (ne_expired()) { lps_free(S); info->status = 6; snprintf(info->why, sizeof info->why, "stopped"); return 6; }   /* (10 November 2026: before the analysis too) */
    S->dthr = LP_DTHR_SET(opt->dthr) ? opt->dthr : opt->dthr < 0 ? 0.0 : ne_dense_choice(m, n, S->Ap, S->Ai, S->Ax, verbose, 0.0, NULL);
    if (ne_setup(S, 1)) {
        const int st = ne_expired() ? 6 : 4;          /* (31 October 2026: stopped or past the deadline during the analysis) */
        lps_free(S); info->status = st; snprintf(info->why, sizeof info->why, st == 6 ? "stopped during the analysis" : "the factor of the normal equations does not fit"); return st;
    }
    /* (25 November 2026) the columns kept apart by structure, confirmed by the analysis just made: its cost in time (the
     * operations, the update entries of its own supernodes) against the choice by length's, both analysed. Above 0.9 of
     * it: the set-up of the choice by length (its ordering is in the order cache). neos-5044663-wairoa, Linf_520c and
     * triptim1 (LPs): 1.12, 0.91 and 1.05 of it by this measure, and 1.14, 1.0 and 1.18 in the measured time of a factorization */
    if (S->bord && S->dthr <= -2.0 && g_sep_cy > 0 && S->sc) {
        const double ct = ne_iter_cost_of(S) + LP_UPDW * schol_upd_entries(S->sc);
        if (verbose > 1 || getenv("BRISK_LPDBG")) printf("     [columns kept apart by structure, by the analysis: %.3g against %.3g (operations and %g for each entry of the updates between supernodes): %s]\n", ct, g_sep_cy, LP_UPDW, ct > 0.9 * g_sep_cy ? "not kept" : "kept");
        if (ct > 0.9 * g_sep_cy) {
            S->dthr = g_sep_ythr;
            if (ne_setup(S, 1)) {
                const int st = ne_expired() ? 6 : 4;
                lps_free(S); info->status = st; snprintf(info->why, sizeof info->why, st == 6 ? "stopped during the analysis" : "the factor of the normal equations does not fit"); return st;
            }
        }
    }
    g_sep_cy = 0;
    /* (1 December 2026) the factor's storage against the memory left. The analysis' cap counts the entries of L, 8 bytes
     * each, against half the memory left; the factor is stored by supernodes as rectangular panels (schol_pansz), the
     * diagonal blocks whole, which for a nearly dense factor is twice the entries of L. parallel_rows-07 (LP of the outside
     * benchmark of 30 November; 13,105 rows, the factor full): 7.9e7 entries, 0.63 GB by the count, 1.37 GB resident. The
     * family's LPs of 43,000 rows (7.4 GB by the count, 14.8 GB stored) passed the cap on the benchmark's machine of 16 GB
     * and were killed there for memory */
    if (S->sc) {
        const double need = 8.0 * (double)schol_pansz(S->sc), left = lp_mem_left();
        if (need > 0.85 * left) {
            if (verbose > 1 || getenv("BRISK_LPMEMDBG")) printf("     (the factor's storage %.2f GB, the memory left %.2f GB)\n", need / 1e9, left / 1e9);
            lps_free(S); info->status = 4; snprintf(info->why, sizeof info->why, "the factor of the normal equations does not fit"); return 4;
        } }
    SChol *F = S->sc;
    info->lnz = (long)schol_nnz(F); info->ndense = S->nd;
    /* (28 October 2026) stopped during the analysis (the simplex method beside it has won): no starting point. (31 October
     * 2026: also past the deadline; the analysis of degenerate_cover scale 4 (LP) ended at 5 s with a limit of 2.6 s, and
     * the first factorization began) */
    if (ne_expired()) {
        if (getenv("BRISK_LPDBG")) printf("   [LP: stopped after the analysis: copy %.3fs, scaling %.3fs, pattern and analysis %.3fs]\n", tph0 - t0, tph1 - tph0, lp_time() - tph1);
        lps_free(S); info->status = 6; snprintf(info->why, sizeof info->why, "stopped"); return 6;
    }
    if (opt->analyzed) {
        if (opt->analyzed(opt->analyzed_ctx, ne_iter_cost_of(S))) { lps_free(S); info->status = 6; snprintf(info->why, sizeof info->why, "declined"); return 6; }
    }
    S->theta = xm(sizeof(double) * (n + 1));
    S->w1 = xm(sizeof(double) * (m + 1)); S->w2 = xm(sizeof(double) * (m + 1)); S->w4 = xm(sizeof(double) * (m + 1)); S->w3 = xm(sizeof(double) * (2 * (size_t)m + 2)); S->wn = xm(sizeof(double) * (n + 1)); S->acc = xz(sizeof(double) * (m + 1));
    S->pr = xm(sizeof(double) * (m + 1)); S->pz = xm(sizeof(double) * (m + 1)); S->pp = xm(sizeof(double) * (m + 1)); S->pq = xm(sizeof(double) * (m + 1));
    lp_reg_init(S, opt->nopdreg);
    /* (22 October 2026, the night; BRISK_LPPDAUTO=delta, an experiment, off) the regularization switched on when the
     * normal equations show that they have lost rank: the first factorization with replaced pivots, a failed one, or
     * the dense columns' correction losing its accuracy; the solves that never break down are as before */
    /* (22 October 2026, 07:00: on by default, rho 1e-12, delta 1e-8, the window up to a gap of 1e-2; judged on Netlib,
     * Kennington, the adversarial LPs, the 174 MIPLIB relaxations that Gurobi's barrier solves in under a second and
     * eleven with breakdowns: the same statuses and objectives, rail01 97.7 -> 30.6 s, splice1k1 90.2 -> 42.6 s, uccase9
     * 21.1 -> 15.1 s, momentum1, rocII-5-11 and neos-4722843-widden without the SOCP solver; BRISK_LPPDAUTO=0: off) */
    int sepstall = 0;      /* (the columns kept apart by structure: five iterations without progress, see the main loop) */
    const double pdauto = opt->nopdreg ? 0.0 : getenv("BRISK_LPPDAUTO") ? atof(getenv("BRISK_LPPDAUTO")) : 1e-12;
    const double pddual = getenv("BRISK_LPPDDUAL") ? atof(getenv("BRISK_LPPDDUAL")) : 1e-8;
    const double pdgap = getenv("BRISK_LPPDGAP") ? atof(getenv("BRISK_LPPDGAP")) : 1e-2;
    const double pdres = getenv("BRISK_LPPDRES") ? atof(getenv("BRISK_LPPDRES")) : 0.0;
    S->tinyth = getenv("BRISK_LPTINY") ? atof(getenv("BRISK_LPTINY")) : 1e-16;
    schol_set_solve_seq(1);
    /* the number of centrality correctors: from the cost of a factorization against a solve */
    int kcorr;
    { const double ff = schol_flops(F) + (double)S->nd * 2.0 * (double)schol_nnz(F), fs = 4.0 * (double)schol_nnz(F) + 4.0 * nz;
      /* (a diagnostic) the assembly of A_s Theta A_s' in products: sum over the sparse columns of len (len + 1) / 2 */
      double pasm = 0; for (int j = 0; j < n; j++) { if (S->isd && S->isd[j]) continue; const double len = S->Ap[j + 1] - S->Ap[j]; pasm += 0.5 * len * (len + 1.0); }
      const double ratio = ff / fmax(fs, 1.0);
      if (getenv("BRISK_LPDBG") || getenv("BRISK_LPPHASES")) fprintf(stderr, "   [correctors' cost ratio: factorization %.2e flops, assembly %.2e products, a solve %.2e flops: ratio %.2f (%.2f with the assembly at weight 1)]\n", ff, pasm, fs, ff / fmax(fs, 1.0), (ff + pasm) / fmax(fs, 1.0));
      /* (24 October 2026, the night: 3 above a flop ratio of 150 and none below was tried: dfl001 and qap15 gained a fifth in
       * the method, but s250r10 (LP) 9.2 -> 47.1 s and irish-electricity 14.4 -> 20.2 s in all, their points worse for the
       * crossover; TRICKS 8) */
      double t3 = 50, t2 = 30, t1 = 10;
      if (getenv("BRISK_LPCORRT")) sscanf(getenv("BRISK_LPCORRT"), "%lf,%lf,%lf", &t3, &t2, &t1);
      kcorr = ratio > t3 ? 3 : ratio > t2 ? 2 : ratio > t1 ? 1 : 0;
      if (opt->kcorr >= 0) kcorr = opt->kcorr; }
    if (getenv("BRISK_LPDBG")) fprintf(stderr, "   [dense correction share: %d dense columns, their solves %.2e flops against the factorization's %.2e (ratio %.2f), m %d]\n",
                                       S->nd, (double)(S->nd + S->nE) * 2.0 * schol_lsolve_flops(F), schol_flops(F), schol_flops(F) > 0 ? (double)(S->nd + S->nE) * 2.0 * schol_lsolve_flops(F) / schol_flops(F) : 0.0, m);
    info->fflops = schol_flops(F);
    if (getenv("BRISK_LPFORMONLY")) { fprintf(stderr, "ITERATIONS START\n"); _exit(0); }   /* (a test: the analysis alone, see the forms' estimates) */
    if (verbose > 0)
        printf("BRISK LP interior-point solver: %d rows, %d columns (%d with upper bounds), %d nonzeros; normal equations: nnz(L) = %ld, %.2e flops, %d dense column%s; %d corrector%s\n",
               m, n, nbd, nz, info->lnz, schol_flops(F), S->nd, S->nd == 1 ? "" : "s", kcorr, kcorr == 1 ? "" : "s");
    if (getenv("BRISK_LPDBG")) { extern double schol_upd_entries(const SChol *S_); fprintf(stderr, "   [the factor chosen: %.4g flops, %.4g entries, %.4g entries of updates between supernodes, %d columns apart (bordered %d)]\n", schol_flops(F), (double)schol_nnz(F), schol_upd_entries(F), S->nd, S->bord); }
    if (getenv("BRISK_LPSETUPONLY") && m >= atoi(getenv("BRISK_LPSETUPONLY"))) { { extern double schol_upd_entries(const SChol *S_); fprintf(stderr, "SETUP m %d n %d nz %d lnz %ld flops %.4g nd %d bord %d updates %.4g\n", m, n, nz, (long)info->lnz, schol_flops(F), S->nd, S->bord, schol_upd_entries(F)); } fflush(stdout); _exit(0); }      /* (a test, 25 November 2026: the first solve of at least that many rows stops after its analysis) */
#ifdef _OPENMP
    if (verbose > 0) { const int nt = omp_in_parallel() ? 1 : omp_get_max_threads(); printf("Number of threads: %d%s\n", nt, brisk_threads_label(nt)); }   /* (31 October 2026, ISSUES 727: the owner's wording, the reason only when the user forced the count) */
#else
    if (verbose > 0) printf("Number of threads: 1%s\n", brisk_threads_label(1));
#endif
    double *x = xz(sizeof(double) * (n + 1)), *s = xz(sizeof(double) * (n + 1)), *z = xz(sizeof(double) * (n + 1)), *w = xz(sizeof(double) * (n + 1)), *y = xz(sizeof(double) * (m + 1));
    double *dx = xz(sizeof(double) * (n + 1)), *ds = xz(sizeof(double) * (n + 1)), *dz = xz(sizeof(double) * (n + 1)), *dw = xz(sizeof(double) * (n + 1)), *dy = xz(sizeof(double) * (m + 1));
    double *dx2 = xz(sizeof(double) * (n + 1)), *ds2 = xz(sizeof(double) * (n + 1)), *dz2 = xz(sizeof(double) * (n + 1)), *dw2 = xz(sizeof(double) * (n + 1)), *dy2 = xz(sizeof(double) * (m + 1));
    double *rb = xm(sizeof(double) * (m + 1)), *ru = xz(sizeof(double) * (n + 1)), *rc = xm(sizeof(double) * (n + 1)), *rxz = xm(sizeof(double) * (n + 1)), *rsw = xz(sizeof(double) * (n + 1));
    double *g = xm(sizeof(double) * (n + 1)), *zr = xz(sizeof(double) * (n + 1)), *zm = xz(sizeof(double) * (m + 1));
    int status = 3, it = 0; double kmm_p0 = 0, kmm_d0 = 0;
    const double tph2 = lp_time(); double tph3 = tph2;
    /* ---- starting point (Mehrotra's, with the bounds): least-norm x and least-squares y */
    for (int j = 0; j < n; j++) S->theta[j] = S->bd[j] && !(ufar && ufar[j]) ? 0.5 : 1.0;      /* (free columns: 1, the least-norm start) */
    /* (23 October 2026) the best iterate (the least of the three errors), returned when the method stops without reaching
     * its tolerance: on cygnet (LP) the normal equations broke down at errors of 4e-8, the steps went to zero and 23 more
     * iterations left a primal infeasibility of 3.3e-4, which is what the method returned */
    double bsave = 1e300, blast = 1e300, bv[6] = { 0 }; double *xb = NULL, *sb = NULL, *zb = NULL, *wb = NULL, *yb = NULL;
    /* (7 November 2026) the stopping test row by row as well (at the test below): the point converged by the norms kept
     * (rkx ...) while at most rowk more iterations bring each row's residual within the tolerance of the row's own scale */
    static int rowk = -1; if (rowk < 0) { const char *e_ = getenv("BRISK_LPROWSTOP"); rowk = e_ ? atoi(e_) : 5; if (rowk < 0) rowk = 0; }   /* (5 by default since 8 November 2026: the default route, 4 threads, 23 problem LPs 0.990, 40 development LPs 0.995, 45 fresh cases of the outside benchmark's families 0.999, the iterations the same on 104 of 108; 8div-n59k12 31.8 -> 3.2 s, orira 12.1 -> 1.4 s, both reduced accuracy -> OPTIMAL; BRISK_LPROWSTOP=0: off) */
    int rowpend = -1; double *rkx = NULL, *rks = NULL, *rkz = NULL, *rkw = NULL, *rky = NULL, rkv[5] = { 0 };
    /* (1 December 2026) for a point that goes to a crossover (LpIpmOpts.xo_extra): after convergence the method goes on while
     * an iteration divides the error by ten at least, xo_extra iterations at most. At the tolerance the complementary pairs
     * are not yet separated (products of the order of the gap, a variable and its reduced cost both of the order of its
     * square root), and the crossover takes its basis and its bounds from them; the method's last iterations converge fast,
     * so one or two more separate them for a small part of the method's time. parallel_rows-02 (LP of the outside benchmark
     * of 30 November 2026): 11 iterations to a gap of 5.5e-9, then 1,459 pushes that left 173 primal and 918 dual
     * infeasibilities and 1,813 simplex iterations (2.0 s); a 12th iteration (gap 8.2e-15), 523 pushes, 3 and 2
     * infeasibilities, 10 iterations (0.3 s). The converged point is kept (xk...) and returned when an extra iteration
     * loses ground or fails */
    const int xo_k = opt->xo_extra > 0 ? opt->xo_extra : 0;
    int xop = -1; double xoerr = 0, *xkx = NULL, *xks = NULL, *xkz = NULL, *xkw = NULL, *xky = NULL, xkv[5] = { 0 };
    /* (10 November 2026; on by default) the starting point's two solves without a factorization when the
     * factorization is heavy (the gate of the iterations without one, below): conjugate gradients preconditioned by the diagonal
     * within the same counted budget, to 1e-6; missed: factorized and solved as before. The start's factorization was 20.8 of
     * the 241.5 s of the outside benchmark's production LP of 60,000 columns, where Gurobi's barrier factorizes nothing before
     * its 15th iteration. The interior-point method alone on the 158 LPs that judged the iterations without a factorization:
     * 0.993, the same iteration count on every one; heldout2_redundant_active_rows_6480 4.18 -> 1.35 s, production LP of 25,000
     * columns 19.76 -> 18.41 s. The path depends on counted work only: the same bits at any thread count */
    int sjac = 0; long sjk = 0;
    {
        { const char *e_ = getenv("BRISK_LPJAC"); if (e_ && atoi(e_) == 0) S->jac_off = 1; }     /* (a test: 0, every iteration factorizes) */
        if ((!S->bord || lp_jacbord()) && S->sc && !S->jac_off) {
            const double ff = schol_flops(S->sc), mv = 4.0 * (double)S->Ap[n] + 2.0 * (m + n);
            if (ff > 2000.0 * mv && 0.5 * ff / (LP_PCG_W * mv) >= 20) {
                if (!S->jd) S->jd = xm(sizeof(double) * (size_t)(m + 1));
                for (int i = 0; i < m; i++) S->jd[i] = S->pdreg > 0 ? S->pdd + (S->dreg ? S->dreg[i] : 0.0) : 0.0;
                for (int j = 0; j < n; j++) { const double t = S->theta[j]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) S->jd[S->Ai[p]] += t * S->Ax[p] * S->Ax[p]; }
                for (int i = 0; i < m; i++) S->jd[i] = S->jd[i] > 0 ? 1.0 / S->jd[i] : 1.0;
                S->jac = 1; S->jac_cg0 = S->ncg; S->jac_cap = (long)fmin(1e9, 0.5 * ff / (LP_PCG_W * mv));
                sjac = 1; sjk = S->jac_cap;
            }
        }
    }
    for (int satt = 0; satt < 2; satt++) {
    if (!sjac && ne_factor(S)) {
        if (S->fstop) { status = 6; snprintf(info->why, sizeof info->why, "stopped during the first factorization"); goto done; }
        status = 4; snprintf(info->why, sizeof info->why, "the first factorization failed"); goto done;
    }
    const double stol = sjac ? 1e-6 : 1e-10; const int scg = sjac ? (int)fmin(1e8, (double)sjk) : 20;
    S->worst = 0;
    {
        #define LPSB(j) (S->bd[j] && !(ufar && ufar[j]))     /* (bounded in the start's sense) */
        for (int j = 0; j < n; j++) x[j] = LPSB(j) ? 0.5 * S->u[j] : 0.0;
        A_mul(S, x, rb);
        for (int i = 0; i < m; i++) rb[i] = S->b[i] - rb[i];
        kkt_solve(S, zr, rb, dx, dy, stol, scg);                 /* the least-norm correction: A dx = b - A x */
        for (int j = 0; j < n; j++) { x[j] += dx[j]; s[j] = S->bd[j] ? S->u[j] - x[j] : 0.0; }
        /* (8 November 2026) the start's least-squares y with the free
         * columns' dual equations weighted as the iterations weight them (their proximal weight, 1e6; BRISK_LPFREESTARTW=w),
         * at the cost of one more factorization. A free column has no z: its equation a_j'y = c_j is an equality, which the
         * start should meet, so that the misfit of the least squares goes to the z of the other columns, which the shifts
         * below then make positive and balanced. With the weight 1 of the least-norm x the misfit stayed in the free
         * columns' residuals, which no z holds and the shifts ignore (they run over the bounded columns only). Where the
         * objective lies on the free columns (c = 0 elsewhere) the other columns' z were then only the least-squares
         * remainders: ns1631475 (LP; 211 free columns, every cost on them) started at mu 1.2e-5 with x about 0.6, z about
         * 3e-5 and the free columns' residuals up to 9e-3; the first directions had to remove those residuals through dy,
         * which moved the bounded columns' z by some 300 times their size (steps of 0.005-0.1), the free columns took the
         * primal side (|x_f| 0.04 -> 420, c'x -4.3e4), the weights x/z spread over ten orders of magnitude and the
         * factorization replaced the pivots of dependent rows (the dense columns' bordered solve's residual 5.6e9 at
         * iteration 2); 31 iterations, the free columns split, 27 more: 2.6 s. With the equations weighted: z about 0.1,
         * mu 5e-2, 20 iterations, no row reordered for the dense columns, pivots replaced only in the last two, 0.97 s. Tried and dropped: the dual shift over -|r_j| as in the
         * split form's start (one column's residual sets the shift of all: neos-4413714-turia, LP, 1 free column, 39 -> 51
         * iterations), and the primal parts as well (ns1760995, LP, 8 -> 43 s); the weight in the start's only factorization,
         * the least-norm x weighted too (no extra factorization; ns1760995 8 -> 48 s, neos-5041822-cockle 8 -> 15 s) */
        static double fsw = -1; if (fsw < 0) { const char *e_ = getenv("BRISK_LPFREESTARTW"); fsw = e_ ? atof(e_) : 1e6; }
        /* (15 November 2026) only when every cost lies on the
         * free columns: the bounded columns' z are then the least squares' remainders alone, and the misfit the free columns keep
         * is all the start's duals hold (ns1631475: the free columns' dual residuals 9.4e-3 against a mean |z| of 2.4e-5 elsewhere).
         * Where the other columns have costs their z carry the objective and the start is centred without it: the losses of the
         * weighting on all LPs with free columns were such LPs (hgms62 9.5 -> 11.5 s, ns1760995 9.6 -> 11.0 s by the default route;
         * their residuals 0.31 and 29 against mean |z| 0.07 and 0.11, with costs up to 1 off the free columns), as was
         * ns1644855 (no cost on its free columns) */
        int fsall = 0;
        if (S->nfree > 0) { int anyc = 0; fsall = 1;
            for (int j = 0; j < n && fsall; j++) if (S->c[j] != 0) { anyc = 1; if (!S->fr[j]) fsall = 0; }
            fsall = fsall && anyc; }
        if (fsall && S->nfree > 0) {
            if (verbose > 1) printf("     (the start's least squares with the %d free columns weighted as the iterations weight them%s)\n", S->nfree, fsall ? ": every cost lies on them" : "");
            for (int j = 0; j < S->nfree; j++) S->theta[j] = fsw;
            if (ne_factor(S)) {
                if (S->fstop) { status = 6; snprintf(info->why, sizeof info->why, "stopped during the first factorization"); goto done; }
                status = 4; snprintf(info->why, sizeof info->why, "the first factorization failed"); goto done;
            }
        }
        kkt_solve(S, S->c, zm, dx, y, stol, scg);                /* A Theta (A'y - c) = 0 */
        if (sjac && !(S->worst <= stol)) {      /* (the start's solves without a factorization missed: factorized, solved again) */
            if (verbose > 1) printf("     (the start's solves without a factorization reached %.1e, not %.1e: factorized)\n", S->worst, stol);
            S->jac = 0; sjac = 0; continue;
        }
        if (sjac && verbose > 1) printf("     (the start without a factorization: %ld steps of the conjugate gradients)\n", S->ncg - S->jac_cg0);
        for (int j = 0; j < n; j++) { const double r = -dx[j] / S->theta[j]; if (S->fr[j]) { z[j] = 0; w[j] = 0; } else if (LPSB(j)) { z[j] = 0.5 * r; w[j] = -0.5 * r; } else { z[j] = r; w[j] = 0; } }
        if (getenv("BRISK_LPFREESTARTDBG") && S->nfree > 0) {   /* (15 November 2026, a diagnostic) the free columns' dual residuals against the other columns' z */
            double rf = 0, zs = 0, cf = 0, cb = 0; int nb_ = 0;
            for (int j = 0; j < n; j++) { const double r = -dx[j] / S->theta[j];
                if (S->fr[j]) { rf = fmax(rf, fabs(r)); cf = fmax(cf, fabs(S->c[j])); } else { zs += fabs(r); nb_++; cb = fmax(cb, fabs(S->c[j])); } }
            fprintf(stderr, "   [the start: free columns %d, their largest dual residual %.2e; the other columns' mean |z| %.2e; largest |c| free %.2e, other %.2e]\n", S->nfree, rf, nb_ ? zs / nb_ : 0, cf, cb);
        }
        double xmin = 1e300, zmin = 1e300;
        for (int j = 0; j < n; j++) { if (S->fr[j]) continue; xmin = fmin(xmin, x[j]); zmin = fmin(zmin, z[j]); if (LPSB(j)) { xmin = fmin(xmin, s[j]); zmin = fmin(zmin, w[j]); } }
        double dxs = fmax(-1.5 * xmin, 0.0), dzs = fmax(-1.5 * zmin, 0.0);
        double xz_ = 0, sx = 0, sz = 0;
        for (int j = 0; j < n; j++) {
            if (S->fr[j]) continue;
            const double dxj = dxs;
            x[j] += dxj; z[j] += dzs; xz_ += x[j] * z[j]; sx += x[j]; sz += z[j];
            if (LPSB(j)) { s[j] += dxj; w[j] += dzs; xz_ += s[j] * w[j]; sx += s[j]; sz += w[j]; }
        }
        double dx3 = sz > 0 ? 0.5 * xz_ / sz : 0.0, dz3 = sx > 0 ? 0.5 * xz_ / sx : 0.0;
        if (!(dx3 > 1e-8)) dx3 = fmax(dx3, 1e-2);         /* (a start at zero: push inside) */
        if (!(dz3 > 1e-8)) dz3 = fmax(dz3, 1e-2);
        { const char *e_ = getenv("BRISK_LPSTARTK"); double kx_ = 1, kz_ = 1; if (e_) { sscanf(e_, "%lf,%lf", &kx_, &kz_); dx3 = kx_ * (dxs + dx3) - dxs; dz3 = kz_ * (dzs + dz3) - dzs; } }   /* (a test: the whole shifts times constants) */
        if (getenv("BRISK_LPDBG")) printf("   [start: shifts %.3e %.3e then %.3e %.3e; mean x %.3e, mean z %.3e]\n", dxs, dzs, dx3, dz3, sx / fmax(1, n), sz / fmax(1, n));
        for (int j = 0; j < n; j++) { if (S->fr[j]) continue; const double d3 = dx3; x[j] += d3; z[j] += dz3; if (LPSB(j)) { s[j] += d3; w[j] += dz3; } }
        /* (a test, 1 December 2026; BRISK_LPSTARTNB="kappa,rho") a bounded column whose box is narrower than kappa times the
         * primal shift starts inside its box: the least-squares value kept within [rho u, (1 - rho) u], s = u - x. The common
         * shift puts x and s of such a column far outside the box (x + s = u + 2 shift) */
        { static double nbk = -1, nbr = 0.25; static int nbc = 0, nbs = 0; if (nbk < 0) { nbk = 0; if (getenv("BRISK_LPSTARTNB")) sscanf(getenv("BRISK_LPSTARTNB"), "%lf,%lf,%d,%d", &nbk, &nbr, &nbc, &nbs); }     /* (the fourth value 1: only columns with one entry, the slacks of ranged rows) */
          if (nbk > 0) { const double dl = dxs + dx3; int nn_ = 0, nb_ = 0;
              double mu_ = 0; long nm_ = 0;       /* (the mean product of the other columns: the narrow ones' multipliers lifted to it, z and w by the same amount, with nbc) */
              #define LPNB(j) (LPSB(j) && S->u[j] < nbk * dl && (!nbs || S->Ap[(j) + 1] - S->Ap[j] == 1))
              for (int j = 0; j < n; j++) { if (S->fr[j]) continue; if (LPNB(j)) continue; mu_ += x[j] * z[j]; nm_++; if (LPSB(j)) { mu_ += s[j] * w[j]; nm_++; } }
              mu_ = nm_ ? mu_ / nm_ : 0;
              for (int j = 0; j < n; j++) { if (S->fr[j] || !LPSB(j)) continue; nb_++;
                  if (!LPNB(j)) continue;
                  const double u_ = S->u[j], xl = x[j] - dl; nn_++;
                  x[j] = fmin(fmax(xl, nbr * u_), (1.0 - nbr) * u_); s[j] = u_ - x[j];
                  if (nbc && mu_ > 0) { const double d_ = fmax(mu_ / x[j] - z[j], mu_ / s[j] - w[j]); if (d_ > 0) { z[j] += d_; w[j] += d_; } } }
              if (verbose > 1) printf("     (the start: %d of %d bounded columns narrower than %.3g times the shift %.3e start inside their boxes)\n", nn_, nb_, nbk, dl); } }
        #undef LPNB
        /* (a test, 24 November 2026; BRISK_LPSTART="xi,zeta") a constant start in the scaled space, as Gurobi's barrier takes on LPs with
         * positive costs: x = xi (at most half the bound), zero multipliers, z - w = c with z and w at least zeta */
        if (getenv("BRISK_LPSTART")) { double xi = 1, ze = 1; int md = 0, sl = 0; sscanf(getenv("BRISK_LPSTART"), "%lf,%lf,%d,%d", &xi, &ze, &md, &sl);
            int ok_ = 1;
            if (md == 2 || md == 3) { int nc_ = 0, nn_ = 0;          /* (mode 2: only where nine in ten columns carry a cost and zero multipliers are dual feasible) */
                for (int j = 0; j < n; j++) { if (S->fr[j]) { if (S->c[j] != 0) ok_ = 0; continue; } nn_++; if (S->c[j] != 0) nc_++; if (!LPSB(j) && S->c[j] < 0) ok_ = 0; }
                if (nc_ < 0.9 * nn_) ok_ = 0;
                int ns_ = 0; for (int j = 0; j < n; j++) if (!S->fr[j] && S->c[j] == 0 && S->Ap[j + 1] - S->Ap[j] == 1) ns_++;   /* (rows with a slack) */
                if (md == 3 && 2 * ns_ > m) ok_ = 0;
                md = 0;
                if (verbose > 1 || getenv("BRISK_LPSTARTDBG")) { int nu_ = 0, nf_ = 0, n1_ = 0; for (int j = 0; j < n; j++) { if (S->fr[j]) nf_++; else if (LPSB(j)) nu_++; if (S->Ap[j + 1] - S->Ap[j] == 1) n1_++; }
                    fprintf(stderr, "     (the constant start with zero multipliers: %s; %d of %d rows have a slack, %d of %d columns a cost; %d free, %d with upper bounds, %d of one entry)\n", ok_ ? "taken" : "not taken", ns_, m, nc_, nn_, nf_, nu_, n1_); } }
            if (ok_) for (int i = 0; i < m; i++) y[i] = 0;
            if (ok_) for (int j = 0; j < n; j++) { if (S->fr[j]) continue; const double cj = S->c[j];
                if (LPSB(j)) { x[j] = md ? xi : fmin(xi, 0.5 * S->u[j]); s[j] = md ? xi : S->u[j] - x[j]; z[j] = fmax(cj, 0.0) + ze; w[j] = fmax(-cj, 0.0) + ze; }
                else { x[j] = xi; z[j] = fmax(cj, ze); } }
            /* (a test, 2 December 2026: the fourth value 1) a row's slack (a column of one entry and no cost, one bound) takes
             * what its row leaves at the constant x, when that is more than the constant: the row then holds at the start,
             * where the slack at the constant had to grow by the row's length (the covering rows of the osa LPs) */
            if (ok_ && sl) { A_mul(S, x, rb);
                for (int j = 0; j < n; j++) { if (S->fr[j] || LPSB(j) || S->c[j] != 0 || S->Ap[j + 1] - S->Ap[j] != 1) continue;
                    const int i = S->Ai[S->Ap[j]]; const double a = S->Ax[S->Ap[j]], v = (S->b[i] - (rb[i] - a * x[j])) / a;
                    if (v > x[j]) { z[j] = z[j] * x[j] / v; rb[i] += a * (v - x[j]); x[j] = v; } } } }
        /* (a far bound: s = u - x, its multiplier w so that s w = x z, the product of its lower bound) */
        if (ufar) for (int j = 0; j < n; j++) if (ufar[j]) { s[j] = S->u[j] - x[j]; w[j] = x[j] * z[j] / s[j]; }
        #undef LPSB
    }
    break;
    }
    const double nb0 = nrminf(m, b0), nc0 = nrminf(n, c0);
    double bcp[3] = { 1e300, 1e300, 1e300 };
    double mu0 = -1, best = 1e300, bestp = 1e300, bestd = 1e300, objmx = 0, err0 = -1; int nstall = 0, nstalld = 0, nsafe = 0;
    const double frth = getenv("BRISK_LPFREETH") ? atof(getenv("BRISK_LPFREETH")) : 1e6;
    double frw = frth;     /* (the free columns' weight now: raised at a stall, below) */
    double fl_ef = -1, fl_ad = 0, thf_eff = frth; int nfloor = 0, nstallb = 0;   /* (BRISK_LPSTALLC=4: the free columns' dual residual at the last iteration, the dual step taken since, the free columns' weight in effect; iterations in a row on the floor) */
    /* (7 November 2026; ISSUES 843) BRISK_LPGRBTOL=1: the primal and dual infeasibility measured on the scaled problem the
     * method works on (the residuals' largest entries relative to 1 + the largest |b| and |c| there), as Gurobi's barrier
     * measures them on its presolved and scaled model; by default on the problem before the scaling */
    const int grbt = (brisk_lpgrbtol() & LPGRB_IPM) != 0;
    const double nbs = grbt ? nrminf(m, S->b) : 0.0, ncs = grbt ? nrminf(n, S->c) : 0.0;
    if (verbose > 1) printf("  it      pobj             dobj         pinf     dinf     gap      mu      alp_p alp_d sigma  cg  solres tiny\n");
    double tab_step = 0;   /* (3 November 2026: the default log's iteration table, brisk_itab_row: the last step's length) */
    tph3 = lp_time();
    int ncomp0 = 0; for (int j = 0; j < n; j++) if (!S->fr[j]) ncomp0 += 1 + (S->bd[j] != 0);
    if (!S->vpart) S->vpart = xm(sizeof(double) * (4 * ((size_t)n / LPV_CH + 2)));     /* (2 doubles and 4 ints a chunk for the blocking search) */
    S->qdloop = 1;
    for (it = 0; ; it++) {
        /* ---- residuals (scaled problem) and the errors of the problem as given */
        A_mul(S, x, rb);
        for (int i = 0; i < m; i++) rb[i] = S->b[i] - rb[i];
        At_mul(S, y, rc);
        double mu = 0; const int ncomp = ncomp0;
        LPV_SUM(mu, rc[j] = S->c[j] - rc[j] - z[j] + w[j];
            if (S->fr[j]) continue;
            v += x[j] * z[j];
            if (S->bd[j]) { ru[j] = S->u[j] - x[j] - s[j]; v += s[j] * w[j]; });
        mu /= fmax(ncomp, 1);
        if (mu0 < 0) mu0 = mu;
        double ep = 0, ed = 0, pobj = 0, dobj = 0;
        for (int i = 0; i < m; i++) { const double v = fabs(rb[i]) * bsc / S->rs[i]; if (v > ep) ep = v; dobj += S->b[i] * y[i]; }
        if (n < LPV_MIN)
        for (int j = 0; j < n; j++) {
            const double v = fabs(rc[j]) * csc / S->cs[j]; if (v > ed) ed = v;
            pobj += S->c[j] * x[j];
            if (S->bd[j]) { const double q = fabs(ru[j]) * bsc * S->cs[j]; if (q > ep) ep = q; dobj -= S->u[j] * w[j]; }
        }
        else {
            #pragma omp parallel for schedule(static) reduction(max:ed, ep) if (lpv_par(S))
            for (int j = 0; j < n; j++) {
                const double v = fabs(rc[j]) * csc / S->cs[j]; if (v > ed) ed = v;
                if (S->bd[j]) { const double q = fabs(ru[j]) * bsc * S->cs[j]; if (q > ep) ep = q; }
            }
            LPV_SUM(pobj, v += S->c[j] * x[j]);
            double du = 0; LPV_SUM(du, if (S->bd[j]) v += S->u[j] * w[j]);
            dobj -= du;
        }
        pobj *= bsc * csc; dobj *= bsc * csc;
        /* (22 October 2026, the night) the gap against the objective as given, c'x + objoff: the standard form drops the
         * constant of the columns shifted to their bounds, and relative to the rest the gap test could be 35,000 times
         * too lenient (supportcase42 (LP): an objective of 7.34 and a standard form's of -2.6e5; its result 1e-4 off) */
        double eps_ = 0, eds_ = 0;
        if (grbt) {
            for (int i = 0; i < m; i++) eps_ = fmax(eps_, fabs(rb[i]));
            for (int j = 0; j < n; j++) { eds_ = fmax(eds_, fabs(rc[j])); if (S->bd[j]) eps_ = fmax(eps_, fabs(ru[j])); }
        }
        const double e_p = grbt ? eps_ / (1.0 + nbs) : ep / (1.0 + nb0), e_d = grbt ? eds_ / (1.0 + ncs) : ed / (1.0 + nc0), e_g = fabs(pobj - dobj) / (1.0 + fabs(pobj + opt->objoff));
        const double err = fmax(fmax(e_p, e_d), e_g);
        /* (8 November 2026; ISSUES 843) the measures that steer the method (the stall counts, the free columns' weight and its
         * floor test, the progress gates, the centering step's choice) stay those of the problem before the scaling, on which
         * they were set; BRISK_LPGRBTOL's scaled measure (4) decides only the stop, the best iterate and what is reported.
         * With the scaled measure steering as well, minutedispatchstrategy (LP) lost its free columns' weight raise at
         * iteration 7: its gate (the error a hundredfold below its first value) never opened, the first error on the scaled
         * problem being 2.2 (7.1e3 before the scaling) and the gap near 1; the dual infeasibility then stood at 1e-6 until
         * the stall ended the attempt (111 iterations, the SOCP solver: 0.94 -> 5.9 s in the default route) */
        const double s_p = ep / (1.0 + nb0), s_d = ed / (1.0 + nc0), errs = grbt ? fmax(fmax(s_p, s_d), e_g) : err;
        info->pobj = pobj; info->dobj = dobj; info->pinf = e_p; info->dinf = e_d; info->gap = e_g; info->iters = it;
        brisk_itab_row(it, pobj + opt->objoff, dobj + opt->objoff, e_p, e_d, e_g, mu, tab_step);
        if (verbose > 1 && it == 0) printf("%4d %+.9e %+.9e %8.1e %8.1e %8.1e %8.1e\n", it, pobj, dobj, e_p, e_d, e_g, mu);
        if (opt && opt->iter_cb) {
            /* (3 December 2026) with the two objectives, their first-order corrections for the residuals: c'x + y'rb - w'ru
             * and b'y - u'w + x'rc, which differ by the complementarity x'z + s'w exactly; where they are far from the
             * objectives themselves, the point's infeasibility still moves the objective (the race's pause, simplex.c) */
            double cp_ = 0, cd_ = 0;
            for (int i = 0; i < m; i++) cp_ += rb[i] * y[i];
            for (int j = 0; j < n; j++) { cd_ += rc[j] * x[j]; if (S->bd[j]) cp_ -= ru[j] * w[j]; }
            cp_ *= bsc * csc; cd_ *= bsc * csc;
            const double sg_ = opt->objneg ? -1.0 : 1.0, o_ = opt->objoff, a_ = opt->objadd;
            opt->iter_cb(opt->iter_ctx, it, pobj, fmax(e_p, fmax(e_d, e_g)), sg_ * (pobj + o_) + a_, sg_ * (dobj + o_) + a_, sg_ * (pobj + cp_ + o_) + a_, sg_ * (dobj + cd_ + o_) + a_);
        }   /* (the race's log) */
        if (getenv("BRISK_LPDBG")) {
            int im = 0; double vm = 0; for (int i = 0; i < m; i++) { const double v = fabs(rb[i]) / S->rs[i]; if (v > vm) { vm = v; im = i; } }
            double sa = 0, xm_ = 0, ym = nrminf(m, y); for (int j = 0; j < n; j++) { xm_ = fmax(xm_, fabs(x[j])); for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) if (S->Ai[p] == im) sa += fabs(S->Ax[p] * x[j]); }
            printf("     [dbg: worst row %d: rb %.2e (scaled; max scaled %.2e), rs %.2e, sum|a x| %.2e, b %.2e; max|x| %.2e max|y| %.2e]\n", im, rb[im], nrminf(m, rb), S->rs[im], sa, S->b[im], xm_, ym);
        }
        if (!isfinite(pobj) || !isfinite(dobj) || !isfinite(mu) || !isfinite(ep) || !isfinite(ed)) { status = 4; snprintf(info->why, sizeof info->why, "not finite"); break; }
        /* (7 November 2026) converged by the norms (the primal residual relative to the largest |b|) and also row by row: each
         * row's residual within the tolerance of the row's own scale, 1 + |b_i| + sum_j |a_ij x_j|, the measure of the check
         * on the problem as read (lp_rowviol_act: a point above 1e-6 there is "solved to reduced accuracy"). By the norms
         * alone a row of small activity kept a residual of the tolerance times the largest |b|: 8div-n59k12 (LP; |b| up to
         * 1.75e6) stopped after 11 iterations with a row sum_k x_k - y = 0 off by 4.0e-6 (its errors 1.8e-11), was called
         * solved to reduced accuracy, and the default route waited 27 s for the dual simplex method; one more iteration
         * gives 7.7e-11. At most rowk (5) more iterations; if they do not reach it, the point converged by the norms is
         * returned as before. BRISK_LPROWSTOP=k: k iterations at most (5 by default; 0: the test by the norms alone) */
        if (xop >= 0 && !(err <= 0.1 * xoerr)) {      /* (an extra iteration for the crossover that was not a fast one: the better of the two points) */
            if (!(err <= xoerr)) {
                memcpy(x, xkx, sizeof(double) * n); memcpy(s, xks, sizeof(double) * n); memcpy(z, xkz, sizeof(double) * n); memcpy(w, xkw, sizeof(double) * n); memcpy(y, xky, sizeof(double) * m);
                info->pobj = xkv[0]; info->dobj = xkv[1]; info->pinf = xkv[2]; info->dinf = xkv[3]; info->gap = xkv[4];
            }
            xop = -2; status = 0; break;
        }
        if (rowpend >= 0 && it - rowpend >= rowk && !(err <= tol)) { status = 7; break; }   /* (the extra iterations lost the norms' convergence) */
        if (err <= tol && rowk > 0) {
            double *ra_ = xm(sizeof(double) * ((size_t)m + 1)), erow = 0;
            for (int i = 0; i < m; i++) ra_[i] = S->rs[i] / bsc + fabs(S->b[i]);
            for (int j = 0; j < n; j++) { const double xj = fabs(x[j]); if (xj > 0) for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) ra_[S->Ai[p]] += fabs(S->Ax[p]) * xj; }
            for (int i = 0; i < m; i++) { const double v = fabs(rb[i]) / ra_[i]; if (v > erow) erow = v; }
            free(ra_);
            if (verbose > 1 && (erow > tol || rowpend >= 0)) printf("  the rows' residuals relative to their own scale: %.1e%s\n", erow, erow > tol ? " (above the tolerance: more iterations)" : "");
            if (erow > tol && (rowpend < 0 || it - rowpend < rowk)) {
                if (rowpend < 0) {
                    rowpend = it;
                    rkx = xm(sizeof(double) * (n + 1)); rks = xm(sizeof(double) * (n + 1)); rkz = xm(sizeof(double) * (n + 1)); rkw = xm(sizeof(double) * (n + 1)); rky = xm(sizeof(double) * (m + 1));
                    memcpy(rkx, x, sizeof(double) * n); memcpy(rks, s, sizeof(double) * n); memcpy(rkz, z, sizeof(double) * n); memcpy(rkw, w, sizeof(double) * n); memcpy(rky, y, sizeof(double) * m);
                    rkv[0] = pobj; rkv[1] = dobj; rkv[2] = e_p; rkv[3] = e_d; rkv[4] = e_g;
                }
            } else if (erow > tol) { status = 7; break; }    /* (the extra iterations did not reach it: the point kept, below) */
            else { if (xo_k > 0 && xop == -1) {       /* (the pairs not yet separated at the first converged point: none, no extra iteration) */
                    long nu_ = 0; for (int j = 0; j < n; j++) { if (S->fr[j]) continue; if (x[j] < 1e2 * z[j] && z[j] < 1e2 * x[j]) nu_++; if (S->bd[j] && s[j] < 1e2 * w[j] && w[j] < 1e2 * s[j]) nu_++; }
                    if (getenv("BRISK_LPDBG")) printf("   [converged at iteration %d: %ld complementary pairs within a factor 100 of each other]\n", it, nu_);
                    if (nu_ == 0) xop = -3; }
                if (xo_k > 0 && (xop == -1 ? 1 : xop >= 0 && it - xop < xo_k) && err > 1e-5 * tol) {
                    if (!xkx) { xkx = xm(sizeof(double) * (n + 1)); xks = xm(sizeof(double) * (n + 1)); xkz = xm(sizeof(double) * (n + 1)); xkw = xm(sizeof(double) * (n + 1)); xky = xm(sizeof(double) * (m + 1)); }
                    memcpy(xkx, x, sizeof(double) * n); memcpy(xks, s, sizeof(double) * n); memcpy(xkz, z, sizeof(double) * n); memcpy(xkw, w, sizeof(double) * n); memcpy(xky, y, sizeof(double) * m);
                    xkv[0] = pobj; xkv[1] = dobj; xkv[2] = e_p; xkv[3] = e_d; xkv[4] = e_g; xoerr = err; if (xop < 0) xop = it;
                } else { xop = -2; status = 0; break; } }
        } else if (err <= tol) { if (xo_k > 0 && xop == -1) {       /* (the pairs not yet separated at the first converged point: none, no extra iteration) */
                    long nu_ = 0; for (int j = 0; j < n; j++) { if (S->fr[j]) continue; if (x[j] < 1e2 * z[j] && z[j] < 1e2 * x[j]) nu_++; if (S->bd[j] && s[j] < 1e2 * w[j] && w[j] < 1e2 * s[j]) nu_++; }
                    if (getenv("BRISK_LPDBG")) printf("   [converged at iteration %d: %ld complementary pairs within a factor 100 of each other]\n", it, nu_);
                    if (nu_ == 0) xop = -3; }
                if (xo_k > 0 && (xop == -1 ? 1 : xop >= 0 && it - xop < xo_k) && err > 1e-5 * tol) {
                    if (!xkx) { xkx = xm(sizeof(double) * (n + 1)); xks = xm(sizeof(double) * (n + 1)); xkz = xm(sizeof(double) * (n + 1)); xkw = xm(sizeof(double) * (n + 1)); xky = xm(sizeof(double) * (m + 1)); }
                    memcpy(xkx, x, sizeof(double) * n); memcpy(xks, s, sizeof(double) * n); memcpy(xkz, z, sizeof(double) * n); memcpy(xkw, w, sizeof(double) * n); memcpy(xky, y, sizeof(double) * m);
                    xkv[0] = pobj; xkv[1] = dobj; xkv[2] = e_p; xkv[3] = e_d; xkv[4] = e_g; xoerr = err; if (xop < 0) xop = it;
                } else { xop = -2; status = 0; break; } }
        blast = err;
        if (err < bsave && isfinite(err)) {
            if (!xb) { xb = xm(sizeof(double) * (n + 1)); sb = xm(sizeof(double) * (n + 1)); zb = xm(sizeof(double) * (n + 1)); wb = xm(sizeof(double) * (n + 1)); yb = xm(sizeof(double) * (m + 1)); }
            memcpy(xb, x, sizeof(double) * n); memcpy(sb, s, sizeof(double) * n); memcpy(zb, z, sizeof(double) * n); memcpy(wb, w, sizeof(double) * n); memcpy(yb, y, sizeof(double) * m);
            bsave = err; bv[0] = pobj; bv[1] = dobj; bv[2] = e_p; bv[3] = e_d; bv[4] = e_g; bv[5] = it;
        }
        if (it >= maxit) { status = 3; snprintf(info->why, sizeof info->why, "iteration limit"); break; }
        if (opt->timelimit > 0 && lp_time() - t0 > opt->timelimit) { status = 6; break; }
        /* 18 October 2026 (LP/SOCP): a factorization that would end past the time limit is not started (its time from
         * the last ones, the first one's from its flops at 5e10 a second): the factorization does not look at the
         * clock, and a run with -timelimit 400 ended at 639 s */
        /* (1 December 2026: the test is made where a factorization starts, below: an iteration whose solves go without a
         * factorization was refused by it. degenerate_cover-16, LP of the outside benchmark of 30 November 2026, 1.47e12
         * flops a factorization: with a limit of 23 s "time limit" after 2.7 s and no iteration, where the method ends
         * in 4 iterations and 3.2 s without one factorization) */
        if (brisk_flag_get(opt->stop)) { status = 6; break; }
        /* divergence or stall: the caller's homogeneous model decides (infeasible or unbounded problems) */
        if (err0 < 0) err0 = errs;
        /* (5 November 2026, BRISK_LPSTALLC=1) progress is measured on
         * max(pinf, dinf, min(gap, the complementarity x'z + s'w relative to the largest objective of the run)) instead of the
         * relative gap alone: both the gap and the complementarity relative to the present objective are pinned near 1 while
         * the objective itself is still on its way from far away (they are measured against it), although every part falls. nb10tb (LP, its dual form, 15,122 free columns): the
         * objective's parts c_f'x_f and c_n'x_n of -1.3e11 and +1.2e11 cancel towards an optimum of -1.3e10; from iteration 10
         * to 35 the gap stayed at 1.0-6.1 while pinf fell from 2.2 to 1.7e-5, dinf from 1.7 to 1.8e-4 and mu from 7e-3 to
         * 3e-6, and the test read 25 iterations without progress: the attempt was abandoned, the retries failed the same way
         * (the normal equations' attempt with the free columns split survives the same plateau by a margin of one iteration).
         * An infeasible problem keeps its stall: there pinf or dinf stays */
        double errp = errs;
        {   static int stc = -1; if (stc < 0) { const char *e_ = getenv("BRISK_LPSTALLC"); stc = e_ ? atoi(e_) : -1; }
            if (stc == 1) {
                double cpl = 0; LPV_SUM(cpl, if (S->fr[j]) continue; v += x[j] * z[j]; if (S->bd[j]) v += s[j] * w[j];);
                objmx = fmax(objmx, fmax(fabs(pobj + opt->objoff), fabs(dobj + opt->objoff)));
                const double e_c = cpl * bsc * csc / (1.0 + objmx);
                errp = fmax(fmax(s_p, s_d), fmin(e_g, e_c));
            } }
        if (errs < 0.9 * best) best = errs;
        /* (5 November 2026, ISSUES 833) progress counted error by error (BRISK_LPSTALLC=3, the default; 2: this alone; 0: the
         * largest error, as before): an iteration progresses when one of the errors still above the tolerance (the primal
         * and dual infeasibilities, the relative gap) reaches a tenth below its own best. The largest of the three can stand
         * still while the method progresses: the relative gap while the objective travels from a far starting point (on
         * shs1014, LP, it stayed at 3-7 for 20 iterations while the objective went from 1e8 to 3e4 and the primal infeasibility
         * fell from 0.1 to 1e-7), the infeasibilities at the floor of the solves while the gap closes. With the largest error
         * those iterations read as a stall and raised the free columns' weight to 1e12 (shs1014: 95 iterations, each with
         * tens of conjugate-gradient steps). With 3 the free columns' weight is raised, and at its largest the columns
         * split, only after four (five) iterations in which the dual infeasibility, still above the tolerance, has not
         * reached a tenth below its best: the proximal term of the free columns floors a dual residual (rho |dx_free|), so
         * that is the stall it answers. (The measure of BRISK_LPSTALLC=1, the complementarity relative to the largest
         * objective of the run, ignored the gap when the run started far: shs1014 with the exact free columns stopped at a
         * gap of 8.8e-7 for "no progress" while the gap halved each iteration.) */
        int sprog = errp < 0.9 * bestp;
        static int stc2 = -1; if (stc2 < 0) { const char *e_ = getenv("BRISK_LPSTALLC"); stc2 = e_ ? atoi(e_) : 4; /* (mode 4 by default since 7 November 2026: the default route, 23 problem LPs 0.913 of the time (shs1014 75.6 -> 15.9 s, hgms62 11.7 -> 9.9 s), 40 fresh held-out LPs 1.024 (the same total), 40 development LPs 1.016 (minutedispatchstrategy 0.69 -> 1.15 s); BRISK_LPSTALLC=0: the old rule. Before: off, 7 November 2026, gasprod2-2, LP, 1.1 -> 5.4 s and minutedispatchstrategy 0.75 -> 1.09 s in the default route; shs1014 67 -> 13 s, hgms62 11.6 -> 9.3 s with it; BRISK_LPSTALLC=3: on; 4: on, with the free columns' weight raised by the floor test below instead) */ stc2 = stc2 >= 2 && stc2 <= 4 ? stc2 : 0; }
        /* (7 November 2026, BRISK_LPSTALLC=4) the proximal term's floor on the free columns' dual residual, measured where it
         * acts: a step of dual length a_d leaves the free columns' residual at (1 - a_d) r_f - a_d rho dx_f (rho = 1 / their
         * weight), so the floor is there when r_f, above the tolerance and the largest part of the dual infeasibility, falls by
         * less than half of what the step promised, 1 - a_d / 2, in two iterations in a row. Then the weight is raised a
         * hundredfold over the one in effect (the larger of the weight and a ten-thousandth of the other columns' largest).
         * Only above the dual tolerance: the floor shows in the gap too (b'y - c'x holds x_f' r_f: minutedispatchstrategy from
         * iteration 20, the gap 6.8e-5, all of it x_f' r_f, the free columns' residual 8.7e-11), but a raise there, at mu
         * 2e-12, broke the steps the same way (0.008 for eight iterations, 36 iterations in all; tried and dropped).
         * The stall count of 3 (four iterations without a tenth below the best dual infeasibility) waits for a stall, and a
         * late raise breaks the steps: minutedispatchstrategy (LP, its dual form, 1,442 free columns): the dual infeasibility
         * is the free columns' alone from iteration 5 (the others' 1e-14) and floored at 4-6e-7; raised at iteration 13, at
         * mu 3.6e-8, the steps fell to 0.002 for four iterations (a full correction of a residual that lags far behind mu
         * needs a move the bounds block), 37 iterations against 25 when the old count raised it at iteration 9 */
        if (stc2 == 4 && nfree > 0) {
            double ef = 0; for (int j = 0; j < nfree; j++) { const double v = fabs(rc[j]) * csc / S->cs[j]; if (v > ef) ef = v; }
            ef /= 1.0 + nc0;
            const int on_floor = fl_ef > 0 && ef > tol && ef >= s_d && ef > (1.0 - 0.5 * fl_ad) * fl_ef;
            nfloor = on_floor ? nfloor + 1 : 0; fl_ef = ef;
            /* (and, as with 3, four iterations without a tenth below the best dual infeasibility, but only with short dual
             * steps, below a tenth: the method blocked as a whole, where raising the weight and at its largest splitting the
             * free columns is the way out (hgms62, LP: steps of 0.02-0.08 from iteration 6, raised at 10, 14 and 19, then
             * split, 111 iterations; with the floor test alone the run crawled on to iteration 42, where the floor raised the
             * weight at mu 3e-5 and the steps fell to 0.001 for 25 iterations, 148 iterations). With long steps a dual
             * infeasibility that stands still is not the weight's to answer: minutedispatchstrategy's at iteration 13 (steps
             * 0.8) and gasprod2-2's at iteration 33 (steps 0.3 and 0.97), whose raise there led to the dense columns' loss
             * of accuracy at iteration 51 and a crossover of 5,397 simplex iterations) */
            if (!(s_d > tol) || s_d < 0.9 * bestd || fl_ad >= 0.1) nstallb = 0; else nstallb++;
        }
        if (stc2 >= 3) { if (!(s_d > tol) || s_d < 0.9 * bestd) nstalld = 0; else nstalld++; bestd = fmin(bestd, s_d); }
        {   if (stc2) {
                sprog = (s_p > tol && s_p < 0.9 * bcp[0]) || (s_d > tol && s_d < 0.9 * bcp[1]) || (e_g > tol && e_g < 0.9 * bcp[2]);
                bcp[0] = fmin(bcp[0], s_p); bcp[1] = fmin(bcp[1], s_d); bcp[2] = fmin(bcp[2], e_g);
            } }
        if (errp < 0.9 * bestp) bestp = errp;
        if (sprog) nstall = 0; else nstall++;
        /* (24 October 2026) a stall with free columns: their weight (the proximal term's 1 / rho) a hundred times larger,
         * up to 1e12, and the stall's count restarted. The proximal term leaves each step a dual residual of about
         * rho |dx_free| on the free columns; where those keep moving it floors the residual (atlanta-ip, LP, on its dual
         * form with 6,126 free y: the gap at 6e-3 and the dual residual at 3e-8 for 25 iterations, then "no progress";
         * with the weight 1e8 from the start 39 iterations). A larger weight from the start, or one following the other
         * columns', cost elsewhere (opm2-z10-s4 13.8 -> 22.2 s, physiciansched3-3 37 -> 243 s): runs that progress keep
         * 1e6. BRISK_LPFREESTALL=0: off */
        { static int fst = -1; if (fst < 0) { const char *e_ = getenv("BRISK_LPFREESTALL"); fst = e_ ? atoi(e_) : 2; }
          /* (the same afternoon) only a stall after the error has fallen a hundredfold from its first value: in the
           * opening iterations the error can stand still while the gap grows, nothing floored (rmatr200-p5, LP: the rule
           * fired at iterations 4 and 9, 53 -> 71 iterations, the race 4.2 -> 5.6 s; with the condition 4.45 s; the 28 LPs
           * the interior-point method wins 4.397 -> 4.352 s, the same objectives); and, as a last try, a stall about to
           * end the run (20 iterations of the 25 that stop it: atlanta-ip, LP, on its dual form stopped at iteration 29
           * without it). BRISK_LPFREESTALL=1: at any stall, as before; 0: off */
          if (fst && nfree > 0 && (stc2 == 4 ? nfloor >= 2 || nstallb >= 4 : stc2 == 3 ? nstalld >= 4 : nstall >= 4) && frw < 1e12 && (fst != 2 || best <= 1e-2 * err0 || nstall >= 20)) { frw = fmin(100.0 * (stc2 == 4 ? fmax(frw, thf_eff) : frw), 1e12); nstall = 0; nstalld = 0; nfloor = 0; nstallb = 0;
              if (verbose > 1) printf("     (no progress with free columns: their weight %.0e from here)\n", frw); } }
        if (!isfinite(err) || !isfinite(mu)) { status = 4; snprintf(info->why, sizeof info->why, "not finite"); break; }
        /* (23 October 2026) within a hundred times the tolerance five iterations without progress are a stall: what is left
         * there is a step or two, and a breakdown of the normal equations there (cygnet: steps of zero from iteration 20)
         * does not mend itself */
        /* (25 November 2026) with the columns kept apart by structure, five iterations without progress away from the optimum:
         * the form's shift (added to every column's weight) can hold the method back (neos-5044663-wairoa, LP: the gap stood
         * near 0.15 for 40 iterations with accurate solves); the solve goes on with the form without them (the recovery below) */
        if (S->bord && S->dthr <= -2.0 && nstall >= 5 && best > 100 * tol && !sepstall) { sepstall = 1; nstall = 0; }
        const int nst = best <= 100 * tol ? 5 : 25;
        /* (2 November 2026, BRISK_LPFREESPLITN=k) with the free columns' weight at its largest, five iterations without progress end
         * the attempt for the split (lpipm_core) instead of 25: the weight cannot be raised again, as four such iterations would
         * have raised it (hgms62, LP: 20.2 -> 16.0 s; the 55 tall LPs otherwise the same). 0: the 25 */
        { static int fsn = -1; if (fsn < 0) { const char *e_ = getenv("BRISK_LPFREESPLITN"); fsn = e_ ? atoi(e_) : 5; }
          if (fsn > 0 && nfree > 0 && frw >= 1e12 && (stc2 >= 3 ? nstalld >= fsn : nstall >= fsn) && nstall < nst) { status = 4; snprintf(info->why, sizeof info->why, "no progress in %d iterations with the free columns' weight at its largest", fsn); info->free_stalled = 1; break; } }
        if (nstall >= nst || mu > 1e12 * fmax(mu0, 1.0) || nrminf(n, x) > 1e14 || nrminf(m, y) > 1e14) { status = 4; snprintf(info->why, sizeof info->why, nstall >= nst ? "no progress in %d iterations" : "the iterates diverge", nst);
            info->free_stalled = nstall >= nst && nfree > 0 && frw >= 1e12;
            if (nstall < nst && nrminf(n, x) > 1e14) {
                double *d = xm(sizeof(double) * (n + 1));
                if (lp_ray_check(S, n, m, x, d)) {
                    status = 2; snprintf(info->why, sizeof info->why, "the iterates diverge along a ray: the problem is dual infeasible");
                    memcpy(x, d, sizeof(double) * n);
                }
                free(d);
            }
            break; }
        /* ---- factorization */
        double thmax = 0;
        #pragma omp parallel for schedule(static) reduction(max:thmax) if (lpv_par(S))
        for (int j = 0; j < n; j++) if (!S->fr[j]) { S->theta[j] = 1.0 / (z[j] / x[j] + (S->bd[j] ? w[j] / s[j] : 0.0) + S->pdreg); if (S->theta[j] > thmax) thmax = S->theta[j]; }
        /* free variables: a proximal term rho |dx|^2 / 2, Theta = 1 / rho (the Newton step of the regularized problem) */
        /* (4 November 2026) the free columns' weight at least a ten-thousandth of the largest weight of the other columns
         * (which grows as mu falls): the proximal term fades as the method converges, as in regularized interior-point
         * methods, instead of flooring the steps of the free columns. atlanta-ip (LP, its dual form with 6,105 free y): 103
         * -> 41 iterations of the primal form's kind, 6.07 -> 3.17 s; stockholm 2.65 -> 1.62 s; on the 123 development LPs
         * with free columns 0.976 (geometric mean), on 32 held-out ones 0.929 (cdma, LP, 2.98 -> 0.15 s). The fraction is
         * measured: the whole largest weight (1) and a hundredth cost ns1760995 (LP) 2.6 and 2.3 times, its free columns
         * then too free. BRISK_LPFREEREL=r: the fraction r; 0: the weight alone, as before */
        { static double frr = -1; if (frr < 0) { const char *e_ = getenv("BRISK_LPFREEREL"); frr = e_ ? atof(e_) : 1e-4; }
          double thf = frr > 0 ? fmin(fmax(frw, frr * thmax), 1e12) : frw;
          thf_eff = thf;
          for (int j = 0; j < nfree; j++) S->theta[j] = thf; }
        /* (10 November 2026; on by default the same day) an iteration without a factorization while the normal equations are well
         * conditioned: early in the method, where the rows' slacks and the columns' distances to their bounds are all far
         * from zero, A Theta A' is close to its diagonal and the conjugate gradients preconditioned by that diagonal reach the
         * solves' tolerance in a few products with A, at a small part of a factorization's cost. The outside LP benchmark of
         * 10 November: Gurobi's barrier logs show its first 10-13 iterations at almost no cost on the large production,
         * diet and network LPs (their factors nearly dense: E0000_0, 25,000 columns, 2.7e11 flops a factorization), then a
         * full factorization each iteration; BRISK factorized every iteration (19 against 6-9 full ones, 2.4-3.6 times
         * Gurobi's time). The predictor's solve decides: within its step budget it reaches the tolerance, or the iteration
         * factorizes after all and every later one does (the conditioning only worsens as mu falls). Not with the bordered
         * system (dense or free columns as border rows), which has its own solves */
        {
            /* (the last iteration's solves used their whole budget: factorized from here) */
            if (S->jac && S->ncg - S->jac_cg0 >= S->jac_cap) {
                if (verbose > 1) printf("     (the solves without a factorization took %ld steps, their budget %ld: factorized from here)\n", S->ncg - S->jac_cg0, S->jac_cap);
                S->jac_off = 1;
            }
            /* (2 December 2026, later) an iteration without a factorization must pay for itself: its gain, -log(1 - a) for its
             * shorter step a (the factor the residuals fall by), over its work in factorizations (its steps over twice the
             * budget, which is half a factorization) at least 1, the gain of a step of 0.63 for one factorization. ns1644855
             * (LP): 22 such iterations with steps of 0.03 to 0.25 at 150 to 400 steps of the conjugate gradients each (a third
             * of a factorization), then 20 with factorizations, where 15 with factorizations solve it: 119 -> 149 s.
             * staircase-18 (LP): 2 to 105 steps of a budget of 4,812, any step above 0.01 pays. BRISK_LPJACPAY=0: off (a test) */
            { static int jp_ = -1; if (jp_ < 0) { const char *e_ = getenv("BRISK_LPJACPAY"); jp_ = e_ ? atoi(e_) : 1; }
              if (jp_ && S->jac && !S->jac_off && S->jac_step > 0 && S->jac_cap > 0) {     /* (0: no iteration yet, the start's solves) */
                  const double g_ = S->jac_step < 0.993 ? -log(1.0 - S->jac_step) : 5.0, w_ = (double)(S->ncg - S->jac_cg0) / (2.0 * (double)S->jac_cap);
                  if (g_ < w_) { S->jac_off = 1;
                      if (verbose > 1) printf("     (the iteration without a factorization took a step of %.3f for %ld steps of the conjugate gradients, of a budget of %ld: factorized from here)\n", S->jac_step, S->ncg - S->jac_cg0, S->jac_cap); } } }
            S->jac = 0;
            if (opt && opt->fact_heavy && S->sc) { const double ff = schol_flops(S->sc), mv = 4.0 * (double)S->Ap[n] + 2.0 * (m + n); brisk_flag_set(opt->fact_heavy, ff > 2000.0 * mv ? (ff >= 1e10 ? 2 : 1) : 0); }
            if (!S->jac_off && (!S->bord || lp_jacbord()) && S->sc) {
                const double ff = schol_flops(S->sc), mv = 4.0 * (double)S->Ap[n] + 2.0 * (m + n);
                if (ff > 2000.0 * mv) {
                    if (!S->jd) S->jd = xm(sizeof(double) * (size_t)(m + 1));
                    for (int i = 0; i < m; i++) S->jd[i] = S->pdreg > 0 ? S->pdd + (S->dreg ? S->dreg[i] : 0.0) : 0.0;
                    for (int j = 0; j < n; j++) { const double t = S->theta[j]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) S->jd[S->Ai[p]] += t * S->Ax[p] * S->Ax[p]; }
                    for (int i = 0; i < m; i++) S->jd[i] = S->jd[i] > 0 ? 1.0 / S->jd[i] : 1.0;
                    /* (the budget by counted work, so that the same input takes the same path on every run and at any
                     * thread count: a step of the conjugate gradients, a product with A Theta A' (mv entries, memory-bound),
                     * against a factorization's flops (dense kernels, compute-bound); LP_PCG_W the ratio of their speeds, about
                     * 100 (E0000_0, production LP: 2 GFlop/s in the products, 206 in the factorization, 4 threads; a time rule
                     * would make the path depend on the clock) */
                    S->jac = 1; S->jac_cg0 = S->ncg; S->jac_cap = (long)fmin(1e9, 0.5 * ff / (LP_PCG_W * mv));
                    if (S->jac_cap < 20) S->jac = 0;
                }
            }
        }
        if (!S->jac && opt->timelimit > 0) {
            const double tf = S->nfact > 0 ? S->t_fact / S->nfact : schol_flops(S->sc) / 5e10;
            if (lp_time() - t0 + tf > opt->timelimit) { status = 6; snprintf(info->why, sizeof info->why, "the next factorization would end past the time limit"); break; }
        }
        {   int fb = S->jac ? 0 : ne_factor(S);
            if (fb && S->fstop) { status = 6; snprintf(info->why, sizeof info->why, "stopped during a factorization"); break; }
            /* (2 December 2026) the columns kept apart by structure: at the first factorization with a replaced pivot the
             * factor gets its relative dual shift (see the check of the solves' accuracy below, which switches it on too) and
             * is made again: the replaced pivot is of a row whose weight is in the kept columns, which the shift keeps.
             * Waiting for the solves to miss their tolerance cost the iteration's first solve at the limit of its
             * refinement and weaker steps before it (rail02, LP of Mittelmann's set: 66 pivots replaced at iteration 41) */
            if (!fb && !S->jac && S->bord && S->dthr <= -2.0 && !S->relon && S->pdreg > 0 && !(S->pdrel > 0) && lp_sepreg() && !getenv("BRISK_LPPDREL") && !getenv("BRISK_LPPDREG") && S->sc && schol_ntiny(S->sc) > 0) {
                if (verbose > 1 || getenv("BRISK_LPDBG")) printf("     (columns kept apart: %d pivots replaced: the factor with a relative shift from here)\n", schol_ntiny(S->sc));
                S->relon = 1; lp_reg_init(S, opt->nopdreg);
                fb = ne_factor(S);
                if (fb && S->fstop) { status = 6; snprintf(info->why, sizeof info->why, "stopped during a factorization"); break; }
            }
            /* (replaced pivots count only in the end phase, the relative gap below pdgap (BRISK_LPPDGAP, 0: always): before
             * it they come from dependent rows, which the replacement handles (trento1 from iteration 4, the gap at 1);
             * a failed factorization always) */
            /* (and, BRISK_LPPDRES, only when the previous iteration's solves were inexact, the residual above pdres after the
             * conjugate gradients: replaced pivots with accurate directions are no breakdown, trento1's 23 at its last
             * iteration) */
            /* (and not within a hundred times the tolerance, where a step or two remains and the regularized step cannot
             * close the last residual: trento1's pivots are replaced at a gap of 2.4e-8, its last iteration) */
            /* (a failed factorization does not switch it on: var-smallemery-m6j6's first one, the dense columns' Schur
             * complement indefinite, went on regularized for 19 iterations to the same failure, 9.6 s against 4.7 s
             * through the SOCP solver at once) */
            if (pdauto > 0 && S->pdreg == 0 && !fb && schol_ntiny(S->sc) > 0 && (pdgap <= 0 || (e_g < pdgap && e_g > 100.0 * tol)) && (pdres <= 0 || S->worst > pdres)) {
                if (verbose > 1) printf("     (the normal equations have lost rank (%s): regularized by %.0e from here)\n", fb ? "a failed factorization" : "replaced pivots", pdauto);
                S->pdreg = pdauto; S->pdd = pddual >= 0 ? pddual : pdauto; S->reg = fmax(S->pdd, 1e-14);
                for (int j = 0; j < n; j++) if (!S->fr[j]) S->theta[j] = 1.0 / (z[j] / x[j] + (S->bd[j] ? w[j] / s[j] : 0.0) + S->pdreg);
                fb = ne_factor(S);
                if (fb && S->fstop) { status = 6; snprintf(info->why, sizeof info->why, "stopped during a factorization"); break; }
            }
            if (fb) { status = 4; snprintf(info->why, sizeof info->why, "factorization failed"); break; }
        }
        /* (23 October 2026) the solves' relative residual 1e-2 times the relative gap, between 1e-10 and 1e-6: early, where the
         * gap is large, an inexact direction costs nothing (each iteration's residuals are recomputed) and saves the
         * refinement's solves (sing44, LP: 10 solves an iteration, 0.85 s of solves against 0.42 of factorizations). LPs,
         * four threads, total time: s100 24.2 -> 19.2 s, triptim1 19.4 -> 16.9, opm2-z10-s4 23.1 -> 20.4, sing44 3.2 -> 2.8,
         * dfl001 2.7 -> 2.2; irish-electricity 13.3 -> 15.2 (its crossover: 3,072 simplex iterations instead of 363), qap15
         * 6.3 -> 6.7. With 1 times the gap qap15's method ended short. BRISK_LPRTOLF=f: the factor (0: 1e-10 always) */
        static double rtolf = -1; if (rtolf < 0) { const char *e_ = getenv("BRISK_LPRTOLF"); rtolf = e_ ? atof(e_) : 1e-2; }
        const double rtol = rtolf > 0 ? fmax(1e-10, fmin(1e-6, rtolf * info->gap)) : 1e-10;
        int maxcg = getenv("BRISK_LPCG") ? atoi(getenv("BRISK_LPCG")) : 30;
        const long cg0 = S->ncg;
        const long ns0_ = S->nsolve;
        /* (2 December 2026) the solves of an iteration without a factorization stop when their residual is a tenth of the
         * primal residual (2-norms). The residual r of A Theta A' dy = rb + A Theta g is exactly what the direction leaves
         * of the primal equations: A dx = rb - r, the dual and the complementarity equations hold for the dx, dz computed
         * from dy whatever r is. A step alpha then leaves the primal residual (1 - alpha) rb + alpha r, so with |r| <= eta |rb|
         * it still falls by 1 - alpha (1 - eta), and nothing else changes. The tolerance of 1e-6 of the right-hand side that
         * these solves had was two to five digits tighter than that in the first iterations (staircase-18, LP: 64, 121,
         * 157, 250 steps of the conjugate gradients in iterations 1 to 4, now 2, 29, 55, 105). BRISK_LPJACETA=eta (0: off) */
        { static double jeta = -1; if (jeta < 0) { const char *e_ = getenv("BRISK_LPJACETA"); jeta = e_ ? atof(e_) : 0.1; }
          /* (2 December 2026) the same rule in the iterations with a factorization: the factor's solve is taken as it is when
           * its residual is a tenth of the primal residual; the conjugate gradients and the correction of dy on the residual
           * run only above that. The relative tolerance of these solves (1e-2 of the gap, between 1e-10 and 1e-6 of the
           * right-hand side) asked for two applications of the factor a solve and a correction in most iterations where
           * the factor is of a regularized or ill-conditioned matrix. dlr1 (LP of Mittelmann's set, the factor 6.4e7
           * entries): 1,302 -> 537 applications of the factor, the solves 65.2 -> 26.7 s of 107 s of iterations, 72 -> 69
           * iterations, the whole solve 145 -> 97 s. BRISK_LPETAALL=0: only without a factorization (a test) */
          static int etaall = -1; if (etaall < 0) { const char *e_ = getenv("BRISK_LPETAALL"); etaall = e_ ? atoi(e_) : 1; }
          S->jac_atol = (S->jac || etaall) && jeta > 0 ? jeta * sqrt(dot(m, rb, rb)) : 0;
          static int etab = -1; if (etab < 0) { const char *e_ = getenv("BRISK_LPETABORD"); etab = e_ ? atoi(e_) : 1; }     /* (a test: 0, not for the bordered system) */
          S->res_inf = etab && etaall && jeta > 0 && S->bord ? jeta * nrminf(m, rb) : 0; }
        /* ---- predictor */
        LPV_FOR for (int j = 0; j < n; j++) { rxz[j] = S->fr[j] ? 0.0 : -x[j] * z[j]; rsw[j] = S->bd[j] ? -s[j] * w[j] : 0.0; }
        S->worst = 0; S->worstrow = 0; if (S->qdgm && S->qdres) memset(S->qdres, 0, sizeof(double) * (size_t)m); S->qdgm = 0;
        {   /* (the step budget of a solve without a factorization: a twentieth of the factorization's flops in
             * products with A Theta A' (at most 2,000 steps) */
            const int jk = S->jac ? (int)fmin(1e8, (double)S->jac_cap) : 0;
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, S->jac ? jk : maxcg);
            if (S->jac && !(S->worst <= rtol)) {
                if (verbose > 1) printf("     (the solve without a factorization reached %.1e, not %.1e: factorized from here)\n", S->worst, rtol);
                S->jac = 0; S->jac_off = 1;
                if (opt->timelimit > 0 && lp_time() - t0 + (S->nfact > 0 ? S->t_fact / S->nfact : schol_flops(S->sc) / 5e10) > opt->timelimit) { status = 6; snprintf(info->why, sizeof info->why, "the next factorization would end past the time limit"); break; }
                if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
                S->worst = 0;
                direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
            } else if (S->jac) { S->njac++; maxcg = jk; }     /* (the correctors with the same budget) */
        }
        /* (4 November 2026) pivots replaced as tiny and a direction whose solves fail (the residual after the conjugate
         * gradients of the order of the right-hand side or more): the pivots between 1e-16 and 1e-12 of their diagonal that
         * the factor kept carry a relative error of 1e-4 or more (a pivot's rounding is about the unit roundoff times its
         * original diagonal), so they are taken as dependent too, for the rest of the run, and the direction computed again
         * before any step. rail03 (LP, set covering, no dense columns): 47 pivots replaced at a gap of 6.2e-7, the solves'
         * residual 2e2, then 4e7 and a step that spoiled the point; the method stopped and the crossover took 55 s (260,000
         * pushes), 110 s in all; with 1e-12 it converges in 67 iterations, 46 s (Gurobi 46 s). A global 1e-12 trades classes
         * (TRICKS 8: zeil, Q083_energy_a0 slower, stockholm less accurate): here it applies only where 1e-16 failed */
        /* (only in the last stretch, the relative gap within a hundred times the tolerance: there the regularization that
         * replaced pivots switch on from a gap of 1e-2 is not used (a step or two remains), and this takes its place.
         * stockholm (LP) failed at a gap of 7e-6, inside the regularization's window, and with 1e-12 it ended at 2.7e-6
         * instead of 3.6e-7; the residual after the switch tells nothing, since the replaced directions are not solved for:
         * rail03's was 1.0 and it converged, stockholm's 0.5. Nor with free columns: their proximal weights (1e6 and more)
         * inflate the diagonals the test is relative to, so legitimate pivots look like noise; stockholm, 18,720 free
         * columns, failed at a gap of 7.3e-7 as well and ended with a row violation of 2.6e-6 instead of 3.6e-7) */
        {
            if (!S->tinyup_tried && S->nd == 0 && nfree == 0 && S->tinyth < 1e-12 && e_g <= 100.0 * tol && schol_ntiny(S->sc) > 0 && S->worst > 1.0) {
                if (verbose > 1) printf("     (%d pivots replaced and the solves failed (residual %.1e) at a gap of %.1e: pivots below 1e-12 of their diagonal taken as dependent from here)\n", schol_ntiny(S->sc), S->worst, e_g);
                S->tinyup_tried = 1; S->tinyth = 1e-12;
                if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
                S->worst = 0;
                direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
            } }
        /* (21 October 2026, the night: the limit 1e-4 instead of 1e-6, BRISK_LPDENSETOL. supportcase33 stopped at iteration
         * 19 of 20 with a residual of 3.6e-6, a gap of 1.5e-4 and mu 1e-10, and the SOCP solver started again from scratch
         * (2.2 s in all); its last step from that direction ends with errors of 1e-14 (1.1 s). Each iteration's residuals
         * are recomputed, so an inexact direction costs progress, not accuracy; a correction that is lost has residuals of
         * order one (the dense-column test LPs fail at once, either limit).) */
        static double dtol = -1; if (dtol < 0) { const char *e_ = getenv("BRISK_LPDENSETOL"); dtol = e_ ? atof(e_) : 1e-4; }
        /* (... and only once the method is under way, the gap below ten times pdgap: a correction lost at the start is the
         * structure's, and regularized the method only ran on to the same failure, lp_densecols_small 2.2 -> 7.1 s;
         * rocII-5-11's came at a gap of 3.7e-2) */
        /* (31 October 2026, the night) the correction applied after the full solve, y - Z G^-1 U'y, subtracts two vectors of the
         * size of M_s^-1 r: as the sparse part becomes ill-conditioned near the end they grow and the difference loses its
         * digits, where the two sweeps with W between them (the correction in the factor's own space) keep their accuracy.
         * k1mushroom and hypothyroid-k1 (LPs, the MIPLIB 2017 relaxations): lost at iteration 21, the SOCP solver after it
         * (5.7 -> 16.5 s, 2.3 -> 3.7 s by default); with the sweeps, OPTIMAL at iteration 22. So the sweeps from here, the
         * direction again, before the regularization and the rest below */
        /* (2 November 2026, BRISK_LPBORDER) the bordered matrix has lost its accuracy: the Woodbury correction from here,
         * whose rules for a loss follow (the regularization, the weak rows taken out, the columns joined) */
        /* (7 November 2026) the dense columns as border rows: a row of the
         * sparse part whose pivot the factorization replaced as tiny (a row dependent on the rows before it) is ordered
         * after the dense columns from here, when the iteration's solves missed their target (the bordered system's residual
         * above BRISK_LPDENSETOL), before the other rules for a loss. The tiny-pivot rule drops a dependent row (its pivot
         * 1e128, its column of the factor zero): right in the normal equations, whose Schur complement is positive semidefinite,
         * so a vanishing pivot has a vanishing row. Before the border it is not: the sparse part alone is singular in a
         * direction v that the dense columns hold (a_d'v != 0) even when they do not touch the row itself, the row's
         * coupling to the border rows is not zero, and dropping it removes v from the factor; the solve then leaves v's part
         * of the residual, and neither the refinement nor GMRES with that factor can restore it. zeil_p1102 (LP, a
         * permuted copy of zeil; its dual form, 70 dense columns): row 59695, none of whose columns is dense, dropped at
         * iteration 79 (gap 1.5e-8): the bordered system's residual 3.5e2 after the refinement, the dense columns "lost",
         * the crossover 36 s. Which row of a dependent set gets the vanishing pivot, and whether rounding puts it under the
         * rule's 1e-16, depends on the order: zeil itself drops rows too (64899) but recovers. After the border the row's
         * pivot holds the dense columns' coupling; where none is left it is dependent in the whole matrix, and the
         * trailing block there is positive semidefinite, where the rule is right. Replacing the pivot by a small multiple
         * of its diagonal instead (schol_set_tinyreg) puts 1/delta into the border's pivots: the signed factorization
         * failed at iteration 68-76 for delta 1e-14 to 1e-8 of the diagonal. Taken at every factorization with a replaced
         * pivot instead of on a miss, the reordering cost zeil (LP) seven new analyses (6.1 -> 7.5 s). With this rule
         * zeil_p1102 is optimal after 80 iterations, 49.7 -> 9.1 s (four threads); zeil, rmine13, Q083_energy_a0, k1mushroom,
         * rmine11 and opm2-z10-s4 (LPs) do not reach it */
        /* (25 November 2026) taken also when the refinement with the factor alone stopped short in one of the iteration's
         * solves (S->qdgm), not only on a miss of the target, and then for the dropped rows that carry what the refinement
         * left. With many columns kept apart (the columns that link groups of rows, chosen by structure) rows whose columns
         * of weight are in the border lose their pivots as the iterations converge, and each such row dropped is a change
         * of rank one or two that GMRES has to make up, a solve with the factor a step. set-cover's first LP (10,000 rows,
         * 1,033 columns apart): no pivot replaced in the first 30 iterations, then 9, 652, 715, 945, 1,610; every solve at
         * GMRES's limit of 30 steps with residuals of 1e-6 that stay under the miss tolerance, the steps down to 0.01, and
         * the factorization failing in the end. Most of those rows are dependent in the whole matrix (the LP is degenerate)
         * and are rightly dropped, as in the normal equations: their equations hold with the others'. The rows that the
         * border supports are the ones where the residual stays, and only those are reordered */
        if (S->nd > 0 && (S->worst > dtol || S->qdgm) && S->bord && schol_ntiny(S->sc) > 0) {
            extern int schol_pivot_ratio(const SChol *, double *);
            double *rt = xm(sizeof(double) * ((size_t)m + S->bord + 1));
            if (!schol_pivot_ratio(S->sc, rt)) {
                char *in = xz((size_t)m + 1); for (int t = 0; t < S->nbw; t++) in[S->bwk[t]] = 1;
                /* the dropped rows that carry the residual: a thousandth of its largest entry or more, and a hundred times
                 * the largest of the rows that kept their pivot */
                int byres = S->qdgm && S->qdres;
                double ro = 0; if (byres) for (int i = 0; i < m; i++) if (!(rt[i] > 1e100) && S->qdres[i] > ro) ro = S->qdres[i];
                const double rsel = fmax(100.0 * ro, 1e-3);
                int ndrop_ = 0; for (int i = 0; i < m; i++) if (!in[i] && rt[i] > 1e100) ndrop_++;
#define LP_ROWLOST(i_) (rt[i_] > 1e100 && (!byres || S->qdres[i_] > rsel))
                int nnew = 0; for (int i = 0; i < m; i++) if (!in[i] && LP_ROWLOST(i)) nnew++;
                if (nnew == 0 && byres && S->worst > dtol && S->dthr > -2.0) { byres = 0; for (int i = 0; i < m; i++) if (!in[i] && LP_ROWLOST(i)) nnew++; }      /* (a miss with no row to name: all the dropped rows, the rule of 7 November) */
                /* (rows already placed after their columns inside the dissection's order that lost their pivot again: the
                 * support comes through other rows; the border after all the rows from here) */
                int again = 0; if (S->mixed && !S->nomix && S->qdres) for (int i = 0; i < m; i++) if (in[i] && rt[i] > 1e100 && S->qdres[i] > rsel) again++;
                if (getenv("BRISK_LPDBG")) fprintf(stderr, "     [bordered: %d rows dropped before the border, %d of them with a residual; %d of the rows moved before dropped again]\n", ndrop_, nnew, again);
                if (again > 0) S->nomix = 1;
                if ((nnew > 0 || again > 0) && S->nbw + nnew <= 4000) {
                    int *nb_ = xm(sizeof(int) * ((size_t)S->nbw + nnew + 1)), q = 0;
                    for (int t = 0; t < S->nbw; t++) nb_[q++] = S->bwk[t];
                    for (int i = 0; i < m; i++) if (!in[i] && LP_ROWLOST(i)) nb_[q++] = i;
#undef LP_ROWLOST
                    if (verbose > 1) printf("     (dense columns: residual %.1e with %d rows of the sparse part dependent on the rows before them (pivots replaced): %d rows ordered after the dense columns)\n", S->worst, nnew, q);
                    free(S->bwk); S->bwk = nb_; S->nbw = q;
                    free(rt); free(in); rt = NULL;
                    if (ne_setup(S, 1) || !S->sc) { status = 4; snprintf(info->why, sizeof info->why, "factorization failed"); break; }
                    if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
                    S->worst = 0; S->qdgm = 0; if (S->qdres) memset(S->qdres, 0, sizeof(double) * (size_t)m);
                    if (getenv("BRISK_LPDBG")) fprintf(stderr, "     [bordered: %d rows with lost pivots ordered after the border (%d in all); the new factor %.3g entries]\n", nnew, S->nbw, (double)schol_nnz(S->sc));
                    direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
                } else free(in);
            }
            free(rt);
        }
        /* (25 November 2026) the form with the columns kept apart by structure has lost its accuracy: the solves miss their
         * tolerance, or their error on the rows is more than half the primal residual (the direction cannot reduce it) while
         * the point is not yet near the optimum. The solve goes on with the choice of dense columns without the rule, from
         * the current point: the shifts of that form, its analysis, a factorization and the direction again. Without it the
         * recoveries below treated the kept columns as dense columns of the correction: Linf_520c (LP), 2,859 columns kept
         * apart, half the rows with nearly all their weight in them from iteration 12 on, 3.4 s a factorization from there
         * and the time limit of 300 s, against 9.7 s without the rule */
        if (S->bord && S->dthr <= -2.0 && (sepstall || S->worst > dtol || (S->worstrow > 0.5 * nrminf(m, rb) && e_p > 100.0 * tol))) {
          /* (2 December 2026) at the first loss the factor gets a relative dual shift, 1e-12 of each row's whole weight (its
           * kept columns' part included), in the factor only; the form is left only at a loss with that shift. The shift
           * keeps the pivots of the rows whose weight is in the kept columns (rail02, LP of Mittelmann's set, 6,482 columns
           * apart: without it the solves' residual is 1e-4 at iteration 44 and the form is left, 22.8 -> 35.4 s). It was on
           * from the first iteration (25 November), and that is wrong where it is not needed: a shift relative to the
           * diagonal is small against the matrix but not against its small eigenvalues. Near the end of a degenerate LP
           * the kept columns' weights reach 1e10, the shift is 1e-2 in directions where the matrix has only its absolute
           * shift of 1e-10 (rows that the columns with a weight left do not tell apart), the refinement with such a factor
           * removes 1e-8 of the residual's part in these directions a step, and that part of the primal residual stays.
           * degme (LP of Mittelmann's set, 917 columns apart): the solves' residual on the rows 19 times the primal
           * residual at iteration 27, the primal residual 1.5e-13 -> 7.2e-11 in four iterations, the test of the rows'
           * residuals on their own scale never passed, and the point went to the crossover as it was: 8,852 primal
           * infeasibilities after the pushes and 1,249 dual simplex iterations of 0.12 s, 159 s in all; without the shift
           * 29 iterations, 23 pushes, no primal infeasibility, 34.7 s. Giving the shift up when the test of the rows fails
           * came too late there (265 pivots replaced at the next factorization, the form left).
           * BRISK_LPRELFIRST=1: the shift from the first iteration (a test) */
          if (!sepstall && !S->relon && S->pdreg > 0 && !(S->pdrel > 0) && !getenv("BRISK_LPPDREL")) {
            if (verbose > 1 || getenv("BRISK_LPDBG")) printf("     (columns kept apart: the solves lost their accuracy; the solves' residual %.1e, on the rows %.1e against a primal residual of %.1e: the factor with a relative shift from here)\n", S->worst, S->worstrow, nrminf(m, rb));
            S->relon = 1; lp_reg_init(S, opt->nopdreg);
            if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
            S->worst = 0; S->worstrow = 0; S->qdgm = 0; if (S->qdres) memset(S->qdres, 0, sizeof(double) * (size_t)m);
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
          } else {
            if (verbose > 1 || getenv("BRISK_LPDBG")) printf("     (columns kept apart: %s; the solves' residual %.1e, on the rows %.1e against a primal residual of %.1e: the factorization without them from here)\n", sepstall ? "no progress in 5 iterations" : "the solves lost their accuracy", S->worst, S->worstrow, nrminf(m, rb));
            g_sep_skip = 1; S->dthr = ne_dense_choice(m, n, S->Ap, S->Ai, S->Ax, 0, 0.0, NULL); g_sep_skip = 0;
            free(S->bwk); S->bwk = NULL; S->nbw = 0; S->nomix = 0; S->bwtried = 0; free(S->qv); S->qv = NULL;
            if (ne_setup(S, 1) || !S->sc) { status = ne_expired() ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during the analysis" : "factorization failed"); break; }
            lp_reg_init(S, opt->nopdreg);
            for (int j = 0; j < n; j++) if (!S->fr[j]) S->theta[j] = 1.0 / (z[j] / x[j] + (S->bd[j] ? w[j] / s[j] : 0.0) + S->pdreg);
            info->lnz = (long)schol_nnz(S->sc); info->ndense = S->nd;
            if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
            S->worst = 0; S->worstrow = 0; S->qdgm = 0; if (S->qdres) memset(S->qdres, 0, sizeof(double) * (size_t)m);
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
          }
        }
        if (S->nd > 0 && S->worst > dtol && S->zok) {
            if (verbose > 1) printf("     (dense columns: residual %.1e with the correction after the full solve: the two sweeps from here)\n", S->worst);
            S->znot = 1;
            if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
            S->worst = 0;
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
        }
        if (S->nd > 0 && S->worst > dtol && pdauto > 0 && S->pdreg == 0 && (pdgap <= 0 || e_g < 10.0 * pdgap)) {
            if (verbose > 1) printf("     (dense columns: residual %.1e: regularized by %.0e from here)\n", S->worst, pdauto);
            S->pdreg = pdauto; S->pdd = pddual >= 0 ? pddual : pdauto; S->reg = fmax(S->pdd, 1e-14);
            for (int j = 0; j < n; j++) if (!S->fr[j]) S->theta[j] = 1.0 / (z[j] / x[j] + (S->bd[j] ? w[j] / s[j] : 0.0) + S->pdreg);
            if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
            S->worst = 0;
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
        }
        if (S->bord && S->worst > dtol && !S->bwtried) {
            /* first the weak rows after the border: rows where the sparse part's diagonal is below eps times the dense
             * columns' (eps 1e-6; at most 4,000 rows, whose dense block costs about 2e10 flops) */
            S->bwtried = 1;
            double *dd = xz(sizeof(double) * (size_t)m), *dsp = xz(sizeof(double) * (size_t)m);
            for (int j = 0; j < n; j++) { double *t = S->isd[j] ? dd : dsp; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) t[S->Ai[p]] += S->theta[j] * S->Ax[p] * S->Ax[p]; }
            static double bweps = -1; if (bweps < 0) { const char *e_ = getenv("BRISK_LPBWEPS"); bweps = e_ ? atof(e_) : 1e-6; }
            int c6 = 0, c8 = 0, c10 = 0, cw = 0;
            for (int i = 0; i < m; i++) { const double d = dsp[i] + S->reg; if (dd[i] <= 0) continue; if (d <= 1e-6 * dd[i]) c6++; if (d <= 1e-8 * dd[i]) c8++; if (d <= 1e-10 * dd[i]) c10++; if (d <= bweps * dd[i]) cw++; }
            if (getenv("BRISK_LPDBG")) fprintf(stderr, "   [bordered, lost: weak rows below 1e-6: %d, 1e-8: %d, 1e-10: %d; taken %d]\n", c6, c8, c10, cw);
            if (cw > 0 && cw <= 4000) {
                free(S->bwk); S->bwk = xm(sizeof(int) * (size_t)cw); S->nbw = 0;
                for (int i = 0; i < m; i++) if (dd[i] > 0 && dsp[i] + S->reg <= bweps * dd[i]) S->bwk[S->nbw++] = i;
                if (verbose > 1) printf("     (dense columns: residual %.1e with the bordered matrix: %d weak rows ordered after the dense columns)\n", S->worst, S->nbw);
                free(dd); free(dsp);
                if (ne_setup(S, 1) || !S->sc) { status = 4; snprintf(info->why, sizeof info->why, "factorization failed"); break; }
                if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
                S->worst = 0;
                direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
            } else { free(dd); free(dsp); }
        }
        if (S->bord && S->worst > dtol) {
            if (verbose > 1) printf("     (dense columns: residual %.1e with the bordered matrix: the Woodbury correction from here)\n", S->worst);
            S->noborder = 1;
            if (ne_setup(S, 1) || !S->sc) { status = 4; snprintf(info->why, sizeof info->why, "factorization failed"); break; }
            if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
            S->worst = 0;
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
        }
        /* (1 November 2026, ISSUES 813) after the regularization, the rows where the sparse part has become weak against the dense columns taken
         * out by unit columns of the correction (Andersen's modified Schur complement; ne_factor), for the rest of the run.
         * Only after a loss, and after the regularization (which costs nothing an iteration): taken at every factorization
         * they changed the paths of LPs that never lost the correction (shipsched 0.33 -> 2.99 s, genus-sym-g62-2 31.9 ->
         * 64.7 s), and before the regularization they cost shipsched 0.35 -> 1.74 s, where the regularization alone
         * recovers; when no row is weak the factor is the same and the direction stands */
        if (S->nd > 0 && S->worst > dtol && !S->andon) {
            S->andon = 1;
            if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
            if (S->nweak > 0) {
                if (verbose > 1) printf("     (dense columns: residual %.1e: %d rows where the sparse part is weak taken out of the factor from here)\n", S->worst, S->nweak);
                S->worst = 0;
                direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
            }
        }
        if (S->nd > 0 && S->worst > dtol) {
            /* the Woodbury correction of the dense columns has lost its accuracy: all columns in the factor, unless
             * the clique that they make over their rows costs more than ten times the factorization with them apart
             * (18 October 2026, LP/SOCP: c^3/3 flops for a clique of c rows; 20 dense columns over 10,000 rows made
             * a dense factor of order 10,000, and over 50,000 rows ran out of memory). The SOCP solver then takes the
             * problem: its augmented system keeps the dense columns apart. */
            long c = 0; { char *mk = xz(m + 1); for (int d = 0; d < S->nd; d++) { const int j = S->dcol[d]; for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) if (!mk[S->Ai[p]]) { mk[S->Ai[p]] = 1; c++; } } free(mk); }
            const double fs = schol_flops(S->sc) + S->nd * (4.0 * (double)schol_nnz(S->sc) + 2.0 * S->nd * m);
            double fj = (double)c * c * c / 3.0;
            /* (31 October 2026) the clique over the union of their rows is an upper bound: when it refuses, the factor with
             * every column in it is estimated (AMD's order, exact counts, against the same ten times as budget). ab71-20-100
             * (LP, folded): 40 columns over 3,197 rows, a clique of 1.1e10 flops, while the factor with them in it costs 2.1e7
             * (the choice before the exact counts took it from the start); refused, the SOCP solver started again after 33
             * iterations, 0.39 -> 0.80 s */
            /* (2 November 2026) or what the factorizations with them joined cost for ten more iterations against the time the
             * method has spent (about what the crossover or the SOCP solver's new start that follows a refusal costs), at
             * the rate the factorizations have run: zeil (LP) was refused at 1.12e10 flops against the cap's 1.12e10
             * (0.25 s a factorization) at a gap of 2e-7, and its crossover then decided the run (8 s; on a permuted copy it
             * failed) */
            double jcap = 10.0 * fs;
            {
                const double rate = S->t_fact > 0 && S->nfact > 0 ? (double)S->nfact * fs / S->t_fact : 0.0;
                const double tspent = lp_time() - tph0;
                if (rate > 0 && tspent > 0) jcap = fmax(jcap, rate * tspent / 10.0); }
            const double tj0 = lp_time();
            /* (4 November 2026) the exact count within a quarter of the time the method has spent (at least 0.5 s), as the
             * estimate of the form's choice: it builds the joined pattern, whose cliques can hold hundreds of millions of
             * entries, and when it does not finish in that time the join counts as too costly, which the clique over the
             * union already suggested. rmine13 (LP, dual form, 26 dense columns of up to 4,394 entries over all 23,892 rows):
             * the count took 11.7 s to find 4.18e12 flops against the cap's 1.85e11 (the clique bound 4.55e12), and refused.
             * A tenth was too little for zeil's permuted copy (LP, the case the join exists for: its count took 4.1 s after
             * about 20 s of the method, and refused, its crossover failed: 34 s -> past 150 s) */
            if (fj > jcap) {
                const double dl0 = ne_dl;
                { const double tb = fmax(0.5, 0.25 * (tj0 - tph0)); ne_dl = ne_dl > 0 ? fmin(ne_dl, tj0 + tb) : tj0 + tb; }
                LpNeCost J; memset(&J, 0, sizeof J); ne_cost_thr(m, S->n, S->Ap, S->Ai, S->Ax, &J, jcap, 1e300, NULL);
                const int cut = !(brisk_flag_get(ne_stopf)) && (dl0 <= 0 || lp_time() < dl0) && lp_time() > ne_dl;
                ne_dl = dl0;
                fj = J.ok && !cut ? J.flops : 1e300;
                if (getenv("BRISK_LPDBG") && cut) printf("   [the joined form's count cut at its time limit: the join refused]\n");
            }
            if (getenv("BRISK_LPDBG")) printf("   [dense columns lost: iteration %d, gap %.1e, m %d, nd %d, fs %.2e, joined %.2e (cap %.2e), the estimate %.3f s]\n", it, e_g, m, S->nd, fs, fj, jcap, lp_time() - tj0);
            /* (1 November 2026) only the dense columns whose weight has grown join the factored part: the loss comes from
             * them (G = C^-1 + W'W grows ill-conditioned in their span: on Q083_energy, LP, 37 of 242 columns basic, weights
             * up to 2.6e11), while the others' weights fall and their correction stays well conditioned. Taken when the
             * factorization with them in it costs at most the same ten times (the analysis made to know it; when it costs
             * more, the former setup again) */
            int pj_done = 0;
            if (fj > jcap) {
                int k = 0; for (int d = 0; d < S->nd; d++) k += S->theta[S->dcol[d]] > 1.0;
                /* (the clique over the union of their rows first, without an analysis: a new analysis refused afterwards costs
                 * two (neos-4306827-ravan, LP: 23 of 24 columns over 15,994 rows, the attempt 2 -> 9.7 s)) */
                if (k > 0 && k < S->nd) {
                    long cs = 0; char *mk = xz((size_t)m + 1);
                    for (int d = 0; d < S->nd; d++) { const int j = S->dcol[d]; if (S->theta[j] > 1.0) for (int p = S->Ap[j]; p < S->Ap[j + 1]; p++) if (!mk[S->Ai[p]]) { mk[S->Ai[p]] = 1; cs++; } }
                    free(mk);
                    if (getenv("BRISK_LPDBG")) printf("   [dense columns with weight above 1: %d of %d over %ld rows: a clique of %.2e flops against the cap %.2e]\n", k, S->nd, cs, (double)cs * cs * cs / 3.0, jcap);
                    if ((double)cs * cs * cs / 3.0 > jcap) k = 0;
                }
                if (k > 0 && k < S->nd) {
                    if (!S->djoin) S->djoin = xz((size_t)S->n + 1);
                    int *jl = xm(sizeof(int) * (size_t)k); int nj = 0;
                    for (int d = 0; d < S->nd; d++) { const int j = S->dcol[d]; if (S->theta[j] > 1.0) { S->djoin[j] = 1; jl[nj++] = j; } }
                    const int nd0 = S->nd;
                    if (!ne_setup(S, 1) && S->sc) {
                        const double fn = schol_flops(S->sc) + S->nd * (4.0 * (double)schol_nnz(S->sc) + 2.0 * S->nd * m);
                        if (getenv("BRISK_LPDBG")) printf("   [dense columns: %d of %d with weight above 1 joined: %.2e flops a factorization against the cap %.2e]\n", nj, nd0, fn, jcap);
                        if (fn <= jcap && !ne_factor(S)) {
                            pj_done = 1; S->njoin += nj;
                            if (verbose > 1) printf("     (dense columns: residual %.1e; %d of the %d with weights above 1 join the factored matrix)\n", S->worst, nj, nd0);
                        }
                    }
                    if (!pj_done) {
                        for (int t = 0; t < nj; t++) S->djoin[jl[t]] = 0;
                        if (ne_expired() || S->fstop) { free(jl); status = 6; snprintf(info->why, sizeof info->why, "stopped"); break; }
                        if (ne_setup(S, 1) || ne_factor(S)) { free(jl); status = 4; snprintf(info->why, sizeof info->why, "factorization failed"); break; }
                    }
                    free(jl);
                }
            }
            if (pj_done) {
                info->ndense = S->nd; info->lnz = (long)schol_nnz(S->sc); S->worst = 0;
                direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
            } else
            if (fj > jcap) {
                if (verbose > 1) printf("     (dense columns: residual %.1e; joined they would make a clique of %ld rows, %.1e flops a factorization)\n", S->worst, c, fj);
                status = 4; info->dense_lost = 1; snprintf(info->why, sizeof info->why, "the dense columns lost their accuracy; joined, %ld rows would be dense", c); break;
            }
            if (!pj_done) {
            if (verbose > 1) printf("     (dense columns: residual %.1e, they join the factored matrix)\n", S->worst);
            if (ne_setup(S, 0) || ne_factor(S)) {
                if (ne_expired() || S->fstop) { status = 6; snprintf(info->why, sizeof info->why, "stopped"); break; }
                status = 4; snprintf(info->why, sizeof info->why, "the factor with the dense columns does not fit"); break;
            }
            info->ndense = 0; info->lnz = (long)schol_nnz(S->sc); S->worst = 0;
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
            }
        }
        /* (21 October 2026, the night, tried and dropped: stopping when a solve's residual exceeds its right-hand side a
         * hundredfold. neos-5052403-cygnet after the simplex method's presolve breaks down that way near its end, but on
         * the problem as read rail01 and cygnet go on through residuals of 4e8 and 5e5 and converge (42 and 27
         * iterations); the stall test below decides, TRICKS 8.) */
        double ap, ad;
        step_max(S, x, s, z, w, dx, ds, dz, dw, &ap, &ad);
        ap = fmin(1.0, ap); ad = fmin(1.0, ad);
        double mua = 0;
        LPV_SUM(mua, if (S->fr[j]) continue; v += (x[j] + ap * dx[j]) * (z[j] + ad * dz[j]); if (S->bd[j]) v += (s[j] + ap * ds[j]) * (w[j] + ad * dw[j]););
        mua /= fmax(ncomp, 1);
        if (getenv("BRISK_LPDBG")) {      /* (diagnostics: the affine steps and the spread of the products around mu) */
            double pmn = 1e300, pmx = 0; int nlo = 0, nhi = 0;
            for (int j = 0; j < n; j++) { if (S->fr[j]) continue; const double p = x[j] * z[j]; pmn = fmin(pmn, p); pmx = fmax(pmx, p); nlo += p < 1e-2 * mu; nhi += p > 1e2 * mu;
                if (S->bd[j]) { const double q = s[j] * w[j]; pmn = fmin(pmn, q); pmx = fmax(pmx, q); nlo += q < 1e-2 * mu; nhi += q > 1e2 * mu; } }
            if (getenv("BRISK_LPSOLDBG")) printf("     [solves so far this iteration: worst residual %.1e, GMRES %d, refinement steps %d in all, %d pivots replaced; rows' residual %.1e against the primal residual %.1e (ratio %.1e), e_p %.1e e_g %.1e]\n", S->worst, S->qdgm, S->nref, S->sc ? schol_ntiny(S->sc) : -1, S->worstrow, nrminf(m, rb), S->worstrow / fmax(nrminf(m, rb), 1e-300), e_p, e_g);
            printf("     [affine steps %.3f %.3f, mu_aff/mu %.3f; products / mu %.1e .. %.1e, %d below mu/100, %d above 100 mu]\n", ap, ad, mua / mu, pmn / mu, pmx / mu, nlo, nhi);
            { int b_[2][3] = { { 0, 0, 0 }, { 0, 0, 0 } };      /* (2 December 2026: how many components the affine direction takes past zero within a step of 0.25, 0.5 and 1: primal (x, s) and dual (z, w)) */
              for (int j = 0; j < n; j++) { if (S->fr[j]) continue; for (int t = 0; t <= (S->bd[j] ? 1 : 0); t++) {
                  const double rp = t ? -ds[j] / s[j] : -dx[j] / x[j], rd = t ? -dw[j] / w[j] : -dz[j] / z[j];
                  b_[0][0] += rp > 4; b_[0][1] += rp > 2; b_[0][2] += rp > 1; b_[1][0] += rd > 4; b_[1][1] += rd > 2; b_[1][2] += rd > 1; } }
              printf("     [affine direction past zero within a step of 0.25 / 0.5 / 1: primal %d %d %d, dual %d %d %d components]\n", b_[0][0], b_[0][1], b_[0][2], b_[1][0], b_[1][1], b_[1][2]); }
            { int c_[6] = { 0, 0, 0, 0, 0, 0 }; double hs_ = 0; long np_ = 0;      /* (2 December 2026: the products' distribution, and the share of the sum held above 10 mu) */
              for (int j = 0; j < n; j++) { if (S->fr[j]) continue; for (int t = 0; t <= (S->bd[j] ? 1 : 0); t++) { const double p = (t ? s[j] * w[j] : x[j] * z[j]) / mu; np_++;
                  c_[p < 0.1 ? 0 : p < 0.5 ? 1 : p < 2 ? 2 : p < 10 ? 3 : 4]++; if (p >= 10) hs_ += p; } }
              printf("     [products / mu: below 0.1: %.1f %%, 0.1-0.5: %.1f %%, 0.5-2: %.1f %%, 2-10: %.1f %%, above 10: %.2f %% holding %.1f %% of the sum]\n", 100.0 * c_[0] / np_, 100.0 * c_[1] / np_, 100.0 * c_[2] / np_, 100.0 * c_[3] / np_, 100.0 * c_[4] / np_, 100.0 * hs_ / np_); }
            int kd = -1, nblk = 0; double bd = 1e300;
            for (int j = 0; j < n; j++) { if (S->fr[j]) continue; if (dz[j] < 0) { const double t = -z[j] / dz[j]; if (t < bd) { bd = t; kd = j; } if (t < 2 * ad + 1e-12) nblk++; } }
            if (kd >= 0) printf("     [dual blocking: column %d (%d entries, cost %.2e, ub %d): x %.2e z %.2e dz %.2e dx %.2e x z / mu %.1e; %d components within twice the step]\n",
                                kd, S->Ap[kd + 1] - S->Ap[kd], S->c[kd], S->bd[kd], x[kd], z[kd], dz[kd], dx[kd], x[kd] * z[kd] / mu, nblk);
            int kp = -1; double bp = 1e300;
            for (int j = 0; j < n; j++) { if (S->fr[j]) continue; if (dx[j] < 0) { const double t = -x[j] / dx[j]; if (t < bp) { bp = t; kp = j; } } }
            if (kp >= 0) printf("     [primal blocking: column %d (%d entries): x %.2e z %.2e dx %.2e x z / mu %.1e]\n", kp, S->Ap[kp + 1] - S->Ap[kp], x[kp], z[kp], dx[kp], x[kp] * z[kp] / mu);
        }
        static double *dbg_a = NULL; static int dbg_n = 0;       /* (a diagnostic: the predictor's direction, for the final dual blocking line below; sized for the largest problem seen, ISSUES 974) */
        if (getenv("BRISK_LPDBG")) { if (!dbg_a || n > dbg_n) { free(dbg_a); dbg_a = NULL; dbg_n = 0; dbg_a = xm(sizeof(double) * 4 * (size_t)(n + 1)); brisk_persist(dbg_a); dbg_n = n; } memcpy(dbg_a, dx, sizeof(double) * n); memcpy(dbg_a + n, dz, sizeof(double) * n); memcpy(dbg_a + 2 * n, ds, sizeof(double) * n); memcpy(dbg_a + 3 * n, dw, sizeof(double) * n); }
        /* (2 December 2026, later) the residual a solve may leave follows what the step can gain: the final direction's solves
         * stop at min(0.1, mu_aff / mu) of the primal residual, a forcing term as in inexact Newton methods. With a fixed tenth
         * an iteration could not divide the primal residual by more than ten: degenerate_cover-07 (LP of the outside benchmark),
         * optimal in 4 iterations without a factorization before the rule, made 25 and stalled near the optimum (0.6 -> 12.3 s
         * with the crossover that then repaired the point). BRISK_LPETAFORCE=0: the fixed tenth (a test) */
        { static int ef_ = -1; if (ef_ < 0) { const char *e_ = getenv("BRISK_LPETAFORCE"); ef_ = e_ ? atoi(e_) : 1; }
          if (ef_ && mu > 0 && mua < 0.1 * mu) { const double f_ = 10.0 * fmax(mua / mu, 1e-6); S->jac_atol *= f_; S->res_inf *= f_; } }
        double sigma = pow(mua / mu, 3.0);
        if (sigma > 1.0) sigma = 1.0;
        if (sigma < 1e-6) sigma = 1e-6;
        /* ---- 20 October 2026 (LP/SOCP): Mehrotra's sigma bounded by 0.3 (BRISK_LPSIGMAX=s; 1 the plain heuristic). On
         * the transportation LPs the affine step is blocked by the columns that enter the basis (dz / z = -1 - dx / x)
         * at a point whose products lie within [0.3, 3] mu: the heuristic reads the short step as a lack of centrality
         * and centres (sigma 0.9, mu falling by 5-10 % an iteration) where a long step is safe. The 142 LPs of the sets:
         * no status changed, iterations 2,871 -> 2,810, time 0.966 (0.906 over a second); transport_300 38 -> 24,
         * transport_1000 95 -> 86, cre-b 46 -> 37, pds-20 53 -> 47; pilot4 38 -> 47, perold 38 -> 44. A cap of 0.1
         * gained the same time with more losses (pilot4 56; perold's LP method failed, the fallback solved it). */
        { static double smax = -1, slow = -1;
          if (smax < 0) { const char *e_ = getenv("BRISK_LPSIGMAX"); smax = e_ ? atof(e_) : 0.3; e_ = getenv("BRISK_LPSIGKMM"); slow = e_ ? atof(e_) : 0.05; }
          /* (2 December 2026; BRISK_LPSIGKMM=s, default 0.05; 0: the general cap alone) the cap s (below the general one) while
           * both residuals have fallen at least as fast as the complementarity since the start, the neighbourhood condition of
           * M. Kojima, N. Megiddo and S. Mizuno (A primal-dual infeasible-interior-point algorithm for linear programming,
           * Mathematical Programming 61 (1993) 263-280): r / mu <= r_0 / mu_0. There a short affine step is the path's turn (columns changing sides at a
           * feasible, centred point) and a long step with little centering is safe; where a residual lags (ns1687037, LP: the
           * dual residual of the free columns falls 2 times while mu falls 130 times in the first three iterations) the
           * smaller cap brings the point to the boundary with the residual still large, and the steps stay short */
          double cap_ = smax;
          if (it == 0) { kmm_p0 = e_p / fmax(mu, 1e-300); kmm_d0 = e_d / fmax(mu, 1e-300); }
          /* the cap from the condition itself: after a step of the affine length a the residuals are (1 - a) r and the
           * complementarity is at least sigma mu, so r / mu stays within r_0 / mu_0 when sigma >= (1 - a) (r / mu) / (r_0 / mu_0);
           * that bound, kept between s and the general cap (osa-30, LP: both fall together, the ratio at 0.5-0.9 of the
           * start's; the cap s whenever the ratio was below the start's cost it 21 -> 27 iterations, steps of 0.001).
           * Measured (round notes 78, 89, 91): iterations over five perturbed starts, 37 LPs: 0.971 at s = 0.05 (nw04 43 -> 35,
           * k1mushroom 22 -> 17, blp-ic98 38 -> 34, s250r10 70 -> 63, degme 34 -> 31; 0.976 at 0.1); 114 netlib and Kennington
           * LPs 2,156 -> 2,119 with no status changed; the default route timed on 43 LPopt LPs (LP benchmarker 2, paired):
           * 0.971 at 0.05, 0.981-0.986 at 0.1 */
          if (slow > 0 && !opt->central) { const double tp_ = e_p <= tol ? 0.0 : kmm_p0 > 0 ? e_p / (kmm_p0 * mu) : 1e300, td_ = e_d <= tol ? 0.0 : kmm_d0 > 0 ? e_d / (kmm_d0 * mu) : 1e300;
              const double fl_ = (1.0 - fmin(1.0, fmin(ap, ad))) * fmax(tp_, td_); cap_ = fmin(cap_, fmax(slow, fl_));
              if (getenv("BRISK_LPDBG")) printf("     [the cap by the neighbourhood condition: residual ratios %.2e %.2e of the start's (%.2e %.2e per mu), affine steps %.3f %.3f: cap %.3f]\n", tp_, td_, kmm_p0, kmm_d0, ap, ad, cap_); }
          if (sigma > cap_) sigma = cap_; }
        /* ---- corrector */
        {
            LPV_FOR for (int j = 0; j < n; j++) { if (S->fr[j]) { rxz[j] = 0; rsw[j] = 0; continue; } rxz[j] = sigma * mu - x[j] * z[j] - dx[j] * dz[j]; rsw[j] = S->bd[j] ? sigma * mu - s[j] * w[j] - ds[j] * dw[j] : 0.0; }
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
            /* (1 December 2026) an iteration without a factorization whose corrector's solve missed the tolerance (the
             * iteration's budget of steps used up; the predictor's solve alone decided until now): the matrix is factorized
             * and the corrector's direction computed again, as for the predictor above. The centrality correctors and the
             * centring step below are dropped when their solve misses (they were accepted when the step grew:
             * parallel_rows-07, LP of the outside benchmark of 30 November, took a corrector whose solve had stopped at a
             * residual of 10 against 1e-6) */
            if (S->jac && !(S->worst <= rtol)) {
                if (verbose > 1) printf("     (the corrector's solve without a factorization reached %.1e, not %.1e: factorized from here)\n", S->worst, rtol);
                S->jac = 0; S->jac_off = 1; maxcg = getenv("BRISK_LPCG") ? atoi(getenv("BRISK_LPCG")) : 30;
                if (opt->timelimit > 0 && lp_time() - t0 + (S->nfact > 0 ? S->t_fact / S->nfact : schol_flops(S->sc) / 5e10) > opt->timelimit) { status = 6; snprintf(info->why, sizeof info->why, "the next factorization would end past the time limit"); break; }
                if (ne_factor(S)) { status = S->fstop ? 6 : 4; snprintf(info->why, sizeof info->why, status == 6 ? "stopped during a factorization" : "factorization failed"); break; }
                S->worst = 0;
                direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx, dy, dz, ds, dw, g, rtol, maxcg);
            }
        }
        step_max(S, x, s, z, w, dx, ds, dz, dw, &ap, &ad);
        /* a blocked step: the second-order term was wrong for this point - a centering step instead */
        { static int safe = -1; if (safe < 0) { const char *e_ = getenv("BRISK_LPSAFE"); safe = e_ ? atoi(e_) : 4; }   /* (21 October 2026, LP/SOCP: 4 by default; tests: 0 off, 1 as before, 2 sigma kept when the centering step is rejected, 3 kept by the predicted progress) */
        /* (21 October 2026, LP/SOCP) only when this iteration's solves needed refinement (safe = 4): the direction is then
         * inaccurate and its second-order term suspect, the case the centering step rescues (the multicommodity flow's end
         * phase: steps 0.06, 0.01, 0.00 with conjugate-gradient steps in every solve; 17 iterations with it, 24 without).
         * A step that is short with an accurate direction is the path's curvature (the transportation LPs: one or two
         * entering columns block it); the longer centering step made little progress there and kept the iterate in that
         * regime (transport_1000 86 iterations with the rule, 40 without; a family of eight transportation LPs 22-98 with,
         * 22-40 without). */
        if (safe && fmin(ap, ad) < 0.1 && (safe != 4 || S->ncg > cg0)) {
            const double sigc = fmax(sigma, 0.5);
            for (int j = 0; j < n; j++) { if (S->fr[j]) { rxz[j] = 0; rsw[j] = 0; continue; } rxz[j] = sigc * mu - x[j] * z[j]; rsw[j] = S->bd[j] ? sigc * mu - s[j] * w[j] : 0.0; }
            const double worst0_ = S->worst;
            direction(S, x, s, z, w, rb, ru, rc, rxz, rsw, dx2, dy2, dz2, ds2, dw2, g, rtol, maxcg);
            double bp, bdl;
            step_max(S, x, s, z, w, dx2, ds2, dz2, dw2, &bp, &bdl);
            if (S->jac && !(S->worst <= rtol)) { S->worst = worst0_; bp = bdl = -1; }     /* (without a factorization and the solve missed the tolerance: not a direction, as for the correctors below) */
            int take = fmin(bp, bdl) > fmin(ap, ad);
            if (safe == 3) {          /* the larger of the infeasibilities' and the complementarity's remaining fractions after each step */
                double m1 = 0, m2 = 0; const double a1 = fmin(1.0, ap), a2 = fmin(1.0, ad), b1 = fmin(1.0, bp), b2 = fmin(1.0, bdl);
                for (int j = 0; j < n; j++) { if (S->fr[j]) continue; m1 += (x[j] + a1 * dx[j]) * (z[j] + a2 * dz[j]); m2 += (x[j] + b1 * dx2[j]) * (z[j] + b2 * dz2[j]);
                    if (S->bd[j]) { m1 += (s[j] + a1 * ds[j]) * (w[j] + a2 * dw[j]); m2 += (s[j] + b1 * ds2[j]) * (w[j] + b2 * dw2[j]); } }
                m1 /= fmax(ncomp, 1) * mu; m2 /= fmax(ncomp, 1) * mu;
                const double inf = fmax(s_p, s_d) > 1e-3 * fmax(e_g, 1e-300) ? 1.0 : 0.0;   /* (the infeasibilities count while they are not negligible against the gap) */
                const double p1 = fmax(m1, inf * (1.0 - fmin(a1, a2))), p2 = fmax(m2, inf * (1.0 - fmin(b1, b2)));
                take = p2 < p1;
            }
            if (take) {
                memcpy(dx, dx2, sizeof(double) * n); memcpy(dz, dz2, sizeof(double) * n); memcpy(ds, ds2, sizeof(double) * n); memcpy(dw, dw2, sizeof(double) * n); memcpy(dy, dy2, sizeof(double) * m);
                ap = bp; ad = bdl; nsafe++; sigma = sigc;
            } else if (safe == 1) sigma = sigc;          /* (as before: sigma raised even when the centering step was not taken) */
        } }
        /* ---- Gondzio's centrality correctors. (24 October 2026) where the cost ratio allows none, a blocked step (below 0.1)
         * still gets them: the blocking component sits at gamma_f times the mean product (Mehrotra's step rule puts it
         * there), the next direction drives it to its bound again, and the steps stay near zero for several iterations;
         * the correctors lift such outliers (buildingenergy, LP: 12 of 55 iterations with steps of 0.001-0.03, no
         * correctors by the cost ratio). BRISK_LPCORRBLK=k: their number there (0: none) */
        static int corrblk = -1; if (corrblk < 0) { const char *e_ = getenv("BRISK_LPCORRBLK"); corrblk = e_ ? atoi(e_) : 2; }
        /* (2 December 2026) no centrality correctors in an iteration without a factorization. Their number follows from the
         * cost of a solve against a factorization; without a factorization a corrector's solve costs as much as the
         * predictor's or the corrector's own, so by the same rule there is none: the progress of an iteration is bought at
         * 2 solves instead of 5, and since the solves' steps about double from one iteration to the next (the conditioning
         * grows as mu falls), the cheaper iterations reach a smaller mu before a solve passes its budget and the
         * factorizations begin. With the residual rule of these iterations (jac_atol): staircase-18 (LP of the outside
         * benchmark of 30 November) 13 -> 8 factorizations of 5 s, 77 -> 51 s (Gurobi's barrier: 8, 44.7 s); parallel_rows-09
         * (LP) 12 -> 10 factorizations, 12.4 -> 10.7 s. BRISK_LPJACKC=k: k correctors there; -1: as with a factorization */
        static int jackc = -2; if (jackc < -1) { const char *e_ = getenv("BRISK_LPJACKC"); jackc = e_ ? atoi(e_) : 0; }
        const int kc_it = S->jac && jackc >= 0 ? jackc : kcorr == 0 && fmin(ap, ad) < 0.1 ? corrblk : kcorr;
        for (int k = 0; k < kc_it; k++) {
            const double a1 = fmin(1.0, ap), a2 = fmin(1.0, ad);
            if (a1 >= 0.999 && a2 >= 0.999) break;
            /* (24 November 2026) the step a corrector aims at: 1.2 a + 0.2 (it was 1.08 a + 0.08, Gondzio's values of 1996). With the smaller
             * aim a corrector could add at most a tenth to a blocked step; with this one, on Mittelmann's LPs the interior-point method takes
             * s250r10 80 -> 73 iterations, stp3d 41 -> 35, rail4284 64 -> 56, shs1023 123 -> 93, bdry2 138 -> 37; on 51 LPs of 1 to 10 s
             * its time is 0.944 of the former (iterations 0.935; buildingenergy 43 -> 48 and k1mushroom 22 -> 26 lose). 1.1 a + 0.15 gave
             * 0.995 and 1.35 a + 0.3 gave 1.025. BRISK_LPCORRA="f,d": other values (a test) */
            static double caf = -1, cad = 0.2; if (caf < 0) { caf = 1.2; if (getenv("BRISK_LPCORRA")) sscanf(getenv("BRISK_LPCORRA"), "%lf,%lf", &caf, &cad); }
            const double tp = fmin(1.0, caf * a1 + cad), td = fmin(1.0, caf * a2 + cad);
            const double mt = sigma * mu, lo = 0.1 * mt, hi = 10.0 * mt;
            LPV_FOR for (int j = 0; j < n; j++) {
                if (S->fr[j]) { rxz[j] = 0; rsw[j] = 0; continue; }
                double v = (x[j] + tp * dx[j]) * (z[j] + td * dz[j]);
                double t = v < lo ? lo - v : v > hi ? hi - v : 0.0;
                if (t < -hi) t = -hi;
                rxz[j] = t;
                if (S->bd[j]) { v = (s[j] + tp * ds[j]) * (w[j] + td * dw[j]); t = v < lo ? lo - v : v > hi ? hi - v : 0.0; if (t < -hi) t = -hi; rsw[j] = t; } else rsw[j] = 0;
            }
            const double worst0_ = S->worst;
            direction(S, x, s, z, w, zm, zr, zr, rxz, rsw, dx2, dy2, dz2, ds2, dw2, g, rtol, maxcg);
            /* (1 December 2026) without a factorization, a corrector whose solve missed the tolerance (the iteration's budget
             * of steps used up) is not a direction: dropped, with the correctors after it. It was accepted when the step
             * grew; see the Mehrotra corrector above */
            if (S->jac && !(S->worst <= rtol)) { S->worst = worst0_; break; }
            LPV_FOR for (int j = 0; j < n; j++) { dx2[j] += dx[j]; dz2[j] += dz[j]; ds2[j] += ds[j]; dw2[j] += dw[j]; }
            for (int i = 0; i < m; i++) dy2[i] += dy[i];
            double bp, bdl;
            step_max(S, x, s, z, w, dx2, ds2, dz2, dw2, &bp, &bdl);
            if (fmin(1.0, bp) >= a1 + 0.01 * cad || fmin(1.0, bdl) >= a2 + 0.01 * cad) {
                if (!(fmin(1.0, bp) + fmin(1.0, bdl) > a1 + a2)) break;
                memcpy(dx, dx2, sizeof(double) * n); memcpy(dz, dz2, sizeof(double) * n); memcpy(ds, ds2, sizeof(double) * n); memcpy(dw, dw2, sizeof(double) * n); memcpy(dy, dy2, sizeof(double) * m);
                ap = bp; ad = bdl; info->ncorr++;
            } else break;
        }
        /* ---- step lengths. Mehrotra's rule: the blocking component keeps a complementarity product of
         * gamma_f times the mean after the full step, and the step is at least 0.9 of the way to the boundary */
        {
            const double gf = getenv("BRISK_LPGF") ? atof(getenv("BRISK_LPGF")) : 0.01, ga = 0.1;
            const double a1 = fmin(1.0, ap), a2 = fmin(1.0, ad);
            double muf = 0;
            LPV_SUM(muf, if (S->fr[j]) continue; v += (x[j] + a1 * dx[j]) * (z[j] + a2 * dz[j]); if (S->bd[j]) v += (s[j] + a1 * ds[j]) * (w[j] + a2 * dw[j]););
            muf = fmax(muf, 0.0) / fmax(ncomp, 1);
            /* the blocking components */
            int kp = -1, kd = -1, tp_ = 0, td_ = 0; double bp_ = 1e300, bd_ = 1e300;
            {   /* (by chunks on the threads, the first strict minimum of each chunk, the chunks combined in order: the
                 * sequential pass's choice) */
                const int nch = n >= LPV_MIN ? (n + LPV_CH - 1) / LPV_CH : 1, ch = n >= LPV_MIN ? LPV_CH : n;
                double *cb = S->vpart; int *ci = (int *)(S->vpart + 2 * (size_t)nch);
                #pragma omp parallel for schedule(static) if (lpv_par(S))
                for (int c = 0; c < nch; c++) {
                    int kp1 = -1, kd1 = -1, tp1 = 0, td1 = 0; double bp1 = 1e300, bd1 = 1e300; const int j1 = (c + 1) * ch < n ? (c + 1) * ch : n;
                    for (int j = c * ch; j < j1; j++) {
                        if (S->fr[j]) continue;
                        if (dx[j] < 0) { const double t = -x[j] / dx[j]; if (t < bp1) { bp1 = t; kp1 = j; tp1 = 0; } }
                        if (dz[j] < 0) { const double t = -z[j] / dz[j]; if (t < bd1) { bd1 = t; kd1 = j; td1 = 0; } }
                        if (S->bd[j]) {
                            if (ds[j] < 0) { const double t = -s[j] / ds[j]; if (t < bp1) { bp1 = t; kp1 = j; tp1 = 1; } }
                            if (dw[j] < 0) { const double t = -w[j] / dw[j]; if (t < bd1) { bd1 = t; kd1 = j; td1 = 1; } }
                        }
                    }
                    cb[2 * c] = bp1; cb[2 * c + 1] = bd1; ci[4 * c] = kp1; ci[4 * c + 1] = tp1; ci[4 * c + 2] = kd1; ci[4 * c + 3] = td1;
                }
                for (int c = 0; c < nch; c++) {
                    if (cb[2 * c] < bp_) { bp_ = cb[2 * c]; kp = ci[4 * c]; tp_ = ci[4 * c + 1]; }
                    if (cb[2 * c + 1] < bd_) { bd_ = cb[2 * c + 1]; kd = ci[4 * c + 2]; td_ = ci[4 * c + 3]; }
                }
            }
            double fp = 1.0, fd = 1.0;
            if (kp >= 0 && ap < 1.0) {
                const double xk = tp_ ? s[kp] : x[kp], dxk = tp_ ? ds[kp] : dx[kp], zk = tp_ ? w[kp] + a2 * dw[kp] : z[kp] + a2 * dz[kp];
                fp = zk > 0 ? (gf * muf / zk - xk) / (ap * dxk) : 1.0 - ga;
                fp = fmin(fmax(fp, 1.0 - ga), 0.999999);
            }
            if (kd >= 0 && ad < 1.0) {
                const double zk = td_ ? w[kd] : z[kd], dzk = td_ ? dw[kd] : dz[kd], xk = td_ ? s[kd] + a1 * ds[kd] : x[kd] + a1 * dx[kd];
                fd = xk > 0 ? (gf * muf / xk - zk) / (ad * dzk) : 1.0 - ga;
                fd = fmin(fmax(fd, 1.0 - ga), 0.999999);
            }
            if (getenv("BRISK_LPDBG") && kd >= 0) {      /* (the same for the dual step; 1 December 2026) */
                int n2 = 0, n4 = 0, n10 = 0;
                for (int j = 0; j < n; j++) { if (S->fr[j]) continue;
                    double t = dz[j] < 0 ? -z[j] / dz[j] : 1e300; if (S->bd[j] && dw[j] < 0) t = fmin(t, -w[j] / dw[j]);
                    n2 += t < 2 * bd_; n4 += t < 4 * bd_; n10 += t < 10 * bd_; }
                const double xk = td_ ? s[kd] : x[kd], zk = td_ ? w[kd] : z[kd], dxk = td_ ? ds[kd] : dx[kd], dzk = td_ ? dw[kd] : dz[kd];
                printf("     [final dual blocking: column %d%s (%d entries, ub %d, cost %.1e): to the boundary %.3f; x %.2e z %.2e dx/x %.2f dz/z %.2f, product/mu %.1e; the other bound: x %.2e z %.2e dx/x %.2f dz/z %.2f; within 2, 4, 10 times: %d, %d, %d]\n",
                       kd, td_ ? " (its upper bound's multiplier)" : "", S->Ap[kd + 1] - S->Ap[kd], S->bd[kd], S->c[kd], bd_, xk, zk, dxk / xk, dzk / zk, xk * zk / mu,
                       td_ ? x[kd] : S->bd[kd] ? s[kd] : 0.0, td_ ? z[kd] : S->bd[kd] ? w[kd] : 0.0, td_ ? dx[kd] / x[kd] : S->bd[kd] ? ds[kd] / s[kd] : 0.0, td_ ? dz[kd] / z[kd] : S->bd[kd] ? dw[kd] / w[kd] : 0.0, n2, n4, n10);
                if (dbg_a) { const int one = S->Ap[kd + 1] - S->Ap[kd] == 1, ir = one ? S->Ai[S->Ap[kd]] : -1;
                    printf("     [  the predictor there: dx/x %.2f dz/z %.2f, upper bound ds/s %.2f dw/w %.2f; sigma mu / (x z) %.2f", dbg_a[kd] / x[kd], dbg_a[n + kd] / z[kd], S->bd[kd] ? dbg_a[2 * n + kd] / s[kd] : 0.0, S->bd[kd] ? dbg_a[3 * n + kd] / w[kd] : 0.0, sigma * mu / (xk * zk));
                    if (ir >= 0) printf("; row %d: residual %.2e, y %.2e dy %.2e, box %.2e", ir, rb[ir], y[ir], dy[ir], S->bd[kd] ? x[kd] + s[kd] : 0.0);
                    printf("]\n"); }
            }
            if (getenv("BRISK_LPDBG") && kp >= 0) {      /* (a diagnostic of the final step's primal blocking component; 24 November 2026) */
                int n2 = 0, n4 = 0, n10 = 0, nsl = 0;
                for (int j = 0; j < n; j++) { if (S->fr[j]) continue;
                    double t = dx[j] < 0 ? -x[j] / dx[j] : 1e300; if (S->bd[j] && ds[j] < 0) t = fmin(t, -s[j] / ds[j]);
                    n2 += t < 2 * bp_; n4 += t < 4 * bp_; n10 += t < 10 * bp_; if (t < 2 * bp_ && S->Ap[j + 1] - S->Ap[j] == 1 && !S->bd[j]) nsl++; }
                const int one = S->Ap[kp + 1] - S->Ap[kp] == 1, ir = one ? S->Ai[S->Ap[kp]] : -1;
                printf("     [final primal blocking: column %d%s (%d entries, ub %d, cost %.1e): to the boundary %.3f; x %.2e z %.2e dx/x %.2f dz/z %.2f, product/mu %.1e; within 2, 4, 10 times: %d (%d slacks), %d, %d",
                       kp, tp_ ? " (its upper bound's slack)" : "", S->Ap[kp + 1] - S->Ap[kp], S->bd[kp], S->c[kp], bp_, tp_ ? s[kp] : x[kp], tp_ ? w[kp] : z[kp], tp_ ? ds[kp] / s[kp] : dx[kp] / x[kp], tp_ ? dw[kp] / w[kp] : dz[kp] / z[kp], (tp_ ? s[kp] * w[kp] : x[kp] * z[kp]) / mu, n2, nsl, n4, n10);
                if (ir >= 0) { int cnt = 0; for (int j = 0; j < n; j++) for (int q = S->Ap[j]; q < S->Ap[j + 1]; q++) if (S->Ai[q] == ir) cnt++;
                    printf("; row %d (%d entries, a %.2e, b %.2e, residual %.2e): y %.2e dy %.2e", ir, cnt, S->Ax[S->Ap[kp]], S->b[ir], rb[ir], y[ir], dy[ir]); }
                printf("]\n");
            }
            ap = fmin(1.0, fp * ap); ad = fmin(1.0, fd * ad);
        }
        if (nfree == n) { ap = 1.0; ad = 1.0; }
        S->jac_step = S->jac ? fmin(ap, ad) : -1.0;
        LPV_FOR for (int j = 0; j < n; j++) { x[j] += ap * dx[j]; z[j] += ad * dz[j]; if (S->bd[j]) { s[j] += ap * ds[j]; w[j] += ad * dw[j]; } }
        for (int i = 0; i < m; i++) y[i] += ad * dy[i];
        tab_step = fmin(ap, ad);
        fl_ad = ad;
        if (getenv("BRISK_LPDBG") && S->ncg - cg0 > 0) printf("   [iteration %d: %ld solves, %ld steps of the conjugate gradients; without a factorization: %d, the residual limit %.2e]\n", it + 1, (long)(S->nsolve - ns0_), S->ncg - cg0, S->jac, S->jac_atol);
        if (getenv("BRISK_LPDBGN")) { double ym = 0, y1 = 0, zm = 0, z1 = 0, xm = 0, x1 = 0; for (int i = 0; i < m; i++) { ym = fmax(ym, fabs(y[i])); y1 += fabs(y[i]); }
            for (int j = 0; j < n; j++) { zm = fmax(zm, z[j]); z1 += z[j]; xm = fmax(xm, x[j]); x1 += x[j]; }
            printf("     [norms %d: y max %.2e mean %.2e; z max %.2e mean %.2e; x max %.2e mean %.2e]\n", it + 1, ym, y1 / m, zm, z1 / n, xm, x1 / n); }
        if (verbose > 1) printf("%4d %+.9e %+.9e %8.1e %8.1e %8.1e %8.1e %5.3f %5.3f %6.0e %3ld %7.0e %d\n", it + 1, pobj, dobj, e_p, e_d, e_g, mu, ap, ad, sigma, S->ncg - cg0, S->worst, schol_ntiny(S->sc));
    }
    (void)nsafe;
done:
    brisk_itab_end();
    if (getenv("BRISK_LPDBG") || getenv("BRISK_LPPHASES")) fprintf(stderr, "   [LP: the assembly of the normal equations %.3fs of the factorizations' time]\n", S->t_asm);
    { extern void schol_ftime_print(void); if (getenv("BRISK_FTIME")) schol_ftime_print(); }   /* (the sparse factorization's split, as in the SDP and SOCP solvers) */
    if (verbose > 1 && S->njac > 0) printf("     (%ld iterations without a factorization)\n", S->njac);
    if (getenv("BRISK_LPDBG") || getenv("BRISK_LPPHASES")) fprintf(stderr, "   [LP phases: copy %.3fs, scaling %.3fs, pattern and analysis %.3fs, start %.3fs, iterations %.3fs (factorizations %.3fs, of which the dense columns' correction %.3fs, solves %.3fs; %ld factorizations, %ld preconditioner solves, %ld CG steps, %ld solve calls, %ld refinements)]\n", tph0 - t0, tph1 - tph0, tph2 - tph1, tph3 - tph2, lp_time() - tph3, S->t_fact, S->t_dense, S->t_solve, S->nfact, S->nprec, S->ncg, S->nsolve, S->nref);
    if (getenv("BRISK_LPDBG")) printf("   [LP solves: %ld factorizations, %ld directions, %ld solves with the factor (%ld in CG, %ld refinements), %d correctors taken]\n", S->nfact, S->nsolve, S->nprec, S->ncg, S->nref, info->ncorr);
    if (xop >= 0 && status != 0 && xkx) {     /* (an extra iteration for the crossover failed or was stopped: the converged point) */
        memcpy(x, xkx, sizeof(double) * n); memcpy(s, xks, sizeof(double) * n); memcpy(z, xkz, sizeof(double) * n); memcpy(w, xkw, sizeof(double) * n); memcpy(y, xky, sizeof(double) * m);
        info->pobj = xkv[0]; info->dobj = xkv[1]; info->pinf = xkv[2]; info->dinf = xkv[3]; info->gap = xkv[4];
        info->why[0] = 0; status = 0; rowpend = -1;
    }
    free(xkx); free(xks); free(xkz); free(xkw); free(xky);
    if (rowpend >= 0 && status != 0) {     /* (the row-by-row test not reached: the point converged by the norms, as before) */
        memcpy(x, rkx, sizeof(double) * n); memcpy(s, rks, sizeof(double) * n); memcpy(z, rkz, sizeof(double) * n); memcpy(w, rkw, sizeof(double) * n); memcpy(y, rky, sizeof(double) * m);
        info->pobj = rkv[0]; info->dobj = rkv[1]; info->pinf = rkv[2]; info->dinf = rkv[3]; info->gap = rkv[4];
        if (verbose > 1) printf("  the point converged by the norms returned (iteration %d)\n", rowpend);
        info->why[0] = 0; status = 0;
    }
    free(rkx); free(rks); free(rkz); free(rkw); free(rky);
    if ((status == 3 || status == 4) && xb && bsave < blast) {
        memcpy(x, xb, sizeof(double) * n); memcpy(s, sb, sizeof(double) * n); memcpy(z, zb, sizeof(double) * n); memcpy(w, wb, sizeof(double) * n); memcpy(y, yb, sizeof(double) * m);
        info->pobj = bv[0]; info->dobj = bv[1]; info->pinf = bv[2]; info->dinf = bv[3]; info->gap = bv[4];
        if (verbose > 1) printf("  the best iterate returned (iteration %d, errors %.1e)\n", (int)bv[5], bsave);
    }
    free(xb); free(sb); free(zb); free(wb); free(yb);
    info->status = status; info->iters = it; info->time = lp_time() - t0;
    if (getenv("BRISK_LPITLINE")) { fprintf(stderr, "[interior-point method ended: %d iterations, status %d, %d rows, %d columns]\n", it, status, m, n); fflush(stderr); }   /* (for the harness of iteration counts, bench/lp_fable/ipmit/pert/run4.sh, which stops the run here) */
    info->nfact = S->nfact; info->nsolve = S->nsolve; info->ncg = S->ncg; info->ntiny = S->ntiny; info->t_fact = S->t_fact; info->t_solve = S->t_solve;
    /* the solution of the problem as given */
    for (int j = 0; j < n; j++) { xout[j] = x[j] * S->cs[j] * bsc; if (zout) zout[j] = (z[j] - w[j]) * csc / S->cs[j]; if (zl) zl[j] = z[j] * csc / S->cs[j]; if (wu) wu[j] = w[j] * csc / S->cs[j]; }
    for (int i = 0; i < m; i++) yout[i] = y[i] * S->rs[i] * csc;
    schol_set_solve_seq(0);
    free(x); free(s); free(z); free(w); free(y); free(dx); free(ds); free(dz); free(dw); free(dy); free(dx2); free(ds2); free(dz2); free(dw2); free(dy2);
    free(rb); free(ru); free(rc); free(rxz); free(rsw); free(g); free(zr); free(zm);
    lps_free(S);
    return status;
}

/* ---- 18 October 2026 (LP/SOCP): the dual form ----
 * The bounded standard form  min c'x, A x = b, x_F free, 0 <= x_B <= u_B, x_L >= 0  has the dual
 *     max b'y - u_B'w   s.t.   A_j'y = c_j (j in F),  A_j'y + z_j - w_j = c_j (j in B),  A_j'y + z_j = c_j (j in L),  z, w >= 0.
 * A column of L with one entry a_ij (a slack, the positive or negative part of a residual) makes its dual row
 * a bound on y_i, a_ij y_i <= c_j; the other columns (the set R) stay rows. In BRISK's form the dual is then
 *     min -b'y + u'w   s.t.   A_R'y + z - w = c_R,   lo <= y <= up   (y_i shifted to a bound, reflected or free),
 * with |R| rows instead of m: an L1, Chebyshev or quantile regression with N residuals and p coefficients has
 * p rows instead of N (its p free columns, which the primal's normal equations can only take as dense columns,
 * are equality rows of the dual). The primal point is recovered from the dual's multipliers: x_j = -ytilde_j
 * for j in R, and the singleton columns from the multipliers of the bounds of y_i, a_ij x_j = -(zl_i - wu_i)
 * (sign +1) or +zl_i (y_i reflected); a singleton column whose bound is not the tightest one on its y_i is 0. */
static double ne_dense_nnz(const LpS *T) { double s = 0; for (int d = 0; d < T->nd; d++) s += T->Ap[T->dcol[d] + 1] - T->Ap[T->dcol[d]]; return s; }
static void ne_cost(int m, int n, const int *Ap, const int *Ai, const double *Ax, LpNeCost *C, double budget) {
    /* (24 October 2026) the dense-column choice's own estimate of the form it chose, when it made one: the same analysis
     * (the same threshold and budget; a chosen candidate was below its budget, so its estimate is exact) was made
     * again here (irish-electricity, LP: 0.38 s of the default rule's analysis repeated) */
    LpNeCost Ch; memset(&Ch, 0, sizeof Ch); Ch.ok = -1;
    const double tq0 = lp_time();
    const double thr = ne_dense_choice(m, n, Ap, Ai, Ax, 0, budget, &Ch);
    if (getenv("BRISK_LPDBG")) printf("     [ne_cost %d x %d: the dense-column choice %.3fs (its estimate %s)]\n", m, n, lp_time() - tq0, Ch.ok >= 0 ? "taken" : "none");
    if (Ch.ok >= 0) { *C = Ch; C->dthr = thr; return; }
    LpS T; memset(&T, 0, sizeof T); T.m = m; T.n = n; T.est = 1; T.est_budget = budget; T.dthr = thr;
    C->dthr = T.dthr;
    T.Ap = (int *)Ap; T.Ai = (int *)Ai; T.Ax = (double *)Ax;
    const double tq1 = lp_time();
    C->ok = ne_setup(&T, 1) == 0;
    if (getenv("BRISK_LPDBG")) printf("     [ne_cost %d x %d: the analysis %.3fs (ok %d, a lower bound %.3g)]\n", m, n, lp_time() - tq1, C->ok, T.est_lb);
    C->dnz = ne_dense_nnz(&T); C->ndb = T.est_ndb; C->pat = T.est_pat; C->lb = C->ok && T.est_stop; C->bord = 0;
    if (C->ok && T.est_lb > 0) { C->flops = T.est_lb; C->lnz = (double)T.est_w; C->nd = T.nd; T.Ap = NULL; T.Ai = NULL; T.Ax = NULL; lps_free(&T); return; }
    C->flops = C->ok ? schol_flops(T.sc) : 1e300; C->lnz = C->ok ? (double)schol_nnz(T.sc) : 1e300; C->nd = T.nd; C->upd = C->ok ? schol_upd_entries(T.sc) : 0;
    T.Ap = NULL; T.Ai = NULL; T.Ax = NULL;
    lps_free(&T);
}
/* (2 November 2026) the cost of a form with the ordering its factorization would use (the nested dissection when it pays,
 * as ne_setup decides), at the dense-column threshold dthr already chosen: AMD's count, which the estimates use for speed,
 * depends on the order of the input and can be far above the dissection's (the dual form of genus-sym-g62-2, LP: 2.8e10 or
 * 1.2e10 by AMD depending on the order of the rows, 9e8 by the dissection) */
static void ne_cost_nd(int m, int n, const int *Ap, const int *Ai, const double *Ax, double dthr, double budget, const long *sepsz, const int *seppos, LpNeCost *C) {
    LpS T; memset(&T, 0, sizeof T); T.m = m; T.n = n; T.est = 1; T.est_nd = 1; T.est_budget = budget; T.dthr = dthr; T.sepsz = (long *)sepsz; T.seppos = (int *)seppos;     /* (the caller's sizes: not freed here) */
    T.Ap = (int *)Ap; T.Ai = (int *)Ai; T.Ax = (double *)Ax;
    C->dthr = dthr; C->ok = ne_setup(&T, 1) == 0 && T.sc;
    C->dnz = ne_dense_nnz(&T); C->nd = T.nd; C->bord = C->ok ? T.bord : 0; C->pat = 0; C->ndb = 0; C->lb = 0; C->full = 0;
    C->flops = C->ok ? schol_flops(T.sc) : 1e300; C->lnz = C->ok ? (double)schol_nnz(T.sc) : 1e300; C->upd = C->ok ? schol_upd_entries(T.sc) : 0;
    if (T.est_lb > 0) { C->ok = 0; C->flops = 1e300; }        /* (above the budget, or stopped: it cannot win) */
    T.Ap = NULL; T.Ai = NULL; T.Ax = NULL;
    lps_free(&T);
}
/* (14 November 2026, ISSUES 880) for the simplex method's automatic choice between the simplex method and this method (simplex.c,
 * auto_wp): the factorization's flops and factor entries of M M' (M: m rows, n columns, its dense columns already left out) with the
 * ordering the factorization uses (ne_cost_nd), within tmax seconds and below budget flops; returns 0 when it is not made. AMD's count,
 * which that prediction used alone, can be several times the dissection's: triptim4's root LP (LP) 5.4e10 flops an iteration against
 * the factorization's 7.1e9, and the simplex method ran 59 s before the switch to this method's 10 s */
static void sort_cols(int n, const int *Ap, int *Ai, double *Ax);
int lp_ne_cost_nd(int m, int n, const int *Ap, const int *Ai, double budget, double tmax, double *flops, double *lnz) {
    const int nz = Ap[n];
    int *Ai2 = xm(sizeof(int) * ((size_t)nz + 1)); double *Ax2 = xm(sizeof(double) * ((size_t)nz + 1));
    memcpy(Ai2, Ai, sizeof(int) * (size_t)nz); for (int p = 0; p < nz; p++) Ax2[p] = 1.0;
    sort_cols(n, Ap, Ai2, Ax2);
    const double dl0 = ne_dl, t0 = lp_time();
    ne_dl = ne_dl > 0 ? fmin(ne_dl, t0 + tmax) : t0 + tmax;
    LpNeCost C; memset(&C, 0, sizeof C);
    ne_cost_nd(m, n, Ap, Ai2, Ax2, 1e300, budget, NULL, NULL, &C);
    ne_dl = dl0;
    free(Ai2); free(Ax2);
    if (!C.ok || C.flops >= 1e300) return 0;
    *flops = C.flops; *lnz = C.lnz;
    return 1;
}
/* the cost of one iteration in flops: a factorization (with the dense columns' solves and Schur complement)
 * and about ten solves and products with A (the predictor, the corrector, the correctors, the refinement).
 * (22 October 2026: the dense columns as ne_factor and ne_prec treat them: V = M_s^-1 A_d, nd solves of 4 lnz + 2 m;
 * G = Theta_d^-1 + A_d' V, nd dot products over the dense columns' entries, 2 nd dnz; its Cholesky nd^3 / 3; each solve
 * V' r and V g, 4 nd m. The term was 2 nd^2 m, the cost of A_d' V as if A_d were dense: neos-4763324-toguru's dual
 * form (53,824 rows, 232 columns of 231 entries apart) was priced at 2.4e10 flops an iteration against the primal's
 * 3.4e9, where Gurobi's barrier takes that dual form with a factor of 3e7 operations) */
static double ne_iter_cost(const LpNeCost *C, int m, long nnz) {
    /* (28 October 2026, the night) an estimate that did not complete costs "too much": its other fields may never have
     * been set (the dense-column choice's estimates stopped by the deadline before they began), and they were read: a form
     * priced at -8.55e20 flops, z26 (LP) with a time limit that expired in the analysis */
    if (!C->ok) return 1e300;
    /* (25 November 2026) the dense columns as the border of the factorization (ne_setup's bordered matrix), counted by its
     * analysis: flops and lnz are the bordered factor's, the border's rows, the Schur complement and its solves in them */
    /* (25 November 2026, a test: BRISK_LPUPDW=w, 0 by default) the factorization's cost in time: its operations and w times
     * the entries of the updates between supernodes (schol_upd_entries), in operations of the dense kernels */
    static double updw = -1; if (updw < 0) { const char *e_ = getenv("BRISK_LPUPDW"); updw = e_ ? atof(e_) : 0.0; }
    if (C->bord) return C->flops + updw * C->upd + 10.0 * (4.0 * C->lnz + 4.0 * (double)nnz);
    const double nd = C->nd;
    /* (each solve's correction: a pass over V or a second solve, whichever is cheaper, as ne_setup chooses) */
    const double corr = nd > 0 ? fmin(4.0 * nd * m, 4.0 * C->lnz + 2.0 * C->dnz) : 0.0;
    return C->flops + updw * C->upd + nd * (4.0 * C->lnz + 2.0 * m) + 2.0 * nd * C->dnz + nd * nd * nd / 3.0 + 10.0 * (4.0 * C->lnz + 4.0 * (double)nnz + corr);
}
static double ne_iter_cost_of(const LpS *S) {
    LpNeCost C; memset(&C, 0, sizeof C); C.dthr = S->dthr; C.dnz = ne_dense_nnz(S); C.flops = schol_flops(S->sc); C.lnz = (double)schol_nnz(S->sc); C.upd = schol_upd_entries(S->sc); C.nd = S->nd; C.ok = 1; C.bord = S->bord;
    return ne_iter_cost(&C, S->m, S->Ap[S->n]);
}
/* 21 October 2026 (the night): which columns are dense, by cost. The default rule takes a column as dense when it is
 * longer than 10 times the mean, 50 entries and a tenth of the rows; the last bound keeps semi-dense columns in the
 * factor, where on a problem of many rows each one's clique can fill it: ex9 in its dual form (8,479 rows), 94 columns of
 * 100 to 196 entries (the mean 13) made 2.87e7 entries and 1.30e11 flops a factorization; apart (the Woodbury formula),
 * 1.30e7 and 2.5e10, Gurobi's own counts on that form. When the rule without the tenth of the rows finds 1 to 400 columns
 * more than the default, the iteration cost of both choices (ne_iter_cost: the factorization by AMD's count, the dense
 * columns' solves and Schur complement, ten solves) is computed and the looser rule kept when it costs at most 0.7 of
 * the other (a margin for the formula's accuracy, which the method checks and falls back from). Returns the threshold
 * to use, 0 for the default rule. With a budget (the cost model's estimate of
 * a form against the other form's cost; 0: none) both analyses stop at it, a choice above it costing "more than the
 * budget" (22 October 2026, the night: sorrell3 folded, the analysis of its primal form with the 271 columns apart, 4.3e9
 * flops against the dual form's 9e6, took 3.8 s of its 4.5 s). */
static void ne_cost_thr(int m, int n, const int *Ap, const int *Ai, const double *Ax, LpNeCost *C, double budget, double thr, const volatile double *cap);
static int lp_dcbord(void) { static int v = -1; if (v < 0) { const char *e_ = getenv("BRISK_LPDCBORD"); v = e_ ? atoi(e_) : 0; } return v; }   /* (in test, 25 November 2026: off; 1: the candidates priced with their border, and the candidates past a tie of the longest columns) */
static int cmp_int_desc(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return x > y ? -1 : x < y; }
/* the dense-column choice's candidates (thresholds: the columns longer than cand[c] are kept apart) and *n0, the number of
 * columns the default rule keeps apart; 0 candidates when there is none */
static int ne_dense_cands(int m, int n, const int *Ap, double *cand, int *n0p) {
    *n0p = 0;
    if (m < 500 || n < 1) return 0;
    const long nz = Ap[n];
    const double avg = (double)nz / n, thr0 = fmax(fmax(50.0, 10.0 * avg), 0.1 * m), thr1 = fmax(50.0, 10.0 * avg);
    int n0 = 0;
    for (int j = 0; j < n; j++) if (Ap[j + 1] - Ap[j] > thr0) n0++;
    /* (1 December 2026) the default rule keeps them apart only when they are at most 400 and under a quarter of the columns
     * (ne_dense_cols); above, it keeps none, and the count here is 0: the same columns are then a candidate priced by its
     * cost like any other. With the count as it stood they were taken as already apart and never offered:
     * portfolio_tail-25 (LP of the outside benchmark of 30 November 2026; 4,558 scenario rows, 402 full columns, one an
     * asset): no column apart, a dense factor of 3.2e10 flops and 4.2e9 products to assemble it at every iteration,
     * 26 s where Gurobi's barrier takes 1.75 s with the columns apart */
    if (!(n0 <= 400 && n0 < n / 4)) n0 = 0;
    *n0p = n0;
    /* (22 October 2026) the candidates: the columns longer than thr1 (as before), and the K longest for K = 32, 64, ...
     * up to LP_NDMAX and a quarter of the columns, each as the threshold "longer than the (K+1)-th longest", columns of
     * at least 3 times the mean length and 10 entries; the cheapest by ne_iter_cost, taken when it costs at most 0.7 of the
     * default rule's. The cap of 400 dense columns and the single looser threshold missed atlanta-ip (LP): 627 columns of
     * 51 to 1,071 entries, none apart, a factor of 3.1e10 flops against Gurobi's 2.2e9 with 237 apart */
    int *len = xm(sizeof(int) * (size_t)(n + 1));
    for (int j = 0; j < n; j++) len[j] = Ap[j + 1] - Ap[j];
    qsort(len, (size_t)n, sizeof(int), cmp_int_desc);
    int nc = 0, cnts[17];                             /* (cnts: the number of columns each candidate keeps apart) */
    { int n1 = 0; for (int j = 0; j < n; j++) if (len[j] > thr1) n1++;
      if (n1 > n0 && n1 <= LP_NDMAX && n1 < n / 4) { cnts[nc] = n1; cand[nc++] = thr1; } }
    for (int K = 32; K <= LP_NDMAX && K < n / 4 && nc < 16; K *= 2) {
        const double t = len[K];                     /* columns longer than the (K+1)-th: at most K of them */
        if (t < fmax(10.0, 3.0 * avg)) break;
        if (len[0] <= t) { if (lp_dcbord()) continue; break; }                  /* (25 November 2026: the K + 1 longest of one length: a larger K may reach shorter ones; it ended the candidates. fhnw-binschedule1, LP: about 500 columns of 298 entries; dlr1, LP: 100 of 338) */
        int cnt = 0; while (cnt < n && len[cnt] > t) cnt++;
        if (cnt <= n0) continue;
        int dup = 0; for (int c = 0; c < nc; c++) dup |= cand[c] == t || cnts[c] == cnt;   /* (24 November 2026: or the same columns under another threshold) */
        if (!dup) { cnts[nc] = cnt; cand[nc++] = t; }
    }
    free(len);
    return nc;
}
static double lp_dcskip(void) { static double v = -1; if (v < 0) { const char *e_ = getenv("BRISK_LPDCSKIP"); v = e_ && atof(e_) >= 1.0 ? atof(e_) : 1.0; } return v; }   /* (BRISK_LPDCSKIP: a test) */
#define LP_DCSKIP lp_dcskip()    /* (ne_dense_choice: the factor by which a candidate's factor must pass its cap for the candidates after it to be skipped: 1; 2 gave the same choices on the 142 LPs of formcap_scan5.txt and 1 s more on splice1k1) */
/* the most of the nt tasks that can build their patterns at the same time: the largest k sizes (products) within 8e7 in all */
static int lp_par_fit(const double *sz, int nt, int kmax) {
    double t[17]; if (nt > 17) nt = 17;
    for (int a = 0; a < nt; a++) t[a] = sz[a];
    for (int a = 0; a < nt; a++) for (int b = a + 1; b < nt; b++) if (t[b] > t[a]) { const double x = t[a]; t[a] = t[b]; t[b] = x; }
    int k = kmax < nt ? kmax : nt; if (k < 1) k = 1;
    for (;;) { double sum = 0; for (int a = 0; a < k; a++) sum += t[a]; if (k <= 1 || sum <= 8e7) break; k--; }
    return k;
}
/* The choice: the cheapest candidate when it costs at most 0.7 of the default rule's estimate, else the default rule; a
 * form whose choice costs more than the budget is reported above it, always in the same way (it loses). The rule, stated
 * for one estimate after the other in nested order (the candidates from the most columns apart to the fewest: one that
 * keeps fewer apart has a pattern that contains the pattern of one that keeps more; then the default rule, whose pattern
 * contains them all):
 *   - a candidate's cap is the budget and the cost of the best candidate before it; one whose dense columns' part alone is
 *     above the cap, or whose cost is, is not chosen;
 *   - a candidate whose factor alone is above its cap (its pattern's bound w^2 / m or its ordering's count, stopped there;
 *     LP_DCSKIP times the cap, 1) is not chosen, and the candidates after it are not estimated: on the larger patterns the
 *     factor would cost about as much or more (15 November 2026: z26's primal form, LP, 8 candidates above the budget,
 *     1.4-2.0 s of AMD each, for a solve of 2.3 s by the dual form);
 *   - the default rule's estimate is always made, against the best candidate's cost / 0.7, or the budget when there is none.
 * "About as much or more" is not a bound: AMD's count is the count of one ordering and is not monotone on nested patterns.
 * neos-5188808-nattai's dual form (LP): a candidate above 2.1e8 where the default rule's larger pattern counts 6.9e7;
 * ex10's dual form (LP): 1.64e10 with 15 columns apart, 1.31e10 with none. In both the default rule's pattern is the one
 * that counts less (AMD puts its dense rows last). Hence the default rule's estimate is never skipped on a candidate's
 * count: before 24 November it was (on one thread, against a budget), and
 * a form whose default rule was well within the budget could be dropped (nattai's dual form when it is the second to be
 * estimated: 9.6e7 an iteration against a budget of 1.05e8, the primal form's 2.1e8 taken).
 * The same result at any thread count (24 November 2026; before, the skip was made on one thread only, and on the
 * threads every estimate lowered the caps of all others with no skip, so the choice could differ between one thread and
 * several): on the threads the estimates start in the nested order and run together, when the patterns are not large (a
 * bound of 4e7 entries over the threads: each estimate holds its pattern and AMD's work), and the rule is applied to the
 * results in the order, as far as they have ended (the loop over rp). For that a candidate that runs is stopped only at
 * LP_DCSKIP times a cap taken from the budget and from completed candidates before it in the order: that cap is never
 * below the rule's, so a stopped candidate is one the rule stops too, and one that completes has its exact count for the
 * rule. When the rule skips the candidates after one, those running are stopped (a cap of 1) and their results dropped.
 * The estimates start from the most columns apart, the smallest pattern and the cheapest estimate (before, the default
 * rule's first and the candidates in reverse: neos3's primal form, LP, without a budget, three threads: the default rule's
 * estimate and two candidates' took 0.9 s each for patterns of 7 to 11 million entries, and the candidate with 446
 * columns apart, 0.001 s and the choice, waited for a thread). BRISK_LPDCNEST=0: no candidate skipped (a test).
 * History: 22-25 October the candidates, budgets and shared caps; 31 October and 15 November the skips on one thread */
static double ne_dense_choice_len(int m, int n, const int *Ap, const int *Ai, const double *Ax, int verbose, double budget, LpNeCost *out) {
    { const char *e_ = getenv("BRISK_LPDTHR"); if (e_) return atof(e_); }      /* (a test, 25 November 2026) the threshold given: the columns longer than it are kept apart; 0: the default rule */
    double cand[16]; int n0 = 0;
    const int nc = ne_dense_cands(m, n, Ap, cand, &n0);
    if (nc == 0) return 0;
    const long nz = Ap[n];
    const double tdc0 = lp_time(), INF = 1e300;
    LpNeCost C0, Cc[17]; memset(&C0, 0, sizeof C0); memset(Cc, 0, sizeof Cc);
    int npar = 1; const int ntask = nc + 1;          /* (the default rule's estimate is the last task) */
    double szt[17]; int nparmax = 1;
#ifdef _OPENMP
    if (!omp_in_parallel()) {
        double pb = m; for (int j = 0; j < n; j++) { const double l = Ap[j + 1] - Ap[j]; pb += 0.5 * l * (l - 1); }
        npar = omp_get_max_threads(); if (npar > ntask) npar = ntask;
        nparmax = npar;
        /* (25 November 2026) the bound on the patterns built at the same time by the tasks' own sizes, the npar largest, and
         * at 8e7 products in all (it was npar times the full pattern's products within 4e7): the candidates with many
         * columns apart have small patterns, and the estimates of dlr1 (LP: seven, 2.3e7 products at most, 7.1 s) and of
         * fhnw-binschedule1 (LP: 1.8e7 and 5.4e7 products, 11.8 and 23.3 s) ran one after the other on a machine with
         * idle threads. The factorization that follows needs more memory than these patterns */
        for (int c = 0; c < nc; c++) { double p_ = m; for (int j = 0; j < n; j++) { const double l = Ap[j + 1] - Ap[j]; if (l <= cand[c]) p_ += 0.5 * l * (l - 1); } szt[c] = p_; }
        szt[nc] = pb;
        npar = lp_par_fit(szt, ntask, npar);
    }
#endif
    double bud = budget > 0 ? budget : 0; if (bud >= 1e299) bud = 0;
    const double dl0 = ne_dl; const volatile int *sf0 = ne_stopf;
    static int dcnest = -1; if (dcnest < 0) { const char *e_ = getenv("BRISK_LPDCNEST"); dcnest = e_ ? atoi(e_) : 2; }
    int ord[17]; for (int k = 0; k < ntask; k++) ord[k] = k;
    for (int a = 1; a < nc; a++) { const int t = ord[a]; int b = a - 1; while (b >= 0 && cand[ord[b]] > cand[t]) { ord[b + 1] = ord[b]; b--; } ord[b + 1] = t; }
    /* (the state, under the critical section; positions in the order: 0 .. nc - 1 the candidates, nc the default rule) */
    int fin[17] = { 0 }, rp = 0;           /* ended; the positions below rp have had the rule applied */
    volatile int skipc = nc;               /* the candidates at positions from here on are skipped */
    volatile int skipd = 0;                /* the default rule's estimate is skipped */
    double rbest = INF; int rbi = -1;      /* the best candidate the rule has accepted, its index */
    double cdone[17];                      /* by position: a completed candidate's cost */
    volatile double capk[17];              /* by position: the cap its estimate reads while it runs (1: stop at once) */
    for (int k = 0; k < ntask; k++) { cdone[k] = INF; capk[k] = k < nc ? LP_DCSKIP * bud : bud / 0.7; }
    /* (25 November 2026) the default rule's estimate first when the candidates' matrices are about its own. A candidate is
     * taken only at 0.7 of the default rule's cost; when the first candidate that will be estimated (the most columns apart
     * whose dense part is within the budget) leaves a matrix whose normal equations take at least half the products of the
     * default rule's (sum over the columns left in of len (len + 1) / 2), its estimate costs about as much as the default
     * rule's, and so does every candidate's after it. The default rule's estimate is then made first, and the candidates'
     * budget is the smaller of the budget and 0.7 of its cost: the rule below stops the first candidate whose factor alone
     * is above that and skips those after it. ns1687037's dual form (LP, 12,875 rows, 6,000 columns of 226 to 364 entries):
     * eight candidates cut out of columns of nearly one length, each a full ordering, 3.0 s for a solve of 11 s; the
     * default rule's estimate and one stopped candidate now; dlr1's primal form (LP): seven orderings of 680,730 rows, 18.9 ->
     * 6.0 s. The same at any thread count (made before the threads start, on a test that does not read their number). */
    double budc = bud; int c0done = 0;
    {
        static int def1 = -1; if (def1 < 0) { const char *e_ = getenv("BRISK_LPDCDEF1"); def1 = e_ ? atoi(e_) : 1; }
        const double avg_ = (double)nz / n; double thr0_ = fmax(fmax(50.0, 10.0 * avg_), 0.1 * m);
        { int nd0_ = 0; for (int j = 0; j < n; j++) nd0_ += Ap[j + 1] - Ap[j] > thr0_; if (!(nd0_ <= 400 && nd0_ < n / 4)) thr0_ = 1e300; }      /* (1 December 2026: past its cap the default rule keeps no column apart, ne_dense_cands) */
        int kf = -1;
        for (int k = 0; k < nc && kf < 0; k++) {
            double ndk = 0; for (int j = 0; j < n; j++) if (Ap[j + 1] - Ap[j] > cand[ord[k]]) ndk++;
            const double lbdk = 6.0 * ndk * (double)m + ndk * ndk * ndk / 3.0 + 40.0 * ((double)m + (double)nz);
            if (bud <= 0 || lbdk <= bud) kf = k;
        }
        if (def1 && kf >= 0 && !ne_expired()) {
            double aw0 = 0, awf = 0; const double tf = cand[ord[kf]];
            double pb0 = 0;
            for (int j = 0; j < n; j++) { const double l = Ap[j + 1] - Ap[j]; pb0 += 0.5 * l * (l - 1.0); if (l <= thr0_) aw0 += 0.5 * l * (l + 1.0); if (l <= tf) awf += 0.5 * l * (l + 1.0); }
            /* only where the estimates run one after the other at any thread count (the patterns' bound of 4e7 entries over the
             * threads allows no second thread: the test of npar above for two threads; aw0 + m is its pb). Where they run
             * together the default rule's estimate first would only add its time: opm2-z10-s4 (LP) 0.75 -> 1.4 s */
            if (aw0 <= 2.0 * awf && 2.0 * (pb0 + m) > 4e7) {
                C0.ok = 0; C0.lb = 0; C0.full = 0; C0.flops = C0.lnz = 1e300; C0.nd = 0; C0.dnz = 0; C0.dthr = 0; C0.pat = 0; C0.ndb = 0;
                ne_cost_thr(m, n, Ap, Ai, Ax, &C0, 0.0, 0.0, &capk[nc]);
                c0done = 1;
                if (C0.ok && !C0.lb) { const double c0_ = 0.7 * ne_iter_cost(&C0, m, nz); budc = bud > 0 ? fmin(bud, c0_) : c0_; }
                if (getenv("BRISK_LPDBG")) printf("   [dense columns: the default rule's estimate first (the products %.3g, the first candidate's %.3g): the candidates' budget %.3g]\n", aw0, awf, budc);
                for (int k = 0; k < nc; k++) capk[k] = LP_DCSKIP * budc;
            }
        }
    }
    /* (the default rule's estimate made above: the candidates alone share the bound) */
    if (c0done && nparmax > 1) npar = lp_par_fit(szt, nc, nparmax < nc ? nparmax : nc);
    const int pm_ = brisk_par_mark();
    #pragma omp parallel for num_threads(npar) schedule(dynamic, 1) if (npar > 1)
    for (int k = 0; k < ntask; k++) {
        const int c = ord[k];
        LpNeCost *E = c == nc ? &C0 : &Cc[c];
        ne_dl = dl0; ne_stopf = sf0;
        if (!(c == nc && c0done)) {
            E->ok = 0; E->lb = 0; E->full = 0; E->flops = E->lnz = 1e300; E->nd = 0; E->dnz = 0; E->dthr = 0; E->pat = 0; E->ndb = 0;
            /* (8 December 2026, the C library's audit, ISSUES 978) an allocation that fails in an estimate ends it (not chosen); raised after the region */
            if ((c == nc ? !skipd : k < skipc) && !ne_expired())
                BRISK_PAR_GUARD(ne_cost_thr(m, n, Ap, Ai, Ax, E, 0.0, c == nc ? 0.0 : cand[c], &capk[k]), (E->ok = 0, E->flops = E->lnz = 1e300));
        }
        #pragma omp critical(lp_dccap)
        {
            fin[k] = 1;
            if (c != nc && E->ok && !E->lb) cdone[k] = ne_iter_cost(E, m, nz);
            while (rp < ntask && fin[rp]) {      /* (the rule, on the results in the order) */
                const int cr = ord[rp];
                LpNeCost *R = cr == nc ? &C0 : &Cc[cr];
                if (cr == nc) { if (skipd && !c0done) { R->ok = 0; R->lb = 0; R->flops = R->lnz = 1e300; R->nd = 0; R->dnz = 0; R->dthr = 0; } }
                else if (rp >= skipc) { R->ok = 0; R->lb = 0; R->flops = R->lnz = 1e300; R->nd = 0; R->dnz = 0; R->dthr = 0; cdone[rp] = INF; }
                else if (R->ok) {
                    const double rc = fmin(budc > 0 ? budc : INF, rbest), cost = ne_iter_cost(R, m, nz), ndr = R->nd;
                    const double lbd = ndr > 0 ? 6.0 * ndr * (double)m + ndr * ndr * ndr / 3.0 + 40.0 * ((double)m + (double)nz) : 0.0;   /* (ne_setup's bound of the dense columns' part) */
                    /* a complete estimate on a full pattern: every pattern after it is the same full pattern with the same factor,
                     * so when the factor alone is above the cap none after it is accepted, and above the default rule's cap the
                     * default rule's estimate is not needed either (exact, no margin). splice1k1's dual form (LP, 3,252 rows): four
                     * candidates and the default rule, each the full matrix at 2.34e9 flops against a budget of 1.32e9, 0.25 s each */
                    const double rdef = rbest < INF ? rbest / 0.7 : bud;
                    if (rc < INF && R->full && !R->lb && R->flops > rc) { if (dcnest) { skipc = rp + 1; if (rdef > 0 && R->flops > rdef) skipd = 1; } }
                    else if (rc < INF && lbd > rc) { }                              /* (above the cap by its dense columns: not chosen) */
                    else if (rc < INF && (R->lb || R->flops > LP_DCSKIP * rc)) {    /* (its factor above LP_DCSKIP times the cap, stopped there or complete) */
                        if (dcnest) skipc = rp + 1;
                        if (getenv("BRISK_LPDBG")) printf("   [dense columns: the candidate with %d columns apart is above its cap by its factor (%.3g, the cap %.3g): the candidates with fewer apart not estimated]\n", R->nd, R->flops, rc);
                    }
                    else if (!R->lb && cost <= rc && cost < rbest) { rbest = cost; rbi = cr; }
                }
                rp++;
            }
            /* the caps of those that run or will */
            double bk = budc > 0 ? budc : INF;    /* (the candidates' budget and the completed candidates before position j) */
            for (int j = 0; j < nc; j++) { capk[j] = j >= skipc ? 1.0 : bk < INF ? LP_DCSKIP * bk : 0.0; if (cdone[j] < bk) bk = cdone[j]; }
            capk[nc] = skipd ? 1.0 : rbest < INF ? rbest / 0.7 : bud > 0 ? (rp >= nc ? bud : bud / 0.7) : 0.0;   /* (while candidates are open, one within the budget may yet be accepted) */
        }
    }
    brisk_par_raise(pm_);
    /* (25 November 2026) the candidates priced as they are factorized. ne_iter_cost charges every column kept apart a solve
     * with the whole factor (the Woodbury formula: 4 lnz + 2 m each). The factorization keeps them as a border instead
     * (ne_setup's bordered matrix: each column a further vertex ordered after the sparse part), and a column of a few
     * hundred entries reaches only the part of the factor above its rows: the border's rows are sparse and its cost is far
     * below the formula's. So a candidate whose sparse part alone (its factor and the ten solves) is below what it must
     * beat, the budget, 0.7 of the default rule's cost and the best candidate by the formula, is priced by the analysis of
     * its bordered matrix (ne_cost_nd, stopped at that target): the one with the most columns apart and the one with the
     * fewest, two analyses at most. fhnw-binschedule1 (LP): 840 columns of about 295 entries kept apart by Gurobi, a factor
     * of 9.2e10 operations against 5.7e11 with all columns in; dlr1 (LP): 126 columns, 3.1e10 against 4.9e10.
     * In test: BRISK_LPDCBORD=1 turns it on (off by default until measured on sets). */
    {
        const int dcb = lp_dcbord();
        const char *eb_ = getenv("BRISK_LPBORDER");
        double tgt = fmin(budc > 0 ? budc : INF, rbest);
        if (C0.ok && !C0.lb) tgt = fmin(tgt, 0.7 * ne_iter_cost(&C0, m, nz));
        if (dcb && !(eb_ && atoi(eb_) <= 0) && tgt < INF && !ne_expired()) {
            int pick[2] = { -1, -1 };
            for (int k = 0; k < nc; k++) {
                const int c = ord[k]; const LpNeCost *R = &Cc[c];
                if (c == rbi || !R->ok || R->lb || R->nd <= 0) continue;
                if (R->flops + 10.0 * (4.0 * R->lnz + 4.0 * (double)nz) >= tgt) continue;
                if (pick[0] < 0) pick[0] = c; else pick[1] = c;
            }
            for (int q = 0; q < 2; q++) if (pick[q] >= 0 && !ne_expired()) {
                const int c = pick[q];
                LpNeCost X; memset(&X, 0, sizeof X);
                const double tx0 = lp_time();
                ne_dl = dl0; ne_stopf = sf0;
                ne_cost_nd(m, n, Ap, Ai, Ax, cand[c], tgt, NULL, NULL, &X);
                const double cx = X.ok && X.bord ? ne_iter_cost(&X, m, nz) : INF;
                if (getenv("BRISK_LPDBG")) printf("   [dense columns: the candidate with %d columns apart priced with its border: an iteration %.3g flops (the factor %.3g flops, %.3g entries; by the formula %.3g; the sparse part alone %.3g), the target %.3g, %.2f s]\n",
                                                 Cc[c].nd, cx, X.ok ? X.flops : 0.0, X.ok ? X.lnz : 0.0, ne_iter_cost(&Cc[c], m, nz), Cc[c].flops, tgt, lp_time() - tx0);
                if (cx <= tgt && cx < rbest) { rbest = cx; rbi = c; Cc[c] = X; tgt = cx; }
            }
        }
    }
    /* the choice */
    const double best = rbest; const int bi = rbi;
    const double bthr = bi >= 0 ? cand[bi] : 0; const int bnd = bi >= 0 ? Cc[bi].nd : 0;
    if (getenv("BRISK_LPDBG") && atoi(getenv("BRISK_LPDBG")) > 1) for (int c = 0; c < nc; c++)
        printf("   [dense candidate: longer than %.0f, %d columns, an iteration %.2e flops%s (budget %.2e)]\n", cand[c], Cc[c].nd, Cc[c].ok ? ne_iter_cost(&Cc[c], m, nz) : 1e300, Cc[c].ok && Cc[c].lb ? " at least (stopped)" : "", bud);
    const int c0exact = C0.ok && !C0.lb;
    const double c0 = C0.ok ? ne_iter_cost(&C0, m, nz) : 1e300;
    /* (a default rule's estimate that was stopped was above the best candidate's cost / 0.7, or above the budget when there is none) */
    const int take = bi >= 0 && (c0exact ? best <= 0.7 * c0 : 1);
    const int dflt = !take && c0exact && (bud <= 0 || c0 <= bud);
    if (verbose > 0 || getenv("BRISK_LPDBG")) printf("LP dense columns: %d candidates, the best %d columns longer than %.0f entries apart: an iteration %.2e flops; %d by the default rule: %.2e%s%s (%.2f s)\n", nc, bnd, bthr, best, n0, c0, c0exact ? "" : " at least", take ? " (the former taken)" : "", lp_time() - tdc0);
    if (out) {                               /* (the estimate of the choice, for ne_cost) */
        if (take) *out = Cc[bi];
        else if (dflt) *out = C0;
        else {
            /* above the budget (or no estimate completed): reported the same way whichever estimates were stopped and where
             * (their counts depend on which ended first): the default rule's choice at the budget's flops, marked as a bound;
             * from its dense columns' part alone (ndb) when that part is above the budget */
            LpNeCost Z; memset(&Z, 0, sizeof Z);
            if (bud > 0) {
                const double ndr = n0, lbd0 = ndr > 0 ? 6.0 * ndr * (double)m + ndr * ndr * ndr / 3.0 + 40.0 * ((double)m + (double)nz) : 0.0;
                Z.ok = 1; Z.lb = 1; Z.flops = bud; Z.lnz = m; Z.ndb = lbd0 > bud;
            } else { Z.flops = Z.lnz = 1e300; }
            *out = Z;
        }
    }
    return take ? bthr : 0;
}
static int cmp_long_desc(const void *a, const void *b) { const long x = *(const long *)a, y = *(const long *)b; return x > y ? -1 : x < y; }
/* (25 November 2026) The choice of the columns kept apart: by length (ne_dense_choice_len, above), then by structure
 * (ne_sep_sizes): the columns that sit in separators of the graph of rows and columns. The structural selection is priced
 * by the analysis of its bordered matrix with the factorization's own ordering (ne_cost_nd) and taken when its iteration
 * costs less than 0.9 of the length-based choice's, priced the same way (AMD's count, which the length-based estimates use,
 * can be several times above the real ordering's: pds-100, LP, 5.3e11 against 4.9e10). The steps, each only when the one
 * before allows: (1) the dissection's estimated time is at most 5 % of thirty factorizations by AMD's count; (2) the
 * length-based choice is analyzed with the factorization's ordering (the cost to beat; the order is kept by the analysis
 * for the solve) and the 5 % is asked again of it; (3) the graph is dissected, and the operations of eliminating every
 * row and column in that order are counted: the selections are priced only when that count is below half the cost to
 * beat; (4) the columns with a subtree of 8,192 vertices or more are priced, and when they win, those of 512 or more
 * (at most LP_NDMAX, the largest subtrees). Returns > 0: the columns longer than it; <= -2:
 * the columns with a subtree of that many vertices or more; 0: the default rule.
 * BRISK_LPSEP=0: off; BRISK_LPSEPTAU=t: the selection at t forced (tests); BRISK_LPSEPC="t1,t2": the candidates (a test). */
/* (25 November 2026) The price of keeping apart the columns whose subtree in the dissection's order (ne_sep_sizes: sz, vp)
 * has tau vertices or more: the exact counts of the bordered matrix's factor with the rows and those columns in the
 * dissection's order. Counted on the graph of rows and columns itself, the other columns ordered first: eliminating them
 * gives the sparse part of the normal equations, so the counts from the first row or kept column on are the bordered
 * factor's, and neither that pattern nor an ordering of it is made (an analysis of each selection took 1.7 s on
 * physiciansched3-3 and 2.5 s on degme, LPs, and the stage as much as a quarter of the solve). The rows left out of the
 * dissection (the long ones) are ordered last. Returns the number of columns kept apart, -1 when the count failed */
static int ne_sep_price(int m, int n, const int *Ap, const int *Ai, const long *sz, const int *vp, long tau, double *flops, double *lnz, double *dnz) {
    extern int schol_exact_counts_from(int m, const int *deg, int *const *nbr, const int *P, int k0, double *flops_out, double *nnz_out);
    const long nz = Ap[n]; const int N = m + n;
    int *dg = xz(sizeof(int) * ((size_t)N + 1)), **nb = xm(sizeof(int *) * ((size_t)N + 1)), *ad = xm(sizeof(int) * ((size_t)(2 * nz) + 1));
    int *P = xm(sizeof(int) * ((size_t)N + 1)), *at = xm(sizeof(int) * ((size_t)N + 1)), *cur = xz(sizeof(int) * ((size_t)m + 1));
    for (long p = 0; p < nz; p++) dg[Ai[p]]++;
    { size_t o = 0; for (int i = 0; i < m; i++) { nb[i] = ad + o; o += (size_t)dg[i]; } for (int j = 0; j < n; j++) { dg[m + j] = Ap[j + 1] - Ap[j]; nb[m + j] = ad + o; o += (size_t)dg[m + j]; } }
    for (int j = 0; j < n; j++) { int t = 0; for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int i = Ai[p]; nb[i][cur[i]++] = m + j; nb[m + j][t++] = i; } }
    int q = 0; double dn = 0;
    for (int j = 0; j < n; j++) if (sz[j] < tau) P[q++] = m + j; else dn += Ap[j + 1] - Ap[j];
    const int k0 = q;
    for (int t = 0; t < N; t++) at[t] = -1;
    for (int i = 0; i < m; i++) if (vp[i] >= 0) at[vp[i]] = i;
    for (int j = 0; j < n; j++) if (sz[j] >= tau) at[vp[m + j]] = m + j;
    for (int t = 0; t < N; t++) if (at[t] >= 0) P[q++] = at[t];
    for (int i = 0; i < m; i++) if (vp[i] < 0) P[q++] = i;
    double fl = 1e300, nn = 0;
    const int rc = schol_exact_counts_from(N, dg, nb, P, k0, &fl, &nn);
    free(dg); free(nb); free(ad); free(P); free(at); free(cur);
    if (rc) return -1;
    *flops = fl; *lnz = nn; if (dnz) *dnz = dn;
    return n - k0;
}
static double ne_dense_choice(int m, int n, const int *Ap, const int *Ai, const double *Ax, int verbose, double budget, LpNeCost *out) {
    { const char *e_ = getenv("BRISK_LPSEPTAU"); if (e_ && atof(e_) >= 2) return -floor(atof(e_)); }
    LpNeCost L; memset(&L, 0, sizeof L); L.ok = -1;
    const double thr = ne_dense_choice_len(m, n, Ap, Ai, Ax, verbose, budget, &L);
    double rthr = thr;
#ifdef HAVE_METIS
    static int sepon = -1; if (sepon < 0) { const char *e_ = getenv("BRISK_LPSEP"); sepon = e_ ? atoi(e_) : 1; }     /* (7 December 2026: on by default; BRISK_LPSEP=0: off. Paired on/off tables of 2-3 December: the LPopt LPs 0.956 (same hour against Gurobi 0.870 -> 0.840: degme 106.5 -> 51.1 s, rail02 40.9 -> 31.6, physiciansched3-3 35.5 -> 23.8, ex10 4.77 -> 3.30; scpm1 9.1 -> 10.3 and neos-5052403-cygnet 7.9 -> 9.0, the decision's time where no column is taken), lp_miplib2017 0.969, its benchmark set 0.992, its collection's 19 0.994, lp_network 1.001, lp_netlib 1.005, lp_kennington 1.055 (every LP under 1.8 s), the outside LPs of 30 November 1.003, held-out 1.007; the outside benchmark of 6 December: linking_columns-00008 218 -> 66 s, the four smaller within 5 %. 25 November 2026: on in the owner's test package only. Before: in test, off by default: degme gains 31 %, set-cover, ex10 and physiciansched3-3 lose, bench/lp_fable/chk/sep_ab2_1125.txt; BRISK_LPSEP=1 turns it on) */
    const long nz = Ap[n]; const double INF = 1e300, bud = budget > 0 && budget < 1e299 ? budget : 0;
    g_sep_cy = 0;
    if (sepon && !g_sep_skip && !g_sep_none && m >= 1000 && n >= 8 && !getenv("BRISK_LPDTHR") && !ne_expired()) {
        const double ts0 = lp_time(), rate = 1e11;        /* (operations a second of a large factorization, for the gates: rmine15, LP, 8.6e10 on four threads) */
        /* the length-based choice's estimate; made here when that choice had no candidate (the default rule's, as ne_cost makes it) */
        if (L.ok < 0) { memset(&L, 0, sizeof L); ne_cost_thr(m, n, Ap, Ai, Ax, &L, budget, thr, NULL); L.dthr = thr; }
        const double cL = L.ok > 0 ? ne_iter_cost(&L, m, nz) : INF;     /* (a stopped estimate: at least this) */
        /* (the dissection's time on the graphs of twelve LPs, 0.4 to 7 s: 2.5e-6 s a vertex and 1.3e-7 s an entry) */
        const double tmet = 2.5e-6 * ((double)m + (double)n) + 1.3e-7 * (double)nz;
        /* (25 November 2026) The choice by length priced first with the factorization's own ordering, when that pricing
         * (the dissection of the products' graph: 2.5e-6 s a row and 1.3e-7 s a product of the sparse columns; measured
         * 0.35 to 2.4 times that on eight LPs) and the dissection below are each expected within a twentieth of thirty
         * iterations at AMD's count. The dissection of the graph of rows and columns is then made only when it is within
         * a twentieth of thirty iterations at that priced cost: AMD's count is up to 12.7 times above it (neos-5044663-wairoa,
         * 11.8 on Linf_520c, 11.2 on pds-100, LPs), and the gate at AMD's count let the dissection cost up to half of the
         * iterations of a solve that then did not use it (pds-100: 4.7 s of 48.7). The pricing is not lost when the
         * selection is not taken: its ordering is in the order cache for the set-up */
        double prod_ = 0; { const double tin_ = thr > 0 ? thr : fmax(fmax(50.0, 10.0 * (double)nz / n), 0.1 * m); for (int j = 0; j < n; j++) { const double l_ = Ap[j + 1] - Ap[j]; if (l_ <= tin_) prod_ += l_ * l_; } }
        const double tY = 2.5e-6 * (double)m + 0.65e-7 * prod_;
        LpNeCost Y; memset(&Y, 0, sizeof Y); int ypriced = 0; double cyt = INF;
        /* (2 December 2026) Not priced first when the dissection of rows and columns is within its bound even at a sixteenth
         * of AMD's count (the factorization's ordering has been up to 12.7 times below it): the pricing then decides
         * nothing here, and it is the larger cost (robust_regression-27, LP of the outside benchmark: 2.94 s of pricing,
         * 0.64 s expected, before a dissection of 0.12 s; the solve 8.0 s against 2.4 s without the rule).
         * BRISK_LPSEPAMDR=r: the ratio (16) */
        static double amdr = -1; if (amdr < 0) { const char *e_ = getenv("BRISK_LPSEPAMDR"); amdr = e_ ? atof(e_) : 16.0; }
        /* (2 December 2026) the dissection is paid from the iterations of the form that would be used without it: when
         * the caller has the other form's count already (budget: the count above which this form is not used), the gate
         * takes the smaller of the two. robust_regression-10 (LP of the outside benchmark of 30 November): the dual form
         * costs 8.9e8 operations an iteration, the primal 2.3e10 without columns apart and 9.3e8 with 1,387 apart, so the
         * dissection (0.17 s of a 0.78 s solve) could only reach what the dual form had */
        const double cref = budget > 0 ? fmin(cL, budget) : cL;
        /* (3 December 2026) ... and only when it is expected to cost less than the dissection it gates: a gate dearer than
         * what it guards cannot pay. On the outside benchmark's short LPs it was the largest part of a decision that took
         * no column apart (parallel_rows-04: 0.11 s of pricing before a dissection of 0.07 s; degenerate_cover-10: 0.38
         * before 0.14; robust_regression-27, -31, staircase-14 alike) */
        if (cL < 1e299 && tmet <= 0.05 * 30.0 * cref / rate && !(tmet <= 0.05 * 30.0 * (cL / amdr) / rate) && tY <= 0.05 * 30.0 * cL / rate && tY < tmet && !ne_expired()) {
            const double ty0 = lp_time();
            g_price_metis = 1; ne_cost_nd(m, n, Ap, Ai, Ax, thr, bud, NULL, NULL, &Y); g_price_metis = 0; ypriced = 1;
            if (Y.ok) cyt = ne_iter_cost(&Y, m, nz);
            if (getenv("BRISK_LPDBG")) printf("     [the choice by length with the factorization's ordering, first: an iteration %.3g flops (the factor %.3g flops, %.3g entries of updates; AMD's count %.3g), %.2f s (%.2f s expected); the dissection of rows and columns %.2f s expected against %.2f]\n", Y.ok ? cyt : INF, Y.ok ? Y.flops : 0.0, Y.ok ? Y.upd : 0.0, cL, lp_time() - ty0, tY, tmet, 0.05 * 30.0 * fmin(cL, cyt) / rate);
        }
        if (cL < 1e299 && tmet <= 0.05 * 30.0 * fmin(cref, cyt) / rate) {
            /* the first target: the length-based choice by AMD's count, which is at hand (the factorization's own ordering
             * of it, an analysis, is made only for a selection that passes this one) */
            const double tgtL = fmin(bud > 0 ? bud : INF, 0.9 * fmin(cL, cyt));
            long *sz = xm(sizeof(long) * ((size_t)n + 1)), *srt = NULL; int *vp = xm(sizeof(int) * ((size_t)m + (size_t)n + 1)); double faug = INF, cy = cL;
            /* (3 December 2026) The dissection stops after its first level when the first separator alone, eliminated last
             * as a dense block (both sides join it), costs half the cost to beat or more: the count of the whole order,
             * which decides below by the same half, cannot pass then, and the levels below the first and the count are
             * most of the decision's time. The LPs where the rule took no column and cost the most are of this kind: the
             * factor of their normal equations is nearly dense and their graph has no small separator (five LPs of the
             * outside benchmark of 30 November and scpm1, LP: a decision of 0.07 to 1.0 s for 10 to 17 iterations of 0.5
             * to 3 s). BRISK_LPSEPLIM=0: the whole dissection (a test) */
            const double sl_ = cbrt(1.5 * tgtL); const int seplim = tgtL < 1e299 && sl_ < 2e9 ? (int)sl_ + 1 : 0;
            const int sres = ne_sep_sizes(m, n, Ap, Ai, sz, &faug, vp, seplim);
            if (sres != 0 && g_sep_forms && seplim > 0 && !ne_expired()) g_sep_none = 1;      /* (as below: nothing promised) */
            if (sres == 0 && !ne_expired()) {
                if (getenv("BRISK_LPDBG")) printf("     [every row and column eliminated in the dissection's order: %.3g flops, against %.3g to beat (%.2f s)]\n", faug, tgtL, lp_time() - ts0);
                if (g_sep_forms && !(faug < 0.5 * tgtL)) g_sep_none = 1;      /* (nothing promised: not asked again for the other form) */
                long taus[4] = { 8192, 512, 32, 0 }; int nt = lp_sepreg() ? 3 : 2;
                { const char *e_ = getenv("BRISK_LPSEPC"); if (e_) { nt = 0; while (nt < 4 && *e_) { taus[nt++] = atol(e_); e_ = strchr(e_, ','); if (!e_) break; e_++; } } }
                double cbest = INF; long tbest = 0; LpNeCost Xb; memset(&Xb, 0, sizeof Xb); int kprev = -1;
                /* (25 November 2026) the normal equations with every column in them and the rows in the dissection's own
                 * order, by the same exact count (no pattern, no ordering made): a second count of the form without
                 * columns apart next to AMD's, and what the selections must beat is the smaller of the two */
                double cL2 = cL, tgt2 = tgtL;
                { LpNeCost N0; memset(&N0, 0, sizeof N0);
                  if (faug < 0.5 * tgtL && ne_sep_price(m, n, Ap, Ai, sz, vp, (long)1 << 60, &N0.flops, &N0.lnz, NULL) == 0) {
                      N0.ok = 1; const double c0 = ne_iter_cost(&N0, m, nz);
                      if (getenv("BRISK_LPDBG")) printf("     [no column apart, the rows in the dissection's order: an iteration %.3g flops (the factor %.3g flops, %.3g entries), AMD's count %.3g]\n", c0, N0.flops, N0.lnz, cL);
                      if (c0 < cL2) { cL2 = c0; tgt2 = fmin(tgtL, 0.9 * c0); }
                  } }
                /* the selections are priced only when the dissection's own order promises half the target or less */
                for (int q = 0; q < nt && faug < 0.5 * tgtL && !ne_expired(); q++) {
                    long tau = taus[q] < 2 ? 2 : taus[q]; int k = 0;
                    for (int j = 0; j < n; j++) k += sz[j] >= tau;
                    static int sepmax = -1; if (sepmax < 0) { const char *e_ = getenv("BRISK_LPSEPMAX"); sepmax = e_ ? atoi(e_) : lp_sepreg() ? 1000000000 : LP_NDMAX; }     /* (a test: the most columns kept apart by structure) */
                    if (k > sepmax && sepmax < n) {          /* the sepmax largest: the threshold raised to their smallest (above a tie that would pass the number) */
                        if (!srt) { srt = xm(sizeof(long) * ((size_t)n + 1)); memcpy(srt, sz, sizeof(long) * (size_t)n); qsort(srt, (size_t)n, sizeof(long), cmp_long_desc); }
                        tau = srt[sepmax - 1]; if (srt[sepmax] == tau) tau++;
                        k = 0; for (int j = 0; j < n; j++) k += sz[j] >= tau;
                    }
                    if (k <= 0 || (k >= n / 4 && sepmax <= LP_NDMAX) || k == kprev) continue;
                    kprev = k;
                    LpNeCost X; memset(&X, 0, sizeof X); const double tx0 = lp_time();
                    X.ok = ne_sep_price(m, n, Ap, Ai, sz, vp, tau, &X.flops, &X.lnz, &X.dnz) == k; { extern double schol_exact_counts_upd(void); X.upd = schol_exact_counts_upd(); } X.nd = k; X.bord = k; X.dthr = -(double)tau;
                    const double cx = X.ok ? ne_iter_cost(&X, m, nz) : INF, tq = fmin(tgt2, cbest);
                    if (getenv("BRISK_LPDBG")) printf("     [columns apart by structure: %d columns with a subtree of %ld or more: an iteration %.3g flops (the factor %.3g flops, %.3g entries, %.3g entries of updates), to beat %.3g, %.2f s]\n", k, tau, cx, X.ok ? X.flops : 0.0, X.ok ? X.lnz : 0.0, X.ok ? X.upd : 0.0, tq, lp_time() - tx0);
                    if (cx <= tq && cx < cbest) { cbest = cx; tbest = tau; Xb = X; }
                }
                /* (25 November 2026) ... or when that pricing is expected to cost at most half of thirty iterations with the
                 * selection (the dissection of the products' graph: 2.5e-6 s a row and 1.3e-7 s a product of the sparse
                 * columns; measured 0.35 to 2.4 times that on eight LPs). AMD's count says little about the form it stands
                 * for: the dissection of the choice by length is 12.7 times below it on neos-5044663-wairoa (LP), where the
                 * selection, 7.2 times below AMD's count, has 1.7 times the operations of the form it replaced, 11.8 times on
                 * Linf_520c, 9.6 on neos-5104907-jarama, 1.0 on physiciansched3-3 and degme. Priced within that bound, a
                 * selection that stays costs at most half of its own iterations more; unpriced beyond it (ex10, LP: 2.0 s
                 * of pricing for 0.6 s of iterations), a selection taken wrongly costs at most its own iterations */
                /* (2 December 2026) ... and not for a selection sixteen times or more below both counts of the form without
                 * columns apart: the pricing changes the choice only when the factorization's ordering is that far below
                 * AMD's count, and the largest ratio seen is 12.7 (robust_regression-27: the selection 19 times below) */
                if (tbest > 0 && (ypriced || 4.0 * cbest > cL2 || (tY <= 0.5 * 30.0 * cbest / rate && amdr * cbest > cL2)) && !ne_expired()) {
                    /* the length-based choice with the factorization's own ordering (the dissections can be far below
                     * AMD's count: 2.2 times on nug08-3rd, 2.0 on rail02, LPs): what the selection must beat in the end.
                     * Not made for a selection four times below AMD's count (degme, LP: 4.9 s of a stage of 11.2 s) */
                    const double ty0 = lp_time();
                    /* (priced with METIS's dissection and AMD alone: nd.c's dissection took 2.3 of this step's 3.3 s on
                     * physiciansched3-3, LP, for a choice that was then not used; the set-up runs it if this choice stays) */
                    if (!ypriced) { g_price_metis = 1; ne_cost_nd(m, n, Ap, Ai, Ax, thr, bud, NULL, NULL, &Y); g_price_metis = 0; }
                    if (Y.ok) cy = ne_iter_cost(&Y, m, nz);       /* (not made within its budget: above the budget, which the selection is below) */
                    if (getenv("BRISK_LPDBG")) printf("     [the choice by length with the factorization's ordering: an iteration %.3g flops (the factor %.3g flops, %.3g entries of updates; AMD's count %.3g), %.2f s (%.2f s expected)]\n", Y.ok ? cy : INF, Y.ok ? Y.flops : 0.0, Y.ok ? Y.upd : 0.0, cL, lp_time() - ty0, tY);
                    if (Y.ok && !(cbest <= 0.9 * cy)) tbest = 0;
                    if (Y.ok && tbest > 0) { g_sep_cy = cy + LP_UPDW * Y.upd; g_sep_ythr = thr; }
                }
                if (verbose > 0 || getenv("BRISK_LPDBG")) printf("LP columns kept apart by structure: %s (%.2f s)\n", tbest > 0 ? "taken" : "not taken", lp_time() - ts0);
                if (tbest > 0) {
                    if (verbose > 0 || getenv("BRISK_LPDBG")) printf("  %d columns that link groups of rows are kept apart: an iteration %.2e flops against %.2e\n", Xb.nd, cbest, cy);
                    rthr = -(double)tbest; L = Xb; L.dthr = rthr;
                    lp_sep_keep_put(m, n, Ap, Ai, sz, vp); sz = NULL; vp = NULL;
                }
            }
            free(sz); free(srt); free(vp);
        }
    }
    /* (25 November 2026) The candidate with the most long columns apart, priced with the factorization's own ordering.
     * The choice by length prices its candidates by AMD's count alone, and a candidate whose gain shows only under a
     * nested dissection is dropped: fhnw-binschedule1 (LP, 319,790 rows): with the 840 columns longer than 58 apart the
     * pattern has 7.5 million entries instead of 42.4; AMD counts 5.78e11 operations against 5.68e11 with none apart, the
     * dissection 7.0e10 against 3.2e11 (Gurobi keeps the same 840 columns apart: 9.2e10); the interior-point method's
     * time 173 -> 59 s. Priced only when the candidate's sparse part has at most half the products of the choice
     * made (its analysis is then a fraction of the one the solve makes anyway; fhnw-binschedule1: 2.0e7 against 5.5e7), and taken at 0.7 of the choice's cost with
     * the same ordering, the candidates' rule; that second analysis is made only when the candidate is below 0.7 of
     * AMD's count, and its order is kept for the set-up (the order cache holds both). BRISK_LPDCND=0: off (a test) */
    {
        static int dcnd = -1; if (dcnd < 0) { const char *e_ = getenv("BRISK_LPDCND"); dcnd = e_ ? atoi(e_) : 1; }
        const long nz2 = Ap[n]; const double bud2 = budget > 0 && budget < 1e299 ? budget : 0;
        double cand[16]; int n0 = 0, nc = 0;
        if (dcnd && rthr == thr && m >= 1000 && !getenv("BRISK_LPDTHR") && !ne_expired()) nc = ne_dense_cands(m, n, Ap, cand, &n0);
        if (nc > 0) {
            double ta = cand[0]; for (int k = 1; k < nc; k++) if (cand[k] < ta) ta = cand[k];
            /* (the choice made: the columns longer than thr apart, or the default rule's) */
            const double avg_ = (double)nz2 / n, tin = thr > 0 ? thr : fmax(fmax(50.0, 10.0 * avg_), 0.1 * m);
            double pbL = 0, pba = 0;
            for (int j = 0; j < n; j++) { const double l = Ap[j + 1] - Ap[j]; if (l <= tin) pbL += 0.5 * l * (l + 1.0); if (l <= ta) pba += 0.5 * l * (l + 1.0); }
            if (getenv("BRISK_LPDBG")) printf("     [the candidate with the columns longer than %.0f apart: the products of its sparse part %.3g against %.3g]\n", ta, pba, pbL);
            if (ta < tin && 2.0 * pba <= pbL) {
                const double ta0 = lp_time();
                if (L.ok < 0) { memset(&L, 0, sizeof L); ne_cost_thr(m, n, Ap, Ai, Ax, &L, budget, thr, NULL); L.dthr = thr; }
                const double cL2 = L.ok > 0 ? ne_iter_cost(&L, m, nz2) : 1e300;
                LpNeCost Ya; memset(&Ya, 0, sizeof Ya);
                /* (the candidate is priced only when its ordering's time, estimated from the rows and the products of its sparse
                 * part (METIS's dissection: dlr1, LP, 3.9 s for 642,518 rows and 1.03e7 products; fhnw-binschedule1, LP, about
                 * 6 s for 319,790 and 1.84e7), is at most a tenth of the time of 30 factorizations of the choice made, at 1e11
                 * flops a second: it is taken only for a gain of 30 %, so a candidate that passes and is taken gains at least
                 * twice its price. Not priced: dlr1 (5.7 s estimated against 3.6 s), atlanta-ip and buildingenergy (LPs: taken
                 * before, for 0.2 and 0.06 s of factorizations, at a price of 1.3 and 0.3 s). And priced with METIS's dissection
                 * and AMD alone, without nd.c's dissection, whose budget is a set-up's) */
                const double tya = 2.5e-6 * m + 4e-7 * pba, tyb = 0.1 * 30.0 * cL2 / 1e11;
                if (tya <= tyb) { g_price_metis = 1; ne_cost_nd(m, n, Ap, Ai, Ax, ta, 0.0, NULL, NULL, &Ya); g_price_metis = 0; }
                else if (getenv("BRISK_LPDBG")) printf("     [the candidate is not priced: its ordering about %.2f s, against %.2f s]\n", tya, tyb);
                const double ca = Ya.ok ? ne_iter_cost(&Ya, m, nz2) : 1e300;
                double cd = cL2; int take = 0;
                if (Ya.ok && ca <= 0.7 * fmin(cL2, bud2 > 0 ? bud2 / 0.7 : 1e300) && !ne_expired()) {
                    LpNeCost Yd; memset(&Yd, 0, sizeof Yd);
                    ne_cost_nd(m, n, Ap, Ai, Ax, thr, bud2, NULL, NULL, &Yd);
                    if (Yd.ok) cd = ne_iter_cost(&Yd, m, nz2);
                    take = ca <= 0.7 * cd;
                }
                if (tya <= tyb && (verbose > 0 || getenv("BRISK_LPDBG"))) printf("LP columns longer than %.0f kept apart, with the factorization's ordering: %s (an iteration %.2e flops against %.2e; %.2f s)\n", ta, take ? "taken" : "not taken", ca, cd, lp_time() - ta0);
                if (take) { rthr = ta; L = Ya; L.dthr = ta; }
            }
        }
    }
#endif
    if (out && L.ok >= 0) *out = L;
    return rthr;
}
static void ne_cost_thr(int m, int n, const int *Ap, const int *Ai, const double *Ax, LpNeCost *C, double budget, double thr, const volatile double *cap) {
    LpS T; memset(&T, 0, sizeof T); T.m = m; T.n = n; T.est = 1; T.est_budget = budget; T.dthr = thr; T.est_cap = cap;
    T.Ap = (int *)Ap; T.Ai = (int *)Ai; T.Ax = (double *)Ax;
    const double tct0 = getenv("BRISK_LPDBG") ? lp_time() : 0;
    C->ok = ne_setup(&T, 1) == 0;
    if (getenv("BRISK_LPDBG")) printf("     [an estimate (%d rows, threshold %.0f): %.3fs, %d columns apart, lower bound %.3g, from the pattern %d]\n", m, thr, lp_time() - tct0, T.nd, T.est_lb, T.est_pat);
    C->dnz = ne_dense_nnz(&T); C->pat = T.est_pat; C->ndb = T.est_ndb; C->lb = C->ok && T.est_stop; C->full = T.est_full; C->bord = 0;
    if (C->ok && T.est_lb > 0) { C->flops = T.est_lb; C->lnz = (double)T.est_w; C->nd = T.nd; T.Ap = NULL; T.Ai = NULL; T.Ax = NULL; lps_free(&T); return; }
    C->flops = C->ok ? schol_flops(T.sc) : 1e300; C->lnz = C->ok ? (double)schol_nnz(T.sc) : 1e300; C->nd = T.nd; C->upd = C->ok ? schol_upd_entries(T.sc) : 0;
    T.Ap = NULL; T.Ai = NULL; T.Ax = NULL;
    lps_free(&T);
}
static void sort_cols(int n, const int *Ap, int *Ai, double *Ax) {
    for (int j = 0; j < n; j++) {
        const int a = Ap[j], e = Ap[j + 1];
        for (int p = a + 1; p < e; p++) { const int r = Ai[p]; const double v = Ax[p]; int q = p - 1; while (q >= a && Ai[q] > r) { Ai[q + 1] = Ai[q]; Ax[q + 1] = Ax[q]; q--; } Ai[q + 1] = r; Ax[q + 1] = v; }
    }
}
/* (16 November 2026) the dense-column choice of the last lpipm_iter_flops on this thread, as LpIpmOpts.dthr takes it (> 0 the
 * threshold, < 0 the default rule; 0 none made): the caller that then solves the same matrix hands it on, so it is not made again */
static _Thread_local double g_iterflops_dthr = 0;
double lpipm_iter_flops_dthr(void) { return g_iterflops_dthr; }
double lpipm_iter_flops(int m, int n, const int *Ap, const int *Ai, const double *Ax, double budget) {
    if (m <= 0 || n <= 0) return 0;
    const long nz = Ap[n];
    int *Ai1 = xm(sizeof(int) * (nz + 1)); double *Ax1 = xm(sizeof(double) * (nz + 1));
    memcpy(Ai1, Ai, sizeof(int) * nz); memcpy(Ax1, Ax, sizeof(double) * nz); sort_cols(n, Ap, Ai1, Ax1);
    LpS T; memset(&T, 0, sizeof T); T.m = m; T.n = n;
    T.Ap = (int *)Ap; T.Ai = Ai1; T.Ax = Ax1;
    T.dthr = ne_dense_choice(m, n, Ap, Ai1, Ax1, 0, budget > 0 ? budget : 0.0, NULL);
    double c = 1e300;
    /* (with a budget: the analysis stops once the factorization's flops pass it; the form then costs "more than it") */
    if (budget > 0) schol_set_flopcap(budget);
    const int ok = ne_setup(&T, 1) == 0 && T.sc;
    if (budget > 0) schol_set_flopcap(0);
    if (ok) c = ne_iter_cost_of(&T);
    g_iterflops_dthr = ok ? (LP_DTHR_SET(T.dthr) ? T.dthr : -1.0) : 0.0;
    T.Ap = NULL; T.Ai = NULL; T.Ax = NULL; lps_free(&T); free(Ai1); free(Ax1);
    return c;
}
/* (22 October 2026, the night) *dthr_p: when the primal form is kept by the cost model, its dense-column choice (> 0 the
 * threshold, < 0 the default rule; 0 not made), for the caller's solve of the primal (LpIpmOpts.dthr): the primal is
 * kept only below its budget, where its estimate is exact */
/* the assembly of a form's normal equations without the columns that the dense-column choice can keep apart (ne_dense_choice's
 * candidates: the columns longer than max(50, 10 times the mean length) when they are at most LP_NDMAX and a quarter of the
 * columns, and the K longest for K = 32, 64, ... up to the same limits, while the (K+1)-th has at least 10 entries and 3 times
 * the mean length): the sum of len (len + 1) / 2 over the columns not longer than the lowest of these thresholds; over all
 * columns when there is none. A measure of the smallest pattern an estimate of the form orders */
/* the iteration's cost with the candidate of the dense-column choice that keeps the most columns apart, complete (no cap); -1 when
 * the form has no candidate or the estimate was stopped. The form's cost by ne_dense_choice is at most this / 0.7 (the best
 * candidate costs no more, and the default rule is taken only when the best candidate is above 0.7 of it) */
static double ne_first_cost(int m, int n, const int *Ap, const int *Ai, const double *Ax) {
    double cand[16]; int n0 = 0;
    const int nc = ne_dense_cands(m, n, Ap, cand, &n0);
    if (nc == 0) return -1;
    double t = cand[0]; for (int c = 1; c < nc; c++) if (cand[c] < t) t = cand[c];
    LpNeCost C; memset(&C, 0, sizeof C);
    ne_cost_thr(m, n, Ap, Ai, Ax, &C, 0.0, t, NULL);
    return C.ok && !C.lb ? ne_iter_cost(&C, m, Ap[n]) : -1;
}
static double ne_lb_sparse(int n, long nnz, const int *Ap) {
    int *len = xm(sizeof(int) * (size_t)(n + 1));
    for (int j = 0; j < n; j++) len[j] = Ap[j + 1] - Ap[j];
    qsort(len, (size_t)n, sizeof(int), cmp_int_desc);
    const double avg = (double)nnz / fmax(n, 1), thr1 = fmax(50.0, 10.0 * avg);
    double tK = -1;                                   /* the lowest threshold among the candidates (-1: none) */
    { int n1 = 0; while (n1 < n && len[n1] > thr1) n1++; if (n1 > 0 && n1 <= LP_NDMAX && n1 < n / 4) tK = thr1; }
    for (int K = 32; K <= LP_NDMAX && K < n / 4; K *= 2) { if (len[K] < fmax(10.0, 3.0 * avg) || len[0] <= len[K]) break; if (tK < 0 || len[K] < tK) tK = len[K]; }
    double lb = 0;
    for (int j = 0; j < n; j++) { const double l = len[j]; if (tK < 0 || l <= tK) lb += 0.5 * l * (l + 1); }
    free(len);
    return lb;
}
static int lp_dual_solve(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                         const LpIpmOpts *opt, double *xout, double *yout, double *zout, LpIpmInfo *info, double *dthr_p) {
    if (dthr_p) *dthr_p = 0;
    const double tds0 = lp_time();
    const char *e = getenv("BRISK_LPDUAL"); const int mode = e ? atoi(e) : 2;      /* 0: never, 1: always, 2: by the cost model */
    if (mode == 0 || m < 1 || n < 1) return -1;
    const double BIG = 1e29;
    int *rpos = xm(sizeof(int) * (n + 1)), nr = 0;
    double *lo = xm(sizeof(double) * (m + 1)), *up = xm(sizeof(double) * (m + 1)); int *jlo = xm(sizeof(int) * (m + 1)), *jup = xm(sizeof(int) * (m + 1));
    for (int i = 0; i < m; i++) { lo[i] = -1e300; up[i] = 1e300; jlo[i] = jup[i] = -1; }
    for (int j = 0; j < n; j++) {
        const int len = Ap[j + 1] - Ap[j], bnd = u && u[j] < BIG;
        if (len == 1 && j >= nfree && !bnd && Ax[Ap[j]] != 0.0) {
            const int i = Ai[Ap[j]]; const double a = Ax[Ap[j]], v = c[j] / a;
            if (a > 0) { if (v < up[i]) { up[i] = v; jup[i] = j; } } else { if (v > lo[i]) { lo[i] = v; jlo[i] = j; } }
            rpos[j] = -1;
        } else rpos[j] = nr++;
    }
    int bad = 0; for (int i = 0; i < m; i++) if (lo[i] > up[i]) bad = 1;
    const long nnz = Ap[n];
    if (bad || (mode == 2 && nr >= m)) { free(rpos); free(lo); free(up); free(jlo); free(jup); return -1; }
    /* the dual's columns: y (free ones first), z_j (j in R, not free), w_j (j in R, bounded) */
    int nyf = 0; for (int i = 0; i < m; i++) if (lo[i] < -1e299 && up[i] > 1e299) nyf++;
    int nz_ = 0, nw = 0; for (int j = 0; j < n; j++) if (rpos[j] >= 0) { if (j >= nfree) nz_++; if (u && u[j] < BIG) nw++; }
    const int n2 = m + nz_ + nw, m2 = nr;
    int *ycol = xm(sizeof(int) * (m + 1)); double *ysgn = xm(sizeof(double) * (m + 1)), *ys0 = xm(sizeof(double) * (m + 1));
    { int kf = 0, kb = nyf; for (int i = 0; i < m; i++) {
        const int fr = lo[i] < -1e299 && up[i] > 1e299;
        ycol[i] = fr ? kf++ : kb++;
        if (fr) { ysgn[i] = 1; ys0[i] = 0; } else if (lo[i] > -1e299) { ysgn[i] = 1; ys0[i] = lo[i]; } else { ysgn[i] = -1; ys0[i] = up[i]; }
    } }
    /* A by rows (the y columns of the dual), restricted to R */
    int *Rp = xz(sizeof(int) * (m + 2));
    for (int j = 0; j < n; j++) if (rpos[j] >= 0) for (int p = Ap[j]; p < Ap[j + 1]; p++) Rp[Ai[p] + 2]++;
    for (int i = 0; i < m; i++) Rp[i + 2] += Rp[i + 1];
    const long nzr = Rp[m + 1];
    const long nz2 = nzr + nz_ + nw;
    int *Bp = xm(sizeof(int) * (n2 + 1)), *Bi = xm(sizeof(int) * (nz2 + 1)); double *Bx = xm(sizeof(double) * (nz2 + 1));
    double *b2 = xm(sizeof(double) * (m2 + 1)), *c2 = xm(sizeof(double) * (n2 + 1)), *u2 = xm(sizeof(double) * (n2 + 1));
    {   /* the y columns: entries in row order (ascending r: j ascending) */
        int *cnt = xz(sizeof(int) * (m + 1));
        for (int j = 0; j < n; j++) if (rpos[j] >= 0) for (int p = Ap[j]; p < Ap[j + 1]; p++) cnt[Ai[p]]++;
        int *ord = xm(sizeof(int) * (m + 1)); for (int i = 0; i < m; i++) ord[ycol[i]] = i;
        long w = 0;
        int *fill = xm(sizeof(int) * (m + 1));
        for (int k = 0; k < m; k++) { const int i = ord[k]; Bp[k] = (int)w; fill[i] = (int)w; w += cnt[i]; }
        for (int j = 0; j < n; j++) if (rpos[j] >= 0) for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int i = Ai[p]; Bi[fill[i]] = rpos[j]; Bx[fill[i]++] = ysgn[i] * Ax[p]; }
        for (int k = 0; k < m; k++) { const int i = ord[k]; c2[k] = -ysgn[i] * b[i]; u2[k] = lo[i] > -1e299 && up[i] < 1e299 ? up[i] - lo[i] : 1e30; }
        int k = m;
        for (int j = 0; j < n; j++) if (rpos[j] >= 0 && j >= nfree) { Bp[k] = (int)w; Bi[w] = rpos[j]; Bx[w++] = 1.0; c2[k] = 0; u2[k] = 1e30; k++; }
        for (int j = 0; j < n; j++) if (rpos[j] >= 0 && u && u[j] < BIG) { Bp[k] = (int)w; Bi[w] = rpos[j]; Bx[w++] = -1.0; c2[k] = u[j]; u2[k] = 1e30; k++; }
        Bp[n2] = (int)w;
        free(cnt); free(ord); free(fill);
        for (int j = 0; j < n; j++) if (rpos[j] >= 0) { double v = c[j]; for (int p = Ap[j]; p < Ap[j + 1]; p++) v -= Ax[p] * ys0[Ai[p]]; b2[rpos[j]] = v; }
    }
    free(Rp);
    int choose = mode == 1;
    double cp = 0, cd = 0, dthr_d = 0;
    if (mode == 2) {
        /* the cost model: one iteration of each form, from the symbolic factorizations (AMD). The dual's first: the
         * primal's analysis is skipped when the assembly of its normal equations alone, sum over its sparse columns of
         * len (len + 1) / 2 multiply-adds (a lower bound on its iteration), costs more than twice the dual's iteration
         * (a sparse quantile regression 30,000 x 501: the primal's analysis took 22-55 s for a solve of 0.27 s); and its
         * ordering is not made when its pattern alone shows that it costs more (ne_setup's budget) */
        LpNeCost P, D; memset(&P, 0, sizeof P); memset(&D, 0, sizeof D);
        /* the assembly of each form's normal equations, a lower bound on its iteration (its sparse columns' len (len + 1) / 2
         * multiply-adds) and on its estimate's work (the pattern) */
        double lbp = 0, lbd = 0;
        {   const double avg = (double)nnz / fmax(n, 1), thr = fmax(fmax(50.0, 10.0 * avg), 0.1 * m);
            int ndn = 0; for (int j = 0; j < n; j++) if (m >= 500 && Ap[j + 1] - Ap[j] > thr) ndn++;
            const int usedn = ndn > 0 && ndn <= 400 && ndn < n / 4;
            for (int j = 0; j < n; j++) { const double l = Ap[j + 1] - Ap[j]; if (!(usedn && l > thr)) lbp += 0.5 * l * (l + 1); } }
        {   const double avg = (double)nz2 / fmax(n2, 1), thr = fmax(fmax(50.0, 10.0 * avg), 0.1 * m2);
            int ndn = 0; for (int j = 0; j < n2; j++) if (m2 >= 500 && Bp[j + 1] - Bp[j] > thr) ndn++;
            const int usedn = ndn > 0 && ndn <= 400 && ndn < n2 / 4;
            for (int j = 0; j < n2; j++) { const double l = Bp[j + 1] - Bp[j]; if (!(usedn && l > thr)) lbd += 0.5 * l * (l + 1); } }
        /* (28 October 2026, the night; ISSUES 621) the form whose bound is smaller first, the other under the budget the rule
         * below sets from it (the dual is chosen at most half the primal's cost: the primal under twice the dual's, the dual
         * under half the primal's); the choice is the same in either order, only the work of the losing estimate differs.
         * The dual's first, unbounded, took 5.4 s of neos-5106984-jizera (LP) and most of z26's 27.5 s, whose primal estimates
         * were cheap. On the 17 LPs where the choice of form has mattered (formorder2, the interior-point method alone, no
         * time limit): the same choice on every one, the estimates of savsched1 68.9 -> 7.6 s and of jizera 32.4 -> 27.2 s, the
         * others within 0.6 s */
        /* (24 November 2026) the order by the bounds without the columns the estimate's own dense-column choice can keep apart
         * (ne_lb_sparse): the order is there to make the cheaper estimate first, and an estimate orders the pattern of the
         * columns its choice leaves in. Primal2_1000 (LP, with its columns of negligible range fixed): the bounds 3.2e8 for the
         * primal form, whose 620 columns of more than 50 entries make most of it, and 3.7e7 for the dual; the dual's estimate,
         * first, ordered a pattern of 22 million entries in 56-62 s to find 1.55e11 flops, while the primal's takes 0.7 s
         * (3.5e7 flops with those columns apart, an iteration 1.1e10) and then stops the dual's after 3.4 s; the solve's 32
         * iterations take 34 s. The bounds that skip an estimate (below) stay as they were: they bound the iteration.
         * BRISK_LPFORMORD=0: the order by those bounds, as before (tests) */
        /* (24 November 2026, later) and before either form's whole estimate, the first form's cheapest one: the candidate of
         * its dense-column choice that keeps the most columns apart (ne_first_cost; its pattern is the one ne_lb_sparse
         * measures). The form costs at most u = that cost / 0.7, so the other form matters only below 0.5 u (the dual) or
         * 2 u (the primal) and is estimated under that budget; when it is above, the first form is the choice and gets its
         * whole estimate, without a budget; when it is complete, the first form is estimated under the budget the other
         * sets, as before. So neither whole estimate runs without a budget unless its form is the choice or has no
         * candidate. With the order alone, the first form's whole estimate ran without a budget where the other form was
         * far cheaper: gfd-schedulen180f7d50m30k18 (LP) 0.37 -> 3.7 s, neos-3402294-bobin (LP) 0.01 -> 1.1 s.
         * BRISK_LPFORMORD=1: the order alone; 0: the order by the full bounds, as before (tests) */
        static int fo_ = -1; if (fo_ < 0) { const char *e_ = getenv("BRISK_LPFORMORD"); fo_ = e_ ? atoi(e_) : 2; }
        const double spp = ne_lb_sparse(n, nnz, Ap), spd = ne_lb_sparse(n2, nz2, Bp);
        const int pfirst = fo_ ? spp < spd : lbp < lbd;
        int *Ai1 = NULL; double *Ax1 = NULL;
        const double tds1 = lp_time();
        P.dthr = 0; P.ok = 0; D.ok = 0; D.dthr = 0; P.ndb = D.ndb = 0; P.pat = D.pat = 0; P.lb = D.lb = 0;
        g_sep_forms = 1; g_sep_none = 0;
        Ai1 = xm(sizeof(int) * (nnz + 1)); Ax1 = xm(sizeof(double) * (nnz + 1));
        memcpy(Ai1, Ai, sizeof(int) * nnz); memcpy(Ax1, Ax, sizeof(double) * nnz); sort_cols(n, Ap, Ai1, Ax1);
        /* (not when the first form's largest pattern, the default rule's (the bound lbp or lbd), is no larger than the other
         * form's smallest: its whole estimate is then the cheapest to make and sets the tightest budget. hgms62, LP: the
         * dual form's whole estimate and the primal's under it 0.19 s; with the first estimate's looser bound, 3.2 times
         * the dual's cost, the primal's estimates ran to 9.5e8 flops in place of 2.1e8, 1.05 s) */
        const int whole1 = pfirst ? lbp <= spd : lbd <= spp;
        const double u1 = fo_ >= 2 && !whole1 ? (pfirst ? ne_first_cost(m, n, Ap, Ai1, Ax1) : ne_first_cost(m2, n2, Bp, Bi, Bx)) / 0.7 : -1.0;
        if (pfirst && u1 > 0) {
            if (lbd > 0.5 * u1) { D.ok = 0; cd = lbd; }
            else { ne_cost(m2, n2, Bp, Bi, Bx, &D, 0.5 * u1); cd = ne_iter_cost(&D, m2, nz2); }
            const int dx = D.ok && !D.lb;          /* (the dual's estimate complete: it may be the choice) */
            ne_cost(m, n, Ap, Ai1, Ax1, &P, dx ? 2.0 * cd : 0.0);
            cp = ne_iter_cost(&P, m, nnz);
            if (!dx && D.ok && cd <= 0.5 * cp) cd = 0.5 * cp * (1.0 + 1e-9) + 1.0;     /* (above 0.5 u, so above half the primal's) */
            dthr_d = D.ok && LP_DTHR_SET(D.dthr) ? D.dthr : -1.0;
        } else if (!pfirst && u1 > 0) {
            if (lbp > 2.0 * u1) { P.ok = 0; cp = lbp; }
            else { ne_cost(m, n, Ap, Ai1, Ax1, &P, 2.0 * u1); cp = ne_iter_cost(&P, m, nnz); }
            const int px = P.ok && !P.lb;          /* (the primal's estimate complete) */
            ne_cost(m2, n2, Bp, Bi, Bx, &D, px ? LP_DFAV(P) * cp : 0.0);
            cd = ne_iter_cost(&D, m2, nz2); dthr_d = D.ok && LP_DTHR_SET(D.dthr) ? D.dthr : -1.0;
            if (!px && cp < 2.0 * cd) cp = 2.0 * cd * (1.0 + 1e-9) + 1.0;              /* (above 2 u, so above twice the dual's) */
        } else if (pfirst) {
            ne_cost(m, n, Ap, Ai1, Ax1, &P, 0.0);
            cp = ne_iter_cost(&P, m, nnz);
            if (P.ok && lbd > LP_DFAV(P) * cp) { D.ok = 0; cd = lbd; }
            else { ne_cost(m2, n2, Bp, Bi, Bx, &D, P.ok ? LP_DFAV(P) * cp : 0.0); cd = ne_iter_cost(&D, m2, nz2); }
            dthr_d = D.ok && LP_DTHR_SET(D.dthr) ? D.dthr : -1.0;
        } else {
            ne_cost(m2, n2, Bp, Bi, Bx, &D, 0.0);
            cd = ne_iter_cost(&D, m2, nz2); dthr_d = LP_DTHR_SET(D.dthr) ? D.dthr : -1.0;
            if (D.ok && lbp > 2.0 * cd) { P.ok = 0; cp = lbp; }
            else { ne_cost(m, n, Ap, Ai1, Ax1, &P, D.ok ? 2.0 * cd : 0.0); cp = ne_iter_cost(&P, m, nnz); }
        }
        g_sep_forms = 0; g_sep_none = 0;
        free(Ai1); free(Ax1); Ai1 = NULL; Ax1 = NULL;
        if (getenv("BRISK_LPFORMONLY")) { fprintf(stderr, "FORMS %s%s first, P ok %d flops %.4g cost %.4g, D ok %d flops %.4g cost %.4g, dual chosen %d, %.3f s, columns apart %d (threshold %.0f)\n", pfirst != (lbp < lbd) ? "(order changed) " : "", pfirst ? "primal" : "dual", P.ok, P.ok ? P.flops : 0.0, cp, D.ok, D.ok ? D.flops : 0.0, cd, D.ok && cd <= 0.5 * cp, lp_time() - tds1, D.ok && cd <= 0.5 * cp ? D.nd : P.nd, D.ok && cd <= 0.5 * cp ? D.dthr : P.dthr); fflush(stdout); _exit(0); }   /* (a test: the estimates alone) */
        const double tds2 = lp_time();
        if (getenv("BRISK_LPDBG")) printf("   [the forms' costs: the dual built %.3fs, the estimates %.3fs (the %s first; bounds %.3g and %.3g); dual: ok %d flops %.3g lnz %.3g nd %d dnz %.3g; primal: ok %d flops %.3g lnz %.3g nd %d dnz %.3g]\n",
                                          tds1 - tds0, tds2 - tds1, pfirst ? "primal's" : "dual's", lbp, lbd, D.ok, D.ok ? D.flops : cd, D.ok ? D.lnz : 0.0, D.ok ? D.nd : 0, D.ok ? D.dnz : 0.0, P.ok, P.ok ? P.flops : cp, P.ok ? P.lnz : 0.0, P.ok ? P.nd : 0, P.ok ? P.dnz : 0.0);
        /* the dual when it costs at most half: the primal is the form the method is tuned on, and its free
         * variables (the dual's free y) enter both as a proximal term */
        choose = D.ok && cd <= 0.5 * cp;
        /* (1 December 2026) against a primal form whose cost is that of columns kept apart by structure, the dual form at
         * equal cost: the two systems are then of one size (the kept columns' Schur complement is the dual's matrix), but
         * the dual's is positive definite, where the bordered one is solved with refinement at every direction.
         * robust_regression-10 (LP of the outside benchmark of 30 November 2026): 9.27e8 flops an iteration for the dual
         * form against 9.31e8, 15 iterations in both, 0.21 s against 0.67 s (77 solves with the factor against 329) */
        /* (2 December 2026) ... and within a tenth of it when the kept columns are as many as the dual form has rows: the
         * rows are then coupled through the kept columns alone, their Schur complement is the dual's matrix itself, and a
         * difference of a few thousandths between the two counts is the estimates', not the systems'. robust_regression-27
         * (LP of the outside benchmark; 3,750 columns apart, the dual form 3,750 rows): 1.770e10 against 1.765e10
         * operations, the bordered primal form was taken: 0.18 s a factorization against 0.09 s, 17 factorizations against
         * 12 (the dual form skips some), twice the solves' time; 5.2 s against 2.5 s. Not at a near-equal count in
         * general: physiciansched3-3 (LP; 8,011 columns apart, the dual form 14,280 rows, the same count of 1.68e10) does
         * not converge in the dual form (status 4 after 101 iterations). BRISK_LPDUALEQM=f: the factor (1: the rule off) */
        { static double eqm_ = -1; if (eqm_ < 0) { const char *e_ = getenv("BRISK_LPDUALEQM"); eqm_ = e_ ? atof(e_) : 1.1; }
          if (!choose && D.ok && !D.lb && P.ok && P.dthr <= -2.0 && !(D.dthr <= -2.0) && (cd <= cp || (P.nd == m2 && cd <= eqm_ * cp))) choose = 1; }
        /* (2 November 2026) a close choice between large forms checked with the ordering the factorization uses: both forms
         * again by the nested dissection at their chosen dense-column thresholds, when the losing form's estimate is within
         * 16 times the winner's and one of them is above 1e9 flops (where the dissection replaces AMD). genus-sym-g62-2 (LP):
         * the primal form chosen at 3.7e10 against the dual's 4.2e10 (AMD), the dual's real factor 1.7e9 bordered; a permuted
         * copy chose the dual by AMD's other count (2.85 against 13.2 s) */
        {
            const double lo = fmin(cp, cd), hi = fmax(cp, cd);
            /* only when the dual form lost: it is the smaller form, its dissection cheap; the primal again only when the dual then
             * looks at most half as costly, under twice the dual's cost (a primal above it stops at its pattern's bound). When
             * the dual won, a check could only bring back the larger form, whose estimate is the costly one (a permuted copy of
             * genus-sym-g62-2: 1.7 s for nothing) */
            /* (16 November 2026) not when either form's estimate is the dense columns' part alone (LpNeCost.ndb): that part is the same in
             * any ordering, so the dissection cannot bring the form below it (savsched1's dual form, LP: its best choice priced by the
             * 1,772 columns kept apart, the dissection of that pattern 0.63 s for nothing) */
            if (!choose && P.ok && D.ok && !P.ndb && !D.ndb && hi < 16.0 * lo && fmax(P.flops, D.flops) >= 1e9 && m >= 1000 && m2 >= 1000 && !ne_expired()) {
                /* (its time: a tenth of the estimates', at least 0.5 s; with the estimates' whole time the dual form of
                 * neos-2075418-temuka, LP, 122,304 rows, took 30 s to fail: 101.8 -> 125.6 s) */
                const double tn0 = lp_time(), dl0 = ne_dl, tb = fmax(0.5, 0.1 * (tds2 - tds1));
                ne_dl = ne_dl > 0 ? fmin(ne_dl, tn0 + tb) : tn0 + tb;
                LpNeCost D2, P2; memset(&D2, 0, sizeof D2); memset(&P2, 0, sizeof P2); double cd2 = 1e300, cp2 = cp;
                ne_cost_nd(m2, n2, Bp, Bi, Bx, D.dthr, cp, NULL, NULL, &D2); if (D2.ok) cd2 = ne_iter_cost(&D2, m2, nz2);
                if (cd2 <= 0.5 * cp && !ne_expired()) {
                    int *Ai2 = xm(sizeof(int) * (nnz + 1)); double *Ax2 = xm(sizeof(double) * (nnz + 1));
                    memcpy(Ai2, Ai, sizeof(int) * nnz); memcpy(Ax2, Ax, sizeof(double) * nnz); sort_cols(n, Ap, Ai2, Ax2);
                    ne_cost_nd(m, n, Ap, Ai2, Ax2, P.dthr, 2.0 * cd2, NULL, NULL, &P2); free(Ai2); free(Ax2);
                    cp2 = P2.ok ? ne_iter_cost(&P2, m, nnz) : fmax(cp, 2.0 * cd2);      /* (above its budget: at least twice the dual's) */
                    cp = cp2; cd = cd2; choose = cd <= 0.5 * cp;
                }
                if (getenv("BRISK_LPDBG")) printf("   [the forms by the dissection: dual %.3g, primal %.3g (AMD: dual %.3g); %.3fs]\n", cd2, cp2, D.ok ? ne_iter_cost(&D, m2, nz2) : 0.0, lp_time() - tn0);
                ne_dl = dl0;
            }
        }
        if (!choose && P.ok && dthr_p) *dthr_p = LP_DTHR_SET(P.dthr) ? P.dthr : -1.0;
    }
    if (opt->verbose > 0 && (choose || getenv("BRISK_LPDBG")))
        printf("LP dual form %s: %d rows instead of %d (%d bounds on y from singleton columns, %d free y); cost of an iteration %.2e against %.2e flops\n",
               choose ? "chosen" : "not chosen", m2, m, m - nyf, nyf, cd, cp);
    int st = -1;
    if (choose) {
        double *x2 = xz(sizeof(double) * (n2 + 1)), *y2 = xz(sizeof(double) * (m2 + 1)), *zl2 = xz(sizeof(double) * (n2 + 1)), *wu2 = xz(sizeof(double) * (n2 + 1));
        LpIpmInfo inf2;
        /* (the dual's objective is -(the primal's) + b'ys0: the objective as given is objoff + b'ys0 - (the dual's)) */
        LpIpmOpts od = *opt; { double bys = 0; for (int i = 0; i < m; i++) bys += b[i] * ys0[i]; od.objoff = -(bys + opt->objoff); od.objneg = !opt->objneg; }
        od.dthr = dthr_d;    /* (the dense columns as the cost model chose them on this matrix: not again) */
        st = lpipm_core(m2, n2, nyf, Bp, Bi, Bx, b2, c2, u2, &od, x2, y2, NULL, &inf2, zl2, wu2);
        if (st == 2) { st = 4; inf2.status = 4; }     /* (a ray of the dual form: the primal infeasible; the homogeneous model decides) */
        /* the primal point */
        for (int i = 0; i < m; i++) yout[i] = ys0[i] + ysgn[i] * x2[ycol[i]];
        for (int j = 0; j < n; j++) xout[j] = rpos[j] >= 0 ? -y2[rpos[j]] : 0.0;
        for (int i = 0; i < m; i++) {
            const int k = ycol[i];
            const double zt = zl2[k], wt = wu2[k];
            if (ysgn[i] > 0) {
                if (jlo[i] >= 0) xout[jlo[i]] = zt / -Ax[Ap[jlo[i]]];
                if (jup[i] >= 0) xout[jup[i]] = wt / Ax[Ap[jup[i]]];
            } else if (jup[i] >= 0) xout[jup[i]] = zt / Ax[Ap[jup[i]]];
        }
        /* the errors of the primal form (as the primal method measures them) */
        double *r = xz(sizeof(double) * (m + 1));
        for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) r[Ai[p]] += Ax[p] * xout[j];
        double ep = 0, ed = 0, pobj = 0, dobj = 0;
        for (int i = 0; i < m; i++) { ep = fmax(ep, fabs(b[i] - r[i])); dobj += b[i] * yout[i]; }
        for (int j = 0; j < n; j++) {
            double s = c[j]; for (int p = Ap[j]; p < Ap[j + 1]; p++) s -= Ax[p] * yout[Ai[p]];
            if (zout) zout[j] = s;
            pobj += c[j] * xout[j];
            if (j < nfree) ed = fmax(ed, fabs(s));
            else if (u && u[j] < BIG) { if (s < 0) dobj += u[j] * s; ep = fmax(ep, fmax(0.0, xout[j] - u[j])); ep = fmax(ep, -xout[j]); }
            else { ed = fmax(ed, -s); ep = fmax(ep, -xout[j]); }
        }
        free(r);
        *info = inf2;
        info->pobj = pobj; info->dobj = dobj;
        info->pinf = ep / (1.0 + nrminf(m, b)); info->dinf = ed / (1.0 + nrminf(n, c)); info->gap = fabs(pobj - dobj) / (1.0 + fabs(pobj + opt->objoff));
        free(x2); free(y2); free(zl2); free(wu2);
    }
    free(rpos); free(lo); free(up); free(jlo); free(jup); free(ycol); free(ysgn); free(ys0);
    free(Bp); free(Bi); free(Bx); free(b2); free(c2); free(u2);
    return st;
}
/* ---- 20 October 2026 (LP/SOCP): folding by the coarsest equitable partition ----
 * Rows and columns are coloured (rows by b_i, columns by c_j, u_j and whether they are free) and the colouring is
 * refined until it is stable: a row's new colour is its colour with the multiset of (a_ij, colour of j) over its
 * entries, a column's likewise. The stable colouring is an equitable partition of the weighted bipartite graph of
 * A: for every row class I_l and column class J_k the sums Ahat_lk = sum_{j in J_k} a_ij are the same for every
 * i in I_l, and B_kl = sum_{i in I_l} a_ij the same for every j in J_k, with n_k B_kl = m_l Ahat_lk (both are the
 * sum over the block). Averaging a feasible x over each column class keeps it feasible with the same objective
 * (sum the rows of a class), so the LP in the class averages X,
 *     min sum_k n_k c_k X_k,   sum_k Ahat_lk X_k = b_l,   X free / 0 <= X <= u / X >= 0 by class,
 * has the same optimal value, and x_j = X_k is optimal and interior when X is; the duals come back as
 * y_i = Y_l / m_l and z_j = Z_k / n_k. (The quotient is what MOSEK's presolve calls folding; a QAP linearization
 * folds to 0.28 of its size and its factor to a few percent of the work.) The hashes of the refinement are
 * only a guide: the sums are verified before the fold is taken. BRISK_LPNOFOLD=1 turns it off. */
static uint64_t fold_mix(uint64_t x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; return x ^ (x >> 31); }
static uint64_t fold_dbl(double v) { uint64_t u; if (v == 0.0) v = 0.0; memcpy(&u, &v, 8); return fold_mix(u); }
static _Thread_local const uint64_t *fold_keys_g;   /* (per thread: the comparator's keys, ISSUES 454) */
static int fold_cmp(const void *a, const void *b) { const uint64_t ka = fold_keys_g[*(const int *)a], kb = fold_keys_g[*(const int *)b]; return ka < kb ? -1 : ka > kb ? 1 : (*(const int *)a < *(const int *)b ? -1 : 1); }
/* (7 November 2026, later) the sorts of the refinement by radix (least significant digit first, 11 bits a digit, a digit that
 * is the same in every key skipped; stable), in place of qsort with a comparator: on neos-4754521-awarau (LP) the sorts were
 * 0.12 of its 0.22 s of refinement, on graphdraw-grafo2's (LP) standard form 0.11 of 0.19 s (fold_split below). Below 512
 * elements qsort */
#define FOLD_RB 11
#define FOLD_RN (1 << FOLD_RB)
/* classes 0..k-1 by increasing key; returns k */
static int fold_relabel(int n, const uint64_t *keys, int *cls, int *idx) {
    for (int i = 0; i < n; i++) idx[i] = i;
    fold_keys_g = keys; qsort(idx, (size_t)n, sizeof(int), fold_cmp);   /* (a radix sort here measured slower: the start keys repeat) */
    int k = 0;
    for (int t = 0; t < n; t++) { if (t > 0 && keys[idx[t]] != keys[idx[t - 1]]) k++; cls[idx[t]] = k; }
    return n > 0 ? k + 1 : 0;
}
/* ---- 22 October 2026 (the night): the same partition by incremental refinement (lp_fold_partition_inc). Each pass of
 * lp_fold_partition hashes every row and column and sorts all the keys; a refinement that splits a little at a time takes
 * hundreds of passes (neos-631710 (LP): 280 passes, 12.6 s on the problem as read and 19.1 s on its standard form, for a
 * solve of 0.06 s; chromaticindex512-7 (LP): 1,029 passes, 9.2 and 12.4 s). Here a row's key is the sum of mix(a_ij,
 * class of column j) over its entries, kept up to date: when a column changes class only its rows' keys change, and only
 * the classes of the touched rows are split (the touched members by their keys; the untouched ones keep the class's old
 * key and its number). Alternating over rows and columns until nothing splits gives the coarsest equitable refinement of
 * the start (rows by b; columns by cost, bound and freedom), the partition of lp_fold_partition; the numbering of the
 * classes differs. The work of a pass is that of the entries of the elements that changed. */
typedef struct { uint64_t key; int cls, el; } FoldEnt;
static int fold_ent_cmp(const void *a, const void *b) {
    const FoldEnt *x = a, *y = b;
    if (x->cls != y->cls) return x->cls < y->cls ? -1 : 1;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return x->el < y->el ? -1 : x->el > y->el;
}
static inline uint64_t fold_term(double v, int k, uint64_t salt) { return fold_mix(fold_dbl(v) ^ fold_mix((uint64_t)k + salt)); }
/* split the classes of the touched elements T (nt of them) by their keys H; cls, sz, ckey per class; the elements whose
 * class changed go to D with their old class in Dold; returns the new number of classes */
/* buf (n) in the order of (class, key) by radix (key first, then the class: stable), with tmp (n) beside it; the order among
 * equal (class, key), which qsort took by element, is the input's: neither the classes nor their numbers depend on it */
static void fold_radix_ent(FoldEnt *a, FoldEnt *tmp, int n, int maxcls) {
    size_t cnt[FOLD_RN]; FoldEnt *src = a, *dst = tmp;
    for (int sh = 0; sh < 64; sh += FOLD_RB) {
        memset(cnt, 0, sizeof cnt);
        for (int t = 0; t < n; t++) cnt[(src[t].key >> sh) & (FOLD_RN - 1)]++;
        if (cnt[(src[0].key >> sh) & (FOLD_RN - 1)] == (size_t)n) continue;
        size_t o = 0; for (int b = 0; b < FOLD_RN; b++) { const size_t c = cnt[b]; cnt[b] = o; o += c; }
        for (int t = 0; t < n; t++) dst[cnt[(src[t].key >> sh) & (FOLD_RN - 1)]++] = src[t];
        FoldEnt *w = src; src = dst; dst = w;
    }
    int cb = 0; while (cb < 31 && (1 << cb) <= maxcls) cb++;
    for (int sh = 0; sh < cb; sh += FOLD_RB) {
        memset(cnt, 0, sizeof cnt);
        for (int t = 0; t < n; t++) cnt[((unsigned)src[t].cls >> sh) & (FOLD_RN - 1)]++;
        if (cnt[((unsigned)src[0].cls >> sh) & (FOLD_RN - 1)] == (size_t)n) continue;
        size_t o = 0; for (int b = 0; b < FOLD_RN; b++) { const size_t c = cnt[b]; cnt[b] = o; o += c; }
        for (int t = 0; t < n; t++) dst[cnt[((unsigned)src[t].cls >> sh) & (FOLD_RN - 1)]++] = src[t];
        FoldEnt *w = src; src = dst; dst = w;
    }
    if (src != a) memcpy(a, src, sizeof(FoldEnt) * (size_t)n);
}
static int fold_split(int nt, const int *T, const uint64_t *H, int *cls, int *sz, uint64_t *ckey, int ncls, FoldEnt *buf, int *D, int *Dold, int *nd) {
    for (int t = 0; t < nt; t++) { buf[t].key = H[T[t]]; buf[t].cls = cls[T[t]]; buf[t].el = T[t]; }
    if (nt >= 512) { FoldEnt *tmp = xm(sizeof(FoldEnt) * (size_t)nt); fold_radix_ent(buf, tmp, nt, ncls); free(tmp); }
    else qsort(buf, (size_t)nt, sizeof(FoldEnt), fold_ent_cmp);
    int t = 0;
    while (t < nt) {
        const int k = buf[t].cls; int e = t; while (e < nt && buf[e].cls == k) e++;      /* the touched members of class k: [t, e) */
        const int untouched = sz[k] - (e - t);
        /* the runs of equal keys; the one that keeps the class's number: the untouched members' (key ckey[k]), else the longest */
        int keep = -1, best = -1;
        for (int a = t; a < e; ) { int b = a; while (b < e && buf[b].key == buf[a].key) b++;
            if (untouched > 0) { if (buf[a].key == ckey[k]) keep = a; }
            else if (b - a > best) { best = b - a; keep = a; }
            a = b; }
        int kept = untouched;
        for (int a = t; a < e; ) { int b = a; while (b < e && buf[b].key == buf[a].key) b++;
            if (a == keep) { kept += b - a; if (untouched == 0) ckey[k] = buf[a].key; }
            else { const int knew = ncls++; sz[knew] = b - a; ckey[knew] = buf[a].key;
                   for (int q = a; q < b; q++) { const int el = buf[q].el; cls[el] = knew; D[*nd] = el; Dold[*nd] = k; (*nd)++; } }
            a = b; }
        sz[k] = kept;
        t = e;
    }
    return ncls;
}
int lp_fold_partition_inc(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                          int *rcl, int *ccl, int *nrc, int *ncc) {
    return lp_fold_partition_stop(m, n, nfree, Ap, Ai, Ax, b, c, u, rcl, ccl, nrc, ncc, 0.0);
}
const volatile int *lp_get_stop(void);      /* (lpio.c: the stop flag of the calling thread) */
int lp_fold_partition_stop(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                           int *rcl, int *ccl, int *nrc, int *ncc, double stop) {
    /* (4 November 2026) the calling thread's stop flag read at every pass: the default route's main thread folds the problem
     * as read and the interior-point method's problems while the dual simplex method beside it may have its result already;
     * a stopped partition is "no fold". ns1111636 (LP): the dual simplex method done at 0.52 s, the run returned at 0.82 s
     * after three foldings */
    const volatile int *sflag = lp_get_stop(), *sflag2 = ne_stopf;   /* (ne_stopf: inside lpipm_solve, its caller's stop) */
    const int nz = Ap[n];
    int *Rp = NULL, *Rj = NULL; uint64_t *Rh = NULL, *Ch = NULL, *tR = NULL, *tC = NULL;
    const int mn = m > n ? m : n;
    uint64_t *kr = xz(sizeof(uint64_t) * (m + 1)), *kc = xz(sizeof(uint64_t) * (n + 1)), *ckr = xz(sizeof(uint64_t) * (m + 1)), *ckc = xz(sizeof(uint64_t) * (n + 1));
    int *idx = xz(sizeof(int) * mn + 4), *szr = xz(sizeof(int) * (m + 1)), *szc = xz(sizeof(int) * (n + 1));
    int *Dr = xm(sizeof(int) * (m + 1)), *Dro = xm(sizeof(int) * (m + 1)), *Dc = xm(sizeof(int) * (n + 1)), *Dco = xm(sizeof(int) * (n + 1));
    int *T = xz(sizeof(int) * mn + 4); char *mk = xz((size_t)mn + 1);
    FoldEnt *buf = xm(sizeof(FoldEnt) * ((size_t)mn + 1));
    const uint64_t SR = 0x1234567ull, SC = 0x7654321ull;
    /* the start: rows by b, columns by cost, bound and freedom (as lp_fold_partition) */
    for (int i = 0; i < m; i++) kr[i] = fold_dbl(b[i]);
    for (int j = 0; j < n; j++) kc[j] = fold_mix(fold_dbl(c[j]) ^ fold_mix(fold_dbl(u && u[j] < 1e30 ? u[j] : 1e300)) ^ (j < nfree ? 0x5bd1e995ull : 0));
    int nr = fold_relabel(m, kr, rcl, idx), nc = fold_relabel(n, kc, ccl, idx);
    /* (22 October 2026) the stop before any pass over the matrix: lp_cheb_10000x300 (6.04 million nonzeros) has 20,000
     * distinct right-hand sides, and the command line's check cost 0.35 s for that answer (ISSUES 421) */
    int stopped = (stop > 0 && (double)nr + nc > stop * ((double)m + n)) || (brisk_flag_get(sflag)) || (brisk_flag_get(sflag2));
    int pass = 0, ndr = 0, ndc = 0; double tr0 = lp_time();
    if (stopped) goto done;
    /* (7 November 2026, later) the terms' parts computed once: each entry's hash of its value (Ch by columns, Rh by rows) and
     * each class number's hash with the two salts (tR for the column classes in the rows' keys, tC for the row classes), so
     * that a term fold_term(a, k, salt) = mix(dbl(a) ^ mix(k + salt)) costs one mix instead of three: the same bits (the
     * keys' part of the refinement on neos-4754521-awarau, LP: 0.068 -> 0.049 s) */
    Rp = xz(sizeof(int) * (m + 2)); Rj = xm(sizeof(int) * (nz + 1)); Rh = xm(sizeof(uint64_t) * (nz + 1)); Ch = xm(sizeof(uint64_t) * (nz + 1));
    tR = xm(sizeof(uint64_t) * (n + 1)); tC = xm(sizeof(uint64_t) * (m + 1));
    for (int k = 0; k <= n; k++) tR[k] = fold_mix((uint64_t)k + SR);
    for (int k = 0; k <= m; k++) tC[k] = fold_mix((uint64_t)k + SC);
    for (int p = 0; p < nz; p++) Ch[p] = fold_dbl(Ax[p]);
    for (int p = 0; p < nz; p++) Rp[Ai[p] + 2]++;
    for (int i = 0; i < m; i++) Rp[i + 2] += Rp[i + 1];
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int q = Rp[Ai[p] + 1]++; Rj[q] = j; Rh[q] = Ch[p]; }
    for (int i = 0; i < m; i++) szr[rcl[i]]++;
    for (int j = 0; j < n; j++) szc[ccl[j]]++;
    /* the first passes over everything: the keys from scratch, every element touched */
    for (int i = 0; i < m; i++) { uint64_t h = 0; for (int p = Rp[i]; p < Rp[i + 1]; p++) h += fold_mix(Rh[p] ^ tR[ccl[Rj[p]]]); kr[i] = h; T[i] = i; }
    for (int k = 0; k < nr; k++) ckr[k] = 0;
    /* (all touched: every class's untouched part is empty, so the longest run keeps its number) */
    nr = fold_split(m, T, kr, rcl, szr, ckr, nr, buf, Dr, Dro, &ndr);
    if ((stop > 0 && (double)nr + nc > stop * ((double)m + n)) || (brisk_flag_get(sflag)) || (brisk_flag_get(sflag2))) { stopped = 1; goto done; }
    for (int j = 0; j < n; j++) { uint64_t h = 0; for (int p = Ap[j]; p < Ap[j + 1]; p++) h += fold_mix(Ch[p] ^ tC[rcl[Ai[p]]]); kc[j] = h; T[j] = j; }
    nc = fold_split(n, T, kc, ccl, szc, ckc, nc, buf, Dc, Dco, &ndc);
    ndr = 0;      /* (the rows' changes are in the columns' keys already, computed from the rows' current classes) */
    tr0 = lp_time(); pass = 2;
    while (ndc > 0 || ndr > 0) {
        if ((double)nr + nc > 0.8 * ((double)m + n)) { nr = m; nc = n; break; }     /* (as lp_fold_partition: no fold) */
        /* the rows of the columns that changed class: their keys, then their classes */
        int nt = 0;
        for (int d = 0; d < ndc; d++) { const int j = Dc[d], ko = Dco[d], kn = ccl[j];
            for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int i = Ai[p]; kr[i] += fold_mix(Ch[p] ^ tR[kn]) - fold_mix(Ch[p] ^ tR[ko]); if (!mk[i]) { mk[i] = 1; T[nt++] = i; } } }
        for (int t = 0; t < nt; t++) mk[T[t]] = 0;
        ndc = 0; ndr = 0;
        if (nt) nr = fold_split(nt, T, kr, rcl, szr, ckr, nr, buf, Dr, Dro, &ndr);
        pass++;
        if (ndr == 0) break;
        if ((double)nr + nc > 0.8 * ((double)m + n)) { nr = m; nc = n; break; }
        /* the columns of the rows that changed class */
        nt = 0;
        for (int d = 0; d < ndr; d++) { const int i = Dr[d], ko = Dro[d], kn = rcl[i];
            for (int p = Rp[i]; p < Rp[i + 1]; p++) { const int j = Rj[p]; kc[j] += fold_mix(Rh[p] ^ tC[kn]) - fold_mix(Rh[p] ^ tC[ko]); if (!mk[j]) { mk[j] = 1; T[nt++] = j; } } }
        for (int t = 0; t < nt; t++) mk[T[t]] = 0;
        ndr = 0;
        if (nt) nc = fold_split(nt, T, kc, ccl, szc, ckc, nc, buf, Dc, Dco, &ndc);
        pass++;
        if ((stop > 0 && (double)nr + nc > stop * ((double)m + n)) || (brisk_flag_get(sflag)) || (brisk_flag_get(sflag2))) { stopped = 1; break; }
    }
done:
    if (stopped) { nr = m; nc = n; }
    if (getenv("BRISK_LPDBG")) printf("[folding (incremental): %d passes, %d row and %d column classes%s, %.3fs]\n", pass, nr, nc, stopped ? " (stopped: no fold to the fraction asked)" : "", lp_time() - tr0);
    free(Rp); free(Rj); free(Rh); free(Ch); free(tR); free(tC); free(kr); free(kc); free(ckr); free(ckc); free(idx); free(szr); free(szc); free(Dr); free(Dro); free(Dc); free(Dco); free(T); free(mk); free(buf);
    *nrc = nr; *ncc = nc;
    return nr < m || nc < n;
}
/* the partition; returns the number of row classes (in *nrc) and column classes (*ncc), or 0 when there is nothing to fold */
int lp_fold_partition(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                             int *rcl, int *ccl, int *nrc, int *ncc) {
    const int nz = Ap[n];
    int *Rp = xz(sizeof(int) * (m + 2)), *Rj = xm(sizeof(int) * (nz + 1)); double *Rx = xm(sizeof(double) * (nz + 1));
    for (int p = 0; p < nz; p++) Rp[Ai[p] + 2]++;
    for (int i = 0; i < m; i++) Rp[i + 2] += Rp[i + 1];
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int q = Rp[Ai[p] + 1]++; Rj[q] = j; Rx[q] = Ax[p]; }
    uint64_t *kr = xm(sizeof(uint64_t) * (m + 1)), *kc = xm(sizeof(uint64_t) * (n + 1));
    int *idx = xm(sizeof(int) * (m > n ? m : n) + 4);
    for (int i = 0; i < m; i++) kr[i] = fold_dbl(b[i]);
    for (int j = 0; j < n; j++) kc[j] = fold_mix(fold_dbl(c[j]) ^ fold_mix(fold_dbl(u && u[j] < 1e30 ? u[j] : 1e300)) ^ (j < nfree ? 0x5bd1e995ull : 0));
    int nr = fold_relabel(m, kr, rcl, idx), nc = fold_relabel(n, kc, ccl, idx);
    const double tr0 = lp_time(); int round;
    for (round = 0; round < m + n + 2; round++) {
        for (int i = 0; i < m; i++) { uint64_t h = fold_mix((uint64_t)rcl[i] * 0x9e3779b97f4a7c15ull); for (int p = Rp[i]; p < Rp[i + 1]; p++) h += fold_mix(fold_dbl(Rx[p]) ^ fold_mix((uint64_t)ccl[Rj[p]] + 0x1234567ull)); kr[i] = h; }
        const int nr2 = fold_relabel(m, kr, rcl, idx);
        for (int j = 0; j < n; j++) { uint64_t h = fold_mix((uint64_t)ccl[j] * 0x94d049bb133111ebull); for (int p = Ap[j]; p < Ap[j + 1]; p++) h += fold_mix(fold_dbl(Ax[p]) ^ fold_mix((uint64_t)rcl[Ai[p]] + 0x7654321ull)); kc[j] = h; }
        const int nc2 = fold_relabel(n, kc, ccl, idx);
        const int done = nr2 == nr && nc2 == nc;
        nr = nr2; nc = nc2;
        if (done) break;
        /* 21 October 2026 (the integrator, the owner's decision): the refinement only splits classes, so once they number
         * more than 0.8 (m + n) the quotient would keep more than 80 % of the problem and save less than its own
         * construction costs: stop and do not fold. On ken-18 (LP) the full refinement took 3.5 s to remove 10 of 42,836
         * rows, on pds-20 (LP) 2.5 s for 0.5 %, against solves of 2.6 and 3.7 s. */
        if ((double)nr + nc > 0.8 * ((double)m + n)) { nr = m; nc = n; break; }
    }
    if (getenv("BRISK_LPDBG")) printf("[folding: the refinement %d rounds, %d row and %d column classes, %.3fs]\n", round + 1, nr, nc, lp_time() - tr0);
    free(Rp); free(Rj); free(Rx); free(kr); free(kc); free(idx);
    *nrc = nr; *ncc = nc;
    return nr < m || nc < n;
}
static int fold_icmp(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return x < y ? -1 : x > y; }
/* the quotient built and verified (the sums over the blocks the same for every row of a class and every column of a
 * class, to 1e-9 relative); the free classes first. Returns 0 when the partition is not equitable. */
int lp_fold_quotient(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                            int *rcl, int *ccl, int nr, int nc, int *nfree_h, int **Ap_h, int **Ai_h, double **Ax_h, double **b_h, double **c_h, double **u_h,
                            int *rcnt, int *ccnt) {
    /* the free classes first */
    { int *map = xm(sizeof(int) * (nc + 1)), *isf = xz(sizeof(int) * (nc + 1));
      for (int j = 0; j < nfree; j++) isf[ccl[j]] = 1;
      int w = 0; for (int k = 0; k < nc; k++) if (isf[k]) map[k] = w++;
      *nfree_h = w; for (int k = 0; k < nc; k++) if (!isf[k]) map[k] = w++;
      for (int j = 0; j < n; j++) ccl[j] = map[ccl[j]];
      free(map); free(isf); }
    for (int l = 0; l < nr; l++) rcnt[l] = 0;
    for (int k = 0; k < nc; k++) ccnt[k] = 0;
    for (int i = 0; i < m; i++) rcnt[rcl[i]]++;
    for (int j = 0; j < n; j++) ccnt[ccl[j]]++;
    /* the column sums B_kl, by the columns (the first column of a class defines them, the others are checked) */
    int *first_c = xm(sizeof(int) * (nc + 1)); for (int k = 0; k < nc; k++) first_c[k] = -1;
    for (int j = 0; j < n; j++) if (first_c[ccl[j]] < 0) first_c[ccl[j]] = j;
    /* (21 October 2026, LP/SOCP, ISSUES 227: the members of each class linked once; the search of the later columns for a
     * class's members, a scan of all of them per class, was quadratic: 5.2 s of osa-60's (LP) 6.8 s) */
    int *nxt_c = xm(sizeof(int) * (n + 1));
    { int *last = xm(sizeof(int) * (nc + 1)); for (int k = 0; k < nc; k++) last[k] = -1;
      for (int j = n - 1; j >= 0; j--) { nxt_c[j] = last[ccl[j]]; last[ccl[j]] = j; }
      free(last); }
    double *acc = xz(sizeof(double) * (nr + 1)), *refa = xz(sizeof(double) * (nr + 1)); int *touch = xm(sizeof(int) * (2 * nr + 2)); char *seen = xz(nr + 1);
    long nzh = 0; for (int k = 0; k < nc; k++) { const int j = first_c[k]; nzh += Ap[j + 1] - Ap[j]; }
    int *Bp = xz(sizeof(int) * (nc + 2)), *Bi = xm(sizeof(int) * (nzh + 1)); double *Bx = xm(sizeof(double) * (nzh + 1));
    int ok = 1; long w = 0;
    for (int k = 0; k < nc && ok; k++) {
        const int j0 = first_c[k]; int nt = 0;
        for (int p = Ap[j0]; p < Ap[j0 + 1]; p++) { const int l = rcl[Ai[p]]; if (!seen[l]) { seen[l] = 1; touch[nt++] = l; } acc[l] += Ax[p]; }
        Bp[k] = (int)w;
        /* (22 October 2026, the night: the row classes sorted here and the reference sums kept by row class; the search of
         * the reference for each class a member touches and the insertion sort below were quadratic in the column's
         * length: 1.9 s of rd-rplusc-21's (LP) 2.0 s of folding, columns of 1,370 row classes) */
        if (nt > 1) qsort(touch, (size_t)nt, sizeof(int), fold_icmp);
        for (int t = 0; t < nt; t++) { Bi[w] = touch[t]; Bx[w] = acc[touch[t]]; refa[touch[t]] = acc[touch[t]]; w++; }
        for (int t = 0; t < nt; t++) seen[touch[t]] = 0;      /* (acc kept for the check) */
        /* the other columns of the class */
        for (int j = nxt_c[j0]; j >= 0 && ok; j = nxt_c[j]) {
            int nt2 = 0;
            for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int l = rcl[Ai[p]]; if (!seen[l]) { seen[l] = 1; touch[nt + nt2++] = l; } acc[l] -= Ax[p]; }
            for (int t = 0; t < nt2; t++) { const int l = touch[nt + t]; const double ref = refa[l]; if (fabs(acc[l]) > 1e-9 * (1.0 + fabs(ref))) ok = 0; seen[l] = 0; acc[l] = ref; }   /* (the column's sums subtracted from the reference: zero when equal) */
            if (nt2 != nt) ok = 0;
        }
        for (int t = 0; t < nt; t++) { acc[touch[t]] = 0.0; refa[touch[t]] = 0.0; }
    }
    Bp[nc] = (int)w; free(refa);
    free(first_c); free(nxt_c);
    if (!ok) { free(acc); free(touch); free(seen); free(Bp); free(Bi); free(Bx); return 0; }
    /* the rows checked the same way: every row of a class has the same sums over the column classes (needed for Ahat) */
    { double *acc2 = xz(sizeof(double) * (nc + 1)); int *touch2 = xm(sizeof(int) * (nc + 1)); char *seen2 = xz(nc + 1);
      int *Rp = xz(sizeof(int) * (m + 2)), *Rj = xm(sizeof(int) * (Ap[n] + 1)); double *Rx = xm(sizeof(double) * (Ap[n] + 1));
      for (int p = 0; p < Ap[n]; p++) Rp[Ai[p] + 2]++;
      for (int i = 0; i < m; i++) Rp[i + 2] += Rp[i + 1];
      for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int q = Rp[Ai[p] + 1]++; Rj[q] = j; Rx[q] = Ax[p]; }
      int *first_r = xm(sizeof(int) * (nr + 1)); for (int l = 0; l < nr; l++) first_r[l] = -1;
      for (int i = 0; i < m; i++) if (first_r[rcl[i]] < 0) first_r[rcl[i]] = i;
      double *ref = xm(sizeof(double) * (nc + 1)); int *rk = xm(sizeof(int) * (nc + 1));
      for (int i = 0; i < m && ok; i++) {
          const int l = rcl[i], i0 = first_r[l]; if (i == i0) continue;
          int nt = 0; for (int p = Rp[i0]; p < Rp[i0 + 1]; p++) { const int k = ccl[Rj[p]]; if (!seen2[k]) { seen2[k] = 1; touch2[nt++] = k; } acc2[k] += Rx[p]; }
          for (int t = 0; t < nt; t++) { ref[t] = acc2[touch2[t]]; rk[t] = touch2[t]; acc2[touch2[t]] = 0.0; }
          int nt2 = 0; for (int p = Rp[i]; p < Rp[i + 1]; p++) { const int k = ccl[Rj[p]]; if (seen2[k] == 1) { seen2[k] = 2; nt2++; } acc2[k] += Rx[p]; }
          if (nt2 != nt) ok = 0;
          for (int p = Rp[i]; p < Rp[i + 1]; p++) if (seen2[ccl[Rj[p]]] == 0) ok = 0;    /* (an entry in a class the first row does not touch) */
          for (int t = 0; t < nt; t++) { const int k = rk[t]; if (fabs(acc2[k] - ref[t]) > 1e-9 * (1.0 + fabs(ref[t]))) ok = 0; acc2[k] = 0.0; seen2[k] = 0; }
      }
      free(acc2); free(touch2); free(seen2); free(Rp); free(Rj); free(Rx); free(first_r); free(ref); free(rk); }
    free(acc); free(touch); free(seen);
    if (!ok) { free(Bp); free(Bi); free(Bx); return 0; }
    /* Ahat_lk = n_k B_kl / m_l, by columns k (the rows l ascending within a column: sorted) */
    for (int k = 0; k < nc; k++) {
        for (long q = Bp[k]; q < Bp[k + 1]; q++) Bx[q] = Bx[q] * (double)ccnt[k] / (double)rcnt[Bi[q]];
        /* insertion sort by row (the column of a class is as long as one column of A) */
        for (long q = Bp[k] + 1; q < Bp[k + 1]; q++) { const int bi = Bi[q]; const double bx = Bx[q]; long r = q - 1; while (r >= Bp[k] && Bi[r] > bi) { Bi[r + 1] = Bi[r]; Bx[r + 1] = Bx[r]; r--; } Bi[r + 1] = bi; Bx[r + 1] = bx; }
    }
    *Ap_h = Bp; *Ai_h = Bi; *Ax_h = Bx;
    *b_h = xm(sizeof(double) * (nr + 1)); *c_h = xm(sizeof(double) * (nc + 1)); *u_h = xm(sizeof(double) * (nc + 1));
    for (int i = 0; i < m; i++) (*b_h)[rcl[i]] = b[i];
    for (int j = 0; j < n; j++) { (*c_h)[ccl[j]] = c[j] * (double)ccnt[ccl[j]]; (*u_h)[ccl[j]] = u && u[j] < 1e30 ? u[j] : 1e300; }
    return 1;
}

/* ---- 21 October 2026 (LP/SOCP): sifting, for LPs with many more columns than rows ----
 * (Bixby, Gregory, Lustig, Marsten and Shanno 1992, "Very large-scale linear programming: a case study in combining
 * interior point and simplex methods"; the sifting of CPLEX and Gurobi.) The LP is solved on a working set W of its
 * columns; the others are priced by their reduced costs c_j - a_j'y at the dual point y of that solve; the most negative
 * ones join W, and the loop ends when none is negative. Then x (W's solution, zero elsewhere) and y satisfy the
 * optimality conditions of the whole LP, which are measured on it. W starts with the free columns and the k cheapest
 * columns of each row. Every restricted LP is made feasible by two elastic columns per row (+e_i and -e_i at the cost
 * M = 1e3 (1 + max |c|)); they are zero at the end unless the LP is infeasible or its duals exceed M, and then the
 * whole LP is solved. Returns -1 when not taken or given up (the caller solves the whole LP). */
static _Thread_local const double *g_sift_rc;   /* (per thread, ISSUES 454) */
static int sift_cmp(const void *a, const void *b) { const double x = g_sift_rc[*(const int *)a], y = g_sift_rc[*(const int *)b]; return x < y ? -1 : x > y ? 1 : (*(const int *)a < *(const int *)b ? -1 : 1); }
static int lp_sift_solve(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                         const LpIpmOpts *opt, double *xout, double *yout, double *zout, LpIpmInfo *info) {
    static int mode = -1, kset = 0; static double ratio = 20.0, addf = 1.0;
    if (mode < 0) { const char *e_ = getenv("BRISK_LPSIFT"); mode = e_ ? atoi(e_) : 2;      /* 0 off, 1 whenever n >= 2 m, 2 (the default) by the shape: n - nfree >= 20 m and n >= 100,000 */
        if ((e_ = getenv("BRISK_LPSIFTK"))) kset = atoi(e_);
        if ((e_ = getenv("BRISK_LPSIFTRATIO"))) ratio = atof(e_);
        if ((e_ = getenv("BRISK_LPSIFTADD"))) addf = atof(e_); }
    if (mode == 0 || m < 1) return -1;
    if (!((double)(n - nfree) >= (mode == 1 ? 2.0 : ratio) * m && (mode == 1 || n >= 100000))) return -1;
    const double t0 = lp_time(), tol = opt->tol > 0 ? opt->tol : 1e-8, BIG = 1e29;
    const double cmax = nrminf(n, c), bmax = nrminf(m, b), M = 1e3 * (1.0 + cmax);
    /* the first working set of about 10 m columns: a column lies in avglen rows on average, so the k cheapest of each
     * row give about k m / avglen of them */
    const int kfirst = kset > 0 ? kset : (int)fmin(64.0, fmax(4.0, ceil(10.0 * (double)Ap[n] / fmax(1.0, (double)n))));
    /* A by rows, for the first working set */
    int *Rp = xz(sizeof(int) * (m + 2)), *Rj = xm(sizeof(int) * ((size_t)Ap[n] + 1));
    for (long p = 0; p < Ap[n]; p++) Rp[Ai[p] + 2]++;
    for (int i = 0; i < m; i++) Rp[i + 2] += Rp[i + 1];
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) Rj[Rp[Ai[p] + 1]++] = j;
    unsigned char *in = xz((size_t)n + 1);
    int nw = 0;
    for (int j = 0; j < nfree; j++) { in[j] = 1; nw++; }
    {   int *hp = xm(sizeof(int) * ((size_t)kfirst + 1));      /* a max-heap by cost of the k cheapest of the row so far */
        for (int i = 0; i < m; i++) {
            int h = 0;
            for (int q = Rp[i]; q < Rp[i + 1]; q++) {
                const int j = Rj[q]; if (j < nfree) continue;
                if (h < kfirst) { int s = h++; while (s > 0 && c[hp[(s - 1) / 2]] < c[j]) { hp[s] = hp[(s - 1) / 2]; s = (s - 1) / 2; } hp[s] = j; }
                else if (c[j] < c[hp[0]]) {
                    int s = 0;
                    for (;;) { const int l = 2 * s + 1, r = l + 1; int g = s; double cg = c[j];
                        if (l < h && c[hp[l]] > cg) { g = l; cg = c[hp[l]]; }
                        if (r < h && c[hp[r]] > cg) g = r;
                        if (g == s) break;
                        hp[s] = hp[g]; s = g; }
                    hp[s] = j;
                }
            }
            for (int t = 0; t < h; t++) if (!in[hp[t]]) { in[hp[t]] = 1; nw++; }
        }
        free(hp);
    }
    free(Rp); free(Rj);
    /* (31 October 2026) sifting pays only when an iteration on a working set costs much less than one on the whole LP: each
     * round is a solve of its own, and the rounds are several. With few rows the normal equations are dense whatever the
     * columns, and the factorization costs the same for both: cutstock (LPs of an independent benchmark, 7,899-10,000 rows,
     * 0.7-1 million columns) sifted 6 rounds for 401 s, then solved the whole LP in 64.5 s. The cost of an iteration on the
     * first working set (c_r) and on the whole LP (c_w, under the budget SIFT_ROUNDS c_r, so it stops early) by the method's
     * own estimate (lpipm_iter_flops); no sifting when c_w < SIFT_ROUNDS c_r. SIFT_ROUNDS = 4: the rounds sifting needs
     * when it succeeds (2-6 on the sets) */
    {
        {
            const double SIFT_ROUNDS = 4.0;
            int nwc = 0; long nzw = 0; for (int j = 0; j < n; j++) if (in[j]) { nwc++; nzw += Ap[j + 1] - Ap[j]; }
            int *Wp = xm(sizeof(int) * ((size_t)nwc + 1)), *Wi = xm(sizeof(int) * ((size_t)nzw + 1)); double *Wx = xm(sizeof(double) * ((size_t)nzw + 1));
            long w = 0; int k = 0;
            for (int j = 0; j < n; j++) if (in[j]) { Wp[k++] = (int)w; for (int p = Ap[j]; p < Ap[j + 1]; p++) { Wi[w] = Ai[p]; Wx[w++] = Ax[p]; } }
            Wp[nwc] = (int)w;
            const double cr = lpipm_iter_flops(m, nwc, Wp, Wi, Wx, 0);
            free(Wp); free(Wi); free(Wx);
            const double cw = cr < 1e299 ? lpipm_iter_flops(m, n, Ap, Ai, Ax, SIFT_ROUNDS * cr) : 1e300;
            if (opt->verbose > 1) printf("sifting: an iteration on the first working set %.2e flops, on the whole LP %s%.2e%s\n", cr, cw >= SIFT_ROUNDS * cr ? "above " : "", cw >= SIFT_ROUNDS * cr ? SIFT_ROUNDS * cr : cw, cw >= SIFT_ROUNDS * cr ? "" : ": the whole LP");
            if (cw < SIFT_ROUNDS * cr) { free(in); return -1; }
        }
    }
    double *rc = xm(sizeof(double) * ((size_t)n + 1)), *ys = xz(sizeof(double) * ((size_t)m + 1));
    int *neg = xm(sizeof(int) * ((size_t)n + 1)), *col = xm(sizeof(int) * ((size_t)n + 1));
    double *xs = NULL;
    int st = -1, rounds = 0, its = 0, done = 0, prev_nneg = 0; long nfact = 0, nsolve = 0, ncg = 0; double tfact = 0, tsolve = 0;
    while (!done) {
        rounds++;
        if (nw > n / 3 || rounds > 12) break;           /* (the working set no longer small: the whole LP) */
        const int ns = nw + 2 * m;
        long nzs = 2 * (long)m; for (int j = 0; j < n; j++) if (in[j]) nzs += Ap[j + 1] - Ap[j];
        int *Bp = xm(sizeof(int) * ((size_t)ns + 1)), *Bi = xm(sizeof(int) * ((size_t)nzs + 1));
        double *Bx = xm(sizeof(double) * ((size_t)nzs + 1)), *cs = xm(sizeof(double) * ((size_t)ns + 1)), *us = xm(sizeof(double) * ((size_t)ns + 1));
        long w = 0; int k = 0;
        for (int j = 0; j < n; j++) if (in[j]) {
            Bp[k] = (int)w; col[k] = j; cs[k] = c[j]; us[k] = u ? u[j] : 1e300;
            for (int p = Ap[j]; p < Ap[j + 1]; p++) { Bi[w] = Ai[p]; Bx[w++] = Ax[p]; }
            k++;
        }
        for (int i = 0; i < m; i++) for (int s = 0; s < 2; s++) { Bp[k] = (int)w; Bi[w] = i; Bx[w++] = s ? -1.0 : 1.0; cs[k] = M; us[k] = 1e300; k++; }
        Bp[ns] = (int)w;
        free(xs); xs = xz(sizeof(double) * ((size_t)ns + 1));
        double *zs = xz(sizeof(double) * ((size_t)ns + 1));
        LpIpmOpts o2 = *opt; o2.verbose = opt->verbose > 1 ? 1 : 0; o2.tol = 0.1 * tol;
        o2.central = 1;         /* (2 December 2026: the round's dual point prices the columns left out, see LpIpmOpts) */
        o2.analyzed = NULL;     /* (24 October 2026: a restricted problem's iteration is no measure for the caller's choice of form) */
        int s2 = 1;
        if (opt->timelimit > 0) o2.timelimit = opt->timelimit - (lp_time() - t0);
        LpIpmInfo i2; memset(&i2, 0, sizeof i2);
        if (opt->timelimit <= 0 || o2.timelimit > 0) {
            double dp = 0;
            s2 = lp_dual_solve(m, ns, nfree, Bp, Bi, Bx, b, cs, us, &o2, xs, ys, zs, &i2, &dp);
            if (s2 < 0) { LpIpmOpts op = o2; op.dthr = dp; s2 = lpipm_core(m, ns, nfree, Bp, Bi, Bx, b, cs, us, &op, xs, ys, zs, &i2, NULL, NULL); }
        }
        its += i2.iters; nfact += i2.nfact; nsolve += i2.nsolve; ncg += i2.ncg; tfact += i2.t_fact; tsolve += i2.t_solve;
        free(Bp); free(Bi); free(Bx); free(cs); free(us); free(zs);
        if (s2 != 0) break;
        double el = 0; for (int t = nw; t < ns; t++) el = fmax(el, xs[t]);
        int nneg = 0; double rmin = 0;
        const double thr = -0.1 * tol * (1.0 + cmax);
        for (int j = 0; j < n; j++) {
            if (in[j]) continue;
            double s = c[j]; for (int p = Ap[j]; p < Ap[j + 1]; p++) s -= Ax[p] * ys[Ai[p]];
            rc[j] = s;
            if (s < thr) { neg[nneg++] = j; if (s < rmin) rmin = s; }
        }
        if (opt->verbose > 1)
            printf("sifting: round %d, %d of %d columns, %d iterations, objective %.10e, elastic part %.1e, %d reduced costs negative (least %.1e), %.2fs\n",
                   rounds, nw, n, i2.iters, i2.pobj, el, nneg, rmin, lp_time() - t0);
        /* (24 October 2026) a round that prices out at least as many columns as the one before has not converged and will
         * not: the whole LP (supportcase19, LP: 37,219, 173,249, 162,598 columns priced out with the elastic part above zero,
         * four rounds and 23.6 s before the whole LP was solved; the transportation LPs 720, 6, 0) */
        {
          if (nneg > 0 && rounds >= 2 && nneg >= prev_nneg) break;
          prev_nneg = nneg; }
        if (nneg == 0) {
            if (el > 0.1 * tol * (1.0 + bmax)) break;       /* (infeasible, or duals beyond M: the whole LP) */
            for (int j = 0; j < n; j++) xout[j] = 0.0;
            for (int t = 0; t < nw; t++) xout[col[t]] = xs[t];
            memcpy(yout, ys, sizeof(double) * (size_t)m);
            st = 0; done = 1;
        } else {
            int add = (int)fmax((double)m, addf * nw); if (add > nneg) add = nneg;
            if (add < nneg) { g_sift_rc = rc; qsort(neg, (size_t)nneg, sizeof(int), sift_cmp); g_sift_rc = NULL; }
            for (int t = 0; t < add; t++) { in[neg[t]] = 1; nw++; }
            /* (1 December 2026) fewer than m columns priced out: the working set also takes the columns whose reduced cost is
             * nearest to zero from above, up to m in all. The next solve moves the multipliers a little, and the columns that
             * price out after it are these: without them a round, a whole solve, follows for a handful of columns (set-cover,
             * LP, 10,000 rows and 1.1 million columns: rounds for 20,399, 1,164, 168, 36 and 1 columns, 211 iterations in all).
             * BRISK_LPSIFTFILL=0: off (a test) */
            static int fill = -1; if (fill < 0) { const char *e_ = getenv("BRISK_LPSIFTFILL"); fill = e_ ? atoi(e_) : 1; }
            if (fill && !opt->xo && nneg < m) {      /* (not when a crossover follows: these columns have reduced costs near zero, the working LP's optimal face grows with them, and the interior point then has thousands of columns inside their bounds or with value and reduced cost both small: set-cover's crossover, 8 primal pushes without them, 2,341 with them, and it did not end) */
                int nc = 0;
                for (int j = 0; j < n; j++) if (!in[j]) neg[nc++] = j;       /* (the priced-out ones are in the set by now: these have rc >= thr) */
                int more = m - nneg; if (more > nc) more = nc;
                if (more < nc) { g_sift_rc = rc; qsort(neg, (size_t)nc, sizeof(int), sift_cmp); g_sift_rc = NULL; }
                for (int t = 0; t < more; t++) { in[neg[t]] = 1; nw++; }
                if (opt->verbose > 1) printf("sifting: %d more columns with the reduced costs nearest to zero (up to %.1e)\n", more, more > 0 ? rc[neg[more - 1]] : 0.0);
            }
        }
    }
    if (st == 0) {      /* the errors of the whole LP, as the method measures them */
        double *r = xz(sizeof(double) * ((size_t)m + 1));
        for (int j = 0; j < n; j++) if (xout[j] != 0.0) for (int p = Ap[j]; p < Ap[j + 1]; p++) r[Ai[p]] += Ax[p] * xout[j];
        double ep = 0, ed = 0, pobj = 0, dobj = 0;
        for (int i = 0; i < m; i++) { ep = fmax(ep, fabs(b[i] - r[i])); dobj += b[i] * yout[i]; }
        for (int j = 0; j < n; j++) {
            double s = c[j]; for (int p = Ap[j]; p < Ap[j + 1]; p++) s -= Ax[p] * yout[Ai[p]];
            if (zout) zout[j] = s;
            pobj += c[j] * xout[j];
            if (j < nfree) ed = fmax(ed, fabs(s));
            else if (u && u[j] < BIG) { if (s < 0) dobj += u[j] * s; ep = fmax(ep, fmax(0.0, xout[j] - u[j])); ep = fmax(ep, -xout[j]); }
            else { ed = fmax(ed, -s); ep = fmax(ep, -xout[j]); }
        }
        free(r);
        memset(info, 0, sizeof(*info));
        info->status = 0; info->iters = its; info->nfact = nfact; info->nsolve = nsolve; info->ncg = ncg; info->t_fact = tfact; info->t_solve = tsolve;
        info->pobj = pobj; info->dobj = dobj;
        info->pinf = ep / (1.0 + bmax); info->dinf = ed / (1.0 + cmax); info->gap = fabs(pobj - dobj) / (1.0 + fabs(pobj + opt->objoff));
        info->time = lp_time() - t0;
        if (opt->verbose > 0) printf("sifting: %d rounds, the LP solved on %d of its %d columns (%d iterations in all, %.2fs); on the whole LP: pinf %.1e dinf %.1e gap %.1e\n",
                                     rounds, nw, n, its, info->time, info->pinf, info->dinf, info->gap);
    } else if (opt->verbose > 0) printf("sifting: given up after %d rounds (%d of %d columns, %.2fs): the whole LP is solved\n", rounds, nw, n, lp_time() - t0);
    free(rc); free(ys); free(neg); free(col); free(xs); free(in);
    return st;
}

/* (23 November 2026) values that differ by rounding made equal: among the distinct values of v (zeros and infinite values
 * apart), sorted, a value joins the group of the first value before it when it has its sign and differs from it by at most
 * tol max(1, |v|) and by 1e-6 |v| (so never a value with zero, never tiny values with each other); every member takes its
 * group's first value. For the search of the classes of rows and columns that can be solved as one (the folding here, the
 * symmetry classes of simplex_pre.c): data written with ten digits can differ in the last digit between lines that are images
 * of each other. Returns the number of values changed */
static int snap_dcmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static inline size_t snap_slot(const double *tab, size_t cap, double x) {
    unsigned long long h; memcpy(&h, &x, sizeof h); h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33;
    size_t p = (size_t)h & (cap - 1);
    while (tab[p] != 0 && tab[p] != x) p = (p + 1) & (cap - 1);
    return p;
}
static inline int snap_join(double first, double x, double tol) { return (x > 0) == (first > 0) && x - first <= tol * fmax(1.0, fabs(first)) && x - first <= 1e-6 * fabs(first); }
/* the keys of the values in their numeric order (the bits of a double, the sign bit flipped, a negative value's other bits too) */
static inline unsigned long long snap_key(double x) { unsigned long long b; memcpy(&b, &x, sizeof b); return b >> 63 ? ~b : b | 0x8000000000000000ULL; }
static inline double snap_val(unsigned long long k) { const unsigned long long b = k >> 63 ? k & 0x7fffffffffffffffULL : ~k; double x; memcpy(&x, &b, sizeof x); return x; }
#define SNAP_HMAX 65536      /* (distinct values up to which the table of their bits stays in the cache) */
long lp_snap_values(double *v, long n, double tol) {
    if (n <= 1 || tol <= 0) return 0;
    const double t0_ = getenv("BRISK_SXSYMDBG") ? lp_time() : 0;
    long moved = 0, nmerge = 0; size_t cnt = 0; int big = 0;
    {   /* few distinct values (the usual case): a table of their bits, they alone sorted */
        /* (24 November 2026) the table sized by the values at hand, at least twice their number: at its full size (2 MB,
         * zeroed and swept at each call) the calls of one solve cost 2 to 5 ms, the whole time of a small LP many times over
         * (afiro, LP: 0.1 -> 3.9 ms) */
        size_t cap = 64; while (cap < 4 * SNAP_HMAX && cap < 2 * (size_t)n + 2) cap *= 2;
        double *tab = xz(sizeof(double) * cap);
        /* (1 December 2026: a value equal to the one before it is in the table already; rail4284, LP: 11 million entries, all 1) */
        double xl = 0;
        for (long i = 0; i < n && !big; i++) {
            const double x = v[i];
            if (x == xl || x == 0 || !(fabs(x) < 1e30)) continue;
            xl = x;
            const size_t p = snap_slot(tab, cap, x);
            if (tab[p] == 0) { tab[p] = x; if (++cnt > SNAP_HMAX) big = 1; }
        }
        if (!big && cnt >= 2) {
            double *d = xm(sizeof(double) * (cnt + 1)), *rep = xm(sizeof(double) * (cap + 1));
            { size_t k = 0; for (size_t q = 0; q < cap; q++) if (tab[q] != 0) d[k++] = tab[q]; }
            qsort(d, cnt, sizeof(double), snap_dcmp);
            double first = d[0];
            rep[snap_slot(tab, cap, d[0])] = d[0];
            for (size_t t = 1; t < cnt; t++) {
                const double x = d[t];
                if (snap_join(first, x, tol)) nmerge++; else first = x;
                rep[snap_slot(tab, cap, x)] = first;
            }
            if (nmerge) { double xp = 0, rp_ = 0; for (long i = 0; i < n; i++) {
                const double x = v[i];
                if (x == 0 || !(fabs(x) < 1e30)) continue;
                if (x != xp) { xp = x; rp_ = rep[snap_slot(tab, cap, x)]; }
                if (rp_ != x) { v[i] = rp_; moved++; }
            } }
            free(d); free(rep);
        }
        free(tab);
    }
    if (big && n <= 64000000) {
        /* many distinct values (roi5alpha10n8, LP: 878,327 among 2.2 million coefficients, 0.19 s by a table): every value's key
         * sorted by bytes (the bytes that all keys share skipped), the groups read off the sorted keys; only when some values
         * join a group is each value looked up among the groups' members */
        unsigned long long *k = xm(sizeof(unsigned long long) * ((size_t)n + 1)), *w = xm(sizeof(unsigned long long) * ((size_t)n + 1));
        long m = 0; unsigned long long all_or = 0, all_and = ~0ULL;
        for (long i = 0; i < n; i++) { const double x = v[i]; if (x == 0 || !(fabs(x) < 1e30)) continue; const unsigned long long key = snap_key(x); k[m++] = key; all_or |= key; all_and &= key; }
        for (int sh = 0; sh < 64; sh += 8) {
            if ((((all_or ^ all_and) >> sh) & 0xff) == 0) continue;
            size_t c[257]; memset(c, 0, sizeof c);
            for (long i = 0; i < m; i++) c[((k[i] >> sh) & 0xff) + 1]++;
            for (int b = 0; b < 256; b++) c[b + 1] += c[b];
            for (long i = 0; i < m; i++) w[c[(k[i] >> sh) & 0xff]++] = k[i];
            unsigned long long *t = k; k = w; w = t;
        }
        /* the distinct keys in place (k[0..cnt)), their groups' first values in w */
        cnt = 0;
        double first = 0;
        for (long i = 0; i < m; i++) {
            if (i > 0 && k[i] == k[cnt - 1]) continue;
            const double x = snap_val(k[i]);
            if (cnt > 0 && snap_join(first, x, tol)) nmerge++; else first = x;
            k[cnt] = k[i]; w[cnt] = snap_key(first); cnt++;
        }
        if (nmerge) {
            /* (1 December 2026) the keys that change marked in a table of bits (8 MB, one bit by a hash of the key), so that only
             * the values whose bit is set are looked up among the sorted keys: with nearly all the values distinct and few of them
             * joining a group, the look-up of every value (24 probes each in an array far larger than the cache) took four fifths
             * of the time (portfolio_tail-32 of the outside benchmark, LP: 11.2 million coefficients, 5.2 s a call, two calls) */
            const int hb = 26; unsigned long long *bits = xz(sizeof(unsigned long long) * ((size_t)1 << (hb - 6)));
#define SNAP_HASH(key) (((key) * 0x9E3779B97F4A7C15ULL) >> (64 - hb))
            for (size_t t = 0; t < cnt; t++) if (w[t] != k[t]) { const unsigned long long h = SNAP_HASH(k[t]); bits[h >> 6] |= 1ULL << (h & 63); }
            for (long i = 0; i < n; i++) {
                const double x = v[i];
                if (x == 0 || !(fabs(x) < 1e30)) continue;
                const unsigned long long key = snap_key(x), h = SNAP_HASH(key);
                if (!((bits[h >> 6] >> (h & 63)) & 1)) continue;
                size_t lo = 0, hi = cnt - 1;
                while (lo < hi) { const size_t mid = (lo + hi) / 2; if (k[mid] < key) lo = mid + 1; else hi = mid; }
                if (w[lo] != key) { v[i] = snap_val(w[lo]); moved++; }
            }
#undef SNAP_HASH
            free(bits);
        }
        free(k); free(w);
    }
    if (getenv("BRISK_SXSYMDBG")) fprintf(stderr, "[snap: %ld values, %zu distinct%s, %ld merged, %ld moved, %.3f s]\n", n, cnt, big && n > 64000000 ? " or more (left as they are)" : "", nmerge, moved, lp_time() - t0_);
    return moved;
}
/* (the tolerance: 1e-9; BRISK_SXSYMTOL=tol for tests, 0: the values compared exactly) */
double lp_snap_tol(void) { static double t = -1; if (t < 0) { const char *e_ = getenv("BRISK_SXSYMTOL"); t = e_ ? atof(e_) : 1e-9; } return t; }
static int lpipm_solve_in(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                          const LpIpmOpts *opt, double *x, double *y, double *z, LpIpmInfo *info);
/* the forms of a problem tried in turn: the sifting, the dual form when the cost model chooses it, the problem as given */
static int lp_solve_forms(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                          const LpIpmOpts *opt, double *x, double *y, double *z, LpIpmInfo *info) {
    int st = lp_sift_solve(m, n, nfree, Ap, Ai, Ax, b, c, u, opt, x, y, z, info);
    double dp = 0;
    if (st < 0) st = lp_dual_solve(m, n, nfree, Ap, Ai, Ax, b, c, u, opt, x, y, z, info, &dp);
    /* (16 November 2026) no choice of the forms made (dp 0): the caller's own choice on this matrix, if it gave one (LpIpmOpts.dthr;
     * the second attempt on the problem as read, from the comparison that declined the presolved problem) */
    if (st < 0) { LpIpmOpts op = *opt; op.dthr = dp != 0 ? dp : opt->dthr; st = lpipm_core(m, n, nfree, Ap, Ai, Ax, b, c, u, &op, x, y, z, info, NULL, NULL); }
    return st;
}
int lpipm_solve(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                const LpIpmOpts *opt, double *x, double *y, double *z, LpIpmInfo *info) {
    const double dl = ne_dl; const volatile int *sf = ne_stopf;
    ne_dl = opt && opt->timelimit > 0 ? lp_time() + opt->timelimit : 0; ne_stopf = opt ? opt->stop : NULL;
    /* (10 November 2026) stopped before it starts (the race's simplex job has won while the caller prepared the problem):
     * nothing done. Its set-up (the folding check, the copy, the scaling, the analysis) took about 1 ms on a transport LP of
     * 4,900 columns before its first look at the flag, a quarter of the race's time there */
    if (opt && brisk_flag_get(opt->stop)) {
        memset(info, 0, sizeof *info); info->status = 6; snprintf(info->why, sizeof info->why, "stopped");
        ne_dl = dl; ne_stopf = sf; return 6;
    }
    blas_one_begin();     /* (1 December 2026: OpenBLAS on one thread for the solve, see blas_one.h; the conic entry of the library comes here without brisk_main) */
    const int st = lpipm_solve_in(m, n, nfree, Ap, Ai, Ax, b, c, u, opt, x, y, z, info);
    blas_one_end();
    ne_dl = dl; ne_stopf = sf;
    return st;
}
static int lpipm_solve_in(int m, int n, int nfree, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c, const double *u,
                          const LpIpmOpts *opt, double *x, double *y, double *z, LpIpmInfo *info) {
    /* (18 October 2026: the busy-machine rule of the other engines, solver.c: only the free cores; restored on return) */
#ifdef _OPENMP
    const int ntb = omp_in_parallel() ? -1 : brisk_threads_busy(0);
#endif
    int st = -1, folded = 0;
    if (getenv("BRISK_LPWRITE")) {      /* (experiments: the standard form as the method gets it, as a free MPS file:
                                           min c'x, A x = b, 0 <= x <= u, the first nfree columns free) */
        FILE *fw = fopen(getenv("BRISK_LPWRITE"), "w");
        if (fw) {
            fprintf(fw, "NAME stdform\nROWS\n N obj\n");
            for (int i = 0; i < m; i++) fprintf(fw, " E r%d\n", i);
            fprintf(fw, "COLUMNS\n");
            for (int j = 0; j < n; j++) {
                if (c[j] != 0) fprintf(fw, " x%d obj %.17g\n", j, c[j]);
                for (int p = Ap[j]; p < Ap[j + 1]; p++) fprintf(fw, " x%d r%d %.17g\n", j, Ai[p], Ax[p]);
            }
            fprintf(fw, "RHS\n");
            for (int i = 0; i < m; i++) if (b[i] != 0) fprintf(fw, " rhs r%d %.17g\n", i, b[i]);
            fprintf(fw, "BOUNDS\n");
            for (int j = 0; j < n; j++) {
                if (j < nfree) fprintf(fw, " FR bnd x%d\n", j);
                else if (u && u[j] < 1e29) fprintf(fw, " UP bnd x%d %.17g\n", j, u[j]);
            }
            fprintf(fw, "ENDATA\n"); fclose(fw);
        }
    }
    if (!getenv("BRISK_LPNOFOLD") && m > 0 && n > 0) {       /* (20 October 2026: the coarsest equitable partition, when it is coarser than the trivial one) */
        const double *fA = Ax, *fb = b, *fc = c, *fu = u;
        int *rcl = xm(sizeof(int) * (m + 1)), *ccl = xm(sizeof(int) * (n + 1)); int nr = m, nc = n;
        const double tf = lp_time();
        /* (23 November 2026) when the data as given have no classes, those of the data with values that differ by rounding made equal
         * (lp_snap_values; cont1, LP: 120,395 x 121,192 folds 8 times, and not at all with the values compared exactly); the
         * problem on the classes is that of the data so changed, its point carried back a point of the problem within that rounding */
        /* (1 December 2026) one partition in the usual case: the changed data's classes are unions of the classes of the data
         * as given (equal values stay equal), so when the changed data have none the data as given have none, and only when
         * the changed data fold are the data as given partitioned too, their classes preferred (before, an LP without classes
         * was partitioned twice: dlr1, LP, 0.37 s each) */
        double *sA = NULL, *sb = NULL, *sc = NULL, *su = NULL;
        int fold; long moved = 0; const double tol = lp_snap_tol();
        if (tol > 0 && !ne_expired()) {
            const long nz = Ap[n];
            sA = xm(sizeof(double) * (nz + 1)); memcpy(sA, Ax, sizeof(double) * nz); moved += lp_snap_values(sA, nz, tol);
            sb = xm(sizeof(double) * (m + 1)); memcpy(sb, b, sizeof(double) * m); moved += lp_snap_values(sb, m, tol);
            sc = xm(sizeof(double) * (n + 1)); memcpy(sc, c, sizeof(double) * n); moved += lp_snap_values(sc, n, tol);
            if (u) { su = xm(sizeof(double) * (n + 1)); memcpy(su, u, sizeof(double) * n); moved += lp_snap_values(su, n, tol); }
        }
        if (!moved) fold = lp_fold_partition_inc(m, n, nfree, Ap, Ai, fA, fb, fc, fu, rcl, ccl, &nr, &nc);
        else {
            fold = lp_fold_partition_inc(m, n, nfree, Ap, Ai, sA, sb, sc, u ? su : fu, rcl, ccl, &nr, &nc);
            if (fold) {
                int *rcl0 = xm(sizeof(int) * (m + 1)), *ccl0 = xm(sizeof(int) * (n + 1)); int nr0 = m, nc0 = n;
                if (lp_fold_partition_inc(m, n, nfree, Ap, Ai, fA, fb, fc, fu, rcl0, ccl0, &nr0, &nc0)) {      /* the data as given fold: their classes */
                    memcpy(rcl, rcl0, sizeof(int) * m); memcpy(ccl, ccl0, sizeof(int) * n); nr = nr0; nc = nc0;
                } else {
                    fA = sA; fb = sb; fc = sc; if (u) fu = su;
                    if (opt->verbose > 0) printf("folding: %ld values that differ by rounding (at most %.0e) made equal\n", moved, tol);
                }
                free(rcl0); free(ccl0);
            }
        }
        if (fold) {
            int nfh = 0, *Aph = NULL, *Aih = NULL; double *Axh = NULL, *bh = NULL, *ch = NULL, *uh = NULL;
            int *rcnt = xm(sizeof(int) * (nr + 1)), *ccnt = xm(sizeof(int) * (nc + 1));
            if (lp_fold_quotient(m, n, nfree, Ap, Ai, fA, fb, fc, fu, rcl, ccl, nr, nc, &nfh, &Aph, &Aih, &Axh, &bh, &ch, &uh, rcnt, ccnt)) {
                if (opt->verbose > 0) printf("folding: %d rows -> %d, %d columns -> %d (the coarsest equitable partition of the constraint graph; %.2fs)\n", m, nr, n, nc, lp_time() - tf);
                double *xh = xz(sizeof(double) * (nc + 1)), *yh = xz(sizeof(double) * (nr + 1)), *zh = xz(sizeof(double) * (nc + 1));
                double dp = 0;
                st = lp_dual_solve(nr, nc, nfh, Aph, Aih, Axh, bh, ch, uh, opt, xh, yh, zh, info, &dp);
                if (st < 0) { LpIpmOpts op = *opt; op.dthr = dp; st = lpipm_core(nr, nc, nfh, Aph, Aih, Axh, bh, ch, uh, &op, xh, yh, zh, info, NULL, NULL); }
                for (int j = 0; j < n; j++) x[j] = xh[ccl[j]];
                for (int i = 0; i < m; i++) y[i] = yh[rcl[i]] / (double)rcnt[rcl[i]];
                if (z) for (int j = 0; j < n; j++) z[j] = zh[ccl[j]] / (double)ccnt[ccl[j]];
                free(xh); free(yh); free(zh); folded = 1;
            } else if (opt->verbose > 0) printf("folding: the partition of the hashes is not equitable (%d rows, %d columns): not taken\n", nr, nc);
            free(Aph); free(Aih); free(Axh); free(bh); free(ch); free(uh); free(rcnt); free(ccnt);
        }
        free(rcl); free(ccl); free(sA); free(sb); free(sc); free(su);
    }
    /* (10 November 2026) the stop seen between the set-up's steps (the folding check above, about 0.5 ms on a transport LP of
     * 4,900 columns; the copy and the scaling in lpipm_core0, as much again): the race's simplex job may have won meanwhile */
    if (!folded && ne_expired()) { memset(info, 0, sizeof *info); info->status = 6; snprintf(info->why, sizeof info->why, "stopped"); st = 6; }
    else if (!folded) {
        st = lp_solve_forms(m, n, nfree, Ap, Ai, Ax, b, c, u, opt, x, y, z, info);
    }
#ifdef _OPENMP
    if (ntb > 0) omp_set_num_threads(ntb);
#endif
    lp_sep_keep_drop();     /* (the dissection kept for this solve's set-up, when it was not taken) */
    return st;
}
