/* qpipm.c - the QP solver's interior-point method (the SOCP developer, 22 October 2026).
 *
 * Primal-dual infeasible-start method with Mehrotra's predictor-corrector for
 *     min 1/2 x'Hx + c'x   s.t.  rl <= A x <= ru,  xl <= x <= xu
 * Each finite bound has its own slack and multiplier: x - tl = xl, x + tu = xu, and for an inequality row with s = A x,
 * s - wl = rl, s + wu = ru; equality rows (rl = ru) keep A x = b. The Newton system reduces to the quasi-definite
 *     [ -(H + Dx + rho I)   A'            ] [dx]   [ -R1 ]
 *     [  A                  Ds^-1 + delta ] [dy] = [  R2 ]
 * Dx = zl/tl + zu/tu, Ds = vl/wl + vu/wu (0 rows of Ds^-1 for equalities), factored by BRISK's sparse signed Cholesky
 * (sparsechol.c: the signs prescribed, -1 on x, +1 on the rows) and refined against the matrix with the regularization
 * at 1e-14. Before the iteration: fixed variables substituted, rows without bounds dropped, Ruiz's equilibration of
 * [H A'; A 0] and a scaling of the cost. The measures of the end are computed on the problem as given (qp_errors). */
#include "qp.h"
#include "deprows.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include "qp_fminmax.h"
#include "qpstage.h"
#include "qpldl.h"
/* (15 November 2026, the QP developer) A loop on the threads when the condition holds, the plain loop otherwise. An OpenMP
 * "parallel ... if (condition)" still enters the runtime when the condition fails (a team of one thread is made and
 * released: about 2,000 instructions with an allocation), and the loops below run at every product of an iteration: on
 * a QP of two variables the equilibration's 21 sweeps alone were 17 % of the solve's instructions. */
#define QP_PAR_FOR(cond, ...) { if (cond) { _Pragma("omp parallel for schedule(static)") __VA_ARGS__ } else { __VA_ARGS__ } }
#include "blas_one.h"
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>
#include "alloc.h"      /* (8 December 2026, ISSUES 978: the registry of a solve's allocations, in the library; the try variants of an allocation) */
/* (25 October 2026) dsyrk for the dense assembly of the normal equations, with the build's BLAS prefix (brisk.h's BL) */
#ifndef BLAS_PREFIX
#define BLAS_PREFIX
#endif
#define QP_CAT2(a, b) a##b
#define QP_CAT(a, b) QP_CAT2(a, b)
void QP_CAT(BLAS_PREFIX, dsyrk_)(const char *, const char *, const int *, const int *, const double *, const double *, const int *,
                                 const double *, double *, const int *);
#define qp_dsyrk QP_CAT(BLAS_PREFIX, dsyrk_)
#define qp_dgemm QP_CAT(BLAS_PREFIX, dgemm_)
void qp_dgemm(const char *, const char *, const int *, const int *, const int *, const double *, const double *, const int *, const double *, const int *, const double *, double *, const int *);
void   schol_set_solve_nt(int nt);         /* the solves' large nodes by fixed blocks on nt threads */
#ifdef _OPENMP
#include <omp.h>
#if defined(BRISK_LIBRARY)
/* (8 December 2026, ISSUES 978) in the library a fatal error returns to the caller (brisk_exit, main.c), as in the sources
 * that include brisk.h: exit() here ended the host process */
void brisk_exit(int code) __attribute__((noreturn));
#define exit(c) brisk_exit(c)
#endif
void brisk_itab_row(int it, double pobj, double dobj, double pinf, double dinf, double gap, double mu, double step);   /* (main.c) */
void brisk_itab_end(void);
#endif

typedef struct SChol SChol;
SChol *schol_analyze_adj(int m, int *deg, int **nbr, size_t fillcap);
void   schol_free(SChol *S);
double *schol_values(SChol *S);
size_t schol_offset(const SChol *S, size_t r, size_t c);
void   schol_set_signs(SChol *S, const signed char *sgn_orig);
void   schol_set_dynpiv(SChol *S, double p);
void   schol_set_tinypiv(SChol *S, double t);
int    schol_ndyn(const SChol *S);
int    schol_factor(SChol *S, double shift);
void   schol_solve(const SChol *S, double *b, double *work);
void   schol_solve_many(const SChol *S, double *Bm, int nrhs, double *work);
SChol *schol_reanalyze_amalg(SChol *S, double f);
void   schol_set_inplace(SChol *S, int on);
int    schol_inplace(const SChol *S);
static SChol *qp_amalg(SChol *S, int nunk);
size_t schol_nnz(const SChol *S);
double schol_flops(const SChol *S);
void   schol_set_solve_seq(int on);
void   schol_set_panel_threads(int nt);    /* the team of the factorization's fixed tiles (the same arithmetic for any team) */
int    schol_panel_threads(void);
void   schol_set_cone_tiles(int on);        /* large nodes with pivot rules by fixed tiles */
void   schol_set_bigseq(int nt);            /* the SOCP solver's route: the subtrees below the cut as tasks on nt threads */
void   schol_set_part_topmax(double f);     /* the triangular solves by subtrees whatever the top's share (f = 1) */
int    schol_solve_part(SChol *S, double *b, double *work, int nt);
const int *schol_perm(const SChol *S);      /* the analysis's order: perm[k] is the unknown at position k */
double schol_nupdates(const SChol *S);      /* the updates of one supernode by another that a factorization makes */
/* (23 October 2026, the SOCP developer) the solve by independent subtrees (sparsechol.c: the same bits at any thread count),
 * a test: BRISK_QPSOLVEPART=1. Not the default: on the 25 QPs over a second at two threads 1.11 of the total time
 * (QPLIB_8500 2.9 with two more iterations, CONT-300 1.35; bench/qp_part/); the cause is not found (the default solve is
 * sequential here too); TRICKS 8 */
/* (1 November 2026, the SOCP developer; the owner's QP benchmark, audit A9: the MPC replays) the analysis of the normal
 * equations kept between the solves of a persistent model (qpas.c owns it: qp_ipm_memo_use around its interior-point
 * solves): M's ordering, symbolic factorization and merged supernodes, keyed by the pattern of M (schol_adj_key over its
 * rows' neighbours, and its order): a re-solve with the same pattern (new bounds or costs, the same rows and columns after
 * the presolve) takes it instead of analysing again. The analysis is deterministic, so the factor and the bits are those
 * of a fresh solve. Only for the normal equations without dense columns apart or dense assembly. BRISK_QPMEMO=0: off */
/* (1 November 2026, the SOCP developer) the persistent model's memory between its interior-point solves: M's analysis (key:
 * M's pattern), and, under a key of the constraint matrix's own pattern (akey), M's pattern skipped and the row-wise
 * assembly's table (gmp, gmk, gmo: the places in M's factor) kept; both depend on the pattern alone. The 96-mass MPC
 * plant (QP): 0.5 s for the pattern and 0.6 s for the table at every re-solve of 5.6 s */
typedef struct QpIpmMemo { uint64_t key, akey; int m; SChol *M; QpLdl *lm;      /* (lm: the column-by-column factorization of M, kept with its analysis) */
    uint64_t pkey; int pnone;     /* (9 December 2026) the presolve scans' inputs at the last solve, and whether they found nothing */
    uint64_t okey;                /* (9 December 2026) the matrices of the problem the model's memory was built for (qp_ipm_own_ok) */
    int *gmp, *gmk; size_t *gmo;
    /* (14 November 2026) the stage-wise normal equations' levels and blocks, keyed by the constraint matrix's pattern */
    uint64_t skey; QpStageNe *sne; uint64_t srej;       /* (srej: the pattern the automatic rule last turned away) */
    /* (14 November 2026) the last optimal point of the model's interior-point solves, on the problem the method was given
     * (wn variables, wm rows), for the next solve's start; wmu0: the standard start's complementarity, of the last solve
     * that began from the standard start */
    int wn, wm, wvalid; double *wx, *wy, *wz, wmu0;
    /* (14 November 2026) the matrices' equilibration: the scaling factors and the scaled entries of H and A, keyed by the
     * pattern and the values of the matrices it started from (a model's re-solve changes costs and bounds, not these) */
    uint64_t ekey; int en, em; size_t enh, ena; double *eD, *eE, *eHx, *eAx;
    /* (15 November 2026, the QP developer) the reduction of the model's own problem, kept while its outcome cannot
     * change: the model's matrices are fixed (a model's updates are bounds and costs), so the reduced problem's pattern,
     * maps and runs depend only on which columns are fixed and which rows are bounded and how (the signatures rsc, rsr).
     * A re-solve with the same signatures takes them from here, with the scaled A of the equilibration above, and
     * computes only what the new bounds and costs change (reduce_fast). rgen counts the reductions stored; egen and sgen
     * say which of them the equilibration and the stage-wise structure above belong to; pe: the structures of the errors
     * on the problem as given (PErr), which depend on the model's A alone. */
    int rvalid, rgen, egen, sgen, rn0, rm0, rn, rm, rpA; size_t rna0, rnh0; uint64_t sgk;      /* (sgk: the pattern key of the kept reduction's A, for the stage-wise structure) */
    char *rsc, *rsr, *rz, *runused; int *rAp, *rAi, *rHp, *rHi, *rcol0, *rrow0, *rcr, *rcrr, *rcrl, *rcrq, *rcg, *rcgu; char *rcrs; void *pe;
    int rncs, *rcsrow, *rcscol; double *rcsa;   /* (28 November 2026) the equality cascade of reduce: its rows, columns and entries in order */
    /* (27 November 2026) smode: the stage mode (1 or 3) under which sgk was set; the doubleton presolve's rows with exactly
     * two nonzero entries in the model's A (dbl_rows, dbl_nr of them; dbl_ok: found, for A of dbl_n columns, dbl_m rows,
     * dbl_na entries), so that its scan is the rows' bounds alone at a re-solve (qp_memo_dbl_rows) */
    int smode, dbl_ok, dbl_nr, dbl_n, dbl_m; long dbl_na; int *dbl_rows;
    /* (29 November 2026) the parallel rows of the model's A (qppar_presolve): each row's representative and ratio (par_rep,
     * par_lam; -1 and 1 for a row parallel to none), par_np of them parallel to another; par_ok: found, for A of par_n
     * columns, par_m rows, par_na entries */
    int par_ok, par_np, par_n, par_m; long par_na; int *par_rep; double *par_lam; } QpIpmMemo;
static _Thread_local QpIpmMemo *g_qp_memo = NULL;
/* 1 while the problem handed to the method is the model's own (not a presolved copy of it): qp_solve_ipm_dbl says so */
static _Thread_local int g_qp_own = 0;
void qp_ipm_own(int on) { g_qp_own = on; }
/* (27 November 2026) for the doubleton presolve of a model's problem (qpdbl.c, dbl_any): the rows of A with exactly two
 * nonzero entries, counted once for the model (its matrices are fixed; a model's updates are bounds and costs). NULL
 * when no model's memory is in use or memory ran out: the caller then counts them itself */
const int *qp_memo_dbl_rows(const QpProb *P, int *nr) {
    QpIpmMemo *Q = g_qp_memo; if (!Q || !P->Ap) return NULL;
    const int n = P->n, m = P->m; const long na = P->Ap[n];
    if (!Q->dbl_ok || Q->dbl_n != n || Q->dbl_m != m || Q->dbl_na != na) {
        free(Q->dbl_rows); Q->dbl_rows = NULL; Q->dbl_ok = 0;
        int *rc = brisk_try_calloc((size_t)m + 1, sizeof(int)); if (!rc) return NULL;
        for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0) rc[P->Ai[p]]++;
        int k = 0; for (int i = 0; i < m; i++) k += rc[i] == 2;
        Q->dbl_rows = brisk_try_malloc(sizeof(int) * ((size_t)k + 1)); if (!Q->dbl_rows) { free(rc); return NULL; }
        k = 0; for (int i = 0; i < m; i++) if (rc[i] == 2) Q->dbl_rows[k++] = i;
        free(rc); Q->dbl_nr = k; Q->dbl_n = n; Q->dbl_m = m; Q->dbl_na = na; Q->dbl_ok = 1;
    }
    *nr = Q->dbl_nr; return Q->dbl_rows;
}
/* (29 November 2026) for the parallel rows of a model's problem (qpdbl.c, qppar_presolve): the rows' representatives and
 * ratios found at the model's first solve (its matrices are fixed; a model's updates are bounds and costs), so that a
 * re-solve merges the bounds alone. Returns the number of rows parallel to another, or -1 when no model's memory is in use
 * or nothing is kept for this A (the caller then searches and keeps what it found, qp_memo_par_put) */
int qp_memo_par_get(const QpProb *P, const int **rep, const double **lam) {
    QpIpmMemo *Q = g_qp_memo;
    if (!Q || !P->Ap || !Q->par_ok || Q->par_n != P->n || Q->par_m != P->m || Q->par_na != P->Ap[P->n]) return -1;
    *rep = Q->par_rep; *lam = Q->par_lam; return Q->par_np;
}
void qp_memo_par_put(const QpProb *P, int np, const int *rep, const double *lam) {
    QpIpmMemo *Q = g_qp_memo; if (!Q || !P->Ap) return;
    free(Q->par_rep); free(Q->par_lam); Q->par_rep = NULL; Q->par_lam = NULL; Q->par_ok = 0;
    if (np > 0) {
        Q->par_rep = brisk_try_malloc(sizeof(int) * ((size_t)P->m + 1)); Q->par_lam = brisk_try_malloc(sizeof(double) * ((size_t)P->m + 1));
        if (!Q->par_rep || !Q->par_lam) { free(Q->par_rep); free(Q->par_lam); Q->par_rep = NULL; Q->par_lam = NULL; return; }
        memcpy(Q->par_rep, rep, sizeof(int) * (size_t)P->m); memcpy(Q->par_lam, lam, sizeof(double) * (size_t)P->m);
    }
    Q->par_np = np; Q->par_n = P->n; Q->par_m = P->m; Q->par_na = P->Ap[P->n]; Q->par_ok = 1;
}
static _Thread_local int g_red_indep = 0;      /* (reduce) no numerical dependence test took part: fewer than two equality rows, or the pattern alone set every one aside */
void *qp_ipm_memo_new(void) { return calloc(1, sizeof(QpIpmMemo)); }
static void qp_memo_table_free(QpIpmMemo *Q) { free(Q->gmp); free(Q->gmk); free(Q->gmo); Q->gmp = Q->gmk = NULL; Q->gmo = NULL; Q->akey = 0; }
static void qp_memo_red_free(QpIpmMemo *Q) {
    free(Q->rsc); free(Q->rsr); free(Q->rz); free(Q->runused); free(Q->rAp); free(Q->rAi); free(Q->rHp); free(Q->rHi); free(Q->rcol0); free(Q->rrow0);
    free(Q->rcr); free(Q->rcrr); free(Q->rcrl); free(Q->rcrq); free(Q->rcg); free(Q->rcgu); free(Q->rcrs); Q->rcg = Q->rcgu = NULL; Q->rcrs = NULL;
    free(Q->rcsrow); free(Q->rcscol); free(Q->rcsa); Q->rcsrow = Q->rcscol = NULL; Q->rcsa = NULL; Q->rncs = 0;
    Q->rsc = Q->rsr = Q->rz = Q->runused = NULL; Q->rAp = Q->rAi = Q->rHp = Q->rHi = Q->rcol0 = Q->rrow0 = Q->rcr = Q->rcrr = Q->rcrl = Q->rcrq = NULL; Q->rvalid = 0;
}
static void qp_memo_pe_free(void *pe);
void qp_ipm_memo_free(void *p) { QpIpmMemo *Q = p; if (!Q) return; free(Q->dbl_rows); free(Q->par_rep); free(Q->par_lam); if (Q->M) schol_free(Q->M); if (Q->lm) qp_ldl_free(Q->lm); qp_memo_table_free(Q); if (Q->sne) qp_stagene_free(Q->sne); free(Q->wx); free(Q->wy); free(Q->wz);
    free(Q->eD); free(Q->eE); free(Q->eHx); free(Q->eAx);
    qp_memo_red_free(Q); qp_memo_pe_free(Q->pe);
    free(Q); }
/* (a key of the constraint matrix's pattern, its dense columns apart: FNV-1a over the sizes, the column starts, the row
 * indices and the dense flags) */
/* (27 November 2026) The model's keys: FNV-1a over the arrays' words in four independent chains (word t of an array into
 * chain t mod 4), joined at the end. One chain waits for its multiplication at every word: 0.9 ms over the 624,096 words of
 * the values and indices of an MPC QP's A and H (6,448 variables), a quarter of that in four. The keys are compared only
 * with keys of the same process */
#define QPH_P 1099511628211ull
static void qph_init(uint64_t *h) { for (int k = 0; k < 4; k++) h[k] = 1469598103934665603ull ^ (uint64_t)k; }
static void qph_i32(uint64_t *h, const int *a, size_t n) {
    uint64_t h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3]; size_t t = 0;
    for (; t + 4 <= n; t += 4) {
        h0 = (h0 ^ (uint32_t)a[t]) * QPH_P; h1 = (h1 ^ (uint32_t)a[t + 1]) * QPH_P;
        h2 = (h2 ^ (uint32_t)a[t + 2]) * QPH_P; h3 = (h3 ^ (uint32_t)a[t + 3]) * QPH_P;
    }
    for (; t < n; t++) h0 = (h0 ^ (uint32_t)a[t]) * QPH_P;
    h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3;
}
static void qph_f64(uint64_t *h, const double *a, size_t n) {
    uint64_t h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], b0, b1, b2, b3; size_t t = 0;
    for (; t + 4 <= n; t += 4) {
        memcpy(&b0, a + t, 8); memcpy(&b1, a + t + 1, 8); memcpy(&b2, a + t + 2, 8); memcpy(&b3, a + t + 3, 8);
        h0 = (h0 ^ b0) * QPH_P; h1 = (h1 ^ b1) * QPH_P; h2 = (h2 ^ b2) * QPH_P; h3 = (h3 ^ b3) * QPH_P;
    }
    for (; t < n; t++) { memcpy(&b0, a + t, 8); h0 = (h0 ^ b0) * QPH_P; }
    h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3;
}
static uint64_t qph_end(const uint64_t *h) { uint64_t g = 1469598103934665603ull; for (int k = 0; k < 4; k++) g = (g ^ h[k]) * QPH_P; return g ? g : 1; }
static uint64_t qp_pat_key(int m, int n, const int *Ap, const int *Ai, const char *isd) {
    uint64_t h[4]; qph_init(h);
    const int mn[2] = { m, n }; qph_i32(h, mn, 2);
    qph_i32(h, Ap, (size_t)n + 1); qph_i32(h, Ai, (size_t)Ap[n]);
    { uint64_t g = h[0]; for (int j = 0; j < n; j++) g = (g ^ (uint64_t)(unsigned char)isd[j]) * QPH_P; h[0] = g; }
    return qph_end(h);
}
void qp_ipm_memo_use(void *p) { static int on = -1; if (on < 0) { const char *e = qp_getenv("BRISK_QPMEMO"); on = !(e && atoi(e) == 0); } g_qp_memo = on ? p : NULL; }

/* (9 December 2026) A model's re-solve skips the presolve scans (doubleton equality rows, columns of cost zero between two
 * inequality rows, parallel rows) when its last solve's scans found nothing and what they read is unchanged: the matrices,
 * which rows are equalities, which costs are zero, which bounds are finite or fixed. Skipping the scans is always correct
 * (their reductions are optional); the key only says when they would find the same nothing. */
static uint64_t qp_scan_key(const QpProb *P) {
    uint64_t h[4]; qph_init(h);
    const int mn[3] = { P->m, P->n, P->nqc }; qph_i32(h, mn, 3);
    qph_i32(h, P->Ap, (size_t)P->n + 1); qph_i32(h, P->Ai, (size_t)P->Ap[P->n]); qph_f64(h, P->Ax, (size_t)P->Ap[P->n]);
    if (P->Hp) { qph_i32(h, P->Hp, (size_t)P->n + 1); qph_i32(h, P->Hi, (size_t)P->Hp[P->n]); qph_f64(h, P->Hx, (size_t)P->Hp[P->n]); }
    uint64_t g = h[0];
    for (int i = 0; i < P->m; i++) g = (g ^ (uint64_t)((P->rl[i] == P->ru[i]) | (!!isfinite(P->rl[i]) << 1) | (!!isfinite(P->ru[i]) << 2))) * QPH_P;
    for (int j = 0; j < P->n; j++) g = (g ^ (uint64_t)((P->c[j] == 0) | ((P->xl[j] == P->xu[j]) << 1) | (!!isfinite(P->xl[j]) << 2) | (!!isfinite(P->xu[j]) << 3))) * QPH_P;
    h[0] = g; return qph_end(h);
}
/* the decision for this solve: 1 skip the scans; *key: the key to record after the scans (0: no model) */
int qp_ipm_memo_scan_skip(const QpProb *P, uint64_t *key, int mode) {
    QpIpmMemo *Q = g_qp_memo; *key = 0;
    if (!Q || P->nqc) return 0;
    { const char *e = qp_getenv("BRISK_QPRESCAN"); if (e) mode = atoi(e); }
    if (mode == 2) return 0;
    *key = qp_scan_key(P);
    return mode == 0 ? Q->pkey != 0 : Q->pnone && Q->pkey == *key;
}
/* (9 December 2026) whether the model's memory (its kept reduction, its errors' structures: both depend on the matrices
 * alone) may serve the problem P about to be solved: P's matrices are those it was built for (or it holds none yet). A
 * re-solve whose presolve reduced the model's problem gets the same reduced matrices whenever the model's are unchanged,
 * so it keeps the memory as the model's own problem does. */
int qp_ipm_own_ok(const QpProb *P) {
    QpIpmMemo *Q = g_qp_memo;
    if (!Q || P->nqc) return 0;
    uint64_t h[4]; qph_init(h);
    const int mn[2] = { P->m, P->n }; qph_i32(h, mn, 2);
    qph_i32(h, P->Ap, (size_t)P->n + 1); qph_i32(h, P->Ai, (size_t)P->Ap[P->n]); qph_f64(h, P->Ax, (size_t)P->Ap[P->n]);
    if (P->Hp) { qph_i32(h, P->Hp, (size_t)P->n + 1); qph_i32(h, P->Hi, (size_t)P->Hp[P->n]); qph_f64(h, P->Hx, (size_t)P->Hp[P->n]); }
    const uint64_t k = qph_end(h);
    if (Q->okey && Q->okey != k) return 0;
    Q->okey = k; return 1;
}
void qp_ipm_memo_scan_done(uint64_t key, int none) { QpIpmMemo *Q = g_qp_memo; if (Q && key) { Q->pkey = key; Q->pnone = none; } }
static int qp_part_nt(void) {
    static int v = -1; if (v < 0) { const char *e = qp_getenv("BRISK_QPSOLVEPART"); v = e ? atoi(e) : 0; }
    if (!v) return 0;
#ifdef _OPENMP
    return omp_in_parallel() ? 0 : omp_get_max_threads();
#else
    return 1;
#endif
}
int    schol_set_amd(int mode);
void   schol_set_nd(int on);
void   schol_set_nd_budget(double factorizations);
double schol_flops(const SChol *S);
void qp_hmul(const QpProb *P, const double *x, double *y);

/* (23 October 2026, the SOCP developer) a debug switch read once: getenv scans the environment, and the refinement's switches
 * were read in every step (76 lookups a solve on a QP of 16 variables, 3 % of its instructions) */
static int env_on(const char *name, int *cache) { if (*cache < 0) *cache = getenv(name) != NULL; return *cache; }
static int g_refdbg = -1, g_nandbg = -1;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void *xm(size_t s) { void *p = malloc(s ? s : 1); if (!p) { fprintf(stderr, "brisk_qp: out of memory\n"); exit(2); } return p; }
static void *xz(size_t s) { void *p = calloc(1, s ? s : 1); if (!p) { fprintf(stderr, "brisk_qp: out of memory\n"); exit(2); } return p; }
static int fin(double v) { return fabs(v) < QP_INF; }
/* the largest |v_i| (a NaN entry is passed over, as fmax does). With AVX-512 eight entries a step: a maximum does not
 * depend on the order, so the result is the loop's. The vector norms and the steps to the boundary (maxstep below) were
 * 18 % of a banded QP's solve (contact projection, 8,192 variables: 292 norms and 256 step computations a solve). */
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(BRISK_QPSTAGE_NOSIMD)
#include <immintrin.h>
#define QP_VEC512 1
#elif defined(__AVX2__) && !defined(BRISK_QPSTAGE_NOSIMD)
#include <immintrin.h>
#define QP_VEC256 1      /* (28 November 2026) the direction's row and column loops four at a time (AVX2 hosts) */
#endif
static double nrmi(int n, const double *v) {
    double s = 0; int i = 0;
#ifdef QP_VEC512
    if (n >= 16) {
        __m512d vs = _mm512_setzero_pd();
        for (; i + 8 <= n; i += 8) vs = _mm512_max_pd(_mm512_abs_pd(_mm512_loadu_pd(v + i)), vs);
        s = _mm512_reduce_max_pd(vs);
    }
#endif
    for (; i < n; i++) s = fmax(s, fabs(v[i]));
    return s;
}

/* the reduced, scaled problem the iteration works on */
typedef struct {
    int n, m;                     /* columns (free and bounded, fixed removed), rows (with a finite bound) */
    int *Hp, *Hi; double *Hx;     /* lower triangle */
    int *Ap, *Ai; double *Ax;
    double *c;
    double *xl, *xu, *rl, *ru;
    char *hl, *hu;                /* finite lower / upper bound of each column */
    char *eq, *gl, *gu;           /* equality row; inequality row with a finite lower / upper bound */
    double *D, *E, cs, bs;        /* scaling: x = bs D x~, rows E, cost cs */
    int *col0, *row0;             /* the original index of each column / row */
    int ns, *srow, *scol; double *sa;   /* the singleton rows turned into bounds: row, its column, its entry */
    int ncs, *csrow, *cscol; double *csa;   /* the equality rows that fixed their column, in the order of the cascade (reduce) */
    double *xlp, *xup;            /* the columns' bounds after them (original columns) */
    int shared, fast;             /* shared: the pattern, the maps, the runs (and A's values when fast) belong to the model's memory; fast: taken from it by reduce_fast */
    int axkept;                   /* (27 November 2026) A's scaled values taken over by the model's memory (its eAx): not freed with R */
    int pA;                       /* the products with A' on the threads (a column's sum is its own: the same bits), from 200,000 entries */
    int nfixed;                   /* (14 November 2026) the columns extract() treats as fixed (their multipliers from the stationarity); -1: not counted */
    /* (14 November 2026) the runs of neighbouring rows in A's columns, for the products with A (red_runs): column j's runs
     * cr[j] .. cr[j+1]-1, each with its first row crr, its length crl and its first entry's place crq; NULL when A's entries
     * are scattered */
    int *cr, *crr, *crl, *crq;
    /* (28 November 2026) the column groups 4g .. 4g+3 (g < n/4): the runs of column 4g that are runs of the three others
     * (the same first row and length), cgu[4k .. 4k+3] for k = cg[g] .. cg[g+1]-1 (one run number a column); crs[t]: run t
     * is in one of them; crv: a value a run, cdv: a value a column (the products' scratch); NULL when no group shares a run */
    int *cg, *cgu; char *crs; double *crv, *cdv; int dA;   /* (dA: every column holds every row, A's values a dense array by columns; red_group_bufs) */
} Red;
/* (14 November 2026, the QP developer) The products with A over runs. Where a column's rows are neighbours (a dense block
 * of dynamics: 96 to 384 rows in a run on the benchmark's mass-spring plants), its part of A v and of A'y is a sum over
 * consecutive entries with no index array, done by the vector kernels of qpstage.c; the iteration makes 10 to 15 such
 * products, and on those plants they took more time than the factorization once that ran on dense blocks. The runs are
 * used when they average four entries or more; otherwise (red->cr NULL) every loop below is the one it was, the same bits. */
static int g_qp_runin = -1;      /* (BRISK_QPRUNIN, 0-4: runs of up to that many rows without the kernel's call; 4 by default) */
/* the runs of neighbouring rows in the columns of a matrix by columns (Ap, Ai): 1 with the four arrays made when the runs
 * average four entries or more (and the matrix has 64 entries or more), else 0 */
static int csc_runs(int n, const int *Ap, const int *Ai, int **cr, int **crr, int **crl, int **crq) {
    if (g_qp_runin < 0) { const char *e_ = qp_getenv("BRISK_QPRUNIN"); g_qp_runin = e_ ? atoi(e_) : 4; if (g_qp_runin > 4) g_qp_runin = 4; }
    long nr = 0;
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) nr += p == Ap[j] || Ai[p] != Ai[p - 1] + 1;
    if (Ap[n] < 64 || 4 * nr > (long)Ap[n]) return 0;
    int *c = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)), *r = brisk_try_malloc(sizeof(int) * ((size_t)nr + 1)), *l = brisk_try_malloc(sizeof(int) * ((size_t)nr + 1)), *q = brisk_try_malloc(sizeof(int) * ((size_t)nr + 1));
    if (!c || !r || !l || !q) { free(c); free(r); free(l); free(q); return 0; }
    int t = 0;
    for (int j = 0; j < n; j++) {
        c[j] = t;
        for (int p = Ap[j]; p < Ap[j + 1]; p++) {
            if (p == Ap[j] || Ai[p] != Ai[p - 1] + 1) { r[t] = Ai[p]; q[t] = p; l[t] = 1; t++; }
            else l[t - 1]++;
        }
    }
    c[n] = t;
    *cr = c; *crr = r; *crl = l; *crq = q;
    return 1;
}
static void red_runs(Red *R) { csc_runs(R->n, R->Ap, R->Ai, &R->cr, &R->crr, &R->crl, &R->crq); R->pA = R->cr && R->Ap[R->n] >= 200000; }
/* (27 November 2026) the reduced problem's row data permuted: row t is the former row perm[t] (qp_stagene_rows_in_order) */
static void red_rows_permute(Red *R, const int *perm) {
    const int m = R->m;
    double *td = xm(sizeof(double) * ((size_t)m + 1)); char *tc = xm((size_t)m + 1); int *ti = xm(sizeof(int) * ((size_t)m + 1));
    double *dv[3] = { R->rl, R->ru, R->E }; char *cv[3] = { R->eq, R->gl, R->gu };
    for (int k = 0; k < 3; k++) if (dv[k]) { memcpy(td, dv[k], sizeof(double) * (size_t)m); for (int t = 0; t < m; t++) dv[k][t] = td[perm[t]]; }
    for (int k = 0; k < 3; k++) if (cv[k]) { memcpy(tc, cv[k], (size_t)m); for (int t = 0; t < m; t++) cv[k][t] = tc[perm[t]]; }
    if (R->row0) { memcpy(ti, R->row0, sizeof(int) * (size_t)m); for (int t = 0; t < m; t++) R->row0[t] = ti[perm[t]]; }
    free(td); free(tc); free(ti);
}
/* (29 November 2026) a run of at most four rows done here, without the call to the vector kernel (its set-up and
 * reduction cost more than the entries): the same bits as qp_vaxpy and qp_vdot of the build (with AVX-512 a fused
 * multiply-add an entry, and the dot's lanes summed from zero in the reduction's order; otherwise the plain loops).
 * BRISK_QPRUNIN=k: runs of at most k rows here (0: every run by the kernel; tests) */
#if defined(__AVX512F__) && !defined(BRISK_QPSTAGE_NOSIMD)
#define QP_RUNFMA(a, c, t) fma((c), (t), (a))
#else
#define QP_RUNFMA(a, c, t) ((a) + (c) * (t))
#endif
static inline void run_axpy(int l, double *w, const double *c, double t) {
    if (l <= g_qp_runin) { for (int i = 0; i < l; i++) w[i] = QP_RUNFMA(w[i], c[i], t); }
    else qp_vaxpy(l, w, c, t);
}
static inline double run_dot(int l, const double *c, const double *y) {
    if (l > g_qp_runin) return qp_vdot(l, c, y);
    switch (l) {     /* (the products summed as the kernel's lanes are: with AVX-512 lanes i and i + 2 first, otherwise in order) */
    case 1: return c[0] * y[0] + 0.0;
    case 2: return (c[0] * y[0] + c[1] * y[1]) + 0.0;
#if defined(__AVX512F__) && !defined(BRISK_QPSTAGE_NOSIMD)
    case 3: return ((c[0] * y[0] + c[2] * y[2]) + c[1] * y[1]) + 0.0;
    default: return ((c[0] * y[0] + c[2] * y[2]) + (c[1] * y[1] + c[3] * y[3])) + 0.0;
#else
    case 3: return ((c[0] * y[0] + c[1] * y[1]) + c[2] * y[2]) + 0.0;
    default: return (((c[0] * y[0] + c[1] * y[1]) + c[2] * y[2]) + c[3] * y[3]) + 0.0;
#endif
    }
}
static inline double col_dot(const Red *R, int j, const double *y) {        /* the sum of a_ij y_i over column j's runs */
    double a = 0; for (int t = R->cr[j]; t < R->cr[j + 1]; t++) a += run_dot(R->crl[t], R->Ax + R->crq[t], y + R->crr[t]); return a;
}
static inline void col_axpy(const Red *R, int j, double t, double *w) {     /* w_i += t a_ij over column j's runs */
    for (int u = R->cr[j]; u < R->cr[j + 1]; u++) run_axpy(R->crl[u], w + R->crr[u], R->Ax + R->crq[u], t);
}
/* (28 November 2026) the runs shared by four neighbouring columns (the MPC QPs' dynamics: 73-92 % of A's entries), found
 * once from the runs (red_groups) and used by the products below: the vector read and written once for the four columns,
 * the same sums in the same order as column by column (a row of a shared run is in no other run of the four columns), so
 * the same bits. BRISK_QPGRP=0: column by column (a test) */
static int csc_groups(int n, const int *cr, const int *crr, const int *crl, int **cg_, int **cgu_, char **crs_) {
    const int ng = n / 4; *cg_ = NULL; *cgu_ = NULL; *crs_ = NULL;
    if (ng == 0) return 0;
    int *cg = xm(sizeof(int) * ((size_t)ng + 1)); char *crs = calloc((size_t)cr[n] + 1, 1);
    size_t cap = 64, k = 0; int *cgu = xm(sizeof(int) * 4 * cap);
    for (int g = 0; g < ng; g++) {
        cg[g] = (int)k; const int j = 4 * g; int v[3] = { cr[j + 1], cr[j + 2], cr[j + 3] };
        for (int u = cr[j]; u < cr[j + 1]; u++) {
            int ok = 1;
            for (int c = 0; c < 3 && ok; c++) { const int e = cr[j + 2 + c];
                while (v[c] < e && crr[v[c]] < crr[u]) v[c]++;
                ok = v[c] < e && crr[v[c]] == crr[u] && crl[v[c]] == crl[u]; }
            if (!ok) continue;
            if (k == cap) { cap *= 2; int *t = brisk_try_realloc(cgu, sizeof(int) * 4 * cap); if (!t) { free(cg); free(cgu); free(crs); return 0; } cgu = t; }
            cgu[4 * k] = u; for (int c = 0; c < 3; c++) cgu[4 * k + 1 + c] = v[c];
            for (int c = 0; c < 4; c++) crs[cgu[4 * k + c]] = 1;
            k++;
        }
    }
    cg[ng] = (int)k;
    if (k == 0) { free(cg); free(cgu); free(crs); return 0; }
    *cg_ = cg; *cgu_ = cgu; *crs_ = crs; return 1;
}
static int qp_grp(void) { static int v = -1; if (v < 0) { const char *e = qp_getenv("BRISK_QPGRP"); v = e ? atoi(e) : 1; } return v; }
static void red_groups(Red *R) { if (R->cr && qp_grp()) csc_groups(R->n, R->cr, R->crr, R->crl, &R->cg, &R->cgu, &R->crs); }

/* (29 November 2026) a dense A (every column one run of all m rows: PRIMALC1-8, HUESTIS, QPs): its values are the dense
 * m x n array by columns, and the products below call the four-column kernels on consecutive columns with no run's
 * indices, the same calls on the same entries as through the groups, so the same bits. BRISK_QPDENSEA=0: through the
 * groups (a test) */
static void red_group_bufs(Red *R) {
    free(R->crv); free(R->cdv); R->crv = R->cdv = NULL; R->dA = 0;
    if (R->cg) { R->crv = xm(sizeof(double) * ((size_t)R->cr[R->n] + 1)); R->cdv = xm(sizeof(double) * ((size_t)R->n + 1));
        static int da_ = -1; if (da_ < 0) { const char *e_ = qp_getenv("BRISK_QPDENSEA"); da_ = !(e_ && atoi(e_) == 0); }
        int d = da_ && R->m > 0 && (long)R->Ap[R->n] == (long)R->m * R->n;
        for (int j = 0; j < R->n && d; j++) d = R->cr[j + 1] - R->cr[j] == 1 && R->crr[R->cr[j]] == 0 && R->crl[R->cr[j]] == R->m;
        R->dA = d; }
}
/* w += t_j a_j over the columns in order, t_j = s_j v_j (v_j when s is NULL); skip[j]: column j left out */
static void red_axpy_cols(const Red *R, const double *v, const double *s, const char *skip, double *w) {
    const int n = R->n; int j = 0;
    if (R->cg) for (int g = 0; g < n / 4; g++, j += 4) {
        if (skip && (skip[j] | skip[j + 1] | skip[j + 2] | skip[j + 3])) {
            for (int c = 0; c < 4; c++) if (!skip[j + c]) col_axpy(R, j + c, s ? s[j + c] * v[j + c] : v[j + c], w);
            continue;
        }
        double t[4]; for (int c = 0; c < 4; c++) t[c] = s ? s[j + c] * v[j + c] : v[j + c];
        if (R->dA) { const double *a = R->Ax + (size_t)j * R->m; qp_vaxpy4(R->m, w, a, a + R->m, a + 2 * R->m, a + 3 * R->m, t[0], t[1], t[2], t[3]); continue; }
        for (int k = R->cg[g]; k < R->cg[g + 1]; k++) { const int *u = R->cgu + 4 * (size_t)k;
            qp_vaxpy4(R->crl[u[0]], w + R->crr[u[0]], R->Ax + R->crq[u[0]], R->Ax + R->crq[u[1]], R->Ax + R->crq[u[2]], R->Ax + R->crq[u[3]], t[0], t[1], t[2], t[3]); }
        for (int c = 0; c < 4; c++) for (int u = R->cr[j + c]; u < R->cr[j + c + 1]; u++)
            if (!R->crs[u]) run_axpy(R->crl[u], w + R->crr[u], R->Ax + R->crq[u], t[c]);
    }
    for (; j < n; j++) if (!skip || !skip[j]) col_axpy(R, j, s ? s[j] * v[j] : v[j], w);
}
/* d_j = the sum of a_ij y_i, every column (col_dot's bits): with groups into R->cdv, which it returns */
static const double *red_dot_cols(const Red *R, const double *y) {
    const int n = R->n, ng = n / 4; double *d = R->cdv, *rv = R->crv;
    if (R->dA) { const int m = R->m;      /* (each column's sum from zero, as through the groups) */
        for (int g = 0; g < ng; g++) { const int j = 4 * g; const double *a = R->Ax + (size_t)j * m; double e[4];
            qp_vdot4(m, a, a + m, a + 2 * m, a + 3 * m, y, e); for (int c = 0; c < 4; c++) d[j + c] = 0.0 + e[c]; }
        for (int j = 4 * ng; j < n; j++) d[j] = col_dot(R, j, y);
        return d; }
    QP_PAR_FOR(R->pA && !omp_in_parallel(), for (int g = 0; g < ng; g++) { const int j = 4 * g;
        for (int k = R->cg[g]; k < R->cg[g + 1]; k++) { const int *u = R->cgu + 4 * (size_t)k; double e[4];
            qp_vdot4(R->crl[u[0]], R->Ax + R->crq[u[0]], R->Ax + R->crq[u[1]], R->Ax + R->crq[u[2]], R->Ax + R->crq[u[3]], y + R->crr[u[0]], e);
            for (int c = 0; c < 4; c++) rv[u[c]] = e[c]; }
        for (int c = 0; c < 4; c++) { double a = 0;
            for (int u = R->cr[j + c]; u < R->cr[j + c + 1]; u++) a += R->crs[u] ? rv[u] : run_dot(R->crl[u], R->Ax + R->crq[u], y + R->crr[u]);
            d[j + c] = a; } })
    for (int j = 4 * ng; j < n; j++) d[j] = col_dot(R, j, y);
    return d;
}

void   schol_zero(SChol *S);
void   schol_add(SChol *S, size_t r, size_t c, double v);
void   schol_pivots(const SChol *S, double *d);
static _Thread_local int g_qp_ray = 0;           /* (reduce: 2) the empty column of an unbounded direction, 1-based, signed */
static _Thread_local int g_qp_ndep = 0;          /* dependent equality rows dropped by reduce */
static const double *g_qp_rowprio = NULL;   /* (the second solve) the rows' priorities for the choice of the dropped rows */
static _Thread_local char *g_qp_dead = NULL;              /* the original rows reduce dropped as dependent (when not NULL) */

/* (23 October 2026) the equality rows that are linear combinations of others: nr rows (rp, rj, rv by rows over ncol columns)
 * with right-hand sides b (since 28 November 2026 only when the elimination of deprows.c stops at its work cap; qp_dep_rows).
 * The method of the LP and SDP presolve (presolve.c, remove_dependent_rows, which the QP method's binary does not link): the Gram matrix G = A A' factored by AMD's order with the tiny-pivot rule (a pivot below tol of
 * its diagonal replaced by a huge one), its flagged rows each checked in the space of the data, not through G (which
 * squares the condition): lambda from G lambda = A a_i with the flagged rows' pivots huge (their lambda 0), v = a_i -
 * A' lambda, a dependence when |v| <= 1e-9 |a_i|, its right-hand side then b_i = lambda' b to 1e-8 of the scale; a flagged
 * row that fails is kept (left out of the span the others are checked against, which can hide a dependence but not create
 * one). Budgets: forming G 2e9 multiply-adds, its factor 2e10 flops, the checks 1e10; past one, nothing is dropped.
 * dead[i] = 1 for the rows dropped; returns their number, *ninc the inconsistent ones (then nothing is dropped). */
/* prio (NULL: none): a priority per row; a dependent row is swapped with the kept row of highest priority in its combination
 * (its coefficient nonzero, so the kept rows span the same space) when that row's priority is higher, and the swapped-out
 * row is dropped instead; a row whose combination uses a row already swapped out keeps its place */
/* (28 November 2026, the QP developer; BRISK_QPINCDROP=0: as before, nothing dropped) an inconsistent dependent row is kept
 * and the consistent ones are dropped all the same: a consistent dependent row is a combination of the kept rows with the
 * same combination of right-hand sides, so dropping it changes no point's feasibility, and the inconsistent row stays for
 * the interior-point method's certificate test, whose Farkas multipliers, 0 on the dropped rows, remain a certificate for
 * the problem as given. Before, one inconsistent row kept every dependent row (QPDEGINF_GRID_40000, QP: 16,023 dependent
 * rows kept for one inconsistent one, the factor 8.6e6 entries instead of ...) */
static int qp_incdrop(void) { static int v = -1; if (v < 0) { const char *e = qp_getenv("BRISK_QPINCDROP"); v = e ? atoi(e) : 1; } return v; }
/* (29 November 2026, the QP developer; BRISK_QPGRAMSHARE=0: off) the Gram matrix of the equality rows' core, factored by
 * the dependent-row check when that check finds nothing (no row flagged, dropped or inconsistent), handed to the test of
 * the implied inequality rows (qp_null_probe), which factored the same matrix again: on the same core (the same peeling of
 * the same scaled rows) the probe's normalized Gram matrix is this one with its rows and columns scaled, so the same
 * order, the same solutions up to rounding, and nothing to factor. req: set by reduce when the probe will run; S, nk, kr
 * (the core's rows among the check's rows, in order): filled by the check; taken (and freed) by the probe or by reduce. */
typedef struct { int req; SChol *S; int nk; int *kr; } QpGramShare;
static _Thread_local QpGramShare g_qp_gram = { 0, NULL, 0, NULL };
static void qp_gram_drop(void) { if (g_qp_gram.S) schol_free(g_qp_gram.S); free(g_qp_gram.kr); g_qp_gram.S = NULL; g_qp_gram.kr = NULL; g_qp_gram.nk = 0; }
static int qp_dep_rows_core(int nr, int ncol, const int *rp, const int *rj, const double *rv, const double *b, double tol, char *dead, int *ninc, const double *prio) {
    *ninc = 0; for (int i = 0; i < nr; i++) dead[i] = 0;
    if (nr < 2) return 0;
    const int dbg_ = qp_getenv("BRISK_QPDEPDBG") != NULL; const double td0_ = dbg_ ? now() : 0; double td1_ = 0, td2_ = 0, td3_ = 0;
    int *cp = xz(sizeof(int) * (ncol + 2));
    for (int p = 0; p < rp[nr]; p++) cp[rj[p] + 1]++;
    double work = 0; for (int j = 0; j < ncol; j++) work += (double)cp[j + 1] * cp[j + 1];
    /* (23 October 2026) the rows' Gram matrix G = A A' costs its pattern's pairs (the sum of the columns' squared lengths) to
     * build and an analysis and factorization on top: the check is made only while G is not much denser than A itself. With
     * the bound 2e9 alone, HUBER_200 (QP; 200 dense columns over its 20,000 equality rows) built a dense 20,000 x 20,000
     * pattern, 33 s and several GB before the flop cap below refused its factorization (without a memory cap the machine
     * restarted). Dense columns make G dense; the interior-point method keeps such rows (its regularization) */
    if (work > 2e9 || work > 50.0 * (double)rp[nr] + 1e6) { if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: the Gram matrix's pattern %.3g pairs against %d entries: not formed]\n", work, rp[nr]); free(cp); return 0; }
    for (int j = 0; j < ncol; j++) cp[j + 1] += cp[j];
    int *ci = xm(sizeof(int) * ((size_t)rp[nr] + 1)), *f = xm(sizeof(int) * (ncol + 1)); double *cv = xm(sizeof(double) * ((size_t)rp[nr] + 1));
    memcpy(f, cp, sizeof(int) * ncol);
    for (int i = 0; i < nr; i++) for (int p = rp[i]; p < rp[i + 1]; p++) { const int t = f[rj[p]]++; ci[t] = i; cv[t] = rv[p]; }
    free(f);
    /* G's pattern (rows sharing a column) */
    int *mk = xm(sizeof(int) * (nr + 1)), *deg = xz(sizeof(int) * (nr + 1)); for (int i = 0; i < nr; i++) mk[i] = -1;
    long tot = 0;
    for (int i = 0; i < nr; i++) { mk[i] = i; for (int p = rp[i]; p < rp[i + 1]; p++) for (int q = cp[rj[p]]; q < cp[rj[p] + 1]; q++) { const int k = ci[q]; if (mk[k] != i) { mk[k] = i; deg[i]++; } } tot += deg[i]; }
    int **nbr = xm(sizeof(int *) * (nr + 1)), *pool = xm(sizeof(int) * ((size_t)tot + 1));
    { long o = 0; for (int i = 0; i < nr; i++) { nbr[i] = pool + o; o += deg[i]; deg[i] = 0; mk[i] = -1; } }
    for (int i = 0; i < nr; i++) { mk[i] = i; for (int p = rp[i]; p < rp[i + 1]; p++) for (int q = cp[rj[p]]; q < cp[rj[p] + 1]; q++) { const int k = ci[q]; if (mk[k] != i) { mk[k] = i; nbr[i][deg[i]++] = k; } } }
    if (dbg_) td1_ = now();
    const int oamd = schol_set_amd(2);
    /* (24 October 2026, the SOCP developer) the fill cap from the flop bound below: a factor of N entries over nr columns
     * costs at least N^2 / nr flops (Cauchy-Schwarz on its column counts), so one within 2e10 flops has at most
     * sqrt(2e10 nr) entries. The cap 2^31 let the analysis allocate a factor it was to refuse: QFLOW_100000 (QP; a
     * network flow on a random graph, A A' its Laplacian) stopped with "out of memory" in the analysis */
    SChol *S = schol_analyze_adj(nr, deg, nbr, (size_t)(sqrt(2e10 * (double)nr) + nr));
    schol_set_amd(oamd);
    if (dbg_) td2_ = now();
    int removed = 0;
    double *acc = NULL, *d0 = NULL, *piv = NULL, *g = NULL, *u = NULL, *wk = NULL; char *flag = NULL;
    if (!S || schol_flops(S) > 2e10) { if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: the Gram matrix's factor %s (%.3g flops)]\n", S ? "beyond 2e10 flops" : "not analysed", S ? schol_flops(S) : 0.0); goto out; }
    schol_zero(S);
    acc = xz(sizeof(double) * (nr + 1)); d0 = xm(sizeof(double) * (nr + 1));
    for (int i = 0; i < nr; i++) {
        for (int p = rp[i]; p < rp[i + 1]; p++) for (int q = cp[rj[p]]; q < cp[rj[p] + 1]; q++) acc[ci[q]] += rv[p] * cv[q];
        d0[i] = acc[i]; schol_add(S, (size_t)i, (size_t)i, acc[i]); acc[i] = 0;
        for (int c = 0; c < deg[i]; c++) { const int k = nbr[i][c]; if (k > i) schol_add(S, (size_t)k, (size_t)i, acc[k]); acc[k] = 0; }
    }
    schol_set_tinypiv(S, tol);
    if (schol_factor(S, 0.0)) goto out;
    if (dbg_) td3_ = now();
    piv = xm(sizeof(double) * (nr + 1)); schol_pivots(S, piv);
    flag = xz(nr + 1); int nf = 0;
    for (int i = 0; i < nr; i++) if (piv[i] >= 1e100 || !(d0[i] > 0)) { flag[i] = 1; nf++; }
    static double chk = -1; if (chk < 0) chk = qp_getenv("BRISK_QPDEPCHK") ? atof(qp_getenv("BRISK_QPDEPCHK")) : 1e10;   /* a test: the checks' budget */
    if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: %d flagged, nnz(L) %.3g, the checks' estimate %.3g]\n", nf, (double)schol_nnz(S), (double)nf * 2.0 * (2.0 * rp[nr] + ncol + 2.0 * (double)schol_nnz(S)));
    if (qp_getenv("BRISK_QPDEPDBG") && prio) { double pm_ = -INFINITY; int c_ = 0; for (int i = 0; i < nr; i++) if (!flag[i] && prio[i] > pm_) pm_ = prio[i];
        for (int i = 0; i < nr; i++) if (flag[i] && prio[i] >= pm_) c_++; fprintf(stderr, "[dependent rows: %d of the %d flagged have a priority at least the unflagged rows' largest (%.3g)]\n", c_, nf, pm_); }
    const double per = 2.0 * (2.0 * rp[nr] + ncol + 2.0 * (double)schol_nnz(S));      /* (one check: two solves and the products) */
    static int grp = -1; if (grp < 0) { const char *e = qp_getenv("BRISK_QPDEPGRP"); grp = e ? atoi(e) : 1; }
    if (nf == 0 && g_qp_gram.req == 1 && *ninc == 0) { qp_gram_drop(); g_qp_gram.S = S; S = NULL; g_qp_gram.nk = nr; g_qp_gram.req = 2; }
    if (nf == 0 || ((double)nf * per > chk && !(grp && 2.0 * per <= chk))) goto out;
    double bsc = 0; for (int i = 0; i < nr; i++) if (d0[i] > 0) bsc = fmax(bsc, fabs(b[i]) / sqrt(d0[i]));
    const double ctol = 1e-8 * (bsc > 0 ? bsc : 1.0);
    g = xm(sizeof(double) * (nr + 1)); u = xm(sizeof(double) * (ncol + 1)); wk = xm(sizeof(double) * (2 * (size_t)nr + 2));
    if ((double)nf * per > chk) {
        /* (23 October 2026, the SOCP developer; BRISK_QPDEPGRP=0: off) the checks of the flagged rows one by one exceed the
         * budget (QPLIB_8785, QP: 2,328 flagged against a factor of 5.8e6 entries, 5.4e10 flops against 1e10, so nothing was
         * dropped): they are checked as groups. A group G passes when one combination a_w = sum_G w_i a_i with fixed
         * weights w_i in [1, 2) lies in the span of the unflagged rows (v = a_w - A'lambda, lambda from the Gram factor as for
         * one row, |v| <= 1e-9 |a_w|) with a consistent right-hand side (|b_w - lambda'b| within the tolerance of a_w's
         * size); a group whose rows are not all dependent and consistent fails for all but measure-zero weights. A group
         * that fails is halved; a single row that fails is kept (dependent but inconsistent: counted, nothing dropped, as
         * one by one). Its rows dropped as flagged, without the swaps by priority (each needs the row's own combination).
         * The checks within the same budget */
        int *stk = xm(sizeof(int) * (2 * (size_t)nf + 64)), *lst = xm(sizeof(int) * ((size_t)nf + 1)), nl = 0;
        for (int i = 0; i < nr; i++) if (flag[i]) { if (!(d0[i] > 0)) { if (b[i] == 0) dead[i] = 1; else (*ninc)++; } else lst[nl++] = i; }
        int sp = 0; stk[sp++] = 0; stk[sp++] = nl;            /* (ranges [lo, hi) of lst) */
        double spent = 0; int ndg = 0, nbadg = 0, ntest = 0;
        while (sp > 0) {
            const int hi = stk[--sp], lo = stk[--sp];
            if (hi <= lo) continue;
            if (spent + per > chk) break;                        /* (the rest kept) */
            spent += per; ntest++;
            for (int j = 0; j < ncol; j++) u[j] = 0;
            double bw = 0, aw2 = 0;
            for (int t = lo; t < hi; t++) {
                const int i = lst[t]; const double w = 1.0 + (double)(((unsigned)i * 2654435761u) % 1000u) / 1000.0;
                for (int p = rp[i]; p < rp[i + 1]; p++) u[rj[p]] += w * rv[p];
                bw += w * b[i]; aw2 += w * w * d0[i];
            }
            double *aw = xm(sizeof(double) * (ncol + 1)); memcpy(aw, u, sizeof(double) * ncol);
            double *lam = acc; for (int k = 0; k < nr; k++) lam[k] = 0;
            double sn = 0, an = 0; for (int j = 0; j < ncol; j++) an += aw[j] * aw[j]; an = sqrt(an);
            for (int pass = 0; pass < 2; pass++) {
                for (int k = 0; k < nr; k++) { double t2 = 0; if (!flag[k]) for (int p = rp[k]; p < rp[k + 1]; p++) t2 += rv[p] * u[rj[p]]; g[k] = t2; }
                schol_solve(S, g, wk);
                for (int k = 0; k < nr; k++) if (!flag[k]) lam[k] += g[k];
                memcpy(u, aw, sizeof(double) * ncol);
                for (int k = 0; k < nr; k++) if (!flag[k] && lam[k] != 0) for (int p = rp[k]; p < rp[k + 1]; p++) u[rj[p]] -= lam[k] * rv[p];
                double vv = 0; for (int j = 0; j < ncol; j++) vv += u[j] * u[j];
                sn = sqrt(vv) / fmax(an, 1e-300);
                if (sn <= 1e-12) break;
            }
            free(aw);
            const int dep = sn <= 1e-9;
            double r = bw; for (int k = 0; k < nr; k++) if (!flag[k]) r -= lam[k] * b[k];
            const int cons = fabs(r) <= ctol * sqrt(aw2);
            if (dep && cons) { for (int t = lo; t < hi; t++) dead[lst[t]] = 1; ndg += hi - lo; continue; }
            if (hi - lo == 1) { if (dep) nbadg++; continue; }
            const int mid = lo + (hi - lo) / 2;
            stk[sp++] = lo; stk[sp++] = mid; stk[sp++] = mid; stk[sp++] = hi;
        }
        if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows by groups: %d of %d flagged dropped, %d inconsistent, %d tests (%.3g of the budget's %.3g flops)]\n", ndg, nf, nbadg, ntest, spent, chk);
        free(stk); free(lst);
        if (qp_incdrop()) *ninc += nbadg;
        else if (nbadg > 0 || *ninc > 0) { *ninc += nbadg; for (int i = 0; i < nr; i++) dead[i] = 0; removed = 0; goto out; }
        removed = 0; for (int i = 0; i < nr; i++) removed += dead[i];
        goto out;
    }
    int nd = 0, nbad = 0, nxq = 0; double *xq = NULL, xb[64];      /* (the kept flagged rows' parts orthogonal to the unflagged rows, below) */
    /* (23 October 2026, the default; BRISK_QPDEPBATCH=0: one by one) the first pass's solves of the flagged rows together,
     * by chunks of right-hand sides (schol_solve_many, as the SDP presolve verifies its flagged rows): the solves are
     * independent of the decisions (the factor and the unflagged rows are fixed), and one solve per check was 0.33 s of
     * STCQP1's 0.41 s (QP: 1,113 flagged rows against a factor of 2.4e5 entries; now 0.25 s). On the 299 QPs the same
     * iterations and objectives everywhere */
    static int dbat = -1; if (dbat < 0) { const char *e = qp_getenv("BRISK_QPDEPBATCH"); dbat = e ? atoi(e) : 1; }
    int *dfl = NULL, ndfl = 0, dch = 0, dc0 = 0, dc1 = 0, dpos = 0; double *dGB = NULL, *dwk = NULL, *dub = NULL;
    if (dbat) {
        dfl = xm(sizeof(int) * ((size_t)nf + 1));
        for (int i = 0; i < nr; i++) if (flag[i] && d0[i] > 0) dfl[ndfl++] = i;
        /* (28 November 2026, the QP developer; BRISK_QPDEPCH=-1: 2^22 numbers, at most 256 columns, as before; n > 0: n
         * columns) the chunk's right-hand sides about 1 MB (2^17 numbers), a power of two from 16 to 256 columns: the
         * solves of a very sparse Gram factor go through the right-hand sides once a supernode, and a block beyond the
         * caches made them wait on memory (QPDEG_GRID_40000, QP: 2,690 checks against a factor of 1.8e5 entries over
         * 16,000 rows, 1.89 s with 256 columns of 128 KB each, 1.23 s with 16), and a width that is not a power of two left
         * the solve's loops over the right-hand sides a remainder (STCQP1, QP: 1,561 rows, 83 columns 144 ms, 64 columns 128) */
        static int dcx = -2; if (dcx == -2) { const char *e = qp_getenv("BRISK_QPDEPCH"); dcx = e ? atoi(e) : 0; }
        if (dcx < 0) { dch = (int)((1u << 22) / ((unsigned)nr + 1)); if (dch < 1) dch = 1; if (dch > 256) dch = 256; }
        else if (dcx > 0) dch = dcx;
        else { const int c_ = (int)((1u << 17) / ((unsigned)nr + 1)); dch = 16; while (2 * dch <= c_ && dch < 256) dch *= 2; }
        if (dch > ndfl) dch = ndfl > 0 ? ndfl : 1;
        dGB = xm(sizeof(double) * (size_t)nr * dch); dwk = xm(sizeof(double) * ((size_t)nr * dch + nr + 1)); dub = xz(sizeof(double) * ((size_t)ncol + 1));
    }
    int nsw = 0, swcap = 0, *sw_out = NULL, *sw_in = NULL, *sw_i = NULL; long *sw_p = NULL, swvcap = 0; double *sw_piv = NULL, *sw_v = NULL;   /* (the swaps by priority) */
    for (int i = 0; i < nr; i++) if (flag[i]) {
        if (!(d0[i] > 0)) { if (b[i] == 0) { dead[i] = 1; nd++; } else nbad++; continue; }      /* an empty row: consistent only with b_i = 0 */
        /* lambda: G lambda = A_K a_i, one refinement (G dl = A_K v) */
        for (int j = 0; j < ncol; j++) u[j] = 0;
        for (int p = rp[i]; p < rp[i + 1]; p++) u[rj[p]] = rv[p];
        double *lam = acc; for (int k = 0; k < nr; k++) lam[k] = 0;
        double sn = 0;
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 0 && dbat) {
                if (dpos >= dc1) {                       /* the next chunk: A_K a_i for its rows, then their solves together */
                    dc0 = dpos; dc1 = dc0 + dch < ndfl ? dc0 + dch : ndfl;
                    for (int t = dc0; t < dc1; t++) {
                        const int ii = dfl[t]; double *gc = dGB + (size_t)(t - dc0) * nr;
                        for (int p = rp[ii]; p < rp[ii + 1]; p++) dub[rj[p]] = rv[p];
                        for (int k = 0; k < nr; k++) { double t2 = 0; if (!flag[k]) for (int p = rp[k]; p < rp[k + 1]; p++) t2 += rv[p] * dub[rj[p]]; gc[k] = t2; }
                        for (int p = rp[ii]; p < rp[ii + 1]; p++) dub[rj[p]] = 0;
                    }
                    schol_solve_many(S, dGB, dc1 - dc0, dwk);
                }
                memcpy(g, dGB + (size_t)(dpos - dc0) * nr, sizeof(double) * nr);
            } else {
                for (int k = 0; k < nr; k++) { double t = 0; if (!flag[k]) for (int p = rp[k]; p < rp[k + 1]; p++) t += rv[p] * u[rj[p]]; g[k] = t; }
                schol_solve(S, g, wk);
            }
            for (int k = 0; k < nr; k++) if (!flag[k]) lam[k] += g[k];
            for (int j = 0; j < ncol; j++) u[j] = 0;
            for (int p = rp[i]; p < rp[i + 1]; p++) u[rj[p]] = rv[p];
            for (int k = 0; k < nr; k++) if (!flag[k] && lam[k] != 0) for (int p = rp[k]; p < rp[k + 1]; p++) u[rj[p]] -= lam[k] * rv[p];
            double vv = 0; for (int j = 0; j < ncol; j++) vv += u[j] * u[j];
            sn = sqrt(vv / d0[i]);
            if (sn <= 1e-12) break;
        }
        dpos++;
        if (sn > 1e-9) {
            /* (15 November 2026, the QP developer; ISSUES 897; BRISK_QPDEPSPAN=0: off) A flagged row that is independent of
             * the unflagged rows is kept, but it was also left out of the span the later flagged rows are checked
             * against, which hid the dependences that use it (QPSCALE_GRID_40000, QP: 137 rows flagged, 6 of them kept,
             * and 2 dependent rows behind them). Its part v orthogonal to the unflagged rows is kept, normalized and
             * orthogonal to the earlier such parts, with the same combination of the right-hand side; a later flagged
             * row whose own part lies in their span is dependent on the kept rows, consistent when the right-hand
             * sides agree. At most 64 such parts (ncol numbers each); such a row is dropped itself, without the swap by
             * priority, whose combination is over the unflagged rows. */
            if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: flagged row %d not in the unflagged rows' span: its part orthogonal to them %.3g of its norm]\n", i, sn);
            static int xon = -1; if (xon < 0) { const char *e_ = qp_getenv("BRISK_QPDEPSPAN"); xon = !(e_ && atoi(e_) == 0); }
            if (!xon) continue;
            double rb = b[i]; for (int k = 0; k < nr; k++) if (!flag[k]) rb -= lam[k] * b[k];
            for (int t = 0; t < nxq; t++) { const double *q = xq + (size_t)t * ncol; double c_ = 0; for (int j = 0; j < ncol; j++) c_ += q[j] * u[j];
                for (int j = 0; j < ncol; j++) u[j] -= c_ * q[j]; rb -= c_ * xb[t]; }
            double vv = 0; for (int j = 0; j < ncol; j++) vv += u[j] * u[j];
            if (nxq > 0 && sqrt(vv / d0[i]) <= 1e-9) { if (fabs(rb) / sqrt(d0[i]) > ctol) nbad++; else { dead[i] = 1; nd++; } continue; }
            if (nxq < 64 && vv > 0) {
                if (!xq) xq = brisk_try_malloc(sizeof(double) * 64 * (size_t)ncol);
                if (xq) { const double is = 1.0 / sqrt(vv); double *q = xq + (size_t)nxq * ncol; for (int j = 0; j < ncol; j++) q[j] = u[j] * is; xb[nxq++] = rb * is; }
            }
            continue;
        }
        double r = b[i]; for (int k = 0; k < nr; k++) if (!flag[k]) r -= lam[k] * b[k];
        if (fabs(r) / sqrt(d0[i]) > ctol) { nbad++; continue; }
        int drop = i;
        if (prio) {
            /* the combination in the current kept rows: each earlier swap (kout replaced by d0, a_kout = (a_d0 - sum_k mu_k
             * a_k) / mu_kout, mu its own combination at its time) substituted, in their order */
            for (int t = 0; t < nsw; t++) {
                const int ko = sw_out[t]; const double lk = lam[ko];
                if (lk == 0) continue;
                const double c = lk / sw_piv[t];
                lam[ko] = 0; lam[sw_in[t]] += c;
                for (long e = sw_p[t]; e < sw_p[t + 1]; e++) if (sw_i[e] != ko) lam[sw_i[e]] -= c * sw_v[e];
            }
            double lmax = 0; for (int k = 0; k < nr; k++) lmax = fmax(lmax, fabs(lam[k]));
            int kb = -1;
            for (int k = 0; k < nr; k++) if (k != i && !dead[k] && fabs(lam[k]) > 1e-8 * lmax && (kb < 0 || prio[k] > prio[kb])) kb = k;
            if (kb >= 0 && prio[kb] > prio[i]) {
                drop = kb;
                /* the swap kept: a_kb = (a_i - sum_{k != kb} lam_k a_k) / lam_kb */
                long cnt = 0; for (int k = 0; k < nr; k++) if (lam[k] != 0 && fabs(lam[k]) > 1e-14 * lmax) cnt++;
                if (nsw == swcap) { swcap = swcap ? 2 * swcap : 64; sw_out = realloc(sw_out, sizeof(int) * swcap); sw_in = realloc(sw_in, sizeof(int) * swcap); sw_piv = realloc(sw_piv, sizeof(double) * swcap); sw_p = realloc(sw_p, sizeof(long) * (swcap + 1)); if (nsw == 0) sw_p[0] = 0; }
                if (sw_p[nsw] + cnt > swvcap) { while (sw_p[nsw] + cnt > swvcap) swvcap = swvcap ? 2 * swvcap : 4096; sw_i = realloc(sw_i, sizeof(int) * swvcap); sw_v = realloc(sw_v, sizeof(double) * swvcap); }
                long e = sw_p[nsw];
                for (int k = 0; k < nr; k++) if (lam[k] != 0 && fabs(lam[k]) > 1e-14 * lmax) { sw_i[e] = k; sw_v[e] = lam[k]; e++; }
                sw_out[nsw] = kb; sw_in[nsw] = i; sw_piv[nsw] = lam[kb]; sw_p[nsw + 1] = e; nsw++;
            }
            if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent row %d (priority %.2e): %s %d (priority %.2e)]\n", i, prio[i], drop != i ? "dropped instead" : "kept dropped, the best kept", kb, kb >= 0 ? prio[kb] : 0);
        }
        dead[drop] = 1; nd++;
    }
    if (nbad > 0 && qp_incdrop()) *ninc += nbad;
    else if (nbad > 0) { *ninc = nbad; for (int i = 0; i < nr; i++) dead[i] = 0; nd = 0; }
    if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: %d flagged, %d dropped, %d kept as independent of the unflagged rows, %d inconsistent]\n", nf, nd, nxq, nbad);
    free(sw_out); free(sw_in); free(sw_piv); free(sw_p); free(sw_i); free(sw_v); free(dfl); free(dGB); free(dwk); free(dub); free(xq);
    removed = nd;
out:
    if (dbg_) fprintf(stderr, "[dependent rows, the times: the Gram matrix's pattern %.4f s, its analysis %.4f s (%.3g flops), its values and factorization %.4f s, the checks %.4f s]\n",
                      td1_ - td0_, td2_ > 0 ? td2_ - td1_ : 0.0, S ? schol_flops(S) : 0.0, td3_ > 0 ? td3_ - td2_ : 0.0, td3_ > 0 ? now() - td3_ : 0.0);
    if (S) schol_free(S);
    free(cp); free(ci); free(cv); free(mk); free(deg); free(nbr); free(pool); free(acc); free(d0); free(piv); free(flag); free(g); free(u); free(wk);
    return removed;
}
/* (23 October 2026, the SOCP developer) the rows that cannot take part in a dependence set aside first, as in the SDP
 * presolve (IMPLEMENTATION 5.14): a row with an entry in a column that no other remaining row has is independent of the
 * rest (its coefficient in a vanishing combination is 0 there); it is set aside, which can leave another row alone in a
 * column, and so on, in O(nnz). Only the rest (the core) goes to the Gram matrix of qp_dep_rows_core, whose guards on
 * its density and cost then see the core alone. QPLIB_8602 (QP): 44,514 equality rows on 26,142 columns, at least 18,372
 * dependent, none found: the Gram matrix of all the rows was refused as too dense. */
static int qp_dep_rows_ns(int nr, int ncol, const int *rp, const int *rj, const double *rv, const double *b, double tol, char *dead, int *ninc, const double *prio) {
    *ninc = 0; for (int i = 0; i < nr; i++) dead[i] = 0;
    if (nr < 2) return 0;
    /* (28 November 2026, the QP developer; BRISK_QPDEPELIM=0: the Gram matrix's method below at once, as before) the
     * search of the LP presolve first (deprows.c: sparse Gaussian elimination, the rows in increasing priority, a work cap
     * of a few times the entries), and the Gram matrix's method only when that search stops at its cap (the transportation
     * problems' rows fill: QOT_200, QP). The Gram matrix's checks cost a solve with the factor of A A' for every flagged row
     * and grow with the rows dropped: STCQP1 (QP) 1,113 rows in 0.18 s of its 0.22 s solve, QPDEG_GRID_40000 (QP) 16,024 rows
     * in 7.4 s; the elimination finds the same rows in 1 ms and 0.06 s */
    static int elim = -1; if (elim < 0) { const char *e_ = qp_getenv("BRISK_QPDEPELIM"); elim = !(e_ && atoi(e_) == 0); }
    if (elim) {
        long *ep = xm(sizeof(long) * ((size_t)nr + 1)); for (int i = 0; i <= nr; i++) ep[i] = rp[i];
        int capped = 0, ni = 0; const int nd = dep_rows_elim(nr, ncol, ep, rj, rv, b, prio, dead, NULL, &capped, &ni); free(ep);
        if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows by elimination: %d of %d rows, %d inconsistent%s]\n", nd, nr, ni, capped ? ", stopped at the work cap" : "");
        if (!capped) {
            if (ni > 0 && !qp_incdrop()) { for (int i = 0; i < nr; i++) dead[i] = 0; *ninc = ni; return 0; }
            *ninc = ni; return nd;
        }
        for (int i = 0; i < nr; i++) dead[i] = 0;
    }
    static int peel = -1; if (peel < 0) { const char *e_ = qp_getenv("BRISK_QPDEPPEEL"); peel = !(e_ && atoi(e_) == 0); }
    if (!peel) return qp_dep_rows_core(nr, ncol, rp, rj, rv, b, tol, dead, ninc, prio);
    int *cc = xz(sizeof(int) * (ncol + 1)), *cp = xz(sizeof(int) * (ncol + 2));
    for (int p = 0; p < rp[nr]; p++) if (rv[p] != 0) { cc[rj[p]]++; cp[rj[p] + 1]++; }
    for (int j = 0; j < ncol; j++) cp[j + 1] += cp[j];
    int *ci = xm(sizeof(int) * ((size_t)cp[ncol] + 1)), *f = xm(sizeof(int) * (ncol + 1));
    memcpy(f, cp, sizeof(int) * ncol);
    for (int i = 0; i < nr; i++) for (int p = rp[i]; p < rp[i + 1]; p++) if (rv[p] != 0) ci[f[rj[p]]++] = i;
    free(f);
    char *aside = xz(nr + 1); int *stk = xm(sizeof(int) * (ncol + 1)), ns = 0, nas = 0;
    for (int j = 0; j < ncol; j++) if (cc[j] == 1) stk[ns++] = j;
    while (ns > 0) {
        const int j = stk[--ns];
        if (cc[j] != 1) continue;
        int i = -1; for (int q = cp[j]; q < cp[j + 1]; q++) if (!aside[ci[q]]) { i = ci[q]; break; }
        if (i < 0) continue;
        aside[i] = 1; nas++;
        for (int p = rp[i]; p < rp[i + 1]; p++) if (rv[p] != 0) { const int c = rj[p]; if (--cc[c] == 1) stk[ns++] = c; }
    }
    free(stk); free(cc); free(cp); free(ci);
    /* (23 October 2026, later) rows of the core that are multiples of another (a_i = alpha a_k: the same pattern, the
     * values over the first one equal to 1e-14 relative) found by a hash and dropped when b_i = alpha b_k to 1e-12 of
     * their size (the one of the larger activity bound when priorities are given, the later one otherwise); an
     * inconsistent pair keeps every row (the interior-point method reports the infeasibility). QPLIB_8602 (QP): 5,621
     * such rows, QPLIB_8785: 1,315 */
    int ndup = 0;
    {   static int dup = -1; if (dup < 0) { const char *e_ = qp_getenv("BRISK_QPDEPDUP"); dup = !(e_ && atoi(e_) == 0); }
        if (dup) {
            /* (23 October 2026, the night) the table sized by the rows, a power of two at least twice their number: a fixed
             * 2^20 entries were set to -1 on every solve, 11 % of a small QP's (QUADCMPC1: 384 equality rows). Rows equal
             * up to scale have the same hash and so the same bucket at any size, in the same order: the same matches */
            int hsz = 64; while (hsz < 2 * nr && hsz < (1 << 20)) hsz <<= 1;
            int *head = xm(sizeof(int) * hsz), *next = xm(sizeof(int) * (nr + 1));
            for (int h = 0; h < hsz; h++) head[h] = -1;
            const int incd_ = qp_incdrop();
            for (int i = 0; i < nr && (incd_ || !*ninc); i++) {
                if (aside[i] || rp[i + 1] == rp[i] || rv[rp[i]] == 0) continue;
                const double v0 = rv[rp[i]];
                unsigned long long hh = 1469598103934665603ULL ^ (unsigned)(rp[i + 1] - rp[i]);
                for (int p = rp[i]; p < rp[i + 1]; p++) {
                    double q = rv[p] / v0; long long iq = llround(q * 1e8);
                    hh = (hh ^ (unsigned long long)rj[p]) * 1099511628211ULL; hh = (hh ^ (unsigned long long)iq) * 1099511628211ULL;
                }
                const int hb = (int)(hh & (unsigned long long)(hsz - 1));
                int match = -1;
                for (int k = head[hb]; k >= 0; k = next[k]) {
                    if (rp[k + 1] - rp[k] != rp[i + 1] - rp[i]) continue;
                    const double w0 = rv[rp[k]]; int same = 1;
                    for (int t = 0; t < rp[i + 1] - rp[i] && same; t++) {
                        const int pi = rp[i] + t, pk = rp[k] + t;
                        if (rj[pi] != rj[pk] || fabs(rv[pi] / v0 - rv[pk] / w0) > 1e-14 * (fabs(rv[pi] / v0) + 1e-300)) same = 0;
                    }
                    if (same) { match = k; break; }
                }
                if (match < 0) { next[i] = head[hb]; head[hb] = i; continue; }
                const double al = v0 / rv[rp[match]];          /* a_i = al a_match */
                if (fabs(b[i] - al * b[match]) > 1e-12 * (fabs(b[i]) + fabs(al * b[match]) + 1e-300) && fabs(b[i] - al * b[match]) > 0) {
                    if (incd_) { (*ninc)++; next[i] = head[hb]; head[hb] = i; continue; }   /* (kept, in its class: the core's test counts it again) */
                    *ninc = 1; break; }
                int drop = i;
                if (prio && prio[match] > prio[i]) { drop = match; next[i] = head[hb]; head[hb] = i; }   /* (the kept one stays in its class) */
                dead[drop] = 1; aside[drop] = 2; ndup++;
                if (drop == match) {      /* (match left the class: unlink it) */
                    int *pp = &head[hb]; while (*pp >= 0 && *pp != match) pp = &next[*pp]; if (*pp == match) *pp = next[match];
                }
            }
            free(head); free(next);
            if (*ninc && !incd_) { for (int i = 0; i < nr; i++) dead[i] = 0; free(aside); return 0; }
        }
    }
    if (nas == 0 && ndup == 0) { free(aside); const int r_ = qp_dep_rows_core(nr, ncol, rp, rj, rv, b, tol, dead, ninc, prio);
        if (g_qp_gram.req == 2) { g_qp_gram.kr = xm(sizeof(int) * ((size_t)nr + 1)); for (int k = 0; k < nr; k++) g_qp_gram.kr[k] = k; g_qp_gram.req = 3; }
        return r_; }
    const int nc = nr - nas - ndup;
    int removed = 0;
    if (nc >= 2) {
        int *map = xm(sizeof(int) * (nc + 1)), *rp2 = xm(sizeof(int) * (nc + 2));
        long nz = 0; int t = 0;
        for (int i = 0; i < nr; i++) if (!aside[i]) { map[t++] = i; nz += rp[i + 1] - rp[i]; }
        int *rj2 = xm(sizeof(int) * ((size_t)nz + 1)); double *rv2 = xm(sizeof(double) * ((size_t)nz + 1)), *b2 = xm(sizeof(double) * (nc + 1)), *pr2 = prio ? xm(sizeof(double) * (nc + 1)) : NULL;
        long o = 0; rp2[0] = 0;
        for (int k = 0; k < nc; k++) { const int i = map[k]; for (int p = rp[i]; p < rp[i + 1]; p++) { rj2[o] = rj[p]; rv2[o] = rv[p]; o++; } rp2[k + 1] = (int)o; b2[k] = b[i]; if (pr2) pr2[k] = prio[i]; }
        char *dead2 = xz(nc + 1);
        removed = qp_dep_rows_core(nc, ncol, rp2, rj2, rv2, b2, tol, dead2, ninc, pr2);
        if (g_qp_gram.req == 2) { if (ndup == 0 && removed == 0) { g_qp_gram.kr = map; map = NULL; g_qp_gram.req = 3; } else { qp_gram_drop(); g_qp_gram.req = 0; } }
        if (*ninc == 0 || qp_incdrop()) for (int k = 0; k < nc; k++) if (dead2[k]) dead[map ? map[k] : g_qp_gram.kr[k]] = 1;
        if (*ninc && !qp_incdrop()) for (int i = 0; i < nr; i++) dead[i] = 0;
        free(map); free(rp2); free(rj2); free(rv2); free(b2); free(pr2); free(dead2);
    }
    if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: %d of %d rows set aside as independent, %d multiples of another row, a core of %d]\n", nas, nr, ndup, nc);
    free(aside);
    return *ninc && !qp_incdrop() ? 0 : removed + ndup;
}
/* (15 November 2026, the QP developer; ISSUES 897; BRISK_QPDEPSCALE=0: the data as given, as before) The same test on the
 * rows and columns scaled to entries of size one. Which rows are combinations of others does not change when the rows and
 * the columns are multiplied by positive numbers, but the test's arithmetic does: the Gram matrix A A' of rows whose
 * columns have sizes from 1e-3 to 1e3 has a condition number up to 1e12 times that of the scaled rows, the pivots of
 * dependent rows no longer fall below the tolerance of their diagonal entries, and the check in the space of the data
 * fails on the multipliers' error. QPSCALE_GRID_40000 (QP: a grid QP with its rows scaled by 10^U(-4, 4) and its
 * variables by 10^U(-3, 3); its unscaled twin has 133 dependent equality rows, all found): 111 were found on the data as
 * given, 130 after three passes of the scaling, 131 after twelve. With 22 dependent rows left, whose right-hand sides
 * agree with their combinations only to rounding, the multipliers drift along the null space of A' as the method's
 * regularization falls with mu (the primal residual stays at 9.6e-9, the dual objective falls from 1.29e3 to -9.3e4 at
 * iteration 13, the direction is not finite at iteration 18), and both solves ended at the limit of 200 iterations; with
 * 131 found, OPTIMAL in 29 iterations at the twin's optimal value (1362.517938 against 1362.517928). The geometric
 * scaling (each row, then each column, divided by the square root of its largest entry) halves the spread of the sizes'
 * logarithms at each pass; twelve passes (BRISK_QPDEPPASS) on a copy. */
static int qp_dep_rows(int nr, int ncol, const int *rp, const int *rj, const double *rv, const double *b, double tol, char *dead, int *ninc, const double *prio) {
    static int dsc = -1; if (dsc < 0) { const char *e_ = qp_getenv("BRISK_QPDEPSCALE"); dsc = !(e_ && atoi(e_) == 0); }
    if (!dsc || nr < 2) { if (g_qp_gram.req == 1) g_qp_gram.req = 0; return qp_dep_rows_ns(nr, ncol, rp, rj, rv, b, tol, dead, ninc, prio); }
    const int nz = rp[nr];
    double *v2 = brisk_try_malloc(sizeof(double) * ((size_t)nz + 1)), *b2 = brisk_try_malloc(sizeof(double) * ((size_t)nr + 1)), *sr = brisk_try_malloc(sizeof(double) * ((size_t)nr + 1)), *sc = brisk_try_malloc(sizeof(double) * ((size_t)ncol + 1));
    if (!v2 || !b2 || !sr || !sc) { free(v2); free(b2); free(sr); free(sc); if (g_qp_gram.req == 1) g_qp_gram.req = 0; return qp_dep_rows_ns(nr, ncol, rp, rj, rv, b, tol, dead, ninc, prio); }
    memcpy(v2, rv, sizeof(double) * nz); memcpy(b2, b, sizeof(double) * nr);
    static int npass = -1; if (npass < 0) { const char *e_ = qp_getenv("BRISK_QPDEPPASS"); npass = e_ ? atoi(e_) : 12; }
    if (npass != 12 && g_qp_gram.req == 1) g_qp_gram.req = 0;         /* (the probe's rows are scaled by twelve passes) */
    for (int pass = 0; pass < npass; pass++) {
        for (int i = 0; i < nr; i++) { double mx = 0; for (int p = rp[i]; p < rp[i + 1]; p++) mx = fmax(mx, fabs(v2[p])); sr[i] = mx > 0 ? 1.0 / sqrt(mx) : 1.0; }
        for (int j = 0; j < ncol; j++) sc[j] = 0;
        for (int i = 0; i < nr; i++) for (int p = rp[i]; p < rp[i + 1]; p++) { v2[p] *= sr[i]; sc[rj[p]] = fmax(sc[rj[p]], fabs(v2[p])); }
        for (int i = 0; i < nr; i++) b2[i] *= sr[i];
        for (int j = 0; j < ncol; j++) sc[j] = sc[j] > 0 ? 1.0 / sqrt(sc[j]) : 1.0;
        for (int p = 0; p < nz; p++) v2[p] *= sc[rj[p]];
    }
    const int nd = qp_dep_rows_ns(nr, ncol, rp, rj, v2, b2, tol, dead, ninc, prio);
    free(v2); free(b2); free(sr); free(sc);
    return nd;
}
static void red_free(Red *R) {
    free(R->crv); free(R->cdv);
    if (!R->shared) { free(R->cg); free(R->cgu); free(R->crs); }
    if (!R->shared) { free(R->cr); free(R->crr); free(R->crl); free(R->crq); free(R->Hp); free(R->Hi); free(R->Ap); free(R->Ai); free(R->col0); free(R->row0); }
    if (!R->fast && !R->axkept) free(R->Ax);
    free(R->Hx); free(R->c);
    free(R->xl); free(R->xu); free(R->rl); free(R->ru); free(R->hl); free(R->hu); free(R->eq); free(R->gl); free(R->gu);
    free(R->D); free(R->E); free(R->srow); free(R->scol); free(R->sa); free(R->xlp); free(R->xup); free(R->csrow); free(R->cscol); free(R->csa);
}

/* 0: built; 1: primal infeasible found (a row without entries outside its bounds, a column with xl > xu) */
/* (27 November 2026, the QP developer) Two vectors z of the null space of the equality rows A (the nr rows by rows over
 * ncol columns; those with skip[i] left out, the others independent) and a solution xp of A x = b, for the test of the
 * inequality rows implied by the equality rows (reduce). A row alone in a column among the rows still in play is set
 * aside with that column (its largest such entry), which can leave another row alone in a column, and so on (the peeling
 * of the dependent-row test); on the rows left, the core K (normalized), z = r - A_K' (A_K A_K')^-1 A_K r for a fixed
 * pseudo-random r and xp = A_K' (A_K A_K')^-1 b_K, each with one refinement; then the rows set aside, in the reverse
 * order, each fix their own column: the column is in no row set aside after it nor in the core, so A z = 0 and A xp = b
 * hold row by row, and z is a generic vector of the null space (the core's part a projection of r, the other columns but
 * the fixed ones r itself). z holds the two vectors one after the other (2 ncol). Returns 0 when done, 1 when the core's
 * Gram matrix is too large to factor or nearly singular (a pivot below 1e-12 of its unit diagonal). */
static int qp_null_probe(int nr, int ncol, const int *rp, const int *rj, const double *rv0, const double *b0, const char *skip, double *z, double *xp, double *dco) {
    int rc = 1;
    /* (the rows and columns scaled as the dependent-row test scales them, twelve geometric passes: A D's null space is
     * D^-1 times A's, and nearness to dependence is judged in these units) */
    const int nz_ = rp[nr];
    double *rv = xm(sizeof(double) * ((size_t)nz_ + 1)), *b = xm(sizeof(double) * (nr + 1)), *dc = xm(sizeof(double) * (ncol + 1)), *sr_ = xm(sizeof(double) * (nr + 1)), *sc_ = xm(sizeof(double) * (ncol + 1));
    memcpy(rv, rv0, sizeof(double) * nz_); memcpy(b, b0, sizeof(double) * nr);
    for (int j = 0; j < ncol; j++) dc[j] = 1;
    for (int pass = 0; pass < 12; pass++) {
        for (int i = 0; i < nr; i++) { double mx = 0; for (int p = rp[i]; p < rp[i + 1]; p++) mx = fmax(mx, fabs(rv[p])); sr_[i] = mx > 0 ? 1.0 / sqrt(mx) : 1.0; }
        for (int j = 0; j < ncol; j++) sc_[j] = 0;
        for (int i = 0; i < nr; i++) { if (skip[i]) continue; for (int p = rp[i]; p < rp[i + 1]; p++) { rv[p] *= sr_[i]; sc_[rj[p]] = fmax(sc_[rj[p]], fabs(rv[p])); } b[i] *= sr_[i]; }
        for (int j = 0; j < ncol; j++) { sc_[j] = sc_[j] > 0 ? 1.0 / sqrt(sc_[j]) : 1.0; dc[j] *= sc_[j]; }
        for (int p = 0; p < nz_; p++) rv[p] *= sc_[rj[p]];
    }
    free(sr_); free(sc_);
    int *cp = xz(sizeof(int) * (ncol + 2)), *cc = xm(sizeof(int) * (ncol + 1));
    for (int i = 0; i < nr; i++) if (!skip[i]) for (int p = rp[i]; p < rp[i + 1]; p++) cp[rj[p] + 1]++;
    for (int j = 0; j < ncol; j++) cc[j] = cp[j + 1];
    for (int j = 0; j < ncol; j++) cp[j + 1] += cp[j];
    int *ci = xm(sizeof(int) * ((size_t)cp[ncol] + 1)), *f = xm(sizeof(int) * (ncol + 1)); double *cv = xm(sizeof(double) * ((size_t)cp[ncol] + 1));
    memcpy(f, cp, sizeof(int) * ncol);
    for (int i = 0; i < nr; i++) if (!skip[i]) for (int p = rp[i]; p < rp[i + 1]; p++) { const int t = f[rj[p]]++; ci[t] = i; cv[t] = rv[p]; }
    char *aside = xz(nr + 1); int *ord = xm(sizeof(int) * (nr + 1)), *pent = xm(sizeof(int) * (nr + 1)), nas = 0, ns = 0;
    for (int i = 0; i < nr; i++) if (skip[i]) aside[i] = 1;
    for (int j = 0; j < ncol; j++) if (cc[j] == 1) f[ns++] = j;              /* (f: the stack of columns now in one row) */
    while (ns > 0) {
        const int j = f[--ns];
        if (cc[j] != 1) continue;
        int i = -1;
        for (int q = cp[j]; q < cp[j + 1]; q++) if (!aside[ci[q]]) { i = ci[q]; break; }
        if (i < 0) continue;
        int best = -1; double ba = 0;
        for (int p = rp[i]; p < rp[i + 1]; p++) if (cc[rj[p]] == 1 && fabs(rv[p]) > ba) { ba = fabs(rv[p]); best = p; }
        aside[i] = 1; ord[nas] = i; pent[nas] = best; nas++;
        for (int p = rp[i]; p < rp[i + 1]; p++) if (--cc[rj[p]] == 1) f[ns++] = rj[p];
    }
    int nk = 0, *kid = xm(sizeof(int) * (nr + 1)), *kr = xm(sizeof(int) * (nr + 1));
    double *sc = xm(sizeof(double) * (nr + 1));
    for (int i = 0; i < nr; i++) {
        kid[i] = -1; if (aside[i]) continue;
        double s = 0; for (int p = rp[i]; p < rp[i + 1]; p++) s += rv[p] * rv[p];
        sc[i] = s > 0 ? 1.0 / sqrt(s) : 0; kid[i] = nk; kr[nk++] = i;
    }
    SChol *S = NULL; int *deg = NULL, **nbr = NULL, *pool = NULL, *mk = NULL; double *acc = NULL, *g = NULL, *wk = NULL, *pv = NULL;
    for (int t = 0; t < 2; t++) for (int j = 0; j < ncol; j++) {    /* (a fixed pseudo-random r in [-1, 1)) */
        uint64_t h = (uint64_t)j * 0x9E3779B97F4A7C15ull + (uint64_t)(t + 1) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31; h *= 0x94D049BB133111EBull; h ^= h >> 29;
        z[(size_t)t * ncol + j] = (double)(h >> 11) * (2.0 / 9007199254740992.0) - 1.0;
    }
    for (int j = 0; j < ncol; j++) xp[j] = 0;
    if (nk > 0) {
        double work = 0; for (int j = 0; j < ncol; j++) { int c_ = 0; for (int q = cp[j]; q < cp[j + 1]; q++) c_ += kid[ci[q]] >= 0; work += (double)c_ * c_; }
        if (work > 2e9 || work > 50.0 * (double)cp[ncol] + 1e6) goto out;
        if (g_qp_gram.req == 3 && g_qp_gram.S && g_qp_gram.nk == nk && memcmp(g_qp_gram.kr, kr, sizeof(int) * (size_t)nk) == 0) {
            S = g_qp_gram.S; g_qp_gram.S = NULL;     /* (the check's factor of A_K A_K': the rows' normalization left out of the solves) */
            for (int k = 0; k < nk; k++) sc[kr[k]] = 1.0;
            if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[implied rows: the dependent-row check's factor of the core's Gram matrix used (%.3g flops)]\n", schol_flops(S));
            goto solves;
        }
        mk = xm(sizeof(int) * (nk + 1)); deg = xz(sizeof(int) * (nk + 1)); for (int k = 0; k < nk; k++) mk[k] = -1;
        long tot = 0;
        for (int k = 0; k < nk; k++) { const int i = kr[k]; mk[k] = k;
            for (int p = rp[i]; p < rp[i + 1]; p++) for (int q = cp[rj[p]]; q < cp[rj[p] + 1]; q++) { const int l = kid[ci[q]]; if (l >= 0 && mk[l] != k) { mk[l] = k; deg[k]++; } }
            tot += deg[k]; }
        nbr = xm(sizeof(int *) * (nk + 1)); pool = xm(sizeof(int) * ((size_t)tot + 1));
        { long o = 0; for (int k = 0; k < nk; k++) { nbr[k] = pool + o; o += deg[k]; deg[k] = 0; mk[k] = -1; } }
        for (int k = 0; k < nk; k++) { const int i = kr[k]; mk[k] = k;
            for (int p = rp[i]; p < rp[i + 1]; p++) for (int q = cp[rj[p]]; q < cp[rj[p] + 1]; q++) { const int l = kid[ci[q]]; if (l >= 0 && mk[l] != k) { mk[l] = k; nbr[k][deg[k]++] = l; } } }
        const int oamd = schol_set_amd(2);
        S = schol_analyze_adj(nk, deg, nbr, (size_t)(sqrt(2e10 * (double)nk) + nk));
        schol_set_amd(oamd);
        if (!S || schol_flops(S) > 2e10) goto out;
        schol_zero(S);
        acc = xz(sizeof(double) * (nk + 1));
        for (int k = 0; k < nk; k++) {
            const int i = kr[k];
            for (int p = rp[i]; p < rp[i + 1]; p++) for (int q = cp[rj[p]]; q < cp[rj[p] + 1]; q++) { const int l = kid[ci[q]]; if (l >= 0) acc[l] += sc[i] * rv[p] * sc[ci[q]] * cv[q]; }
            schol_add(S, (size_t)k, (size_t)k, acc[k]); acc[k] = 0;
            for (int c_ = 0; c_ < deg[k]; c_++) { const int l = nbr[k][c_]; if (l > k) schol_add(S, (size_t)l, (size_t)k, acc[l]); acc[l] = 0; }
        }
        schol_set_tinypiv(S, 1e-10);          /* (a row within 1e-5 of the others' span in relative distance is left out) */
        if (schol_factor(S, 0.0)) goto out;
        pv = xm(sizeof(double) * (nk + 1)); schol_pivots(S, pv);
        { double pmin = INFINITY; int nt = 0; for (int k = 0; k < nk; k++) { if (pv[k] >= 1e100) nt++; else if (!(pv[k] >= pmin)) pmin = pv[k]; }
          if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[implied rows: the core's Gram factor, %.3g flops, %d nearly dependent rows left out, the least pivot of the others %.3g]\n", schol_flops(S), nt, pmin);
          if (!(pmin > 0)) goto out; }
      solves:
        g = xm(sizeof(double) * (nk + 1)); wk = xm(sizeof(double) * (2 * (size_t)nk + 2));
        for (int v = 0; v < 3; v++) {          /* (the two probes, then xp) */
            double *u = v < 2 ? z + (size_t)v * ncol : xp;
            for (int pass = 0; pass < 2; pass++) {
                for (int k = 0; k < nk; k++) { const int i = kr[k]; double s = 0; for (int p = rp[i]; p < rp[i + 1]; p++) s += rv[p] * u[rj[p]]; g[k] = sc[i] * ((v < 2 ? 0 : b[i]) - s); }
                schol_solve(S, g, wk);
                for (int k = 0; k < nk; k++) { const int i = kr[k]; const double w = g[k] * sc[i]; for (int p = rp[i]; p < rp[i + 1]; p++) u[rj[p]] += w * rv[p]; }
            }
        }
    }
    for (int k = nas - 1; k >= 0; k--) {
        const int i = ord[k], pe = pent[k], c = rj[pe]; const double a = rv[pe];
        for (int v = 0; v < 3; v++) {
            double *u = v < 2 ? z + (size_t)v * ncol : xp, s = 0;
            for (int p = rp[i]; p < rp[i + 1]; p++) if (p != pe) s += rv[p] * u[rj[p]];
            u[c] = ((v < 2 ? 0 : b[i]) - s) / a;
        }
    }
    for (int j = 0; j < ncol; j++) { z[j] *= dc[j]; z[(size_t)ncol + j] *= dc[j]; xp[j] *= dc[j]; dco[j] = dc[j]; }
    rc = 0;
    if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[implied rows: the equality rows' null space probed: %d rows set aside, a core of %d%s]\n", nas, nk, S ? "" : " (none)");
out:
    if (rc && qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[implied rows: the probe not made (a core of %d rows, its Gram matrix too large or nearly singular)]\n", nk);
    if (S) schol_free(S);
    free(cp); free(cc); free(ci); free(f); free(cv); free(aside); free(ord); free(pent); free(kid); free(kr); free(sc);
    free(deg); free(nbr); free(pool); free(mk); free(acc); free(g); free(wk); free(pv); free(rv); free(b); free(dc);
    return rc;
}

static int reduce(const QpProb *P, Red *R, double *fixval, double *c0_add) {
    const int n0 = P->n, m0 = P->m;
    memset(R, 0, sizeof(*R));
    int *cmap = xm(sizeof(int) * (n0 + 1)), *rmap = xm(sizeof(int) * (m0 + 1));
    /* (22 October 2026) a row with one entry, rl <= a x_j <= ru, is a bound on x_j: the column's bounds tightened, the
     * row removed, its multiplier recovered from the column's (extract). A test (BRISK_QPSINGLE=1), off: kept as rows */
    double *xl = xm(sizeof(double) * (n0 + 1)), *xu = xm(sizeof(double) * (n0 + 1));
    memcpy(xl, P->xl, sizeof(double) * n0); memcpy(xu, P->xu, sizeof(double) * n0);
    char *srm = xz(m0 + 1);
    {   static int sg = -1; if (sg < 0) { const char *e = qp_getenv("BRISK_QPSINGLE"); sg = e ? atoi(e) : 0; }
        if (sg && P->nqc == 0 && m0 > 0) {
            int *cnt = xz(sizeof(int) * (m0 + 1)), *sj = xm(sizeof(int) * (m0 + 1)); double *sav = xm(sizeof(double) * (m0 + 1));
            for (int j = 0; j < n0; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0) { const int i = P->Ai[p]; cnt[i]++; sj[i] = j; sav[i] = P->Ax[p]; }
            int ns = 0; for (int i = 0; i < m0; i++) ns += cnt[i] == 1 && (fin(P->rl[i]) || fin(P->ru[i]));
            if (ns) {
                R->srow = xm(sizeof(int) * ns); R->scol = xm(sizeof(int) * ns); R->sa = xm(sizeof(double) * ns);
                for (int i = 0; i < m0; i++) if (cnt[i] == 1 && (fin(P->rl[i]) || fin(P->ru[i]))) {
                    const int j = sj[i]; const double a = sav[i];
                    const double lo = fin(P->rl[i]) ? P->rl[i] / a : (a > 0 ? -QP_INF : QP_INF), hi = fin(P->ru[i]) ? P->ru[i] / a : (a > 0 ? QP_INF : -QP_INF);
                    const double l = a > 0 ? lo : hi, u = a > 0 ? hi : lo;
                    if (fin(l) && l > xl[j]) xl[j] = l;
                    if (fin(u) && u < xu[j]) xu[j] = u;
                    srm[i] = 1; R->srow[R->ns] = i; R->scol[R->ns] = j; R->sa[R->ns] = a; R->ns++;
                }
            }
            free(cnt); free(sj); free(sav);
        }
    }
    /* (28 November 2026, the QP developer; BRISK_QPEQSING=0: off) an equality row with one entry in the columns not yet
     * fixed fixes that column (a x_j = b minus the fixed columns' terms), and the rows in which it appears lose an entry,
     * so the step repeats while it finds such rows (Andersen and Andersen 1995, section 4.1, singleton rows, applied in
     * turn). The column becomes fixed and the substitution of fixed columns below removes it; the row is removed, its
     * multiplier recovered by extract from the column's dual equation, in the reverse order of the cascade (a column fixed
     * at one step appears in the rows that became single later, never in those before). An equality row left without
     * entries is dropped when its right-hand side is zero to 1e-9 of its terms, kept otherwise (then infeasible). Not
     * with quadratic constraints. STCQP1 (QP): 171 rows of one entry, 939 columns fixed in the cascade, the rest of its
     * 2,052 equality rows empty; Gurobi's presolve removes every row too */
    {   static int eqs_ = -1; if (eqs_ < 0) { const char *e = qp_getenv("BRISK_QPEQSING"); eqs_ = e ? atoi(e) : 1; }
        if (eqs_ && P->nqc == 0 && m0 > 0) {
            int *cnt = xz(sizeof(int) * (m0 + 1)), *stk = xm(sizeof(int) * (m0 + 1)), *len = xz(sizeof(int) * (m0 + 1)); long *jsum = xz(sizeof(long) * (m0 + 1));
            double *res = xm(sizeof(double) * (m0 + 1)), *mag = xm(sizeof(double) * (m0 + 1)); char *eq = xz(m0 + 1), *fx = xz(n0 + 1);
            int nst = 0, any = 0;
            for (int i = 0; i < m0; i++) { eq[i] = !srm[i] && fin(P->rl[i]) && fin(P->ru[i]) && P->ru[i] - P->rl[i] <= 1e-12 * (1 + fabs(P->rl[i])); res[i] = P->rl[i]; mag[i] = fabs(P->rl[i]); any |= eq[i]; }
            for (int j = 0; j < n0 && any; j++) {
                const int fj = fin(xl[j]) && fin(xu[j]) && xu[j] - xl[j] <= 1e-12 * (1 + fabs(xl[j]));
                for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int i = P->Ai[p]; if (!eq[i] || P->Ax[p] == 0) continue;
                    if (fj) { const double t = P->Ax[p] * 0.5 * (xl[j] + xu[j]); res[i] -= t; mag[i] = fmax(mag[i], fabs(t)); }
                    else { cnt[i]++; jsum[i] += j; } len[i]++; }
            }
            /* (the rows that became single, the shortest as read first: a row is pushed once, when its count reaches 1) */
#define CS_LESS(a_, b_) (len[a_] < len[b_] || (len[a_] == len[b_] && (a_) < (b_)))
#define CS_PUSH(r_) do { int q_ = nst++; while (q_ > 0 && CS_LESS((r_), stk[(q_ - 1) / 2])) { stk[q_] = stk[(q_ - 1) / 2]; q_ = (q_ - 1) / 2; } stk[q_] = (r_); } while (0)
            for (int i = 0; i < m0 && any; i++) if (eq[i] && cnt[i] == 1) CS_PUSH(i);
            int cap = 0;
            while (nst > 0) {
                const int i = stk[0];
                { const int last = stk[--nst]; int q_ = 0; for (;;) { int c_ = 2 * q_ + 1; if (c_ >= nst) break; if (c_ + 1 < nst && CS_LESS(stk[c_ + 1], stk[c_])) c_++; if (!CS_LESS(stk[c_], last)) break; stk[q_] = stk[c_]; q_ = c_; } if (nst > 0) stk[q_] = last; }
                if (!eq[i] || srm[i] || cnt[i] != 1) continue;
                const int j = (int)jsum[i]; double a = 0;
                for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ai[p] == i) a += P->Ax[p];
                if (a == 0 || fx[j]) continue;
                const double v = res[i] / a;
                if ((fin(xl[j]) && v < xl[j] - 1e-9 * (1 + fabs(xl[j]))) || (fin(xu[j]) && v > xu[j] + 1e-9 * (1 + fabs(xu[j])))) continue;   /* (outside the column's bounds: the solve decides) */
                fx[j] = 1; xl[j] = xu[j] = v; srm[i] = 1;
                if (R->ncs == cap) { cap = cap ? 2 * cap : 64; R->csrow = realloc(R->csrow, sizeof(int) * cap); R->cscol = realloc(R->cscol, sizeof(int) * cap); R->csa = realloc(R->csa, sizeof(double) * cap);
                    if (!R->csrow || !R->cscol || !R->csa) { fprintf(stderr, "brisk_qp: out of memory\n"); exit(2); } }
                R->csrow[R->ncs] = i; R->cscol[R->ncs] = j; R->csa[R->ncs] = a; R->ncs++;
                for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) {
                    const int r = P->Ai[p]; if (r == i || !eq[r] || srm[r] || P->Ax[p] == 0) continue;
                    const double t = P->Ax[p] * v; res[r] -= t; mag[r] = fmax(mag[r], fabs(t)); jsum[r] -= j;
                    if (--cnt[r] == 1) CS_PUSH(r);
                    else if (cnt[r] == 0 && fabs(res[r]) <= 1e-9 * (1 + mag[r])) srm[r] = 1;   /* (an empty consistent row: dropped, its multiplier 0) */
                }
            }
            if (R->ncs && qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[equality rows of one entry: %d columns fixed in the cascade]\n", R->ncs);
#undef CS_PUSH
#undef CS_LESS
            free(cnt); free(stk); free(len); free(jsum); free(res); free(mag); free(eq); free(fx);
        }
    }
    R->xlp = xl; R->xup = xu;
    /* (25 October 2026, the SOCP developer) a column with no entry in A or H, a cost and no bound in its descent direction
     * is an unbounded direction (H d = 0, A d = 0, c'd < 0, d within the bounds' recession): the unboundedness certificate
     * the iteration checks, found before it (QPUNB_20000, QP: a nearly dense H of 20,000 columns, 60 s an iteration until
     * the iterates grow). Returned as 2 with the column in g_qp_ray (+1 or -1: the direction's sign) */
    if (P->nqc == 0) {
        char *used = xz(n0 + 1);
        for (int j = 0; j < n0; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0) { used[j] = 1; break; }
        if (P->Hp) for (int j = 0; j < n0; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) if (P->Hx[p] != 0) { used[j] = 1; used[P->Hi[p]] = 1; }
        for (int j = 0; j < n0; j++) if (!used[j] && P->c[j] != 0 && (P->c[j] < 0 ? !fin(xu[j]) : !fin(xl[j]))) {
            g_qp_ray = P->c[j] < 0 ? j + 1 : -(j + 1); free(used); free(cmap); free(rmap); free(srm); return 2; }
        free(used);
    }
    int n = 0;
    for (int j = 0; j < n0; j++) {
        if (fin(xl[j]) && fin(xu[j]) && xl[j] > xu[j] + 1e-9 * (1 + fabs(xl[j]))) { free(cmap); free(rmap); free(srm); return 1; }
        if (fin(xl[j]) && fin(xu[j]) && xu[j] - xl[j] <= 1e-12 * (1 + fabs(xl[j]))) { cmap[j] = -1; fixval[j] = 0.5 * (xl[j] + xu[j]); }
        else { cmap[j] = n++; fixval[j] = 0; }
    }
    /* the fixed columns' contribution: c0 + c'v + 1/2 v'Hv, the cost of the others c + H v, the rows' bounds - A v */
    double *cn = xz(sizeof(double) * (n0 + 1)), *ash = xz(sizeof(double) * (m0 + 1));
    for (int j = 0; j < n0; j++) cn[j] = P->c[j];
    double add = 0;
    for (int j = 0; j < n0; j++) if (cmap[j] < 0) {
        const double v = fixval[j]; add += P->c[j] * v;
        for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) ash[P->Ai[p]] += P->Ax[p] * v;
    }
    if (P->Hp) for (int j = 0; j < n0; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) {
        const int i = P->Hi[p]; const double h = P->Hx[p];
        const int fi = cmap[i] < 0, fj = cmap[j] < 0;
        if (fi && fj) add += (i == j ? 0.5 : 1.0) * h * fixval[i] * fixval[j];
        else if (fi) cn[j] += h * fixval[i];
        else if (fj) cn[i] += h * fixval[j];
    }
    *c0_add = add;
    /* rows: count entries in the kept columns */
    int *rcnt = xz(sizeof(int) * (m0 + 1));
    /* (27 November 2026) with each row's first and last kept column, for the dependence test below */
    int *rfst = xm(sizeof(int) * (m0 + 1)), *rlst = xm(sizeof(int) * (m0 + 1));
    for (int i = 0; i < m0; i++) rfst[i] = rlst[i] = -1;
    for (int j = 0; j < n0; j++) if (cmap[j] >= 0) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0) { const int i = P->Ai[p]; rcnt[i]++; if (rfst[i] < 0) rfst[i] = j; rlst[i] = j; }
    int m = 0;
    for (int i = 0; i < m0; i++) {
        const double lo = fin(P->rl[i]) ? P->rl[i] - ash[i] : -QP_INF, hi = fin(P->ru[i]) ? P->ru[i] - ash[i] : QP_INF;
        if (srm[i]) { rmap[i] = -1; continue; }
        if (rcnt[i] == 0) {
            if ((fin(lo) && lo > 1e-9 * (1 + fabs(lo))) || (fin(hi) && hi < -1e-9 * (1 + fabs(hi)))) { free(cmap); free(rmap); free(cn); free(ash); free(rcnt); free(rfst); free(rlst); free(srm); return 1; }
            rmap[i] = -1; continue;
        }
        if (!fin(lo) && !fin(hi)) { rmap[i] = -1; continue; }
        rmap[i] = 0;
    }
    /* (23 October 2026) equality rows that are linear combinations of others dropped (their multipliers 0; the dependence
     * test of the LP and SDP presolve, qp_dep_rows, on the kept columns): a network's balance rows, one dependent per
     * connected component, left the normal equations singular along them and the dual residual lost (QPLIB_9002: 199 of
     * 1,649 rows; OPTIMAL in 29 iterations without them). Rows of the quadratic constraints are not considered.
     * BRISK_QPDEP=0: kept, as before */
    g_qp_ndep = 0; g_red_indep = 1;
    {   static int qdep = -1; if (qdep < 0) { const char *e = qp_getenv("BRISK_QPDEP"); qdep = !(e && atoi(e) == 0); }
        int neq = 0; char *qr = NULL;
        if (P->nqc) { qr = xz(m0 + 1); for (int k = 0; k < P->nqc; k++) qr[P->qrow[k]] = 1; }
        int *eqi = xm(sizeof(int) * (m0 + 1)), *pos = xm(sizeof(int) * (m0 + 1));
        for (int i = 0; i < m0; i++) {
            pos[i] = -1;
            if (rmap[i] < 0 || (qr && qr[i]) || !fin(P->rl[i]) || !fin(P->ru[i]) || P->rl[i] != P->ru[i]) continue;
            pos[i] = neq; eqi[neq++] = i;
        }
        /* (14 November 2026, the QP developer) First the test's cheap part on the pattern alone: a row that is alone in a
         * column among the rows still in play cannot take part in a dependence and is set aside, which can leave another
         * row alone in a column, and so on (the peeling of qp_dep_rows). Here it runs on the rows' column lists and on A's
         * own columns, with no copy of the values and no second copy of the pattern; when it sets every row aside (the
         * dynamics of a model predictive control QP, staircases, any A with a triangular part over its equality rows)
         * the rows are independent and the test is over. Otherwise the full test below runs as before. On the 96-mass
         * mass-spring plant of 160 stages (7.4 million entries) the reduction took 0.25 s with the full test and 0.13 s with this. */
        int indep_ = 0;
        /* (27 November 2026) Cheaper still, from the pass that counted the rows' entries: when the equality rows' last
         * kept columns are all different (or their first ones), the rows sorted by that column are in echelon form, hence
         * independent, and the peeling would set every one of them aside (the row whose column comes last is alone in it,
         * and so on): the same verdict without the rows' column lists. The dynamics of a model predictive control QP with
         * the variables by stage: each row's last column is the state it defines. On an MPC QP of 6,448 variables (312,048
         * entries in A) the peeling took 1.5 ms of a 30 ms cold solve. */
        if (qdep && neq >= 2) {
            char *hit = xz(n0 + 1);
            for (int s_ = 0; s_ < 2 && !indep_; s_++) {
                const int *key = s_ ? rfst : rlst; int ok = 1;
                if (s_) memset(hit, 0, (size_t)n0);
                for (int q = 0; q < neq && ok; q++) { const int j = key[eqi[q]]; if (j < 0 || hit[j]) ok = 0; else hit[j] = 1; }
                indep_ = ok;
            }
            free(hit);
            if (indep_ && qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: the %d equality rows in echelon form by their first or last columns: independent]\n", neq);
        }
        if (qdep && neq >= 2 && !indep_) {
            int *rp = xz(sizeof(int) * (neq + 2)), *cc = xz(sizeof(int) * (n0 + 1));
            for (int j = 0; j < n0; j++) if (cmap[j] >= 0) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0 && pos[P->Ai[p]] >= 0) { rp[pos[P->Ai[p]] + 1]++; cc[j]++; }
            for (int q = 0; q < neq; q++) rp[q + 1] += rp[q];
            int *rj = xm(sizeof(int) * ((size_t)rp[neq] + 1)), *fill = xm(sizeof(int) * (neq + 1));
            memcpy(fill, rp, sizeof(int) * neq);
            for (int j = 0; j < n0; j++) if (cmap[j] >= 0) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0 && pos[P->Ai[p]] >= 0) rj[fill[pos[P->Ai[p]]]++] = j;
            char *aside = xz(neq + 1); int *stk = xm(sizeof(int) * (n0 + 1)), ns = 0, nas = 0;
            for (int j = 0; j < n0; j++) if (cc[j] == 1) stk[ns++] = j;
            while (ns > 0) {
                const int j = stk[--ns];
                if (cc[j] != 1) continue;
                int i = -1;
                for (int q = P->Ap[j]; q < P->Ap[j + 1]; q++) { const int r = pos[P->Ai[q]]; if (r >= 0 && P->Ax[q] != 0 && !aside[r]) { i = r; break; } }
                if (i < 0) continue;
                aside[i] = 1; nas++;
                for (int p = rp[i]; p < rp[i + 1]; p++) { const int c = rj[p]; if (--cc[c] == 1) stk[ns++] = c; }
            }
            indep_ = nas == neq;
            if (indep_ && qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: every one of the %d equality rows set aside as independent by the pattern alone]\n", neq);
            free(rp); free(cc); free(rj); free(fill); free(aside); free(stk);
        }
        if (qdep && neq >= 2 && !indep_) g_red_indep = 0;
        if (qdep && neq >= 2 && !indep_) {
            int *rp = xz(sizeof(int) * (neq + 2));
            for (int j = 0; j < n0; j++) if (cmap[j] >= 0) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0 && pos[P->Ai[p]] >= 0) rp[pos[P->Ai[p]] + 1]++;
            for (int q = 0; q < neq; q++) rp[q + 1] += rp[q];
            int *rj = xm(sizeof(int) * ((size_t)rp[neq] + 1)), *fill = xm(sizeof(int) * (neq + 1)); double *rv = xm(sizeof(double) * ((size_t)rp[neq] + 1));
            memcpy(fill, rp, sizeof(int) * neq);
            for (int j = 0; j < n0; j++) if (cmap[j] >= 0) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0 && pos[P->Ai[p]] >= 0) { const int t = fill[pos[P->Ai[p]]]++; rj[t] = cmap[j]; rv[t] = P->Ax[p]; }
            double *bq = xm(sizeof(double) * (neq + 1)); for (int q = 0; q < neq; q++) bq[q] = P->rl[eqi[q]] - ash[eqi[q]];
            char *dead = xz(neq + 1); int ninc = 0;
            static double dtol = -1; if (dtol < 0) dtol = qp_getenv("BRISK_DEPTOL") ? atof(qp_getenv("BRISK_DEPTOL")) : 1e-8;
            const double tdep = now();
            double *pq = NULL;
            if (g_qp_rowprio) { pq = xm(sizeof(double) * (neq + 1)); for (int q = 0; q < neq; q++) pq[q] = g_qp_rowprio[eqi[q]]; }
            else {   /* the first solve: each row's activity bounded by its columns' finite bounds (1 for a free column);
                      * a dropped row inherits its kept rows' rounding, small against its own terms only when they are
                      * as large (QPLIB_9002, QP: one solve instead of a diverging one and a second, 1.9 -> 0.25 s) */
                pq = xz(sizeof(double) * (neq + 1));
                for (int j = 0; j < n0; j++) if (cmap[j] >= 0) {
                    double sz = 0; if (fin(P->xl[j])) sz = fabs(P->xl[j]); if (fin(P->xu[j])) sz = fmax(sz, fabs(P->xu[j])); if (sz == 0) sz = 1;
                    for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (pos[P->Ai[p]] >= 0) pq[pos[P->Ai[p]]] += fabs(P->Ax[p]) * sz;
                }
            }
            {   static int gs_ = -1; if (gs_ < 0) { const char *e = qp_getenv("BRISK_QPGRAMSHARE"); gs_ = !(e && atoi(e) == 0); }
                static int im0_ = -1; if (im0_ < 0) { const char *e = qp_getenv("BRISK_QPIMPLIED"); im0_ = e ? atoi(e) : 1; }
                int nin0 = 0; for (int i = 0; i < m0; i++) nin0 += rmap[i] >= 0 && pos[i] < 0;
                qp_gram_drop(); g_qp_gram.req = gs_ && im0_ && P->nqc == 0 && nin0 > 0; }
            const int nd = qp_dep_rows(neq, n, rp, rj, rv, bq, dtol, dead, &ninc, pq);
            if (g_qp_gram.req != 3) { qp_gram_drop(); g_qp_gram.req = 0; }
            free(pq);
            if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[dependent rows: %d of %d equality rows, %d inconsistent, %.3f s]\n", nd, neq, ninc, now() - tdep);
            /* inconsistent rows (a dependent row whose right-hand side is not the same combination): every row is kept and
             * the interior-point method's certificate test decides, which returns the Farkas multipliers with the status */
            if (qp_getenv("BRISK_QPDEPDBG") && qp_getenv("BRISK_QPDEPDBG")[0] == '2') for (int q = 0; q < neq; q++) if (dead[q]) fprintf(stderr, "[dropped row %d]\n", eqi[q]);
            if (ninc == 0 || qp_incdrop()) { for (int q = 0; q < neq; q++) if (dead[q]) { rmap[eqi[q]] = -1; if (g_qp_dead) g_qp_dead[eqi[q]] = 1; } g_qp_ndep = nd; }
            /* (28 November 2026, the QP developer; BRISK_QPIMPLIED=0: kept) An inequality row in the span of the equality
             * rows has the same activity at every point that satisfies them: when that activity is strictly inside the
             * row's bounds, the row is inactive at every feasible point and is dropped (its multiplier 0). Kept, such a row
             * has a slack the equality residuals of the early iterations can bring near 0 and a multiplier the solve does
             * not determine (dual degeneracy): QPSCALE_GRID_40000 (QP) has about 300 of them, one fixed through a chain of
             * six equality rows, whose multiplier jumps from 1e-6 to 187 at iteration 13 and costs seven iterations to
             * recover (ISSUES 897). The test: g'z = 0 for two generic vectors z of the equality rows' null space
             * (qp_null_probe) up to the products' rounding, then the activity g'xp against the bounds. Not with quadratic
             * constraints, and only where this test ran (the reduction is then not kept by a model: its bounds may move).
             * QPSCALE_GRID_40000: 658 rows dropped, 24 -> 21 iterations, 2.59 -> 1.80 s on one thread; of the 352 QPs of the
             * ten QP sets five change, none takes more iterations (bench/qp_r3/implied/) */
            static int imp_ = -1; if (imp_ < 0) { const char *e = qp_getenv("BRISK_QPIMPLIED"); imp_ = e ? atoi(e) : 1; }
            if (imp_ && ninc == 0 && P->nqc == 0) {
                int nin = 0; for (int i = 0; i < m0; i++) nin += rmap[i] >= 0 && pos[i] < 0;
                double *zz = nin ? xm(sizeof(double) * (3 * (size_t)n + 3)) : NULL, *xq = nin ? xm(sizeof(double) * ((size_t)n + 1)) : NULL, *dq = zz ? zz + 2 * (size_t)n + 2 : NULL;
                const double tq_ = now();
                if (nin && qp_null_probe(neq, n, rp, rj, rv, bq, dead, zz, xq, dq) == 0) {
                    double *dd = xz(sizeof(double) * 6 * ((size_t)m0 + 1));
                    for (int j = 0; j < n0; j++) if (cmap[j] >= 0) { const int k = cmap[j];
                        for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int i = P->Ai[p]; if (rmap[i] < 0 || pos[i] >= 0) continue;
                            const double a = P->Ax[p], t0 = a * zz[k], t1 = a * zz[(size_t)n + k], t2 = a * xq[k]; double *e = dd + 6 * (size_t)i;
                            e[0] += t0; e[1] += fabs(a) * dq[k]; e[2] += t1; e[4] += t2; e[5] += fabs(t2); } }
                    static double itol = -1; if (itol < 0) itol = qp_getenv("BRISK_QPIMPTOL") ? atof(qp_getenv("BRISK_QPIMPTOL")) : 1e-9;
                    int ncand = 0, ndrop = 0, nbd = 0; double rin = 0, rout = INFINITY;
                    for (int i = 0; i < m0; i++) { if (rmap[i] < 0 || pos[i] >= 0) continue;
                        /* (the scale of g'z: sum_j |g_j| d_j, d the columns' scale factors of the probe, in whose units z's
                         * entries are of order 1 where the columns are free and of the products' rounding where fixed) */
                        const double *e = dd + 6 * (size_t)i, rr = fmax(fabs(e[0]), fabs(e[2])) / fmax(e[1], 1e-300);
                        if (qp_getenv("BRISK_QPIMPROW") && atoi(qp_getenv("BRISK_QPIMPROW")) == i) {
                            fprintf(stderr, "[implied rows, row %d: g'z %.3g and %.3g against %.3g, g'xp %.6g against %.3g; bounds %.6g %.6g]\n", i, e[0], e[2], e[1], e[4], e[5], P->rl[i], P->ru[i]);
                            for (int j = 0; j < n0; j++) if (cmap[j] >= 0) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ai[p] == i) fprintf(stderr, "    column %d (a %.6g): z %.3g %.3g xp %.6g\n", j, P->Ax[p], zz[cmap[j]], zz[(size_t)n + cmap[j]], xq[cmap[j]]); }
                        if (!(rr <= itol)) { if (rr < rout) rout = rr; continue; }
                        if (rr > rin) rin = rr;
                        ncand++;
                        const double v = e[4], tau = 1e-6 * (1.0 + e[5]);
                        const double lo = fin(P->rl[i]) ? P->rl[i] - ash[i] : -QP_INF, hi = fin(P->ru[i]) ? P->ru[i] - ash[i] : QP_INF;
                        if ((!fin(lo) || v - lo > tau) && (!fin(hi) || hi - v > tau)) { rmap[i] = -1; ndrop++;
                            if (qp_getenv("BRISK_QPDEPDBG") && qp_getenv("BRISK_QPDEPDBG")[0] == '2') fprintf(stderr, "[implied row %d: activity %.6g in [%.6g, %.6g], dropped]\n", i, v, lo, hi); }
                        else nbd++;
                    }
                    if (qp_getenv("BRISK_QPDEPDBG")) fprintf(stderr, "[implied rows: %d of %d inequality rows in the equality rows' span (largest ratio %.2g, the others' smallest %.2g), %d dropped, %d at or beyond a bound kept, %.3f s]\n", ncand, nin, rin, rout, ndrop, nbd, now() - tq_);
                    free(dd);
                }
                free(zz); free(xq);
            }
            qp_gram_drop(); g_qp_gram.req = 0;
            free(rp); free(rj); free(fill); free(rv); free(bq); free(dead);
        }
        free(eqi); free(pos); free(qr);
    }
    for (int i = 0; i < m0; i++) if (rmap[i] >= 0) rmap[i] = m++;
    R->n = n; R->m = m;
    R->c = xm(sizeof(double) * (n + 1)); R->xl = xm(sizeof(double) * (n + 1)); R->xu = xm(sizeof(double) * (n + 1));
    R->hl = xz(n + 1); R->hu = xz(n + 1); R->col0 = xm(sizeof(int) * (n + 1));
    for (int j = 0; j < n0; j++) if (cmap[j] >= 0) {
        const int k = cmap[j]; R->c[k] = cn[j]; R->xl[k] = xl[j]; R->xu[k] = xu[j]; R->col0[k] = j;
        R->hl[k] = fin(xl[j]); R->hu[k] = fin(xu[j]);
    }
    R->rl = xm(sizeof(double) * (m + 1)); R->ru = xm(sizeof(double) * (m + 1)); R->row0 = xm(sizeof(int) * (m + 1));
    R->eq = xz(m + 1); R->gl = xz(m + 1); R->gu = xz(m + 1);
    for (int i = 0; i < m0; i++) if (rmap[i] >= 0) {
        const int k = rmap[i]; R->row0[k] = i;
        const double lo = fin(P->rl[i]) ? P->rl[i] - ash[i] : -QP_INF, hi = fin(P->ru[i]) ? P->ru[i] - ash[i] : QP_INF;
        R->rl[k] = lo; R->ru[k] = hi;
        if (fin(lo) && fin(hi) && hi - lo <= 1e-12 * (1 + fabs(lo))) { R->eq[k] = 1; R->rl[k] = R->ru[k] = 0.5 * (lo + hi); }
        else { R->gl[k] = fin(lo); R->gu[k] = fin(hi); }
    }
    /* A of the kept columns and rows */
    long na = P->Ap[n0];        /* (room for every entry; the kept ones are copied in one sweep) */
    R->Ap = xz(sizeof(int) * (n + 1)); R->Ai = xm(sizeof(int) * (na + 1)); R->Ax = xm(sizeof(double) * (na + 1));
    long w = 0;
    for (int j = 0; j < n0; j++) if (cmap[j] >= 0) {
        const int k = cmap[j]; R->Ap[k] = (int)w;
        for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int r = rmap[P->Ai[p]]; if (r >= 0 && P->Ax[p] != 0) { R->Ai[w] = r; R->Ax[w] = P->Ax[p]; w++; } }
    }
    R->Ap[n] = (int)w;
    /* H of the kept columns (lower triangle; the row indices stay sorted since the map is monotone) */
    long nh = 0; if (P->Hp) for (int j = 0; j < n0; j++) if (cmap[j] >= 0) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) if (cmap[P->Hi[p]] >= 0 && P->Hx[p] != 0) nh++;
    R->Hp = xz(sizeof(int) * (n + 1)); R->Hi = xm(sizeof(int) * (nh + 1)); R->Hx = xm(sizeof(double) * (nh + 1));
    w = 0;
    for (int j = 0; j < n0; j++) if (cmap[j] >= 0) {
        const int k = cmap[j]; R->Hp[k] = (int)w;
        if (P->Hp) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) { const int i = cmap[P->Hi[p]]; if (i >= 0 && P->Hx[p] != 0) { R->Hi[w] = i; R->Hx[w] = P->Hx[p]; w++; } }
    }
    R->Hp[n] = (int)w;
    free(cmap); free(rmap); free(cn); free(ash); free(rcnt); free(rfst); free(rlst); free(srm);
    return 0;
}

/* (15 November 2026, the QP developer) A re-solve of a persistent model: the reduction taken from the model's memory.
 * The model's matrices do not change between its solves, so everything in the reduced problem but its cost and bounds is
 * decided by two signatures: which columns are fixed, and for each row whether it has a bound and whether its two bounds
 * are equal. With the signatures of the kept reduction, the pattern of the reduced A and H, the maps, the runs of
 * neighbouring rows and the scaled A (the equilibration's, kept beside it) are the kept ones, shared, and only the cost,
 * the bounds and the fixed columns' contributions are computed, in O(n + m + the fixed columns' entries + nnz(H)). Kept
 * only when no numerical test took part in the reduction (the equality rows shown independent by the pattern alone, or
 * fewer than two): then the right-hand sides cannot change its outcome. Anything unusual (contradictory bounds, a column
 * that is an unbounded direction, an empty row that cannot hold) is left to the full reduction, which reports it.
 * On the 96-mass mass-spring plant of 160 stages (7.4 million entries) a re-solve spent 0.13 s in the reduction, 0.06 s
 * in the errors' structures and 0.05 s in the runs and the keys, of 1.1 s. Returns 1 when R is filled. */
static char red_rsig(double lo, double hi) { return (fin(lo) || fin(hi)) ? (lo == hi ? 1 : 2) : 0; }
static int reduce_fast(const QpProb *P, Red *R, double *fixval, double *c0_add, const QpIpmMemo *Q) {
    const int n0 = P->n, m0 = P->m;
    if (!Q->rvalid || Q->rn0 != n0 || Q->rm0 != m0 || Q->rna0 != (size_t)P->Ap[n0] || Q->rnh0 != (size_t)(P->Hp ? P->Hp[n0] : 0)) return 0;
    if (!Q->eD || Q->egen != Q->rgen || Q->en != Q->rn || Q->em != Q->rm) return 0;
    int nfix = 0;
    for (int j = 0; j < n0; j++) {
        const double lo = P->xl[j], hi = P->xu[j]; const int both = fin(lo) && fin(hi);
        if (both && lo > hi + 1e-9 * (1 + fabs(lo))) return 0;
        const int fx = both && hi - lo <= 1e-12 * (1 + fabs(lo));
        if (fx != Q->rsc[j]) return 0;
        if (Q->runused[j] && P->c[j] != 0 && (P->c[j] < 0 ? !fin(hi) : !fin(lo))) return 0;
        fixval[j] = fx ? 0.5 * (lo + hi) : 0; nfix += fx;
    }
    for (int i = 0; i < m0; i++) if (red_rsig(P->rl[i], P->ru[i]) != Q->rsr[i]) return 0;
    /* the fixed columns' contribution, as in reduce */
    double *cn = xm(sizeof(double) * (n0 + 1)), *ash = xz(sizeof(double) * (m0 + 1)), add = 0;
    for (int j = 0; j < n0; j++) cn[j] = P->c[j];
    char *fxc = NULL;      /* (the columns fixed by their bounds or by the equality cascade) */
    if (nfix || Q->rncs) {
        for (int j = 0; j < n0; j++) if (Q->rsc[j]) {
            const double v = fixval[j]; add += P->c[j] * v;
            for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) ash[P->Ai[p]] += P->Ax[p] * v;
        }
        /* the equality cascade in its order: each row's other columns are fixed before it, so its value is its right-hand
         * side less the terms gathered so far; a value outside its column's bounds ends the fast path (reduce decides) */
        if (Q->rncs) { fxc = xm(n0 + 1); memcpy(fxc, Q->rsc, n0); }
        for (int t = 0; t < Q->rncs; t++) {
            const int i = Q->rcsrow[t], j = Q->rcscol[t];
            const double v = (P->rl[i] - ash[i]) / Q->rcsa[t];
            if ((fin(P->xl[j]) && v < P->xl[j] - 1e-9 * (1 + fabs(P->xl[j]))) || (fin(P->xu[j]) && v > P->xu[j] + 1e-9 * (1 + fabs(P->xu[j])))) { free(cn); free(ash); free(fxc); return 0; }
            fixval[j] = v; fxc[j] = 1; nfix++; add += P->c[j] * v;
            for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) ash[P->Ai[p]] += P->Ax[p] * v;
        }
        const char *fxs = fxc ? fxc : Q->rsc;
        if (P->Hp) for (int j = 0; j < n0; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) {
            const int i = P->Hi[p]; const double h = P->Hx[p];
            const int fi = fxs[i], fj = fxs[j];
            if (fi && fj) add += (i == j ? 0.5 : 1.0) * h * fixval[i] * fixval[j];
            else if (fi) cn[j] += h * fixval[i];
            else if (fj) cn[i] += h * fixval[j];
        }
    }
    for (int i = 0; i < m0; i++) if (Q->rz[i]) {       /* (a row without entries in the kept columns must hold by its bounds alone) */
        const double lo = fin(P->rl[i]) ? P->rl[i] - ash[i] : -QP_INF, hi = fin(P->ru[i]) ? P->ru[i] - ash[i] : QP_INF;
        if ((fin(lo) && lo > 1e-9 * (1 + fabs(lo))) || (fin(hi) && hi < -1e-9 * (1 + fabs(hi)))) { free(cn); free(ash); free(fxc); return 0; }
    }
    memset(R, 0, sizeof(*R));
    const int n = Q->rn, m = Q->rm;
    R->n = n; R->m = m; R->shared = 1; R->fast = 1; R->pA = Q->rpA;
    R->Ap = Q->rAp; R->Ai = Q->rAi; R->Hp = Q->rHp; R->Hi = Q->rHi; R->col0 = Q->rcol0; R->row0 = Q->rrow0;
    R->cr = Q->rcr; R->crr = Q->rcrr; R->crl = Q->rcrl; R->crq = Q->rcrq; R->cg = Q->rcg; R->cgu = Q->rcgu; R->crs = Q->rcrs;
    R->Ax = Q->eAx;                                         /* (scaled already: the equilibration copies its factors and H) */
    R->Hx = xm(sizeof(double) * (Q->enh + 1));
    R->xlp = xm(sizeof(double) * (n0 + 1)); R->xup = xm(sizeof(double) * (n0 + 1));
    memcpy(R->xlp, P->xl, sizeof(double) * n0); memcpy(R->xup, P->xu, sizeof(double) * n0);
    if (Q->rncs) {
        R->ncs = Q->rncs; R->csrow = xm(sizeof(int) * R->ncs); R->cscol = xm(sizeof(int) * R->ncs); R->csa = xm(sizeof(double) * R->ncs);
        memcpy(R->csrow, Q->rcsrow, sizeof(int) * R->ncs); memcpy(R->cscol, Q->rcscol, sizeof(int) * R->ncs); memcpy(R->csa, Q->rcsa, sizeof(double) * R->ncs);
        for (int t = 0; t < R->ncs; t++) { const int j = R->cscol[t]; R->xlp[j] = R->xup[j] = fixval[j]; }
    }
    free(fxc);
    R->c = xm(sizeof(double) * (n + 1)); R->xl = xm(sizeof(double) * (n + 1)); R->xu = xm(sizeof(double) * (n + 1));
    R->hl = xz(n + 1); R->hu = xz(n + 1);
    for (int k = 0; k < n; k++) { const int j = R->col0[k]; R->c[k] = cn[j]; R->xl[k] = P->xl[j]; R->xu[k] = P->xu[j]; R->hl[k] = fin(P->xl[j]); R->hu[k] = fin(P->xu[j]); }
    R->rl = xm(sizeof(double) * (m + 1)); R->ru = xm(sizeof(double) * (m + 1)); R->eq = xz(m + 1); R->gl = xz(m + 1); R->gu = xz(m + 1);
    for (int k = 0; k < m; k++) {
        const int i = R->row0[k];
        const double lo = fin(P->rl[i]) ? P->rl[i] - ash[i] : -QP_INF, hi = fin(P->ru[i]) ? P->ru[i] - ash[i] : QP_INF;
        R->rl[k] = lo; R->ru[k] = hi;
        if (fin(lo) && fin(hi) && hi - lo <= 1e-12 * (1 + fabs(lo))) { R->eq[k] = 1; R->rl[k] = R->ru[k] = 0.5 * (lo + hi); }
        else { R->gl[k] = fin(lo); R->gu[k] = fin(hi); }
    }
    *c0_add = add; g_qp_ndep = 0;
    free(cn); free(ash);
    return 1;
}
/* after a full reduction of the model's own problem: its pattern, maps and signatures into the model's memory (R keeps
 * using them: shared) */
static void reduce_store(const QpProb *P, Red *R, QpIpmMemo *Q) {
    const int n0 = P->n, m0 = P->m, n = R->n, m = R->m;
    qp_memo_red_free(Q);
    Q->rsc = xz(n0 + 1); Q->rsr = xz(m0 + 1); Q->rz = xz(m0 + 1); Q->runused = xz(n0 + 1);
    for (int j = 0; j < n0; j++) { const double lo = P->xl[j], hi = P->xu[j]; Q->rsc[j] = fin(lo) && fin(hi) && hi - lo <= 1e-12 * (1 + fabs(lo)); }
    for (int i = 0; i < m0; i++) Q->rsr[i] = red_rsig(P->rl[i], P->ru[i]);
    {   int *rcnt = xz(sizeof(int) * (m0 + 1)); char *used = xz(n0 + 1);
        char *fxc = xz(n0 + 1); for (int t = 0; t < R->ncs; t++) fxc[R->cscol[t]] = 1;
        for (int j = 0; j < n0; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ax[p] != 0) { used[j] = 1; if (!Q->rsc[j] && !fxc[j]) rcnt[P->Ai[p]]++; }
        free(fxc);
        if (P->Hp) for (int j = 0; j < n0; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) if (P->Hx[p] != 0) { used[j] = 1; used[P->Hi[p]] = 1; }
        for (int i = 0; i < m0; i++) Q->rz[i] = rcnt[i] == 0;
        for (int j = 0; j < n0; j++) Q->runused[j] = !used[j];
        free(rcnt); free(used); }
    if (R->ncs) { Q->rncs = R->ncs; Q->rcsrow = xm(sizeof(int) * R->ncs); Q->rcscol = xm(sizeof(int) * R->ncs); Q->rcsa = xm(sizeof(double) * R->ncs);
        memcpy(Q->rcsrow, R->csrow, sizeof(int) * R->ncs); memcpy(Q->rcscol, R->cscol, sizeof(int) * R->ncs); memcpy(Q->rcsa, R->csa, sizeof(double) * R->ncs); }
    Q->rn0 = n0; Q->rm0 = m0; Q->rn = n; Q->rm = m; Q->rna0 = (size_t)P->Ap[n0]; Q->rnh0 = (size_t)(P->Hp ? P->Hp[n0] : 0);
    Q->rAp = R->Ap; Q->rAi = R->Ai; Q->rHp = R->Hp; Q->rHi = R->Hi; Q->rcol0 = R->col0; Q->rrow0 = R->row0;
    R->shared = 1; Q->rgen++; Q->rvalid = 1;
}
/* the reduction: from the model's memory when it holds this problem's (reduce_fast), else in full, and then kept when it
 * can be */
static int reduce_m(const QpProb *P, Red *R, double *fixval, double *c0_add) {
    static int on = -1; if (on < 0) { const char *e = qp_getenv("BRISK_QPREDMEMO"); on = !(e && atoi(e) == 0); }
    QpIpmMemo *Q = (on && g_qp_memo && g_qp_own && !g_qp_rowprio && P->nqc == 0 && !qp_getenv("BRISK_QPSINGLE") && !qp_getenv("BRISK_QPCOLB") && !qp_getenv("BRISK_QPGEOM") && !qp_getenv("BRISK_QPNOSCALE")) ? g_qp_memo : NULL;
    if (Q && reduce_fast(P, R, fixval, c0_add, Q)) return 0;
    const int rc = reduce(P, R, fixval, c0_add);
    if (Q) { if (rc == 0 && g_red_indep && R->ns == 0) reduce_store(P, R, Q); else if (rc == 0) qp_memo_red_free(Q); }
    return rc;
}

/* (25 October 2026, the SOCP developer) the scaling of Curtis and Reid (1972) on K = [H A'; A 0]: the column factors
 * g = log D and the row factors r = log E minimizing sum over the entries of (log|a_ij| + r_i + g_j)^2 and of
 * (log|h_jk| + g_j + g_k)^2, by conjugate gradients with the diagonal as the preconditioner. Its minimizer moves with any
 * scaling of the given rows and columns (a_ij -> s_i a_ij t_j shifts r_i by -log s_i and g_j by -log t_j), so the scaled
 * matrix does not depend on it; Ruiz's equilibration, run after it, has many fixed points and lands on one that depends on
 * the starting point (QPSCALE_GRID_40000, QP, the rows scaled by 10^U(-4, 4) and the columns by 10^U(-3, 3): 176 iterations
 * against its unscaled twin's 16, one row's residual held at 4.5e-5 of its size for 150 iterations). Applied to H and A
 * and returned in D and E; the right-hand sides, bounds and cost are scaled with Ruiz's factors after it */
static void curtis_reid(Red *R, double *D, double *E) {
    const int n = R->n, m = R->m, N = n + m;
    double *g = xz(sizeof(double) * (N + 1)), *res = xm(sizeof(double) * (N + 1)), *z = xm(sizeof(double) * (N + 1)),
           *pd = xz(sizeof(double) * (N + 1)), *q = xm(sizeof(double) * (N + 1)), *dg = xz(sizeof(double) * (N + 1)), *u = xz(sizeof(double) * (N + 1));
    /* the right-hand side -sum s_t log|a_t| and the diagonal sum s_t^2 (unknowns: columns 0..n-1, rows n..n+m-1) */
    for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { const double a = fabs(R->Hx[p]); if (a == 0) continue;
        const int k = R->Hi[p]; const double l = log(a);
        if (k == j) { g[j] -= 2 * l; dg[j] += 4; } else { g[j] -= l; g[k] -= l; dg[j] += 1; dg[k] += 1; } }
    for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const double a = fabs(R->Ax[p]); if (a == 0) continue;
        const int i = n + R->Ai[p]; const double l = log(a); g[j] -= l; g[i] -= l; dg[j] += 1; dg[i] += 1; }
    /* conjugate gradients from u = 0 (an unknown without entries stays 0) */
    double g0 = 0; for (int k = 0; k < N; k++) { res[k] = dg[k] > 0 ? g[k] : 0; g0 += res[k] * res[k]; }
    double rz = 0; for (int k = 0; k < N; k++) { z[k] = dg[k] > 0 ? res[k] / dg[k] : 0; pd[k] = z[k]; rz += res[k] * z[k]; }
    for (int it = 0; it < 500 && g0 > 0; it++) {
        for (int k = 0; k < N; k++) q[k] = 0;
        for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { if (R->Hx[p] == 0) continue; const int k = R->Hi[p];
            if (k == j) q[j] += 4 * pd[j]; else { const double v = pd[j] + pd[k]; q[j] += v; q[k] += v; } }
        for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { if (R->Ax[p] == 0) continue; const int i = n + R->Ai[p];
            const double v = pd[j] + pd[i]; q[j] += v; q[i] += v; }
        double pq = 0; for (int k = 0; k < N; k++) pq += pd[k] * q[k];
        if (!(pq > 0)) break;
        const double al = rz / pq; double rr = 0, rz2 = 0;
        for (int k = 0; k < N; k++) { u[k] += al * pd[k]; res[k] -= al * q[k]; rr += res[k] * res[k]; }
        if (rr <= 1e-12 * g0) break;
        for (int k = 0; k < N; k++) { z[k] = dg[k] > 0 ? res[k] / dg[k] : 0; rz2 += res[k] * z[k]; }
        const double be = rz2 / rz; rz = rz2;
        for (int k = 0; k < N; k++) pd[k] = z[k] + be * pd[k];
    }
    for (int j = 0; j < n; j++) D[j] = exp(fmin(fmax(u[j], -230.0), 230.0));
    for (int i = 0; i < m; i++) E[i] = exp(fmin(fmax(u[n + i], -230.0), 230.0));
    for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) R->Hx[p] *= D[j] * D[R->Hi[p]];
    for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) R->Ax[p] *= D[j] * E[R->Ai[p]];
    free(g); free(res); free(z); free(pd); free(q); free(dg); free(u);
}

/* Ruiz's equilibration of K = [H A'; A 0]: each column j of [H; A] and each row of A brought to the infinity norm 1 by
 * x = D x~ and the rows scaled by E, ten passes; then the cost scaled so that max(|c|, |diag H|) is about 1 */
static void equilibrate(Red *R, int passes) {
    const int n = R->n, m = R->m;
    R->D = xm(sizeof(double) * (n + 1)); R->E = xm(sizeof(double) * (m + 1));
    for (int j = 0; j < n; j++) R->D[j] = 1;
    for (int i = 0; i < m; i++) R->E[i] = 1;
    { static int cr = -1; if (cr < 0) { const char *e = qp_getenv("BRISK_QPGEOM"); cr = e ? atoi(e) : 0; }
      if (cr == 1 && passes > 0) curtis_reid(R, R->D, R->E);
      if (cr == 2 && passes > 0) {   /* (test) geometric-mean passes: each column of [H; A] and each row of A by 1/sqrt(min max) */
          double *lo = xm(sizeof(double) * (n + m + 1)), *hi = xm(sizeof(double) * (n + m + 1));
          for (int ps = 0; ps < 6; ps++) {
              for (int k = 0; k < n + m; k++) { lo[k] = INFINITY; hi[k] = 0; }
              for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { const double a = fabs(R->Hx[p]); if (a == 0) continue; const int k = R->Hi[p];
                  lo[j] = fmin(lo[j], a); hi[j] = fmax(hi[j], a); lo[k] = fmin(lo[k], a); hi[k] = fmax(hi[k], a); }
              for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const double a = fabs(R->Ax[p]); if (a == 0) continue; const int i = n + R->Ai[p];
                  lo[j] = fmin(lo[j], a); hi[j] = fmax(hi[j], a); lo[i] = fmin(lo[i], a); hi[i] = fmax(hi[i], a); }
              for (int k = 0; k < n + m; k++) lo[k] = hi[k] > 0 ? 1.0 / sqrt(sqrt(lo[k] * hi[k])) : 1.0;   /* (the square root: K's symmetric scaling d_j d_k) */
              for (int k = n; k < n + m; k++) lo[k] *= lo[k];   /* (a row of A by its own factor, its columns already by theirs) */
              for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) R->Hx[p] *= lo[j] * lo[R->Hi[p]];
              for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) R->Ax[p] *= lo[j] * lo[n + R->Ai[p]];
              for (int j = 0; j < n; j++) R->D[j] *= lo[j];
              for (int i = 0; i < m; i++) R->E[i] *= lo[n + i];
          }
          free(lo); free(hi);
      } }
    /* (14 November 2026, the QP developer) a persistent model's re-solve finds the passes' result in the model's memory when
     * the matrices are the ones it was computed from (their pattern and values under one key): the factors and the scaled
     * entries are copied, the same bits as computing them again. The passes were a third of the fixed cost of a re-solve
     * of a model predictive control QP (0.9 of 2.6 ms on the 40-stage mass-spring problem). */
    QpIpmMemo *Qe = g_qp_memo && passes > 0 ? g_qp_memo : NULL; uint64_t ekey = 0; int ehit = 0;
    if (Qe && R->fast) {        /* (the reduction came from the model's memory: A is the scaled one already, H is copied, no key) */
        memcpy(R->D, Qe->eD, sizeof(double) * n); memcpy(R->E, Qe->eE, sizeof(double) * m);
        memcpy(R->Hx, Qe->eHx, sizeof(double) * Qe->enh);
        ehit = 1;
    } else
    if (Qe) {
        uint64_t h[4]; qph_init(h);
        const int nm[2] = { n, m }; qph_i32(h, nm, 2);
        qph_i32(h, R->Hp, (size_t)n + 1); qph_i32(h, R->Ap, (size_t)n + 1);
        qph_i32(h, R->Hi, (size_t)R->Hp[n]); qph_f64(h, R->Hx, (size_t)R->Hp[n]);
        qph_i32(h, R->Ai, (size_t)R->Ap[n]); qph_f64(h, R->Ax, (size_t)R->Ap[n]);
        ekey = qph_end(h);
        if (Qe->ekey == ekey && Qe->en == n && Qe->em == m && Qe->enh == (size_t)R->Hp[n] && Qe->ena == (size_t)R->Ap[n] && Qe->eD) {
            memcpy(R->D, Qe->eD, sizeof(double) * n); memcpy(R->E, Qe->eE, sizeof(double) * m);
            memcpy(R->Hx, Qe->eHx, sizeof(double) * Qe->enh); memcpy(R->Ax, Qe->eAx, sizeof(double) * Qe->ena);
            ehit = 1;
        }
    }
    double *cn = NULL, *rn = NULL;
    if (!ehit) {
        /* (14 November 2026, the QP developer) one sweep over the entries a pass: the pass's factors are applied and the
         * scaled entries' norms, which the next pass starts from, are taken in the same sweep (they were two sweeps a pass,
         * with the same products and the same maxima: the same bits) */
        cn = xm(sizeof(double) * (n + 1)); rn = xm(sizeof(double) * (m + 1));
        double *fc = xm(sizeof(double) * (n + 1)), *fr = xm(sizeof(double) * (m + 1));
        /* A's part of a sweep goes over the columns on the threads from 200,000 entries, each thread with its own row
         * maxima, merged after it, and over the runs of neighbouring rows by the vector kernel where A has them (red_runs):
         * the same products and the same maxima as the entry-by-entry loop on one thread, so the same bits (the 96-mass
         * mass-spring plant of 160 stages, 7.4 million entries: 0.20 s of a 1.75 s solve before). */
        int ent_ = 1;
#ifdef _OPENMP
        if ((long)R->Ap[n] >= 200000 && !omp_in_parallel()) ent_ = omp_get_max_threads();
#endif
        double *rloc = ent_ > 1 ? xm(sizeof(double) * (size_t)ent_ * (size_t)(m + 1)) : NULL;
#define EQ_COLS(APPLY) \
                for (int j = 0; j < n; j++) { \
                    double cj = cn[j]; const double fj = (APPLY) ? fc[j] : 1.0; \
                    if (R->cr) for (int t = R->cr[j]; t < R->cr[j + 1]; t++) cj = qp_vscale_max(R->crl[t], R->Ax + R->crq[t], fj, (APPLY) ? fr + R->crr[t] : NULL, rm_ + R->crr[t], cj); \
                    else for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { \
                        const int i = R->Ai[p]; if (APPLY) R->Ax[p] *= fj * fr[i]; \
                        const double v = fabs(R->Ax[p]); \
                        if (v > cj) cj = v; \
                        if (v > rm_[i]) rm_[i] = v; \
                    } \
                    cn[j] = cj; \
                }
#define EQ_SWEEP_A(APPLY) { \
            if (ent_ > 1) { \
                _Pragma("omp parallel num_threads(ent_)") \
                { \
                    int th_ = 0; \
                    EQ_TH \
                    double *rm_ = rloc ? rloc + (size_t)th_ * (size_t)(m + 1) : rn; \
                    if (rloc) for (int i = 0; i < m; i++) rm_[i] = 0; \
                    _Pragma("omp for schedule(static)") \
                    EQ_COLS(APPLY) \
                } \
                if (rloc) for (int i = 0; i < m; i++) { double v = 0; for (int t = 0; t < ent_; t++) { const double u = rloc[(size_t)t * (size_t)(m + 1) + i]; if (u > v) v = u; } rn[i] = v; } \
            } else { double *rm_ = rn; EQ_COLS(APPLY) }      /* (one thread: no parallel construct is entered) */ \
        }
#ifdef _OPENMP
#define EQ_TH th_ = omp_get_thread_num(); if (th_ >= ent_) th_ = 0;
#else
#define EQ_TH
#endif
        for (int j = 0; j < n; j++) cn[j] = 0;
        for (int i = 0; i < m; i++) rn[i] = 0;
        for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) {
            const int i = R->Hi[p]; const double v = fabs(R->Hx[p]);
            if (v > cn[j]) cn[j] = v;
            if (v > cn[i]) cn[i] = v;
        }
        EQ_SWEEP_A(0)
        for (int it = 0; it < passes; it++) {
            double dmax = 0;
            for (int j = 0; j < n; j++) { const double d = cn[j] > 0 ? 1.0 / sqrt(cn[j]) : 1.0; fc[j] = fmin(fmax(d, 1e-4), 1e4); dmax = fmax(dmax, fabs(fc[j] - 1)); }
            for (int i = 0; i < m; i++) { const double d = rn[i] > 0 ? 1.0 / sqrt(rn[i]) : 1.0; fr[i] = fmin(fmax(d, 1e-4), 1e4); dmax = fmax(dmax, fabs(fr[i] - 1)); }
            /* apply: H := d H d, A := e A d; the norms of the result */
            for (int j = 0; j < n; j++) cn[j] = 0;
            for (int i = 0; i < m; i++) rn[i] = 0;
            for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) {
                const int i = R->Hi[p]; R->Hx[p] *= fc[j] * fc[i];
                const double v = fabs(R->Hx[p]);
                if (v > cn[j]) cn[j] = v;
                if (v > cn[i]) cn[i] = v;
            }
            EQ_SWEEP_A(1)
            for (int j = 0; j < n; j++) R->D[j] *= fc[j];
            for (int i = 0; i < m; i++) R->E[i] *= fr[i];
            if (dmax < 1e-3) break;
        }
#undef EQ_SWEEP_A
#undef EQ_COLS
#undef EQ_TH
        free(rloc);
        free(fc); free(fr);
        free(cn); free(rn); cn = rn = NULL;
        if (Qe) {
            free(Qe->eD); free(Qe->eE); free(Qe->eHx); free(Qe->eAx);
            Qe->en = n; Qe->em = m; Qe->enh = (size_t)R->Hp[n]; Qe->ena = (size_t)R->Ap[n];
            Qe->eD = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)); Qe->eE = brisk_try_malloc(sizeof(double) * ((size_t)m + 1));
            /* (27 November 2026) the scaled A is taken over, not copied: nothing writes A past this point (the rows are put
             * in the stage order before the equilibration; the test BRISK_QPCOLB, which scales it again, keeps the copy).
             * On an MPC QP of 6,448 variables a copy of 2.5 MB into new memory less on the model's first solve */
            static int colb_ = -1; if (colb_ < 0) { const char *e = qp_getenv("BRISK_QPCOLB"); colb_ = e ? atoi(e) : 0; }
            Qe->eHx = brisk_try_malloc(sizeof(double) * (Qe->enh + 1)); Qe->eAx = colb_ ? malloc(sizeof(double) * (Qe->ena + 1)) : R->Ax;
            if (Qe->eD && Qe->eE && Qe->eHx && Qe->eAx) {
                memcpy(Qe->eD, R->D, sizeof(double) * n); memcpy(Qe->eE, R->E, sizeof(double) * m);
                memcpy(Qe->eHx, R->Hx, sizeof(double) * Qe->enh); if (colb_) memcpy(Qe->eAx, R->Ax, sizeof(double) * Qe->ena); else R->axkept = 1;
                Qe->ekey = ekey;
            } else { free(Qe->eD); free(Qe->eE); free(Qe->eHx); if (colb_) free(Qe->eAx); Qe->eD = Qe->eE = Qe->eHx = Qe->eAx = NULL; Qe->ekey = 0; }
        }
    }
    if (Qe && R->shared && !R->fast && Qe->eD && Qe->ekey == ekey && ekey) Qe->egen = Qe->rgen;      /* (the kept scaling belongs to the kept reduction) */
    for (int j = 0; j < n; j++) {
        R->c[j] *= R->D[j];
        if (R->hl[j]) R->xl[j] /= R->D[j];
        if (R->hu[j]) R->xu[j] /= R->D[j];
    }
    for (int i = 0; i < m; i++) { if (fin(R->rl[i])) R->rl[i] *= R->E[i]; if (fin(R->ru[i])) R->ru[i] *= R->E[i]; }
    /* (23 October 2026, a test: BRISK_QPCOLB=1) each variable scaled by its own size, the larger of its finite bounds
     * (when above 1), then the rows equilibrated again: QPLIB_9002's bounds span 1e3 to 1e11 and its solution 0.1 to 8e9,
     * which one primal scale cannot fit */
    { static int colb = -1; if (colb < 0) { const char *e = qp_getenv("BRISK_QPCOLB"); colb = e ? atoi(e) : 0; }
      if (colb) {
        double *sc = malloc(sizeof(double) * (size_t)(n + 1)); int any = 0;
        for (int j = 0; j < n; j++) {
            double b = 0; if (R->hl[j]) b = fmax(b, fabs(R->xl[j])); if (R->hu[j]) b = fmax(b, fabs(R->xu[j]));
            sc[j] = b > 1 ? b : 1.0; any |= sc[j] != 1.0;
        }
        if (any) {
            for (int j = 0; j < n; j++) {
                const double t = sc[j];
                if (t == 1.0) continue;
                R->D[j] *= t; R->c[j] *= t; if (R->hl[j]) R->xl[j] /= t; if (R->hu[j]) R->xu[j] /= t;
                for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) R->Ax[p] *= t;
            }
            for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) R->Hx[p] *= sc[j] * sc[R->Hi[p]];
            double *rm = calloc((size_t)m + 1, sizeof(double));
            for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) rm[R->Ai[p]] = fmax(rm[R->Ai[p]], fabs(R->Ax[p]));
            for (int i = 0; i < m; i++) if (rm[i] > 0) { rm[i] = 1.0 / rm[i]; R->E[i] *= rm[i]; if (fin(R->rl[i])) R->rl[i] *= rm[i]; if (fin(R->ru[i])) R->ru[i] *= rm[i]; } else rm[i] = 1.0;
            for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) R->Ax[p] *= rm[R->Ai[p]];
            free(rm);
        }
        free(sc);
      } }
    /* the size of the primal variables (22 October 2026): x = bs x^ with bs the largest right-hand side of a row (the
     * bounds when no row has one), so that the scaled problem's right-hand sides and its solution are of order one.
     * The matrix scaling leaves the solution's size alone; on QSHELL (right-hand sides 5e4, a solution up to 3e5) the
     * iterates moved by 1e5-1e6 a step, and the regularization's error rho |dx| in the dual residual was 1e-2 a step */
    /* (22 October 2026) and not beyond the variables' own bounds, the direct evidence of their size: BOYD2's nine right-hand
     * sides reach 2.2e11 while every variable lies in [0, 0.1]; scaled by 2e7, the bounds were 5e-9, the cost scale
     * 2.5e-15, and the iteration ended at a gap of 0.14 with mu at 1e-21. b_s = max(1, min(the largest right-hand side,
     * the largest finite bound)) */
    double bm = 0, bb = 0; int anyb = 0;
    for (int i = 0; i < m; i++) { if (fin(R->rl[i])) bm = fmax(bm, fabs(R->rl[i])); if (fin(R->ru[i])) bm = fmax(bm, fabs(R->ru[i])); }
    for (int j = 0; j < n; j++) { if (R->hl[j]) { bb = fmax(bb, fabs(R->xl[j])); anyb = 1; } if (R->hu[j]) { bb = fmax(bb, fabs(R->xu[j])); anyb = 1; } }
    static int bsr = -1; if (bsr < 0) { const char *e = qp_getenv("BRISK_QPBSRULE"); bsr = e ? atoi(e) : 0; }   /* (0, the default: the right-hand sides; tests: 1 and the bounds, 2 and the minimizer's size -- on the 138 Maros-Meszaros QPs 2,382 -> 2,681 iterations, the LP-like ones lost most: QSHARE1B 18 -> 56, POWELL20 30 -> 88; BOYD1 39 -> 19) */
    if (bm == 0) bm = bb; else if (anyb && bsr >= 1) bm = fmin(bm, bb);
    /* and not beyond the size of the unconstrained minimizer, max|c| / max H_jj (H != 0): scaling x by b_s multiplies H by
     * b_s^2 (QPLIB_9002: bounds to 3.4e8, b_s at its cap 1e8, and the cost scale fell to 1e-16) */
    {   double cm = 0, hm = 0;
        for (int j = 0; j < n; j++) cm = fmax(cm, fabs(R->c[j]));
        for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] == j) hm = fmax(hm, fabs(R->Hx[p]));
        if (bsr >= 2 && hm > 0 && bm > 0) bm = fmin(bm, fmax(1.0, cm / hm)); }
    { static int bon = -1; if (bon < 0) { const char *e = qp_getenv("BRISK_QPBSCALE"); bon = e ? atoi(e) : 1; } if (!bon) bm = 0; }
    R->bs = bm > 1 ? fmin(bm, 1e8) : 1.0;
    if (R->bs != 1) {
        for (int j = 0; j < n; j++) { if (R->hl[j]) R->xl[j] /= R->bs; if (R->hu[j]) R->xu[j] /= R->bs; R->c[j] *= R->bs; }
        for (int i = 0; i < m; i++) { if (fin(R->rl[i])) R->rl[i] /= R->bs; if (fin(R->ru[i])) R->ru[i] /= R->bs; }
        for (int p = 0; p < R->Hp[n]; p++) R->Hx[p] *= R->bs * R->bs;
    }
    /* the cost */
    double cm = 0, hm = 0;
    for (int j = 0; j < n; j++) cm = fmax(cm, fabs(R->c[j]));
    for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] == j) hm = fmax(hm, fabs(R->Hx[p]));
    { static int csr = -1; if (csr < 0) { const char *e = qp_getenv("BRISK_QPCSRULE"); csr = e ? atoi(e) : 1; }
      if (csr == 1) {   /* (the default from 22 October 2026; 0: the largest entry) H's size as the mean of its columns' largest entries, as OSQP's cost scaling: on the 288 QPs it keeps BOYD2 and QPCBOEI2 */
          double *cn2 = calloc((size_t)n, sizeof(double)), sm = 0;
          for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { double a = fabs(R->Hx[p]); int i = R->Hi[p]; cn2[j] = fmax(cn2[j], a); cn2[i] = fmax(cn2[i], a); }
          for (int j = 0; j < n; j++) sm += cn2[j];
          hm = n ? sm / n : 0; free(cn2);
      } }
    double s = fmax(cm, hm); R->cs = s > 0 ? 1.0 / fmax(s, 1e-6) : 1.0;
    if (R->cs > 1e6) R->cs = 1e6;
    for (int j = 0; j < n; j++) R->c[j] *= R->cs;
    for (int p = 0; p < R->Hp[n]; p++) R->Hx[p] *= R->cs;
    free(cn); free(rn);
}

/* the iteration's state and work */
typedef struct {
    Red *R;
    int n, m, N;
    SChol *K;
    int lk_only; double lk_fl, lk_nz;       /* (15 November 2026) lk was built from AMD's order alone, without the shared analysis (K is NULL): its flops and entries */
    int lk_const;                           /* lk's value array holds H's and A's entries (they do not change within a solve and its factorization leaves them) */
    int lk_want;                            /* the rule for lk holds for the analysis in K; lk is built at K's first factorization */
    SChol *rt_S; int rt_lev;                /* (ISSUES 890) the analysis whose route was chosen, and the route (qp_schol_factor) */
    int b1;                                 /* (the trial for ISSUES 890, BRISK_QPBLAS1) 0: the library's own threads; 1: the library on one thread, the factorization's tiles; 2: and the dense forming and the solves by tiles; 3: and the factorization by its tree code */
    QpLdl *lm;                              /* (15 November 2026) the same for the normal equations M (no dense columns kept as unknowns); the offsets of M's entries are then its own */
    QpLdl *lk;                              /* (15 November 2026) the column-by-column factorization of K for a very sparse factor (qpldl.c); the offsets below are then its own */
    size_t *offHd, *offH, *offA, *offR;   /* value offsets: H's diagonal (per column), H's entries, A's entries, rows' diagonal */
    signed char *sgn;
    double rho, delta, rho_ref, delta_ref, delta_ineq, delta_ineq_ref;   /* (delta_ineq: on the inequality rows) */
    double tol;                             /* the stop's tolerance (the refinement's floor, BRISK_QPREFINE=3) */
    double rf_du, rf_pr, rf_gap;            /* the refinement's targets (BRISK_QPREFINE=3): dual and primal equations, gap */
    double rf_fl_du, rf_fl_pr, rf_fl_gap, rf_pr_it, rf_du_it;   /* (BRISK_QPRFNEXT) the targets' floors; the iteration's targets before the corrector's factor */
    int fullref;                            /* the full refinement from here on (the targets' progress stalled) */
    double e_prev;                          /* the last iteration's largest error on the problem as given */
    double e1_prev;                         /* (and its primal error) */
    int prtight;                            /* the primal equations' refinement target a tenth of the present residual, not looser */
    int nundo, rmu_hold;                    /* (BRISK_QPUNDO) steps undone; iterations the regularization stays raised */
    int redo;                               /* (23 October 2026) this iteration repeats an undone step (the stall rule skips it) */
    double epr_prev;                        /* the last iteration's scaled primal residual */
    double mu_p1, mu_p2;                    /* the complementarity at this iteration's start and at the one before */
    int nstall;                             /* the consecutive iterations whose step was short and did not reduce the complementarity */
    int stall_last;                         /* the last step was taken with the centring weight above 1 */
    int stall_bad, stall_off;               /* such steps in a row that went nowhere; the rule given up for this solve */
    int refmu;                              /* (BRISK_QPREFMU) the targets in the neighbourhood; 0 once the progress stalled */
    double rpn_prev, rdn_prev, rpn0, rdn0, mu0;   /* (BRISK_QPREFMU) the last iteration's and the start's residuals (scaled units, absolute) and the start's mu */
    double *x, *y, *s, *tl, *tu, *zl, *zu, *wl, *wu, *vl, *vu;
    double *dx, *dy, *ds, *dtl, *dtu, *dzl, *dzu, *dwl, *dwu, *dvl, *dvu;
    double *rd, *rs, *rp, *rtl, *rtu, *rwl, *rwu;
    double *ctl, *ctu, *cwl, *cwu;          /* the complementarity right-hand sides */
    double *Dx, *Ds, *Hdiag;
    double *rhs, *sol, *res, *work, *tmp, *hx;
    double *gV, *gZ;                        /* (BRISK_QPGMRES) the Krylov basis, (gm + 1) N, and its preconditioned vectors, gm N, allocated at the first use */
    double *sv;                             /* a copy of the direction and of its complementarity right-hand sides */
    int nfact, nsolve, nref, ncorr;
    double tfact, tsolve;                   /* seconds in the factorizations and in the solves (with the refinement) */
    int kcorr;                              /* Gondzio's correctors at most per iteration */
    /* the normal equations (H diagonal): M = A diag(d) A' + E, d_j = 1 / (H_jj + Dx_j (+ rho for a column with neither)), E the
     * inequality rows' Ds^-1 (0 on the equality rows) */
    SChol *M; size_t *offMd, *offMp; int *mpst; double *dne;
    int dasm, wdc, dsort; double *Md, *Wd; size_t *dmo, *dmi, ndm;   /* M by dsyrk on dense panels of A D^1/2 (wdc columns, Wd) into a dense Md; dmo: the places of its entries below the diagonal, by columns */
    int *grp, *grq, *grj, *gmp, *gmk; size_t *gmo; double *gw; double *gwt, gwork, tform;   /* (1 November 2026) the threads' dense rows, the assembly's products, its time */   /* M formed row by row: A's sparse part by rows (grp, grq: CSC positions), M's entries below the diagonal by rows (gmp, gmk) and their places in the factor (gmo), a dense row (gw) */
    int nerho;                              /* rho on every column of the normal equations (after a breakdown) */
    /* (22 October 2026) the dense columns kept as unknowns: [M_s A_d; A_d' -D_d^-1] (dy; dx_d), M_s from the sparse
     * columns; offsets of A_d's entries (by A's index) and of the dense unknowns' diagonals */
    int nd, *dcol; char *isd; size_t *offAd, *offDd;
    SChol *Kspare;                          /* the augmented system's analysis, kept for a breakdown of the normal equations */
    double *sx[11];                         /* the iterate before the last step (x, tl, tu, zl, zu; y, s, wl, wu, vl, vu) */
    double *kd[15];                         /* the direction kept while a corrector is tried (dx, dtl, dtu, dzl, dzu, ctl, ctu; dy, ds, dwl, dwu, dvl, dvu, cwl, cwu) */
    /* (24 October 2026) the normal equations solved by conjugate gradients, preconditioned by their spanning tree (pcg = 1:
     * every column of A has at most two entries and no factor fits; ne_pcg_*) */
    int pcg, *tord, *tpar, *tcol, *ecol, *uf; double *tL, *tD, *tE, *tw, *cgw; long ncg;
    double cg_tf_lost;      /* (the factor's work an iteration, by its ordering's counts, against which the trial before the analysis lost; 0: none) */
    double astep;           /* (the step to the boundary of the direction last formed, found by direction_) */
    int *p2i; double *p2a;  /* (A by its columns' pairs (row, value), when every column has one or two entries: ipm_pairs) */
    /* (14 November 2026, the QP developer) the stage-wise factorization of the same system on dense blocks (qpstage.c),
     * in place of K and M; sd, se: the columns' and the rows' diagonal terms handed to it */
    QpStage *stg; double *sd, *se;
    QpStageNe *sne;                         /* the normal equations by stage, in place of M (H diagonal) */
    int sne_memo;                           /* sne belongs to the persistent model's memory (not freed with the solve) */
    int nineq;                              /* the number of inequality rows */
    /* (14 November 2026) the check of a solve against the reference matrix: chk_first, the next solve is the first with
     * its factorization; chk_skip, that first solve's residual was a thousand times below the refinement's targets, so
     * the later solves with the same factorization are not checked */
    int chk_first, chk_skip;
    int chk_far, chk_fareq;                 /* that first solve's residual was a millionth of the targets at most (fareq: in the two equation sets): a residual that grows is not the solves' doing */
    int nepred_done;                        /* the normal equations' foreseen breakdown tested positive once (see the step's prediction) */
    int tau_off, long_bad, long_last;   /* (the cold rule's long steps ended; no long step again in this solve; the last step a long one) */                            /* the step fraction's long steps ended for the solve (the complementarity rose) */
    int corr_pay; double fsratio;           /* (BRISK_QPCORR=-3) a corrector tried when its best case pays; the factorization's work in solves */
    /* (15 November 2026, the QP developer) the Newton systems by conjugate gradients, preconditioned by the same system with
     * H replaced by its diagonal (hpc_solve): hpc, in use (K is then the preconditioner's analysis); hpc_in, the solve asked
     * of kbase is the preconditioner's; hpc_bad, a solve broke down or reached its cap; hpc_main, the solve is a direction's
     * (the refinement's targets end it); hpc_its, the iterations since the last factorization, hpc_tot in all; hpc_wit, the
     * entries one iteration touches; hpc_dflops, the full factorization's flops; hpc_cap, a solve's iterations at most;
     * Kfull, the full system's analysis, kept for the return to the factorization; hw, four vectors */
    int hpc, hpc_in, hpc_bad, hpc_main, hpc_cap, hpc_verbose, hpc_eq; long hpc_its, hpc_tot, hpc_nsol; double hpc_wit, hpc_dflops, hpc_fsr; SChol *Kfull; double *hw;
    int *hfp, *hfi; double *hfx;            /* (with hpc) H's entries off its diagonal by rows, both triangles: kmul's product with H by rows, on the threads */
    /* (15 November 2026, the QP developer; a trial, BRISK_QPPROX=1) the regularization as the terms of a proximal method of
     * multipliers, PIQP's rules: the factored matrix is the reference matrix (no refinement), the right-hand sides carry
     * rho (x - pxi) and delta (plam - y), the centres pxi and plam move when the dual and the primal residual fall;
     * px_rd, px_rp, px_mu: the last iteration's residuals and mu; px_lim: the floor of rho and delta; px_nx, px_ny: the
     * iterations without a move of each centre; px_cd, px_cp: the dual and the primal residual meet the tolerance */
    int prox, px_nx, px_ny, px_cd, px_cp; double *pxi, *plam, px_rd, px_rp, px_mu, px_lim;
    double cgam, cgsum; int cgn;            /* (BRISK_QPCORR=-4) the share of the hoped lengthening that the correctors of this solve have given: its estimate, the sum, the count */
} Ipm;

/* (28 November 2026, the QP developer) The iterate's and the direction's saved copies are exchanged with the live arrays
 * rather than copied: the step writes the new iterate from the saved one, and a corrector writes its targets from the
 * saved direction's; a corrector that is not taken exchanges them back. The same arithmetic, so the same bits; the
 * copies were 11 + 2 x 15 vectors an iteration (ISO_100000, QP, 200,000 rows and columns: about 30 MB an iteration). An
 * undo copies the saved iterate back, so that it can be restored again. */
static void state_slots(Ipm *I, double ***p) {
    p[0] = &I->x; p[1] = &I->tl; p[2] = &I->tu; p[3] = &I->zl; p[4] = &I->zu;
    p[5] = &I->y; p[6] = &I->s; p[7] = &I->wl; p[8] = &I->wu; p[9] = &I->vl; p[10] = &I->vu;
}
/* the iterate's arrays exchanged with the saved copy's (allocated at the first save; the entries a step does not write
 * are copied, so the live arrays hold what an in-place step leaves) */
static void state_swap(Ipm *I) {
    double **p[11]; state_slots(I, p);
    for (int k = 0; k < 11; k++) {
        if (!I->sx[k]) I->sx[k] = xz(sizeof(double) * ((size_t)(k < 5 ? I->n : I->m) + 1));
        double *t = *p[k]; *p[k] = I->sx[k]; I->sx[k] = t;
    }
}
/* the saved iterate copied back (an undo) */
static void state_restore(Ipm *I) {
    double **p[11]; state_slots(I, p);
    for (int k = 0; k < 11; k++) if (I->sx[k]) memcpy(*p[k], I->sx[k], sizeof(double) * (size_t)(k < 5 ? I->n : I->m));
}
/* the direction's arrays exchanged with the kept copy's */
static void dir_swap(Ipm *I) {
    double **p[] = { &I->dx, &I->dtl, &I->dtu, &I->dzl, &I->dzu, &I->ctl, &I->ctu, &I->dy, &I->ds, &I->dwl, &I->dwu, &I->dvl, &I->dvu, &I->cwl, &I->cwu };
    for (int k = 0; k < 15; k++) { double *t = *p[k]; *p[k] = I->kd[k]; I->kd[k] = t; }
}

/* (24 October 2026, the SOCP developer) the factor computed in place over the assembled values (BRISK_QPINPLACE=0: on a
 * copy, as before): the copy is the size of the factor (QPLIB_8547, QP: 1.1 GB); its fill positions then hold the last
 * factor, so the values are zeroed before they are filled again (a memset in place of the copy's memcpy). With the
 * normal equations' tiny-pivot rule, sparsechol.c saves the original diagonals the rule reads */
static double *qp_values(SChol *S) {
    static int on = -1; if (on < 0) { const char *e = qp_getenv("BRISK_QPINPLACE"); on = e ? atoi(e) : 1; }
    if (on) { schol_set_inplace(S, 1); if (schol_inplace(S)) schol_zero(S); }
    return schol_values(S);
}
/* (24 October 2026, the SOCP developer) the normal equations M = A D A' + E of a problem whose columns of A have at most
 * two entries each (a network's node-arc incidence matrix, scaled: the rows are nodes, a column of two entries an arc), when
 * no factor of M or of the augmented system fits in memory (QFLOW_100000, QP: a flow on a random graph, whose factor fills
 * at any order). M is the weighted graph matrix of the arcs; it is solved by conjugate gradients preconditioned by T, the
 * same matrix on a spanning forest of maximum weight (the arc j's weight d_j |a_ij a_kj|) together with the diagonal of the
 * columns of one entry and of E: a tree's matrix factors without fill, so T is factored and solved in linear time; as the
 * iterates approach a vertex the weights of the basic arcs dominate and T approaches M (the network interior-point methods
 * of Resende and Veiga, 1993, and Portugal, Resende, Veiga and Judice, 2000). A component of the forest whose matrix is
 * singular (no diagonal term: the rows of a connected network without a slack are dependent) has its root's pivot set to
 * its largest weight, so that T is positive definite; M's null vector there is in the kernel of A', and the iterations,
 * started from 0 with a right-hand side in M's range, stay in that range. The method's refinement (GMRES on the whole system
 * with the solve as its preconditioner, the preconditioned vectors kept) corrects the inexact solves. */
static const double *qp_cg_w;      /* (the weights qsort compares) */
static int g_cgprec = -1;            /* (BRISK_QPCGPREC, a test: 1 the diagonal of M instead of the tree, 2 the tree over M's diagonal) */
static int qp_cg_cmp(const void *a, const void *b) {
    const int i = *(const int *)a, j = *(const int *)b;
    if (qp_cg_w[i] != qp_cg_w[j]) return qp_cg_w[i] > qp_cg_w[j] ? -1 : 1;
    return i - j;
}
static int uf_root(int *uf, int i) { while (uf[i] != i) { uf[i] = uf[uf[i]]; i = uf[i]; } return i; }
/* T for the current weights: the forest by Kruskal's rule (the arcs by decreasing weight, ties by index), then its LDL'
 * from the leaves (I->tord: the rows, each after its children; tpar the parent row, tcol the arc to it) */
static void ne_pcg_factor(Ipm *I) {
    Red *R = I->R; const int n = I->n, m = I->m;
    { static int all = -1; if (all < 0) { const char *e = qp_getenv("BRISK_QPNERHO"); all = e ? atoi(e) : 0; }
      for (int j = 0; j < n; j++) { const double dd = I->Hdiag[j] + I->Dx[j]; I->dne[j] = (all || I->nerho) ? 1.0 / (dd + I->rho) : 1.0 / (dd > 0 ? dd : I->rho); } }
    for (int i = 0; i < m; i++) I->tE[i] = R->eq[i] ? 0.0 : 1.0 / I->Ds[i];
    /* T's diagonal: E, the columns of one entry */
    double *g = I->tD; for (int i = 0; i < m; i++) g[i] = I->tE[i];
    int na = 0;
    for (int j = 0; j < n; j++) {
        const int c = R->Ap[j + 1] - R->Ap[j];
        if (c == 1) { const int p = R->Ap[j]; g[R->Ai[p]] += I->dne[j] * R->Ax[p] * R->Ax[p]; }
        else if (c == 2) { const int p = R->Ap[j]; I->tw[j] = I->dne[j] * fabs(R->Ax[p] * R->Ax[p + 1]); I->ecol[na++] = j; }
    }
    {   double *dm = I->tw + n; for (int i = 0; i < m; i++) dm[i] = I->tE[i];
        for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) dm[R->Ai[p]] += I->dne[j] * R->Ax[p] * R->Ax[p];
        for (int i = 0; i < m; i++) if (!(dm[i] > 0)) dm[i] = 1.0; }
    qp_cg_w = I->tw; qsort(I->ecol, (size_t)na, sizeof(int), qp_cg_cmp);
    for (int i = 0; i < m; i++) I->uf[i] = i;
    /* the forest's adjacency: each row's tree arcs (at most m - 1 of them), as a list per row */
    int *deg = calloc((size_t)m + 1, sizeof(int)), *tarc = malloc(sizeof(int) * ((size_t)m + 1)), nt = 0;
    for (int t = 0; t < na; t++) {
        const int j = I->ecol[t], p = R->Ap[j], a = uf_root(I->uf, R->Ai[p]), b = uf_root(I->uf, R->Ai[p + 1]);
        if (a == b) continue;
        I->uf[a] = b; tarc[nt++] = j; deg[R->Ai[p]]++; deg[R->Ai[p + 1]]++;
    }
    int *st = malloc(sizeof(int) * ((size_t)m + 2)); st[0] = 0; for (int i = 0; i < m; i++) st[i + 1] = st[i] + deg[i];
    int *adj = malloc(sizeof(int) * (2 * (size_t)nt + 1)); for (int i = 0; i < m; i++) deg[i] = st[i];
    for (int t = 0; t < nt; t++) { const int j = tarc[t], p = R->Ap[j]; adj[deg[R->Ai[p]]++] = j; adj[deg[R->Ai[p + 1]]++] = j; }
    /* breadth first from each component's first row: tord the visiting order (a parent before its children) */
    for (int i = 0; i < m; i++) I->tpar[i] = -2;
    int qh = 0, qt = 0;
    for (int r = 0; r < m; r++) {
        if (I->tpar[r] != -2) continue;
        I->tpar[r] = -1; I->tcol[r] = -1; I->tord[qt++] = r;
        while (qh < qt) {
            const int i = I->tord[qh++];
            for (int q = st[i]; q < st[i + 1]; q++) {
                const int j = adj[q], p = R->Ap[j], k = R->Ai[p] == i ? R->Ai[p + 1] : R->Ai[p];
                if (I->tpar[k] != -2) continue;
                I->tpar[k] = i; I->tcol[k] = j; I->tord[qt++] = k;
            }
        }
    }
    free(deg); free(tarc); free(st); free(adj);
    /* the tree arcs' terms in T: T_ii += w a_i^2, T_pp += w a_p^2, T_ip = w a_i a_p; then the elimination, children first */
    for (int i = 0; i < m; i++) {
        const int j = I->tcol[i]; if (j < 0) { I->tL[i] = 0; continue; }
        const int p = R->Ap[j]; const double ai = R->Ai[p] == i ? R->Ax[p] : R->Ax[p + 1], ap = R->Ai[p] == i ? R->Ax[p + 1] : R->Ax[p];
        g[i] += I->dne[j] * ai * ai; g[I->tpar[i]] += I->dne[j] * ap * ap; I->tL[i] = I->dne[j] * ai * ap;   /* (T_ip for now) */
    }
    /* (BRISK_QPCGPREC=2, a test) the tree's off-diagonal entries over M's whole diagonal */
    if (g_cgprec < 0) { const char *e = qp_getenv("BRISK_QPCGPREC"); g_cgprec = e ? atoi(e) : 2; }
    if (g_cgprec == 2) for (int i = 0; i < m; i++) g[i] = I->tw[n + i];
    /* each component's largest diagonal, for a singular component's root */
    double *cmax = I->cgw; for (int i = 0; i < m; i++) cmax[i] = 0;
    for (int t = m - 1; t >= 0; t--) {
        const int i = I->tord[t], pr = I->tpar[i];
        cmax[i] = fmax(cmax[i], g[i]);
        if (pr < 0) { if (!(g[i] > 1e-14 * cmax[i])) g[i] = cmax[i] > 0 ? cmax[i] : 1.0; continue; }
        cmax[pr] = fmax(cmax[pr], cmax[i]);
        const double l = I->tL[i] / g[i];
        g[pr] -= l * I->tL[i]; I->tL[i] = l;        /* (tD = g holds the pivots, tL the multipliers L_pi) */
    }
}
/* z = T^-1 r: L D L' with L's entry L_pi below each row i's parent */
static void ne_pcg_tsolve(const Ipm *I, const double *r, double *z) {
    const int m = I->m;
    if (g_cgprec < 0) { const char *e = qp_getenv("BRISK_QPCGPREC"); g_cgprec = e ? atoi(e) : 2; }
    if (g_cgprec == 1) { for (int i = 0; i < m; i++) z[i] = r[i] / I->tw[I->n + i]; return; }
    memcpy(z, r, sizeof(double) * m);
    for (int t = m - 1; t >= 0; t--) { const int i = I->tord[t], p = I->tpar[i]; if (p >= 0) z[p] -= I->tL[i] * z[i]; }
    for (int i = 0; i < m; i++) z[i] /= I->tD[i];
    for (int t = 0; t < m; t++) { const int i = I->tord[t], p = I->tpar[i]; if (p >= 0) z[i] -= I->tL[i] * z[p]; }
}
/* y = M v = A diag(dne) A' v + E v */
static void ne_pcg_mul(const Ipm *I, const double *v, double *y) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    for (int i = 0; i < m; i++) y[i] = I->tE[i] * v[i];
    for (int j = 0; j < n; j++) {
        double t = 0; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) t += R->Ax[p] * v[R->Ai[p]];
        t *= I->dne[j];
        for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) y[R->Ai[p]] += R->Ax[p] * t;
    }
}
/* x = M^-1 b by preconditioned conjugate gradients from 0, in place on b; to a relative residual of BRISK_QPCGTOL (1e-10)
 * or 500 iterations */
static void ne_pcg_solve_n(Ipm *I, double *b, int cap);
static void ne_pcg_solve(Ipm *I, double *b) { ne_pcg_solve_n(I, b, 0); }
/* (cap > 0: at most cap iterations, the trial of the choice below) */
static void ne_pcg_solve_n(Ipm *I, double *b, int cap) {
    const int m = I->m;
    double *x = I->cgw, *r = x + m, *z = r + m, *p = z + m, *q = p + m;
    static double tol = -1; static int maxit = -1;
    if (tol < 0) { const char *e = qp_getenv("BRISK_QPCGTOL"); tol = e ? atof(e) : 1e-10; e = qp_getenv("BRISK_QPCGMAX"); maxit = e ? atoi(e) : 500; }
    double bn = 0; for (int i = 0; i < m; i++) { x[i] = 0; r[i] = b[i]; bn += b[i] * b[i]; }
    bn = sqrt(bn);
    if (!(bn > 0)) return;
    ne_pcg_tsolve(I, r, z);
    double rz = 0; for (int i = 0; i < m; i++) { p[i] = z[i]; rz += r[i] * z[i]; }
    int it = 0;
    const int mx = cap > 0 && cap < maxit ? cap : maxit;
    for (; it < mx; it++) {
        ne_pcg_mul(I, p, q);
        double pq = 0; for (int i = 0; i < m; i++) pq += p[i] * q[i];
        if (!(pq > 0)) break;
        const double a = rz / pq;
        double rn = 0; for (int i = 0; i < m; i++) { x[i] += a * p[i]; r[i] -= a * q[i]; rn += r[i] * r[i]; }
        if (sqrt(rn) <= tol * bn) { it++; break; }
        ne_pcg_tsolve(I, r, z);
        double rz2 = 0; for (int i = 0; i < m; i++) rz2 += r[i] * z[i];
        const double be = rz2 / rz; rz = rz2;
        for (int i = 0; i < m; i++) p[i] = z[i] + be * p[i];
    }
    I->ncg += it;
    if (qp_getenv("BRISK_QPCGDBG")) qp_printf("       [cg %d iterations]\n", it);
    memcpy(b, x, sizeof(double) * m);
}
/* the method's arrays for the conjugate gradients (every column of A at most two entries: 1, else 0) */
static int ne_pcg_setup(Ipm *I) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    for (int j = 0; j < n; j++) if (R->Ap[j + 1] - R->Ap[j] > 2) return 0;
    I->pcg = 1; I->nd = 0;
    I->tord = xm(sizeof(int) * (m + 1)); I->tpar = xm(sizeof(int) * (m + 1)); I->tcol = xm(sizeof(int) * (m + 1)); I->uf = xm(sizeof(int) * (m + 1));
    I->ecol = xm(sizeof(int) * (n + 1)); I->tL = xm(sizeof(double) * (m + 1)); I->tD = xm(sizeof(double) * (m + 1)); I->tE = xm(sizeof(double) * (m + 1));
    I->tw = xm(sizeof(double) * ((size_t)n + m + 1)); I->cgw = xm(sizeof(double) * (5 * (size_t)m + 1));
    if (!I->dne) I->dne = xm(sizeof(double) * (n + 1));
    return 1;
}
/* the conjugate gradients' trial on the start's system (Dx = Ds = 1, as the start sets them): s solves an iteration of k
 * conjugate-gradient iterations of 4 nnz(A) + 2 n + 20 m each, the solves at 1e9 a second (memory-bound); k from one solve
 * of the start's right-hand side, stopped where the conjugate gradients can no longer win against the factor's work tf an
 * iteration (its cost then stays below 1/s of tf). Returns the conjugate gradients' work an iteration, k in *kout */
static double ne_pcg_trial(Ipm *I, double sv, double tf, double *kout) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    ne_pcg_factor(I);
    double *r2 = I->tmp;              /* the start's right-hand side in the normal equations' form */
    for (int i = 0; i < m; i++) { const double lo = R->rl[i], hi = R->ru[i]; r2[i] = R->eq[i] ? lo : (fin(lo) && fin(hi)) ? 0.5 * (lo + hi) : fin(lo) ? lo : hi; }
    for (int j = 0; j < n; j++) { const double t = I->dne[j] * R->c[j]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) r2[R->Ai[p]] += R->Ax[p] * t; }
    const double cit = (4.0 * (double)R->Ap[n] + 2.0 * n + 20.0 * m) / 1e9;
    /* (the trial stops where the conjugate gradients can no longer win: its cost stays below a fifth of the factor's
     * work an iteration) */
    const int kcap = (int)fmin(1e9, tf / (sv * cit)) + 1;
    const long k0 = I->ncg; ne_pcg_solve_n(I, r2, kcap); const double k = (double)(I->ncg - k0); I->ncg = k0;
    *kout = k;
    return sv * fmax(k, 1.0) * cit;
}
static void ne_pcg_drop(Ipm *I) {
    I->pcg = 0;
    free(I->tord); free(I->tpar); free(I->tcol); free(I->ecol); free(I->uf); free(I->tL); free(I->tD); free(I->tE); free(I->tw); free(I->cgw);
    I->tord = I->tpar = I->tcol = I->ecol = I->uf = NULL; I->tL = I->tD = I->tE = I->tw = I->cgw = NULL;
}
/* (28 November 2026, the QP developer) The same comparison before any analysis of the factor, when every column of A has at
 * most two entries and M's factor already exceeds twice the augmented system's own entries: M's factor's work by AMD's
 * counts (its ordering and the column counts, without the factor's structure: 0.63 s on QFLOW_100000, QP). There the
 * analyses took 155 s and the comparison after them chose the conjugate gradients (0.77 s an iteration against the
 * factor's 1,630 s): the factor's 1.06e9 entries fitted 1 % under the cap that the memory sets (12 bytes an entry), so
 * whether the analyses ran, 20 s or 167 s a solve, depended on the machine's memory. The conjugate gradients are taken
 * when they cost less than AMD's factor; otherwise everything as before (the analyses, and the comparison after them).
 * Counts only: the same choice on every run and at every thread count (BRISK_QPCGEARLY=0: off) */
/* M's pattern from row i0 on, one thread, after a count stopped at its cap (the rows before i0 counted, the dense columns
   not): the count goes on until tn reaches cap (returns 1: M beyond it, its lists not built); else the dense columns are
   added and the lists built as in the pattern's own passes (returns 0) */
static int ne_pattern_rest(const Red *R, int m, int mm, const int *dpos, const int *rp, const int *rj, int *mk, int *dg,
                           int i0, long cap, long *tn, int ***nbo, int **plo) {
    const int n = R->n; long t = *tn;
    for (int i = i0; i < m; i++) { mk[i] = i; for (int q = rp[i]; q < rp[i + 1]; q++) { const int j = rj[q]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int k = R->Ai[p]; if (mk[k] != i) { mk[k] = i; dg[i]++; } } } t += dg[i]; if (t >= cap) { *tn = t; return 1; } }
    for (int j = 0; j < n; j++) if (dpos[j] >= 0) { const int c = R->Ap[j + 1] - R->Ap[j]; dg[dpos[j]] += c; t += 2 * c; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) dg[R->Ai[p]]++; }
    *tn = t; if (t >= cap) return 1;
    int **nb = xm(sizeof(int *) * (mm + 1)), *pl = xm(sizeof(int) * (t + 1));
    { long o = 0; for (int i = 0; i < mm; i++) { nb[i] = pl + o; o += dg[i]; dg[i] = 0; } for (int i = 0; i < m; i++) mk[i] = -1; }
    for (int i = 0; i < m; i++) { mk[i] = i; for (int q = rp[i]; q < rp[i + 1]; q++) { const int j = rj[q]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int k = R->Ai[p]; if (mk[k] != i) { mk[k] = i; nb[i][dg[i]++] = k; } } } }
    for (int j = 0; j < n; j++) if (dpos[j] >= 0) { const int d = dpos[j]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int i = R->Ai[p]; nb[d][dg[d]++] = i; nb[i][dg[i]++] = d; } }
    *nbo = nb; *plo = pl; return 0;
}

static int qp_cg_before_analysis(Ipm *I, int mm, const int *dg, int *const *nb, int verbose) {
    static int on = -1; if (on < 0) { const char *e = qp_getenv("BRISK_QPCGEARLY"); on = !(e && atoi(e) == 0); }
    const Red *R = I->R; const int n = I->n, m = I->m;
    if (!on || mm != m) return 0;
    for (int j = 0; j < n; j++) if (R->Ap[j + 1] - R->Ap[j] > 2) return 0;
    int schol_amd_estimate_cap(int m, const int *deg, int *const *nbr, const volatile double *cap, double *flops_out, double *nnz_out);
    double fl = 0, nz = 0;
    if (schol_amd_estimate_cap(mm, dg, nb, NULL, &fl, &nz) != 0) return 0;
    const double sv = 5.0;            /* (2 + the 3 correctors every route starts with) */
    const double tf = fl / 2e10 + sv * 4.0 * nz / 1e9;
    const int nd0 = I->nd;
    if (!ne_pcg_setup(I)) return 0;
    for (int j = 0; j < n; j++) I->Dx[j] = 1.0;
    for (int i = 0; i < m; i++) I->Ds[i] = 1.0;
    double k = 0; const double tc = ne_pcg_trial(I, sv, tf, &k);
    if (verbose >= 2) qp_printf("  the normal equations before their analysis: the factor's work an iteration %.3g s by its ordering's counts, the conjugate gradients' %.3g s (%.0f iterations a solve)\n", tf, tc, k);
    if (tc < tf) {
        if (verbose) qp_printf("normal equations: by conjugate gradients preconditioned by the spanning tree of the columns' weights over\n"
                               "  the matrix's diagonal (every column has at most two entries), less work an iteration than the factor\n");
        return 1;
    }
    ne_pcg_drop(I); I->nd = nd0; I->cg_tf_lost = tf;
    return 0;
}

/* the factored matrix's values for the current Dx, Ds */
/* the shared factorization; under the trial's level 3 by its tree code with the team of its tiles (the SOCP solver's
 * route: one thread for the tree, so that the large nodes' fixed tiles take the threads) */
static int qp_schol_factor(Ipm *I, SChol *S) {
    /* (15 November 2026, ISSUES 890) The route, by the analysis alone, so that the result does not depend on the thread
     * count; with the library on one thread, the factorization's own threads are all its parallelism. r = flops / U is the
     * work per update of one supernode by another (schol_nupdates): how concentrated the work is.
     *   r >= 1e5 (a few large dense blocks hold the work): the tree-ordered code on one thread, whose large nodes are cut
     *     into fixed tiles that take the threads (NNLS_100, QP: the factorizations of a solve 11.8 -> 2.9 s on four
     *     threads, 0.82 of the left-looking code's time on one; QPUNBN_2000 255 -> 51 ms);
     *   r < 3e4 (the work spread over many nodes): the tree-ordered code on the solve's threads, a subtree a thread
     *     (CONT-300, QP: 1.59 -> 0.51 s; OBST_300 835 -> 267 ms; on one thread 0.95 of the left-looking code's time);
     *   between the two (from 10 December 2026): the tree-ordered code a subtree a thread as well;
     *   below 5e7 flops (a team's cost is not paid back): the left-looking code.
     * The band between kept the left-looking code until 10 December because the tree-ordered code handled its dense
     * roots (fewer than 2,048 rows fed by 1,024 sources or more) through eight zeroed copies of the node (sparsechol.c,
     * fnode_body), which cost more than the row tiles (CVXQP1_L, QP: the root 45 ms a factorization against 30 by the row
     * tiles and 21 left-looking, one thread). The copies now ask that the row tiles' slices be many against the copies'
     * entries (FSRC_PAIR). The band's ten QPs, total time against the left-looking code (bench/qp_r11/midband): one thread
     * 1.037 on the geometric mean (QPLIB_8567 1.17, CVXQP1_L 1.14, CVXQP2_L 1.11, QPLIB_8500 0.84), four threads 0.815
     * (every one at most 1.00; QPLIB_8500 0.61); the one-thread loss is the root's row tiles (8 of 128 rows; one tile 24 ms).
     * Measured with each route forced on 89 QPs, the factorizations alone, at four threads and at one
     * (bench/qp_1114/res/blas_fact*.txt). BRISK_QPMID: the band's route (a test; 1 the left-looking code). */
    int lev = I->b1;
    if (lev == 2) {
        if (I->rt_S != S) {
            const double fl = schol_flops(S), r = fl / fmax(schol_nupdates(S), 1.0);
            static int mid_ = -1; if (mid_ < 0) { const char *e = qp_getenv("BRISK_QPMID"); mid_ = e ? atoi(e) : 4; }
            I->rt_S = S; I->rt_lev = fl < 5e7 ? 1 : r >= 1e5 ? 3 : r < 3e4 ? 4 : mid_;
            if (qp_getenv("BRISK_QPLEANDBG")) fprintf(stderr, "[the factorization's route: %s (%.3g flops, %.3g an update)]\n", I->rt_lev == 3 ? "the tree-ordered code, tiles" : I->rt_lev == 4 ? "the tree-ordered code, a subtree a thread" : "left-looking", fl, r);
        }
        lev = I->rt_lev;
    }
    if (lev < 3) return schol_factor(S, 0.0);
    if (lev == 5) {       /* (27 November 2026, a test: BRISK_QPBLAS1=5 for every problem, BRISK_QPMID=5 for the band) the SOCP
                           * solver's route (socp.c, sc_factor_nt): the subtrees below the tree's work cut as tasks on the solve's
                           * threads, then the nodes above it one by one, a large node by the panel team; OpenMP's count at one */
        int ot5 = 1;
#ifdef _OPENMP
        ot5 = omp_get_max_threads(); omp_set_num_threads(1);
#endif
        schol_set_bigseq(ot5); schol_set_solve_seq(0);
        const int rc5 = schol_factor(S, 0.0);
        schol_set_solve_seq(1); schol_set_bigseq(0);
#ifdef _OPENMP
        omp_set_num_threads(ot5);
#endif
        return rc5;
    }
    if (lev == 4) {       /* (level 4: the tree code on the solve's threads, a subtree a thread; without the cone tiles, which the team's threads would not all see) */
        schol_set_cone_tiles(0); schol_set_solve_seq(0);
        const int rc4 = schol_factor(S, 0.0);
        schol_set_solve_seq(1); schol_set_cone_tiles(1);
        return rc4;
    }
#ifdef _OPENMP
    const int ot = omp_get_max_threads(); omp_set_num_threads(1);
#endif
    schol_set_solve_seq(0);
    const int rc = schol_factor(S, 0.0);
    schol_set_solve_seq(1);
#ifdef _OPENMP
    omp_set_num_threads(ot);
#endif
    return rc;
}
static int ne_factor(Ipm *I) {
    Red *R = I->R; const int n = I->n, m = I->m;
    if (I->sne) {       /* (14 November 2026) by stage: the same weights, the blocks formed and factored in qpstage.c */
        static int all_ = -1; if (all_ < 0) { const char *e = qp_getenv("BRISK_QPNERHO"); all_ = e ? atoi(e) : 0; }
        for (int j = 0; j < n; j++) { const double dd = I->Hdiag[j] + I->Dx[j]; I->dne[j] = (all_ || I->nerho) ? 1.0 / (dd + I->rho) : 1.0 / (dd > 0 ? dd : I->rho); }
        for (int i = 0; i < m; i++) I->se[i] = R->eq[i] ? 0.0 : 1.0 / I->Ds[i];
        I->nfact++;
        const double t0 = now();
        const int rc = qp_stagene_factor(I->sne, R->Ap, R->Ai, R->Ax, I->dne, I->se);
        I->tfact += now() - t0;
        return rc;
    }
    double *v = I->lm ? qp_ldl_values(I->lm) : qp_values(I->M);
    { static int all = -1; if (all < 0) { const char *e = qp_getenv("BRISK_QPNERHO"); all = e ? atoi(e) : 0; }
      for (int j = 0; j < n; j++) { const double dd = I->Hdiag[j] + I->Dx[j]; I->dne[j] = (all || I->nerho) ? 1.0 / (dd + I->rho) : 1.0 / (dd > 0 ? dd : I->rho); } }
    for (int a = 0; a < I->nd; a++) {
        const int j = I->dcol[a];
        v[I->offDd[a]] = -1.0 / I->dne[j];
        for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) v[I->offAd[p]] = R->Ax[p];
    }
    const double tf0_ = now();      /* (the forming's time, the dense products included) */
    if (I->dasm) {     /* (25 October 2026) dense panels of A D^1/2 by dsyrk, M's entries copied from the dense result */
        const double one = 1.0; double beta = 0.0; const int md = m;
        if (I->dasm == 2) {      /* (the full small M: column by column into Md's lower triangle, column i holding rows k >= i) */
            double *Md = I->Md;
            for (int i = 0; i < m; i++) memset(Md + (size_t)i * m + i, 0, sizeof(double) * (size_t)(m - i));
            static int drun_ = -1; if (drun_ < 0) { const char *e_ = qp_getenv("BRISK_QPDACCRUN"); drun_ = !(e_ && atoi(e_) == 0); }
            if (I->dsort) for (int j = 0; j < n; j++) {      /* (the columns' rows increasing: each pair in its first row's column) */
                const double d = I->dne[j]; const int p0 = R->Ap[j], pe = R->Ap[j + 1];
                if (drun_ && pe - p0 >= 4 && R->Ai[pe - 1] - R->Ai[p0] == pe - 1 - p0) {
                    /* (29 November 2026, the QP developer; BRISK_QPDACCRUN=0: off) a column of consecutive rows: its pairs by
                     * contiguous loops the compiler vectorizes, the same products added in the same order (the same bits);
                     * the indexed adds cost about 11 instructions a pair on PRIMALC8 (QP: 8 rows, 520 dense columns) */
                    for (int p = p0; p < pe; p++) {
                        const double a = d * R->Ax[p]; double *restrict dst = Md + (size_t)R->Ai[p] * m + R->Ai[p];
                        const double *restrict src = R->Ax + p; const int len = pe - p;
                        for (int k = 0; k < len; k++) dst[k] += a * src[k];
                    }
                    continue;
                }
                for (int p = p0; p < pe; p++) {
                    const double a = d * R->Ax[p]; double *col = Md + (size_t)R->Ai[p] * m;
                    for (int q = p; q < pe; q++) col[R->Ai[q]] += a * R->Ax[q];
                }
            }
            else for (int j = 0; j < n; j++) {
                const double d = I->dne[j];
                for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) {
                    const double a = d * R->Ax[p]; const int i = R->Ai[p];
                    for (int q = p; q < R->Ap[j + 1]; q++) { const int k = R->Ai[q];
                        Md[k >= i ? (size_t)i * m + k : (size_t)k * m + i] += a * R->Ax[q]; }
                }
            }
            beta = 1.0;
        } else
        for (int c0 = 0; c0 < n; c0 += I->wdc) {
            const int kk = n - c0 < I->wdc ? n - c0 : I->wdc;
            memset(I->Wd, 0, sizeof(double) * (size_t)m * (size_t)kk);
            for (int t = 0; t < kk; t++) {
                const int j = c0 + t; const double f = sqrt(I->dne[j]); double *wc = I->Wd + (size_t)t * m;
                for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) wc[R->Ai[p]] += f * R->Ax[p];
            }
            if (I->b1 >= 2 && m > 512) {
                /* the lower triangle by fixed tiles of 256 rows, each with the columns before it by one product and its own
                 * square by one symmetric product, the library on one thread: the tiles write disjoint parts, so they run
                 * on the threads with the same arithmetic for any team */
                const int T = 256, ntl = (m + T - 1) / T; int nt_ = 1;
#ifdef _OPENMP
                if (!omp_in_parallel()) nt_ = omp_get_max_threads();
#endif
                #pragma omp parallel for schedule(dynamic, 1) num_threads(nt_) if (nt_ > 1)
                for (int t = ntl - 1; t >= 0; t--) {
                    const int r0 = t * T, rr = m - r0 < T ? m - r0 : T;
                    if (r0 > 0) qp_dgemm("N", "T", &rr, &r0, &kk, &one, I->Wd + r0, &md, I->Wd, &md, &beta, I->Md + r0, &md);
                    qp_dsyrk("L", "N", &rr, &kk, &one, I->Wd + r0, &md, &beta, I->Md + r0 + (size_t)r0 * m, &md);
                }
            } else
            qp_dsyrk("L", "N", &md, &kk, &one, I->Wd, &md, &beta, I->Md, &md);
            beta = 1.0;
        }
        if (beta == 0.0) for (int i = 0; i < m; i++) memset(I->Md + (size_t)i * m + i, 0, sizeof(double) * (size_t)(m - i));
        size_t t = 0;
        if (I->dasm == 2) {
            for (int i = 0; i < m; i++) v[I->offMd[i]] = I->Md[(size_t)i * m + i] + (R->eq[i] ? 0.0 : 1.0 / I->Ds[i]);
            for (t = 0; t < I->ndm; t++) v[I->dmo[t]] = I->Md[I->dmi[t]];
        } else
        for (int i = 0; i < m; i++) {
            const double *col = I->Md + (size_t)i * m;
            v[I->offMd[i]] = col[i] + (R->eq[i] ? 0.0 : 1.0 / I->Ds[i]);
            for (int k = i + 1; k < m; k++) v[I->dmo[t++]] = col[k];
        }
        goto formed;
    }
    if (I->gmp) {      /* row i of A D A': a_ij d_j times column j below row i, gathered into M's entries of column i */
        /* (1 November 2026, the SOCP developer; the owner's QP benchmark, the mass-spring MPC plants) the rows on the threads
         * when the assembly's products exceed 2e7: each row of M is formed by one thread, in the order of its own entries, into
         * its own places (the same bits at any thread count). The 96-mass plant (QP; 38,592 variables, 7.4 million entries in
         * A, 193 in a state column): 5.7e8 products an assembly, about 1.5 s on one thread, six assemblies, 9 s of a 15 s solve */
        int nt_ = 1;
#ifdef _OPENMP
        if (!omp_in_parallel() && I->gwork > 2e7) nt_ = omp_get_max_threads();
#endif
        if (nt_ > 1 && !I->gwt) { I->gwt = brisk_try_calloc((size_t)nt_ * ((size_t)m + 1), sizeof(double)); if (!I->gwt) nt_ = 1; }
        #pragma omp parallel num_threads(nt_) if (nt_ > 1)
        {
#ifdef _OPENMP
            double *w = nt_ > 1 ? I->gwt + (size_t)omp_get_thread_num() * ((size_t)m + 1) : I->gw;
#else
            double *w = I->gw;
#endif
            #pragma omp for schedule(dynamic, 16)
            for (int i = 0; i < m; i++) {
                double di = R->eq[i] ? 0.0 : 1.0 / I->Ds[i];
                for (int t = I->grp[i]; t < I->grp[i + 1]; t++) {
                    const int p = I->grq[t], j = I->grj[t]; const double d = R->Ax[p] * I->dne[j];
                    di += d * R->Ax[p];
                    for (int q = p + 1; q < R->Ap[j + 1]; q++) w[R->Ai[q]] += d * R->Ax[q];
                }
                v[I->offMd[i]] = di;
                for (int t = I->gmp[i]; t < I->gmp[i + 1]; t++) { const int k = I->gmk[t]; v[I->gmo[t]] = w[k]; w[k] = 0; }
            }
        }
        goto formed;
    }
    for (int i = 0; i < m; i++) v[I->offMd[i]] = R->eq[i] ? 0.0 : 1.0 / I->Ds[i];
    for (int j = 0; j < n; j++) for (int q = I->mpst[j]; q < I->mpst[j + 1]; q++) v[I->offMp[q]] = 0.0;
    for (int j = 0; j < n; j++) {
        if (I->nd && I->isd[j]) continue;
        const double dj = I->dne[j]; int q = I->mpst[j];
        for (int a = R->Ap[j]; a < R->Ap[j + 1]; a++) {
            v[I->offMd[R->Ai[a]]] += R->Ax[a] * R->Ax[a] * dj;
            for (int b = R->Ap[j]; b < a; b++) v[I->offMp[q++]] += R->Ax[a] * R->Ax[b] * dj;
        }
    }
formed:
    I->tform += now() - tf0_;
    I->nfact++;
    const double t0 = now();
    int rc = I->lm ? qp_ldl_factor(I->lm, 0.0, NULL, 1e-16) : qp_schol_factor(I, I->M);
    I->tfact += now() - t0;
    return rc;
}
/* (15 November 2026, the QP developer; BRISK_QPLEAN=0: never, 2: always) The full system's factor by the column-by-column
 * LDL' factorization of qpldl.c, in the analysis's order, where a supernodal factorization would spend its time around
 * its updates instead of in them. The shared factorization pays a fixed price for each update of a supernode by another
 * and does its arithmetic at the processor's rate; the column-by-column one pays nothing per update and does its
 * arithmetic through index arrays. Measured on 197 QPs (repeated solves, one thread): the shared one 23 ns an update + 8
 * ns an entry + 0.02 ns a multiply-add, the column-by-column one 4 ns an entry + 0.34 ns a multiply-add. The rule
 * (k_build_offsets): the factor's work (the sum of the squared column lengths, schol_flops) is at most 400 times the
 * number of updates (schol_nupdates: for each supernode of the analysis, the supernodes its rows below it lie in;
 * BRISK_QPLEANU); on those files the column-by-column factorization was the faster one (a factorization and four
 * solves) on every file up to 345 and the slower one from 433 on. Both numbers are properties of the analysis: the
 * choice costs a pass over the supernodes' row lists and is the same on every run. (15 November 2026, evening;
 * BRISK_QPLEANW, default 12.5, 0: off) Also when the work is at most 12.5 times the factor's entries: the fitted costs
 * give "0.32 flops < 23 updates + 4 entries" for the column-by-column factorization to be the faster, and the rule of 400
 * an update left out the entries' term, so a factor without updates (a block-diagonal system of small dense blocks: a
 * Hessian of sectors with a sum row each) never took it, however short its columns. Measured on such QPs of 2,048
 * variables, a factorization and its solves: the faster one up to blocks of 17 (11.7 flops an entry), the slower from
 * 25 on (17.0). The same rule at the three places that choose (here, k_build's order-alone path, the normal equations).
 * Built here, at the first
 * factorization that uses K (an analysis kept in reserve for the normal equations' breakdown costs nothing); the value
 * offsets are then this factorization's. */
static void k_schol_offsets(Ipm *I) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    if (!I->K) return;
    for (int j = 0; j < n; j++) I->offHd[j] = schol_offset(I->K, j, j);
    if (!I->hpc) for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) I->offH[p] = schol_offset(I->K, R->Hi[p], j);
    for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->offA[p] = schol_offset(I->K, n + R->Ai[p], j);
    for (int i = 0; i < m; i++) I->offR[i] = schol_offset(I->K, n + i, n + i);
}
static void lk_build(Ipm *I) {
    const Red *R = I->R; const int n = I->n, m = I->m, N = n + m;
    I->lk_want = 0; I->lk_const = 0;
    size_t ne = 0;
    if (!I->hpc) for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) ne++;
    const size_t neh = ne; ne += (size_t)R->Ap[n];
    int *er = brisk_try_malloc(sizeof(int) * (2 * ne + 2)), *ec = er ? er + ne + 1 : NULL;
    size_t *pos = brisk_try_malloc(sizeof(size_t) * (ne + 1 + (size_t)N + 1)), *dpos = pos ? pos + ne + 1 : NULL;
    if (er && pos) {
        size_t e = 0;
        if (!I->hpc) for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) { er[e] = R->Hi[p]; ec[e] = j; e++; }
        for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { er[e] = n + R->Ai[p]; ec[e] = j; e++; }
        I->lk = qp_ldl_build(N, schol_perm(I->K), ne, er, ec, I->sgn, pos, dpos);
        if (I->lk) {
            e = 0;
            if (!I->hpc) for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) I->offH[p] = pos[e++];
            for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->offA[p] = pos[neh + (size_t)p];
            for (int j = 0; j < n; j++) I->offHd[j] = dpos[j];
            for (int i = 0; i < m; i++) I->offR[i] = dpos[n + i];
        }
    }
    free(er); free(pos);
    if (!I->lk) k_schol_offsets(I);      /* (no memory for it: the shared factorization, with its places) */
}
static int k_build_offsets(Ipm *I);
static int k_build(Ipm *I);
static int ipm_factor(Ipm *I) {
    I->chk_first = 1; I->chk_skip = 0; I->chk_far = I->chk_fareq = 0;
    if (I->prox) { I->rho_ref = I->rho; I->delta_ref = I->delta; }
    if (I->stg) {
        const Red *R = I->R; const int n = I->n, m = I->m;
        for (int j = 0; j < n; j++) I->sd[j] = I->Dx[j] + I->rho;
        for (int i = 0; i < m; i++) I->se[i] = R->eq[i] ? I->delta : 1.0 / I->Ds[i] + I->delta_ineq;
        I->nfact++;
        const double t0 = now();
        const int rc = qp_stage_factor(I->stg, R->Hp, R->Hx, R->Ap, R->Ax, I->sd, I->se);
        I->tfact += now() - t0;
        return rc;
    }
    if (I->pcg) { const double t0 = now(); ne_pcg_factor(I); I->nfact++; I->tfact += now() - t0; return 0; }
    if (I->M || I->sne) return ne_factor(I);
    Red *R = I->R; const int n = I->n, m = I->m;
    /* (the conjugate gradients given up for the factorization: a solve broke down or reached its cap, or the iterations
     * since the last factorization touched more entries than the full factorization has flops at 75 flops an entry, the
     * rates of a memory-bound sparse product and of the dense kernels; counts only, the same on every run) */
    if (I->hpc && I->hpc_cap < 1000000 && (I->hpc_bad || (double)I->hpc_its * I->hpc_wit * 75.0 > I->hpc_dflops)) {
        if (I->hpc_verbose) qp_printf("  the conjugate gradients given up for the factorization (%s; %ld iterations since the last factorization)\n", I->hpc_bad ? "a solve did not converge" : "they cost more", I->hpc_its);
        if (I->Kfull) { I->hpc = 0; schol_free(I->K); I->K = I->Kfull; I->Kfull = NULL; I->fsratio = I->hpc_fsr; k_build_offsets(I); }
        else {              /* (the full system was not analysed: now; when its factor does not fit, the conjugate gradients stay) */
            SChol *KP = I->K; I->K = NULL; I->hpc = 0;
            if (k_build(I)) { if (I->K) schol_free(I->K); I->K = KP; I->hpc = 1; I->hpc_bad = 0; I->hpc_cap = 1000000; k_build_offsets(I); }
            else { schol_free(KP); I->fsratio = I->hpc_fsr; }
        }
    }
    I->hpc_tot += I->hpc_its; I->hpc_its = 0;
    if (I->lk_want && !I->lk) lk_build(I);
    double *v = I->lk ? qp_ldl_values(I->lk) : qp_values(I->K);
    for (int j = 0; j < n; j++) v[I->offHd[j]] = -(I->Hdiag[j] + I->Dx[j] + I->rho);
    /* (15 November 2026) the entries of H off its diagonal and of A are the same at every factorization of a solve; the
     * column-by-column factorization keeps the matrix apart from the factor, so they are written once (PIQP rewrites
     * only the diagonals too); the shared factorization works in place and needs them again each time */
    if (!(I->lk && I->lk_const)) {
        if (!I->hpc) for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) v[I->offH[p]] = -R->Hx[p];
        for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) v[I->offA[p]] = R->Ax[p];
        I->lk_const = I->lk != NULL;
    }
    /* (22 October 2026) the regularization delta on the equality rows only: an inequality row's diagonal Ds^-1 > 0 keeps
     * the matrix quasi-definite already, and delta = 1e-8 against Ds^-1 near 1e-16 at the end made the refinement contract
     * at a rate close to 1, so the step's error grew like 1/mu (LASER: the dual residual 4e-7 -> 5e2 in five iterations) */
    for (int i = 0; i < m; i++) v[I->offR[i]] = R->eq[i] ? (I->hpc && I->hpc_eq == 2 ? I->delta_ref : I->delta) : 1.0 / I->Ds[i] + (I->hpc ? I->delta_ineq_ref : I->delta_ineq);     /* (the preconditioner's rows are the reference matrix's) */
    I->nfact++;
    const double t0 = now();
    int nrep_ = 0;
    const int rc = I->lk ? qp_ldl_factor(I->lk, 1e-8, &nrep_, 0.0) : qp_schol_factor(I, I->K);
    I->tfact += now() - t0;
    if (qp_getenv("BRISK_QPCHKDBG")) { int schol_ndyn(const SChol *S); const int nr_ = I->lk ? nrep_ : schol_ndyn(I->K); if (nr_) qp_printf("       [factorization: %d pivots without their sign replaced; rho %.1e delta %.1e]\n", nr_, I->rho, I->delta); }
    return rc;
}

/* w = K_ref v with the reference regularization */
/* (28 November 2026, the QP developer; BRISK_QPPAIRS=0: off) A whose columns have one or two entries each and no runs of
 * neighbouring rows long enough for the run kernels (difference and network rows: ISO, QFLOW, AUG2D, QP): the products by
 * the columns' (row, value) pairs held in place, two a column, without the column pointers and an inner loop of one or two
 * steps (ISO_100000: the products with A a quarter of the instructions). A column of one entry is completed by a zero
 * value on its own row, which adds a zero after its entry: the same sums in the same order */
static void ipm_pairs(Ipm *I) {
    const Red *R = I->R; const int n = I->n;
    static int on_ = -1; if (on_ < 0) { const char *e = qp_getenv("BRISK_QPPAIRS"); on_ = !(e && atoi(e) == 0); }
    I->p2i = NULL; I->p2a = NULL;
    if (!on_ || R->cr || R->cg || n < 256 || R->Ap[n] < 1024) return;
    for (int j = 0; j < n; j++) { const int c = R->Ap[j + 1] - R->Ap[j]; if (c < 1 || c > 2) return; }
    int *pi = xm(sizeof(int) * 2 * (size_t)n); double *pa = xm(sizeof(double) * 2 * (size_t)n);
    for (int j = 0; j < n; j++) {
        const int p = R->Ap[j], two = R->Ap[j + 1] - p == 2;
        pi[2 * j] = R->Ai[p]; pa[2 * j] = R->Ax[p];
        pi[2 * j + 1] = two ? R->Ai[p + 1] : R->Ai[p]; pa[2 * j + 1] = two ? R->Ax[p + 1] : 0.0;
    }
    I->p2i = pi; I->p2a = pa;
}
static void kmul(const Ipm *I, const double *v, double *w) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    for (int j = 0; j < n; j++) w[j] = -(I->Hdiag[j] + I->Dx[j] + I->rho_ref) * v[j];
    for (int i = 0; i < m; i++) w[n + i] = (R->eq[i] ? I->delta_ref : 1.0 / I->Ds[i] + I->delta_ineq_ref) * v[n + i];
    /* (15 November 2026) with the conjugate gradients, whose time is this product: H by rows from both triangles, each
     * entry of w summed by one thread in the order of its row, so the same bits at any thread count */
    if (I->hfp) {
        const int *hp = I->hfp, *hi = I->hfi; const double *hx = I->hfx;
        QP_PAR_FOR(n >= 4096 && !omp_in_parallel(), for (int j = 0; j < n; j++) { double a = 0; for (int p = hp[j]; p < hp[j + 1]; p++) a += hx[p] * v[hi[p]]; w[j] -= a; })
    } else
    for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) {
        const int i = R->Hi[p]; if (i == j) continue;
        w[i] -= R->Hx[p] * v[j]; w[j] -= R->Hx[p] * v[i];
    }
    if (R->cr) {
        if (R->cg) { red_axpy_cols(R, v, NULL, NULL, w + n); const double *d = red_dot_cols(R, v + n); for (int j = 0; j < n; j++) w[j] += d[j]; return; }
        for (int j = 0; j < n; j++) col_axpy(R, j, v[j], w + n);
        QP_PAR_FOR(R->pA && !omp_in_parallel(), for (int j = 0; j < n; j++) w[j] += col_dot(R, j, v + n);)
        return;
    }
    if (I->p2i) {
        const int *pi = I->p2i; const double *pa = I->p2a;
        for (int j = 0; j < n; j++) {
            const int i0 = n + pi[2 * j], i1 = n + pi[2 * j + 1]; const double a0 = pa[2 * j], a1 = pa[2 * j + 1];
            w[i0] += a0 * v[j]; w[j] += a0 * v[i0]; w[i1] += a1 * v[j]; w[j] += a1 * v[i1];
        }
        return;
    }
    for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) {
        const int i = n + R->Ai[p];
        w[i] += R->Ax[p] * v[j]; w[j] += R->Ax[p] * v[i];
    }
}

/* sol = K^-1 rhs, refined against K_ref (at most 6 steps, kept while the residual falls) */
/* the factored system's solve, in place on b (n + m): the augmented system's factor, or the normal equations:
 * dy = M^-1 (r2 + A D r1), dx = D (A'dy - r1) for [-D^-1 A'; A E] (dx; dy) = (r1; r2) */
static void hpc_solve(Ipm *I, double *b);
static void kbase(Ipm *I, double *b) {
    if (I->hpc && !I->hpc_in) { hpc_solve(I, b); return; }
    if (I->stg) { qp_stage_solve(I->stg, I->R->Ax, b); return; }
    if (!I->M && !I->pcg && !I->sne && I->lk) { qp_ldl_solve(I->lk, b, I->work); return; }
    if (!I->M && !I->pcg && !I->sne) { const int pn = qp_part_nt(); if (!(pn > 0 && schol_solve_part(I->K, b, I->work, pn) == 0)) schol_solve(I->K, b, I->work); return; }
    const Red *R = I->R; const int n = I->n, m = I->m;
    double *r2 = I->work;                 /* (work holds 2 (n + m) + 2 m + 2 doubles: r2 m + nd, the solve's scratch after it) */
    const int nd = I->nd;
    for (int i = 0; i < m; i++) r2[i] = b[n + i];
    if (R->cg) red_axpy_cols(R, b, I->dne, nd ? I->isd : NULL, r2);
    else if (R->cr) { for (int j = 0; j < n; j++) { if (nd && I->isd[j]) continue; col_axpy(R, j, I->dne[j] * b[j], r2); } }
    else if (I->p2i) { const int *pi = I->p2i; const double *pa = I->p2a;
        for (int j = 0; j < n; j++) { if (nd && I->isd[j]) continue; const double t = I->dne[j] * b[j]; r2[pi[2 * j]] += pa[2 * j] * t; r2[pi[2 * j + 1]] += pa[2 * j + 1] * t; } }
    else for (int j = 0; j < n; j++) { if (nd && I->isd[j]) continue; const double t = I->dne[j] * b[j]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) r2[R->Ai[p]] += R->Ax[p] * t; }
    for (int a = 0; a < nd; a++) r2[m + a] = b[I->dcol[a]];
    if (I->pcg) ne_pcg_solve(I, r2);
    else if (I->sne) qp_stagene_solve(I->sne, r2);
    else if (I->lm) qp_ldl_solve(I->lm, r2, I->work + m + nd);
    else { const int pn = qp_part_nt(); if (!(pn > 0 && schol_solve_part(I->M, r2, I->work + m + nd, pn) == 0)) schol_solve(I->M, r2, I->work + m + nd); }
    for (int a = 0; a < nd; a++) b[I->dcol[a]] = r2[m + a];
    if (R->cg) { const double *d = red_dot_cols(R, r2); for (int j = 0; j < n; j++) { if (nd && I->isd[j]) continue; b[j] = I->dne[j] * (d[j] - b[j]); } }
    else if (R->cr) {
        QP_PAR_FOR(R->pA && !omp_in_parallel(), for (int j = 0; j < n; j++) { if (nd && I->isd[j]) continue; b[j] = I->dne[j] * (col_dot(R, j, r2) - b[j]); })
    }
    else if (I->p2i) { const int *pi = I->p2i; const double *pa = I->p2a;
        for (int j = 0; j < n; j++) { if (nd && I->isd[j]) continue; double a = 0; a += pa[2 * j] * r2[pi[2 * j]]; a += pa[2 * j + 1] * r2[pi[2 * j + 1]]; b[j] = I->dne[j] * (a - b[j]); } }
    else for (int j = 0; j < n; j++) { if (nd && I->isd[j]) continue; double a = 0; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) a += R->Ax[p] * r2[R->Ai[p]]; b[j] = I->dne[j] * (a - b[j]); }
    for (int i = 0; i < m; i++) b[n + i] = r2[i];
}
/* (15 November 2026, the QP developer) The Newton system K (dx; dy) = b by conjugate gradients, for a QP whose H is
 * sparse while the factor of K fills in (H = X'X + D with a sparse X: the factor is dense, n^3 / 3 flops at every
 * iteration, where a product with H costs its entries). K is the reference matrix of kmul, [-(H + Dx + rho) A'; A E].
 * The preconditioner P is K with H replaced by its diagonal, factored by the method's own code (for bounds and
 * difference rows its factor is a band). P and K have the same rows [A E], so with the start P^-1 b every residual has
 * a zero row part and every direction satisfies the row equations: on such vectors K acts as -S, with S = H + Dx + rho
 * + A' E^-1 A positive definite, and P as -S_P with H's diagonal in place of H, so the recurrences are those of the
 * conjugate gradients on S preconditioned by S_P, in the form that never forms E^-1 (Dollar, Gould, Schilders and
 * Wathen, SIAM J. Matrix Anal. Appl. 28, 2006). The eigenvalues of S_P^-1 S lie between the extreme eigenvalues of
 * diag(H)^-1/2 H diag(H)^-1/2 whatever Dx and E are, so the number of iterations does not grow as the method converges
 * (the diagonal terms of the active bounds and rows are in both matrices). The inner products are taken on the x part
 * only (they are equal to the whole ones when the row parts are zero), so that the rounding left in a residual's row
 * part is not multiplied by the large entries of E^-1 in the preconditioned vector; the row part itself is kept, and the
 * preconditioner corrects it. Ends at the refinement's targets for a direction (hpc_main), else at a relative residual
 * of 1e-10 (BRISK_QPHCGTOL); a breakdown or the cap sets hpc_bad, and the next factorization is the full one. */
static int res_within(const Ipm *I, const double *res, double f);
static double g_hpc_tmul = 0, g_hpc_tpre = 0;      /* (BRISK_QPLEANDBG, a diagnosis: seconds in the products and in the preconditioner's solves) */
static void hpc_solve(Ipm *I, double *b) {
    const int n = I->n, m = I->m, N = n + m;
    static int tdbg_ = -1; if (tdbg_ < 0) tdbg_ = qp_getenv("BRISK_QPLEANDBG") != NULL;
    static double tol = -1; if (tol < 0) { const char *e = qp_getenv("BRISK_QPHCGTOL"); tol = e ? atof(e) : 1e-10; }
    if (!I->hw) I->hw = xm(sizeof(double) * (5 * (size_t)N + 5));
    double *x = b, *r = I->hw, *z = r + N, *p = z + N, *q = p + N, *b0 = q + N;
    const int main_ = I->hpc_main && I->rf_du > 0 && !I->fullref; I->hpc_main = 0;
    double bn = 0; for (int k = 0; k < N; k++) bn += b[k] * b[k];
    bn = sqrt(bn);
    if (!(bn > 0)) return;
    I->hpc_in = 1; I->hpc_nsol++;
    memcpy(r, b, sizeof(double) * N); memcpy(b0, b, sizeof(double) * N);
    kbase(I, x);                                        /* x = P^-1 b: the row equations hold from here on */
    kmul(I, x, q);
    for (int k = 0; k < N; k++) r[k] -= q[k];
    memcpy(z, r, sizeof(double) * N); kbase(I, z);
    double rz = 0; for (int k = 0; k < n; k++) rz += r[k] * z[k];
    memcpy(p, z, sizeof(double) * N);
    /* (the residual of the recurrence drifts from the true one by rounding, about 1e-10 here against targets of 1e-11:
     * when the recurrence's residual meets the stop, the true residual b - K x is computed, and if it does not meet it
     * the iterations go on from it, the direction restarted, at most three times) */
    int it = 0, bad = 0, nrep = 0;
    for (;; it++) {
        int conv = 0;
        for (int pass = 0; pass < 2 && !conv; pass++) {
            const double *rr = pass ? q : r;
            if (pass) { kmul(I, x, q); for (int k = 0; k < N; k++) q[k] = b0[k] - q[k]; }
            double rn = 0; for (int k = 0; k < N; k++) rn += rr[k] * rr[k];
            int ok = sqrt(rn) <= (main_ ? 1e-15 : tol) * bn;      /* (a direction's solve ends at the targets alone: 1e-10 of a right-hand side of size 100 is above them) */
            if (!ok && main_ && res_within(I, rr, 0.3)) {
                double eg = 0; for (int j = 0; j < n; j++) eg += fabs(I->x[j] * rr[j]);
                for (int i = 0; i < m; i++) eg += fabs(I->y[i] * rr[n + i]);
                ok = eg <= 0.3 * I->rf_gap;
            }
            if (!ok) {
                if (pass && nrep++ < 3) {                  /* on from the true residual */
                    memcpy(r, q, sizeof(double) * N); memcpy(z, r, sizeof(double) * N); kbase(I, z);
                    rz = 0; for (int k = 0; k < n; k++) rz += r[k] * z[k];
                    memcpy(p, z, sizeof(double) * N);
                } else if (pass) conv = 1;                 /* (the accuracy the products allow) */
                break;
            }
            if (pass) conv = 1;
        }
        if (conv) break;
        if (it >= I->hpc_cap || !(rz < 0)) { bad = 1; break; }
        const double tm0_ = tdbg_ ? now() : 0;
        kmul(I, p, q);
        if (tdbg_) g_hpc_tmul += now() - tm0_;
        double pq = 0; for (int k = 0; k < n; k++) pq += p[k] * q[k];
        if (!(pq < 0)) { bad = 1; break; }
        const double a = rz / pq;
        for (int k = 0; k < N; k++) { x[k] += a * p[k]; r[k] -= a * q[k]; }
        const double tp0_ = tdbg_ ? now() : 0;
        memcpy(z, r, sizeof(double) * N); kbase(I, z);
        if (tdbg_) g_hpc_tpre += now() - tp0_;
        double rz2 = 0; for (int k = 0; k < n; k++) rz2 += r[k] * z[k];
        const double be = rz2 / rz; rz = rz2;
        for (int k = 0; k < N; k++) p[k] = z[k] + be * p[k];
    }
    I->hpc_in = 0; I->hpc_its += it; if (bad) I->hpc_bad = 1;
    if (qp_getenv("BRISK_QPCGDBG")) qp_printf("       [cg %d iterations%s%s, %d restarts from the true residual]\n", it, main_ ? ", to the targets" : "", bad ? ", not converged" : "", nrep);
}
static void ksolve_(Ipm *I);
static void ksolve(Ipm *I) { const double t0 = now(); ksolve_(I); I->tsolve += now() - t0; }
/* (22 October 2026, the default with m = 10; BRISK_QPGMRES=0: the plain refinement) the refinement by restarted GMRES(m) on K_ref sol = rhs, preconditioned on the
 * right by the factored matrix (kbase), from sol and its residual res: it minimizes the residual over the Krylov space of
 * the steps the plain refinement takes one by one, so it contracts at least as fast, and much faster when the factored
 * matrix differs from K_ref in a few directions (the regularization against tiny diagonals: the plain refinement
 * contracted by 1.01-1.25 a step on QCAPRI, QP). The targets as the plain refinement's (BRISK_QPREFINE=3); otherwise on
 * until a cycle no longer halves the residual; at most 60 products in all. Returns the residual's largest entry. */
/* (28 November 2026, the QP developer; BRISK_QPROWUNIT=0: the row part against the primal target, as before) A solve's
 * residual checked in the units of the equation each part enters. The slack direction is recovered as ds = A dx + rp,
 * exactly, so an error e_i in an inequality row of the system, A dx + dy / Ds = r, falls on the slack's dual equation
 * (y = vl - vu) as Ds_i e_i, and on nothing else; an equality row's error is the primal residual's, a column's the dual
 * residual's. On an active row Ds is large: DCOPF_T24_1354_pegase (QP), after the factorization with the larger
 * regularization, an error of 6.8e-10 against the primal target 2.8e-9 put 5.4 into that row's slack equation (Ds about
 * 1e10), and the method stalled for six iterations. So an inequality row passes when Ds_i |e_i| is within the dual
 * target, an equality row when |e_i| is within the primal one. Where the factor holds the rows' diagonals 1 / Ds as they
 * are (no regularization of the rows, delta_ineq = its reference), the error left on a row of large Ds is the
 * factorization's rounding, which the refinement does not lower (LISWET9, QP, Ds to 1e13: one cycle x4.7, the next none;
 * 25 -> 226 refinement steps for the same 47 iterations), and the row also passes within the primal target, as before;
 * after a retry with the rows regularized (DCOPF_T24_1354_pegase: 6.3e-8 against an active row's 1 / Ds of 1e-10), the
 * factor is wrong on exactly those rows, the error is the refinement's to remove, and the dual target alone holds. */
static int res_within(const Ipm *I, const double *res, double f) {
    static int ru_ = -1; if (ru_ < 0) { const char *e_ = qp_getenv("BRISK_QPROWUNIT"); ru_ = !(e_ && atoi(e_) == 0); }
    const int n = I->n, m = I->m; const double *r = res + n;
    if (!(nrmi(n, res) <= f * I->rf_du)) return 0;
    if (!ru_) return nrmi(m, r) <= f * I->rf_pr;
    const char *q = I->R->eq; const double tp = f * I->rf_pr, td = f * I->rf_du;
    const int rr = I->delta_ineq > I->delta_ineq_ref;     /* (the rows regularized in the factor: after a retry) */
    for (int i = 0; i < m; i++) {
        const double e = fabs(r[i]);
        if (q[i]) { if (!(e <= tp)) return 0; }
        else if (!(I->Ds[i] * e <= td || (!rr && e <= tp))) return 0;
    }
    return 1;
}
static int targets_met(const Ipm *I) {
    if (I->rf_du <= 0 || I->fullref) return 0;
    double eg = 0; for (int j = 0; j < I->n; j++) eg += fabs(I->x[j] * I->res[j]);
    for (int i = 0; i < I->m; i++) eg += fabs(I->y[i] * I->res[I->n + i]);
    return res_within(I, I->res, 1.0) && eg <= I->rf_gap;
}
static double kgmres(Ipm *I, int gm, double rn, int rm3) {
    const int N = I->n + I->m;
    double *V = I->gV, *Z = I->gZ, *w = I->tmp;
    double H[41 * 40], cs[40], sn[40], g[41], yv[40];
    int nmv = 0;
    while (nmv < 60) {
        if (rm3 && targets_met(I)) break;
        double beta = 0; for (int k = 0; k < N; k++) beta += I->res[k] * I->res[k]; beta = sqrt(beta);
        if (!(beta > 0)) break;
        /* (15 November 2026: the basis is allocated when a step runs; at the entry, it was 21 (n + m) numbers at every
         * solve whose first check already met the targets, a memory mapping and its release on a small MPC QP) */
        if (!V) { I->gV = xm(sizeof(double) * (size_t)(gm + 1) * N); I->gZ = xm(sizeof(double) * (size_t)gm * N); V = I->gV; Z = I->gZ; }
        for (int k = 0; k < N; k++) V[k] = I->res[k] / beta;
        for (int i = 0; i <= gm; i++) g[i] = 0;
        g[0] = beta;
        const double tin = rm3 && !I->fullref ? 0.5 * fmin(I->rf_du, I->rf_pr) : 1e-3 * beta;
        int k = 0;
        for (; k < gm && nmv < 60; k++) {
            double *vk = V + (size_t)k * N, *vn = V + (size_t)(k + 1) * N, *zk = Z + (size_t)k * N;
            memcpy(zk, vk, sizeof(double) * N); kbase(I, zk); I->nsolve++; I->nref++;      /* z_k = K~^-1 v_k, kept */
            kmul(I, zk, w); nmv++;
            for (int i = 0; i <= k; i++) { const double *vi = V + (size_t)i * N; double h = 0; for (int q = 0; q < N; q++) h += w[q] * vi[q]; H[i * gm + k] = h; for (int q = 0; q < N; q++) w[q] -= h * vi[q]; }
            double hn = 0; for (int q = 0; q < N; q++) hn += w[q] * w[q]; hn = sqrt(hn);
            for (int i = 0; i < k; i++) { const double a = H[i * gm + k], b = H[(i + 1) * gm + k]; H[i * gm + k] = cs[i] * a + sn[i] * b; H[(i + 1) * gm + k] = -sn[i] * a + cs[i] * b; }
            const double a = H[k * gm + k], r = hypot(a, hn);
            cs[k] = r > 0 ? a / r : 1; sn[k] = r > 0 ? hn / r : 0; H[k * gm + k] = r;
            g[k + 1] = -sn[k] * g[k]; g[k] = cs[k] * g[k];
            if (!(hn > 0)) { k++; break; }
            for (int q = 0; q < N; q++) vn[q] = w[q] / hn;
            if (fabs(g[k + 1]) <= tin) { k++; break; }
            /* (BRISK_QPGMSTAG) and a cycle whose estimate has not halved in its last three steps: a plateau */
            { static double gst2 = -1; if (gst2 < 0) { const char *e = qp_getenv("BRISK_QPGMSTAG"); gst2 = e ? atof(e) : 1.5; }
              if (gst2 > 0 && k >= 3 && fabs(g[k + 1]) > 0.5 * fabs(g[k - 2])) { k++; break; } }
        }
        if (k == 0) break;
        for (int i = k - 1; i >= 0; i--) { double t = g[i]; for (int j = i + 1; j < k; j++) t -= H[i * gm + j] * yv[j]; yv[i] = H[i * gm + i] != 0 ? t / H[i * gm + i] : 0; }
        double *u = w;                               /* (w is free now) */
        for (int q = 0; q < N; q++) u[q] = 0;
        for (int i = 0; i < k; i++) { const double *zi = Z + (size_t)i * N; for (int q = 0; q < N; q++) u[q] += yv[i] * zi[q]; }   /* K~^-1 V y from the kept z_i: no solve */
        for (int q = 0; q < N; q++) V[q] = I->sol[q] + u[q];      /* (V's first column is free now: the candidate solution) */
        kmul(I, V, u); nmv++;
        for (int q = 0; q < N; q++) u[q] = I->rhs[q] - u[q];
        const double rn2 = nrmi(N, u);
        if (!(rn2 < rn)) break;
        memcpy(I->sol, V, sizeof(double) * N); memcpy(I->res, u, sizeof(double) * N);
        const double ratio = rn / rn2; rn = rn2;
        if (env_on("BRISK_QPREFDBG", &g_refdbg)) qp_printf("       [gmres %d] -> %.2e (x%.2f)\n", k, rn, ratio);
        if (!(rm3 && !I->fullref) && ratio < 2) break;
        /* (23 October 2026; the default from 24 October, r = 1.5; BRISK_QPGMSTAG=0: off) the targets' refinement ends once a whole restart cycle contracts the
         * residual by less than r: GMRES has stagnated at the accuracy the residual's computation allows, and further
         * cycles only spend solves (QPLIB_8500, QP, with BRISK_QPREFMU=1: nine solves of 60 products each at x1.00) */
        { static double gst = -1; if (gst < 0) { const char *e = qp_getenv("BRISK_QPGMSTAG"); gst = e ? atof(e) : 1.5; }
          if (gst > 0 && ratio < gst) break; }
    }
    return 0;
}
static void ksolve_(Ipm *I) {
    const int N = I->n + I->m;
    memcpy(I->sol, I->rhs, sizeof(double) * N);
    I->hpc_main = 1;
    kbase(I, I->sol);
    I->nsolve++;
    if (env_on("BRISK_QPNANDBG", &g_nandbg)) {
        int br = 0, bs = 0; double mx = 0; for (int k = 0; k < N; k++) { br += !isfinite(I->rhs[k]); bs += !isfinite(I->sol[k]); mx = fmax(mx, fabs(I->rhs[k])); }
        double dmax = 0, dmin = 1e300; for (int j = 0; j < I->n; j++) { dmax = fmax(dmax, I->Dx[j]); dmin = fmin(dmin, I->Dx[j]); }
        double smax = 0, smin = 1e300; for (int i = 0; i < I->m; i++) if (!I->R->eq[i]) { smax = fmax(smax, I->Ds[i]); smin = fmin(smin, I->Ds[i]); }
        if (br || bs) qp_printf("     [nan] rhs non-finite %d, solution non-finite %d, |rhs| %.1e, Dx in [%.1e, %.1e], Ds in [%.1e, %.1e]\n", br, bs, mx, dmin, dmax, smin, smax);
    }
    /* (14 November 2026, the QP developer; BRISK_QPCHKSKIP=0: every solve checked, as before) The solve's residual against
     * the reference matrix costs two products with A and one with H, as much as the solve itself where the factor is
     * cheap (a banded or stage-structured QP: 40 % of a direction's products). The error of a solve is a property of the
     * factorization: when the first solve with a factorization leaves a residual a thousand times below the three targets
     * of the refinement, the other solves with the same factorization (the corrector's and the centrality correctors')
     * are not checked. Not under the full refinement, which a stalled or growing residual switches on. */
    if (I->chk_skip && !I->fullref && I->rf_du > 0) return;
    const double bn = nrmi(N, I->rhs) + 1e-300;
    kmul(I, I->sol, I->res);
    for (int k = 0; k < N; k++) I->res[k] = I->rhs[k] - I->res[k];
    double rn = nrmi(N, I->res);
    if ((I->hpc && qp_getenv("BRISK_QPCGDBG")) || qp_getenv("BRISK_QPCHKDBG")) { double eg = 0; for (int j = 0; j < I->n; j++) eg += fabs(I->x[j] * I->res[j]); for (int i = 0; i < I->m; i++) eg += fabs(I->y[i] * I->res[I->n + i]);
        qp_printf("       [check: x part %.2e (target %.2e), rows %.2e (%.2e), gap term %.2e (%.2e), fullref %d]\n", nrmi(I->n, I->res), I->rf_du, nrmi(I->m, I->res + I->n), I->rf_pr, eg, I->rf_gap, I->fullref); }
    if (qp_getenv("BRISK_QPCHKDBG")) { double a_ = 0, b_ = 0; for (int i_ = 0; i_ < I->m; i_++) { if (I->R->eq[i_]) a_ = fmax(a_, fabs(I->res[I->n + i_])); else b_ = fmax(b_, I->Ds[i_] * fabs(I->res[I->n + i_])); }
        qp_printf("       [check: equality rows %.2e, inequality rows times Ds %.2e]\n", a_, b_); }
    if (I->chk_first) {
        static int cs = -1; if (cs < 0) { const char *e = qp_getenv("BRISK_QPCHKSKIP"); cs = e ? atoi(e) : 1; }
        I->chk_first = 0;
        if (cs && I->rf_du > 0 && !I->fullref) {
            double eg = 0; for (int j = 0; j < I->n; j++) eg += fabs(I->x[j] * I->res[j]);
            for (int i = 0; i < I->m; i++) eg += fabs(I->y[i] * I->res[I->n + i]);
            I->chk_skip = res_within(I, I->res, 1e-3) && eg <= 1e-3 * I->rf_gap;
            I->chk_fareq = res_within(I, I->res, 1e-6);
            I->chk_far = I->chk_fareq && eg <= 1e-6 * I->rf_gap;
        }
    }
    /* (as long as the residual falls: near the end the regularization delta is far larger than an active row's own
     * diagonal Ds^-1 and the refinement contracts slowly; stopped after six steps it left y inconsistent with the slacks'
     * multipliers and the dual residual stalled at 6.6e-8 on QPTEST) */
    static int rmode = -1; if (rmode < 0) { const char *e = qp_getenv("BRISK_QPREFINE"); rmode = e ? atoi(e) : 3; }
    const double rstop = rmode == 1 ? 1e-12 + 1e-13 * bn : rmode == 2 ? 1e-12 * bn : 0;
    /* (BRISK_QPREFINE=3, the default from 22 October 2026: on the 288 QPs 126,508 -> 28,319 refinement steps; 0 as before) an inexact Newton step: the solve's error in the dual (x) and the primal (row) equations
     * goes into the next residuals, (1 - alpha) r + alpha e, so it is refined until it is below a tenth of the present
     * dual and primal residuals (floors 1e-2 tol), not as far as the refinement goes */
    /* and the gap: the error e enters it as x'e_x + y'e_y (UBH1: an error of 1e-11 in the dual equations against x of
     * size 1e5 kept the gap at 1e-8 while mu fell to 1e-69) */
    { static int gm = -1; if (gm < 0) { const char *e = qp_getenv("BRISK_QPGMRES"); gm = e ? atoi(e) : 10; if (gm > 40) gm = 40; }
      if (gm > 0 && (rmode == 0 || rmode == 3)) { kgmres(I, gm, rn, rmode == 3); return; } }
    for (int it = 0; it < (rmode == 1 ? 10 : 60) && rn > rstop; it++) {
        if (rmode == 3 && I->rf_du > 0 && !I->fullref) {
            double eg = 0; for (int j = 0; j < I->n; j++) eg += fabs(I->x[j] * I->res[j]);
            for (int i = 0; i < I->m; i++) eg += fabs(I->y[i] * I->res[I->n + i]);
            if (res_within(I, I->res, 1.0) && eg <= I->rf_gap) break;
        }
        memcpy(I->tmp, I->res, sizeof(double) * N);
        kbase(I, I->tmp); I->nsolve++; I->nref++;
        for (int k = 0; k < N; k++) I->tmp[k] += I->sol[k];
        kmul(I, I->tmp, I->res);
        for (int k = 0; k < N; k++) I->res[k] = I->rhs[k] - I->res[k];
        const double rn2 = nrmi(N, I->res);
        if (!(rn2 < rn)) break;
        memcpy(I->sol, I->tmp, sizeof(double) * N);
        const double ratio = rn / rn2; rn = rn2;
        if ((rmode == 1 && ratio < 5) || (rmode == 2 && ratio < 1.1)) break;     /* contracting too slowly to be worth its solves */
        /* (22 October 2026, a test: BRISK_QPREFSTAG=r) the refinement ends once a step contracts the residual by less than r
         * (QCAPRI, QP: 60 steps a solve at 1.01-1.25 after the full refinement began) */
        { static double stag = -1; if (stag < 0) { const char *e = qp_getenv("BRISK_QPREFSTAG"); stag = e ? atof(e) : 0; }
          if (stag > 0 && ratio < stag) break; }
        if (env_on("BRISK_QPREFDBG", &g_refdbg)) qp_printf("       [refine %d] %.2e -> %.2e (x%.2f)\n", it, rn * ratio, rn, ratio);
    }
}

/* the direction for the complementarity right-hand sides ctl.. (sigma mu - t z - corrections), given the residuals */
#ifdef QP_VEC512
#define QP_MASK8(P) ((__mmask8)_mm_cmpneq_epi8_mask(_mm_loadl_epi64((const __m128i *)(P)), _mm_setzero_si128()))
#endif
#ifdef QP_VEC256
static inline __m256d qp_mask4(const char *p) { int v; memcpy(&v, p, 4); return _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_cvtepu8_epi64(_mm_cvtsi32_si128(v)), _mm256_setzero_si256())); }
static inline double qp_hmin4(__m256d v) { const __m128d m2 = _mm_min_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1)); return _mm_cvtsd_f64(_mm_min_sd(m2, _mm_unpackhi_pd(m2, m2))); }
#define QP_VMINSTEP4(V, DV, MK) { const __m256d k_ = _mm256_and_pd((MK), _mm256_cmp_pd((DV), zero, _CMP_LT_OQ)); if (_mm256_movemask_pd(k_)) va = _mm256_min_pd(_mm256_blendv_pd(big, _mm256_div_pd(_mm256_xor_pd((V), mz), (DV)), k_), va); }
#endif
/* (28 November 2026) the direction's loops over the rows eight at a time (BRISK_QPROWVEC=0: one at a time) */
static int qp_rowvec(void) { static int on = -1; if (on < 0) { const char *e = qp_getenv("BRISK_QPROWVEC"); on = !(e && atoi(e) == 0); } return on; }
static void direction_(Ipm *I);
static void direction(Ipm *I) {      /* (the stamps: each direction's time and its solve's) */
    static int st_ = -1; if (st_ < 0) st_ = qp_getenv("BRISK_QPSTAMP") != NULL;
    if (!st_) { direction_(I); return; }
    const double t0_ = now(); direction_(I); fprintf(stderr, "[qp stamp: a direction %.5f s]\n", now() - t0_);
}
static void direction_rhs_(Ipm *I) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    const int px = I->prox;
    if (px && !I->pxi) { I->pxi = xm(sizeof(double) * (n + 1)); I->plam = xm(sizeof(double) * (m + 1)); memcpy(I->pxi, I->x, sizeof(double) * n); memcpy(I->plam, I->y, sizeof(double) * m); }
    /* R1 = -rd + (ctl - zl rtl)/tl - (ctu + zu rtu)/tu;  rhs_x = -R1 */
    int j0_ = 0;
#ifdef QP_VEC512
    if (qp_rowvec() && n >= 16) {    /* (28 November 2026) eight columns a step under the masks of their bounds: the same operations */
        const __m512d mz = _mm512_set1_pd(-0.0), rr = _mm512_set1_pd(I->rho_ref);
        for (; j0_ + 8 <= n; j0_ += 8) {
            const int j = j0_;
            const __mmask8 ml = QP_MASK8(R->hl + j), mu = QP_MASK8(R->hu + j);
            __m512d r1 = _mm512_xor_pd(_mm512_loadu_pd(I->rd + j), mz);
            if (px) r1 = _mm512_sub_pd(r1, _mm512_mul_pd(rr, _mm512_sub_pd(_mm512_loadu_pd(I->x + j), _mm512_loadu_pd(I->pxi + j))));
            if (ml) r1 = _mm512_mask_add_pd(r1, ml, r1, _mm512_maskz_div_pd(ml, _mm512_sub_pd(_mm512_loadu_pd(I->ctl + j), _mm512_mul_pd(_mm512_loadu_pd(I->zl + j), _mm512_loadu_pd(I->rtl + j))), _mm512_loadu_pd(I->tl + j)));
            if (mu) r1 = _mm512_mask_sub_pd(r1, mu, r1, _mm512_maskz_div_pd(mu, _mm512_add_pd(_mm512_loadu_pd(I->ctu + j), _mm512_mul_pd(_mm512_loadu_pd(I->zu + j), _mm512_loadu_pd(I->rtu + j))), _mm512_loadu_pd(I->tu + j)));
            _mm512_storeu_pd(I->rhs + j, _mm512_xor_pd(r1, mz));
        }
    }
#elif defined(QP_VEC256)
    if (qp_rowvec() && n >= 8) {
        const __m256d mz = _mm256_set1_pd(-0.0), rr = _mm256_set1_pd(I->rho_ref);
        for (; j0_ + 4 <= n; j0_ += 4) {
            const int j = j0_;
            const __m256d ml = qp_mask4(R->hl + j), mu = qp_mask4(R->hu + j);
            __m256d r1 = _mm256_xor_pd(_mm256_loadu_pd(I->rd + j), mz);
            if (px) r1 = _mm256_sub_pd(r1, _mm256_mul_pd(rr, _mm256_sub_pd(_mm256_loadu_pd(I->x + j), _mm256_loadu_pd(I->pxi + j))));
            if (_mm256_movemask_pd(ml)) r1 = _mm256_blendv_pd(r1, _mm256_add_pd(r1, _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(I->ctl + j), _mm256_mul_pd(_mm256_loadu_pd(I->zl + j), _mm256_loadu_pd(I->rtl + j))), _mm256_loadu_pd(I->tl + j))), ml);
            if (_mm256_movemask_pd(mu)) r1 = _mm256_blendv_pd(r1, _mm256_sub_pd(r1, _mm256_div_pd(_mm256_add_pd(_mm256_loadu_pd(I->ctu + j), _mm256_mul_pd(_mm256_loadu_pd(I->zu + j), _mm256_loadu_pd(I->rtu + j))), _mm256_loadu_pd(I->tu + j))), mu);
            _mm256_storeu_pd(I->rhs + j, _mm256_xor_pd(r1, mz));
        }
    }
#endif
    for (int j = j0_; j < n; j++) {
        double r1 = -I->rd[j];
        if (px) r1 -= I->rho_ref * (I->x[j] - I->pxi[j]);
        if (R->hl[j]) r1 += (I->ctl[j] - I->zl[j] * I->rtl[j]) / I->tl[j];
        if (R->hu[j]) r1 -= (I->ctu[j] + I->zu[j] * I->rtu[j]) / I->tu[j];
        I->rhs[j] = -r1;
    }
    /* gs = -rs + (cwl - vl rwl)/wl - (cwu + vu rwu)/wu;  R2 = gs/Ds - rp (inequality), -rp (equality) */
    int i0_ = 0;
#ifdef QP_VEC512
    if (qp_rowvec() && m >= 16) {    /* (28 November 2026) eight rows a step under the masks of their kinds: the same operations */
        const __m512d mz = _mm512_set1_pd(-0.0), dr = _mm512_set1_pd(I->delta_ref);
        for (; i0_ + 8 <= m; i0_ += 8) {
            const int i = i0_;
            const __mmask8 me = QP_MASK8(R->eq + i), ml = QP_MASK8(R->gl + i) & (__mmask8)~me, mu = QP_MASK8(R->gu + i) & (__mmask8)~me, mi = (__mmask8)~me;
            if (mi) {
                __m512d gs = _mm512_xor_pd(_mm512_loadu_pd(I->rs + i), mz);
                if (ml) gs = _mm512_mask_add_pd(gs, ml, gs, _mm512_maskz_div_pd(ml, _mm512_sub_pd(_mm512_loadu_pd(I->cwl + i), _mm512_mul_pd(_mm512_loadu_pd(I->vl + i), _mm512_loadu_pd(I->rwl + i))), _mm512_loadu_pd(I->wl + i)));
                if (mu) gs = _mm512_mask_sub_pd(gs, mu, gs, _mm512_maskz_div_pd(mu, _mm512_add_pd(_mm512_loadu_pd(I->cwu + i), _mm512_mul_pd(_mm512_loadu_pd(I->vu + i), _mm512_loadu_pd(I->rwu + i))), _mm512_loadu_pd(I->wu + i)));
                _mm512_mask_storeu_pd(I->tmp + i, mi, gs);
                _mm512_mask_storeu_pd(I->rhs + n + i, mi, _mm512_sub_pd(_mm512_maskz_div_pd(mi, gs, _mm512_loadu_pd(I->Ds + i)), _mm512_loadu_pd(I->rp + i)));
            }
            if (me) {
                const __m512d nrp = _mm512_xor_pd(_mm512_loadu_pd(I->rp + i), mz);
                _mm512_mask_storeu_pd(I->rhs + n + i, me, px ? _mm512_add_pd(nrp, _mm512_mul_pd(dr, _mm512_sub_pd(_mm512_loadu_pd(I->plam + i), _mm512_loadu_pd(I->y + i)))) : nrp);
            }
        }
    }
#elif defined(QP_VEC256)
    if (qp_rowvec() && m >= 8) {     /* (the same, four rows a step: the masks as vectors, the lanes blended) */
        const __m256d mz = _mm256_set1_pd(-0.0), dr = _mm256_set1_pd(I->delta_ref), ones = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        for (; i0_ + 4 <= m; i0_ += 4) {
            const int i = i0_;
            const __m256d me = qp_mask4(R->eq + i), ml = _mm256_andnot_pd(me, qp_mask4(R->gl + i)), mu = _mm256_andnot_pd(me, qp_mask4(R->gu + i)), mi = _mm256_xor_pd(me, ones);
            const int bme = _mm256_movemask_pd(me);
            if (bme != 15) {
                __m256d gs = _mm256_xor_pd(_mm256_loadu_pd(I->rs + i), mz);
                if (_mm256_movemask_pd(ml)) gs = _mm256_blendv_pd(gs, _mm256_add_pd(gs, _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(I->cwl + i), _mm256_mul_pd(_mm256_loadu_pd(I->vl + i), _mm256_loadu_pd(I->rwl + i))), _mm256_loadu_pd(I->wl + i))), ml);
                if (_mm256_movemask_pd(mu)) gs = _mm256_blendv_pd(gs, _mm256_sub_pd(gs, _mm256_div_pd(_mm256_add_pd(_mm256_loadu_pd(I->cwu + i), _mm256_mul_pd(_mm256_loadu_pd(I->vu + i), _mm256_loadu_pd(I->rwu + i))), _mm256_loadu_pd(I->wu + i))), mu);
                _mm256_maskstore_pd(I->tmp + i, _mm256_castpd_si256(mi), gs);
                _mm256_maskstore_pd(I->rhs + n + i, _mm256_castpd_si256(mi), _mm256_sub_pd(_mm256_div_pd(gs, _mm256_loadu_pd(I->Ds + i)), _mm256_loadu_pd(I->rp + i)));
            }
            if (bme) {
                const __m256d nrp = _mm256_xor_pd(_mm256_loadu_pd(I->rp + i), mz);
                _mm256_maskstore_pd(I->rhs + n + i, _mm256_castpd_si256(me), px ? _mm256_add_pd(nrp, _mm256_mul_pd(dr, _mm256_sub_pd(_mm256_loadu_pd(I->plam + i), _mm256_loadu_pd(I->y + i)))) : nrp);
            }
        }
    }
#endif
    for (int i = i0_; i < m; i++) {
        if (R->eq[i]) { I->rhs[n + i] = px ? -I->rp[i] + I->delta_ref * (I->plam[i] - I->y[i]) : -I->rp[i]; continue; }
        double gs = -I->rs[i];
        if (R->gl[i]) gs += (I->cwl[i] - I->vl[i] * I->rwl[i]) / I->wl[i];
        if (R->gu[i]) gs -= (I->cwu[i] + I->vu[i] * I->rwu[i]) / I->wu[i];
        I->tmp[i] = gs;               /* kept for ds below (tmp is reused by ksolve: copied first) */
        I->rhs[n + i] = gs / I->Ds[i] - I->rp[i];
    }
}
/* the direction's other parts from the solve's (dx, dy) in sol and the rows' terms in tmp */
static void direction_rec_(Ipm *I) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    const int px = I->prox;
    (void)px;
    for (int i = 0; i < m; i++) I->dy[i] = I->sol[n + i];      /* (dx = the first n entries of sol: copied in the pass over the bounds below) */
    /* ds = A dx + rp (inequality rows); (14 November 2026) not computed when every row is an equality: ds is 0 there, and the
     * product was a fifth of a direction's products with A on the equality-constrained QPs of model predictive control */
    if (I->nineq) {
        for (int i = 0; i < m; i++) I->ds[i] = I->rp[i];
        if (R->cg) red_axpy_cols(R, I->sol, NULL, NULL, I->ds);
        else if (R->cr) for (int j = 0; j < n; j++) col_axpy(R, j, I->sol[j], I->ds);
        else if (I->p2i) { const int *pi = I->p2i; const double *pa = I->p2a; double *ds = I->ds;
            for (int j = 0; j < n; j++) { const double t = I->sol[j]; ds[pi[2 * j]] += pa[2 * j] * t; ds[pi[2 * j + 1]] += pa[2 * j + 1] * t; } }
        else for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->ds[R->Ai[p]] += R->Ax[p] * I->sol[j];
    }
    /* (28 November 2026, the QP developer; BRISK_QPSTEPFUSE=0: the separate pass) the step to the boundary is found as
     * the directions of the pairs are formed, from the values in hand: the same quotients and the same minimum as the
     * pass over the pairs after the direction (step_to_boundary's maxstep), which read the iterate and the direction
     * again, 16 vectors (ISO_100000, QP: 4.6 % of the instructions) */
    double a = 1e300;
#define QP_MINSTEP(V, DV) { if ((DV) < 0 && (V) + a * (DV) < 1e-12 * (V)) { const double t_ = -(V) / (DV); if (t_ < a) a = t_; } }     /* (the division only where the ratio can be below a: v + a dv < 0 within rounding, the same a) */
    int i1_ = 0;
#ifdef QP_VEC512
    if (qp_rowvec() && m >= 16) {    /* (28 November 2026) eight rows a step: the same quotients, the same minimum */
        __m512d va = _mm512_set1_pd(1e300); const __m512d zero = _mm512_setzero_pd(), mz = _mm512_set1_pd(-0.0);
#define QP_VMINSTEP(V, DV, MK) { const __mmask8 k_ = (MK) & _mm512_cmp_pd_mask((DV), zero, _CMP_LT_OQ); if (k_) va = _mm512_mask_min_pd(va, k_, _mm512_maskz_div_pd(k_, _mm512_xor_pd((V), mz), (DV)), va); }
        for (; i1_ + 8 <= m; i1_ += 8) {
            const int i = i1_;
            const __mmask8 me = QP_MASK8(R->eq + i), ml = QP_MASK8(R->gl + i) & (__mmask8)~me, mu = QP_MASK8(R->gu + i) & (__mmask8)~me;
            const __m512d ds = _mm512_loadu_pd(I->ds + i);
            if (me) _mm512_mask_storeu_pd(I->ds + i, me, zero);
            if (ml) { const __m512d w = _mm512_loadu_pd(I->wl + i), v = _mm512_loadu_pd(I->vl + i), dw = _mm512_add_pd(ds, _mm512_loadu_pd(I->rwl + i));
                      const __m512d dv = _mm512_maskz_div_pd(ml, _mm512_sub_pd(_mm512_loadu_pd(I->cwl + i), _mm512_mul_pd(v, dw)), w);
                      _mm512_mask_storeu_pd(I->dwl + i, ml, dw); _mm512_mask_storeu_pd(I->dvl + i, ml, dv); QP_VMINSTEP(w, dw, ml) QP_VMINSTEP(v, dv, ml) }
            if (mu) { const __m512d w = _mm512_loadu_pd(I->wu + i), v = _mm512_loadu_pd(I->vu + i), dw = _mm512_sub_pd(_mm512_xor_pd(_mm512_loadu_pd(I->rwu + i), mz), ds);
                      const __m512d dv = _mm512_maskz_div_pd(mu, _mm512_sub_pd(_mm512_loadu_pd(I->cwu + i), _mm512_mul_pd(v, dw)), w);
                      _mm512_mask_storeu_pd(I->dwu + i, mu, dw); _mm512_mask_storeu_pd(I->dvu + i, mu, dv); QP_VMINSTEP(w, dw, mu) QP_VMINSTEP(v, dv, mu) }
        }
#undef QP_VMINSTEP
        a = _mm512_reduce_min_pd(va);
    }
#elif defined(QP_VEC256)
    if (qp_rowvec() && m >= 8) {
        __m256d va = _mm256_set1_pd(1e300); const __m256d zero = _mm256_setzero_pd(), mz = _mm256_set1_pd(-0.0), big = _mm256_set1_pd(1e300);
        for (; i1_ + 4 <= m; i1_ += 4) {
            const int i = i1_;
            const __m256d me = qp_mask4(R->eq + i), ml = _mm256_andnot_pd(me, qp_mask4(R->gl + i)), mu = _mm256_andnot_pd(me, qp_mask4(R->gu + i));
            const __m256d ds = _mm256_loadu_pd(I->ds + i);
            if (_mm256_movemask_pd(me)) _mm256_maskstore_pd(I->ds + i, _mm256_castpd_si256(me), zero);
            if (_mm256_movemask_pd(ml)) { const __m256d w = _mm256_loadu_pd(I->wl + i), v = _mm256_loadu_pd(I->vl + i), dw = _mm256_add_pd(ds, _mm256_loadu_pd(I->rwl + i));
                      const __m256d dv = _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(I->cwl + i), _mm256_mul_pd(v, dw)), w);
                      _mm256_maskstore_pd(I->dwl + i, _mm256_castpd_si256(ml), dw); _mm256_maskstore_pd(I->dvl + i, _mm256_castpd_si256(ml), dv); QP_VMINSTEP4(w, dw, ml) QP_VMINSTEP4(v, dv, ml) }
            if (_mm256_movemask_pd(mu)) { const __m256d w = _mm256_loadu_pd(I->wu + i), v = _mm256_loadu_pd(I->vu + i), dw = _mm256_sub_pd(_mm256_xor_pd(_mm256_loadu_pd(I->rwu + i), mz), ds);
                      const __m256d dv = _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(I->cwu + i), _mm256_mul_pd(v, dw)), w);
                      _mm256_maskstore_pd(I->dwu + i, _mm256_castpd_si256(mu), dw); _mm256_maskstore_pd(I->dvu + i, _mm256_castpd_si256(mu), dv); QP_VMINSTEP4(w, dw, mu) QP_VMINSTEP4(v, dv, mu) }
        }
        a = qp_hmin4(va);
    }
#endif
    for (int i = i1_; i < m; i++) {
        if (R->eq[i]) { I->ds[i] = 0; continue; }
        if (R->gl[i]) { const double dw = I->ds[i] + I->rwl[i], dv = (I->cwl[i] - I->vl[i] * dw) / I->wl[i]; I->dwl[i] = dw; I->dvl[i] = dv; QP_MINSTEP(I->wl[i], dw) QP_MINSTEP(I->vl[i], dv) }
        if (R->gu[i]) { const double dw = -I->rwu[i] - I->ds[i], dv = (I->cwu[i] - I->vu[i] * dw) / I->wu[i]; I->dwu[i] = dw; I->dvu[i] = dv; QP_MINSTEP(I->wu[i], dw) QP_MINSTEP(I->vu[i], dv) }
    }
    int j1_ = 0;
#ifdef QP_VEC512
    if (qp_rowvec() && n >= 16) {    /* (28 November 2026) eight columns a step: the same quotients, the same minimum */
        __m512d va = _mm512_set1_pd(1e300); const __m512d zero = _mm512_setzero_pd(), mz = _mm512_set1_pd(-0.0);
#define QP_VMINSTEP(V, DV, MK) { const __mmask8 k_ = (MK) & _mm512_cmp_pd_mask((DV), zero, _CMP_LT_OQ); if (k_) va = _mm512_mask_min_pd(va, k_, _mm512_maskz_div_pd(k_, _mm512_xor_pd((V), mz), (DV)), va); }
        for (; j1_ + 8 <= n; j1_ += 8) {
            const int j = j1_;
            const __mmask8 ml = QP_MASK8(R->hl + j), mu = QP_MASK8(R->hu + j);
            const __m512d dx = _mm512_loadu_pd(I->sol + j); _mm512_storeu_pd(I->dx + j, dx);
            if (ml) { const __m512d t = _mm512_loadu_pd(I->tl + j), z = _mm512_loadu_pd(I->zl + j), dt = _mm512_add_pd(dx, _mm512_loadu_pd(I->rtl + j));
                      const __m512d dz = _mm512_maskz_div_pd(ml, _mm512_sub_pd(_mm512_loadu_pd(I->ctl + j), _mm512_mul_pd(z, dt)), t);
                      _mm512_mask_storeu_pd(I->dtl + j, ml, dt); _mm512_mask_storeu_pd(I->dzl + j, ml, dz); QP_VMINSTEP(t, dt, ml) QP_VMINSTEP(z, dz, ml) }
            if (mu) { const __m512d t = _mm512_loadu_pd(I->tu + j), z = _mm512_loadu_pd(I->zu + j), dt = _mm512_sub_pd(_mm512_xor_pd(_mm512_loadu_pd(I->rtu + j), mz), dx);
                      const __m512d dz = _mm512_maskz_div_pd(mu, _mm512_sub_pd(_mm512_loadu_pd(I->ctu + j), _mm512_mul_pd(z, dt)), t);
                      _mm512_mask_storeu_pd(I->dtu + j, mu, dt); _mm512_mask_storeu_pd(I->dzu + j, mu, dz); QP_VMINSTEP(t, dt, mu) QP_VMINSTEP(z, dz, mu) }
        }
#undef QP_VMINSTEP
        const double av_ = _mm512_reduce_min_pd(va); if (av_ < a) a = av_;
    }
#elif defined(QP_VEC256)
    if (qp_rowvec() && n >= 8) {
        __m256d va = _mm256_set1_pd(1e300); const __m256d zero = _mm256_setzero_pd(), mz = _mm256_set1_pd(-0.0), big = _mm256_set1_pd(1e300);
        for (; j1_ + 4 <= n; j1_ += 4) {
            const int j = j1_;
            const __m256d ml = qp_mask4(R->hl + j), mu = qp_mask4(R->hu + j);
            const __m256d dx = _mm256_loadu_pd(I->sol + j); _mm256_storeu_pd(I->dx + j, dx);
            if (_mm256_movemask_pd(ml)) { const __m256d t = _mm256_loadu_pd(I->tl + j), z = _mm256_loadu_pd(I->zl + j), dt = _mm256_add_pd(dx, _mm256_loadu_pd(I->rtl + j));
                      const __m256d dz = _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(I->ctl + j), _mm256_mul_pd(z, dt)), t);
                      _mm256_maskstore_pd(I->dtl + j, _mm256_castpd_si256(ml), dt); _mm256_maskstore_pd(I->dzl + j, _mm256_castpd_si256(ml), dz); QP_VMINSTEP4(t, dt, ml) QP_VMINSTEP4(z, dz, ml) }
            if (_mm256_movemask_pd(mu)) { const __m256d t = _mm256_loadu_pd(I->tu + j), z = _mm256_loadu_pd(I->zu + j), dt = _mm256_sub_pd(_mm256_xor_pd(_mm256_loadu_pd(I->rtu + j), mz), dx);
                      const __m256d dz = _mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(I->ctu + j), _mm256_mul_pd(z, dt)), t);
                      _mm256_maskstore_pd(I->dtu + j, _mm256_castpd_si256(mu), dt); _mm256_maskstore_pd(I->dzu + j, _mm256_castpd_si256(mu), dz); QP_VMINSTEP4(t, dt, mu) QP_VMINSTEP4(z, dz, mu) }
        }
        const double av_ = qp_hmin4(va); if (av_ < a) a = av_;
    }
#endif
    for (int j = j1_; j < n; j++) {
        const double dxj = I->sol[j]; I->dx[j] = dxj;
        if (R->hl[j]) { const double dt = dxj + I->rtl[j], dz = (I->ctl[j] - I->zl[j] * dt) / I->tl[j]; I->dtl[j] = dt; I->dzl[j] = dz; QP_MINSTEP(I->tl[j], dt) QP_MINSTEP(I->zl[j], dz) }
        if (R->hu[j]) { const double dt = -I->rtu[j] - dxj, dz = (I->ctu[j] - I->zu[j] * dt) / I->tu[j]; I->dtu[j] = dt; I->dzu[j] = dz; QP_MINSTEP(I->tu[j], dt) QP_MINSTEP(I->zu[j], dz) }
    }
#undef QP_MINSTEP
    I->astep = a;
}
static void direction_(Ipm *I) { direction_rhs_(I); ksolve(I); direction_rec_(I); }
static double maxstep(const double *v, const double *dv, const char *on, int k) {
    double a = 1e300; int i = 0;
#ifdef QP_VEC512
    if (k >= 16) {      /* (the same quotients and the same minimum, eight entries a step under the mask of on and dv < 0) */
        __m512d va = _mm512_set1_pd(1e300); const __m512d zero = _mm512_setzero_pd(), mz = _mm512_set1_pd(-0.0);
        for (; i + 8 <= k; i += 8) {
            const __m512d d = _mm512_loadu_pd(dv + i);
            __mmask8 mk = _mm512_cmp_pd_mask(d, zero, _CMP_LT_OQ);
            if (!mk) continue;
            mk &= (__mmask8)_mm_cmpneq_epi8_mask(_mm_loadl_epi64((const __m128i *)(on + i)), _mm_setzero_si128());
            if (!mk) continue;
            const __m512d t = _mm512_maskz_div_pd(mk, _mm512_sub_pd(mz, _mm512_loadu_pd(v + i)), d);
            va = _mm512_mask_min_pd(va, mk, t, va);
        }
        a = _mm512_reduce_min_pd(va);
    }
#endif
    for (; i < k; i++) if (on[i] && dv[i] < 0) { const double t = -v[i] / dv[i]; if (t < a) a = t; }
    return a;
}
/* (a diagnosis, BRISK_QPSTEPDBG) the pairs that block a step: per kind, how many reach the boundary within twice the
   step, and the first one with its value, its direction and its product over the mean product */
static void step_dbg(const Ipm *I, double a) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    const double *v[8] = {I->tl, I->zl, I->tu, I->zu, I->wl, I->vl, I->wu, I->vu};
    const double *dv[8] = {I->dtl, I->dzl, I->dtu, I->dzu, I->dwl, I->dvl, I->dwu, I->dvu};
    const double *pr[8] = {I->zl, I->tl, I->zu, I->tu, I->vl, I->wl, I->vu, I->wu};
    const char *hs[8] = {R->hl, R->hl, R->hu, R->hu, R->gl, R->gl, R->gu, R->gu};
    const int len[8] = {n, n, n, n, m, m, m, m}; const char *nm[8] = {"tl", "zl", "tu", "zu", "wl", "vl", "wu", "vu"};
    const int ng = I->nineq ? 8 : 4; double sp = 0; long np = 0;
    for (int g = 0; g < ng; g += 2) for (int i = 0; i < len[g]; i++) if (hs[g][i]) { sp += v[g][i] * pr[g][i]; np++; }
    const double mu = np ? sp / np : 1;
    fprintf(stderr, "[step %.3g, mean product %.2e:", a, mu);
    for (int g = 0; g < ng; g++) { int c = 0, am = -1; double mn = 1e300;
        for (int i = 0; i < len[g]; i++) if (hs[g][i] && dv[g][i] < 0) { const double t = -v[g][i] / dv[g][i]; if (t < 2 * a) c++; if (t < mn) { mn = t; am = i; } }
        if (c) fprintf(stderr, " %s %d (first %.3g at %d: value %.2e, direction %.2e, product/mean %.2e)", nm[g], c, mn, am, v[g][am], dv[g][am], v[g][am] * pr[g][am] / mu);
        if (c && g == 4 && qp_getenv("BRISK_QPSTEPDBG2")) { double s1 = 0, s2 = 0; int nb = 0, nr = 0;
            for (int i = 0; i < m; i++) if (hs[g][i] && dv[g][i] < 0 && -v[g][i] / dv[g][i] < 2 * a) { nb++; if (fabs(I->rp[i]) > 0.5 * fabs(dv[g][i])) nr++; s1 += fabs(I->rp[i]); s2 += fabs(I->ds[i] - I->rp[i]); }
            fprintf(stderr, " {row %d: rp %.2e, A dx %.2e, ds %.2e; blocking %d, of them %d with |rp| > |dw| / 2; sums |rp| %.2e |A dx| %.2e}", am, I->rp[am], I->ds[am] - I->rp[am], I->ds[am], nb, nr, s1, s2); } }
    fprintf(stderr, "]\n");
}
static double step_to_boundary(const Ipm *I) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    static int fu_ = -1; if (fu_ < 0) { const char *e_ = qp_getenv("BRISK_QPSTEPFUSE"); fu_ = !(e_ && atoi(e_) == 0); }
    if (fu_) return I->astep;      /* (found by the direction that was just formed) */
    double a = 1e300;
    a = fmin(a, maxstep(I->tl, I->dtl, R->hl, n)); a = fmin(a, maxstep(I->zl, I->dzl, R->hl, n));
    a = fmin(a, maxstep(I->tu, I->dtu, R->hu, n)); a = fmin(a, maxstep(I->zu, I->dzu, R->hu, n));
    if (!I->nineq) { if (qp_getenv("BRISK_QPSTEPDBG")) step_dbg(I, a); return a; }      /* (every row an equality: no row has a slack to keep positive) */
    a = fmin(a, maxstep(I->wl, I->dwl, R->gl, m)); a = fmin(a, maxstep(I->vl, I->dvl, R->gl, m));
    a = fmin(a, maxstep(I->wu, I->dwu, R->gu, m)); a = fmin(a, maxstep(I->vu, I->dvu, R->gu, m));
    if (qp_getenv("BRISK_QPSTEPDBG")) step_dbg(I, a);
    return a;
}

static void hmul_red(const Red *R, const double *x, double *y) {
    for (int j = 0; j < R->n; j++) y[j] = 0;
    for (int j = 0; j < R->n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) {
        const int i = R->Hi[p]; const double v = R->Hx[p];
        y[i] += v * x[j]; if (i != j) y[j] += v * x[i];
    }
}
static void compute_residuals(Ipm *I) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    hmul_red(R, I->x, I->hx);
    for (int j = 0; j < n; j++) {
        double r = I->hx[j] + R->c[j];
        if (R->hl[j]) r -= I->zl[j];
        if (R->hu[j]) r += I->zu[j];
        I->rd[j] = r;
    }
    if (R->cg) { const double *d = red_dot_cols(R, I->y); for (int j = 0; j < n; j++) I->rd[j] -= d[j]; }
    else if (R->cr) {
        QP_PAR_FOR(R->pA && !omp_in_parallel(), for (int j = 0; j < n; j++) I->rd[j] -= col_dot(R, j, I->y);)
    }
    else if (I->p2i) { const int *pi = I->p2i; const double *pa = I->p2a;
        for (int j = 0; j < n; j++) { I->rd[j] -= pa[2 * j] * I->y[pi[2 * j]]; I->rd[j] -= pa[2 * j + 1] * I->y[pi[2 * j + 1]]; } }
    else for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->rd[j] -= R->Ax[p] * I->y[R->Ai[p]];
    for (int i = 0; i < m; i++) I->rp[i] = 0;
    if (R->cg) red_axpy_cols(R, I->x, NULL, NULL, I->rp);
    else if (R->cr) for (int j = 0; j < n; j++) col_axpy(R, j, I->x[j], I->rp);
    else if (I->p2i) { const int *pi = I->p2i; const double *pa = I->p2a;
        for (int j = 0; j < n; j++) { const double t = I->x[j]; I->rp[pi[2 * j]] += pa[2 * j] * t; I->rp[pi[2 * j + 1]] += pa[2 * j + 1] * t; } }
    else for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->rp[R->Ai[p]] += R->Ax[p] * I->x[j];
    for (int i = 0; i < m; i++) {
        if (R->eq[i]) { I->rp[i] -= R->rl[i]; I->rs[i] = 0; continue; }
        I->rp[i] -= I->s[i];
        double r = I->y[i];
        if (R->gl[i]) { r -= I->vl[i]; I->rwl[i] = 0; }
        if (R->gu[i]) { r += I->vu[i]; I->rwu[i] = 0; }
        I->rs[i] = r;
    }
    for (int j = 0; j < n; j++) {
        if (R->hl[j]) I->rtl[j] = 0;          /* (the slacks are x - xl and xu - x exactly) */
        if (R->hu[j]) I->rtu[j] = 0;
    }
}
/* (29 November 2026) the larger of the relative primal and dual residuals at a start, as the method's measures at
 * iteration 0 (the choice of the start's units) */
static double start_merit(Ipm *I) {
    const Red *R = I->R; const int n = I->n, m = I->m;
    compute_residuals(I);
    double rpn = nrmi(m, I->rp);
    for (int j = 0; j < n; j++) { if (R->hl[j]) rpn = fmax(rpn, fabs(I->rtl[j])); if (R->hu[j]) rpn = fmax(rpn, fabs(I->rtu[j])); }
    for (int i = 0; i < m; i++) { if (R->gl[i]) rpn = fmax(rpn, fabs(I->rwl[i])); if (R->gu[i]) rpn = fmax(rpn, fabs(I->rwu[i])); }
    const double rdn = fmax(nrmi(n, I->rd), nrmi(m, I->rs));
    double bn = 1; const double cnrm = 1 + nrmi(n, R->c);
    for (int i = 0; i < m; i++) { if (fin(R->rl[i])) bn = fmax(bn, fabs(R->rl[i])); if (fin(R->ru[i])) bn = fmax(bn, fabs(R->ru[i])); }
    for (int j = 0; j < n; j++) { if (R->hl[j]) bn = fmax(bn, fabs(R->xl[j])); if (R->hu[j]) bn = fmax(bn, fabs(R->xu[j])); }
    const double dsz = fmax(cnrm - 1, fmax(nrmi(n, I->hx), fmax(nrmi(n, I->zl), fmax(nrmi(n, I->zu), nrmi(m, I->y)))));
    return fmax(rpn / (1 + bn + nrmi(n, I->x)), rdn / (1 + dsz));
}
/* (29 November 2026) the share of a start's pairs below a tenth of their mean product, outside the centrality correctors'
 * box [0.1, 10] sigma mu: the start in the units before the matrix scaling is taken only when it is centred about as well
 * as the one in the scaled units (that share larger by less than one half). Where the scaling's factors are spread
 * widely, the margin and the shifts in the units before it meet least-squares slacks of the scaled units, and the products
 * spread with the factors: on the owner's disparate_units QPs about 82 % of the pairs lie below a tenth of mu (none in the
 * scaled units) while the residuals nearly tie, and the start took 12 iterations instead of 7-9. On STADAT1-3 and
 * QPLIB_8938 (QPs), where that start gains 43-45 -> 13-21 iterations, the share is 23-33 % (bench/qp_r8/units/: 349 QPs,
 * every share between 0.4 and 0.6 gives the same choice) */
static double start_offbox(const Ipm *I) {
    const Red *R = I->R; double s = 0; long c = 0;
    for (int j = 0; j < I->n; j++) { if (R->hl[j]) { s += I->tl[j] * I->zl[j]; c++; } if (R->hu[j]) { s += I->tu[j] * I->zu[j]; c++; } }
    for (int i = 0; i < I->m; i++) { if (R->gl[i]) { s += I->wl[i] * I->vl[i]; c++; } if (R->gu[i]) { s += I->wu[i] * I->vu[i]; c++; } }
    if (c == 0) return 0;
    const double lo = 0.1 * s / (double)c; long k = 0;
    for (int j = 0; j < I->n; j++) { if (R->hl[j]) k += I->tl[j] * I->zl[j] < lo; if (R->hu[j]) k += I->tu[j] * I->zu[j] < lo; }
    for (int i = 0; i < I->m; i++) { if (R->gl[i]) k += I->wl[i] * I->vl[i] < lo; if (R->gu[i]) k += I->wu[i] * I->vu[i] < lo; }
    return (double)k / (double)c;
}
static double complementarity(const Ipm *I) {
    const Red *R = I->R; double s = 0;
    for (int j = 0; j < I->n; j++) { if (R->hl[j]) s += I->tl[j] * I->zl[j]; if (R->hu[j]) s += I->tu[j] * I->zu[j]; }
    for (int i = 0; i < I->m; i++) { if (R->gl[i]) s += I->wl[i] * I->vl[i]; if (R->gu[i]) s += I->wu[i] * I->vu[i]; }
    return s;
}
/* the smallest and the largest product of a slack and its multiplier (lo = HUGE_VAL, hi = 0 without any pair) */
static void compl_spread(const Ipm *I, double *lo, double *hi) {
    const Red *R = I->R; double a = HUGE_VAL, b = 0;
#define SPR(T, Z) { const double q_ = (T) * (Z); if (q_ < a) a = q_; if (q_ > b) b = q_; }
    for (int j = 0; j < I->n; j++) { if (R->hl[j]) SPR(I->tl[j], I->zl[j]); if (R->hu[j]) SPR(I->tu[j], I->zu[j]); }
    for (int i = 0; i < I->m; i++) { if (R->gl[i]) SPR(I->wl[i], I->vl[i]); if (R->gu[i]) SPR(I->wu[i], I->vu[i]); }
#undef SPR
    *lo = a; *hi = b;
}
/* the complementarity after a step of length a along the current direction */
static double compl_after(const Ipm *I, double a) {
    const Red *R = I->R; double s = 0;
    for (int j = 0; j < I->n; j++) {
        if (R->hl[j]) s += (I->tl[j] + a * I->dtl[j]) * (I->zl[j] + a * I->dzl[j]);
        if (R->hu[j]) s += (I->tu[j] + a * I->dtu[j]) * (I->zu[j] + a * I->dzu[j]);
    }
    for (int i = 0; i < I->m; i++) {
        if (R->gl[i]) s += (I->wl[i] + a * I->dwl[i]) * (I->vl[i] + a * I->dvl[i]);
        if (R->gu[i]) s += (I->wu[i] + a * I->dwu[i]) * (I->vu[i] + a * I->dvu[i]);
    }
    return s;
}
/* the point of the problem as given from the iteration's (unscaled, the fixed columns back, their multipliers from the
 * stationarity) */
static void extract(const QpProb *P, const Red *R, const Ipm *I, const double *fixval, QpRes *Res) {
    const int n0 = P->n, n = R->n, m = R->m;
    for (int j = 0; j < n0; j++) Res->x[j] = fixval[j];
    for (int k = 0; k < n; k++) {
        const int j = R->col0[k];
        Res->x[j] = R->bs * R->D[k] * I->x[k];
        double z = (R->hl[k] ? I->zl[k] : 0) - (R->hu[k] ? I->zu[k] : 0);
        Res->z[j] = z / (R->cs * R->bs * R->D[k]);
    }
    for (int k = 0; k < m; k++) Res->y[R->row0[k]] = R->E[k] * I->y[k] / (R->cs * R->bs);
    for (int t = 0; t < R->ns; t++) Res->y[R->srow[t]] = 0;          /* (extract runs every iteration: no stale value) */
    for (int t = 0; t < R->ncs; t++) Res->y[R->csrow[t]] = 0;
    /* the fixed columns' multipliers: z_j = (H x + c - A'y)_j (14 November 2026: the product with H only when there is
     * such a column; it was made at every iteration, a fifth of the time spent on the errors of an MPC QP) */
    if (R->nfixed != 0) {
        double *hx = xz(sizeof(double) * (n0 + 1)); qp_hmul(P, Res->x, hx);
        /* the rows of the equality cascade (reduce), last first: y_i = (H x + c - A'y)_j / a over the other rows of column j,
         * whose multipliers are known by then; the column's own multiplier 0 */
        for (int t = R->ncs - 1; t >= 0; t--) {
            const int i = R->csrow[t], j = R->cscol[t];
            double r = hx[j] + P->c[j];
            for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) if (P->Ai[p] != i) r -= P->Ax[p] * Res->y[P->Ai[p]];
            Res->y[i] = r / R->csa[t];
        }
        for (int j = 0; j < n0; j++) {
            int kept = 0; (void)kept;
            const double xlj = R->xlp ? R->xlp[j] : P->xl[j], xuj = R->xup ? R->xup[j] : P->xu[j];
            if (fin(xlj) && fin(xuj) && xuj - xlj <= 1e-12 * (1 + fabs(xlj))) {
                double r = hx[j] + P->c[j];
                for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) r -= P->Ax[p] * Res->y[P->Ai[p]];
                Res->z[j] = r;
            }
        }
        for (int t = 0; t < R->ncs; t++) Res->z[R->cscol[t]] = 0;
        free(hx);
    }
    /* the singleton rows: a column's multiplier z_j belongs to the bound that binds, the column's own or a row's (then
     * y_i = z_j / a and z_j = 0); ties to the column's own bound */
    for (int t = 0; t < R->ns; t++) {
        const int i = R->srow[t], j = R->scol[t]; const double a = R->sa[t], z = Res->z[j];
        if (qp_getenv("BRISK_QPSDBG")) qp_printf("     [singleton row %d: column %d, a %g, z %g, rl %g ru %g, xl %g xu %g -> %g %g, x %g]\n", i, j, a, z, P->rl[i], P->ru[i], P->xl[j], P->xu[j], R->xlp[j], R->xup[j], Res->x[j]);
        if (z == 0) continue;
        const double lo = fin(P->rl[i]) ? P->rl[i] / a : (a > 0 ? -QP_INF : QP_INF), hi = fin(P->ru[i]) ? P->ru[i] / a : (a > 0 ? QP_INF : -QP_INF);
        const double l = a > 0 ? lo : hi, u = a > 0 ? hi : lo;
        const double tl = 1e-12 * (1 + fabs(R->xlp[j])), tu = 1e-12 * (1 + fabs(R->xup[j]));
        if (z > 0 && fin(l) && fabs(l - R->xlp[j]) <= tl && !(fin(P->xl[j]) && P->xl[j] >= l - tl)) { Res->y[i] = z / a; Res->z[j] = 0; }
        else if (z < 0 && fin(u) && fabs(u - R->xup[j]) <= tu && !(fin(P->xu[j]) && P->xu[j] <= u + tu)) { Res->y[i] = z / a; Res->z[j] = 0; }
    }
}

/* (22 October 2026) the nested dissection of sparsechol.c as a candidate order for the QP method's system (it runs only
 * where AMD's flops are large for the graph's edges, within a time budget). BRISK_QPND: 0 never; 1 (the default) on the
 * system chosen, after the choice between the normal equations and the augmented system was made on AMD's counts, with
 * a budget of a fifth of the factorizations a QP solve takes (25: five factorizations' worth); 2 in every analysis of the
 * augmented system with the LP method's budget (the first test: QPLIB_8500 spent 16.6 s on the dissection of a system
 * that the normal equations then replaced). On the 17 of the 288 QPs where it runs: the shifted geometric mean of the
 * time 6.00 -> 5.34 s (QPLIB_8602 66.3 -> 47.6 s, the CVXQP*_L family 1.5-1.7 times faster; NNLS_100, whose augmented
 * system is nearly dense, 26.4 -> 29.3 s), the same statuses and iterations on all 288 */
static _Thread_local int qp_nd_now = 0;   /* (per thread: QP solves on several threads at once, as the SOCP solver's state, ISSUES 291) */
static int k_build_offsets(Ipm *I);
/* (1 November 2026) M leaves the model's memory (the route changes during a solve): its table goes with it; a table this
 * solve shares is handed to the solve, which frees it */
static void qp_memo_drop(Ipm *I) {
    QpIpmMemo *Q = g_qp_memo;
    if (!Q || Q->M != I->M) return;
    Q->M = NULL;
    if (Q->lm && Q->lm != I->lm) qp_ldl_free(Q->lm);      /* (the solve's own pointer stays the solve's to free) */
    Q->lm = NULL;
    if (Q->gmp && Q->gmp == I->gmp) { Q->gmp = Q->gmk = NULL; Q->gmo = NULL; Q->akey = 0; }
    else qp_memo_table_free(Q);
}
/* (24 October 2026, the SOCP developer) the largest factor the machine can hold: its physical memory at 12 bytes an entry
 * (the value and its row index), or the process's own memory limit when smaller; an analysis beyond it fails, and the method says so, instead of the allocation stopping
 * the process ("out of memory": QFLOW_100000, QP, a network flow on a random graph whose factor fills at any order) */
static size_t qp_fill_cap(void) {
    static size_t cap = 0;
    if (!cap) { const long pg = sysconf(_SC_PHYS_PAGES), ps = sysconf(_SC_PAGESIZE); double mem = pg > 0 && ps > 0 ? (double)pg * ps : 8e9;
        struct rlimit rl; if (getrlimit(RLIMIT_AS, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) mem = fmin(mem, (double)rl.rlim_cur);   /* (a process's own limit, ulimit -v) */
        cap = (size_t)fmin(mem / 12.0, (double)((size_t)1 << 32)); }
    return cap;
}
/* the nested dissection's budget in factorizations' worth (BRISK_QPNDB, a test) */
static double qp_nd_budget(void) { static double b = -1; if (b < 0) { const char *e = qp_getenv("BRISK_QPNDB"); b = e ? atof(e) : 5.0; } return b; }
static int qp_nd_mode(void) { static int m_ = -1; if (m_ < 0) { const char *e = qp_getenv("BRISK_QPND"); m_ = e ? atoi(e) : 1; } return m_; }

/* the augmented system's analysis and value offsets (I->K; 0, or 1 when the analysis fails) */
static _Thread_local int g_kfirst = 0;       /* (k_build's caller takes the full system as the one to factor: the order alone may be tried first) */
static _Thread_local size_t g_kcap = 0;      /* (when not 0: the analysis's cap on the factor's entries, in place of qp_fill_cap) */
static int k_build(Ipm *I) {
    Red *R = I->R; const int n = I->n, m = I->m, N = n + m;
    /* (15 November 2026, the QP developer; BRISK_QPLEANFIRST=0: the shared analysis first, as before) The analysis done
     * once when the column-by-column factorization is the one used. That factorization needs of the shared analysis only
     * the order and the two counts of its rule; the shared analysis's symbolic step, its supernodes and their row lists
     * were then computed for nothing, 10 % of the instructions of a solve of a banded QP of 512 variables (the ordering
     * another 5 %). Here: AMD's order alone (schol_amd_perm, through the kept orders), the elimination tree's postorder
     * and the counts from the factorization's own plan (qp_ldl_plan); when the flops exceed 400 times an upper bound on
     * the updates between supernodes the rule cannot hold and the shared analysis follows at once; otherwise the factor
     * is built, the updates counted exactly, and the rule "flops <= 400 updates, or flops <= 12.5 entries of the factor"
     * (k_schol_offsets's comment) decides. Not in the conjugate-gradient
     * mode (its code keeps the analyses of two systems), not for the nested dissection's trial. */
    {   static int lf = -1, lean = -1; static double lu = 0, lw = 0;
        if (lf < 0) { { const char *e = qp_getenv("BRISK_QPLEANW"); lw = e ? atof(e) : 12.5; } const char *e = qp_getenv("BRISK_QPLEANFIRST"); lf = !(e && atoi(e) == 0); e = qp_getenv("BRISK_QPLEAN"); lean = e ? atoi(e) : 1; e = qp_getenv("BRISK_QPLEANU"); lu = e ? atof(e) : 400.0; }
        I->lk_only = 0;
        if (lf && lean == 1 && g_kfirst && !I->hpc && !qp_nd_now && N > 0) {
            if (I->lk) { qp_ldl_free(I->lk); I->lk = NULL; }
            if (!I->sgn) { I->sgn = xm(N + 1); for (int k = 0; k < N; k++) I->sgn[k] = k < n ? -1 : 1; }
            if (!I->offHd) {
                I->offHd = xm(sizeof(size_t) * (n + 1)); I->offH = xm(sizeof(size_t) * ((size_t)R->Hp[n] + 1));
                I->offA = xm(sizeof(size_t) * ((size_t)R->Ap[n] + 1)); I->offR = xm(sizeof(size_t) * (m + 1));
            }
            size_t ne = 0;
            for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) ne++;
            const size_t neh = ne; ne += (size_t)R->Ap[n];
            /* (10 December 2026, the QP developer; BRISK_QPLEANSKIP=0: the trial always) the trial needs flops <= lu entries of
             * the factor (lu = 400). With c_k the k-th column's count, the flops are sum c_k^2 >= (sum c_k)^2 / N, so their
             * ratio to the entries is at least the entries over N, and the entries are at least the matrix's own lower
             * triangle (N + ne) in any order: when that is above lu N no order passes, and the ordering of the trial is not
             * made. A dense H: Q217-0335 (QP, 2,133 variables, 610 rows), 838 a column, the trial's ordering 0.125 s */
            static int lsk_ = -1; if (lsk_ < 0) { const char *e_ = qp_getenv("BRISK_QPLEANSKIP"); lsk_ = !(e_ && atoi(e_) == 0); }
            const int ltry_ = !(lsk_ && (double)ne + N > lu * (double)N);
            int *er = ltry_ ? brisk_try_malloc(sizeof(int) * (2 * ne + 2)) : NULL, *ec = er ? er + ne + 1 : NULL, *perm = brisk_try_malloc(sizeof(int) * ((size_t)N + 1));
            int *deg = brisk_try_calloc((size_t)N + 1, sizeof(int)), **nbr = brisk_try_malloc(sizeof(int *) * ((size_t)N + 1)), *pool = brisk_try_malloc(sizeof(int) * (2 * ne + 1));
            size_t *pos = brisk_try_malloc(sizeof(size_t) * (ne + 1 + (size_t)N + 1)), *dpos = pos ? pos + ne + 1 : NULL;
            QpLdl *F = NULL; double fl = 0, ub = 0, up = 0, nzl = 0;
            if (er && perm && deg && nbr && pool && pos) {
                size_t e = 0;
                for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) { er[e] = R->Hi[p]; ec[e] = j; e++; }
                for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { er[e] = n + R->Ai[p]; ec[e] = j; e++; }
                for (size_t t = 0; t < ne; t++) { deg[er[t]]++; deg[ec[t]]++; }
                { size_t o = 0; for (int k = 0; k < N; k++) { nbr[k] = pool + o; o += (size_t)deg[k]; deg[k] = 0; } }
                for (size_t t = 0; t < ne; t++) { nbr[ec[t]][deg[ec[t]]++] = er[t]; nbr[er[t]][deg[er[t]]++] = ec[t]; }
                int schol_amd_perm(int m_, const int *deg_, int *const *nbr_, int *perm_, double *flops_out, double *nnz_out);
                double afl = 0, anz = 0;
                if (schol_amd_perm(N, deg, nbr, perm, &afl, &anz) == 0 && !(afl > 0 && anz > 0 && afl > lu * anz)
                    && qp_ldl_plan(N, perm, ne, er, ec, &fl, &ub, &nzl) == 0 && (fl <= lu * ub || fl <= lw * nzl)) {
                    F = qp_ldl_build(N, perm, ne, er, ec, I->sgn, pos, dpos);
                    if (F) { up = qp_ldl_nupdates(F); if (!(fl <= lu * up || fl <= lw * nzl)) { qp_ldl_free(F); F = NULL; } }
                }
                if (qp_getenv("BRISK_QPLEANDBG")) fprintf(stderr, "[the order alone first: %d unknowns, flops %.4g, entries %.4g, updates %.0f (at most %.0f), %s]\n", N, fl, nzl, up, ub, F ? "the column-by-column factorization, no shared analysis" : "the shared analysis");
                if (F) {
                    e = 0;
                    for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) I->offH[p] = pos[e++];
                    for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->offA[p] = pos[neh + (size_t)p];
                    for (int j = 0; j < n; j++) I->offHd[j] = dpos[j];
                    for (int i = 0; i < m; i++) I->offR[i] = dpos[n + i];
                }
            }
            free(er); free(perm); free(deg); free(nbr); free(pool); free(pos);
            if (F) { I->lk = F; I->lk_only = 1; I->lk_want = 0; I->lk_const = 0; I->lk_fl = fl; I->lk_nz = (double)qp_ldl_nnz(F) + N; I->K = NULL; return 0; }
        }
    }
    /* the pattern of K: H's off-diagonal entries and A's entries */
    int *deg = xz(sizeof(int) * (N + 1));
    if (!I->hpc) for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) { deg[j]++; deg[R->Hi[p]]++; }      /* (hpc: the preconditioner's pattern, H's diagonal only) */
    for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { deg[j]++; deg[n + R->Ai[p]]++; }
    int **nbr = xm(sizeof(int *) * (N + 1)); long tot = 0; for (int k = 0; k < N; k++) tot += deg[k];
    int *pool = xm(sizeof(int) * (tot + 1)); { long o = 0; for (int k = 0; k < N; k++) { nbr[k] = pool + o; o += deg[k]; deg[k] = 0; } }
    if (!I->hpc) for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { const int i = R->Hi[p]; if (i != j) { nbr[j][deg[j]++] = i; nbr[i][deg[i]++] = j; } }
    for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int i = n + R->Ai[p]; nbr[j][deg[j]++] = i; nbr[i][deg[i]++] = j; }
    /* (the nested dissection of sparsechol.c tried against AMD when the caller asks: qp_nd_mode below) */
    if (qp_nd_now) schol_set_nd(1);
    /* (22 October 2026) AMD alone, as for the normal equations: on the 288 QPs the own orderings of sparsechol.c never gave
     * fewer flops than AMD (3 ties, 15 failures at the flop cap), and a failure costs about five factorizations' worth
     * (their explicit elimination graph's work grows with the flops they reach: CVXQP1_L 2.4 s, QPLIB_8567 2.1 s of a 7 s
     * solve). BRISK_QPOWN=1: as before */
    static int qown = -1; if (qown < 0) { const char *e = qp_getenv("BRISK_QPOWN"); qown = e && atoi(e) == 1; }
    /* (1 November 2026, the SOCP developer; the owner's QP benchmark) a nearly complete K (its own lower triangle at least 0.9
     * of N (N + 1) / 2: a dense H, as the portfolio QPs') analysed as dense: one supernode in the identity order, no
     * ordering of a complete graph (the portfolio QP of 512 variables and 5 rows: the minimum-degree ordering and the
     * analysis 37 million instructions a solve, against 18 million a factorization); the SOCP solver's rule for its normal
     * equations (schol_analyze_dense). BRISK_QPKDENSE=0: never */
    SChol *schol_analyze_dense(int m, int inplace);
    static int kdn = -1; if (kdn < 0) { const char *e = qp_getenv("BRISK_QPKDENSE"); kdn = !(e && atoi(e) == 0); }
    const int kdense_ = kdn && N > 0 && 0.5 * (double)tot + N >= 0.9 * 0.5 * (double)N * (N + 1);
    const int ao_ = qown || kdense_ ? -2 : schol_set_amd(3);
    I->K = N > 0 ? (kdense_ ? schol_analyze_dense(N, 0) : schol_analyze_adj(N, deg, nbr, g_kcap ? g_kcap : qp_fill_cap())) : NULL;
    if (kdense_ && !I->K) I->K = schol_analyze_adj(N, deg, nbr, g_kcap ? g_kcap : qp_fill_cap());
    if (ao_ != -2) schol_set_amd(ao_);
    schol_set_nd(0);
    I->K = qp_amalg(I->K, N);
    free(deg); free(nbr); free(pool);
    if (N > 0 && !I->K) return 1;
    return k_build_offsets(I);
}

/* (23 October 2026, the night, the default; BRISK_QPAMALG=0: exact supernodes; =f > 0 and < 1: that fraction whatever the
 * factor) a factor with long columns
 * (at least 100 entries of L per unknown) analysed again, its ordering kept, with its supernodes relaxed (a node merged
 * into its parent while the explicit zeros stay below 0.3 of the merged panel, 64 columns at most), the SOCP solver's rule:
 * the QP method ran on the exact supernodes, narrow on its augmented systems (QPLIB_8602, QP: 18 factorizations of 8.8e9
 * flops in 37.6 s, 4.2 GF/s; relaxed 10.0 s, 47.6 -> 22.7 s in total); where the columns are short (ISO_100000, OBST_300:
 * 2 and 33 entries per unknown) the merge cost 4-10 %. On the 299 QPs no status changed, the iterations the same (but
 * QPLIB_8602 17 -> 18); paired times (one thread): QPLIB_8567 and CVXQP3_L 3.7 -> 2.3-2.5 s, QPLIB_8559 2.8 -> 1.9, NNLS_50
 * 5.1 -> 3.9 (4.1 by the rule), NNLS_100 25.9 -> 19.6, QPLIB_8785 2.3 -> 1.8; QPLIB_8500 (108 entries per unknown) 28.5 ->
 * 30.4. An analysis without its own ordering (a dense factor) is left as it is */
static SChol *qp_amalg(SChol *S, int nunk) {
    static double qam = -1; if (qam < 0) { const char *e = qp_getenv("BRISK_QPAMALG"); qam = e ? atof(e) : 1; }
    if (!S || !(qam > 0) || nunk <= 0) return S;
    const double f = qam >= 1 ? 0.3 : qam;
    if (qam >= 1 && (double)schol_nnz(S) < 100.0 * nunk) return S;
    /* (1 November 2026) the merged width uncapped up to 1024 for this system (sparsechol.c, schol_set_amalg_width): the zero
     * fraction f bounds the explicit zeros; the cap of 64 kept a chain of wide stage blocks in thousands of narrow
     * supernodes (the 128-mass MPC plant, QP: 5,185 -> 414 supernodes, the factorizations 6.5 -> 1.45 s). BRISK_QPAMALGW: the cap */
    int schol_set_amalg_width(int w);
    static int qw = -1; if (qw < 0) { const char *e = qp_getenv("BRISK_QPAMALGW"); qw = e ? atoi(e) : 1024; }
    const int ow = schol_set_amalg_width(qw);
    SChol *S2 = schol_reanalyze_amalg(S, f);
    schol_set_amalg_width(ow);
    return S2;
}
/* the augmented system's signs and value offsets for the analysis in I->K */
static int k_build_offsets(Ipm *I) {
    Red *R = I->R; const int n = I->n, m = I->m, N = n + m;
    if (!I->sgn) { I->sgn = xm(N + 1); for (int k = 0; k < N; k++) I->sgn[k] = k < n ? -1 : 1; }
    if (I->K) { schol_set_signs(I->K, I->sgn); schol_set_dynpiv(I->K, 1e-8); }
    if (!I->offHd) {
        I->offHd = xm(sizeof(size_t) * (n + 1)); I->offH = xm(sizeof(size_t) * ((size_t)R->Hp[n] + 1));
        I->offA = xm(sizeof(size_t) * ((size_t)R->Ap[n] + 1)); I->offR = xm(sizeof(size_t) * (m + 1));
    }
    /* (the column-by-column factorization of qpldl.c is decided here, by the analysis's work per update, and built at
     * the first factorization that uses K: lk_build) */
    if (I->lk) { qp_ldl_free(I->lk); I->lk = NULL; }
    I->lk_const = 0;
    {   static int lean = -1; static double lu = 0, lw = 0;
        if (lean < 0) { const char *e = qp_getenv("BRISK_QPLEANW"); lw = e ? atof(e) : 12.5; e = qp_getenv("BRISK_QPLEAN"); lean = e ? atoi(e) : 1; e = qp_getenv("BRISK_QPLEANU"); lu = e ? atof(e) : 400.0; }
        I->lk_want = 0;
        if (I->K && N > 0 && lean && schol_perm(I->K)) {
            const double fl = schol_flops(I->K), up = lean == 2 ? 0 : schol_nupdates(I->K);
            I->lk_want = lean == 2 || fl <= lu * up || fl <= lw * (double)schol_nnz(I->K);
            if (qp_getenv("BRISK_QPLEANDBG")) fprintf(stderr, "[lean: %d unknowns, %.0f updates, nnz %zu, flops %.4g, flops/update %.1f, %s]\n", N, up, schol_nnz(I->K), fl, fl / fmax(up, 1.0), I->lk_want ? "used" : "not used");
        }
    }
    /* (the places of the entries in the shared factorization's values are looked up only when it is the one used: a
     * search per entry, which the column-by-column factorization's analysis replaces by its own places) */
    if (!I->lk_want) { const double to_ = now(); k_schol_offsets(I); if (qp_getenv("BRISK_QPSTAMP")) fprintf(stderr, "[qp stamp: the places of the entries in the shared factorization %.3f ms]\n", 1e3 * (now() - to_)); }
    return 0;
}

/* the normal equations given up for the augmented system, analysed now when it was not at the start (BRISK_QPNEFALL=0:
 * never); returns 1 when the augmented system is in use */
static int ne_to_augmented(Ipm *I, int *k_lazy) {
    static int fall = -1; if (fall < 0) { const char *e = qp_getenv("BRISK_QPNEFALL"); fall = e ? atoi(e) : 1; }
    if (!fall) return 0;
    if (!I->Kspare && *k_lazy) {         /* (not analysed at the start: now) */
        SChol *Ms = I->M; I->M = NULL;
        if (k_build(I) == 0) I->Kspare = I->K; else if (I->K) { schol_free(I->K); }
        I->K = NULL; I->M = Ms; *k_lazy = 0;
    }
    if (!I->Kspare) return 0;
    qp_memo_drop(I);
    if (I->M) schol_free(I->M);
    if (I->lm) { qp_ldl_free(I->lm); I->lm = NULL; }
    I->M = NULL; I->K = I->Kspare; I->Kspare = NULL;
    if (I->sne) { if (!I->sne_memo) qp_stagene_free(I->sne); else qp_stagene_values(I->sne, NULL, NULL); I->sne = NULL; }      /* (a kept one's copy of A's values is this solve's: dropped) */
    return 1;
}
/* (14 November 2026, the QP developer; BRISK_QPWARM=0: never) The start of a persistent model's re-solve from its last
 * optimal point (x, y, z on the problem the method was given, kept in the model's memory), for a sequence of QPs whose
 * costs and bounds change a little from one to the next (a receding horizon).
 *
 * An optimal point is not a start as it is: each of its pairs (slack, multiplier) has one member at zero, and an
 * interior-point iteration cannot leave such a pair. The point is therefore re-centred: every pair is set to the product
 * mu, the slack mu / z where the multiplier z is the large member (the bound stays active, its multiplier kept), the
 * multiplier mu / t where the slack t is; x and the inequality rows' values are moved into their bounds by those slacks.
 * mu follows from how far the point is from solving the new problem. A point of the central path with complementarity mu
 * lies at a distance of the order of mu from the solution (in the scaled problem, away from degeneracy), and the last
 * solution lies at a distance of the order of its residual on the new data from the new solution: the point is given
 * the complementarity mu = a hundredth of that residual r (the larger of the primal and the dual one, as the iteration
 * measures them). A small change of the data gives a small mu and a few iterations; when r reaches the standard start's
 * own complementarity (wmu0, of the model's last solve from that start), the point is no better than the standard
 * start, whose residuals are small by construction, and 0 is returned. (27 November 2026, the QP developer; until then
 * mu = r and the test at a tenth of wmu0) The hundredth and the test at wmu0 itself, with HPIPM's step rule in the
 * re-solve: on 72 MPC streams of 20 re-solves (bench/qp_r3/warm, wn) 716 + 1,619 + 1,512 warm iterations against
 * 1,729 + 2,323 + 2,422 for the mild, switching and tracking streams, no stream more, every re-solve OPTIMAL and its
 * objective within 3.3e-8 of the old rule's (the step rule in every solve, w4: 716 + 1,470 + 1,484); mu = 1e-4 r taken always blocked a bound that had to leave the active set (up to 245 iterations against 101),
 * 1e-3 r two streams. (Yildirim and Wright 2002 and John and Yildirim 2008
 * study such starts: the complementarity to return to grows with the size of the change.) Returns 1 with the iterate
 * set. */
static int ipm_warm_start(Ipm *I, const QpProb *P, const QpIpmMemo *Q, int verbose) {
    static int on = -1; if (on < 0) { const char *e = qp_getenv("BRISK_QPWARM"); on = e ? atoi(e) : 1; }
    if (!on) return 0;
    const Red *R = I->R; const int n = I->n, m = I->m, n0 = P->n;
    const double sb = R->bs, sc = R->cs;
    /* the columns' multipliers of the problem as given, a singleton row's multiplier back on its column (the row became a
     * bound of that column) */
    double *zo = xm(sizeof(double) * (n0 + 1)), *zs = I->rd;
    memcpy(zo, Q->wz, sizeof(double) * n0);
    for (int t = 0; t < R->ns; t++) zo[R->scol[t]] += R->sa[t] * Q->wy[R->srow[t]];
    for (int k = 0; k < n; k++) { const int j = R->col0[k]; I->x[k] = Q->wx[j] / (sb * R->D[k]); zs[k] = zo[j] * sc * sb * R->D[k]; }
    for (int i = 0; i < m; i++) I->y[i] = Q->wy[R->row0[i]] * sc * sb / R->E[i];
    free(zo);
    /* the point's residuals on the new data, as the iteration measures them */
    hmul_red(R, I->x, I->hx);
    double rdn = 0, rpn = 0;
    for (int i = 0; i < m; i++) I->s[i] = 0;
    for (int j = 0; j < n; j++) {
        double a = 0; const double xj = I->x[j];
        for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { a += R->Ax[p] * I->y[R->Ai[p]]; I->s[R->Ai[p]] += R->Ax[p] * xj; }
        rdn = fmax(rdn, fabs(I->hx[j] + R->c[j] - a - zs[j]));
        if (R->hl[j]) rpn = fmax(rpn, R->xl[j] - xj);
        if (R->hu[j]) rpn = fmax(rpn, xj - R->xu[j]);
    }
    for (int i = 0; i < m; i++) {
        if (R->eq[i]) { rpn = fmax(rpn, fabs(I->s[i] - R->rl[i])); continue; }
        if (R->gl[i]) rpn = fmax(rpn, R->rl[i] - I->s[i]);
        if (R->gu[i]) rpn = fmax(rpn, I->s[i] - R->ru[i]);
    }
    const double r = fmax(rdn, rpn);
    double mu = r;
    if (qp_getenv("BRISK_QPWARMDBG")) fprintf(stderr, "[warm start: residuals dual %.2e primal %.2e, mu %.2e, the standard start's mu %.2e]\n", rdn, rpn, mu, Q->wmu0);
    {   static double acc = -1; if (acc < 0) { const char *e = qp_getenv("BRISK_QPWARMA"); acc = e ? atof(e) : 1.0; }
        if (!(mu < acc * Q->wmu0) || !(r < HUGE_VAL)) return 0; }
    {   static double f = -1; if (f < 0) { const char *e = qp_getenv("BRISK_QPWARMF"); f = e ? atof(e) : 1e-2; } mu *= f; }
    mu = fmax(mu, 1e-9 * Q->wmu0);
    const double sq = sqrt(mu);
    /* the columns: x into its bounds by the slacks its multipliers ask for, then every pair at the product mu */
    for (int k = 0; k < n; k++) {
        double x = I->x[k];
        const double zl = fmax(zs[k], 0.0), zu = fmax(-zs[k], 0.0);
        double dl = zl >= sq ? mu / zl : sq, du = zu >= sq ? mu / zu : sq;
        if (R->hl[k] && R->hu[k]) {
            const double w = R->xu[k] - R->xl[k];
            if (dl + du > w) { dl = w * dl / (dl + du); x = R->xl[k] + dl; }
            else x = fmin(fmax(x, R->xl[k] + dl), R->xu[k] - du);
        } else if (R->hl[k]) x = fmax(x, R->xl[k] + dl);
        else if (R->hu[k]) x = fmin(x, R->xu[k] - du);
        I->x[k] = x;
        if (R->hl[k]) { I->tl[k] = x - R->xl[k]; I->zl[k] = mu / I->tl[k]; }
        if (R->hu[k]) { I->tu[k] = R->xu[k] - x; I->zu[k] = mu / I->tu[k]; }
    }
    /* the inequality rows: s = A x at the moved x, into its bounds likewise; their multiplier from the slacks' */
    for (int i = 0; i < m; i++) I->s[i] = 0;
    for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->s[R->Ai[p]] += R->Ax[p] * I->x[j];
    for (int i = 0; i < m; i++) {
        if (R->eq[i]) continue;
        double s = I->s[i];
        const double vl = fmax(I->y[i], 0.0), vu = fmax(-I->y[i], 0.0);
        double dl = vl >= sq ? mu / vl : sq, du = vu >= sq ? mu / vu : sq;
        if (R->gl[i] && R->gu[i]) {
            const double w = R->ru[i] - R->rl[i];
            if (dl + du > w) { dl = w * dl / (dl + du); s = R->rl[i] + dl; }
            else s = fmin(fmax(s, R->rl[i] + dl), R->ru[i] - du);
        } else if (R->gl[i]) s = fmax(s, R->rl[i] + dl);
        else if (R->gu[i]) s = fmin(s, R->ru[i] - du);
        I->s[i] = s; I->y[i] = 0;
        if (R->gl[i]) { I->wl[i] = s - R->rl[i]; I->vl[i] = mu / I->wl[i]; I->y[i] += I->vl[i]; }
        if (R->gu[i]) { I->wu[i] = R->ru[i] - s; I->vu[i] = mu / I->wu[i]; I->y[i] -= I->vu[i]; }
    }
    if (verbose) qp_printf("start: the model's last solution, re-centred at a complementarity of %.1e (its residual on the new data %.1e; the\n"
                           "       standard start's complementarity %.1e)\n", mu, r, Q->wmu0);
    return 1;
}
/* (14 November 2026, the QP developer) The errors on the problem as given, computed at every iteration (qp_errors: the
 * products A x, A'y and H x, the rows' sums of |a_ij x_j| and their numbers of terms), with what does not depend on the
 * point kept for the solve (the numbers of terms, |A|, the work vectors) and the three passes over A done over runs of
 * neighbouring rows by the vector kernels (|a_ij x_j| = |a_ij| |x_j| exactly, so that sum is a product with |A|). On the
 * mass-spring plant of 160 stages and 48 masses (1.9 million entries in A) the errors were 60 ms of a 550 ms solve.
 * Without runs in A (pe->ok 0), or with quadratic rows, qp_errors itself is called: the same bits as before. */
typedef struct { int ok, pabs; int *cr, *crr, *crl, *crq, *nt; double *aabs, *ax, *at, *r, *aty, *xa; int n, m, dA; size_t na; } PErr;   /* (dA: P's A dense, as Red's) */
static void perr_free(PErr *E) { free(E->cr); free(E->crr); free(E->crl); free(E->crq); free(E->nt); free(E->aabs); free(E->ax); free(E->at); free(E->r); free(E->aty); free(E->xa); memset(E, 0, sizeof *E); }
/* (27 November 2026) the runs depend on the pattern alone: when the reduced matrix R has the pattern of the problem as
 * given (no column or row removed, no entry dropped), its runs are copied, not found again (a pass over A's entries less on
 * a cold solve; the same arrays, the same bits) */
static int runs_copy(const Red *R, const QpProb *P, int **cr, int **crr, int **crl, int **crq) {
    const int n = P->n; const size_t na = (size_t)P->Ap[n];
    if (!R || R->n != n || (size_t)R->Ap[n] != na || memcmp(R->Ap, P->Ap, sizeof(int) * ((size_t)n + 1)) || memcmp(R->Ai, P->Ai, sizeof(int) * na)) return -1;
    if (!R->cr) return 0;
    const size_t nr = (size_t)R->cr[n];
    int *c = brisk_try_malloc(sizeof(int) * ((size_t)n + 1)), *r = brisk_try_malloc(sizeof(int) * (nr + 1)), *l = brisk_try_malloc(sizeof(int) * (nr + 1)), *q = brisk_try_malloc(sizeof(int) * (nr + 1));
    if (!c || !r || !l || !q) { free(c); free(r); free(l); free(q); return -1; }
    memcpy(c, R->cr, sizeof(int) * ((size_t)n + 1)); memcpy(r, R->crr, sizeof(int) * nr); memcpy(l, R->crl, sizeof(int) * nr); memcpy(q, R->crq, sizeof(int) * nr);
    *cr = c; *crr = r; *crl = l; *crq = q;
    return 1;
}
static void perr_build(PErr *E, const QpProb *P, const Red *R) {
    memset(E, 0, sizeof *E); E->n = P->n; E->m = P->m; E->na = (size_t)P->Ap[P->n];
    if (P->nqc > 0 || P->m <= 0) return;
    {   const int cp = runs_copy(R, P, &E->cr, &E->crr, &E->crl, &E->crq);
        /* (27 November 2026) cp 0: R has no runs, either because they were not worth keeping or because they are not found
         * yet: the stage path sets the errors' structures up before the runs, from the rows as they were, and so takes
         * the general routine (qp_errors). P's own runs in that case were measured on the 12 MPC QPs of the benchmark
         * (bench/qp_r3/setup/ab_perruns.txt): no gain within the noise, 0.6 ms more set-up on the largest; not kept.
         * Without runs the structures still hold the work arrays and the rows' numbers of terms, and perr_errors takes the
         * entries one by one as qp_errors does (the same sums in the same order, so the same bits), with A'y in the same
         * pass over a column and nothing counted or allocated a call: 0.6 -> 0.35 ms an evaluation on that QP */
        if (cp == 0 || (cp < 0 && !csc_runs(P->n, P->Ap, P->Ai, &E->cr, &E->crr, &E->crl, &E->crq))) { E->cr = E->crr = E->crl = E->crq = NULL; } }
    if (E->cr) {      /* (29 November 2026: a dense A, every column one run of all rows: the products by four consecutive columns) */
        static int da_ = -1; if (da_ < 0) { const char *e_ = qp_getenv("BRISK_QPDENSEA"); da_ = !(e_ && atoi(e_) == 0); }
        int d = da_ && P->m > 0 && (long)P->Ap[P->n] == (long)P->m * P->n;
        for (int j = 0; j < P->n && d; j++) d = E->cr[j + 1] - E->cr[j] == 1 && E->crr[E->cr[j]] == 0 && E->crl[E->cr[j]] == P->m;
        E->dA = d; }
    const int n = P->n, m = P->m; const size_t na = (size_t)P->Ap[n];
    E->pabs = qp_errors_pabs();
    E->ax = brisk_try_malloc(sizeof(double) * ((size_t)m + 1)); E->r = brisk_try_malloc(sizeof(double) * ((size_t)n + 1)); E->aty = brisk_try_malloc(sizeof(double) * ((size_t)n + 1));
    E->at = E->pabs == 1 ? NULL : malloc(sizeof(double) * ((size_t)m + 1));
    E->aabs = NULL;      /* (27 November 2026: the absolute values are taken in the product, qp_vaxpy_abs: a copy of A less a solve) */
    E->nt = E->pabs == 0 ? calloc((size_t)m + 1, sizeof(int)) : NULL;
    if (!E->ax || !E->r || !E->aty || (E->pabs != 1 && !E->at) || (E->pabs == 0 && !E->nt)) { perr_free(E); return; }
    if (E->nt) for (size_t p = 0; p < na; p++) E->nt[P->Ai[p]]++;
    E->ok = 1;
}
static void qp_memo_pe_free(void *pe) { if (pe) { perr_free(pe); free(pe); } }
/* the errors' structures for the solve: the model's for its own problem (15 November 2026: they depend on its A alone), else built */
static void pe_setup(PErr *PE, int *pe_shared, const QpProb *P, const Red *R) {
    if (g_qp_memo && g_qp_own && P->nqc == 0) {
        PErr *pm = g_qp_memo->pe;
        if (pm && (pm->n != P->n || pm->m != P->m || pm->na != (size_t)P->Ap[P->n])) { qp_memo_pe_free(pm); pm = NULL; g_qp_memo->pe = NULL; }
        if (!pm) { pm = malloc(sizeof(PErr)); if (pm) { perr_build(pm, P, R); g_qp_memo->pe = pm; } }
        if (pm) { *PE = *pm; *pe_shared = 1; }
    }
    if (!*pe_shared) perr_build(PE, P, R);
}
static void perr_errors(const PErr *E, const QpProb *P, const double *x, const double *y, const double *z, double *epri, double *edual, double *egap) {
    if (!E->ok) { qp_errors(P, x, y, z, epri, edual, egap); return; }
    const int n = P->n, m = P->m;      /* (28 November 2026: a point that is not finite is found by the core's own check, the same errors) */
    memset(E->ax, 0, sizeof(double) * (size_t)m);
    if (E->at) memset(E->at, 0, sizeof(double) * (size_t)m);
    if (!E->cr) {           /* (no runs: the entries one by one, as qp_errors, A'y in the same pass) */
        const int *Ap = P->Ap, *Ai = P->Ai; const double *Ax = P->Ax; double *ax = E->ax, *at = E->at, *aty = E->aty;
        if (at) for (int j = 0; j < n; j++) { const double xj = x[j]; double a = 0;
            for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int i = Ai[p]; const double v = Ax[p]; ax[i] += v * xj; at[i] += fabs(v * xj); a += v * y[i]; } aty[j] = a; }
        else for (int j = 0; j < n; j++) { const double xj = x[j]; double a = 0;
            for (int p = Ap[j]; p < Ap[j + 1]; p++) { const int i = Ai[p]; const double v = Ax[p]; ax[i] += v * xj; a += v * y[i]; } aty[j] = a; }
        qp_hmul(P, x, E->r);
        qp_errors_core(P, x, y, z, E->ax, E->at, E->nt, E->r, E->aty, 0.0, epri, edual, egap, NULL);
        return;
    }
    if (E->dA) {      /* (the same updates of A x in the columns' order, four columns a call; the sums of each column from zero) */
        const int n4 = n / 4 * 4; const double *A = P->Ax;
        for (int j = 0; j < n4; j += 4) { const double *a = A + (size_t)j * m;
            qp_vaxpy4(m, E->ax, a, a + m, a + 2 * m, a + 3 * m, x[j], x[j + 1], x[j + 2], x[j + 3]);
            if (E->at) for (int c = 0; c < 4; c++) qp_vaxpy_abs(m, E->at, a + (size_t)c * m, fabs(x[j + c])); }
        for (int j = n4; j < n; j++) { run_axpy(m, E->ax, A + (size_t)j * m, x[j]); if (E->at) qp_vaxpy_abs(m, E->at, A + (size_t)j * m, fabs(x[j])); }
        qp_hmul(P, x, E->r);
        for (int j = 0; j < n4; j += 4) { const double *a = A + (size_t)j * m; double e[4];
            qp_vdot4(m, a, a + m, a + 2 * m, a + 3 * m, y, e); for (int c = 0; c < 4; c++) E->aty[j + c] = 0.0 + e[c]; }
        for (int j = n4; j < n; j++) E->aty[j] = 0.0 + run_dot(m, A + (size_t)j * m, y);
        qp_errors_core(P, x, y, z, E->ax, E->at, E->nt, E->r, E->aty, 0.0, epri, edual, egap, NULL);
        return;
    }
    for (int j = 0; j < n; j++) {
        const double xj = x[j], axj = fabs(xj);
        for (int t = E->cr[j]; t < E->cr[j + 1]; t++) {
            run_axpy(E->crl[t], E->ax + E->crr[t], P->Ax + E->crq[t], xj);
            if (E->at) qp_vaxpy_abs(E->crl[t], E->at + E->crr[t], P->Ax + E->crq[t], axj);
        }
    }
    qp_hmul(P, x, E->r);
    /* (a column's sum is its own: the same bits on the threads) */
    QP_PAR_FOR(P->Ap[n] >= 200000 && !omp_in_parallel(), for (int j = 0; j < n; j++) { double a = 0; for (int t = E->cr[j]; t < E->cr[j + 1]; t++) a += run_dot(E->crl[t], P->Ax + E->crq[t], y + E->crr[t]); E->aty[j] = a; })
    qp_errors_core(P, x, y, z, E->ax, E->at, E->nt, E->r, E->aty, 0.0, epri, edual, egap, NULL);
}
/* the stage-wise factorizations' mode for the tests (tests/qp_test.c compares the paths in one process): as BRISK_QPSTAGE,
 * -1 back to the environment's or the default */
static _Thread_local int g_stage_mode = -1;
void qp_ipm_stage_mode(int mode) { g_stage_mode = mode; }
static int qp_solve_ipm_once(const QpProb *P, const QpOpts *opt, QpRes *Res);
/* (23 October 2026, the SOCP developer) the interior-point method, and once more with other dependent rows dropped when the
 * first solve's largest primal error is on a dropped row. A dropped row's residual is the combination of its kept rows'
 * residuals; those are at rounding level against their own terms, so a dropped row whose terms are small against theirs
 * inherits an error of order one against its own (QPLIB_9002, QP: flows to 8e9, the dropped rows' terms 1e-6 to 1e-2, the
 * primal error stuck at 1e-6 while the scaled problem converged). The second solve drops, in each dependence, the row
 * with the largest terms at the first solve's point (qp_dep_rows' priorities); the better result is returned */
static int qp_solve_ipm_body(const QpProb *P, const QpOpts *opt, QpRes *Res);
int qp_solve_ipm(const QpProb *P, const QpOpts *opt, QpRes *Res) {     /* (1 November 2026: the solve's one deadline, qp.c) */
    /* (the BLAS library is put on one thread where the stage-wise path is taken, qp_solve_ipm_once; ISSUES 890) */
    qp_deadline_enter(opt, P); const int st = qp_solve_ipm_body(P, opt, Res); qp_deadline_leave(); return st;
}
static int qp_solve_ipm_body(const QpProb *P, const QpOpts *opt, QpRes *Res) {
    const double t0 = now();
    const int m0 = P->m, n0 = P->n;
    char *dead = calloc((size_t)m0 + 1, 1);
    g_qp_dead = dead;
    int st = qp_solve_ipm_once(P, opt, Res);
    g_qp_dead = NULL;
    int any = 0; for (int i = 0; i < m0 && dead; i++) any |= dead[i];
    if (dead && any && Res->x && (st == QP_REDUCED || st == QP_NUMERICAL || st == QP_MAXIT)) {
        /* the rows' terms at the point, and the row of the largest primal error (as qp_errors measures it) */
        double *ax = calloc((size_t)m0 + 1, sizeof(double)), *at = calloc((size_t)m0 + 1, sizeof(double));
        for (int j = 0; j < n0; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { ax[P->Ai[p]] += P->Ax[p] * Res->x[j]; at[P->Ai[p]] += fabs(P->Ax[p] * Res->x[j]); }
        double ew = 0; int iw = -1;
        for (int i = 0; i < m0; i++) {
            double v = 0;
            if (fin(P->rl[i]) && ax[i] < P->rl[i]) v = (P->rl[i] - ax[i]) / (1 + fmax(fabs(P->rl[i]), at[i]));
            if (fin(P->ru[i]) && ax[i] > P->ru[i]) v = (ax[i] - P->ru[i]) / (1 + fmax(fabs(P->ru[i]), at[i]));
            if (v > ew) { ew = v; iw = i; }
        }
        if (iw >= 0 && dead[iw]) {
            if (opt && opt->verbose) qp_printf("the largest primal error (%.1e) on row %d, dropped as dependent: solved again with the dependent rows chosen by their activity\n", ew, iw);
            QpRes R2; memset(&R2, 0, sizeof R2);
            g_qp_rowprio = at;
            const int st2 = qp_solve_ipm_once(P, opt, &R2);
            g_qp_rowprio = NULL;
            const double e1 = fmax(Res->pres, fmax(Res->dres, Res->gap)), e2 = fmax(R2.pres, fmax(R2.dres, R2.gap));
            const double t1 = Res->time;
            if (st2 == QP_OPTIMAL || (st2 == QP_REDUCED && e2 < e1)) { qp_res_free(Res); *Res = R2; st = st2; }
            else qp_res_free(&R2);
            Res->resolves = 1; Res->t_first = t1;
        }
        free(ax); free(at);
    }
    free(dead);
    Res->time = now() - t0;
    return st;
}
/* (31 October 2026, the SOCP developer; ISSUES 725) the default log of the QP route: one row per iteration of the problem as
 * read (objectives with the constant term, errors, gap, mu, step, time); the method's other lines are the diagnosis (-v) */
extern int g_log_brief;
void brisk_log_head(int ipm);
void brisk_log_row(int it, double po, double dob, double pinf, double dinf, double gap, double mu, double step, double t);
int g_qp_user_head = 0;     /* (the table's head printed in this run of the log; main.c resets it) */
static int qp_solve_ipm_once(const QpProb *P, const QpOpts *opt, QpRes *Res) {
    const double t0 = now();
    QpOpts od; if (!opt) { qp_default_opts(&od); opt = &od; }
    const int verbose = qp_getenv("BRISK_QPVERBOSE") ? atoi(qp_getenv("BRISK_QPVERBOSE")) : opt->verbose, maxit = opt->maxit > 0 ? opt->maxit : 200;
    const double tol = opt->tol > 0 ? opt->tol : 1e-8;
    memset(Res, 0, sizeof(*Res));
    const int n0 = P->n, m0 = P->m;
    Res->x = xz(sizeof(double) * (n0 + 1)); Res->y = xz(sizeof(double) * (m0 + 1)); Res->z = xz(sizeof(double) * (n0 + 1));
    double *fixval = xz(sizeof(double) * (n0 + 1)), c0add = 0;
    Red Rd; Red *R = &Rd;
    int warm_ = 0;                      /* 1: this solve starts from the persistent model's last optimal point */
    int blas1_ = 0;                     /* 1: the BLAS library was put on one thread for this solve (the stage-wise path) */
    PErr PE; memset(&PE, 0, sizeof PE); int pe_shared_ = 0, pe_done_ = 0;  /* the errors on the problem as given: what is kept for the solve (perr_build, before the iteration) */
    static int stmp_ = -1; if (stmp_ < 0) stmp_ = qp_getenv("BRISK_QPSTAMP") != NULL;   /* (2 November 2026, a diagnosis: the setup's steps timed) */
    if (stmp_) fprintf(stderr, "[qp stamp: the interior-point method entered]\n");
    const double tst0_ = now();
    const int rrc = reduce_m(P, R, fixval, &c0add);
    if (stmp_) fprintf(stderr, "[qp stamp: reduce %.4f s]\n", now() - tst0_);
    if (rrc == 2) {
        const int j = abs(g_qp_ray) - 1; Res->x[j] = g_qp_ray > 0 ? 1.0 : -1.0;
        Res->status = QP_DUAL_INFEASIBLE; Res->time = now() - t0; free(fixval);
        if (verbose) qp_printf("presolve: column %s has no entries in the rows or the quadratic term, a cost of %.3g and no bound in its descent\n  direction: unbounded (the solution holds the direction)\n",
                               P->cname && P->cname[j] ? P->cname[j] : "?", P->c[j]);
        return Res->status;
    }
    if (rrc) {
        Res->status = QP_PRIMAL_INFEASIBLE; Res->time = now() - t0; free(fixval);
        if (verbose) qp_printf("presolve: a row or a column with contradictory bounds: primal infeasible\n");
        return Res->status;
    }
    const int n = R->n, m = R->m;
    {   int nf_ = 0;         /* (the test of extract()) */
        for (int j = 0; j < n0; j++) { const double xlj = R->xlp ? R->xlp[j] : P->xl[j], xuj = R->xup ? R->xup[j] : P->xu[j]; nf_ += fin(xlj) && fin(xuj) && xuj - xlj <= 1e-12 * (1 + fabs(xlj)); }
        R->nfixed = nf_; }
    /* (14 November 2026, the QP developer) the stage-wise factorizations (qpstage.c): the unknowns sorted into levels, the
     * system block tridiagonal over them and factored on dense blocks, with no symbolic analysis. BRISK_QPSTAGE=1 (the
     * default): the normal equations by stage when H is diagonal and the automatic rule below accepts them; 3: whenever H
     * is diagonal and the blocks fit in memory; 2: the augmented system by stage, whatever H (a test: no gain yet over the
     * general path); 0: never */
    /* (27 November 2026) the stage-wise normal equations' structure (taken at the analysis below) decided here, on the
     * reduced pattern alone, before the runs and the equilibration */
    static int stmode_env = -1; if (stmode_env < 0) { const char *e = qp_getenv("BRISK_QPSTAGE"); stmode_env = e ? atoi(e) : 1; }
    const int stmode = g_stage_mode >= 0 ? g_stage_mode : stmode_env;       /* (qp_ipm_stage_mode: the tests' own choice) */
    QpStageNe *sne_e = NULL; int sne_memo_e = 0, sbuilt_ = 0; const double ts_e = now(); uint64_t key_e = 0;      /* (sbuilt_: built in this solve, not found in the model's memory) */
        if ((stmode == 3 || stmode == 1) && n > 0 && m > 0) {      /* (the normal equations by stage: H diagonal) */
            int dg_ = 1; for (int j = 0; j < n && dg_; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) { dg_ = 0; break; }
            if (dg_) {
                /* (a persistent model keeps the levels and the blocks' memory between its solves, under a key of the
                 * constraint matrix's pattern after the presolve: a re-solve with new costs and bounds finds them) */
                uint64_t key_ = 0;
                const int sfast_ = g_qp_memo && R->fast && g_qp_memo->sgen == g_qp_memo->rgen && (stmode == 1 || stmode == 3) && g_qp_memo->smode == stmode;      /* (27 November 2026: also the requested stage path, 3, under its own mode) */      /* (the kept reduction's own structure, or its refusal: no key) */
                if (g_qp_memo && !sfast_) { char *z_ = xz(n + 1); key_ = qp_pat_key(m, n, R->Ap, R->Ai, z_); free(z_); }
                key_e = key_;
                if (g_qp_memo && R->shared && !R->fast && (stmode == 1 || stmode == 3)) { g_qp_memo->sgen = g_qp_memo->rgen; g_qp_memo->sgk = key_; g_qp_memo->smode = stmode; }
                if (sfast_) { if (g_qp_memo->sne && g_qp_memo->skey == g_qp_memo->sgk) { sne_e = g_qp_memo->sne; sne_memo_e = 1; } }
                else if (g_qp_memo && g_qp_memo->sne && g_qp_memo->skey == key_) { sne_e = g_qp_memo->sne; sne_memo_e = 1; }
                else if (g_qp_memo && stmode == 1 && key_ && g_qp_memo->srej == key_) { /* (turned away at an earlier solve of the model) */ }
                else {
                    const double own_ = (double)n + m + R->Ap[n] + R->Hp[n]; double inf_[4];
                    const double tb_ = now();
                    sne_e = qp_stagene_build(n, m, R->Ap, R->Ai, qp_fill_cap(), stmode == 1 ? own_ : 0.0, inf_); sbuilt_ = sne_e != NULL;
                    if (stmp_) fprintf(stderr, "[qp stamp: the stage structure's build %.4f s]\n", now() - tb_);
                    if (!sne_e && stmode == 1 && inf_[2] > 0) {
                        if (g_qp_memo) g_qp_memo->srej = key_;
                        if (verbose >= 2) qp_printf("  [normal equations by stage not taken: factor entries %.2f of the augmented system's own, width %.1f, forming %.2g of the factorization's work]\n",
                                                    inf_[0] / own_, inf_[1], inf_[3] / fmax(inf_[2], 1.0));
                    }
                    if (sne_e && g_qp_memo) { if (g_qp_memo->sne) qp_stagene_free(g_qp_memo->sne); g_qp_memo->sne = sne_e; g_qp_memo->skey = key_; sne_memo_e = 1; }
                }
            }
            /* (BRISK_QPSTAGE=1, the automatic rule) Taken when all four hold; each says where the stage-wise factorization
             * has an advantage by its structure, and the A/B of 14 November on the 61 files of the QP sets that pass the
             * first two (bench/qp_1114/res/ab1.txt) shows the other two.
             * (1) M is dense inside its levels: at least half of the diagonal blocks' factorization work is work that no
             * ordering of a sparse factorization of M avoids (qp_stagene_dense); otherwise (wide levels with sparse blocks:
             * grids, networks) a sparse factorization with its own ordering does far less.
             * (2) The stage factor has at most four times the entries the augmented system has before any fill (the general
             * path takes the normal equations at once at twice, for a sparse factor): a dense M over a sparse A (dense
             * columns: lasso, support vector machines, 200 times and more) stays with the general path, which keeps such
             * columns apart or factors the augmented system.
             * (3) The blocks are at least one vector step wide, 8 rows, by the width weighted with the work: the advantage is
             * the dense kernels' rate, and on a chain of blocks of 1 to 5 rows (a tridiagonal or narrow-band M: isotonic
             * regression, total variation, LISWET, STADAT) there is none: the sparse factorization does the same operations
             * with less overhead a level (1.2 to 1.7 times faster there).
             * (4) The factorization's work is at least the forming's: with many columns over few rows (portfolio and
             * return models: forming 40 to 1,000 times the factorization) the time is the forming's, which the general path
             * does by dense products. */
            if (sne_e && stmode == 1 && (qp_stagene_dense(sne_e) < 0.5 || qp_stagene_lnz(sne_e) > 4.0 * ((double)n + m + R->Ap[n] + R->Hp[n]) ||
                                          qp_stagene_width(sne_e) < 8.0 || qp_stagene_fact_work(sne_e) < qp_stagene_form_work(sne_e))) {
                if (verbose >= 2) qp_printf("  [normal equations by stage not taken: dense share of the diagonal blocks %.2f, factor entries %.2f of the augmented system's own, width %.1f, forming %.2g of the factorization's work]\n",
                                            qp_stagene_dense(sne_e), qp_stagene_lnz(sne_e) / ((double)n + m + R->Ap[n] + R->Hp[n]), qp_stagene_width(sne_e),
                                            qp_stagene_form_work(sne_e) / fmax(qp_stagene_fact_work(sne_e), 1.0));
                if (!sne_memo_e) qp_stagene_free(sne_e);
                sne_e = NULL;
            }
            /* (27 November 2026) A structure just built for a one-shot solve or for the model's kept reduction: the reduced
             * problem's rows are put in the stage order (qp_stagene_rows_in_order), in place, in the model's own arrays too
             * (the pattern and the row map), before the runs of neighbouring rows are found and before the equilibration,
             * which then scales (and a model keeps) the rows in that order: the scaling's factors are the same, its sweeps
             * take maxima. The forming then reads A's own values: on an MPC QP of 6,448 variables no copy of its 312,048
             * values a solve and no index of their places (3.75 MB less memory), and A's columns in half as many runs of
             * neighbouring rows. The errors' structures are set up before, from the rows as they were (their runs are
             * those of the problem as given). Not for a reduction the model does not keep: its next solve would not find
             * the structure under its key. BRISK_QPSTROWS=0: the rows left as they were, with the copy, as before */
            if (sne_e) {
                static int sro = -1; if (sro < 0) { const char *e = qp_getenv("BRISK_QPSTROWS"); sro = !(e && atoi(e) == 0); }
                if (sro && sbuilt_ && !R->fast && (!g_qp_memo || R->shared) && !R->cr) {
                    const double tp_ = now();
                    pe_setup(&PE, &pe_shared_, P, R); pe_done_ = 1;
                    if (stmp_) fprintf(stderr, "[qp stamp: the errors' structures %.4f s]\n", now() - tp_);
                    int *perm_ = xm(sizeof(int) * (m + 1)); const double to_ = now();
                    if (qp_stagene_rows_in_order(sne_e, R->Ap, R->Ai, R->Ax, NULL, perm_)) {
                        red_rows_permute(R, perm_);
                        /* (the model's key of the structure: its re-solves from the kept reduction find it by sgk; a reduction
                         * made again from the problem, its rows as they were, must not, so the key is not the pattern's) */
                        if (g_qp_memo) { const uint64_t k2_ = (key_e ^ 0x9E3779B97F4A7C15ull) | 1u;
                                         g_qp_memo->skey = k2_; if (R->shared && (stmode == 1 || stmode == 3)) g_qp_memo->sgk = k2_; }
                    }
                    free(perm_);
                    if (stmp_) fprintf(stderr, "[qp stamp: the rows put in the stage order %.4f s]\n", now() - to_);
                }
            }
        }
    { const double tr_ = now();
      if (!R->fast) {
          red_runs(R); red_groups(R);
          if (R->shared && g_qp_memo) { QpIpmMemo *Q_ = g_qp_memo; Q_->rcr = R->cr; Q_->rcrr = R->crr; Q_->rcrl = R->crl; Q_->rcrq = R->crq; Q_->rpA = R->pA;
                                        Q_->rcg = R->cg; Q_->rcgu = R->cgu; Q_->rcrs = R->crs; }   /* (the runs and their groups go with the kept reduction) */
      }
      red_group_bufs(R);
      if (stmp_) fprintf(stderr, "[qp stamp: the runs of neighbouring rows %.4f s]\n", now() - tr_); }
    { const double te_ = now(); const char *e = qp_getenv("BRISK_QPNOSCALE"); equilibrate(R, e ? 0 : 20); if (stmp_) fprintf(stderr, "[qp stamp: equilibrate %.4f s]\n", now() - te_); }
    if (verbose) {
        long nh = R->Hp[n], na = R->Ap[n]; int neq = 0, nb = 0; for (int i = 0; i < m; i++) neq += R->eq[i]; for (int j = 0; j < n; j++) nb += R->hl[j] + R->hu[j];
        qp_printf("BRISK QP interior-point method: n = %d, m = %d (%d equalities), %ld entries in H (lower), %ld in A, %d finite bounds; %d fixed columns substituted, %d rows without bounds or entries dropped",
               n, m, neq, nh, na, nb, n0 - n, m0 - m - (g_qp_ndep > 0 ? g_qp_ndep : 0));
        if (g_qp_ndep > 0) qp_printf(", %d equality rows dropped as linear combinations of others", g_qp_ndep);
        qp_printf("\n");
        double dmn = 1e300, dmx = 0, emn = 1e300, emx = 0;
        for (int j = 0; j < n; j++) { dmn = fmin(dmn, R->D[j]); dmx = fmax(dmx, R->D[j]); }
        for (int i = 0; i < m; i++) { emn = fmin(emn, R->E[i]); emx = fmax(emx, R->E[i]); }
        qp_printf("scaling: columns [%.1e, %.1e], rows [%.1e, %.1e], primal variables %.1e, cost %.1e\n", dmn, dmx, emn, emx, R->bs, R->cs);
    }
    Ipm I_; Ipm *I = &I_; memset(I, 0, sizeof(*I));
    I->R = R; I->n = n; I->m = m;
    for (int i = 0; i < m; i++) I->nineq += !R->eq[i];
    const int N = n + m;
    I->N = 0; for (int j = 0; j < n; j++) I->N += R->hl[j] + R->hu[j]; for (int i = 0; i < m; i++) I->N += R->gl[i] + R->gu[i];
    double **vecs[] = { &I->x, &I->dx, &I->tl, &I->tu, &I->zl, &I->zu, &I->dtl, &I->dtu, &I->dzl, &I->dzu, &I->rd, &I->rtl, &I->rtu, &I->ctl, &I->ctu, &I->Dx, &I->Hdiag };
    for (size_t k = 0; k < sizeof(vecs) / sizeof(vecs[0]); k++) *vecs[k] = xz(sizeof(double) * (n + 1));
    double **vecr[] = { &I->y, &I->dy, &I->s, &I->ds, &I->wl, &I->wu, &I->vl, &I->vu, &I->dwl, &I->dwu, &I->dvl, &I->dvu, &I->rs, &I->rp, &I->rwl, &I->rwu, &I->cwl, &I->cwu, &I->Ds };
    for (size_t k = 0; k < sizeof(vecr) / sizeof(vecr[0]); k++) *vecr[k] = xz(sizeof(double) * (m + 1));
    I->rhs = xz(sizeof(double) * (N + 1)); I->sol = xz(sizeof(double) * (N + 1)); I->res = xz(sizeof(double) * (N + 1));
    I->work = xz(sizeof(double) * (2 * (size_t)N + 2 * (size_t)m + 2)); I->tmp = xz(sizeof(double) * (N + 1)); I->hx = xz(sizeof(double) * (N + 1));
    for (int k = 0; k < 15; k++) I->kd[k] = xz(sizeof(double) * ((size_t)(k < 7 ? n : m) + 1));
    ipm_pairs(I);
    if (stmp_) fprintf(stderr, "[qp stamp: the method's vectors %.4f s after the entry]\n", now() - tst0_);
    for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] == j) I->Hdiag[j] += R->Hx[p];
    const double ta = now();
    /* the triangular solves in sequence: the task-parallel solve allocates per node, and a QP's KKT factor has mostly
     * nodes of one column (BOYD1: 93,279 unknowns; 7 s an iteration with the tasks) */
    { static int seq = -1; if (seq < 0) { const char *e = qp_getenv("BRISK_QPSOLVEPAR"); seq = !(e && atoi(e)); } schol_set_solve_seq(seq); }
    /* (15 November 2026, ISSUES 890; BRISK_QPBLAS1=0: as before, the library's own threads) the BLAS library on one
     * thread for the whole solve, and the shared factorization's large nodes by its fixed tiles on this solve's threads
     * (the SOCP solver's settings): the results then do not depend on the library's thread count. BRISK_QPBLAS1=1, 3, 4:
     * one route of the factorization for every problem (qp_schol_factor), tests */
    int ptn_old_ = -1, b1lev_ = 0;
    {   static int b1 = -1; if (b1 < 0) { const char *e = qp_getenv("BRISK_QPBLAS1"); b1 = e ? atoi(e) : 2; }      /* (2: the route chosen by the analysis, qp_schol_factor; 0: the library's own threads, as before) */
        if (b1) {
            int nt_ = 1;
#ifdef _OPENMP
            if (!omp_in_parallel()) nt_ = omp_get_max_threads();
#endif
            blas_one_begin(); blas1_ = 1;
            ptn_old_ = schol_panel_threads(); schol_set_panel_threads(nt_); schol_set_cone_tiles(1);
            {   static double tm_ = -2; if (tm_ < -1) { const char *e = qp_getenv("BRISK_QPTOPMAX"); tm_ = e ? atof(e) : -1; }   /* (a test: the SOCP solver sets 1) */
                if (tm_ >= 0) schol_set_part_topmax(tm_); }
            b1lev_ = b1; I->b1 = b1; if (b1 >= 2) schol_set_solve_nt(nt_);
        }
    }
    /* the augmented system K is built here unless the normal equations are chosen below without it (22 October 2026:
     * when M's factor is at most twice K's own entries, a lower bound of K's factor; QPLIB_9008, a million variables:
     * K's analysis ran out of memory at 8 GB, and PORTF_100's took 9 s for a factor not used) */
    int k_lazy = 0;
    {   /* (the stage-wise structure decided after the reduction, above) */
        {
            if (sne_e) {
                I->sne = sne_e; I->sne_memo = sne_memo_e;
                /* The stage-wise path runs its own fixed chunks and its two ends on the threads, each chunk one library
                 * call: the BLAS library is put on one thread from here to the end of the solve (blas_one.h), so that
                 * the bits do not depend on its thread count and its threads do not compete with the solver's. The
                 * general path is left as it was (ISSUES 890: its direct LAPACK calls on large dense matrices use the
                 * library's threads). */
                if (!blas1_) { blas_one_begin(); blas1_ = 1; }
                /* (27 November 2026) A structure just built for a one-shot solve or for the model's kept reduction: the
                 * reduced problem's rows are put in the stage order (qp_stagene_rows_in_order), in place, in the model's
                 * own arrays too (the pattern, the row map, the scaled values and the rows' scaling), so that its re-solves
                 * find them so. The forming then reads A's own values: on an MPC QP of 6,448 variables no copy of its
                 * 312,048 values a solve and no index of their places (3.75 MB less memory). The errors' structures are
                 * set up before, from the rows as they were (their runs are those of the problem as given). Not for a
                 * reduction the model does not keep: its next solve would not find the structure under its key.
                 * BRISK_QPSTROWS=0: the rows left as they were, with the copy, as before */
                qp_stagene_values(I->sne, R->Ap, R->Ax);     /* (A's values in the forming's order, once a solve: A is final here) */
                if (!I->dne) I->dne = xm(sizeof(double) * (n + 1));
                I->se = xz(sizeof(double) * (m + 1)); k_lazy = 1;
                if (stmp_) fprintf(stderr, "[qp stamp: the blocks' values from A %.4f s after the entry]\n", now() - tst0_);
                if (verbose) qp_printf("normal equations by stage: %d levels, the widest block %d, %.2e operations to form, %.2e a factorization,\n"
                                       "                           %.2e a solve, %zu entries in the blocks (dense share %.2f, factor entries %.2f of the augmented system's own); the levels found in %.3f s\n", qp_stagene_levels(I->sne), qp_stagene_widest(I->sne),
                                       qp_stagene_form_work(I->sne), qp_stagene_fact_work(I->sne), qp_stagene_solve_work(I->sne), qp_stagene_entries(I->sne), qp_stagene_dense(I->sne),
                                       qp_stagene_lnz(I->sne) / ((double)n + m + R->Ap[n] + R->Hp[n]), now() - ts_e);
            }
        }
        if (stmode == 2 && n > 0) {
            const double ts_ = now();
            /* (BRISK_QPSTAGEROWS=1, a test: every row kept as an unknown of its block, none eliminated into the columns' matrix) */
            { static int allr = -1; if (allr < 0) { const char *e = qp_getenv("BRISK_QPSTAGEROWS"); allr = e ? atoi(e) : 0; }
              char *eqa = R->eq; if (allr) { eqa = xm(m + 1); memset(eqa, 1, m); }
              I->stg = qp_stage_build(n, m, R->Hp, R->Hi, R->Ap, R->Ai, eqa, qp_fill_cap());
              if (allr) free(eqa); }
            if (I->stg) {
                I->sd = xz(sizeof(double) * (n + 1)); I->se = xz(sizeof(double) * (m + 1));
                if (verbose) qp_printf("stage-wise factorization: %d levels, the widest block %d, %.2e operations a factorization, %.2e a solve,\n"
                                       "                          %zu entries in the blocks; the levels found in %.3f s\n", qp_stage_levels(I->stg), qp_stage_widest(I->stg),
                                       qp_stage_fact_work(I->stg), qp_stage_solve_work(I->stg), qp_stage_entries(I->stg), now() - ts_);
            }
        }
    }
    /* (22 October 2026) the normal equations when H is diagonal: M = A (H + Dx)^-1 A' + E is positive definite, needs no
     * regularization for a column with a bound or a quadratic term nor for an equality row, and a tiny pivot is replaced
     * by a huge one as in the LP method (the direction's component along a dependent row dropped). The augmented system's
     * regularization 1e-8 on the columns and the equality rows had to be undone by the refinement, which contracts slowly
     * where it dominates: QPLIB_10034 (40,200 equality rows) stalled at a primal residual of 3.5e-9 with 4,632 refinement
     * steps. Chosen when H is diagonal, no column has more than 200 entries and M's factor is at most twice the augmented
     * system's (BRISK_QPNE=0: never; 2: whenever possible) */
    if (!I->stg && !I->sne) {
        static int nemode = -1; if (nemode < 0) { const char *e = qp_getenv("BRISK_QPNE"); nemode = e ? atoi(e) : 1; }
        int diag = 1, maxc = 0;
        for (int j = 0; j < n && diag; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) { diag = 0; break; }
        /* (22 October 2026) columns of more than 200 entries are dense: kept out of M and added back by the Woodbury
         * formula (as the SOCP solver's dense linear columns), at most 300 of them, and only when every equality row has
         * an entry in a sparse column (M_s then stays positive definite: an inequality row has Ds^-1 > 0). An SVM with
         * 100 dense features (10,000 samples): the augmented system's factor had 2 million entries, M_s is diagonal.
         * BRISK_QPNEDENSE=0: the normal equations refused when a column has more than 200 entries, as before */
        static int nedense = -1; if (nedense < 0) { const char *e = qp_getenv("BRISK_QPNEDENSE"); nedense = e ? atoi(e) : 1; }
        char *isd = xz(n + 1); int nd = 0;
        for (int j = 0; j < n; j++) { const int c = R->Ap[j + 1] - R->Ap[j]; if (c > 200) { isd[j] = 1; nd++; } else if (c > maxc) maxc = c; }
        if (nd && nedense && nd <= 300) {
            char *rs = xz(m + 1);
            for (int j = 0; j < n; j++) if (!isd[j]) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) rs[R->Ai[p]] = 1;
            for (int i = 0; i < m; i++) if (R->eq[i] && !rs[i]) { nd = -1; break; }
            /* (29 November 2026, the QP developer; BRISK_QPNEDCOST=0: off) the dense columns kept apart only when that costs
             * less than having them in M. Apart, the nd unknowns' Schur complement costs about nd^2 r + nd^3 / 3 flops (r: the
             * rows they touch); in M, they make an r x r block, r^3 / 3 + r^2 nd / 2 (its forming by dense products). So apart
             * pays below about nd = 0.75 r: the SVM above (100 columns over 10,000 rows) keeps them apart; a QP whose A is a
             * dense 256 x 256 matrix (the owner's degenerate-constraint QPs) had 256 columns kept apart, a system of 512
             * unknowns factored at 2.25e7 flops against M's dense 256 x 256 */
            { static int dc_ = -1; if (dc_ < 0) { const char *e_ = qp_getenv("BRISK_QPNEDCOST"); dc_ = !(e_ && atoi(e_) == 0); }
              if (dc_ && nd > 0) {
                  char *rd_ = xz(m + 1); double r_ = 0;
                  for (int j = 0; j < n; j++) if (isd[j]) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) if (!rd_[R->Ai[p]]) { rd_[R->Ai[p]] = 1; r_++; }
                  free(rd_);
                  const double d_ = nd, apart_ = d_ * d_ * r_ + d_ * d_ * d_ / 3, inm_ = r_ * r_ * r_ / 3 + 0.5 * r_ * r_ * d_;
                  if (!(apart_ < inm_)) { if (verbose >= 2) qp_printf("  [the %d dense columns in M: %.3g flops apart against %.3g in M]\n", nd, apart_, inm_); nd = -1; } } }
            free(rs);
        } else if (nd) nd = -1;
        /* (25 October 2026) when the dense columns cannot be kept apart (more than 300, or an equality row only in dense
         * columns), all of them go into M, and the comparison of M's factor with the augmented system's entries below
         * decides, as for any other M: a column of more than 200 entries is dense only against a large m. The step of the
         * sequential quadratic programming on PORTMR_5000x20x30 (QCQP; 621 rows, 5,600 columns of about 200 entries
         * each): the augmented system's factor took 0.22 s at each of 13 factorizations, M is a dense 621 x 621 matrix.
         * BRISK_QPNEDENSE=2: the normal equations refused in these cases, as before */
        if (nd < 0 && nedense == 1) {
            /* (not when M is sure to be refused: a column of c entries makes a clique, nnz(L) >= c (c + 1) / 2, against the
             * comparison's bound below, twice the augmented system's own entries; DUALC8, QP: 8 columns of 503 entries, M's
             * pattern of 1e6 pairs built for nothing, 18.5 -> 24.1 ms) */
            long cmx = 0; for (int j = 0; j < n; j++) { const long c_ = R->Ap[j + 1] - R->Ap[j]; if (c_ > cmx) cmx = c_; }
            if (0.5 * (double)cmx * (cmx + 1) <= 2.0 * ((double)n + m + R->Ap[n] + R->Hp[n])) {
                if (verbose >= 2) qp_printf("  [dense columns all in the normal equations]\n");
                nd = 0; memset(isd, 0, n);
            }
        }
        const int ne_ok = nemode && diag && nd >= 0 && m > 0;
        const double tkb_ = now();
        if (!ne_ok) {
            /* (15 November 2026, the QP developer; BRISK_QPHCG=0: never; 2: whenever H has entries off its diagonal; 3:
             * the same and never given up) The Newton systems by conjugate gradients
             * (hpc_solve) when the model of their cost is at most half the factorization's: an iteration of the method
             * takes about three solves, a solve is taken as 100 iterations, an iteration touches wit entries (H and A twice
             * each way, the preconditioner's factor, the vectors) at the cost of 75 flops of the factorization's dense
             * kernels each; so the factorization must cost need = 2 (22,500 wit + the preconditioner's flops), and at
             * least 1e9 flops. The preconditioner's system is analysed first (its factor is small). The full system is
             * then analysed with its factor's entries capped at sqrt(need N): a factor of N columns with more entries
             * than that has more than need flops (the sum of the squared column counts is at least the squared sum over
             * N), so the analysis stops as soon as the answer is known and the full factor's structure is never built
             * (34,000 variables, H = X'X + D: 15.7 s of analysis for a factor of 3.5e8 entries that is not used). With
             * equality rows too (BRISK_QPHCGEQ=0: without them only): the preconditioner's equality rows carry the
             * factorization's regularization, not the reference matrix's 1e-14, so a residual's row part is not zero but
             * (delta - 1e-14) times the multipliers' part; the inner products on the x part ignore it and the true
             * residual, computed when the recurrence's meets the targets, decides (bounded regression of 8,192
             * variables with a budget row, with 200 random equality rows, with both and a diagonal from 1e-8 to 1e4, an
             * infeasible one: the factorization's statuses and optimal values to 2e-9, 0.6 to 0.8 s against 4.2 to
             * 7.5 s; BRISK_QPHCGEQ=2, the rows with 1e-14: the same iterations). The count of the iterations is checked
             * against the same model at every factorization (ipm_factor), which returns to the factorization for good. */
            int kfail;
            static int hcg = -1; if (hcg < 0) { const char *e = qp_getenv("BRISK_QPHCG"); hcg = e ? atoi(e) : 1; }
            long hoff = 0;
            static int hcgeq = -1; if (hcgeq < 0) { const char *e = qp_getenv("BRISK_QPHCGEQ"); hcgeq = e ? atoi(e) : 1; }      /* (1: QPs with equality rows too; 2, a test: their rows in the preconditioner with the reference matrix's regularization; 0: only QPs without equality rows) */
            I->hpc_eq = hcgeq;
            if (hcg && (hcgeq || !(I->nineq < m)) && N > 0 && (hcg >= 2 || N >= 1500)) for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) hoff += R->Hi[p] != j;
            /* (the same evening) A screen before any of it, so that a QP that cannot take the conjugate gradients pays
             * nothing for the decision (a banded QP of 8,192 variables: the preconditioner's analysis and the ordering's
             * estimate were 5 ms of a solve of 28). The conjugate gradients pay only when H's own factor is heavy, and
             * the factor of H in its given order stays inside H's envelope: the sum over the columns of the squared
             * distance from the diagonal to the column's last entry bounds its flops. Below the least the rule can ask
             * (1e9 flops, and twice 22,500 times the entries an iteration touches without the preconditioner's factor),
             * the decision is not entered. */
            if (hoff > 0 && hcg < 2) {
                double env = 0;
                for (int j = 0; j < n; j++) { int far = 0; for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { const int d = R->Hi[p] > j ? R->Hi[p] - j : j - R->Hi[p]; if (d > far) far = d; } env += (double)far * far; }
                const double wit0 = 4.0 * hoff + 2.0 * n + 4.0 * (double)R->Ap[n] + 14.0 * N;
                if (env < fmax(1e9, 2.0 * 300.0 * wit0 * 75.0)) hoff = 0;
            }
            /* The minimum-degree ordering of the full system alone, before anything else is analysed, stopped once its
             * running count of the work passes four times the least the rule can ask (need0; its count is in the
             * analysis's flops: 8.32e10 by both for 8,192 variables). When it ends below need0 the QP is not a candidate,
             * and the order it found is in the shared factorization's cache for the analysis that follows: the decision
             * then costs the envelope's pass and little more (QSHIP12L, QP, which passes the envelope's screen: the
             * preconditioner's analysis and the estimate were 9 ms of 155). est: the count, or -1 when it was stopped. */
            double est = 0; int capped = 0; const double need0 = hoff > 0 ? fmax(1e9, 2.0 * 300.0 * (4.0 * hoff + 2.0 * n + 4.0 * (double)R->Ap[n] + 14.0 * N) * 75.0) : 0;
            if (hoff > 0 && hcg < 2) {
                int schol_amd_estimate_cap(int m, const int *deg, int *const *nbr, const volatile double *cap, double *flops_out, double *nnz_out);
                int *deg = xz(sizeof(int) * (N + 1));
                for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) if (R->Hi[p] != j) { deg[j]++; deg[R->Hi[p]]++; }
                for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { deg[j]++; deg[n + R->Ai[p]]++; }
                int **nbr = xm(sizeof(int *) * (N + 1)); long tot = 0; for (int k = 0; k < N; k++) tot += deg[k];
                int *pool = xm(sizeof(int) * (tot + 1)); { long o = 0; for (int k = 0; k < N; k++) { nbr[k] = pool + o; o += deg[k]; deg[k] = 0; } }
                for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { const int i = R->Hi[p]; if (i != j) { nbr[j][deg[j]++] = i; nbr[i][deg[i]++] = j; } }
                for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int i = n + R->Ai[p]; nbr[j][deg[j]++] = i; nbr[i][deg[i]++] = j; }
                const volatile double acap = 4.0 * need0; double afl = 0, anz = 0;
                const int er_ = schol_amd_estimate_cap(N, deg, nbr, &acap, &afl, &anz);
                free(deg); free(nbr); free(pool);
                if (stmp_) fprintf(stderr, "[qp stamp: the ordering's estimate: code %d, %.3g flops, %.3g entries (cap %.3g)]\n", er_, afl, anz, (double)acap);
                capped = er_ == 2; est = er_ == 0 ? afl : 0;
                if (er_ == 0 && afl < need0) hoff = 0;           /* (not a candidate) */
                else if (er_ != 0 && er_ != 2) hoff = 0;         /* (no estimate: the factorization as before) */
            }
            if (hoff > 0) {
                I->hpc = 1;
                const int rk = k_build(I);
                SChol *KP = rk ? NULL : I->K; if (rk && I->K) schol_free(I->K);
                I->K = NULL; I->hpc = 0;
                const double wit = KP ? 4.0 * hoff + 2.0 * n + 4.0 * (double)R->Ap[n] + 4.0 * (double)schol_nnz(KP) + 14.0 * N : 0;
                const double need = KP ? fmax(2.0 * (300.0 * wit * 75.0 + schol_flops(KP)), 1e9) : 0;
                /* (the estimate proves the factorization heavier than need when it was stopped at 4 need0 >= need, or ended
                 * at a count of at least need; then the full system is not analysed at all. Otherwise the full analysis,
                 * capped, decides below) */
                const int over = KP && hcg < 2 && ((capped && 4.0 * need0 >= need) || (!capped && est >= need));
                kfail = over ? 1 : k_build(I); g_kcap = 0;
                const double flK = (!kfail && I->K) ? schol_flops(I->K) : need;
                if (KP && (hcg >= 2 || kfail || flK >= need)) {
                    const double fsK = (!kfail && I->K) ? 4.0 * (double)schol_nnz(I->K) + 4.0 * ((double)R->Ap[n] + (double)R->Hp[n]) : 1.0, wbK = (!kfail && I->K) ? flK / fmax((double)schol_nnz(I->K), 1.0) : 192.0;
                    if (verbose) { if (!kfail && I->K) qp_printf("the Newton systems by conjugate gradients, preconditioned by the system with the diagonal of H (the factorization: nnz(L) = %zu, %.2e flops)\n", schol_nnz(I->K), flK);
                                   else qp_printf("the Newton systems by conjugate gradients, preconditioned by the system with the diagonal of H (the factorization: more than %.1e flops)\n", need); }
                    I->Kfull = kfail ? NULL : I->K; I->K = KP; I->hpc = 1; k_build_offsets(I);
                    I->hpc_wit = wit; I->hpc_dflops = flK; I->hpc_verbose = verbose;
                    I->hpc_fsr = kfail ? 100.0 : fmax(flK / fmax(fsK, 1.0) / fmin(fmax(wbK / 32.0, 1.0), 6.0), 1.0);
                    { const double c_ = flK / (wit * 75.0); I->hpc_cap = c_ > 5000 ? 5000 : c_ < 200 ? 200 : (int)c_; }
                    if (hcg == 3) I->hpc_cap = 1000000;      /* (a test: never given up) */
                    {   /* H off its diagonal by rows, both triangles */
                        int *hp = xz(sizeof(int) * ((size_t)n + 2)), *hi = xm(sizeof(int) * (2 * (size_t)hoff + 1)); double *hx = xm(sizeof(double) * (2 * (size_t)hoff + 1));
                        for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { const int i = R->Hi[p]; if (i != j) { hp[i + 2]++; hp[j + 2]++; } }
                        for (int j = 0; j < n; j++) hp[j + 2] += hp[j + 1];
                        for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) { const int i = R->Hi[p]; if (i != j) { hi[hp[i + 1]] = j; hx[hp[i + 1]++] = R->Hx[p]; hi[hp[j + 1]] = i; hx[hp[j + 1]++] = R->Hx[p]; } }
                        I->hfp = hp; I->hfi = hi; I->hfx = hx;
                    }
                    kfail = 0;
                } else if (KP) schol_free(KP);
            } else { g_kfirst = 1; kfail = k_build(I); g_kfirst = 0; }
            if (kfail) { if (verbose) qp_printf("the factorization's analysis failed (the fill exceeds its cap)\n"); free(isd); Res->status = QP_NUMERICAL; goto done; }
        }
        if (stmp_ && !ne_ok) fprintf(stderr, "[qp stamp: the full system's analysis %.4f s]\n", now() - tkb_);
        if (ne_ok) {
            /* (25 October 2026) M by dense products when they are cheaper, the LP method's cost model: the row-by-row
             * assembly costs sum_j c_j (c_j + 1) / 2 scattered updates (c_j: column j's entries), dsyrk n m (m + 1) / 2
             * flops at BLAS-3 speed, up to 20 times the rate of a scattered update (below); at most 8192 rows (a dense M of 512 MB),
             * no dense columns kept apart. M's pattern is then full (building it entry by entry costs as much as the
             * assembly). The step of the sequential quadratic programming on PORTMR_5000x20x30 (QCQP; 621 rows, 5,600
             * columns of about 200 entries): 1.1e8 updates an iteration, and as many for the pattern. BRISK_QPDASM=0/1:
             * off/forced (within 8192 rows and without dense columns) */
            int dasm = 0;
            {   double ws = 0; for (int j = 0; j < n; j++) { const double l = R->Ap[j + 1] - R->Ap[j]; ws += 0.5 * l * (l + 1); }
                const double wd = 0.5 * (double)n * (double)m * (m + 1.0);
                const char *e = qp_getenv("BRISK_QPDASM");
                /* (the dense flops' rate against a scattered update's grows with the rows, measured at equal work on this
                 * host: 0.7 at 2 rows, 1.4 at 8, 2.1 at 22, 4.1 at 52, 9.9 at 128; about m / 13, and 20 at about 300 rows,
                 * the LP method's measurement: so m / 13, at most 20. With 20 at any m, HUES-MOD, QP, 2 rows, lost 7 ms in 60) */
                dasm = nd == 0 && m <= 8192 && (e ? atoi(e) != 0 : wd < fmin(20.0, m / 13.0) * ws);
                if (dasm && verbose >= 2) qp_printf("  M by dense products (%.3g flops against %.3g scattered updates)\n", wd, ws);
                /* (29 November 2026, the QP developer; BRISK_QPDACC=0: off) a full M of at most 128 rows is accumulated
                 * column by column into a dense array that stays in the cache: the same updates as the scattered forming,
                 * without its row lists and gathers, and none of the dense products' zeros. BOYD1 (QP): 18 rows, 93,261
                 * columns of six entries, 114 of M's 153 pairs of rows; the scattered forming took 5.4 ms a factorization.
                 * Only M's own entries are copied from the array (dmi: their places in it) */
                static int dacc_ = -1; if (dacc_ < 0) { const char *e2 = qp_getenv("BRISK_QPDACC"); dacc_ = !(e2 && atoi(e2) == 0); }
                if (!dasm && dacc_ && nd == 0 && m >= 2 && m <= 128 && n >= 4 * m) {
                    dasm = 2; if (verbose >= 2) qp_printf("  M (%d rows) accumulated column by column in a dense array\n", m);
                } }
            /* M's pattern: rows sharing a sparse column */
            /* (15 November 2026: the key of A's pattern first; when the model's memory holds M's pattern for it, the rows'
             * view of A, which only the passes that find the pattern read, is not built) */
            const uint64_t akey_ = (g_qp_memo && nd <= 0 && dasm != 1) ? qp_pat_key(m, n, R->Ap, R->Ai, isd) : 0;
            const int ahit_ = akey_ && g_qp_memo->akey == akey_ && g_qp_memo->M && (g_qp_memo->gmp || dasm == 2) && g_qp_memo->m == m;   /* (the dense accumulation builds no row-wise table) */
            int *rp = xz(sizeof(int) * (m + 2)), *rj;
            if (!ahit_) { for (int j = 0; j < n; j++) if (!isd[j]) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) rp[R->Ai[p] + 1]++;
                          for (int i = 0; i < m; i++) rp[i + 1] += rp[i]; }
            rj = xm(sizeof(int) * ((size_t)rp[m] + 1));
            if (!ahit_) { int *f = xm(sizeof(int) * (m + 1)); memcpy(f, rp, sizeof(int) * m); for (int j = 0; j < n; j++) if (!isd[j]) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) rj[f[R->Ai[p]]++] = j; free(f); }
            /* the unknowns: the rows (0..m-1), then the dense columns (m..m+nd-1) */
            const int nd0 = nd > 0 ? nd : 0, mm = m + nd0;
            int *dpos = xm(sizeof(int) * (n + 1)); { int a = 0; for (int j = 0; j < n; j++) dpos[j] = isd[j] ? m + a++ : -1; }
            int *mk = xm(sizeof(int) * (mm + 1)), *dg = xz(sizeof(int) * (mm + 1)); for (int i = 0; i < m; i++) mk[i] = -1;
            long tn = 0;
            if (dasm == 1) { for (int i = 0; i < m; i++) dg[i] = m - 1; tn = (long)m * (m - 1); }
            /* (1 November 2026, the SOCP developer; the mass-spring MPC plants) the two passes over the pairs of each row on the
             * threads when they are many (more than 2e7: the 96-mass plant, QP, 5.7e8 pairs, 1.35 s on one thread): each row
             * with its own marks, its neighbours in the order of its own entries (the same pattern at any thread count) */
            int pnt_ = 1; int *mkt_ = NULL;
#ifdef _OPENMP
            {   double pw_ = 0; for (int j = 0; j < n; j++) if (!isd[j]) { const double l = R->Ap[j + 1] - R->Ap[j]; pw_ += l * l; }
                if (dasm != 1 && pw_ > 2e7 && !omp_in_parallel()) pnt_ = omp_get_max_threads();
                if (pnt_ > 1) { mkt_ = brisk_try_malloc(sizeof(int) * (size_t)pnt_ * ((size_t)mm + 1)); if (!mkt_) pnt_ = 1; } }
#endif
            if (ahit_) pnt_ = 0;        /* (the pattern kept: neither pass runs) */
            if (dasm != 1 && pnt_ > 1) {
                long tn_ = 0;
                #pragma omp parallel num_threads(pnt_) reduction(+:tn_)
                {   int *mk_ = mkt_ + (size_t)omp_get_thread_num() * ((size_t)mm + 1);
                    for (int i = 0; i < m; i++) mk_[i] = -1;
                    #pragma omp for schedule(dynamic, 16)
                    for (int i = 0; i < m; i++) { mk_[i] = i; for (int q = rp[i]; q < rp[i + 1]; q++) { const int j = rj[q]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int k = R->Ai[p]; if (mk_[k] != i) { mk_[k] = i; dg[i]++; } } } tn_ += dg[i]; }
                }
                tn += tn_;
            }
            static int necap = -1; if (necap < 0) { const char *e = qp_getenv("BRISK_QPNECAP"); necap = !(e && atoi(e) == 0); }
            size_t ktril = (size_t)n + m + R->Ap[n]; for (int j = 0; j < n; j++) for (int p = R->Hp[j]; p < R->Hp[j + 1]; p++) ktril += R->Hi[p] != j;
            static int neown = -1; if (neown < 0) { const char *e_ = qp_getenv("BRISK_QPNEOWN"); neown = !(e_ && atoi(e_) == 0); }
            /* (28 November 2026) the count stops once M's own entries are known beyond twice the augmented system's (tn >= 4 ktril + 2
               gives tn/2 > 2 ktril): the choice made below, without the rest of the count and the lists; the later test against the
               augmented system's factor resumes the count where it stopped (ne_pattern_rest) */
            /* (29 November 2026, the QP developer; BRISK_QPLINSYS=0: off) a QP whose rows are all equations and whose
             * variables are all free is one linear system: the method ends in one iteration, two factorizations. A second
             * analysis, of the augmented system, saves at most a part of those two, and costs about 1,000 flops an entry of
             * that system's own (its ordering and its count: 15-18 ms for 70,000 entries on AUG2D, QP, against 3 ms a
             * factorization of 1.2e7 flops). So M's analysis is capped at 8 times K's own entries in place of twice, and K is
             * not analysed when two of M's factorizations cost no more than that: AUG2D, AUG3D (QPs) analysed K's 257,245
             * and 41,186 entries and took M */
            static int lsy_ = -1; if (lsy_ < 0) { const char *e_ = qp_getenv("BRISK_QPLINSYS"); lsy_ = !(e_ && atoi(e_) == 0); }
            const int linsys_ = lsy_ && I->N == 0;
            static int nex_ = -1; if (nex_ < 0) { const char *e_ = qp_getenv("BRISK_QPNEEXIT"); nex_ = !(e_ && atoi(e_) == 0); }
            const long ecap_ = (nex_ && dasm != 1 && pnt_ == 1 && neown && necap && nemode != 2 && !(g_qp_memo && g_qp_memo->M)) ? (linsys_ ? 16 : 4) * (long)ktril + 2 : LONG_MAX;
            int ist_ = m;
            if (dasm != 1 && pnt_ == 1) for (int i = 0; i < m; i++) { mk[i] = i; for (int q = rp[i]; q < rp[i + 1]; q++) { const int j = rj[q]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int k = R->Ai[p]; if (mk[k] != i) { mk[k] = i; dg[i]++; } } } tn += dg[i]; if (tn >= ecap_) { ist_ = i + 1; break; } }
            const int pov_ = ist_ < m;        /* (M's own entries beyond the cap: its lists are not built) */
            if (!pov_) for (int j = 0; j < n; j++) if (dpos[j] >= 0) { const int c = R->Ap[j + 1] - R->Ap[j]; dg[dpos[j]] += c; tn += 2 * c; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) dg[R->Ai[p]]++; }
            int **nb = pov_ ? NULL : xm(sizeof(int *) * (mm + 1)), *pl = pov_ ? NULL : xm(sizeof(int) * (tn + 1));
            if (!pov_) {
            { long o = 0; for (int i = 0; i < mm; i++) { nb[i] = pl + o; o += dg[i]; dg[i] = 0; } for (int i = 0; i < m; i++) mk[i] = -1; }
            if (dasm == 1) { for (int i = 0; i < m; i++) for (int k = 0; k < m; k++) if (k != i) nb[i][dg[i]++] = k; }
            if (dasm != 1 && pnt_ > 1) {
                #pragma omp parallel num_threads(pnt_)
                {   int *mk_ = mkt_ + (size_t)omp_get_thread_num() * ((size_t)mm + 1);
                    for (int i = 0; i < m; i++) mk_[i] = -1;
                    #pragma omp for schedule(dynamic, 16)
                    for (int i = 0; i < m; i++) { mk_[i] = i; for (int q = rp[i]; q < rp[i + 1]; q++) { const int j = rj[q]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int k = R->Ai[p]; if (mk_[k] != i) { mk_[k] = i; nb[i][dg[i]++] = k; } } } }
                }
            }
            if (dasm != 1 && pnt_ == 1) for (int i = 0; i < m; i++) { mk[i] = i; for (int q = rp[i]; q < rp[i + 1]; q++) { const int j = rj[q]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int k = R->Ai[p]; if (mk[k] != i) { mk[k] = i; nb[i][dg[i]++] = k; } } } }
            free(mkt_);
            for (int j = 0; j < n; j++) if (dpos[j] >= 0) { const int d = dpos[j]; for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int i = R->Ai[p]; nb[d][dg[d]++] = i; nb[i][dg[i]++] = d; } }
            }
            /* (BRISK_QPCG=2, a test: the conjugate gradients wherever every column has at most two entries) */
            { const char *e = qp_getenv("BRISK_QPCG"); const int cg2 = e && atoi(e) == 2;      /* (read at each solve: the test sets it) */
              if (cg2 && nd <= 0 && ne_pcg_setup(I)) {
                  if (verbose) qp_printf("normal equations: conjugate gradients preconditioned by the spanning tree of the columns' weights over the matrix's\n  diagonal (BRISK_QPCG=2)\n");
                  free(rp); free(rj); free(mk); free(dg); free(nb); free(pl); free(dpos);
                  goto pcg_ready;
              } }
            const double tm0 = now();
            if (verbose >= 2) qp_printf("  M's pattern %.3f s%s\n", tm0 - ta, ahit_ ? " (kept from the previous solve of this model)" : "");
            /* (22 October 2026) M analysed under the fill the choice below accepts: twice K's own entries (K then not
             * analysed at all); beyond it K is analysed and M again under twice K's factor. Uncapped, M's analysis ran to
             * the end before the comparison: QPLIB_8785 (QP), AMD's 1.6e10 flops against K's 1.9e9, 5.1 s of an analysis
             * thrown away (BRISK_QPNECAP=0: uncapped, as before) */
            /* (AMD alone under the cap, as the LP method's cost model: when AMD stops at the cap the own orderings would
             * run on to it, 7.6 s on QPLIB_8785) */
            const int amd_old = (necap && nemode != 2) ? schol_set_amd(3) : -2;
            /* (1 November 2026, the SOCP developer) M's pattern kept for qp_amalg's reanalysis below (sparsechol.c: the analysis
             * freed it, so the reanalysis returned at once and M's relaxed amalgamation never ran on this route) */
            int schol_set_keep_pattern(int on);
            const int okp_ = schol_set_keep_pattern(1);
            uint64_t schol_adj_key(int m, const int *deg, int *const *nbr);
            const uint64_t mkey_ = ahit_ ? g_qp_memo->key : (g_qp_memo && nd <= 0 && dasm != 1 && !pov_) ? schol_adj_key(mm, dg, nb) : 0;
            const int memo_hit_ = mkey_ && g_qp_memo->M && g_qp_memo->key == mkey_ && g_qp_memo->m == mm;
            /* (2 November 2026) qp_amalg's merge decided by the analysis itself (schol_set_amalg_cond: the same fraction, ratio and
             * width), not by a second analysis of M (the 96-mass chain's MPC QP, QP: 0.94 s of a 5.7 s solve); BRISK_QPAMALG1=0: off */
            void schol_set_amalg_cond(double f, double r, int w); int schol_amalg_cond_applied(void);
            static int am1 = -1; if (am1 < 0) { const char *e_ = qp_getenv("BRISK_QPAMALG1"); am1 = !(e_ && atoi(e_) == 0) && !qp_getenv("BRISK_QPAMALG") && !qp_getenv("BRISK_QPAMALGW"); }
            if (am1 && !memo_hit_) schol_set_amalg_cond(0.3, 100.0, 1024);
            /* (15 November 2026, the QP developer; BRISK_QPNEOWN=0: off) M's factor holds M's own entries whatever the
             * order, and the pattern's count above gives them (tn / 2 below the diagonal): when they already exceed the
             * cap the analysis is certain to be refused and is not run. With a few long columns in A (the regressors of
             * a lasso, an SVM or a Huber fitting: 10 columns of 800 to 1,000 entries, so M is full) the refused analysis
             * and the second one below were 11 to 14 ms of a solve of 12 to 16 ms (LASSO_10, SVM_10, HUBER_10, QPs) */
            const size_t mown_ = (size_t)(tn / 2);
            const size_t mcap_ = (linsys_ ? 8 : 2) * ktril;
            const int mover_ = neown && necap && nemode != 2 && !memo_hit_ && mown_ > mcap_;
            SChol *Mc = memo_hit_ ? g_qp_memo->M : mover_ ? NULL : schol_analyze_adj(mm, dg, nb, (necap && nemode != 2) ? mcap_ : (size_t)1 << 32);
            const int mam_ = am1 && !memo_hit_ && Mc && schol_amalg_cond_applied();
            if (am1) schol_set_amalg_cond(0.0, 0.0, 0);
            if (memo_hit_ && verbose >= 2) qp_printf("  M's analysis kept from the previous solve of this model\n");
            if (verbose >= 2) qp_printf("  M's analysis %.3f s%s\n", now() - tm0, Mc ? "" : linsys_ ? " (beyond 8 times the augmented system's own entries)" : " (beyond twice the augmented system's own entries)");
            {   /* K's own entries (its lower triangle): a lower bound of its factor */
                const char *ecg0_ = qp_getenv("BRISK_QPCG"); const int cgm0_ = ecg0_ ? atoi(ecg0_) : 1;
                if (Mc && (memo_hit_ || nemode == 2 || (linsys_ && !memo_hit_ && 2.0 * schol_flops(Mc) <= 1000.0 * (double)ktril) || schol_nnz(Mc) <= 2 * ktril)) k_lazy = 1;
                else if (!Mc && !pov_ && nd <= 0 && cgm0_ == 1 && !memo_hit_ && necap && nemode != 2 && qp_cg_before_analysis(I, mm, dg, nb, verbose)) {
                    free(rp); free(rj); free(mk); free(dg); free(nb); free(pl); free(dpos);
                    goto pcg_ready;
                }
                else if (k_build(I)) {
                    if (I->K) { schol_free(I->K); I->K = NULL; }
                    const char *ecg = qp_getenv("BRISK_QPCG"); const int cgon = ecg ? atoi(ecg) : 1;   /* (0: never) */
                    if (!Mc && nd <= 0 && cgon && ne_pcg_setup(I)) {
                        if (verbose) qp_printf("normal equations: no factor fits (the fill exceeds its cap); every column has at most two entries: conjugate\n"
                                               "  gradients preconditioned by the spanning tree of the columns' weights over the matrix's diagonal\n");
                        free(rp); free(rj); free(mk); free(dg); free(nb); free(pl); free(dpos);
                        goto pcg_ready;
                    }
                    if (verbose) qp_printf("the factorization's analysis failed (the fill exceeds its cap)\n");
                    if (Mc) schol_free(Mc);
                    free(rp); free(rj); free(mk); free(dg); free(nb); free(pl); free(dpos); free(isd); Res->status = QP_NUMERICAL; goto done; }
                else if (!Mc && necap && I->K && schol_nnz(I->K) > ktril) {
                    const double tm1 = now();
                    if (pov_ && !(mown_ > 2 * schol_nnz(I->K)) && ne_pattern_rest(R, m, mm, dpos, rp, rj, mk, dg, ist_, 4 * (long)schol_nnz(I->K) + 2, &tn, &nb, &pl)) Mc = NULL;
                    else Mc = (neown && (size_t)(tn / 2) > 2 * schol_nnz(I->K)) ? NULL : schol_analyze_adj(mm, dg, nb, 2 * schol_nnz(I->K));      /* (M's own entries beyond the cap: as above) */
                    if (verbose >= 2) qp_printf("  M's analysis under twice the augmented system's factor %.3f s%s\n", now() - tm1, Mc ? "" : " (beyond it)");
                }
            }
            if (amd_old != -2) schol_set_amd(amd_old);
            if (stmp_) fprintf(stderr, "[qp stamp: before the amalgamation %.4f s after the entry]\n", now() - tst0_);
            if (!memo_hit_ && !mam_) Mc = qp_amalg(Mc, mm);
            if (stmp_) fprintf(stderr, "[qp stamp: after it %.4f s]\n", now() - tst0_);
            schol_set_keep_pattern(okp_);
            /* (22 October 2026) the choice by the factorizations' flops, the cost of each iteration, not by their entries:
             * QPLIB_8602 without its duplicate rows took M for 66.9 against 34.6 million entries, 1.7e11 against 5.2e10 flops
             * (BRISK_QPNEFLOPS=0: by the entries, as before) */
            static int nefl = -1; if (nefl < 0) { const char *e = qp_getenv("BRISK_QPNEFLOPS"); nefl = !(e && atoi(e) == 0); }
            if (Mc && (nemode == 2 || k_lazy || (nefl ? schol_flops(Mc) <= 2 * schol_flops(I->K) : schol_nnz(Mc) <= 2 * schol_nnz(I->K)))) {
                /* (1 November 2026, the SOCP developer; the owner's QP benchmark) the dissection only where it can pay for itself: it
                 * is a second analysis, and it saves at most a part of the factorizations' work; below 1e8 flops a factorization
                 * (milliseconds for all the iterations) it cost more than it could save (the augmented system's own dissection:
                 * from 1e9). BRISK_QPNDMIN: the bound */
                static double ndmin = -1; if (ndmin < 0) { const char *e_ = qp_getenv("BRISK_QPNDMIN"); ndmin = e_ ? atof(e_) : 1e8; }   /* (1 November 2026, 23:50: on again; switched off at 22:00 on a suspicion the evidence did not bear out (ISSUES 814). On the quadrotor, mass-spring and network-flow MPC QPs of 332-2,572 variables (QP) the dissection gave exactly AMD's flops and was never taken, its analysis 10-25 % of the call: 2,572 variables 10.5 -> 9.5 ms, 332: 1.28 -> 1.11 ms. 0: the dissection on every M) */
                /* (2 November 2026, the SOCP developer) and only where a better separator can save much against the second
                 * analysis's cost: the analysis costs about its pattern (nnz(L)), the factorizations' work it can cut is at
                 * most their flops; at fewer than BRISK_QPNDRATIO (1000) flops per entry of L the fronts are narrow (the
                 * 96-mass chain's MPC QP, QP: 2.64e9 flops over 8.9e6 entries, 300 a entry; the dissection 0.57 s of a 5.7 s
                 * solve for the same flops) */
                static double ndr = -1; if (ndr < 0) { const char *e_ = qp_getenv("BRISK_QPNDRATIO"); ndr = e_ ? atof(e_) : 1000.0; }
                if (qp_nd_mode() == 1 && !memo_hit_ && Mc && schol_flops(Mc) >= ndmin && schol_flops(Mc) >= ndr * (double)schol_nnz(Mc)) {          /* the dissection on the system chosen (above) */
                    const int ao = schol_set_amd(3); schol_set_nd(1); schol_set_nd_budget(qp_nd_budget());
                    const double tn = now();
                    SChol *M2 = schol_analyze_adj(mm, dg, nb, schol_nnz(Mc) + (size_t)mm);
                    schol_set_nd(0); schol_set_nd_budget(0); schol_set_amd(ao);
                    M2 = qp_amalg(M2, mm);
                    if (verbose >= 2) qp_printf("  the normal equations' nested dissection %.3f s: %.3g flops against AMD's %.3g\n", now() - tn, M2 ? schol_flops(M2) : -1.0, schol_flops(Mc));
                    if (M2 && schol_flops(M2) < schol_flops(Mc)) { schol_free(Mc); Mc = M2; } else if (M2) schol_free(M2);
                }
                I->M = Mc; schol_set_tinypiv(I->M, 1e-16);
                /* (29 November 2026, the QP developer; BRISK_QPNEBATCH: the bits of schol_set_cone_small, 0 off) the sources of at
                 * most four columns written straight into their target (1) and the sources dense into a target grouped into one
                 * product (2), as the augmented system's factor (its dynamic pivots switch both on) and the SOCP solver's normal
                 * equations have them: QOT_400 (QP) 399 leaf columns, each a rank-one update of the dense 400 x 400 block, 15.4
                 * -> 4.9 ms a factorization; the 14 QPs whose normal equations take either path 0.78-1.006 of their time, the
                 * same iterations (bench/qp_r7/NOTES.md, section 14) */
                { static int nb_ = -1; if (nb_ < 0) { const char *e_ = qp_getenv("BRISK_QPNEBATCH"); nb_ = e_ ? atoi(e_) : 3; }
                  if (nb_) { void schol_set_cone_small(SChol *S, int on); schol_set_cone_small(I->M, nb_); } }
                /* (1 November 2026, the SOCP developer; the owner's QP benchmark, the quadrotor MPC QPs: 1,914 supernodes for 1,932
                 * unknowns, most of one column) the left-looking factorization's updates of at most 2,048 multiply-adds by its loop,
                 * without a library product each (schol_set_small_first). BRISK_QPSMALLSRC=k: that bound; 0: the products, as before */
                { void schol_set_small_first(SChol *S, int maxwork); static int qs_ = -1; if (qs_ < 0) { const char *e_ = qp_getenv("BRISK_QPSMALLSRC"); qs_ = e_ ? atoi(e_) : 2048; }
                  if (qs_ > 0 && schol_flops(I->M) <= 1e8) schol_set_small_first(I->M, qs_); }   /* (only a small factorization: there the library call's fixed cost is the work; a large one keeps the library's products and their rounding: QPLIB_8500, QP, 1.27e10 flops, needed 274 refinement steps and a second attempt with the loop) */
                if (mkey_ && !memo_hit_) { if (g_qp_memo->M && g_qp_memo->M != Mc) schol_free(g_qp_memo->M); if (g_qp_memo->lm) { qp_ldl_free(g_qp_memo->lm); g_qp_memo->lm = NULL; } qp_memo_table_free(g_qp_memo); g_qp_memo->M = Mc; g_qp_memo->key = mkey_; g_qp_memo->m = mm; }
                if (qp_getenv("BRISK_TREEDBG")) { extern void schol_tree_stats(const SChol *); schol_tree_stats(I->M); }   /* (a diagnosis: the supernodes and the tree's parallelism) */
                if (nd) {
                    I->nd = nd; I->isd = isd; isd = NULL; I->dcol = xm(sizeof(int) * (nd + 1));
                    { int a = 0; for (int j = 0; j < n; j++) if (I->isd[j]) I->dcol[a++] = j; }
                    signed char *sg = xm(mm + 1); for (int k = 0; k < mm; k++) sg[k] = k < m ? 1 : -1;
                    schol_set_signs(I->M, sg); free(sg);
                    I->offDd = xm(sizeof(size_t) * (nd + 1)); I->offAd = xm(sizeof(size_t) * ((size_t)R->Ap[n] + 1));
                    for (int a = 0; a < nd; a++) {
                        const int j = I->dcol[a]; I->offDd[a] = schol_offset(I->M, m + a, m + a);
                        for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->offAd[p] = schol_offset(I->M, m + a, R->Ai[p]);
                    }
                    if (verbose) qp_printf("normal equations: %d dense columns (more than 200 entries) kept as unknowns\n", nd);
                }
                /* (15 November 2026, the QP developer) The normal equations by the column-by-column factorization of qpldl.c
                 * under the rule of the full system (lk_build: the factor's work at most 400 times the supernodal updates,
                 * both from the analysis), with the shared factorization's rule for a tiny pivot. Without dense columns
                 * kept as unknowns and without the dense assembly: those are the cases of long columns. The small MPC QPs
                 * whose stage blocks are too sparse for the stage path (a quadrotor of 40 stages: 492 rows, 6,148
                 * entries in the factor) spent half of a re-solve in the shared factorization and its solves. */
                size_t *lmpos = NULL, *lmdpos = NULL;      /* (a new analysis's places: of the pairs (k, i), k > i, in the order of nb, and of the diagonal) */
                {   static int lean = -1; static double lu = 0, lw = 0;
                    if (lean < 0) { const char *e = qp_getenv("BRISK_QPLEANW"); lw = e ? atof(e) : 12.5; e = qp_getenv("BRISK_QPLEAN"); lean = e ? atoi(e) : 1; e = qp_getenv("BRISK_QPLEANM"); if (e) lean = atoi(e);      /* (BRISK_QPLEANM: the same switch for the normal equations alone) */
                                    e = qp_getenv("BRISK_QPLEANU"); lu = e ? atof(e) : 400.0; }
                    if (lean && !nd && dasm != 1 && schol_perm(I->M)) {
                        const double fl = schol_flops(I->M), up = lean == 2 ? 0 : schol_nupdates(I->M);
                        const int use = lean == 2 || fl <= lu * up || fl <= lw * (double)schol_nnz(I->M);
                        if (qp_getenv("BRISK_QPLEANDBG")) fprintf(stderr, "[lean, the normal equations: %d rows, %.0f updates, nnz %zu, flops %.4g, flops/update %.1f, %s]\n", m, up, schol_nnz(I->M), fl, fl / fmax(up, 1.0), use ? "used" : "not used");
                        if (use && g_qp_memo && g_qp_memo->M == I->M && g_qp_memo->lm) I->lm = g_qp_memo->lm;      /* (kept with the model's analysis) */
                        else if (use) {
                            size_t ne = 0; for (int i = 0; i < m; i++) for (int t = 0; t < dg[i]; t++) ne += nb[i][t] > i;
                            int *er = brisk_try_malloc(sizeof(int) * (2 * ne + 2)), *ec = er ? er + ne + 1 : NULL; signed char *sg1 = brisk_try_malloc((size_t)m + 1);
                            lmpos = brisk_try_malloc(sizeof(size_t) * (ne + 1 + (size_t)m + 1)); lmdpos = lmpos ? lmpos + ne + 1 : NULL;
                            if (er && sg1 && lmpos) {
                                size_t e = 0;
                                for (int i = 0; i < m; i++) { sg1[i] = 1; for (int t = 0; t < dg[i]; t++) if (nb[i][t] > i) { er[e] = nb[i][t]; ec[e] = i; e++; } }
                                I->lm = qp_ldl_build(m, schol_perm(I->M), ne, er, ec, sg1, lmpos, lmdpos);
                            }
                            free(er); free(sg1);
                            if (!I->lm) { free(lmpos); lmpos = lmdpos = NULL; }
                            else if (g_qp_memo && g_qp_memo->M == I->M) g_qp_memo->lm = I->lm;
                        }
                    }
                }
#define M_OFF(r, c) (I->lm ? qp_ldl_offset(I->lm, (int)(r), (int)(c)) : schol_offset(I->M, (r), (c)))
                if (stmp_) fprintf(stderr, "[qp stamp: the offsets %.4f s after the entry]\n", now() - tst0_);
                I->offMd = xm(sizeof(size_t) * (m + 1)); I->dne = xm(sizeof(double) * (n + 1));
                for (int i = 0; i < m; i++) I->offMd[i] = lmdpos ? lmdpos[i] : M_OFF(i, i);
                if (dasm) {
                    I->dasm = dasm; I->wdc = (int)fmin((double)n, fmax(1.0, (double)(64 << 20) / (8.0 * m)));
                    I->Md = xm(sizeof(double) * (size_t)m * (size_t)m); I->Wd = dasm == 1 ? xm(sizeof(double) * (size_t)m * (size_t)I->wdc) : NULL;
                    I->dmo = xm(sizeof(size_t) * ((size_t)m * (m - 1) / 2 + 1));
                    size_t t = 0;
                    if (dasm == 2) {     /* (M's pairs of rows, those sharing a column: from M's lists; with the pattern kept from the
                                          * previous solve, every place of the factor, the fill's places receiving zeros) */
                        I->dmi = xm(sizeof(size_t) * ((size_t)m * (m - 1) / 2 + 1)); I->dsort = 1;
                        for (int j = 0; j < n && I->dsort; j++) for (int p = R->Ap[j] + 1; p < R->Ap[j + 1]; p++) if (R->Ai[p] <= R->Ai[p - 1]) { I->dsort = 0; break; }
                        if (nb && !ahit_) { for (int i = 0; i < m; i++) for (int u = 0; u < dg[i]; u++) { const int k = nb[i][u]; if (k > i) { I->dmi[t] = (size_t)i * m + k; I->dmo[t++] = M_OFF(k, i); } } }
                        else for (int i = 0; i < m; i++) for (int k = i + 1; k < m; k++) { const size_t o_ = M_OFF(k, i); if (o_ != SIZE_MAX) { I->dmi[t] = (size_t)i * m + k; I->dmo[t++] = o_; } }
                        I->ndm = t;
                        if (akey_ && g_qp_memo->M == I->M) { qp_memo_table_free(g_qp_memo); g_qp_memo->akey = akey_; } }
                    else for (int i = 0; i < m; i++) for (int k = i + 1; k < m; k++) I->dmo[t++] = schol_offset(I->M, k, i);
                } else {
                /* (22 October 2026) M formed row by row (each row of A D A' in a dense vector, gathered into M's own
                 * entries): a place in the factor for each entry of M, where the table of a place for every pair of
                 * entries of a column of A took 0.84 s and 100 MB for PORTF_100 (QP: 12.9 million pairs, M of 5,151
                 * entries). The columns' row indices must be increasing; BRISK_QPMTAB=1: the table, as before */
                int sorted = 1;
                for (int j = 0; j < n && sorted; j++) for (int p = R->Ap[j] + 1; p < R->Ap[j + 1]; p++) if (R->Ai[p] <= R->Ai[p - 1]) { sorted = 0; break; }
                if (sorted && !qp_getenv("BRISK_QPMTAB")) {
                    I->grp = xz(sizeof(int) * (m + 2));
                    for (int j = 0; j < n; j++) if (!(I->nd && I->isd[j])) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->grp[R->Ai[p] + 1]++;
                    for (int i = 0; i < m; i++) I->grp[i + 1] += I->grp[i];
                    I->grq = xm(sizeof(int) * ((size_t)I->grp[m] + 1)); I->grj = xm(sizeof(int) * ((size_t)I->grp[m] + 1));
                    { int *f = xm(sizeof(int) * (m + 1)); memcpy(f, I->grp, sizeof(int) * m);
                      for (int j = 0; j < n; j++) if (!(I->nd && I->isd[j])) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) { const int t = f[R->Ai[p]]++; I->grq[t] = p; I->grj[t] = j; }
                      free(f); }
                    if (stmp_) fprintf(stderr, "[qp stamp: the table's start %.4f s after the entry]\n", now() - tst0_);
                    const double tg0_ = now();
                    if (ahit_ && g_qp_memo->M == I->M) {        /* (the table kept: the same pattern, the same analysis) */
                        I->gmp = g_qp_memo->gmp; I->gmk = g_qp_memo->gmk; I->gmo = g_qp_memo->gmo;
                        if (verbose >= 2) qp_printf("  the row-wise assembly's table kept from the previous solve of this model\n");
                    } else if (!ahit_ && !(qp_getenv("BRISK_QPTABOLD") && atoi(qp_getenv("BRISK_QPTABOLD")))) {
                    /* (1 November 2026, the SOCP developer) the same table from M's pattern: row i's neighbours below it (k > i,
                     * not a dense unknown) in the order the pattern found them, which is the order of the discovery below (both
                     * walk row i's sparse columns in increasing order and the rows of each column; a row is placed where it is
                     * first met, and every row below i is met in the same column by both); then the places in the factor, row by
                     * row on the threads (each row's own slots: the same table at any thread count). The 96-mass MPC plant (QP):
                     * 8.8 million entries, 0.59 s on one thread (BRISK_QPTABOLD=1: the discovery, as before) */
                    int ntt_ = 1;
#ifdef _OPENMP
                    if ((double)tn > 4e6 && !omp_in_parallel()) ntt_ = omp_get_max_threads();
#endif
                    I->gmp = xm(sizeof(int) * (m + 2)); I->gmp[0] = 0;
                    #pragma omp parallel for num_threads(ntt_) schedule(static)
                    for (int i = 0; i < m; i++) { int c = 0; for (int t = 0; t < dg[i]; t++) { const int k = nb[i][t]; c += k > i && k < m; } I->gmp[i + 1] = c; }
                    for (int i = 0; i < m; i++) I->gmp[i + 1] += I->gmp[i];
                    const size_t ne = (size_t)I->gmp[m];
                    I->gmk = xm(sizeof(int) * (ne + 1)); I->gmo = xm(sizeof(size_t) * (ne + 1));
                    #pragma omp parallel for num_threads(ntt_) schedule(dynamic, 64)
                    for (int i = 0; i < m; i++) { int w = I->gmp[i]; for (int t = 0; t < dg[i]; t++) { const int k = nb[i][t]; if (k > i && k < m) { I->gmk[w] = k; I->gmo[w] = lmpos ? lmpos[w] : M_OFF(k, i); w++; } } }
                    if (akey_ && g_qp_memo->M == I->M) { qp_memo_table_free(g_qp_memo); g_qp_memo->gmp = I->gmp; g_qp_memo->gmk = I->gmk; g_qp_memo->gmo = I->gmo; g_qp_memo->akey = akey_; }
                    } else {
                    /* M's entries below the diagonal, row by row: the rows k > i sharing a sparse column with row i */
                    int *mk2 = xm(sizeof(int) * (m + 1)); for (int i = 0; i < m; i++) mk2[i] = -1;
                    size_t cap = (size_t)m + 16, ne = 0; I->gmp = xm(sizeof(int) * (m + 2)); I->gmk = xm(sizeof(int) * cap);
                    for (int i = 0; i < m; i++) {
                        I->gmp[i] = (int)ne;
                        for (int t = I->grp[i]; t < I->grp[i + 1]; t++) { const int p = I->grq[t], j = I->grj[t];
                            for (int q = p + 1; q < R->Ap[j + 1]; q++) { const int k = R->Ai[q]; if (mk2[k] != i) { mk2[k] = i; if (ne == cap) { cap *= 2; I->gmk = realloc(I->gmk, sizeof(int) * cap); } I->gmk[ne++] = k; } } }
                    }
                    I->gmp[m] = (int)ne; free(mk2);
                    I->gmo = xm(sizeof(size_t) * (ne + 1));
                    for (int i = 0; i < m; i++) for (int t = I->gmp[i]; t < I->gmp[i + 1]; t++) I->gmo[t] = M_OFF(I->gmk[t], i);
                    if (akey_ && g_qp_memo->M == I->M) { qp_memo_table_free(g_qp_memo); g_qp_memo->gmp = I->gmp; g_qp_memo->gmk = I->gmk; g_qp_memo->gmo = I->gmo; g_qp_memo->akey = akey_; }
                    }
                    I->gw = xz(sizeof(double) * (m + 1));
                    if (verbose >= 2 && !ahit_) qp_printf("  the row-wise assembly's table: %.0f entries, %.3f s\n", (double)I->gmp[m], now() - tg0_);
                    { double w_ = 0; for (int i = 0; i < m; i++) for (int t = I->grp[i]; t < I->grp[i + 1]; t++) w_ += R->Ap[I->grj[t] + 1] - I->grq[t]; I->gwork = w_; }
                } else {
                I->mpst = xm(sizeof(int) * (n + 1)); long np = 0;
                for (int j = 0; j < n; j++) { I->mpst[j] = (int)np; const long c = (I->nd && I->isd[j]) ? 0 : R->Ap[j + 1] - R->Ap[j]; np += c * (c - 1) / 2; }
                I->mpst[n] = (int)np;
                I->offMp = xm(sizeof(size_t) * (np + 1));
                for (int j = 0; j < n; j++) { if (I->nd && I->isd[j]) continue; int q = I->mpst[j]; for (int a = R->Ap[j]; a < R->Ap[j + 1]; a++) for (int b = R->Ap[j]; b < a; b++) { const int ia = R->Ai[a], ib = R->Ai[b]; I->offMp[q++] = M_OFF(ia > ib ? ia : ib, ia > ib ? ib : ia); } }
                }
                }   /* (the dense assembly's else) */
#undef M_OFF
                free(lmpos);
                if (verbose && I->K) qp_printf("normal equations: %d rows, nnz(L) = %zu (the augmented system's: %zu)\n", m, schol_nnz(I->M), schol_nnz(I->K));
                else if (verbose) qp_printf("normal equations: %d rows, nnz(L) = %zu (the augmented system not analysed: its own entries %zu)\n", m, schol_nnz(I->M), (size_t)n + m + R->Ap[n] + R->Hp[n]);
                { static int fall = -1; if (fall < 0) { const char *e = qp_getenv("BRISK_QPNEFALL"); fall = e ? atoi(e) : 1; }
                  if (fall) I->Kspare = I->K; else schol_free(I->K); }
                I->K = NULL;
            } else if (Mc) schol_free(Mc);
            free(rp); free(rj); free(mk); free(dg); free(nb); free(pl); free(dpos);
        }
      pcg_ready:
        free(isd);
        /* the dissection on the augmented system when it is the one chosen. (10 December 2026, the QP developer;
         * BRISK_QPNDFILL=0: without the bound) not where the minimum-degree factor is within a tenth of the matrix's own
         * lower triangle: every ordering's factor holds the matrix's own entries, so a dissection can save at most that
         * fill. A dense H: Q217-0335 (QP, 2,133 variables, 610 rows), 2.32 million entries in the factor against 2.30 in the
         * matrix, the dissection 0.17 s of a 1.9 s solve for the same flops */
        static int ndfill_ = -1; if (ndfill_ < 0) { const char *e = qp_getenv("BRISK_QPNDFILL"); ndfill_ = !(e && atoi(e) == 0); }
        if (qp_nd_mode() == 1 && I->K && !I->M && !I->hpc && schol_flops(I->K) >= 1e9
            && !(ndfill_ && (double)schol_nnz(I->K) <= 1.1 * (double)((size_t)n + m + R->Ap[n] + R->Hp[n]))) {
            SChol *K0 = I->K; I->K = NULL;
            const int ao = schol_set_amd(3); qp_nd_now = 1; schol_set_nd_budget(qp_nd_budget());
            const double tn = now();
            const int rk = k_build(I);
            qp_nd_now = 0; schol_set_nd_budget(0); schol_set_amd(ao);
            if (verbose >= 2) qp_printf("  the augmented system's nested dissection %.3f s: %.3g flops against AMD's %.3g\n", now() - tn, (!rk && I->K) ? schol_flops(I->K) : -1.0, schol_flops(K0));
            if (!rk && I->K && schol_flops(I->K) < schol_flops(K0)) schol_free(K0);
            else { if (I->K) schol_free(I->K); I->K = NULL; I->K = K0; k_build_offsets(I); }
        }
    }
    if (stmp_) fprintf(stderr, "[qp stamp: before the factorization's set-up %.4f s after the entry]\n", now() - tst0_);
    {   SChol *Fk = I->M ? I->M : I->K;
        double ff = Fk ? schol_flops(Fk) : 0, fs = Fk ? 4.0 * (double)schol_nnz(Fk) + 4.0 * ((double)R->Ap[n] + (double)R->Hp[n]) : 1;
        if (!Fk && I->lk_only) { ff = I->lk_fl; fs = 4.0 * I->lk_nz + 4.0 * ((double)R->Ap[n] + (double)R->Hp[n]); }      /* (the column-by-column factorization without the shared analysis) */
        if (I->sne) { ff = qp_stagene_fact_work(I->sne) + qp_stagene_form_work(I->sne); fs = qp_stagene_solve_work(I->sne) + 4.0 * ((double)R->Ap[n] + (double)R->Hp[n]); }
        if (I->stg) { ff = qp_stage_fact_work(I->stg); fs = qp_stage_solve_work(I->stg) + 4.0 * ((double)R->Ap[n] + (double)R->Hp[n]); }
        const double ratio = ff / fmax(fs, 1.0);
        /* 3 correctors (BRISK_QPCORR=k: k; -1: the LP method's rule by flop ratios 10/30/50, a test: on the 138 Maros-Meszaros
         * QPs it gave 3,173 iterations against 2,382, the small factorizations getting none; the flop ratio also overstates
         * a factorization against a memory-bound solve, QPLIB_10038: 93 by flops, 9 measured) */
        I->kcorr = 3;
        const char *e = qp_getenv("BRISK_QPCORR");
        if (e) I->kcorr = atoi(e) >= 0 ? atoi(e) : ratio > 50 ? 3 : ratio > 30 ? 2 : ratio > 10 ? 1 : 0;
        /* (14 November 2026, the QP developer; a test, BRISK_QPCORR=-2) The number by the time an iteration takes: one
         * factorization worth r solves and 2 + k solves with k correctors, (r + 2 + k) in solves, times the iterations, which
         * k correctors cut by about 13, 20 and 25 % (the Maros-Meszaros QPs: 3,173 iterations without correctors, 2,382
         * with three). k correctors pay against k - 1 when r exceeds 5, 8 and 11. Where a factorization costs about as
         * much as a solve (a banded or stage-structured QP), a corrector costs a third of an iteration to save an eighth. */
        if (e && atoi(e) == -2) I->kcorr = ratio > 11 ? 3 : ratio > 8 ? 2 : ratio > 5 ? 1 : 0;
        /* (a test, BRISK_QPCORR=-3; the A/B of -2 on the QP sets, bench/qp_1114/res/ab3_corr.txt: 4 % faster overall with no
         * status changed, but STADAT1, QP, 44 -> 194 iterations: its steps are short, and there the correctors are what
         * the iteration needs whatever a solve costs) A corrector is tried when its best case pays. The step a to be
         * taken leaves 1 - a of the complementarity; a corrector can lengthen it to a' = 0.995 min(1, 1.5 a + 0.1) at
         * best, and the iterations then left scale as log(1 - a) / log(1 - a'). With r the factorization's work in solves
         * and k correctors taken already, an iteration costs r + 2 + k solves without it and r + 3 + k with it: it is
         * tried when (r + 3 + k) log(1 - a) / log(1 - a') < r + 2 + k. A step of 0.5 always gets it (0.37 of the
         * iterations for at most 1.5 times the cost); a step of 0.99 only when a factorization costs 5 solves or more. */
        I->corr_pay = e && atoi(e) == -3; I->fsratio = ratio;
        /* (a test, BRISK_QPCORR=-4) The same test with the expected case in place of the best one, and the factorization's
         * work in solves by time rather than by operations. A corrector aims at the step a' above and gives a share g of
         * the way from a to a'; g is measured on the correctors tried so far in this solve (0 for one that is dropped),
         * with one prior trial at 1/2: the step expected is a + g (a' - a). On the banded QPs of the benchmark the best
         * case let nearly every corrector through (steps of 0.5 to 0.95), three solves an iteration for one iteration
         * saved in nine (contact projection, 8,192 variables: 74 ms with three correctors, 54 ms without any). A short
         * step still gets its corrector whatever a solve costs (a step of 0.1 hoped to 0.25 pays from g = 0.3 on), and a
         * long one only where a factorization costs several solves. The work in solves: the operation ratio over the
         * rate at which the factorization's dense kernels run against a solve's, taken as the factor's mean front width
         * over 32, between 1 and 6, and at least 1 (a factorization is never cheaper than a solve: on fronts of 3 to 5
         * columns the count says 0.3 to 0.7 and the clock 0.8 to 1.7). Against the clock on one thread, ten QPs of
         * 14 November: mass-spring and thermal MPC by stage 4.4 and 5.9 (measured 7.1 and 6.7), CVXQP3_L 22 (19),
         * CONT-200 8.8 (7.7), NNLS_20 23 (34), LASSO_200 4.0 (2.2), STADAT1 and LISWET1 1 (1.0 and 0.8). Counts only:
         * the same choice on every run and at every thread count. */
        if (!e || atoi(e) == -4) {
            double lz = Fk ? (double)schol_nnz(Fk) : I->lk_only ? I->lk_nz : 0; if (I->sne) lz = qp_stagene_lnz(I->sne);
            const double wbar = lz > 0 ? ff / lz : 1.0, rate = fmin(fmax(wbar / 32.0, 1.0), 6.0);
            I->corr_pay = 2; I->fsratio = fmax(ratio / rate, 1.0); I->cgam = 0.5; I->cgsum = 0; I->cgn = 0;
            if (verbose >= 2) qp_printf("  correctors by their expected gain: a factorization's work %.1f solves (%.1f by operations, mean front %.0f)\n", I->fsratio, ratio, wbar);
        }
        if (I->corr_pay) I->kcorr = 3;
        if (stmp_) fprintf(stderr, "[qp stamp: the analysis done %.4f s after the entry]\n", now() - tst0_);
        if (verbose && I->pcg) qp_printf("normal equations: %d rows, solved by conjugate gradients; analysis %.3fs; %d corrector%s\n", m, now() - ta, I->kcorr, I->kcorr == 1 ? "" : "s");
        else if (verbose && !I->stg && !I->sne) qp_printf("factorization: %d unknowns, nnz(L) = %zu, %.2e flops (%.0f solves), analysis %.3fs; %d corrector%s\n", I->M ? m : N, Fk ? schol_nnz(Fk) : (size_t)(I->lk_only ? I->lk_nz : 0),
                            ff, ratio, now() - ta, I->kcorr, I->kcorr == 1 ? "" : "s"); }
    I->rho = 1e-8; I->delta = 1e-8; I->rho_ref = 1e-14; I->delta_ref = 1e-14; I->tol = tol; I->e_prev = HUGE_VAL; I->e1_prev = HUGE_VAL; I->prtight = 0;
    {   static int px = -1; static double pr0 = 1e-8, pd0 = 1e-8, pl0 = 1e-12;      /* (PIQP's own values: BRISK_QPPROXR=1e-6,1e-4,1e-10) */
        if (px < 0) { const char *e = qp_getenv("BRISK_QPPROX"); px = e ? atoi(e) : 0; e = qp_getenv("BRISK_QPPROXR"); if (e) sscanf(e, "%lf,%lf,%lf", &pr0, &pd0, &pl0); }
        /* (only where the factored matrix is the proximal subproblem's own: the full system; the normal equations put rho on
         * some columns only and keep dense columns apart) */
        if (px && !I->pcg && !I->hpc && !I->M && !I->sne && (px == 2 || I->K)) { I->prox = 1; I->rho = pr0; I->delta = pd0; I->px_lim = pl0; I->rho_ref = I->rho; I->delta_ref = I->delta; } }
    { const char *e = qp_getenv("BRISK_QPREG"); if (e) sscanf(e, "%lf,%lf", &I->rho, &I->delta); }
    { const char *e = qp_getenv("BRISK_QPDALL"); I->delta_ineq = e ? atof(e) : 0; I->delta_ineq_ref = 0; }
    { const char *e = qp_getenv("BRISK_QPREFREG"); if (e && atoi(e)) { I->rho_ref = I->rho; I->delta_ref = I->delta; I->delta_ineq_ref = I->delta_ineq; } }

    /* ---- the starting point: x from [-(H + I) A'; A I] [x; y] = [c; b], s = A x, slacks and multipliers shifted */
    /* (29 November 2026, the QP developer; BRISK_QPLINSTART=0: off) one linear system (no bound, no inequality row): the
     * start's system with the iteration's own diagonal terms (zero), which is the system itself, so that its solution,
     * refined below, is the answer and the method stops at iteration 0. The start with ones is a least-squares point that
     * solves the rows only (AUG2D, QP: dual error 2.3e-2, gap 2.2), and one Newton step then solved the system: two
     * factorizations where one does. 17 QPs of the ten sets (bench/qp_r7/linsys/start3.txt): 15 of them 0.68-0.97 of the
     * time (DTOC3 2 -> 0 iterations, 0.68; AUG2D 0.75; QPFIX_GRID_2500 2 -> 0, 0.78), QPFIX_GRID_40000 1.04 (the same two
     * iterations, one more refinement step) */
    static int lst_ = -1; if (lst_ < 0) { const char *e_ = qp_getenv("BRISK_QPLINSTART"); lst_ = !(e_ && atoi(e_) == 0); }
    const double d0_ = lst_ && I->N == 0 ? 0.0 : 1.0;
    for (int j = 0; j < n; j++) I->Dx[j] = d0_;
    for (int i = 0; i < m; i++) I->Ds[i] = d0_;
    /* (24 October 2026) the normal equations of a network QP (every column of A at most two entries) by the factor or by
     * the conjugate gradients, whichever costs less work an iteration: the factorization's flops at 2e10 a second and
     * s = 2 + correctors solves of 4 nnz(L) each, against s solves of k conjugate-gradient iterations of 4 nnz(A) + 2 n +
     * 20 m each, the solves at 1e9 a second (memory-bound); k from one solve of the start's system (Dx = Ds = 1). Rates
     * of one core and counts of work, not measured times: the choice is the same on every run and at every thread
     * count. BRISK_QPCG=0: never; 3: the factor whenever it fits (the conjugate gradients only where none does) */
    {   const char *ecg = qp_getenv("BRISK_QPCG"); const int cgm = ecg ? atoi(ecg) : 1;
        if (I->M && !I->nd && cgm == 1 && !I->pcg) {
            int ok2 = 1; for (int j = 0; j < n && ok2; j++) if (R->Ap[j + 1] - R->Ap[j] > 2) ok2 = 0;
            /* (the trial before the analysis lost against a factor's work at least this one's with the same solves an
             * iteration: the same k or a capped one, so the same verdict; not tried again) */
            const double sv_ = 2.0 + I->kcorr, tf_ = schol_flops(I->M) / 2e10 + sv_ * 4.0 * (double)schol_nnz(I->M) / 1e9;
            if (I->cg_tf_lost > 0 && sv_ == 5.0 && tf_ <= I->cg_tf_lost) ok2 = 0;
            if (ok2 && ne_pcg_setup(I)) {
                const double sv = sv_, tf = tf_;
                double k = 0; const double tc = ne_pcg_trial(I, sv, tf, &k);
                if (verbose >= 2) qp_printf("  the normal equations: the factor's work an iteration %.3g s, the conjugate gradients' %.3g s (%.0f iterations a solve)\n", tf, tc, k);
                if (tc < tf) {
                    qp_memo_drop(I);
                    schol_free(I->M); I->M = NULL; if (I->lm) { qp_ldl_free(I->lm); I->lm = NULL; } if (I->Kspare) { schol_free(I->Kspare); I->Kspare = NULL; }
                    if (verbose) qp_printf("normal equations: by conjugate gradients preconditioned by the spanning tree of the columns' weights over\n"
                                           "  the matrix's diagonal (every column has at most two entries), less work an iteration than the factor\n");
                } else ne_pcg_drop(I);
            }
        }
    }
    /* (14 November 2026, the QP developer) a persistent model's re-solve starts from its last optimal point (ipm_warm_start
     * above) when that point fits the problem and lies closer to the new solution than the standard start would */
    double pscale_ = -1.0;
    warm_ = g_qp_memo && g_qp_memo->wvalid && g_qp_memo->wn == n0 && g_qp_memo->wm == m0 && N > 0 ? ipm_warm_start(I, P, g_qp_memo, verbose) : 0;
    if (!warm_) {
        const double tf1_ = now();
        /* (29 November 2026, the QP developer; BRISK_QPSTARTUNITS: 0 the scaled units alone, as before; 2 the units before
         * the matrix scaling alone; 1, the default, the better of the two) The start's margin (x and s kept a unit inside
         * their bounds) and its multipliers' shifts are constants, and their units matter: with x = D x~ and the rows
         * scaled by E, a unit of column j before the scaling is 1 / D_j scaled units and its multiplier's D_j, a unit of
         * row i E_i and its multiplier's 1 / E_i. In those units the start's pairs, and their barrier weights z / t, are
         * those of the unscaled problem (STADAT1-3, QPLIB_8938, QPs: 44-45 iterations -> 14-21; PIQP 15-44); in the
         * scaled ones those of the scaled problem (QBRANDY 16 -> 21 in the other units, QSCRS8 18 -> 23,
         * QPSCALE_GRID_40000 20 -> 27). Both starts come from the same least-squares point, so the second costs a pass
         * over the vectors and one evaluation of the residuals: the one whose larger relative residual (primal or dual,
         * the method's measures at iteration 0) is smaller is kept (bench/qp_r7/NOTES.md, section 17), the one in the units before
         * the scaling only when it is centred about as well (start_offbox). The start
         * system's terms stay in the scaled units (in the other units too, the CVXQP QPs took twice the iterations). */
        static int sun_ = -1; if (sun_ < 0) { const char *e_ = qp_getenv("BRISK_QPSTARTUNITS"); sun_ = e_ ? atoi(e_) : 1; }
        int sim_ = sun_ == 2;      /* (the units of the start being built) */
#define QS_UC(j) (sim_ ? 1.0 / R->D[j] : 1.0)
#define QS_ZC(j) (sim_ ? R->D[j] : 1.0)
#define QS_UR(i) (sim_ ? R->E[i] : 1.0)
#define QS_YR(i) (sim_ ? 1.0 / R->E[i] : 1.0)
        int fail = (I->K || I->lk || I->M || I->pcg || I->stg || I->sne) ? ipm_factor(I) : 0;
        if (stmp_) fprintf(stderr, "[qp stamp: the start's factorization %.4f s]\n", now() - tf1_);
        if (fail) { if (verbose) qp_printf("the first factorization failed\n"); Res->status = QP_NUMERICAL; goto done; }
        for (int j = 0; j < n; j++) I->rhs[j] = R->c[j];
        for (int i = 0; i < m; i++) {
            const double lo = R->rl[i], hi = R->ru[i];
            I->rhs[n + i] = R->eq[i] ? lo : (fin(lo) && fin(hi)) ? 0.5 * (lo + hi) : fin(lo) ? lo : hi;
        }
        /* the system solved here has Ds^-1 = 1 on the inequality rows and delta on the equalities */
        if (N > 0) { memcpy(I->sol, I->rhs, sizeof(double) * N); kbase(I, I->sol); }
        /* (one linear system, d0_ = 0: the start is the system's solution; up to three steps of refinement against the
         * reference matrix, each to halve the residual at least, to 1e-4 of the tolerance, so that the start can be the
         * answer: AUG2D, QP, 3.5e-7 after the solve, 1.1e-13 after one step) */
        if (N > 0 && d0_ == 0) {
            const double bn_ = nrmi(N, I->rhs) + 1e-300; double rp_ = 1e300;
            for (int r_ = 0; r_ < 3; r_++) {
                kmul(I, I->sol, I->res); for (int k = 0; k < N; k++) I->res[k] = I->rhs[k] - I->res[k];
                const double rn_ = nrmi(N, I->res);
                if (!(rn_ > 1e-4 * tol * bn_) || rn_ > 0.5 * rp_) break; rp_ = rn_;
                kbase(I, I->res); for (int k = 0; k < N; k++) I->sol[k] += I->res[k];
            }
        }
        if (stmp_) fprintf(stderr, "[qp stamp: the start's factorization and solve %.4f s]\n", now() - tf1_);
        for (int j = 0; j < n; j++) I->x[j] = I->sol[j];
        for (int i = 0; i < m; i++) I->y[i] = I->sol[n + i];
        for (int i = 0; i < m; i++) I->s[i] = 0;
        for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) I->s[R->Ai[p]] += R->Ax[p] * I->x[j];
        hmul_red(R, I->x, I->hx);
        double *zt = I->rd;              /* z = H x + c - A'y */
        for (int j = 0; j < n; j++) zt[j] = I->hx[j] + R->c[j];
        for (int j = 0; j < n; j++) for (int p = R->Ap[j]; p < R->Ap[j + 1]; p++) zt[j] -= R->Ax[p] * I->y[R->Ai[p]];
        /* (22 October 2026) the slacks are functions of x and s, t = x - xl, w = s - rl, exactly: x and s are moved into
         * the interior of their bounds here and kept there by the step rule. As separate variables with their own
         * residuals x - t - xl, the residuals' rounding (1e-16 |x|) divided by slacks near 1e-17 at the end put errors
         * of order one into the dual step: the dual residual grew by about 40 times an iteration (QSCTAP1, LASER) */
        static int smode = -1; if (smode < 0) { const char *e = qp_getenv("BRISK_QPSTART"); smode = e ? atoi(e) : 0; }
        if (smode == 1 && I->N > 0) {
            /* Mehrotra's starting point (Mehrotra 1992, sec. 7), for bounds and ranged rows: the least-squares point's
             * slacks a (x - xl, xu - x, s - rl, ru - s) and multipliers b (z and -z of the bounds, y and -y of the rows)
             * shifted by 1.5 times their most negative entry, then by 1/2 a'b / sum(b) and 1/2 a'b / sum(a): the start's
             * complementarity has the scale of the problem's gap. With a fixed margin and a multiplier shift of 1e-2 the
             * start's complementarity was far too small for the distance to the solution, and the iterates crawled at
             * steps near 0.1 (YAO: 107 iterations, Gurobi's barrier 25) */
            double amin = 1e300, bmin = 1e300;
            for (int j = 0; j < n; j++) {
                if (R->hl[j]) { amin = fmin(amin, I->x[j] - R->xl[j]); bmin = fmin(bmin, zt[j]); }
                if (R->hu[j]) { amin = fmin(amin, R->xu[j] - I->x[j]); bmin = fmin(bmin, -zt[j]); }
            }
            for (int i = 0; i < m; i++) {
                if (R->gl[i]) { amin = fmin(amin, I->s[i] - R->rl[i]); bmin = fmin(bmin, I->y[i]); }
                if (R->gu[i]) { amin = fmin(amin, R->ru[i] - I->s[i]); bmin = fmin(bmin, -I->y[i]); }
            }
            const double dp = fmax(-1.5 * amin, 0), dd = fmax(-1.5 * bmin, 0);
            double ab = 0, sa = 0, sb = 0;
#define MACC(A, B) { const double a_ = (A) + dp, b_ = (B) + dd; ab += a_ * b_; sa += a_; sb += b_; }
            for (int j = 0; j < n; j++) { if (R->hl[j]) MACC(I->x[j] - R->xl[j], zt[j]); if (R->hu[j]) MACC(R->xu[j] - I->x[j], -zt[j]); }
            for (int i = 0; i < m; i++) { if (R->gl[i]) MACC(I->s[i] - R->rl[i], I->y[i]); if (R->gu[i]) MACC(R->ru[i] - I->s[i], -I->y[i]); }
#undef MACC
            double Dp = dp + 0.5 * ab / fmax(sb, 1e-300), Dd = dd + 0.5 * ab / fmax(sa, 1e-300);
            if (!(Dp > 0) || !isfinite(Dp)) Dp = 1;
            if (!(Dd > 0) || !isfinite(Dd)) Dd = 1;
            /* x and s shifted by Dp into their bounds (a column or row bounded on both sides: kept a quarter of its range
             * inside each bound), the multipliers by Dd */
            for (int j = 0; j < n; j++) {
                if (R->hl[j] && R->hu[j]) { const double g = fmin(Dp, 0.25 * (R->xu[j] - R->xl[j])); I->x[j] = fmin(fmax(I->x[j], R->xl[j] + g), R->xu[j] - g); }
                else if (R->hl[j]) I->x[j] += Dp;
                else if (R->hu[j]) I->x[j] -= Dp;
                if (R->hl[j]) { I->tl[j] = I->x[j] - R->xl[j]; I->zl[j] = zt[j] + Dd; }
                if (R->hu[j]) { I->tu[j] = R->xu[j] - I->x[j]; I->zu[j] = -zt[j] + Dd; }
            }
            for (int i = 0; i < m; i++) {
                if (R->eq[i]) continue;
                if (R->gl[i] && R->gu[i]) { const double g = fmin(Dp, 0.25 * (R->ru[i] - R->rl[i])); I->s[i] = fmin(fmax(I->s[i], R->rl[i] + g), R->ru[i] - g); }
                else if (R->gl[i]) I->s[i] += Dp;
                else if (R->gu[i]) I->s[i] -= Dp;
                if (R->gl[i]) { I->wl[i] = I->s[i] - R->rl[i]; I->vl[i] = I->y[i] + Dd; }
                if (R->gu[i]) { I->wu[i] = R->ru[i] - I->s[i]; I->vu[i] = -I->y[i] + Dd; }
            }
            /* a pair whose multiplier is still not positive (a two-sided bound kept inside its range): set to Dd */
            for (int j = 0; j < n; j++) { if (R->hl[j] && !(I->zl[j] > 0)) I->zl[j] = Dd; if (R->hu[j] && !(I->zu[j] > 0)) I->zu[j] = Dd; }
            for (int i = 0; i < m; i++) { if (R->gl[i] && !(I->vl[i] > 0)) I->vl[i] = Dd; if (R->gu[i] && !(I->vu[i] > 0)) I->vu[i] = Dd; }
            for (int i = 0; i < m; i++) if (!R->eq[i]) I->y[i] = (R->gl[i] ? I->vl[i] : 0) - (R->gu[i] ? I->vu[i] : 0);
            if (verbose > 2) qp_printf("Mehrotra's start: primal shift %.2e, dual shift %.2e\n", Dp, Dd);
        } else {
        const int npass_ = sun_ == 1 && I->N > 0 ? 2 : 1; int chose_ = sun_ == 2; double m0_ = 0, m1_ = 0, f0_ = 0;
        double *sv_ = npass_ == 2 ? xm(sizeof(double) * ((size_t)7 * n + (size_t)8 * m + 1)) : NULL;
        double *lx_ = sv_, *lz_ = lx_ + n, *ls_ = lz_ + n, *ly_ = ls_ + m, *ox_ = ly_ + m, *os_ = ox_ + n, *oy_ = os_ + m,
               *otl_ = oy_ + m, *otu_ = otl_ + n, *ozl_ = otu_ + n, *ozu_ = ozl_ + n, *owl_ = ozu_ + n, *owu_ = owl_ + m,
               *ovl_ = owu_ + m, *ovu_ = ovl_ + m;
        if (sv_) { memcpy(lx_, I->x, sizeof(double) * n); memcpy(lz_, zt, sizeof(double) * n); memcpy(ls_, I->s, sizeof(double) * m); memcpy(ly_, I->y, sizeof(double) * m); }
        for (int pass_ = 0; pass_ < npass_; pass_++) {
        if (pass_ == 1) { sim_ = 1; memcpy(I->x, lx_, sizeof(double) * n); memcpy(zt, lz_, sizeof(double) * n); memcpy(I->s, ls_, sizeof(double) * m); memcpy(I->y, ly_, sizeof(double) * m); }
        static double mg = -1; if (mg < 0) { const char *e = qp_getenv("BRISK_QPMARGIN"); mg = e ? atof(e) : 1.0; }
        for (int j = 0; j < n; j++) { const double mgj = mg * QS_UC(j);
            if (R->hl[j] && R->hu[j]) { const double g = fmin(mgj, 0.25 * (R->xu[j] - R->xl[j])); I->x[j] = fmin(fmax(I->x[j], R->xl[j] + g), R->xu[j] - g); }
            else if (R->hl[j]) I->x[j] = fmax(I->x[j], R->xl[j] + mgj);
            else if (R->hu[j]) I->x[j] = fmin(I->x[j], R->xu[j] - mgj);
        }
        for (int i = 0; i < m; i++) { const double mgi = mg * QS_UR(i);
            if (R->eq[i]) continue;
            if (R->gl[i] && R->gu[i]) { const double g = fmin(mgi, 0.25 * (R->ru[i] - R->rl[i])); I->s[i] = fmin(fmax(I->s[i], R->rl[i] + g), R->ru[i] - g); }
            else if (R->gl[i]) I->s[i] = fmax(I->s[i], R->rl[i] + mgi);
            else if (R->gu[i]) I->s[i] = fmin(I->s[i], R->ru[i] - mgi);
        }
        double mind = 1e300;
        for (int j = 0; j < n; j++) {
            if (R->hl[j]) { I->tl[j] = I->x[j] - R->xl[j]; I->zl[j] = fmax(zt[j], 0); mind = fmin(mind, I->zl[j]); }
            if (R->hu[j]) { I->tu[j] = R->xu[j] - I->x[j]; I->zu[j] = fmax(-zt[j], 0); mind = fmin(mind, I->zu[j]); }
        }
        for (int i = 0; i < m; i++) {
            if (R->eq[i]) continue;
            if (R->gl[i]) { I->wl[i] = I->s[i] - R->rl[i]; I->vl[i] = fmax(I->y[i], 0); mind = fmin(mind, I->vl[i]); }
            if (R->gu[i]) { I->wu[i] = R->ru[i] - I->s[i]; I->vu[i] = fmax(-I->y[i], 0); mind = fmin(mind, I->vu[i]); }
        }
        if (I->N > 0) {
            /* the multipliers shifted (Mehrotra's rule on the dual side: positive, then balanced against the slacks) */
            double sp = 0, pd = 0;
            for (int j = 0; j < n; j++) { const double zc = QS_ZC(j), uc = QS_UC(j);
                if (R->hl[j]) { I->zl[j] += 1e-2 * zc; sp += I->tl[j] / uc; pd += I->tl[j] * I->zl[j] / (uc * zc); }
                if (R->hu[j]) { I->zu[j] += 1e-2 * zc; sp += I->tu[j] / uc; pd += I->tu[j] * I->zu[j] / (uc * zc); }
            }
            for (int i = 0; i < m; i++) { const double yr = QS_YR(i), ur = QS_UR(i);
                if (R->gl[i]) { I->vl[i] += 1e-2 * yr; sp += I->wl[i] / ur; pd += I->wl[i] * I->vl[i] / (ur * yr); }
                if (R->gu[i]) { I->vu[i] += 1e-2 * yr; sp += I->wu[i] / ur; pd += I->wu[i] * I->vu[i] / (ur * yr); }
            }
            static double dsh = -1; if (dsh < 0) { const char *e = qp_getenv("BRISK_QPDSHIFT"); dsh = e ? atof(e) : 1e-2; }
            const double ed = 0.5 * pd / fmax(sp, 1e-300) + dsh;
            for (int j = 0; j < n; j++) { const double zc = QS_ZC(j); if (R->hl[j]) I->zl[j] += ed * zc; if (R->hu[j]) I->zu[j] += ed * zc; }
            for (int i = 0; i < m; i++) { const double yr = QS_YR(i); if (R->gl[i]) I->vl[i] += ed * yr; if (R->gu[i]) I->vu[i] += ed * yr; }
            (void)mind;
            /* (28 November 2026, the QP developer; BRISK_QPCENTRE=0: off) a pair far outside the centrality correctors'
             * box [0.1, 10] sigma mu (below a hundredth of the start's mean complementarity) gets the multiplier that puts
             * it on the box's lower edge, z = 0.1 mean / t. A bound whose range is narrow against the margin gets a slack of
             * a quarter of its range, and the common shift leaves its product far below the others (DCOPF_9241_pegase, QP:
             * slacks of 6e-5 for 2,890 bounds, products 3e-6 to 1e-2 of the mean): its barrier weight z / t is too small to
             * hold the variable while the first directions move the others, and the first seven steps were 2e-5 to 0.16.
             * The pairs between a hundredth and a tenth of the mean are left to the correctors (raised as well, the
             * certificate of the infeasible BCTRLI_200 took 6 iterations instead of 1, QPLIB_8500 25 instead of 22, and
             * QPSCALE_GRID_40000 ended at reduced accuracy). On the QP sets: the 18 DCOPF QPs 404 -> 316 iterations, the
             * Maros-Meszaros QPs 2,778 -> 2,724 (QPILOTNO 42 -> 28, QCAPRI 53 -> 42, QETAMACR 29 -> 22), no status changed */
            { static int cen_ = -1; if (cen_ < 0) { const char *e_ = qp_getenv("BRISK_QPCENTRE"); cen_ = !(e_ && atoi(e_) == 0); }
              if (cen_) {
                double s2 = 0; long c2 = 0;
                for (int j = 0; j < n; j++) { if (R->hl[j]) { s2 += I->tl[j] * I->zl[j]; c2++; } if (R->hu[j]) { s2 += I->tu[j] * I->zu[j]; c2++; } }
                for (int i = 0; i < m; i++) { if (R->gl[i]) { s2 += I->wl[i] * I->vl[i]; c2++; } if (R->gu[i]) { s2 += I->wu[i] * I->vu[i]; c2++; } }
                const double mb = c2 ? s2 / (double)c2 : 0, lo = 1e-2 * mb, tg = 0.1 * mb;
#define QP_CENTRE(T, Z) { if ((T) > 0 && (T) * (Z) < lo) (Z) = tg / (T); }
                for (int j = 0; j < n; j++) { if (R->hl[j]) QP_CENTRE(I->tl[j], I->zl[j]); if (R->hu[j]) QP_CENTRE(I->tu[j], I->zu[j]); }
                for (int i = 0; i < m; i++) { if (R->gl[i]) QP_CENTRE(I->wl[i], I->vl[i]); if (R->gu[i]) QP_CENTRE(I->wu[i], I->vu[i]); }
#undef QP_CENTRE
              } }
        }
        /* the rows' multiplier consistent with the slacks' multipliers */
        for (int i = 0; i < m; i++) if (!R->eq[i]) I->y[i] = (R->gl[i] ? I->vl[i] : 0) - (R->gu[i] ? I->vu[i] : 0);
        if (npass_ == 2) {
            const double mr_ = start_merit(I);
            const double fr_ = start_offbox(I);
            if (pass_ == 0) {
                m0_ = mr_; f0_ = fr_;
                memcpy(ox_, I->x, sizeof(double) * n); memcpy(os_, I->s, sizeof(double) * m); memcpy(oy_, I->y, sizeof(double) * m);
                memcpy(otl_, I->tl, sizeof(double) * n); memcpy(otu_, I->tu, sizeof(double) * n); memcpy(ozl_, I->zl, sizeof(double) * n); memcpy(ozu_, I->zu, sizeof(double) * n);
                memcpy(owl_, I->wl, sizeof(double) * m); memcpy(owu_, I->wu, sizeof(double) * m); memcpy(ovl_, I->vl, sizeof(double) * m); memcpy(ovu_, I->vu, sizeof(double) * m);
            } else if (mr_ < m0_ && fr_ - f0_ < 0.5) { m1_ = mr_; chose_ = 1; }
            else {
                m1_ = mr_;
                memcpy(I->x, ox_, sizeof(double) * n); memcpy(I->s, os_, sizeof(double) * m); memcpy(I->y, oy_, sizeof(double) * m);
                memcpy(I->tl, otl_, sizeof(double) * n); memcpy(I->tu, otu_, sizeof(double) * n); memcpy(I->zl, ozl_, sizeof(double) * n); memcpy(I->zu, ozu_, sizeof(double) * n);
                memcpy(I->wl, owl_, sizeof(double) * m); memcpy(I->wu, owu_, sizeof(double) * m); memcpy(I->vl, ovl_, sizeof(double) * m); memcpy(I->vu, ovu_, sizeof(double) * m);
            }
        }
        }
        free(sv_);
        if (verbose > 1 && npass_ == 2) qp_printf("     the start's margin and shifts in the units %s the matrix scaling (largest relative residual %.1e; in the other units %.1e)\n", chose_ ? "before" : "of", chose_ ? m1_ : m0_, chose_ ? m0_ : m1_);
        }
#undef QS_UC
#undef QS_ZC
#undef QS_UR
#undef QS_YR
    }
    double bn = 1, cnrm = 1 + nrmi(n, R->c);
    for (int i = 0; i < m; i++) { if (fin(R->rl[i])) bn = fmax(bn, fabs(R->rl[i])); if (fin(R->ru[i])) bn = fmax(bn, fabs(R->ru[i])); }
    for (int j = 0; j < n; j++) { if (R->hl[j]) bn = fmax(bn, fabs(R->xl[j])); if (R->hu[j]) bn = fmax(bn, fabs(R->xu[j])); }
    if (verbose > 1) qp_printf("%4s %15s %15s %8s %8s %8s %8s %6s\n", "it", "primal obj", "dual obj", "pres", "dres", "gap", "mu", "step");
    { const double tp_ = now();
      if (!pe_done_) pe_setup(&PE, &pe_shared_, P, R);      /* (done before the rows were put in the stage order, when they were) */
      if (stmp_) fprintf(stderr, "[qp stamp: the rows' runs of the problem as given %.4f s; the first iteration starts %.4f s after the entry]\n", now() - tp_, now() - tst0_); }
    double terr_ = 0; const double tloop0_ = now();     /* (the log's times: the errors on the problem as given, the whole iteration) */
    int it, status = QP_MAXIT, nretry = 0, ul_it = -1, ul_nretry = 0; double ul_rho = 0, ul_delta = 0, ul_dineq = 0;
    /* the best point seen (by its largest error on the problem as given): returned when the iteration ends without
     * reaching the tolerance (a breakdown at the end, QPCBOEI2: the gap 1.9e-8 one iteration before) */
    double best = INFINITY, *bx = xm(sizeof(double) * (n0 + 1)), *by = xm(sizeof(double) * (m0 + 1)), *bz = xm(sizeof(double) * (n0 + 1));
    double pobj = 0, dobj = 0, epr = 1, edu = 1, egp = 1, mu = 0, alpha = 0, edu_prev = 1, ymul_prev = 0;
    /* (14 November 2026) the iteration that ends optimal has the returned point and its errors already: not computed again */
    double fin_e1 = 0, fin_e2 = 0, fin_e3 = 0; int fin_have = 0;
    I->long_bad = I->long_last = 0;
    static int undo2_ = -1; if (undo2_ < 0) { const char *e = qp_getenv("BRISK_QPUNDO"); undo2_ = e ? atoi(e) : 0; }
    for (it = 0; it <= maxit; it++) {
        if (stmp_) fprintf(stderr, "[qp stamp: loop: iteration %d starts %.6f s]\n", it, now() - tloop0_);
        compute_residuals(I);
        if (stmp_) fprintf(stderr, "[qp stamp: loop: iteration %d residuals %.6f s]\n", it, now() - tloop0_);
        if (qp_getenv("BRISK_QPDBGPAIR")) {     /* (a test: the pairs with the largest products and the largest dual terms) */
            double qm = -1, dm = 0; int km = -1, kd = -1; char tm = 0, td = 0;
#define DP_(T, Z, B, K, C) { const double q_ = (T) * (Z); if (q_ > qm) { qm = q_; km = (K); tm = (C); } const double d_ = fabs((Z) * (B)); if (d_ > dm) { dm = d_; kd = (K); td = (C); } }
            for (int j = 0; j < n; j++) { if (R->hl[j]) DP_(I->tl[j], I->zl[j], R->xl[j], j, 'l'); if (R->hu[j]) DP_(I->tu[j], I->zu[j], R->xu[j], j, 'u'); }
            for (int i = 0; i < m; i++) { if (R->gl[i]) DP_(I->wl[i], I->vl[i], R->rl[i], i, 'L'); if (R->gu[i]) DP_(I->wu[i], I->vu[i], R->ru[i], i, 'U'); }
#undef DP_
            #define PV_(c, k) ((c) == 'l' ? I->tl[k] : (c) == 'u' ? I->tu[k] : (c) == 'L' ? I->wl[k] : I->wu[k]), ((c) == 'l' ? I->zl[k] : (c) == 'u' ? I->zu[k] : (c) == 'L' ? I->vl[k] : I->vu[k]), ((c) == 'l' ? R->xl[k] : (c) == 'u' ? R->xu[k] : (c) == 'L' ? R->rl[k] : R->ru[k])
            fprintf(stderr, "[it %d: largest product %c%d: slack %.3e mult %.3e bound %.3e; largest dual term %c%d: slack %.3e mult %.3e bound %.3e; x/y %.3e; row as read %d]\n", it,
                    tm, km, PV_(tm, km), td, kd, PV_(td, kd), (td == 'l' || td == 'u') ? I->x[kd] : I->y[kd], (td == 'L' || td == 'U') && R->row0 ? R->row0[kd] : -1);
            #undef PV_
        }
        /* objectives (scaled): pobj = 1/2 x'Hx + c'x, dobj = -1/2 x'Hx + rows' and bounds' terms */
        double xhx = 0, cx = 0; for (int j = 0; j < n; j++) { xhx += I->x[j] * I->hx[j]; cx += R->c[j] * I->x[j]; }
        pobj = 0.5 * xhx + cx; dobj = -0.5 * xhx;
        for (int j = 0; j < n; j++) { if (R->hl[j]) dobj += I->zl[j] * R->xl[j]; if (R->hu[j]) dobj -= I->zu[j] * R->xu[j]; }
        for (int i = 0; i < m; i++) {
            if (R->eq[i]) { dobj += I->y[i] * R->rl[i]; continue; }
            if (R->gl[i]) dobj += I->vl[i] * R->rl[i];
            if (R->gu[i]) dobj -= I->vu[i] * R->ru[i];
        }
        double rpn = nrmi(m, I->rp);
        for (int j = 0; j < n; j++) { if (R->hl[j]) rpn = fmax(rpn, fabs(I->rtl[j])); if (R->hu[j]) rpn = fmax(rpn, fabs(I->rtu[j])); }
        for (int i = 0; i < m; i++) { if (R->gl[i]) rpn = fmax(rpn, fabs(I->rwl[i])); if (R->gu[i]) rpn = fmax(rpn, fabs(I->rwu[i])); }
        double rdn = fmax(nrmi(n, I->rd), nrmi(m, I->rs));
        /* (22 October 2026, a test: BRISK_QPMEAS=1) the measures in the scaled problem as the images of those of the
         * problem as read: its 1 is 1/b_s in the rows, c_s b_s in the dual equations and c_s in the objective, and the
         * objective includes the constant c0. With 1 in the scaled units the measures were absolute where c_s |f| is far
         * below 1 (BOYD2, QP: c_s = 2.5e-15, the refinement's gap target 4e4 on the problem as read; QPLIB_9002: c_s =
         * 1.3e-16) and too loose where c0 cancels most of the objective (LISWET1: c0 = 2,525, f = 36) */
        static int meas = -1; if (meas < 0) { const char *e = qp_getenv("BRISK_QPMEAS"); meas = e ? atoi(e) : 0; }
        const double one_p = meas ? 1.0 / R->bs : 1, one_d = meas ? R->cs * R->bs : 1, one_g = meas ? R->cs : 1, c0s = meas ? R->cs * (P->c0 + c0add) : 0;
        const double bnp = meas ? bn - 1 : bn;     /* (bn starts at 1) */
        const double dsz = fmax(cnrm - 1, fmax(nrmi(n, I->hx), fmax(nrmi(n, I->zl), fmax(nrmi(n, I->zu), nrmi(m, I->y)))));
        epr = rpn / (one_p + bnp + nrmi(n, I->x)); edu = rdn / (one_d + dsz); egp = fabs(pobj - dobj) / (one_g + fabs(pobj + c0s));
        /* (23 October 2026; the default from 24 October, BRISK_QPREFMU=0: a tenth of the present residuals) the refinement's targets held in the infeasible-start method's neighbourhood
         * |r_k| / mu_k <= |r_0| / mu_0 (Kojima, Megiddo and Mizuno; Wright 1997, chapter 6) instead of a tenth of the present
         * residuals: the residuals need only fall as fast as mu, and a full step (alpha = 1) leaves the solve's error as the
         * next residual, which the tenth then demanded to refine at every solve (QUADCMPC1, QP: primal residual 4e-9 at
         * iteration 1 with mu = 1.5; 58 refinement steps in 95 solves). The checks for a residual's growth compare with
         * what the last targets allowed (the last residual plus the solve's permitted error), not with the last residual */
        static int refmu_env = -1; if (refmu_env < 0) { const char *e = qp_getenv("BRISK_QPREFMU"); refmu_env = e ? atoi(e) : 1; }
        if (it == 0) I->refmu = refmu_env;
        static int rfnx_ = -1; if (rfnx_ < 0) { const char *e_ = qp_getenv("BRISK_QPRFNEXT"); rfnx_ = e_ ? atoi(e_) : 1; }
        const int refmu = I->refmu;
        double epr_allow = I->epr_prev, edu_allow = edu_prev;
        const double epr_last = I->epr_prev;        /* (the scaled primal error one iteration ago, for the infeasibility proof's rule below) */
        const double mu_now = I->N > 0 ? complementarity(I) / I->N : 0;
        if (refmu && it > 0) {
            /* (the growth is measured against the iteration's targets, before the corrector's factor sigma: the rules on
             * a residual's growth below were set on those; against the corrector's, PRIMAL1-3, QP, switched to the
             * augmented system on a growth that the full refinement removes) */
            const double rp_ = rfnx_ ? I->rf_pr_it : I->rf_pr, rd_ = rfnx_ ? I->rf_du_it : I->rf_du;
            epr_allow = fmax(epr_allow, (I->rpn_prev + rp_) / (one_p + bnp + nrmi(n, I->x)));
            edu_allow = fmax(edu_allow, (I->rdn_prev + rd_) / (one_d + dsz));
        }
        if (it == 0) { I->rpn0 = rpn; I->rdn0 = rdn; I->mu0 = mu_now; }
        /* the refinement's targets for the next directions (BRISK_QPREFINE=3): a tenth of the present residuals, at least
         * 1e-2 of the tolerance in the stop's measures */
        static double rfl = -1; if (rfl < 0) { const char *e_ = qp_getenv("BRISK_QPRFLOOR"); rfl = e_ ? atof(e_) : 1e-2; }
        /* (BRISK_QPRFLOOR, a test of 14 November 2026: the targets' floor in units of the tolerance. A floor of 1, the
         * solves ten times below the tolerance instead of a thousand, saves 10 of 36 solves on the banded QPs of the
         * benchmark at the same iterations, but over the eight QP sets it gains nothing (0.99 to 1.06) and loses the
         * one-iteration solves of equality-constrained QPs (EQQP_600, EQQP_1000: 1 -> 2 iterations) and QSIERRA (21 -> 38
         * iterations): not adopted, bench/qp_1114/res/rfl1_*) */
        I->rf_fl_pr = 0.1 * (rfl * tol * (one_p + bnp + nrmi(n, I->x)));
        I->rf_fl_du = 0.1 * (rfl * tol * (one_d + dsz));
        I->rf_fl_gap = 0.1 * (rfl * tol * (one_g + fabs(pobj + c0s)));
        I->rf_pr = fmax(0.1 * rpn, I->rf_fl_pr);
        I->rf_du = fmax(0.1 * rdn, I->rf_fl_du);
        I->rf_gap = fmax(0.1 * fabs(pobj - dobj), I->rf_fl_gap);
        /* (15 November 2026, the QP developer; BRISK_QPREFJOINT=0: each equation against its own start, as before) The
         * neighbourhood of Kojima, Megiddo and Mizuno bounds the whole residual vector, ||(r_p, r_d)|| / mu <= ||(r_p0,
         * r_d0)|| / mu_0, not each part by its own start: when the start satisfies the dual equations to rounding (the
         * start's solve gives it: a dual residual of 7e-17), "its own start" allowed the dual equations no error at all,
         * their target sat at its floor of 1e-2 of the tolerance from the first iteration, and every solve was refined
         * for an error of rho |dx| (1e-8 against a primal residual of 3e-2: contact projection, QP, a banded QP of 8,192
         * variables, 16 refinement steps in 36 solves). The joint bound for both, from the first iteration on. */
        static int rjoint = -1; if (rjoint < 0) { const char *e_ = qp_getenv("BRISK_QPREFJOINT"); rjoint = e_ ? atoi(e_) : 1; }
        if (refmu && I->mu0 > 0 && mu_now > 0 && (rjoint ? mu_now <= I->mu0 : mu_now < I->mu0)) {
            /* (the same afternoon: the joint bound only for the part whose own start is void, below the targets' floor. For
             * both parts always, 3 of the 331 QPs of the eight sets changed and none gained: QPCBOEI2 22 -> 23 iterations,
             * QPRET_NEAR_50000 61 -> 62, QPSCALE_GRID_40000 24 -> 79, whose dual equations then follow a primal start
             * 450 times larger; BRISK_QPREFJOINT=2: for both always) */
            const double rj_ = fmax(I->rpn0, I->rdn0);
            const double r0p = rjoint == 2 || (rjoint && I->rpn0 <= rfl * tol * (one_p + bnp + nrmi(n, I->x))) ? rj_ : I->rpn0;
            const double r0d = rjoint == 2 || (rjoint && I->rdn0 <= rfl * tol * (one_d + dsz)) ? rj_ : I->rdn0;
            if (!I->prtight) I->rf_pr = fmax(I->rf_pr, 0.1 * r0p * mu_now / I->mu0);
            I->rf_du = fmax(I->rf_du, 0.1 * r0d * mu_now / I->mu0);
        }
        /* (15 November 2026; BRISK_QPREFGAP=0: off) A start that satisfies both the primal and the dual equations to
         * rounding (smooth tracking, QP, a banded QP of 8,192 variables: primal residual 0, dual 5e-17, gap 21) has no
         * residual to follow at all: only the gap is left to close, and the stop needs the three measures below the
         * tolerance together. The equations then follow the gap: an error of a tenth of the present relative gap, in
         * the stop's own measures (20 refinement steps in 41 solves before). */
        {   static int rgap = -1; if (rgap < 0) { const char *e_ = qp_getenv("BRISK_QPREFGAP"); rgap = e_ ? atoi(e_) : 1; }
            const double fp_ = rfl * tol * (one_p + bnp + nrmi(n, I->x)), fd_ = rfl * tol * (one_d + dsz);
            if (rgap && refmu && I->rpn0 <= fp_ && I->rdn0 <= fd_ && isfinite(egp)) {
                if (!I->prtight) I->rf_pr = fmax(I->rf_pr, 0.1 * egp * (one_p + bnp + nrmi(n, I->x)));
                I->rf_du = fmax(I->rf_du, 0.1 * egp * (one_d + dsz)); } }
        I->rpn_prev = rpn; I->rdn_prev = rdn;
        I->px_cp = epr <= tol; I->px_cd = edu <= tol;
        /* (22 October 2026) the normal equations' breakdown: the dual residual a thousand times the last one after a step
         * (STADAT1: 2e-10 -> 4e-3 at iteration 44, the columns inside their bounds without a quadratic term at D near 1e12,
         * their tiny pivots replaced): the step undone, rho on every column from here on */
        /* (22 October 2026, a test: BRISK_QPUNDO=1) on the augmented system too: a step after which a residual is a thousand
         * times the last one is undone, and the direction recomputed from a factorization with 100 times the regularization
         * and the full refinement (QPLIB_8515, QP: a direction whose solve GMRES could not refine took the primal residual
         * from 1.9e-12 to 1.4 at a step of 1e-4); at most three times in a solve */
        { static int undo = -1; if (undo < 0) { const char *e = qp_getenv("BRISK_QPUNDO"); undo = e ? atoi(e) : 0; }
          if (undo && !I->M && I->K && it > 0 && I->nundo < 3 && (edu > 1e3 * fmax(edu_allow, 1e-14) || epr > 1e3 * fmax(epr_allow, 1e-14))) {
              state_restore(I); I->nundo++; I->redo = 1;
              I->rho = fmin(1e-4, I->rho * 100); I->delta = fmin(1e-4, I->delta * 100); I->fullref = 1; I->rmu_hold = 3;
              if (verbose) qp_printf("     a residual grew a thousandfold (dual %.1e -> %.1e, primal %.1e -> %.1e): the step undone, the regularization raised to %.0e, the full refinement\n", edu_prev, edu, I->epr_prev, epr, I->rho);
              it--; continue; } }
        if ((I->M || I->sne) && !I->nerho && it > 0 && edu > 1e3 * fmax(edu_allow, 1e-14)) {
            state_restore(I); I->redo = 1;
            /* (22 October 2026) the augmented system from here on, whose analysis was kept: rho on every column of the
             * normal equations made the dual residual grow thirtyfold an iteration on QPCBOEI2 (4.6e-12 -> 1e227);
             * BRISK_QPNEFALL=0: rho on the columns, as before */
            if (ne_to_augmented(I, &k_lazy)) {
                if (verbose) qp_printf("     the normal equations lost the dual residual (%.1e -> %.1e): the step undone, the augmented system from here on\n", edu_prev, edu);
            } else {
                I->nerho = 1;
                if (verbose) qp_printf("     the normal equations lost the dual residual (%.1e -> %.1e): the step undone, the columns regularized from here on\n", edu_prev, edu);
            }
            it--; continue;
        }
        /* (BRISK_QPREFINE=3) a residual that grows under the cheap solves: the full refinement from here on (STADAT1: the
         * scaled dual residual 3.4e-3 -> 3.5e-2 -> 0.3 -> 930 in steps below the breakdown's thousandfold) */
        { static int rm3 = -1; if (rm3 < 0) { const char *e_ = qp_getenv("BRISK_QPREFINE"); rm3 = !e_ || atoi(e_) == 3; }
          /* (15 November 2026, the QP developer; BRISK_QPFULLCHK=0: the switch whatever the solves' accuracy, as before)
           * Not when the last factorization's first solve left, in the dual and the primal equations, a residual at most
           * a millionth of the refinement's targets (chk_fareq; for the switch after a stalled error, whose measure
           * includes the gap, in the gap's term as well: chk_far): the targets are a tenth of the residuals, so even solves a thousand times worse than
           * the one checked would add a ten-thousandth of a residual that has more than doubled. The growth then has
           * another cause (the regularization's term rho dx in the dual equations, the step's second-order terms), and
           * refining every solve as far as the refinement goes cannot remove it. LISWET1 (QP): the switch at iteration
           * 21 on a dual residual of 2.0e-7 -> 4.5e-7 with the solve's residual at 7e-15 against a target of 2e-6; from
           * there on each solve ran its refinement to stagnation, 183 of the 363 solves and two thirds of the products
           * with the system matrix. Between a thousandth and a millionth the switch stays: LASSO_200 (QP), the rows'
           * part at 4e-4 of its target, needs it (dual residual 3.3e-5 -> 1.6e-3; without the switch the normal
           * equations lose the dual residual two iterations later). The same condition on the switch after a stalled
           * error, below. */
          static int fck_ = -1; if (fck_ < 0) { const char *e_ = qp_getenv("BRISK_QPFULLCHK"); fck_ = !(e_ && atoi(e_) == 0); }
          if (rm3 && !I->prox && !I->stall_last && !(fck_ && I->chk_fareq) && !I->fullref && it > 0 && (edu > 2 * fmax(edu_allow, 1e-14) || epr > 2 * fmax(epr_allow, 1e-14)) && fmax(edu, epr) > tol) {     /* (not with the proximal terms: a residual grows by its term by design) */
              I->fullref = 1; if (verbose > 1) qp_printf("     the full refinement from here on (a residual grew: dual %.1e -> %.1e, primal %.1e -> %.1e; allowed %.1e %.1e)\n", edu_prev, edu, I->epr_prev, epr, edu_allow, epr_allow); }
          I->epr_prev = epr; }
        edu_prev = edu;
        mu = I->N > 0 ? complementarity(I) / I->N : 0;
        I->mu_p2 = I->mu_p1; I->mu_p1 = mu; if (it == 0) I->nstall = 0;
        if (it == 0) I->tau_off = 0; else if (mu > I->mu_p2) I->tau_off = 1;
        /* (the stall rule at the predictor, below: the iterations in a row whose step was short and did not lower the
         * complementarity; the rule's own steps in a row that went nowhere) */
        if (it == 0) I->stall_bad = I->stall_off = 0;
        if (it >= 1 && I->mu_p2 > 0 && alpha < 0.5 && mu > I->mu_p2) I->nstall++; else I->nstall = 0;
        if (I->stall_last) { if (alpha < 0.005) { if (++I->stall_bad >= 3) I->stall_off = 1; } else I->stall_bad = 0; }
        if (verbose > 1) qp_printf("%4d %+15.8e %+15.8e %8.1e %8.1e %8.1e %8.1e %6.3f\n", it, pobj / R->cs, dobj / R->cs, epr, edu, egp, mu, alpha);
        brisk_itab_row(it, pobj / R->cs, dobj / R->cs, epr, edu, egp, mu, alpha);   /* (3 November 2026: the default log's table, main.c) */
        /* the stop on the errors of the problem as given (the reported ones), every iteration (O(nnz)): the scaled
         * problem's own measures stay above the tolerance at optimal points (YAO, LISWET1: 1e-11 and below) and fall below
         * it at points that are not (HS268: the gap 3e-6) */
        /* (28 November 2026) at the start point the errors on the problem as given cannot stop the solve when one of the
         * method's own measures is far from any tolerance (above 10^-2 and 10^6 times the tolerance; the two kinds of
         * measure differ by two to three orders at most, YAO, LISWET1, HS268 above): their pass over A and the extraction
         * are left out at iteration 0 then (a warm re-solve of an MPC QP: one evaluation of three, 0.16 of 1.7 ms). The
         * tests that use them start at iteration 1 (the Farkas test, the stall rules); the certificates' test on large
         * values and the best iterate wait for them as well. BRISK_QPSKIP0=0: computed at iteration 0 too */
        static int sk0e_ = -1; if (sk0e_ < 0) { const char *e_ = qp_getenv("BRISK_QPSKIP0"); sk0e_ = e_ ? atoi(e_) : 1; }
        const int sk0_ = sk0e_ && it == 0 && maxit > 0 && fmax(epr, fmax(edu, egp)) > fmax(1e-2, 1e6 * tol);
        double e1 = 1e300, e2 = 1e300, e3 = 1e300;
        if (!sk0_) {
        extract(P, R, I, fixval, Res);
        const double terr0_ = verbose ? now() : 0;
        if (stmp_) fprintf(stderr, "[qp stamp: loop: iteration %d extracted %.6f s]\n", it, now() - tloop0_);
        perr_errors(&PE, P, Res->x, Res->y, Res->z, &e1, &e2, &e3);
        if (stmp_) fprintf(stderr, "[qp stamp: loop: iteration %d errors %.6f s]\n", it, now() - tloop0_);
        if (verbose) terr_ += now() - terr0_;
        if (verbose > 2 || (verbose > 1 && qp_getenv("BRISK_QPERRPRINT"))) qp_printf("     errors of the problem as given: primal %.1e, dual %.1e, gap %.1e\n", e1, e2, e3);
        if (e1 <= tol && e2 <= tol && e3 <= tol) { status = QP_OPTIMAL; fin_e1 = e1; fin_e2 = e2; fin_e3 = e3; fin_have = 1; break; }
        }
        /* (24 October 2026) the iterate's multipliers as a proof of primal infeasibility, at every iteration and any size
         * (qp_farkas_proof: exact where the bounds r needs are finite); BRISK_QPFARKAS=0: only the growth test below */
        { static int fk = -1; if (fk < 0) { const char *e = qp_getenv("BRISK_QPFARKAS"); fk = e ? atoi(e) : 1; }
          /* (14 November 2026, the QP developer; BRISK_QPFARKAS=2: at every iteration, as before) the proof is tried at the first
           * iteration and afterwards only while the primal error is not falling by half an iteration: an infeasible problem's
           * primal error stalls, so its proof is found as before, and a feasible problem that converges does not pay a
           * product with A' for it at each iteration (4 % of a model predictive control QP's solve). Also whenever the
           * largest multiplier has more than doubled since the last iteration: the multipliers of an infeasible problem
           * grow along the certificate before the primal error stalls (QPDEGINF_3000, QP: the proof at iteration 2, as
           * with the test at every iteration; 3 without this) */
          double ymx_ = 0; if (!sk0_) { ymx_ = nrmi(m0, Res->y); const double zz_ = nrmi(n0, Res->z); if (zz_ > ymx_) ymx_ = zz_; }
          const int ygrew_ = ymx_ > 2.0 * ymul_prev; if (!sk0_) ymul_prev = ymx_;
          if (fk && it > 0 && (fk == 2 || it == 1 || ygrew_ || !(epr <= 0.5 * epr_last)) && qp_farkas_proof(P, Res->y, Res->z)) {
              if (verbose > 1) qp_printf("     the multipliers prove the problem infeasible (a Farkas certificate within the bounds)\n");
              status = QP_PRIMAL_INFEASIBLE; break; } }
        /* (22 October 2026) the certificates, once the iterates grow (multipliers or x beyond 1e6 times the data): a
         * Farkas certificate's residual within tol of its value, or an unbounded direction's conditions within tol of
         * its descent */
        if (!sk0_) {   double sy = 0, sx = 0;
            for (int i = 0; i < m0; i++) sy = fmax(sy, fabs(Res->y[i]));
            for (int j = 0; j < n0; j++) { sy = fmax(sy, fabs(Res->z[j])); sx = fmax(sx, fabs(Res->x[j])); }
            if (pscale_ < 0) pscale_ = qp_scale_of(P);      /* (the same at every iteration: computed once a solve) */
            const double big = 1e6 * (1 + pscale_);
            if (sy > big || sx > big) {
                double pv, pr, dv, dr; qp_infeas_measures(P, Res->x, Res->y, Res->z, &pv, &pr, &dv, &dr);
                if (verbose > 2) qp_printf("     certificates: primal infeasibility value %.1e residual %.1e; unboundedness descent %.1e residual %.1e\n", pv, pr, dv, dr);
                /* both parts relative: the normalized certificate's residual at most tol, its value at least tol times the
                 * size of the data (the value carries the bounds' size: QPLIB_9002, bounds to 3.4e8, an exploding iterate
                 * gave a value of 4.1e9 with a residual of 1.0, taken for a certificate when measured against the value) */
                const double sd = 1 + pscale_;
                if (sy > big && pr <= tol && pv >= tol * sd) { status = QP_PRIMAL_INFEASIBLE; break; }
                if (sx > big && dr <= tol && dv >= tol * (1 + qp_cost_scale(P))) { status = QP_DUAL_INFEASIBLE; break; }
            }
        }
        /* (BRISK_QPREFINE=3) the cheap solves' progress stalls near the end (UBH1: the gap 4.6e-6 -> 4.4e-6 an iteration
         * at steps of 0.995 with mu at 1e-27): the full refinement from then on. (22 October 2026) A stall says the solves
         * are inaccurate only after a long step, one that should have cut the error at least fourfold (alpha >= 0.75):
         * after a step of 0.3 an error falls by 0.7 with exact solves (LISWET1, QP: the rule fired at iteration 11 and the
         * full refinement took 750 of 1,258 solves). BRISK_QPSTALLA=a: the least step (0: any, as before) */
        static double stalla = -1; if (stalla < 0) { const char *e = qp_getenv("BRISK_QPSTALLA"); stalla = e ? atof(e) : 0.75; }
        { const double e = fmax(e1, fmax(e2, e3));
          /* (23 October 2026) not on the iteration that repeats an undone step: its error is the one before the undone step by
           * construction, and the rule read it as a stall after a long step (TV1D_100000, QP: the normal equations' breakdown
           * at iteration 8 undone, then the full refinement for the rest, 45 refinement steps in 93 solves) */
          static int fck2_ = -1; if (fck2_ < 0) { const char *e_ = qp_getenv("BRISK_QPFULLCHK"); fck2_ = !(e_ && atoi(e_) == 0); }      /* (the solves a millionth of their targets: no full refinement, as above) */
          static int stp_ = -1; if (stp_ < 0) { const char *e_ = qp_getenv("BRISK_QPSTALLP"); stp_ = !(e_ && atoi(e_) == 0); }
          if (I->redo) I->redo = 0;
          /* (BRISK_QPREFMU=1) a stall first withdraws the neighbourhood's looser targets (a tenth of the present residuals
           * from here on), and only a second stall the full refinement: with the residuals held at the neighbourhood's bound
           * the largest error on the problem as given can stall while the solves are accurate (QSCFXM1, QP: the full
           * refinement from iteration 20, 372 solves against 142) */
          /* (28 November 2026, the QP developer; BRISK_QPSTALLP=0: off) the primal error on the problem as given stalled
           * alone, ten times the method's own primal measure, after the reduction dropped dependent equality rows: the error
           * lies where the method's measures do not reach, the
           * rows the reduction dropped as combinations of others, whose residual is the kept rows' times the combination's
           * coefficients; the primal equations' looser target withdrawn (the dual's kept), so that the kept rows' residual
           * falls below what that error needs (withdrawing both cost the development QPTWIN_GRID_40000 135 -> 184 solves at
           * the same 16 iterations)
           * (the held-out QPTWIN_GRID_40000, QP: the primal error 1-4e-5 against the scaled 3e-8 for 190 iterations, while
           * the gap's oscillation kept the largest error above the rule's 1e-3) */
          else if (stp_ && g_qp_ndep > 0 && !I->fullref && !I->prtight && it >= 3 && I->refmu && e1 > tol && e1 < 1e-3 && e1 > 0.5 * I->e1_prev && e1 > 10 * epr && alpha >= stalla) { I->prtight = 1; if (verbose > 1) qp_printf("     the primal equations' refinement target a tenth of the present residual from here on (the primal error on the problem as given %.1e -> %.1e, the scaled %.1e)\n", I->e1_prev, e1, epr); }
          else if (!I->fullref && it >= 3 && e < 1e-3 && e > 0.5 * I->e_prev && alpha >= stalla && I->refmu) { I->refmu = 0; if (verbose > 1) qp_printf("     the refinement's targets a tenth of the present residuals from here on (the largest error %.1e -> %.1e)\n", I->e_prev, e); }
          else if (!I->fullref && !(fck2_ && I->chk_far) && it >= 3 && e < 1e-3 && e > 0.5 * I->e_prev && alpha >= stalla) { I->fullref = 1; if (verbose > 1) qp_printf("     the full refinement from here on (the largest error %.1e -> %.1e)\n", I->e_prev, e); }
          I->e_prev = e; I->e1_prev = e1; }
        if (!sk0_) { const double e = fmax(e1, fmax(e2, e3)); if (e < best) { best = e; memcpy(bx, Res->x, sizeof(double) * n0); memcpy(by, Res->y, sizeof(double) * m0); memcpy(bz, Res->z, sizeof(double) * n0); } }
        if (it == maxit) break;
        if ((opt->timelimit > 0 && now() - t0 > opt->timelimit) || qp_time_up()) { status = QP_TIME; break; }
        /* the scaling matrices */
        for (int j = 0; j < n; j++) I->Dx[j] = (R->hl[j] ? I->zl[j] / I->tl[j] : 0) + (R->hu[j] ? I->zu[j] / I->tu[j] : 0);
        for (int i = 0; i < m; i++) I->Ds[i] = R->eq[i] ? 1 : (R->gl[i] ? I->vl[i] / I->wl[i] : 0) + (R->gu[i] ? I->vu[i] / I->wu[i] : 0);
        /* (22 October 2026, a test: BRISK_QPDMU=1) the equality rows' regularization with mu: delta = max(1e-12, min(1e-8,
         * mu)); with delta fixed at 1e-8 the primal residual of QPLIB_10034 (QP, 40,200 equality rows) stalled at 3.5e-9 and
         * the gap at 1.5e-5 while mu fell to 1e-14 */
        { static int dmu = -1; if (dmu < 0) { const char *e = qp_getenv("BRISK_QPDMU"); dmu = e ? atoi(e) : 0; }
          if (dmu && nretry == 0) I->delta = fmax(1e-12, fmin(1e-8, mu)); }
        /* (22 October 2026, the default; BRISK_QPRMU=0: fixed at 1e-8) both regularizations with mu, rho = delta = max(rmin, min(1e-8, mu))
         * (rmin: BRISK_QPRMIN, 1e-12), as in the primal-dual regularized methods of Friedlander and Orban (2012): a static
         * 1e-8 against scaled entries of order one made the refinement contract by 1.15 a step at the end (UBH1, QP: 444
         * refinement steps in 476 solves), 1e-12 from the start broke the normal equations (QSCRS8: the dual residual 2e-9
         * -> 7.8e-3 at iteration 16) */
        { static int rmu = -1; static double rmin = 1e-12;
          if (rmu < 0) { const char *e = qp_getenv("BRISK_QPRMU"); rmu = e ? atoi(e) : 1; e = qp_getenv("BRISK_QPRMIN"); if (e) rmin = atof(e); }
          if (I->prox) {
              /* PIQP's rules (solver.tpp of PIQP 0.7.0): a centre moves, and its term falls with mu's rate of decrease, when
               * its residual fell by 5 %, meets the tolerance, or the residual with the proximal term is a tenth of the
               * one without; otherwise the term falls more slowly while the proximal term is small */
              if (nretry == 0 && it > 0 && I->pxi) {
                  const double lim = I->px_lim, mur = I->px_mu > 0 ? fmax(0.0, (I->px_mu - mu) / I->px_mu) : 0.0;
                  double dpi = 0, ppi = 0, rdr = 0, rdu = 0, rpr = 0, rpu = 0;
                  for (int j = 0; j < n; j++) { const double d = I->x[j] - I->pxi[j]; dpi = fmax(dpi, fabs(d)); rdr = fmax(rdr, fabs(I->rd[j] + I->rho * d)); rdu = fmax(rdu, fabs(I->rd[j])); }
                  for (int i = 0; i < m; i++) if (R->eq[i]) { const double d = I->plam[i] - I->y[i]; ppi = fmax(ppi, fabs(d)); rpr = fmax(rpr, fabs(I->rp[i] - I->delta * d)); rpu = fmax(rpu, fabs(I->rp[i])); }
                  dpi *= I->rho; ppi *= I->delta;
                  if (I->rdn_prev < 0.95 * I->px_rd || I->px_cd || rdr < 0.1 * rdu) { memcpy(I->pxi, I->x, sizeof(double) * n); I->rho = fmax(lim, (1.0 - mur) * I->rho); I->px_nx = 0; }
                  else { I->px_nx++; if (it < 5 || dpi < 0.9) I->rho = fmax(lim, (1.0 - 0.666 * mur) * I->rho); }
                  if (I->rpn_prev < 0.95 * I->px_rp || I->px_cp || rpr < 0.1 * rpu) { memcpy(I->plam, I->y, sizeof(double) * m); I->delta = fmax(lim, (1.0 - mur) * I->delta); I->px_ny = 0; }
                  else { I->px_ny++; if (it < 5 || ppi < 0.9) I->delta = fmax(lim, (1.0 - 0.666 * mur) * I->delta); }
                  if (((I->px_nx > 7 && I->rho <= lim) || (I->px_ny > 7 && I->delta <= lim)) && dpi < 0.9 && ppi < 0.9 && lim > 1e-13) { I->px_lim = 1e-13; I->px_nx = I->px_ny = 0; }
                  if (verbose > 1) qp_printf("     proximal terms: rho %.1e delta %.1e (rho |x - centre| %.1e, delta |y - centre| %.1e)\n", I->rho, I->delta, dpi, ppi);
              }
              I->px_rd = I->rdn_prev; I->px_rp = I->rpn_prev; I->px_mu = mu;
          }
          else if (rmu && nretry == 0 && it > 0 && I->rmu_hold > 0) I->rmu_hold--;
          else if (rmu && nretry == 0 && it > 0) {
              I->rho = I->delta = fmax(rmin, fmin(1e-8, mu));
              { const char *e = qp_getenv("BRISK_QPREFREG"); if (e && atoi(e)) { I->rho_ref = I->rho; I->delta_ref = I->delta; } } } }
    refactor:
        const double tfi_ = stmp_ ? now() : 0; int fi_ = (I->K || I->lk || I->M || I->pcg || I->stg || I->sne) && ipm_factor(I);
        if (stmp_) fprintf(stderr, "[qp stamp: an iteration's factorization %.6f s]\n", now() - tfi_);
        if (stmp_) fprintf(stderr, "[qp stamp: loop: iteration %d factorized %.6f s]\n", it, now() - tloop0_);
        if (fi_) {
            /* (22 October 2026) a failed factorization of the normal equations: the augmented system from here on, as
             * after their breakdown (BOYD2, QP: the normal equations' factorization failed at mu 1e-17, the solve ended
             * with NUMERICAL DIFFICULTIES at a gap of 1.2e-3 while the augmented system was at hand) */
            if ((I->M || I->sne) && ne_to_augmented(I, &k_lazy)) {
                if (verbose) qp_printf("     the normal equations' factorization failed at iteration %d: the augmented system from here on\n", it);
                goto refactor;
            }
            I->rho *= 100; I->delta *= 100;
            if (I->rho > 1e-2 || ipm_factor(I)) { if (verbose) qp_printf("the factorization failed at iteration %d\n", it); status = QP_NUMERICAL; break; }
        }
        /* predictor */
        for (int j = 0; j < n; j++) { I->ctl[j] = R->hl[j] ? -I->tl[j] * I->zl[j] : 0; I->ctu[j] = R->hu[j] ? -I->tu[j] * I->zu[j] : 0; }
        for (int i = 0; i < m; i++) { I->cwl[i] = R->gl[i] ? -I->wl[i] * I->vl[i] : 0; I->cwu[i] = R->gu[i] ? -I->wu[i] * I->vu[i] : 0; }
        direction(I);
        double aaff = I->N > 0 ? fmin(1.0, step_to_boundary(I)) : 1.0;
        /* (29 November 2026, the QP developer; BRISK_QPNEPRED=g, the default 1e4; 0: off) The normal equations' breakdown
         * (below, after the step: the dual residual a thousand times the last, the step undone, the augmented system from
         * there on) foreseen before the step. The normal equations give dy from M and then dx = D (A' dy - r_d): the dual
         * equations are exact and the solve's error e stays in the rows' equations, where the slack multipliers' steps
         * take it times Ds = v / w, which grows without bound on the active rows. That error w = max |Ds_i e_i| enters the
         * rows' dual residual y - v_l + v_u, which after a step alpha is about (1 - alpha) r + alpha w. The predictor's
         * solve and step give the growth (1 - alpha) + alpha w / r; beyond g the augmented system is taken now, without
         * the step that would be undone. g is ten times the breakdown's thousandfold, for the prediction's own error (the
         * step follows the corrector's solve): at 1e3, PRIMAL4 and PRIMALC2 (QPs), 1.0e3 and 2.6e3 foreseen, never break
         * down and paid the augmented system's analysis (1.27 and 1.23 times the time). At 1e4 on the 111 QPs of the ten
         * sets that take the normal equations: LASSO_20, 50, 100 one iteration fewer (0.87-0.92 of the time; 5e5, 1.8e5
         * and 1.1e5 foreseen at iteration 6, where the step then made the dual residual grow from 1.6e-6 to 29 on
         * LASSO_50), STADAT1 14 -> 13 iterations (0.92), LISWET1 53 -> 49 (0.97), nothing else changes; on the owner's
         * 600 QPs and the held-out QPs nothing; on 27 permuted and scaled copies of the families touched, 10 gain an
         * iteration and none loses (bench/qp_r7/nebrk/, NOTES section 40). */
        { static double npg = -1; if (npg < 0) { const char *e_ = qp_getenv("BRISK_QPNEPRED"); npg = e_ ? atof(e_) : 1e4; }
          if (npg > 0 && I->M && !I->sne && !I->nepred_done && it > 0 && !I->nerho) {
              double w_ = 0; for (int i = 0; i < I->m; i++) if (!R->eq[i]) w_ = fmax(w_, I->Ds[i] * fabs(I->res[I->n + i]));
              const double g_ = (1 - aaff) + aaff * w_ / fmax(I->rdn_prev, 1e-300);
              if (g_ > npg) {
                  I->nepred_done = 1;
                  if (ne_to_augmented(I, &k_lazy)) {
                      if (verbose) qp_printf("     the normal equations' solve would make the dual residual grow %.1e-fold: the augmented system from iteration %d\n", g_, it);
                      goto refactor; } } } }
        double sigma = 0;
        if (I->N > 0) {
            const double muaff = compl_after(I, aaff) / I->N;
            sigma = pow(fmax(muaff, 0) / fmax(mu, 1e-300), 3); if (sigma > 1) sigma = 1;
            /* (15 November 2026, the QP developer; BRISK_QPSTALL=0: off; BRISK_QPSTALLK: the iterations waited, 5) A stall
             * next to the boundary. Where the method has driven the complementarity down ahead of the residuals, the steps
             * turn short and the complementarity stops falling: the iterate creeps along the boundary while the
             * complementarity rises by itself, 10 to 15 % an iteration, until, a hundred to ten thousand times higher,
             * full steps return and the method ends in five iterations (LISWET7, QP: steps of 0.001 for 40 iterations,
             * the complementarity from 4.5e-8 to 1.6e-4; the LISWET files, YAO, STADAT1-3). After five iterations in a row
             * whose step was below 0.5 and did not lower the complementarity (nstall), and while a residual is above the
             * tolerance, the centring weight is 1 / a instead of Mehrotra's (at most 1), a the predictor's step, the
             * fraction of the Newton step the boundary allows (a weight of at most 1e3); the second-order term, which
             * presumes the whole predictor step, is left out. With a step near a the complementarity then about doubles at
             * each such iteration. The step taken under the rule is exempt from the switch to the full refinement on a
             * residual that grew (YAO: 151 refinement steps instead of 13 with the switch). The rule is given up for the
             * solve after three of its steps in a row shorter than 0.005 (stall_off): an infeasible problem stalls the same
             * way and is left to diverge to its certificate (QPRET_INF_2000, QP). Why five: after three, two QPs whose
             * short steps end by themselves a few iterations later reached feasibility early and then paid for it in
             * refinement (Q25FV47: 210 -> 427 solves at the same 30 iterations; QCAPRI: 40 -> 46 iterations); after eight
             * the stalled QPs gain less (LISWET1: 672 solves without the rule, 335 after three, 363 after five, 411 after
             * eight). Tried and dropped: a weight above 1 whenever the predictor's step is short (seven QPs lost their
             * status); weights of 10, 100, ... until the step reaches 0.5 (the centring direction is as blocked as the
             * predictor: the step shrinks in proportion to the weight). */
            static int stl_ = -1, stk_ = 5; if (stl_ < 0) { const char *e_ = qp_getenv("BRISK_QPSTALLK"); if (e_) stk_ = atoi(e_); e_ = qp_getenv("BRISK_QPSTALL"); stl_ = !(e_ && atoi(e_) == 0); }
            double so = 1.0;      /* (the weight of the second-order term) */
            I->stall_last = 0;
            if (stl_ && it > 0 && I->nstall >= stk_ && !I->stall_off && aaff < 0.5 && fmax(epr, edu) > tol) {
                sigma = fmin(1.0 / fmax(aaff, 1e-12), 1e3); so = 0.0; I->stall_last = 1;
                if (verbose > 1) qp_printf("     %d short steps without a fall of the complementarity, the predictor's step is %.3g: centring weight %.3g\n", I->nstall, aaff, sigma);
            }
            /* (29 November 2026, the QP developer; BRISK_QPRFNEXT=0: off) the corrector's solves (and the centrality
             * correctors' after it) held to targets for the iterate they aim at: the inexact interior-point methods bound
             * the error of a Newton solve by a fraction of the target sigma mu, not of the present mu (Bellavia 1998,
             * JOTA 96). After a step near 1 the next residual is the solve's own error, and targets taken from the
             * present gap let it stand far above the next gap: QPLIB_10038 (QP), under a start in the problem's own
             * units, a gap of 1.8e-6 -> 3.3e-10 in one full step and the primal residual left at 1.1e-10 (6.9e-8 on
             * the problem as given), the next directions not finite. (Tried with it and dropped: the targets' floor in
             * the units of the errors on the problem as given, by their ratio to the method's measures, 630 there: no
             * effect) */
            I->rf_pr_it = I->rf_pr; I->rf_du_it = I->rf_du;
            if (rfnx_ == 1 && sigma < 1) {
                I->rf_pr = fmax(I->rf_fl_pr, sigma * I->rf_pr); I->rf_du = fmax(I->rf_fl_du, sigma * I->rf_du);
                I->rf_gap = fmax(I->rf_fl_gap, sigma * I->rf_gap);
            }
            /* corrector: sigma mu - t z - dt_aff dz_aff */
            const double sm = sigma * mu;
            for (int j = 0; j < n; j++) {
                if (R->hl[j]) I->ctl[j] = sm - I->tl[j] * I->zl[j] - so * I->dtl[j] * I->dzl[j];
                if (R->hu[j]) I->ctu[j] = sm - I->tu[j] * I->zu[j] - so * I->dtu[j] * I->dzu[j];
            }
            for (int i = 0; i < m; i++) {
                if (R->gl[i]) I->cwl[i] = sm - I->wl[i] * I->vl[i] - so * I->dwl[i] * I->dvl[i];
                if (R->gu[i]) I->cwu[i] = sm - I->wu[i] * I->vu[i] - so * I->dwu[i] * I->dvu[i];
            }
            direction(I);
        }
        double amax = I->N > 0 ? step_to_boundary(I) : 1e300;
        /* Gondzio's multiple centrality correctors (Gondzio 1996; Colombo and Gondzio 2008): at the trial step
         * a~ = min(1, 1.5 a + 0.1) the products t z outside [0.1 sigma mu, 10 sigma mu] are pulled back into it by a
         * correction of the complementarity right-hand sides (the residuals' part unchanged: one more solve with the
         * same factor), kept while it lengthens the step by 1% at least. Against steps blocked by a few pairs far from
         * the centre (YAO: 107 iterations at steps near 0.1) */
        {
            /* (the number by the cost of a factorization against a solve, the LP method's rule: 0-3 at flop ratios
             * 10/30/50; QPLIB_10038: a factorization 1.1 s, a solve 0.12 s, and the solves 2.5 times the factorizations) */
            const int kmax = I->kcorr;
            const double sm = sigma * mu, bl = 0.1 * sm, bu = 10 * sm;
            if (I->corr_pay == 2 && qp_getenv("BRISK_QPCORRDBG")) { double plo, phi; compl_spread(I, &plo, &phi); fprintf(stderr, "[it %d: products / mu in [%.1e, %.1e], step before correctors %.3f, gain share %.2f]\n", it, plo / mu, phi / mu, amax, I->cgam); }
            for (int k = 0; k < kmax && I->N > 0 && amax < 1.0 / 0.995; k++) {
                const double at = fmin(1.0, 1.5 * fmin(amax, 1.0) + 0.1);
                /* (BRISK_QPCORR=-4: the test is made only where a corrector's solve is more than a tenth of the iteration
                 * without it. Below that the most it can save is that tenth, and what its absence can cost is a whole
                 * iteration at the end: CONT-300, QP, a factorization worth 12 solves, 9 -> 10 iterations and 12 % more
                 * time with the test, for nothing gained on its like, CONT-200 and CVXQP3_L.) */
                if (I->corr_pay && !(I->corr_pay == 2 && I->fsratio + 2 + k >= 10.0)) {
                    const double a0 = fmin(1.0, 0.995 * amax), a1 = 0.995 * at;
                    if (!(a1 > a0) || !(a0 < 1.0)) break;
                    /* (the expected step, or the best case. The share assumed is at least 1 - a: the shorter the step,
                     * the more a corrector is given the benefit of the doubt, because a short step is where the iterate
                     * has left the centre and the correctors' work pays over the iterations that follow, not in this
                     * step's length. QGFRDXPN, QP, badly scaled: steps of 0.00 to 0.08 for a dozen iterations, the
                     * measured share 0.05; with the measured share alone no corrector, 42 iterations instead of 30, two
                     * directions that were not finite and a second solve.) */
                    const double ae = I->corr_pay == 2 ? a0 + fmax(I->cgam, 1.0 - a0) * (a1 - a0) : a1;
                    if (!(ae > a0) || !((I->fsratio + 3 + k) * log1p(-a0) / log1p(-ae) < I->fsratio + 2 + k)) break;
                }
                dir_swap(I);       /* (the direction kept in I->kd: dx 0, dtl 1, dtu 2, dzl 3, dzu 4, ctl 5, ctu 6; dy 7, ds 8, dwl 9, dwu 10, dvl 11, dvu 12, cwl 13, cwu 14) */
#define GCORR(T, DT, Z, DZ, C0, C) { const double q = (T + at * DT) * (Z + at * DZ); C = C0 + (q < bl ? bl - q : q > bu ? fmax(bu - q, -bu) : 0); }
                for (int j = 0; j < n; j++) {
                    if (R->hl[j]) GCORR(I->tl[j], I->kd[1][j], I->zl[j], I->kd[3][j], I->kd[5][j], I->ctl[j]);
                    if (R->hu[j]) GCORR(I->tu[j], I->kd[2][j], I->zu[j], I->kd[4][j], I->kd[6][j], I->ctu[j]);
                }
                for (int i = 0; i < m; i++) {
                    if (R->gl[i]) GCORR(I->wl[i], I->kd[9][i], I->vl[i], I->kd[11][i], I->kd[13][i], I->cwl[i]);
                    if (R->gu[i]) GCORR(I->wu[i], I->kd[10][i], I->vu[i], I->kd[12][i], I->kd[14][i], I->cwu[i]);
                }
#undef GCORR
                direction(I);
                const double anew = step_to_boundary(I);
                if (I->corr_pay == 2) {
                    const double a0 = fmin(1.0, 0.995 * amax), a1 = 0.995 * at, an = anew >= 1.01 * amax ? fmin(1.0, 0.995 * anew) : a0;
                    I->cgsum += a1 > a0 ? fmin(fmax((an - a0) / (a1 - a0), 0.0), 1.0) : 0.0; I->cgn++;
                    I->cgam = (I->cgsum + 0.5) / (I->cgn + 1.0);
                }
                if (!(anew >= 1.01 * amax)) { dir_swap(I); break; }
                amax = anew; I->ncorr++;
            }
        }
        if (verbose > 3) {
            int jm = 0; for (int j = 1; j < n; j++) if (fabs(I->rd[j]) > fabs(I->rd[jm])) jm = j;
            int im = 0; for (int i = 1; i < m; i++) if (fabs(I->rs[i]) > fabs(I->rs[im])) im = i;
            if (n) qp_printf("     largest rd[%d] = %.2e (x %.3e, bounds %d%d, tl %.2e zl %.2e tu %.2e zu %.2e, Hdiag %.1e, Dx %.1e); rs[%d] = %.2e\n", jm, I->rd[jm], I->x[jm], R->hl[jm], R->hu[jm],
                          R->hl[jm] ? I->tl[jm] : 0, R->hl[jm] ? I->zl[jm] : 0, R->hu[jm] ? I->tu[jm] : 0, R->hu[jm] ? I->zu[jm] : 0, I->Hdiag[jm], I->Dx[jm], im, m ? I->rs[im] : 0);
        }
        if (verbose > 3 && I->N > 0) {
            double lo = 1e300, hi = 0; int nlo = 0;
            for (int j = 0; j < n; j++) { if (R->hl[j]) { double q = I->tl[j] * I->zl[j] / mu; lo = fmin(lo, q); hi = fmax(hi, q); nlo += q < 1e-2; } if (R->hu[j]) { double q = I->tu[j] * I->zu[j] / mu; lo = fmin(lo, q); hi = fmax(hi, q); nlo += q < 1e-2; } }
            for (int i = 0; i < m; i++) { if (R->gl[i]) { double q = I->wl[i] * I->vl[i] / mu; lo = fmin(lo, q); hi = fmax(hi, q); nlo += q < 1e-2; } if (R->gu[i]) { double q = I->wu[i] * I->vu[i] / mu; lo = fmin(lo, q); hi = fmax(hi, q); nlo += q < 1e-2; } }
            qp_printf("     products / mu: min %.1e max %.1e, %d below 1e-2; aaff %.3f sigma %.2e; steps tl %.2e zl %.2e tu %.2e zu %.2e wl %.2e vl %.2e wu %.2e vu %.2e\n", lo, hi, nlo, aaff, sigma,
                   maxstep(I->tl, I->dtl, R->hl, n), maxstep(I->zl, I->dzl, R->hl, n), maxstep(I->tu, I->dtu, R->hu, n), maxstep(I->zu, I->dzu, R->hu, n),
                   maxstep(I->wl, I->dwl, R->gl, m), maxstep(I->vl, I->dvl, R->gl, m), maxstep(I->wu, I->dwu, R->gu, m), maxstep(I->vu, I->dvu, R->gu, m));
        }
        /* (27 November 2026, the QP developer) the step's fraction to the boundary f, alpha = min(1, f amax):
         * - a cold solve: f = max(0.995, 1 - mu(amax) / mu), mu(amax) the complementarity predicted at the longest step:
         *   beyond 0.995 of the way only as far as the complementarity is predicted to fall, so that the blocking pair keeps
         *   a product at the level of the mean after the step (Mehrotra's step heuristic, Mehrotra 1992, in its form for one
         *   step length; a pair at the mean product keeps (1 - f) mu = mu(amax)); the long steps are ended for the solve once
         *   the complementarity rises. Where the complementarity falls by less than 200 times a step it is the fixed 0.995.
         *   MPC QPs: 5 -> 2-3 iterations cold (bench/qp_r3: thermal and vehicle of 6,448 variables 33.4 -> 19.1 ms, 34.0 ->
         *   20.3 ms); on the ten QP sets no status changes (benchmarker 3, bench/qp_team/bm3/steptau3 with the factor 0.1 in
         *   place of 1, and steptau3g1). With a factor of 0.1 on mu(amax) / mu, ten QPs took more iterations (LASSO_200,
         *   QP: 7 -> 8, the normal equations' loss of the dual residual at iteration 7, 1.73 times the time; the LISWET
         *   QPs one to three more); with 1 none of them. QPSCALE_GRID_40000 (QP): the fixed fraction up to its event at
         *   iteration 13 (ISSUES 897), then the long steps end; 24 iterations as before (without the end, the limit).
         * - a re-solve from the model's last solution (the warm start, which puts every pair at the same product): HPIPM's
         *   rule, amax ((1 - a) 0.99 + a 0.9999999) with a = min(amax, 1), the full step near the solution. On the 72 MPC
         *   streams of 20 re-solves (bench/qp_r3/warm) 716 / 1,619 / 1,512 warm iterations (mild, switching, tracking)
         *   against 1,729 / 2,323 / 2,422 with the fixed fraction and 826 / 1,496 / 1,519 with the cold solve's rule.
         *   HPIPM's rule from a standard start loses the pairs' centring (QPSCALE_GRID_40000: the limit of 200 iterations).
         * BRISK_QPTAU: 0 the fixed fraction always, 1 HPIPM's rule always, 3 the cold solve's rule always; BRISK_QPTAUGM: its
         * factor on mu(amax) / mu (1) */
        {   static int tr = -2; if (tr == -2) { const char *e = qp_getenv("BRISK_QPTAU"); tr = e ? atoi(e) : -1; }
            const int tru = tr >= 0 ? tr : warm_ ? 1 : 3;
            if (tru == 1 && !I->long_bad) { const double a = fmin(amax, 1.0); alpha = fmin(1.0, amax * ((1.0 - a) * 0.99 + a * 0.9999999)); }
            else if (tru == 3 && !I->long_bad) {
                double s0 = 0, s1 = 0;
#define PSUM(T, DT, Z, DZ) { s0 += (T) * (Z); s1 += ((T) + amax * (DT)) * ((Z) + amax * (DZ)); }
                for (int j = 0; j < n; j++) { if (R->hl[j]) PSUM(I->tl[j], I->dtl[j], I->zl[j], I->dzl[j]); if (R->hu[j]) PSUM(I->tu[j], I->dtu[j], I->zu[j], I->dzu[j]); }
                for (int i = 0; i < m; i++) { if (R->gl[i]) PSUM(I->wl[i], I->dwl[i], I->vl[i], I->dvl[i]); if (R->gu[i]) PSUM(I->wu[i], I->dwu[i], I->vu[i], I->dvu[i]); }
#undef PSUM
                static double gm = -1; if (gm < 0) { const char *e = qp_getenv("BRISK_QPTAUGM"); gm = e ? atof(e) : 1.0; }
                const double f = !I->tau_off && !I->long_bad && s0 > 0 && s1 >= 0 ? fmax(0.995, fmin(0.9999999, 1.0 - gm * s1 / s0)) : 0.995;
                alpha = fmin(1.0, f * amax);
                if (verbose > 2) qp_printf("     step fraction %.7f (complementarity at the boundary / now %.2e, amax %.6f)\n", f, s0 > 0 ? s1 / s0 : -1, amax);
            }
            else alpha = fmin(1.0, 0.995 * amax); }
        int bad = 0;
        for (int j = 0; j < n && !bad; j++) if (!isfinite(I->dx[j])) bad = 1;
        for (int i = 0; i < m && !bad; i++) if (!isfinite(I->dy[i])) bad = 1;
        /* (27 November 2026) a direction that is not finite after a long step (a fraction above 0.995, either rule): that
         * step undone and taken again at the fixed fraction, and no long step for the rest of the solve. The long step
         * took the complementarity far below what the errors on the problem as given had reached (QPLIB_10038, QP: a step
         * of 0.9999999 took it from 2e-11 to 5e-18 with the primal error at 1.1e-7 against the tolerance 1e-8, the next
         * direction not finite with every regularization, SOLVED TO REDUCED ACCURACY; OPTIMAL in 8 iterations as under the
         * fixed fraction). The state before a long step is kept on every system (below) */
        static int ul_ = -1; if (ul_ < 0) { const char *e = qp_getenv("BRISK_QPUNDOLAST"); ul_ = e ? atoi(e) : 1; }
        /* (28 November 2026) undone at once when the long step overshot: the complementarity far below the primal error
         * on the problem as given (QPLIB_10038: 5.3e-18 against 1.1e-7), where no regularization gives a finite direction;
         * otherwise (DCOPF_1354_pegase, QP: 4.7e-13 against 6.0e-11) the larger regularization first, below */
        if ((bad || !isfinite(alpha)) && I->long_last && it > 0 && (!ul_ || mu < 1e-6 * e1)) {
            state_restore(I); I->long_bad = 1; I->long_last = 0; I->redo = 1;
            if (verbose) qp_printf("     the direction is not finite after a long step: the step undone, the fixed fraction from here on\n");
            it--; continue;
        }
        if (bad || !isfinite(alpha)) {
            /* the factor too inaccurate for the solves: refactored with 100 times the regularization (twice at most).
             * (23 October 2026, the SOCP developer) The inequality rows get it as well: their diagonal 1/Ds + delta_ineq is
             * numerically zero at an active row late in the solve (QPCBOEI2, QP, with a larger dual shift at the start:
             * 4.8e-19 against x diagonals to 9.4e13; 15 pivots of the wrong sign replaced and the solve not finite), and a
             * retry that raised rho and delta alone factored the same matrix three times */
            if ((I->K || I->lk || I->M || I->pcg || I->stg || I->sne) && nretry < 2 && I->rho < 1e-4) {
                if (ul_it != it) { ul_it = it; ul_rho = I->rho; ul_delta = I->delta; ul_dineq = I->delta_ineq; ul_nretry = nretry; }
                I->rho *= 100; I->delta *= 100; nretry++;
                I->delta_ineq = fmax(I->delta_ineq, I->delta);
                if (verbose) qp_printf("the direction is not finite at iteration %d: refactored with the regularization %.0e\n", it, I->rho);
                goto refactor;
            }
            /* (28 November 2026) the long step undone only when the larger regularization does not give a finite
             * direction: the undo gives up the long steps for the rest of the solve, while the larger regularization keeps
             * them (DC optimal power flows, QP, on the augmented system: DCOPF_1354_pegase 24 iterations with the undo
             * first, 18 with the regularization first). The regularization of this iteration is set back for the step
             * taken again at the fixed fraction */
            if (ul_ && I->long_last && it > 0) {
                if (ul_it == it) { I->rho = ul_rho; I->delta = ul_delta; I->delta_ineq = ul_dineq; nretry = ul_nretry; }
                ul_it = -1;
                state_restore(I); I->long_bad = 1; I->long_last = 0; I->redo = 1;
                if (verbose) qp_printf("     the direction is not finite after a long step with every regularization: the step undone, the fixed fraction from here on\n");
                it--; continue;
            }
            if (verbose) qp_printf("the direction is not finite at iteration %d\n", it);
            status = QP_NUMERICAL; break;
        }
        {   static int dr_ = -2; if (dr_ == -2) { const char *e = qp_getenv("BRISK_QPDBGROW"); dr_ = e ? atoi(e) : -1; }   /* (a test: one row as read, its pairs and steps) */
            if (dr_ >= 0 && R->row0) for (int k = 0; k < m; k++) if (R->row0[k] == dr_)
                fprintf(stderr, "[it %d row %d: lower %s slack %.3e mult %.3e dslack %.3e dmult %.3e; upper %s slack %.3e mult %.3e dslack %.3e dmult %.3e; y %.3e dy %.3e; step %.4f of amax %.4f]\n",
                        it, dr_, R->gl[k] ? "on" : "off", R->gl[k] ? I->wl[k] : 0.0, R->gl[k] ? I->vl[k] : 0.0, R->gl[k] ? I->dwl[k] : 0.0, R->gl[k] ? I->dvl[k] : 0.0,
                        R->gu[k] ? "on" : "off", R->gu[k] ? I->wu[k] : 0.0, R->gu[k] ? I->vu[k] : 0.0, R->gu[k] ? I->dwu[k] : 0.0, R->gu[k] ? I->dvu[k] : 0.0, I->y[k], I->dy[k], alpha, amax); }
        I->long_last = alpha > 0.995 * amax * (1 + 1e-12);   /* (beyond the fixed fraction: the step the undo above may take back) */
        const int save_ = ((I->M || I->sne) && !I->nerho) || (undo2_ && I->K) || I->long_last;   /* (a long step's state kept on every system, for its undo) */
        if (save_) state_swap(I);
        {   /* the new iterate from the old: the saved copy after the exchange, the live arrays otherwise (in place) */
            const double *xo = save_ ? I->sx[0] : I->x, *tlo = save_ ? I->sx[1] : I->tl, *tuo = save_ ? I->sx[2] : I->tu, *zlo = save_ ? I->sx[3] : I->zl, *zuo = save_ ? I->sx[4] : I->zu;
            const double *yo = save_ ? I->sx[5] : I->y, *so = save_ ? I->sx[6] : I->s, *wlo = save_ ? I->sx[7] : I->wl, *wuo = save_ ? I->sx[8] : I->wu, *vlo = save_ ? I->sx[9] : I->vl, *vuo = save_ ? I->sx[10] : I->vu;
            for (int j = 0; j < n; j++) {
                I->x[j] = xo[j] + alpha * I->dx[j];
                if (R->hl[j]) { I->tl[j] = fmax(I->x[j] - R->xl[j], (1 - alpha) * tlo[j] * 1e-3); I->zl[j] = zlo[j] + alpha * I->dzl[j]; }
                else if (save_) { I->tl[j] = tlo[j]; I->zl[j] = zlo[j]; }
                if (R->hu[j]) { I->tu[j] = fmax(R->xu[j] - I->x[j], (1 - alpha) * tuo[j] * 1e-3); I->zu[j] = zuo[j] + alpha * I->dzu[j]; }
                else if (save_) { I->tu[j] = tuo[j]; I->zu[j] = zuo[j]; }
            }
            for (int i = 0; i < m; i++) {
                I->y[i] = yo[i] + alpha * I->dy[i];
                if (R->eq[i]) { if (save_) { I->s[i] = so[i]; I->wl[i] = wlo[i]; I->wu[i] = wuo[i]; I->vl[i] = vlo[i]; I->vu[i] = vuo[i]; } continue; }
                I->s[i] = so[i] + alpha * I->ds[i];
                if (R->gl[i]) { I->wl[i] = fmax(I->s[i] - R->rl[i], (1 - alpha) * wlo[i] * 1e-3); I->vl[i] = vlo[i] + alpha * I->dvl[i]; }
                else if (save_) { I->wl[i] = wlo[i]; I->vl[i] = vlo[i]; }
                if (R->gu[i]) { I->wu[i] = fmax(R->ru[i] - I->s[i], (1 - alpha) * wuo[i] * 1e-3); I->vu[i] = vuo[i] + alpha * I->dvu[i]; }
                else if (save_) { I->wu[i] = wuo[i]; I->vu[i] = vuo[i]; }
            }
        }
        (void)sigma;
    }
    brisk_itab_end();
    Res->iter = it;
    if (!fin_have) extract(P, R, I, fixval, Res);
    Res->status = status;
    Res->obj = qp_objective(P, Res->x);
    if (fin_have) { Res->pres = fin_e1; Res->dres = fin_e2; Res->gap = fin_e3; }
    else qp_errors(P, Res->x, Res->y, Res->z, &Res->pres, &Res->dres, &Res->gap);
    /* (1 November 2026, the owner's QP benchmark, audit A13) an end above ten times the tolerance on the problem as given is
     * not OPTIMAL; it is REDUCED only within max(1e-6, 100 tol), the bound of the other ends below, and a failure above it
     * (it had been REDUCED at any error) */
    if (status == QP_OPTIMAL && fmax(Res->pres, fmax(Res->dres, Res->gap)) > 10 * tol) status = Res->status = QP_NUMERICAL;
    /* (28 November 2026) the best iterate replaces the last only where the solve did not end with a certificate: an
     * infeasible end returns the iterate whose multipliers (primal infeasibility) or point (unboundedness, a direction
     * of descent) proved it, not an earlier one with smaller errors (QPUNBN_2000, QP: the start point had been returned) */
    if (status != QP_OPTIMAL && status != QP_PRIMAL_INFEASIBLE && status != QP_DUAL_INFEASIBLE && best < fmax(Res->pres, fmax(Res->dres, Res->gap))) {
        memcpy(Res->x, bx, sizeof(double) * n0); memcpy(Res->y, by, sizeof(double) * m0); memcpy(Res->z, bz, sizeof(double) * n0);
        Res->obj = qp_objective(P, Res->x);
        qp_errors(P, Res->x, Res->y, Res->z, &Res->pres, &Res->dres, &Res->gap);
        if (verbose) qp_printf("  the best point seen returned (largest error %.1e)\n", best);
    }
    if (status != QP_OPTIMAL && fmax(Res->pres, fmax(Res->dres, Res->gap)) <= fmax(1e-6, 100 * tol)) status = Res->status = QP_REDUCED;
    if (verbose && I->M) qp_printf("  the normal equations formed %d times (%.2f s)\n", I->nfact, I->tform);
    /* the persistent model keeps an optimal point for its next solve's start, and the standard start's complementarity
     * when this solve began from the standard start */
    if (g_qp_memo && status == QP_OPTIMAL) {
        QpIpmMemo *Q = g_qp_memo;
        if (Q->wn != n0 || Q->wm != m0 || !Q->wx) {
            free(Q->wx); free(Q->wy); free(Q->wz);
            Q->wx = brisk_try_malloc(sizeof(double) * ((size_t)n0 + 1)); Q->wy = brisk_try_malloc(sizeof(double) * ((size_t)m0 + 1)); Q->wz = brisk_try_malloc(sizeof(double) * ((size_t)n0 + 1));
            Q->wn = n0; Q->wm = m0;
        }
        if (Q->wx && Q->wy && Q->wz) {
            memcpy(Q->wx, Res->x, sizeof(double) * n0); memcpy(Q->wy, Res->y, sizeof(double) * m0); memcpy(Q->wz, Res->z, sizeof(double) * n0);
            if (!warm_) Q->wmu0 = I->mu0;
            Q->wvalid = Q->wmu0 > 0;
        } else Q->wvalid = 0;
    } else if (g_qp_memo) g_qp_memo->wvalid = 0;
    if (qp_getenv("BRISK_QPLEANDBG")) fprintf(stderr, "[lean times: %d factorizations %.6e s, %d solves %.6e s]\n", I->nfact, I->tfact, I->nsolve + I->nref, I->tsolve);
    if (qp_getenv("BRISK_QPLEANDBG") && I->hpc_nsol) fprintf(stderr, "[the conjugate gradients: the products %.3f s, the preconditioner's solves %.3f s]\n", g_hpc_tmul, g_hpc_tpre);
    if (verbose) qp_printf("  %d factorizations (%.2f s), %d solves (%d refinement steps; %.2f s), %d centrality corrections\n", I->nfact, I->tfact, I->nsolve, I->nref, I->tsolve, I->ncorr);
    if (verbose >= 2) qp_printf("  the setup before the first iteration %.3f s, the iteration %.3f s (of it the errors on the problem as given %.3f s)\n", tloop0_ - t0, now() - tloop0_, terr_);
    if (stmp_) fprintf(stderr, "[qp stamp: the iterations and the solution %.4f s]\n", now() - tloop0_);
    if (verbose && I->pcg) qp_printf("  the normal equations' solves: %ld conjugate-gradient iterations in all\n", I->ncg);
    if (verbose && I->hpc_nsol) qp_printf("  the Newton systems' solves by conjugate gradients: %ld, %ld iterations in all\n", I->hpc_nsol, I->hpc_tot + I->hpc_its);
    free(bx); free(by); free(bz);
done:
    if (ptn_old_ >= 0) { schol_set_panel_threads(ptn_old_ > 1 ? ptn_old_ : 0); schol_set_cone_tiles(0); if (b1lev_ >= 2) schol_set_solve_nt(0); if (qp_getenv("BRISK_QPTOPMAX")) schol_set_part_topmax(0.0); }
    if (blas1_) { blas_one_end(); blas1_ = 0; }
    Res->time = now() - t0;
    if (!pe_shared_) perr_free(&PE);
    if (I->sne && !I->sne_memo) qp_stagene_free(I->sne);
    else if (I->sne) qp_stagene_values(I->sne, NULL, NULL);     /* (the kept one's copy of A's values was this solve's) */
    if (I->stg) { qp_stage_free(I->stg); free(I->sd); }
    free(I->se);
    if (I->lk) qp_ldl_free(I->lk);
    if (I->lm && !(g_qp_memo && g_qp_memo->lm == I->lm)) qp_ldl_free(I->lm);
    if (I->K) schol_free(I->K);
    if (I->Kfull) schol_free(I->Kfull);
    free(I->hw); free(I->hfp); free(I->hfi); free(I->hfx); free(I->pxi); free(I->plam);
    if (I->M && !(g_qp_memo && g_qp_memo->M == I->M)) schol_free(I->M);
    if (I->Kspare) schol_free(I->Kspare);
    free(I->dcol); free(I->isd); free(I->offAd); free(I->offDd);
    free(I->offMd); free(I->offMp); free(I->mpst); free(I->dne); for (int k = 0; k < 11; k++) free(I->sx[k]);
    free(I->grp); free(I->grq); free(I->grj);
    if (!(g_qp_memo && g_qp_memo->gmp && g_qp_memo->gmp == I->gmp)) { free(I->gmp); free(I->gmk); free(I->gmo); }
    free(I->gw); free(I->gwt); free(I->Md); free(I->Wd); free(I->dmo); free(I->dmi);
    free(I->tord); free(I->tpar); free(I->tcol); free(I->ecol); free(I->uf); free(I->tL); free(I->tD); free(I->tE); free(I->tw); free(I->cgw);
    for (size_t k = 0; k < sizeof(vecs) / sizeof(vecs[0]); k++) free(*vecs[k]);
    for (size_t k = 0; k < sizeof(vecr) / sizeof(vecr[0]); k++) free(*vecr[k]);
    free(I->rhs); free(I->sol); free(I->res); free(I->work); free(I->tmp); free(I->hx); free(I->p2i); free(I->p2a); for (int k = 0; k < 15; k++) free(I->kd[k]); free(I->gV); free(I->gZ);
    free(I->sgn); free(I->offHd); free(I->offH); free(I->offA); free(I->offR);
    red_free(R); free(fixval);
    /* a solve that began from the last optimal point and did not end optimal is made again from the standard start (the
     * point is given up above, so this happens once); the caller's clock covers both */
    if (warm_ && Res->status != QP_OPTIMAL) {
        if (verbose) qp_printf("  the start from the model's last solution ended %s: solved again from the standard start\n", qp_status_name(Res->status));
        if (g_qp_memo) g_qp_memo->wvalid = 0;
        qp_res_free(Res);
        return qp_solve_ipm_once(P, opt, Res);
    }
    return Res->status;
}
/* (8 December 2026, the C library's audit, ISSUES 978) after an aborted solve (main.c, abort_reset), before the registry frees
 * the solve's blocks (alloc.h): the calling thread's
 * factor kept for the check of dependent rows freed, and the views of a call cleared (as its end leaves them) */
void qp_ipm_abort_reset(void) {
    qp_gram_drop(); g_qp_gram.req = 0;
    g_qp_memo = NULL; g_qp_dead = NULL;
    blas_one_abort();
}
