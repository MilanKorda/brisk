/* mpc.c (9 December 2026, the QP developer; plan items 3 and 4, bench/qp_r10/PLAN.md): linear model predictive control
 * problems given by their stages, solved step after step from a new initial state.
 *
 * The problem, stages k = 0..N-1 with nx[k] states and nu[k] inputs, and the end stage N with nx[N] states:
 *
 *   minimize    sum_{k<N} 1/2 [x_k; u_k]'[Q_k S_k'; S_k R_k][x_k; u_k] + q_k'x_k + r_k'u_k   +   1/2 x_N'Q_N x_N + q_N'x_N
 *               + the soft constraints' costs (below)
 *   subject to  x_{k+1} = A_k x_k + B_k u_k + b_k  (k < N),  x_0 given,
 *               xl_k <= x_k <= xu_k  (k = 1..N),   ul_k <= u_k <= uu_k  (k < N),
 *               gl_k <= C_k x_k + D_k u_k <= gu_k  (k = 0..N; no D_N).
 *
 * Dimensions may differ from stage to stage, as in HPIPM and acados: A_k is nx[k+1] x nx[k], B_k nx[k+1] x nu[k], Q_k
 * nx[k] x nx[k], S_k nu[k] x nx[k], R_k nu[k] x nu[k], C_k ng[k] x nx[k], D_k ng[k] x nu[k]; dense, by columns.
 * A soft constraint (a bound of a state or an input, or a row) has slacks s_l, s_u >= 0 on its two sides, lo - s_l <=
 * a'z <= hi + s_u, and the cost zl s_l + zu s_u + 1/2 (Zl s_l^2 + Zu s_u^2): the stage's weights zl, zu, Zl, Zu are vectors
 * over its constraints in the order (the bounds of x_k, the bounds of u_k, the rows); a side is soft when its weight zl
 * (zu) or Zl (Zu) is positive. With zl, zu above the hard problem's multipliers the solution is the hard problem's
 * whenever that problem is feasible (an exact penalty).
 *
 * The method (item 4): the states eliminated once (condensing), x = Phi x0 + Gam U + c, U the stacked inputs; the
 * condensed QP in U (and the slacks) is a model of the QP solver's active-set method (brisk_qp_create, -qpas), whose
 * active set, factors and work arrays are kept from step to step. A step forms the cost F x0 + f and the rows' bounds
 * w + E x0 in C and re-solves from the previous active set (brisk_qp_update_resolve). The condensing is redone only when a
 * matrix, or the pattern of the bounds (which are finite, which are soft), changes; a change of the vectors (references,
 * bounds, b) recomputes f and w.
 *
 * The C interface:
 *   void *brisk_mpc_create(int N, const int *nx, const int *nu, const int *ng, int nopt, const char *const *opts)
 *        nx: N + 1 entries, nu: N, ng: N + 1 (NULL: no rows). Every matrix and vector starts at zero, every bound infinite,
 *        every constraint hard. Options: -mpcas (the condensed active-set method), -mpcipm (the stage-wise interior-point
 *        method; neither: the automatic choice), -tol, -maxit, -timelimit (seconds a step), -q (silent: the default), -v, -vv;
 *        -mpcgaprel (accepted, the default since 10 December 2026: the stage-wise method stops on the duality gap relative to
 *        1 + |the objective|, the meaning of -tol everywhere in BRISK; the test switch BRISK_MPCGAPREL=0 stops it on the
 *        complementarity's average, HPIPM's test, which left relative gaps up to some hundreds times -tol on plans of many
 *        bounds and a small objective).
 *   int brisk_mpc_set(void *h, const char *field, int k, const double *v)
 *        field A, B, b, Q, S, R, q, r, xl, xu, ul, uu, C, D, gl, gu, zl, zu, Zl, Zu at stage k (k = -1: every stage that
 *        has the field: a time-invariant problem in one call a field; the end stage, which has no inputs, takes the soft weights
 *        of the states and the rows from the other stages' vector; k = -2: every stage that has the field, one value each,
 *        stacked in stage order, a matrix column by column: a trajectory of references or a time-varying model in one call). Returns 0, 1 for an unknown field or stage, 2 for an
 *        entry that is not a number (or an infinite matrix entry).
 *   int brisk_mpc_solve(void *h, const double *x0, double *u0, double *info)
 *        the step from x0: u0 (nu[0]) and info[9] as brisk_qp_resolve_lean's (status 0 optimal, 1 primal infeasible, 2 dual
 *        infeasible, 3 iteration limit, 4 numerical difficulties, 5 reduced accuracy, 6 time limit, whatever the method;
 *        iterations, the objective of the MPC problem, the condensed QP's errors, the time, the method, interrupted).
 *        Returns 0 solved, 1 not, < 0 failure.
 *   int brisk_mpc_get(void *h, const char *field, int k, double *v)
 *        after a solve: "u" (stage k's inputs), "x" (stage k's states, k = 0..N), "sl", "su" (stage k's slacks, over its
 *        constraints in the weights' order; 0 where hard), "lam" (stage k's constraints' multipliers, in that order: positive
 *        at a lower side, negative at an upper one), "pi" (the multipliers of the dynamics x_{k+1} - A_k x_k - B_k u_k = b_k,
 *        k < N); k = -2: every stage that has the field, stacked in stage order.
 *   void brisk_mpc_destroy(void *h)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "brisk.h"
#include "qp.h"
#include "blas_one.h"
#include "mpcipm.h"
#include "alloc.h"      /* (10 December 2026: the try variants for the condensed route's large arrays) */

#if defined(__GNUC__)
#define BRISK_API __attribute__((visibility("default")))
#else
#define BRISK_API
#endif
#include "brisk_mpc.h"      /* (10 December 2026) the public header: its declarations checked against the definitions here */
#ifndef BLAS_PREFIX
#define BLAS_PREFIX
#endif
#define MPC_CAT2(a, b) a##b
#define MPC_CAT(a, b) MPC_CAT2(a, b)
void MPC_CAT(BLAS_PREFIX, dgemm_)(const char *, const char *, const int *, const int *, const int *, const double *, const double *, const int *,
                                  const double *, const int *, const double *, double *, const int *);
#define mpc_dgemm MPC_CAT(BLAS_PREFIX, dgemm_)

int brisk_qp_set_maxit(void *h, int maxit);     /* (capi.c, internal) */
void *brisk_qp_create(int n, int m, const int *Hp, const int *Hi, const double *Hx, const double *c, double c0,
                      const int *Ap, const int *Ai, const double *Ax, const double *rl, const double *ru,
                      const double *xl, const double *xu, int nopt, const char *const *opts);
double qpas_last_work(void);      /* (qpas.c) the active-set method's counted work in its last solve, -1 if none */
int brisk_qp_update_resolve(void *h, const double *c, const double *xl, const double *xu, const double *rl, const double *ru,
                            double *x, double *y, double *z, double *info);
void brisk_qp_destroy(void *h);

static int fin(double v) { return fabs(v) < QP_INF; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

enum { F_A, F_B, F_b, F_Q, F_S, F_R, F_q, F_r, F_xl, F_xu, F_ul, F_uu, F_C, F_D, F_gl, F_gu, F_zl, F_zu, F_Zl, F_Zu, F_NUM };
static const char *const g_fname[F_NUM] = { "A", "B", "b", "Q", "S", "R", "q", "r", "xl", "xu", "ul", "uu", "C", "D", "gl", "gu", "zl", "zu", "Zl", "Zu" };

typedef struct {
    int N, *nx, *nu, *ng;          /* nx, ng: N + 1; nu: N + 1 (nu[N] = 0) */
    double **d[F_NUM];             /* d[f][k]: the stage's field (NULL where the stage has none) */
    double *dmem;                  /* (10 December 2026) the one block that holds every d[f][k] */
    int nopt; char **opts;
    int built, rebuild, vecs, vbnd;      /* rebuild: the condensing is out of date; vecs: f and w are; vbnd: the inputs' bounds changed */
    /* the condensing */
    int *ox, *ou, nX, nU, ns, nv, mr;
    double *Phi, *Gam, *cx;        /* x = Phi x0 + Gam U + cx: nX x nx0, nX x nU, nX (by columns) */
    double *H, *F, *f;             /* the condensed Hessian (nv x nv, full), the cost's x0 part (nU x nx0) and constant (nv) */
    double *G, *E, *wl, *wu;       /* the rows (mr x nv), the bounds' x0 part (mr x nx0) and constants (mr) */
    double *vl, *vu;               /* the variables' bounds (nv) */
    int *rk, *rt, *ri, *rsl, *rsu; /* a row's stage, kind (0 a state's bound, 1 an input's bound, 2 a row), index, slack columns (-1: none) */
    void *qp;                      /* the condensed QP's model */
    double *c, *rl, *ru, *U, *y, *z, *xh, *x0;
    int xdone, solved;
    double info[9];
    unsigned char *pat;            /* scratch: a stage's pattern of the constraints' sides */
    double *vtmp;                  /* scratch: a stage's weights */
    int force, route;              /* force: -1 automatic, 0 the condensed active-set method (-mpcas), 2 the stage-wise interior-point
                                    * method (-mpcipm); route: the one built (0 condensed, 1 the problem in all its variables by the
                                    * general interior-point method, 2 stage-wise) */
    /* the problem in all its variables (route 1): columns u_0, x_1, u_1, ..., x_N, then the slacks; rows: the dynamics, then the
     * soft bounds and the rows, stage by stage */
    int sn, sm, *sox, *sou, *sr0, sm0, snus;      /* sox[k], sou[k]: the first column of x_k (k >= 1), of u_k; sr0: the sm0 rows that x0 enters */
    double *sc, *src, *svl, *svu, *slo, *shi, *srl, *sru, *sE0, *sx, *sy, *sz;
    /* the stage-wise interior-point method (route 2, mpcipm.c): the stages' bounds over their constraints, the solution */
    MpcIpm *ipm; MpcQp oq; double **rlo, **rhi, *rx, *ru2, *rsl2, *rsu2; int *oc;
    /* (9 December 2026) the automatic choice (choose_route): the work of an iteration of each method, the averages of the
     * iterations of the warm solves seen (the active-set method's plus one, the stage-wise method's), the warm solves on
     * the route built, and the route a switch asked for (-1: none) */
    double wit_as, wit_ric, ewa_as, ewa_ric; int nwarm, next;
    double mem_as;           /* (10 December 2026) the condensed route's arrays in bytes (route_work): the route only when they fit */
    double bld_as;           /* (10 December 2026) the condensed route's build, us (route_work: from mem_as) */
    double wlast;            /* (10 December 2026) the condensed route's last step: the active-set method's counted work plus the step's
                              * own products (multiply-adds; -1: not counted), for route_seen */
    /* (9 December 2026) a change of a matrix's values since the last solve (matchg), the solves in a row that followed one
     * (mchg); on the stage-wise route a change of values keeps the method and its warm start (mats: the general method's
     * copy, its fallback, is made again when needed) */
    int matchg, mchg, mats;
    /* (10 December 2026) the solve's multipliers (mpc_duals): the constraints' (dl, over every stage's constraints in the
     * weights' order, offsets dco) and the dynamics' (dpi, offsets dpo); ddone: made for this solve; dsrc: the result they
     * come from (0 the condensed QP, 1 the problem in all its variables, 2 the stage-wise method) */
    double *dl, *dpi; int *dco, *dpo, ddone, dsrc;
    /* (10 December 2026) the condensed route's last solution kept when the automatic choice moves to the stage-wise method:
     * that method's warm start at its first solve (seed_take, seed_give); seed: x, u, lam, sl, su, pi stacked; NULL: none */
    double *seed; const double **seedp;
    int gaprel;              /* (10 December 2026) the stage-wise method stops on the duality gap relative to the objective (the QP
                              * solver's measure, the default), not on the complementarity's average (HPIPM's; BRISK_MPCGAPREL=0) */
    int bad;                 /* (10 December 2026) a solve or a get of the model aborted (an allocation failed): every later call is refused */
    double tol, tlim; int maxit;   /* tlim: -timelimit, the step's limit in seconds (0: none); sc: the cost without x0; src: the step's cost; slo, shi: the rows'
                                    * bounds without x0; srl, sru: the step's; sE0: the x0 coefficients of the rows sr0 (sm0 x nx0) */
} BriskMpc;

/* the size of field f at stage k (rows r, columns c); -1 when the stage has no such field */
static int fsize(const BriskMpc *M, int f, int k, int *r, int *c) {
    const int N = M->N;
    if (k < 0 || k > N) return -1;
    const int nx = M->nx[k], nu = M->nu[k], ng = M->ng[k], nx1 = k < N ? M->nx[k + 1] : 0;
    int rr = 0, cc = 1;
    switch (f) {
    case F_A: if (k == N) return -1; rr = nx1; cc = nx; break;
    case F_B: if (k == N) return -1; rr = nx1; cc = nu; break;
    case F_b: if (k == N) return -1; rr = nx1; break;
    case F_Q: rr = nx; cc = nx; break;
    case F_S: if (k == N) return -1; rr = nu; cc = nx; break;
    case F_R: if (k == N) return -1; rr = nu; cc = nu; break;
    case F_q: case F_xl: case F_xu: rr = nx; break;
    case F_r: case F_ul: case F_uu: if (k == N) return -1; rr = nu; break;
    case F_C: rr = ng; cc = nx; break;
    case F_D: if (k == N) return -1; rr = ng; cc = nu; break;
    case F_gl: case F_gu: rr = ng; break;
    default: rr = nx + nu + ng; break;      /* the soft weights */
    }
    *r = rr; *c = cc; return rr * cc;
}
static int is_bound(int f) { return f == F_xl || f == F_xu || f == F_ul || f == F_uu || f == F_gl || f == F_gu; }
static int is_lower(int f) { return f == F_xl || f == F_ul || f == F_gl; }

BRISK_API void brisk_mpc_destroy(void *hv);

static void *mpc_create_body(int N, const int *nx, const int *nu, const int *ng, int nopt, const char *const *opts);
/* (10 December 2026, the C library's contract, ISSUES 978) the model's calls that allocate (create, solve, get) run under a jump
 * point of their own (brisk_guarded, main.c), as the QP and SOCP models' calls do: an allocation that fails ends the call, not
 * the host process (without the jump point the failed allocation returned a null pointer that the model's code then wrote
 * through). An aborted create returns NULL, its memory freed; a model whose solve or get aborted is marked bad, every later
 * call on it is refused, and its destroy frees the data given at its creation and the handle (the methods' memory is not
 * reclaimed) */
typedef struct { int N; const int *nx, *nu, *ng; int nopt; const char *const *opts; void *hv; const double *x0; double *u0, *info;
                 const char *field; int k; double *v; int rc; } MpcCall;
static int mpc_create_fn(void *a) { MpcCall *c = a; c->hv = mpc_create_body(c->N, c->nx, c->nu, c->ng, c->nopt, c->opts); return 0; }
BRISK_API void *brisk_mpc_create(int N, const int *nx, const int *nu, const int *ng, int nopt, const char *const *opts) { BRISK_API_GUARD();
    MpcCall c = { 0 }; c.N = N; c.nx = nx; c.nu = nu; c.ng = ng; c.nopt = nopt; c.opts = opts; int ab = 0;
    brisk_guarded(mpc_create_fn, &c, &ab, 1);
    return ab ? NULL : c.hv;
}
static void *mpc_create_body(int N, const int *nx, const int *nu, const int *ng, int nopt, const char *const *opts) {
    if (N < 1 || !nx || (N > 0 && !nu) || nopt < 0 || (nopt > 0 && !opts)) return NULL;
    for (int k = 0; k <= N; k++) if (nx[k] < 0 || (k < N && nu[k] < 0) || (ng && ng[k] < 0)) return NULL;
    for (int i = 0; i < nopt; i++) {
        const char *a = opts[i];
        if (!a) return NULL;
        if (!strcmp(a, "-tol") || !strcmp(a, "-maxit") || !strcmp(a, "-timelimit")) { if (i + 1 >= nopt || !opts[i + 1]) return NULL; i++; continue; }
        if (!strcmp(a, "-q") || !strcmp(a, "-v") || !strcmp(a, "-vv") || !strcmp(a, "-mpcas") || !strcmp(a, "-mpcipm") || !strcmp(a, "-mpcgaprel")) continue;
        return NULL;
    }
    BriskMpc *M = calloc(1, sizeof *M);
    if (!M) return NULL;
    M->N = N;
    M->nx = malloc(sizeof(int) * (N + 1)); M->nu = calloc(N + 1, sizeof(int)); M->ng = calloc(N + 1, sizeof(int));
    M->opts = calloc(nopt + 5, sizeof(char *));
    if (!M->nx || !M->nu || !M->ng || !M->opts) { brisk_mpc_destroy(M); return NULL; }
    for (int k = 0; k <= N; k++) { M->nx[k] = nx[k]; M->nu[k] = k < N ? nu[k] : 0; M->ng[k] = ng ? ng[k] : 0; }
    /* the options for the condensed QP's model: the active-set method, silent unless -v */
    int verb = 0; M->opts[M->nopt++] = strdup("-qpas"); M->force = -1; M->next = -1;
    M->gaprel = 1;      /* (10 December 2026) the stop on the relative duality gap, the meaning of -tol (bench/qp_r11/gaprel) */
    for (int i = 0; i < nopt; i++) {
        if (!strcmp(opts[i], "-mpcas")) { M->force = 0; continue; }
        if (!strcmp(opts[i], "-mpcipm")) { M->force = 2; continue; }
        if (!strcmp(opts[i], "-mpcgaprel")) { M->gaprel = 1; continue; }
        if (!strcmp(opts[i], "-v") || !strcmp(opts[i], "-vv")) verb = 1;
        if (!strcmp(opts[i], "-q")) continue;
        M->opts[M->nopt++] = strdup(opts[i]);
    }
    if (!verb) M->opts[M->nopt++] = strdup("-q");
    { const char *e = getenv("BRISK_MPCGAPREL"); if (e) M->gaprel = atoi(e) != 0; }    /* (test switch, 0: the complementarity's average, HPIPM's test) */
    M->tol = 1e-8; M->maxit = 0;
    for (int i = 0; i + 1 < nopt; i++) { if (!strcmp(opts[i], "-tol")) M->tol = atof(opts[i + 1]); else if (!strcmp(opts[i], "-maxit")) M->maxit = atoi(opts[i + 1]); else if (!strcmp(opts[i], "-timelimit")) M->tlim = atof(opts[i + 1]); }
    for (int i = 0; i < M->nopt; i++) if (!M->opts[i]) { brisk_mpc_destroy(M); return NULL; }
    /* (10 December 2026) the stages' fields in one block, each at a multiple of 8 doubles: a field a stage and an allocation
     * each (17 fields, 61 stages: about 1,000) cost 1 ms of the QP model's first solve on the owner's level-4 MPC QPs */
    {   size_t tot = 0;
        for (int f = 0; f < F_NUM; f++) for (int k = 0; k <= N; k++) { int r, c; const int s = fsize(M, f, k, &r, &c); if (s >= 0) tot += ((size_t)s + 8) & ~(size_t)7; }
        M->dmem = calloc(tot + 1, sizeof(double));
        if (!M->dmem) { brisk_mpc_destroy(M); return NULL; }
        size_t o = 0;
        for (int f = 0; f < F_NUM; f++) {
            M->d[f] = calloc(N + 1, sizeof(double *));
            if (!M->d[f]) { brisk_mpc_destroy(M); return NULL; }
            for (int k = 0; k <= N; k++) {
                int r, c; const int s = fsize(M, f, k, &r, &c);
                if (s < 0) continue;
                M->d[f][k] = M->dmem + o; o += ((size_t)s + 8) & ~(size_t)7;
                if (is_bound(f)) for (int i = 0; i < s; i++) M->d[f][k][i] = is_lower(f) ? -INFINITY : INFINITY;
            }
        }
    }
    int ncmax = 1;
    for (int k = 0; k <= N; k++) if (M->nx[k] + M->nu[k] + M->ng[k] > ncmax) ncmax = M->nx[k] + M->nu[k] + M->ng[k];
    if (!(M->pat = malloc((size_t)ncmax)) || !(M->vtmp = malloc(sizeof(double) * (size_t)ncmax))) { brisk_mpc_destroy(M); return NULL; }
    M->dco = malloc(sizeof(int) * (size_t)(N + 2)); M->dpo = malloc(sizeof(int) * (size_t)(N + 2));
    if (!M->dco || !M->dpo) { brisk_mpc_destroy(M); return NULL; }
    M->dco[0] = M->dpo[0] = 0;
    for (int k = 0; k <= N; k++) { M->dco[k + 1] = M->dco[k] + M->nx[k] + M->nu[k] + M->ng[k]; M->dpo[k + 1] = M->dpo[k] + (k < N ? M->nx[k + 1] : 0); }
    if (!(M->dl = calloc((size_t)M->dco[N + 1] + 1, sizeof(double))) || !(M->dpi = calloc((size_t)M->dpo[N + 1] + 1, sizeof(double)))) { brisk_mpc_destroy(M); return NULL; }
    M->rebuild = 1;
    return M;
}

/* the general method's arrays (route 1, and route 2's fallback) */
static void sparse_free(BriskMpc *M) {
    free(M->sox); free(M->sou); free(M->sr0); free(M->sc); free(M->src); free(M->svl); free(M->svu); free(M->slo); free(M->shi); free(M->srl); free(M->sru); free(M->sE0);
    free(M->sx); free(M->sy); free(M->sz);
    M->sox = M->sou = M->sr0 = NULL; M->sc = M->src = M->svl = M->svu = M->slo = M->shi = M->srl = M->sru = M->sE0 = M->sx = M->sy = M->sz = NULL;
}

static void cond_free(BriskMpc *M) {
    if (M->qp) brisk_qp_destroy(M->qp);
    M->qp = NULL;
    free(M->ox); free(M->ou); free(M->Phi); free(M->Gam); free(M->cx); free(M->H); free(M->F); free(M->f);
    free(M->G); free(M->E); free(M->wl); free(M->wu); free(M->vl); free(M->vu);
    free(M->rk); free(M->rt); free(M->ri); free(M->rsl); free(M->rsu);
    free(M->c); free(M->rl); free(M->ru); free(M->U); free(M->y); free(M->z); free(M->xh); free(M->x0);
    M->ox = M->ou = NULL; M->Phi = M->Gam = M->cx = M->H = M->F = M->f = M->G = M->E = M->wl = M->wu = M->vl = M->vu = NULL;
    M->rk = M->rt = M->ri = M->rsl = M->rsu = NULL; M->c = M->rl = M->ru = M->U = M->y = M->z = M->xh = M->x0 = NULL;
    free(M->sox); free(M->sou); free(M->sr0); free(M->sc); free(M->src); free(M->svl); free(M->svu); free(M->slo); free(M->shi); free(M->srl); free(M->sru); free(M->sE0);
    free(M->sx); free(M->sy); free(M->sz);
    mpc_ipm_free(M->ipm); M->ipm = NULL;
    if (M->rlo) for (int k = 0; k <= M->N; k++) { free(M->rlo[k]); free(M->rhi[k]); }
    free(M->rlo); free(M->rhi); free(M->rx); free(M->ru2); free(M->rsl2); free(M->rsu2); free(M->oc);
    M->rlo = M->rhi = NULL; M->rx = M->ru2 = M->rsl2 = M->rsu2 = NULL; M->oc = NULL;
    M->sox = M->sou = M->sr0 = NULL; M->sc = M->src = M->svl = M->svu = M->slo = M->shi = M->srl = M->sru = M->sE0 = M->sx = M->sy = M->sz = NULL;
    M->built = 0;
}

BRISK_API void brisk_mpc_destroy(void *hv) { BRISK_API_GUARD();
    BriskMpc *M = hv;
    if (!M) return;
    if (!M->bad) { cond_free(M); free(M->seed); free(M->seedp); }
    for (int f = 0; f < F_NUM; f++) free(M->d[f]);
    free(M->dmem);
    if (M->opts) for (int i = 0; i < M->nopt; i++) free(M->opts[i]);
    free(M->opts); free(M->nx); free(M->nu); free(M->ng); free(M->pat); free(M->vtmp); free(M->dl); free(M->dpi); free(M->dco); free(M->dpo); free(M);
}

/* constraint i of stage k (the weights' order: the bounds of x_k, of u_k, the rows): its sides and whether each is soft */
static void con_sides(const BriskMpc *M, int k, int i, double *lo, double *hi, int *sl, int *su) {
    const int nx = M->nx[k], nu = M->nu[k];
    if (i < nx) { *lo = M->d[F_xl][k][i]; *hi = M->d[F_xu][k][i]; }
    else if (i < nx + nu) { *lo = M->d[F_ul][k][i - nx]; *hi = M->d[F_uu][k][i - nx]; }
    else { *lo = M->d[F_gl][k][i - nx - nu]; *hi = M->d[F_gu][k][i - nx - nu]; }
    *sl = fin(*lo) && (M->d[F_zl][k][i] > 0 || M->d[F_Zl][k][i] > 0);
    *su = fin(*hi) && (M->d[F_zu][k][i] > 0 || M->d[F_Zu][k][i] > 0);
}

static int mpc_set1(BriskMpc *M, int f, int k, const double *v) {
    const int k0 = k == -1 ? 0 : k, k1 = k == -1 ? M->N : k;
    const int mat = f == F_A || f == F_B || f == F_Q || f == F_S || f == F_R || f == F_C || f == F_D;
    const int soft = f == F_zl || f == F_zu || f == F_Zl || f == F_Zu;
    /* the stages that have the field (k = -1: all of them, each of the same size: one vector for every stage) and the values:
     * no NaN, matrix entries and weights finite, weights not negative */
    {   int s0 = -2, any = 0;
        for (int kk = k0; kk <= k1; kk++) {
            int r, c; const int s2 = fsize(M, f, kk, &r, &c);
            if (s2 < 0) { if (k != -1) return 1; continue; }
            /* (k = -1 and a soft weight: the end stage, which has no inputs, takes the entries of the states and the rows) */
            if (s0 != -2 && s2 != s0 && !(soft && kk == M->N && M->nx[kk] == M->nx[0] && M->ng[kk] == M->ng[0] && s2 == s0 - M->nu[0])) return 1;
            if (s0 != -2) continue;
            s0 = s2; any = 1;
        }
        if (!any) return 1;
        for (int i = 0; i < s0; i++) if (isnan(v[i]) || (!is_bound(f) && !isfinite(v[i])) || (soft && v[i] < 0)) return 2;
    }
    int s0 = -1; { int r, c; for (int kk = k0; kk <= k1 && s0 < 0; kk++) s0 = fsize(M, f, kk, &r, &c); }
    for (int kk = k0; kk <= k1; kk++) {
        int r, c; const int s = fsize(M, f, kk, &r, &c);
        if (s < 0) continue;
        double *d = M->d[f][kk];
        if (s != s0) {        /* (the end stage's soft weights from a vector of the other stages: its inputs' entries left out) */
            const int nx = M->nx[kk], nu0 = M->nu[0];
            for (int i = 0; i < s; i++) M->vtmp[i] = v[i < nx ? i : i + nu0];
            v = M->vtmp;
        }
        if (is_bound(f) || soft) {
            /* a change of the constraints' pattern (a side that becomes finite or infinite, soft or hard) or of the slacks'
             * Hessian (Zl, Zu) changes the condensed QP's structure: the condensing is redone; otherwise only its vectors */
            const int nc = M->nx[kk] + M->nu[kk] + M->ng[kk];
            int changed = 0;
            if (f == F_Zl || f == F_Zu) for (int i = 0; i < s && !changed; i++) changed = d[i] != v[i];
            /* the stage's pattern before and after the copy */
            unsigned char *pat = M->pat;
            for (int i = 0; i < nc; i++) { double lo, hi; int sl, su; con_sides(M, kk, i, &lo, &hi, &sl, &su); pat[i] = (unsigned char)(fin(lo) | 2 * fin(hi) | 4 * sl | 8 * su); }
            memcpy(d, v, sizeof(double) * (size_t)s);
            for (int i = 0; i < nc && !changed; i++) { double lo, hi; int sl, su; con_sides(M, kk, i, &lo, &hi, &sl, &su); changed = pat[i] != (unsigned char)(fin(lo) | 2 * fin(hi) | 4 * sl | 8 * su); }
            if (changed) M->rebuild = 1; else { M->vecs = 1; if (f == F_ul || f == F_uu || f == F_xl || f == F_xu) M->vbnd = 1; }
        } else {
            memcpy(d, v, sizeof(double) * (size_t)s);
            /* (9 December 2026) the stage-wise method reads the matrices at every solve: a change of their values keeps it
             * built (a linearized or time-varying model changes them at every step); the condensed QP is made again */
            if (mat) { M->matchg = 1; M->oq.mver = M->oq.mver + 1 ? M->oq.mver + 1 : 1; if (M->built && M->route == 2 && !M->rebuild) M->mats = 1; else M->rebuild = 1; } else M->vecs = 1;
        }
    }
    return 0;
}

/* k = -2 (9 December 2026): every stage that has the field, one value each, stacked in stage order (a matrix column by
 * column): a trajectory of references or bounds, or a time-varying model, in one call. Every entry is checked first, so a
 * refused call changes nothing. */
BRISK_API int brisk_mpc_set(void *hv, const char *field, int k, const double *v) { BRISK_API_GUARD();
    BriskMpc *M = hv;
    if (!M || M->bad || !field || !v) return 1;
    int f = 0; while (f < F_NUM && strcmp(field, g_fname[f])) f++;
    if (f == F_NUM) return 1;
    if (k != -2) return mpc_set1(M, f, k, v);
    const int soft = f == F_zl || f == F_zu || f == F_Zl || f == F_Zu;
    size_t o = 0; int any = 0;
    for (int kk = 0; kk <= M->N; kk++) {
        int r, c; const int s = fsize(M, f, kk, &r, &c);
        if (s < 0) continue;
        any = 1;
        for (int i = 0; i < s; i++) if (isnan(v[o + i]) || (!is_bound(f) && !isfinite(v[o + i])) || (soft && v[o + i] < 0)) return 2;
        o += (size_t)s;
    }
    if (!any) return 1;
    o = 0;
    for (int kk = 0; kk <= M->N; kk++) {
        int r, c; const int s = fsize(M, f, kk, &r, &c);
        if (s < 0) continue;
        if (s) { const int rc = mpc_set1(M, f, kk, v + o); if (rc) return rc; }
        o += (size_t)s;
    }
    return 0;
}

void qp_as_given_j(const double *J);
static void gemm(char ta, char tb, int m, int n, int k, double al, const double *A, int lda, const double *B, int ldb, double be, double *C, int ldc) {
    if (m <= 0 || n <= 0) return;
    if (k <= 0) { for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) C[i + (size_t)j * ldc] = be == 0 ? 0 : be * C[i + (size_t)j * ldc]; return; }
    mpc_dgemm(&ta, &tb, &m, &n, &k, &al, A, &lda, B, &ldb, &be, C, &ldc);
}

/* (10 December 2026, the QP developer) the initial J of the active-set method (J'HJ = I) for the condensed QP, from the Riccati
 * recursion of the stages instead of the dense Cholesky factorization of H and its triangular inverse (two nU^3 / 3).
 * With x_0 = 0 the cost in the inputs is 1/2 U'HU, and the recursion P_N = Q_N,
 *   Lam_k = R_k + B_k'P_{k+1}B_k = C_k C_k' (Cholesky), K_k = Lam_k^-1 (S_k + B_k'P_{k+1}A_k),
 *   P_k = Q_k + A_k'P_{k+1}A_k - K_k'Lam_k K_k,
 * completes the squares: 1/2 U'HU = 1/2 sum_k v_k'Lam_k v_k with v_k = u_k + K_k x_k, so H = W'W with W = C'M, M the map
 * from U to v (block lower triangular, identity blocks on the diagonal). J = W^-1 = M^-1 C^-T is the response of the inputs
 * to v under the feedback u_k = v_k - K_k x_k: its columns of u_j are C_j^-T in the rows of u_j, -K_k xi_k in the rows of
 * u_k for k > j, with xi_{j+1} = B_j C_j^-T and xi_{k+1} = (A_k - B_k K_k) xi_k, and zero above. The slacks' block of H is
 * diagonal: 1 / sqrt(H_ss). Work: about N^2 / 2 nu nx (nu + nx), the products of the condensing (the vehicle QP of 480
 * inputs: 11 Mflop against 74). The closed-loop transitions keep the entries bounded where the open-loop ones grow.
 * NULL (the dense factorization decides) when a Lam_k or a slack's term is not positive, or the factor's pivots spread over
 * 1e6 (as_factor's test of the dense factor). Called after the slacks' terms are in H */
static double *cond_j(const BriskMpc *M) {
    const int N = M->N, nv = M->nv, nU = M->nU;
    int wx = 1, wu = 1;
    for (int k = 0; k <= N; k++) { if (M->nx[k] > wx) wx = M->nx[k]; if (M->nu[k] > wu) wu = M->nu[k]; }
    size_t *of = malloc(sizeof(size_t) * (size_t)(3 * N + 1)), tot = 0;
    if (!of) return NULL;
    for (int k = 0; k < N; k++) {
        const size_t nx = M->nx[k], nx1 = M->nx[k + 1], nu = M->nu[k];
        of[3 * k] = tot; tot += nu * nx; of[3 * k + 1] = tot; tot += nu * nu; of[3 * k + 2] = tot; tot += nx1 * nx;
    }
    const size_t ww = (size_t)wx * wx;
    double *st = malloc(sizeof(double) * (tot + 3 * ww + (size_t)wu * wu + (size_t)wu * wx + 2 * (size_t)wx * nU + 1));
    double *J = calloc((size_t)nv * nv + 1, sizeof(double));
    if (!st || !J) { free(of); free(st); free(J); return NULL; }
    double *P = st + tot, *P1 = P + ww, *T = P1 + ww, *Lam = T + ww, *Z = Lam + (size_t)wu * wu, *Xi = Z + (size_t)wu * wx, *Xn = Xi + (size_t)wx * nU;
    double dmin = INFINITY, dmax = 0;
    memcpy(P, M->d[F_Q][N], sizeof(double) * (size_t)M->nx[N] * M->nx[N]);
    for (int k = N - 1; k >= 0; k--) {
        const int nx = M->nx[k], nx1 = M->nx[k + 1], nu = M->nu[k];
        const double *A = M->d[F_A][k], *B = M->d[F_B][k];
        double *K = st + of[3 * k], *Ci = st + of[3 * k + 1], *Acl = st + of[3 * k + 2];
        memcpy(Acl, A, sizeof(double) * (size_t)nx1 * nx);
        if (nu > 0) {
            gemm('N', 'N', nx1, nu, nx1, 1.0, P, nx1, B, nx1, 0.0, T, nx1);                                     /* T = P B */
            memcpy(Lam, M->d[F_R][k], sizeof(double) * (size_t)nu * nu);
            gemm('T', 'N', nu, nu, nx1, 1.0, B, nx1, T, nx1, 1.0, Lam, nu);                                     /* R + B'PB */
            memcpy(Z, M->d[F_S][k], sizeof(double) * (size_t)nu * nx);
            gemm('T', 'N', nu, nx, nx1, 1.0, T, nx1, A, nx1, 1.0, Z, nu);                                       /* S + B'PA */
            /* Lam = C C' (lower; the upper triangle read as the lower, the mean of the two) */
            for (int j = 0; j < nu; j++) for (int i = j + 1; i < nu; i++) Lam[i + (size_t)j * nu] = 0.5 * (Lam[i + (size_t)j * nu] + Lam[j + (size_t)i * nu]);
            for (int j = 0; j < nu; j++) {
                double *cj = Lam + (size_t)j * nu;
                for (int p = 0; p < j; p++) { const double f = Lam[j + (size_t)p * nu]; if (f != 0) { const double *cp = Lam + (size_t)p * nu; for (int i = j; i < nu; i++) cj[i] -= f * cp[i]; } }
                if (!(cj[j] > 0)) goto fail;
                const double dd = sqrt(cj[j]); cj[j] = dd; dmin = fmin(dmin, dd); dmax = fmax(dmax, dd);
                for (int i = j + 1; i < nu; i++) cj[i] /= dd;
            }
            /* Z = C^-1 (S + B'PA), K = C^-T Z (columns by substitution), Ci = C^-T */
            for (int c = 0; c < nx; c++) { double *z = Z + (size_t)c * nu;
                for (int i = 0; i < nu; i++) { double a = z[i]; for (int p = 0; p < i; p++) a -= Lam[i + (size_t)p * nu] * z[p]; z[i] = a / Lam[i + (size_t)i * nu]; } }
            memcpy(K, Z, sizeof(double) * (size_t)nu * nx);
            for (int c = 0; c < nx; c++) { double *z = K + (size_t)c * nu;
                for (int i = nu - 1; i >= 0; i--) { double a = z[i]; for (int p = i + 1; p < nu; p++) a -= Lam[p + (size_t)i * nu] * z[p]; z[i] = a / Lam[i + (size_t)i * nu]; } }
            memset(Ci, 0, sizeof(double) * (size_t)nu * nu);
            for (int c = 0; c < nu; c++) { double *z = Ci + (size_t)c * nu; z[c] = 1.0;
                for (int i = c; i >= 0; i--) { double a = z[i]; for (int p = i + 1; p <= c; p++) a -= Lam[p + (size_t)i * nu] * z[p]; z[i] = a / Lam[i + (size_t)i * nu]; } }
            gemm('N', 'N', nx1, nx, nu, -1.0, B, nx1, K, nu, 1.0, Acl, nx1);                                    /* A - B K */
        }
        if (k == 0) break;
        /* P_k = Q_k + A'PA - Z'Z */
        gemm('N', 'N', nx1, nx, nx1, 1.0, P, nx1, A, nx1, 0.0, T, nx1);
        memcpy(P1, M->d[F_Q][k], sizeof(double) * (size_t)nx * nx);
        gemm('T', 'N', nx, nx, nx1, 1.0, A, nx1, T, nx1, 1.0, P1, nx);
        if (nu > 0) gemm('T', 'N', nx, nx, nu, -1.0, Z, nu, Z, nu, 1.0, P1, nx);
        for (int j = 0; j < nx; j++) for (int i = j + 1; i < nx; i++) { const double a = 0.5 * (P1[i + (size_t)j * nx] + P1[j + (size_t)i * nx]); P1[i + (size_t)j * nx] = P1[j + (size_t)i * nx] = a; }
        double *t_ = P; P = P1; P1 = t_;
    }
    /* the columns, stage by stage forward: xi of the earlier inputs' columns (nx_k x u_k's offset) */
    for (int k = 0; k < N; k++) {
        const int nx = M->nx[k], nx1 = M->nx[k + 1], nu = M->nu[k], uk = M->ou[k];
        const double *K = st + of[3 * k], *Ci = st + of[3 * k + 1], *Acl = st + of[3 * k + 2], *B = M->d[F_B][k];
        if (nu > 0) {
            for (int j = 0; j < nu; j++) for (int i = 0; i <= j; i++) J[(uk + i) + (size_t)(uk + j) * nv] = Ci[i + (size_t)j * nu];
            if (uk > 0) gemm('N', 'N', nu, uk, nx, -1.0, K, nu, Xi, nx > 0 ? nx : 1, 0.0, J + uk, nv);
        }
        if (k + 1 < N && nx1 > 0) {
            if (uk > 0) gemm('N', 'N', nx1, uk, nx, 1.0, Acl, nx1, Xi, nx > 0 ? nx : 1, 0.0, Xn, nx1);
            if (nu > 0) gemm('N', 'N', nx1, nu, nu, 1.0, B, nx1, Ci, nu, 0.0, Xn + (size_t)uk * nx1, nx1);
        }
        double *t_ = Xi; Xi = Xn; Xn = t_;
    }
    for (int s = nU; s < nv; s++) {
        const double h = M->H[s + (size_t)s * nv];
        if (!(h > 0)) goto fail;
        const double dd = sqrt(h); dmin = fmin(dmin, dd); dmax = fmax(dmax, dd);
        J[s + (size_t)s * nv] = 1.0 / dd;
    }
    if (!(dmin * dmin >= 1e-12 * dmax * dmax)) goto fail;
    free(of); free(st);
    return J;
fail:
    free(of); free(st); free(J);
    return NULL;
}

/* the states' affine part cx (x0 = 0, U = 0): cx_0 = 0, cx_{k+1} = A_k cx_k + b_k */
static void cond_cx(BriskMpc *M) {
    const int N = M->N, nX = M->nX;
    memset(M->cx, 0, sizeof(double) * (size_t)nX);
    for (int k = 0; k < N; k++) {
        const int nx = M->nx[k], nx1 = M->nx[k + 1]; const double *A = M->d[F_A][k], *b = M->d[F_b][k];
        double *c0 = M->cx + M->ox[k], *c1 = M->cx + M->ox[k + 1];
        for (int i = 0; i < nx1; i++) c1[i] = b[i];
        for (int j = 0; j < nx; j++) { const double v = c0[j]; if (v != 0) for (int i = 0; i < nx1; i++) c1[i] += A[i + (size_t)j * nx1] * v; }
    }
}
/* f (the cost's constant part, U = 0, x0 = 0): sum_k Gam_k'(Q_k cx_k + q_k) + (S_k cx_k + r_k at u_k); the slacks' zl, zu */
static void cond_f(BriskMpc *M) {
    const int N = M->N, nX = M->nX, nU = M->nU;
    memset(M->f, 0, sizeof(double) * (size_t)M->nv);
    double *t = M->xh;            /* (work: nX) */
    for (int k = 0; k <= N; k++) {
        const int nx = M->nx[k], nu = M->nu[k]; const double *Q = M->d[F_Q][k], *q = M->d[F_q][k], *cx = M->cx + M->ox[k];
        double *tk = t + M->ox[k];
        for (int i = 0; i < nx; i++) tk[i] = q[i];
        for (int j = 0; j < nx; j++) { const double v = cx[j]; if (v != 0) for (int i = 0; i < nx; i++) tk[i] += Q[i + (size_t)j * nx] * v; }
        if (nu > 0) {
            const double *S = M->d[F_S][k], *r = M->d[F_r][k]; double *fk = M->f + M->ou[k];
            for (int i = 0; i < nu; i++) fk[i] += r[i];
            for (int j = 0; j < nx; j++) { const double v = cx[j]; if (v != 0) for (int i = 0; i < nu; i++) fk[i] += S[i + (size_t)j * nu] * v; }
        }
    }
    /* f_U += Gam' t */
    gemm('T', 'N', nU, 1, nX, 1.0, M->Gam, nX, t, nX, 1.0, M->f, nU);
    for (int i = 0; i < M->mr; i++) {
        const int k = M->rk[i], j = M->rt[i] == 0 ? M->ri[i] : M->rt[i] == 1 ? M->nx[k] + M->ri[i] : M->nx[k] + M->nu[k] + M->ri[i];
        if (M->rsl[i] >= 0) M->f[M->rsl[i]] = M->d[F_zl][k][j];
        if (M->rsu[i] >= 0) M->f[M->rsu[i]] = M->d[F_zu][k][j];
    }
}
/* the rows' constants w and the inputs' bounds */
static void cond_w(BriskMpc *M) {
    for (int i = 0; i < M->mr; i++) {
        const int k = M->rk[i], t = M->rt[i], j = M->ri[i];
        const double *cx = M->cx + M->ox[k];
        double lo, hi, off = 0;
        if (t == 0) { lo = M->d[F_xl][k][j]; hi = M->d[F_xu][k][j]; off = cx[j]; }
        else if (t == 1) { lo = M->d[F_ul][k][j]; hi = M->d[F_uu][k][j]; }
        else { lo = M->d[F_gl][k][j]; hi = M->d[F_gu][k][j]; const int ng = M->ng[k], nx = M->nx[k]; const double *C = M->d[F_C][k];
               for (int p = 0; p < nx; p++) off += C[j + (size_t)p * ng] * cx[p]; }
        M->wl[i] = fin(lo) ? lo - off : -INFINITY; M->wu[i] = fin(hi) ? hi - off : INFINITY;
    }
    for (int k = 0; k < M->N; k++) for (int j = 0; j < M->nu[k]; j++) {
        double lo, hi; int sl, su; con_sides(M, k, M->nx[k] + j, &lo, &hi, &sl, &su);
        M->vl[M->ou[k] + j] = (sl || su) ? -INFINITY : lo; M->vu[M->ou[k] + j] = (sl || su) ? INFINITY : hi;
    }
    for (int j = M->nU; j < M->nv; j++) { M->vl[j] = 0; M->vu[j] = INFINITY; }
}

/* the condensing: Phi, Gam, cx; the rows; H, F, f, G, E, w; the condensed QP's model */
static int condense(BriskMpc *M) {
    cond_free(M);
    const int N = M->N, nx0 = M->nx[0];
    M->ox = malloc(sizeof(int) * (N + 2)); M->ou = malloc(sizeof(int) * (N + 2));
    if (!M->ox || !M->ou) return 3;
    M->ox[0] = M->ou[0] = 0;
    for (int k = 0; k <= N; k++) { M->ox[k + 1] = M->ox[k] + M->nx[k]; M->ou[k + 1] = M->ou[k] + M->nu[k]; }
    const int nX = M->nX = M->ox[N + 1], nU = M->nU = M->ou[N + 1];
    /* the rows: stage by stage, the states' bounds (k >= 1), the inputs' soft bounds, the rows; a row with no finite side
     * is left out; the slacks of the soft sides after U */
    int mr = 0, ns = 0;
    for (int k = 0; k <= N; k++) {
        const int nc = M->nx[k] + M->nu[k] + M->ng[k];
        for (int i = 0; i < nc; i++) {
            double lo, hi; int sl, su; con_sides(M, k, i, &lo, &hi, &sl, &su);
            if (i < M->nx[k] && k == 0) continue;
            if (!fin(lo) && !fin(hi)) continue;
            if (i >= M->nx[k] && i < M->nx[k] + M->nu[k] && !sl && !su) continue;      /* (a hard input bound: a bound of U) */
            mr++; ns += sl + su;
        }
    }
    M->mr = mr; M->ns = ns; const int nv = M->nv = nU + ns;
    /* (10 December 2026) the large arrays by the try variants when the route was chosen automatically: a failure returns 4 and
     * the stage-wise method is built instead (the choice's memory rule, choose_route, should leave none) */
    if (M->force < 0) {
        M->Phi = brisk_try_calloc((size_t)nX * nx0 + 1, sizeof(double)); M->Gam = M->Phi ? brisk_try_calloc((size_t)nX * nU + 1, sizeof(double)) : NULL;
        M->H = M->Gam ? brisk_try_calloc((size_t)nv * nv + 1, sizeof(double)) : NULL; M->G = M->H ? brisk_try_calloc((size_t)mr * nv + 1, sizeof(double)) : NULL;
        if (!M->G) return 4;
    } else {
        M->Phi = calloc((size_t)nX * nx0 + 1, sizeof(double)); M->Gam = calloc((size_t)nX * nU + 1, sizeof(double));
        M->H = calloc((size_t)nv * nv + 1, sizeof(double)); M->G = calloc((size_t)mr * nv + 1, sizeof(double));
    }
    M->cx = calloc((size_t)nX + 1, sizeof(double)); M->F = calloc((size_t)nU * nx0 + 1, sizeof(double)); M->f = calloc((size_t)nv + 1, sizeof(double));
    M->E = calloc((size_t)mr * nx0 + 1, sizeof(double));
    M->wl = malloc(sizeof(double) * (mr + 1)); M->wu = malloc(sizeof(double) * (mr + 1)); M->vl = malloc(sizeof(double) * (nv + 1)); M->vu = malloc(sizeof(double) * (nv + 1));
    M->rk = malloc(sizeof(int) * (mr + 1)); M->rt = malloc(sizeof(int) * (mr + 1)); M->ri = malloc(sizeof(int) * (mr + 1)); M->rsl = malloc(sizeof(int) * (mr + 1)); M->rsu = malloc(sizeof(int) * (mr + 1));
    M->c = malloc(sizeof(double) * (nv + 1)); M->rl = malloc(sizeof(double) * (mr + 1)); M->ru = malloc(sizeof(double) * (mr + 1));
    M->U = calloc(nv + 1, sizeof(double)); M->y = calloc(mr + 1, sizeof(double)); M->z = calloc(nv + 1, sizeof(double));
    M->xh = calloc((size_t)nX + 1, sizeof(double)); M->x0 = calloc((size_t)nx0 + 1, sizeof(double));
    if (!M->Phi || !M->Gam || !M->cx || !M->H || !M->F || !M->f || !M->G || !M->E || !M->wl || !M->wu || !M->vl || !M->vu || !M->rk || !M->rt
        || !M->ri || !M->rsl || !M->rsu || !M->c || !M->rl || !M->ru || !M->U || !M->y || !M->z || !M->xh || !M->x0) return 3;
    blas_one_begin();
    /* Phi_0 = I, Gam_0 = 0; Phi_{k+1} = A_k Phi_k, Gam_{k+1} = A_k Gam_k + B_k at u_k's columns */
    for (int i = 0; i < nx0; i++) M->Phi[i + (size_t)i * nX] = 1.0;
    for (int k = 0; k < N; k++) {
        const int nx = M->nx[k], nx1 = M->nx[k + 1], nu = M->nu[k], o = M->ox[k], o1 = M->ox[k + 1], uk = M->ou[k];
        gemm('N', 'N', nx1, nx0, nx, 1.0, M->d[F_A][k], nx1, M->Phi + o, nX, 0.0, M->Phi + o1, nX);
        gemm('N', 'N', nx1, uk, nx, 1.0, M->d[F_A][k], nx1, M->Gam + o, nX, 0.0, M->Gam + o1, nX);
        for (int j = 0; j < nu; j++) for (int i = 0; i < nx1; i++) M->Gam[o1 + i + (size_t)(uk + j) * nX] = M->d[F_B][k][i + (size_t)j * nx1];
    }
    cond_cx(M);
    /* H = sum_k Gam_k'Q_k Gam_k + E_k'S_k Gam_k + Gam_k'S_k'E_k + E_k'R_k E_k; F = sum_k Gam_k'Q_k Phi_k + E_k'S_k Phi_k,
     * (10 December 2026) by the backward recursion of the stage costs, in N^2 work: V_N = Q_N, V_k = Q_k + A_k'V_{k+1}A_k is
     * the cost of x_k carried through the later stages, and for i <= k the block of u_i and u_k is (Gam_{k+1}'s block of
     * u_i)' V_{k+1} B_k, since x_l's part from u_i is A_{l-1} ... A_{k+1} times x_{k+1}'s part for l > k; F's block of u_k is
     * (V_{k+1} B_k)' Phi_{k+1} (Andersson, Frasch, Vukov, Diehl, 2013). The cross terms S_k and R_k as before. The sum over
     * the stages of Gam_k'Q_k Gam_k, in N^3 work, took 6.7-11.7 ms of the first solve of the vehicle QP of 480 inputs, the
     * recursion 2.4 ms. */
    {   int wmax = 1; for (int k = 0; k <= N; k++) { if (M->nx[k] > wmax) wmax = M->nx[k]; if (M->nu[k] > wmax) wmax = M->nu[k]; }
        const size_t ww = (size_t)wmax * wmax;
        double *V = malloc(sizeof(double) * (3 * ww + 1)), *V1 = V + ww, *T = V1 + ww;
        if (!V) { blas_one_end(); return 3; }
        memcpy(V, M->d[F_Q][N], sizeof(double) * (size_t)M->nx[N] * M->nx[N]);
        for (int k = N - 1; k >= 0; k--) {
            const int nx = M->nx[k], nx1 = M->nx[k + 1], nu = M->nu[k], o1 = M->ox[k + 1], uk = M->ou[k];
            if (nu > 0 && nx1 > 0) {
                gemm('N', 'N', nx1, nu, nx1, 1.0, V, nx1, M->d[F_B][k], nx1, 0.0, T, nx1);                       /* T = V_{k+1} B_k */
                gemm('T', 'N', uk + nu, nu, nx1, 1.0, M->Gam + o1, nX, T, nx1, 0.0, M->H + (size_t)uk * nv, nv);   /* rows of u_0 .. u_k */
                for (int j = 0; j < nu; j++) for (int i = 0; i < uk; i++) M->H[(uk + j) + (size_t)i * nv] = M->H[i + (size_t)(uk + j) * nv];
                gemm('T', 'N', nu, nx0, nx1, 1.0, T, nx1, M->Phi + o1, nX, 0.0, M->F + uk, nU);
            }
            if (k == 0) break;
            /* V_k = Q_k + A_k'V_{k+1}A_k */
            gemm('N', 'N', nx1, nx, nx1, 1.0, V, nx1, M->d[F_A][k], nx1, 0.0, T, nx1);
            memcpy(V1, M->d[F_Q][k], sizeof(double) * (size_t)nx * nx);
            gemm('T', 'N', nx, nx, nx1, 1.0, M->d[F_A][k], nx1, T, nx1, 1.0, V1, nx);
            double *t_ = V; V = V1; V1 = t_;
        }
        free(V < V1 ? V : V1);
        double *W = malloc(sizeof(double) * ((size_t)wmax * nU + 1));
        if (!W) { blas_one_end(); return 3; }
        for (int k = 0; k < N; k++) {
            const int nx = M->nx[k], nu = M->nu[k], o = M->ox[k], uk = M->ou[k];
            if (nu == 0) continue;
            const double *S = M->d[F_S][k], *R = M->d[F_R][k];
            if (uk > 0 && nx > 0) {      /* S_k Gam_k into the rows of u_k and, transposed, its columns */
                gemm('N', 'N', nu, uk, nx, 1.0, S, nu, M->Gam + o, nX, 0.0, W, nu);
                for (int j = 0; j < uk; j++) for (int i = 0; i < nu; i++) { const double v = W[i + (size_t)j * nu]; M->H[(uk + i) + (size_t)j * nv] += v; M->H[j + (size_t)(uk + i) * nv] += v; }
            }
            if (nx > 0) gemm('N', 'N', nu, nx0, nx, 1.0, S, nu, M->Phi + o, nX, 1.0, M->F + uk, nU);
            for (int j = 0; j < nu; j++) for (int i = 0; i < nu; i++) M->H[(uk + i) + (size_t)(uk + j) * nv] += R[i + (size_t)j * nu];
        }
        free(W);
    }
    /* the rows: G (mr x nv), E (mr x nx0); the slacks' columns and their Hessian */
    {   int r = 0, s = nU;
        for (int k = 0; k <= N; k++) {
            const int nx = M->nx[k], nu = M->nu[k], ng = M->ng[k], nc = nx + nu + ng, o = M->ox[k], uk = M->ou[k];
            for (int i = 0; i < nc; i++) {
                double lo, hi; int sl, su; con_sides(M, k, i, &lo, &hi, &sl, &su);
                if (i < nx && k == 0) continue;
                if (!fin(lo) && !fin(hi)) continue;
                if (i >= nx && i < nx + nu && !sl && !su) continue;
                M->rk[r] = k;
                if (i < nx) {                    /* x_k,i = Phi_k,i x0 + Gam_k,i U + cx */
                    M->rt[r] = 0; M->ri[r] = i;
                    for (int j = 0; j < uk; j++) M->G[r + (size_t)j * mr] = M->Gam[o + i + (size_t)j * nX];
                    for (int j = 0; j < nx0; j++) M->E[r + (size_t)j * mr] = -M->Phi[o + i + (size_t)j * nX];
                } else if (i < nx + nu) {        /* a soft input bound */
                    M->rt[r] = 1; M->ri[r] = i - nx;
                    M->G[r + (size_t)(uk + i - nx) * mr] = 1.0;
                } else {                         /* C_k,i x_k + D_k,i u_k */
                    const int g = i - nx - nu; const double *C = M->d[F_C][k];
                    M->rt[r] = 2; M->ri[r] = g;
                    for (int j = 0; j < uk; j++) { double a = 0; for (int p = 0; p < nx; p++) a += C[g + (size_t)p * ng] * M->Gam[o + p + (size_t)j * nX]; M->G[r + (size_t)j * mr] = a; }
                    if (nu > 0) { const double *D = M->d[F_D][k]; for (int j = 0; j < nu; j++) M->G[r + (size_t)(uk + j) * mr] = D[g + (size_t)j * ng]; }
                    for (int j = 0; j < nx0; j++) { double a = 0; for (int p = 0; p < nx; p++) a += C[g + (size_t)p * ng] * M->Phi[o + p + (size_t)j * nX]; M->E[r + (size_t)j * mr] = -a; }
                }
                M->rsl[r] = M->rsu[r] = -1;
                if (sl) { M->rsl[r] = s; M->G[r + (size_t)s * mr] = 1.0; M->H[s + (size_t)s * nv] = M->d[F_Zl][k][i]; s++; }
                if (su) { M->rsu[r] = s; M->G[r + (size_t)s * mr] = -1.0; M->H[s + (size_t)s * nv] = M->d[F_Zu][k][i]; s++; }
                r++;
            }
        }
    }
    double *Jg = NULL;
    { static int rj = -1; if (rj < 0) { const char *e = getenv("BRISK_MPCRICJ"); rj = !(e && atoi(e) == 0); }
      if (rj) Jg = cond_j(M); }
    blas_one_end();
    /* H symmetric to the last bit (the products above give its two triangles separately) */
    for (int j = 0; j < nv; j++) for (int i = j + 1; i < nv; i++) { const double a = 0.5 * (M->H[i + (size_t)j * nv] + M->H[j + (size_t)i * nv]); M->H[i + (size_t)j * nv] = M->H[j + (size_t)i * nv] = a; }
    cond_f(M); cond_w(M);
    /* the condensed QP's model: H's lower triangle and G by columns, their exact zeros left out */
    {   int *Hp = malloc(sizeof(int) * (nv + 1)), *Ap = malloc(sizeof(int) * (nv + 1));
        size_t nh = 0, na = 0;
        for (int j = 0; j < nv; j++) { for (int i = j; i < nv; i++) nh += M->H[i + (size_t)j * nv] != 0; for (int i = 0; i < mr; i++) na += M->G[i + (size_t)j * mr] != 0; }
        int *Hi = malloc(sizeof(int) * (nh + 1)), *Ai = malloc(sizeof(int) * (na + 1));
        double *Hx = malloc(sizeof(double) * (nh + 1)), *Ax = malloc(sizeof(double) * (na + 1));
        if (!Hp || !Ap || !Hi || !Ai || !Hx || !Ax) { free(Hp); free(Ap); free(Hi); free(Ai); free(Hx); free(Ax); free(Jg); return 3; }
        nh = na = 0; Hp[0] = Ap[0] = 0;
        for (int j = 0; j < nv; j++) {
            for (int i = j; i < nv; i++) { const double v = M->H[i + (size_t)j * nv]; if (v != 0) { Hi[nh] = i; Hx[nh++] = v; } }
            for (int i = 0; i < mr; i++) { const double v = M->G[i + (size_t)j * mr]; if (v != 0) { Ai[na] = i; Ax[na++] = v; } }
            Hp[j + 1] = (int)nh; Ap[j + 1] = (int)na;
        }
        for (int j = 0; j < nv; j++) M->c[j] = M->f[j];
        for (int i = 0; i < mr; i++) { M->rl[i] = M->wl[i]; M->ru[i] = M->wu[i]; }
        qp_as_given_j(Jg);
        M->qp = brisk_qp_create(nv, mr, Hp, Hi, Hx, M->c, 0.0, Ap, Ai, Ax, M->rl, M->ru, M->vl, M->vu, M->nopt, (const char *const *)M->opts);
        qp_as_given_j(NULL);
        free(Jg); Jg = NULL;
        if (getenv("BRISK_MPCSIZE")) fprintf(stderr, "[mpc condensed: %d variables (%d inputs, %d slacks), %d rows, %zu entries in the rows, %zu in H]\n", nv, nU, ns, mr, na, nh);
        free(Hp); free(Ap); free(Hi); free(Ai); free(Hx); free(Ax);
        if (!M->qp) return 4;
    }
    M->built = 1; M->rebuild = 0; M->vecs = 0; M->vbnd = 0; M->route = 0;
    return 0;
}

/* the problem in all its variables (route 1, the interior-point method): x_0 is data, so the dynamics of stage 0 and the rows
 * of stage 0 take it in their bounds and u_0's cost takes S_0 x0. A hard bound of a state or an input is a bound of its
 * column; a soft one a row with its slacks, as in the condensed QP. The model is the QP solver's interior-point method,
 * whose stage path factors the system level by level (qpstage.c: the block elimination behind the Riccati recursion) */
typedef struct { int r, c; double v; } Trip;
static int trip_cmp(const void *a, const void *b) { const Trip *x = a, *y = b; return x->c != y->c ? (x->c < y->c ? -1 : 1) : (x->r < y->r ? -1 : x->r > y->r); }
static int to_csc(int n, Trip *t, size_t nt, int **pp, int **pi, double **px) {
    qsort(t, nt, sizeof *t, trip_cmp);
    int *p = calloc((size_t)n + 1, sizeof(int)), *ix = malloc(sizeof(int) * (nt + 1)); double *x = malloc(sizeof(double) * (nt + 1));
    if (!p || !ix || !x) { free(p); free(ix); free(x); return 3; }
    for (size_t q = 0; q < nt; q++) { p[t[q].c + 1]++; ix[q] = t[q].r; x[q] = t[q].v; }
    for (int j = 0; j < n; j++) p[j + 1] += p[j];
    *pp = p; *pi = ix; *px = x; return 0;
}
/* the values of route 1 from the stages' data: the cost sc, the rows' bounds slo, shi, the columns' bounds svl, svu, and (th, ta
 * not NULL) the Hessian's lower triangle and the rows as triplets, the x0 coefficients sE0 and the slacks' map */
static void sparse_fill(BriskMpc *M, Trip *th, size_t *nh, Trip *ta, size_t *na) {
    const int N = M->N, nx0 = M->nx[0], n = M->sn, m0 = M->sm0, nus = M->snus;
    for (int j = 0; j < n; j++) { M->svl[j] = -INFINITY; M->svu[j] = INFINITY; M->sc[j] = 0; }
#define PUT(T, cnt, R, C, V) do { if (T) T[(*cnt)++] = (Trip){ (R), (C), (V) }; } while (0)
    /* the cost: Q_k (k >= 1), R_k, S_k (k >= 1; S_0 x0 is the step's), q_k, r_k; the lower triangle */
    for (int k = 0; k <= N; k++) {
        const int nx = M->nx[k], nu = M->nu[k], cx = M->sox[k], cu = M->sou[k];
        const double *Q = M->d[F_Q][k], *q = M->d[F_q][k];
        if (k > 0) for (int j = 0; j < nx; j++) {
            M->sc[cx + j] = q[j];
            if (th) for (int i = j; i < nx; i++) { const double v = 0.5 * (Q[i + (size_t)j * nx] + Q[j + (size_t)i * nx]); if (v != 0) PUT(th, nh, cx + i, cx + j, v); }
        }
        if (k < N) {
            const double *R = M->d[F_R][k], *S = M->d[F_S][k], *r = M->d[F_r][k];
            for (int j = 0; j < nu; j++) {
                M->sc[cu + j] = r[j];
                if (th) for (int i = j; i < nu; i++) { const double v = 0.5 * (R[i + (size_t)j * nu] + R[j + (size_t)i * nu]); if (v != 0) PUT(th, nh, cu + i, cu + j, v); }
            }
            if (th && k > 0) for (int j = 0; j < nx; j++) for (int i = 0; i < nu; i++) { const double v = S[i + (size_t)j * nu]; if (v != 0) { if (cu > cx) PUT(th, nh, cu + i, cx + j, v); else PUT(th, nh, cx + j, cu + i, v); } }
        }
    }
    /* the dynamics: x_{k+1} - A_k x_k - B_k u_k = b_k (+ A_0 x0 at k = 0) */
    int row = 0, s = nus, r0 = 0;
    for (int k = 0; k < N; k++) {
        const int nx = M->nx[k], nx1 = M->nx[k + 1], nu = M->nu[k];
        const double *A = M->d[F_A][k], *B = M->d[F_B][k], *b = M->d[F_b][k];
        for (int i = 0; i < nx1; i++, row++) {
            if (ta) {
                PUT(ta, na, row, M->sox[k + 1] + i, 1.0);
                if (k > 0) for (int j = 0; j < nx; j++) { const double v = A[i + (size_t)j * nx1]; if (v != 0) PUT(ta, na, row, M->sox[k] + j, -v); }
                for (int j = 0; j < nu; j++) { const double v = B[i + (size_t)j * nx1]; if (v != 0) PUT(ta, na, row, M->sou[k] + j, -v); }
                M->rk[row] = -1; M->rsl[row] = M->rsu[row] = -1;
                if (k == 0) { M->sr0[r0] = row; for (int j = 0; j < nx0; j++) M->sE0[r0 + (size_t)j * m0] = A[i + (size_t)j * nx1]; }
            }
            if (k == 0) r0++;
            M->slo[row] = M->shi[row] = b[i];
        }
    }
    /* the bounds and the rows, stage by stage */
    for (int k = 0; k <= N; k++) {
        const int nx = M->nx[k], nu = M->nu[k], ng = M->ng[k];
        for (int i = 0; i < nx + nu + ng; i++) {
            double lo, hi; int sl, su; con_sides(M, k, i, &lo, &hi, &sl, &su);
            if (i < nx && k == 0) continue;
            const int col = i < nx ? M->sox[k] + i : i < nx + nu ? M->sou[k] + i - nx : -1;
            if (col >= 0 && !sl && !su) { M->svl[col] = lo; M->svu[col] = hi; continue; }
            if (!fin(lo) && !fin(hi)) continue;
            if (ta) {
                if (col >= 0) PUT(ta, na, row, col, 1.0);
                else {
                    const int g = i - nx - nu; const double *C = M->d[F_C][k];
                    if (k > 0) for (int j = 0; j < nx; j++) { const double v = C[g + (size_t)j * ng]; if (v != 0) PUT(ta, na, row, M->sox[k] + j, v); }
                    if (k < N) { const double *D = M->d[F_D][k]; for (int j = 0; j < nu; j++) { const double v = D[g + (size_t)j * ng]; if (v != 0) PUT(ta, na, row, M->sou[k] + j, v); } }
                    if (k == 0) { M->sr0[r0] = row; for (int j = 0; j < nx0; j++) M->sE0[r0 + (size_t)j * m0] = -C[g + (size_t)j * ng]; }
                }
                M->rk[row] = k; M->ri[row] = i; M->rsl[row] = sl ? s : -1; M->rsu[row] = su ? s + sl : -1;
                if (sl) { PUT(ta, na, row, s, 1.0); if (M->d[F_Zl][k][i] != 0) PUT(th, nh, s, s, M->d[F_Zl][k][i]); }
                if (su) { PUT(ta, na, row, s + sl, -1.0); if (M->d[F_Zu][k][i] != 0) PUT(th, nh, s + sl, s + sl, M->d[F_Zu][k][i]); }
            }
            if (col < 0 && k == 0) r0++;
            if (sl) { M->sc[s] = M->d[F_zl][k][i]; M->svl[s] = 0; s++; }
            if (su) { M->sc[s] = M->d[F_zu][k][i]; M->svl[s] = 0; s++; }
            M->slo[row] = fin(lo) ? lo : -INFINITY; M->shi[row] = fin(hi) ? hi : INFINITY;
            row++;
        }
    }
#undef PUT
}
static int sparse_build(BriskMpc *M, int keep) {      /* keep: route 2's state kept (the general method as its fallback) */
    if (!keep) cond_free(M);
    const int N = M->N, nx0 = M->nx[0];
    M->sox = malloc(sizeof(int) * (N + 2)); M->sou = malloc(sizeof(int) * (N + 2));
    if (!M->sox || !M->sou) return 3;
    int n = 0;
    for (int k = 0; k <= N; k++) { M->sox[k] = k == 0 ? -1 : n; if (k > 0) n += M->nx[k]; M->sou[k] = n; if (k < N) n += M->nu[k]; }
    const int nus = n;
    int m = 0, ns = 0, m0 = M->nx[1];
    for (int k = 0; k < N; k++) m += M->nx[k + 1];
    for (int k = 0; k <= N; k++) for (int i = 0; i < M->nx[k] + M->nu[k] + M->ng[k]; i++) {
        double lo, hi; int sl, su; con_sides(M, k, i, &lo, &hi, &sl, &su);
        if (i < M->nx[k] && k == 0) continue;
        if (i < M->nx[k] + M->nu[k] && !sl && !su) continue;
        if (!fin(lo) && !fin(hi)) continue;
        m++; ns += sl + su; if (k == 0 && i >= M->nx[0] + M->nu[0]) m0++;
    }
    n += ns; M->sn = n; M->sm = m; M->sm0 = m0; M->snus = nus;
    size_t nh = ns, na = ns;
    for (int k = 0; k <= N; k++) { const int nx = M->nx[k], nu = M->nu[k], ng = M->ng[k]; nh += (size_t)(nx + nu) * (nx + nu); na += (size_t)ng * (nx + nu) + (size_t)(k < N ? M->nx[k + 1] : 0) * (nx + nu + 1) + (size_t)(nx + nu); }
    Trip *th = malloc(sizeof(Trip) * (nh + 1)), *ta = malloc(sizeof(Trip) * (na + 1));
    M->sc = malloc(sizeof(double) * (n + 1)); M->src = malloc(sizeof(double) * (n + 1)); M->svl = malloc(sizeof(double) * (n + 1)); M->svu = malloc(sizeof(double) * (n + 1));
    M->slo = malloc(sizeof(double) * (m + 1)); M->shi = malloc(sizeof(double) * (m + 1)); M->srl = malloc(sizeof(double) * (m + 1)); M->sru = malloc(sizeof(double) * (m + 1));
    M->sE0 = calloc((size_t)m0 * nx0 + 1, sizeof(double)); M->sr0 = malloc(sizeof(int) * (m0 + 1));
    M->sx = calloc(n + 1, sizeof(double)); M->sy = calloc(m + 1, sizeof(double)); M->sz = calloc(n + 1, sizeof(double));
    if (!M->x0) M->x0 = calloc(nx0 + 1, sizeof(double));
    M->rk = malloc(sizeof(int) * (m + 1)); M->ri = malloc(sizeof(int) * (m + 1)); M->rsl = malloc(sizeof(int) * (m + 1)); M->rsu = malloc(sizeof(int) * (m + 1));
    int rc = 3;
    if (!th || !ta || !M->sc || !M->src || !M->svl || !M->svu || !M->slo || !M->shi || !M->srl || !M->sru || !M->sE0 || !M->sr0 || !M->sx || !M->sy || !M->sz || !M->x0
        || !M->rk || !M->ri || !M->rsl || !M->rsu) goto out;
    nh = na = 0;
    sparse_fill(M, th, &nh, ta, &na);
    {   int *Hp = NULL, *Hi = NULL, *Ap = NULL, *Ai = NULL; double *Hx = NULL, *Ax = NULL;
        if (to_csc(n, th, nh, &Hp, &Hi, &Hx) || to_csc(n, ta, na, &Ap, &Ai, &Ax)) { free(Hp); free(Hi); free(Hx); goto out; }
        for (int i = 0; i < m; i++) { M->srl[i] = M->slo[i]; M->sru[i] = M->shi[i]; }
        /* the options: the interior-point method in place of the active-set method (a copy of the list on the stack: the
         * model's own list is not touched during a solve) */
        const char *o_[M->nopt + 1]; o_[0] = "-qpipm"; for (int i = 1; i < M->nopt; i++) o_[i] = M->opts[i];
        M->qp = brisk_qp_create(n, m, Hp, Hi, Hx, M->sc, 0.0, Ap, Ai, Ax, M->srl, M->sru, M->svl, M->svu, M->nopt, o_);
        free(Hp); free(Hi); free(Hx); free(Ap); free(Ai); free(Ax);
        rc = M->qp ? 0 : 4;
    }
out:
    free(th); free(ta);
    if (!rc && !keep) { M->built = 1; M->rebuild = 0; M->vecs = 0; M->vbnd = 0; M->route = 1; }
    return rc;
}

/* route 2: the stage-wise interior-point method (mpcipm.c) on the stages as given; the bounds gathered by stage */
static void ripm_bounds(BriskMpc *M) {
    for (int k = 0; k <= M->N; k++) for (int i = 0; i < M->nx[k] + M->nu[k] + M->ng[k]; i++) {
        double lo, hi; int sl, su; con_sides(M, k, i, &lo, &hi, &sl, &su);
        M->rlo[k][i] = fin(lo) ? lo : -INFINITY; M->rhi[k][i] = fin(hi) ? hi : INFINITY;
    }
}
static int ripm_build(BriskMpc *M) {
    cond_free(M);
    const int N = M->N;
    M->rlo = calloc(N + 1, sizeof(double *)); M->rhi = calloc(N + 1, sizeof(double *)); M->oc = malloc(sizeof(int) * (N + 2));
    M->ox = malloc(sizeof(int) * (N + 2)); M->ou = malloc(sizeof(int) * (N + 2));
    if (!M->rlo || !M->rhi || !M->oc || !M->ox || !M->ou) return 3;
    M->oc[0] = M->ox[0] = M->ou[0] = 0;
    for (int k = 0; k <= N; k++) {
        const int nc = M->nx[k] + M->nu[k] + M->ng[k];
        M->oc[k + 1] = M->oc[k] + nc; M->ox[k + 1] = M->ox[k] + M->nx[k]; M->ou[k + 1] = M->ou[k] + M->nu[k];
        M->rlo[k] = malloc(sizeof(double) * (nc + 1)); M->rhi[k] = malloc(sizeof(double) * (nc + 1));
        if (!M->rlo[k] || !M->rhi[k]) return 3;
    }
    M->nX = M->ox[N + 1]; M->nU = M->ou[N + 1];
    M->rx = malloc(sizeof(double) * (M->nX + 1)); M->ru2 = malloc(sizeof(double) * (M->nU + 1));
    M->rsl2 = malloc(sizeof(double) * (M->oc[N + 1] + 1)); M->rsu2 = malloc(sizeof(double) * (M->oc[N + 1] + 1)); M->x0 = calloc(M->nx[0] + 1, sizeof(double));
    if (!M->rx || !M->ru2 || !M->rsl2 || !M->rsu2 || !M->x0) return 3;
    ripm_bounds(M);
    MpcQp *q = &M->oq;
    q->N = N; q->nx = M->nx; q->nu = M->nu; q->ng = M->ng;
    q->A = M->d[F_A]; q->B = M->d[F_B]; q->b = M->d[F_b]; q->Q = M->d[F_Q]; q->S = M->d[F_S]; q->R = M->d[F_R]; q->q = M->d[F_q]; q->r = M->d[F_r];
    q->C = M->d[F_C]; q->D = M->d[F_D]; q->lo = M->rlo; q->hi = M->rhi; q->zl = M->d[F_zl]; q->zu = M->d[F_zu]; q->Zl = M->d[F_Zl]; q->Zu = M->d[F_Zu];
    if (!q->mver) q->mver = 1;
    M->ipm = mpc_ipm_new(q);
    mpc_ipm_gap_relative(M->ipm, M->gaprel);
    if (!M->ipm) return 4;
    M->built = 1; M->rebuild = 0; M->vecs = 0; M->vbnd = 0; M->route = 2;
    return 0;
}

/* the route: the condensed QP by the active-set method (0), or the problem in all its variables by the stage-wise
 * interior-point method (2), chosen by the work of a warm solve (9 December 2026, plan item 6). The work of each method,
 * in microseconds of the machine it was measured on (only the ratio matters):
 *   the active-set method on the condensed QP of nv variables whose rows have nG entries: (its iterations + 1) times
 *   0.108e-3 (8 nv^2 + 2 nG) (the rotations and products of its factors, the search for a violated row);
 *   the stage-wise method: (its iterations + 2) times the sum over the stages of 0.519 + 3.34e-3 nz^2 + 4.0e-6 F, nz =
 *   nx + nu the stage's variables, F = nx'^2 nz + nz^2 nx' + nz^3 / 3 (nx' the next stage's states) the products and the
 *   factorization of the square-root Riccati recursion (a stage's fixed work, its vectors, its blocks; the two extra
 *   iterations: the solve's set-up and its last residuals).
 * Fitted on 16 warm MPC streams (QPs: 12 mass-spring chains of 2-16 masses, horizons 10-200, hard and soft bounds; the
 * owner's vehicle, spring, thermal and integrator families): the stage-wise method within 16 % of its measured time, the
 * active-set method within 53 % (its work per iteration grows with the active set). The first choice takes 3 iterations
 * of the active-set method and 5 of the stage-wise method (the warm solves of those 16: 1-11 and 2-6); then the warm
 * solves decide (the mean of the first eight, then an average that follows them with weight 1/8: the active-set
 * method's iterations swing from 1 to 24 between the steps of one stream): the active-set method gives way when its
 * solves cost more than 1.25 times the stage-wise method's estimate, the stage-wise method when the active-set method's
 * (seen on it, else estimated) costs less than 1 / 1.25 of its own (a switch costs a build and a cold solve). On the 16
 * streams the method chosen is the faster one but on a near tie (the integrator QP: 1.09 times the faster's time).
 * The choice follows iterations, not the clock: the same input gives the same route, the same bits. */
static void route_work(BriskMpc *M) {
    const int N = M->N;
    double nG = 0, ric = 0, nX = 0, mr = 0; int nU = 0, ns = 0;
    for (int k = 0; k <= N; k++) {
        const int nc = M->nx[k] + M->nu[k] + M->ng[k];
        for (int i = 0; i < nc; i++) {
            double lo, hi; int sl, su; con_sides(M, k, i, &lo, &hi, &sl, &su);
            if (i < M->nx[k] && k == 0) continue;
            if (!fin(lo) && !fin(hi)) continue;
            if (i >= M->nx[k] && i < M->nx[k] + M->nu[k] && !sl && !su) continue;
            nG += (i < M->nx[k] ? nU : i < M->nx[k] + M->nu[k] ? 1 : nU + M->nu[k]) + sl + su; ns += sl + su; mr++;
        }
        nU += k < N ? M->nu[k] : 0; nX += M->nx[k];
        const double nz = M->nx[k] + M->nu[k], nn = k < N ? M->nx[k + 1] : 0;
        ric += 0.519 + 3.34e-3 * nz * nz + 4.0e-6 * (nn * nn * nz + nz * nz * nn + nz * nz * nz / 3);
    }
    const double nv = nU + ns;
    /* (10 December 2026) an active-set iteration's passes over its dense arrays slow down as they leave the caches: the
     * factor of the steps' fitted cost (as_cost, max(1, MB)^0.141) in the first choice as well. Without it, Q217-0435/0481/0485
     * (QPs, 1,720 inputs, the arrays 0.37 GB: an iteration 3.7 ms estimated, 6 ms measured) took the condensed route: its
     * build 0.52 s, its steps 23-26 ms against the stage-wise method's 20-21 ms (first solve 40 ms) */
    {   const double mb = 8e-6 * (4.0 * nv * nv + nv * mr);
        static int mf_ = -1; if (mf_ < 0) { const char *e = getenv("BRISK_MPCASMEM"); mf_ = !(e && atoi(e) == 0); }
        M->wit_as = 0.108e-3 * (8 * nv * nv + 2 * nG) * (mf_ && mb > 1 ? pow(mb, 0.141) : 1.0); }
    M->wit_ric = ric;
    /* (10 December 2026) the condensed route's dense arrays (condense: Phi and Gam, nX (nx0 + nU); H, nv^2; the rows G and E,
     * mr (nv + nx0); the active-set model's four nv^2 arrays and A' dense, mr nv). A large MPC QP of the owner's benchmark,
     * Q217-L009 (QP: 520 states, 64 inputs, 276 stages, 161,704 variables): Gam alone 20 GB, the step ended out of memory */
    M->mem_as = 8.0 * (nX * (M->nx[0] + nU) + 5.0 * nv * nv + mr * (2.0 * nv + M->nx[0]));
    /* (10 December 2026) the build of the condensed route (the condensing, the active-set model's arrays, its factor and its
     * initial J) runs at about 1.2 ms a megabyte of these arrays: it writes them all once, and its products are of the same
     * order (46 MPC cases of qp_owner_1203 and the 26 November families, levels 4 and 5: 1.0-1.5 ms/MB from 11 MB to 0.37
     * GB, 1.6 at the smallest, 2.0 at 3.6 GB; bench/qp_r11/choice_l4) */
    M->bld_as = 1.2e-3 * M->mem_as;
}

static int choose_route(BriskMpc *M) {
    static int env = -2; if (env == -2) { const char *e = getenv("BRISK_MPCROUTE"); env = e ? atoi(e) : -1; }     /* (a test: 1, the general
                                    interior-point method on the problem in all its variables) */
    if (env >= 0) return env;
    if (M->force >= 0) return M->force;
    M->nwarm = 0;
    /* the matrices changed before each of the last two solves: the condensing would be made at every step, while the
     * stage-wise method reads them as they are and keeps its warm start */
    if (M->mchg >= 2) { M->next = -1; return 2; }
    if (M->next >= 0) { const int r = M->next; M->next = -1; return r; }
    route_work(M); M->ewa_as = M->ewa_ric = 0;
    /* the condensed route only when its dense arrays are within an eighth of the memory the process may use (the rule of the
     * QP solver's active-set attempts, qp_dense_fits): the stage-wise method's memory grows linearly with the stages */
    const int fits = qp_dense_fits_bytes(M->mem_as);
    /* (10 December 2026) the condensed route's build counted against it, recovered over one horizon of steps (N): the
     * route then pays where its steps save the build within N steps. Without it the owner's level-4 MPC families (QPs:
     * 24 states, 8 inputs, 60 stages) took the condensed route, a first solve of 28-36 ms against the stage-wise method's
     * 1.7-2.6 ms, for steps of the same time (0.52-0.57 ms against 0.48-0.64); Q217-0370/0428 (QPs, 44 stages) keep it,
     * their steps 0.36-0.43 ms against 0.78-0.86 recovering its 11-13 ms within 30 steps. (BRISK_MPCBUILD=0: not counted,
     * a test.) */
    static int bc = -1; if (bc < 0) { const char *e = getenv("BRISK_MPCBUILD"); bc = !(e && atoi(e) == 0); }
    const double bn = bc && M->N > 0 ? M->bld_as / M->N : 0;
    const int r = fits && 4 * M->wit_as + bn < 7 * M->wit_ric ? 0 : 2;
    if (getenv("BRISK_MPCCHOICE")) fprintf(stderr, "[mpc choice: an active-set iteration %.3g, a stage-wise iteration %.3g, the condensed arrays %.3g GB%s, their build %.3g us over %d steps: %s]\n", M->wit_as, M->wit_ric, M->mem_as * 1e-9, fits ? "" : " (beyond an eighth of the memory)", M->bld_as, M->N, r ? "stage-wise" : "active set");
    return r;
}

static int get1(BriskMpc *M, const char *field, int k, double *v);
/* (10 December 2026) the condensed route's solution of the last step kept for the stage-wise method's first solve after the
 * switch (mpc_ipm_seed): its states, inputs, the constraints' and the dynamics' multipliers and the soft slacks */
static void seed_free(BriskMpc *M) { free(M->seed); free(M->seedp); M->seed = NULL; M->seedp = NULL; }
static void seed_take(BriskMpc *M) {
    const int N = M->N; size_t nt = 0;
    seed_free(M);
    for (int k = 0; k <= N; k++) nt += (size_t)M->nx[k] + (size_t)M->nu[k] + 3 * (size_t)(M->nx[k] + M->nu[k] + M->ng[k]) + (k < N ? (size_t)M->nx[k + 1] : 0);
    M->seed = malloc(sizeof(double) * (nt + 1)); M->seedp = malloc(sizeof(double *) * 6 * (size_t)(N + 1));
    if (!M->seed || !M->seedp) { seed_free(M); return; }
    static const char *const f[6] = { "x", "u", "lam", "sl", "su", "pi" };
    double *p = M->seed; int bad = 0;
    for (int t = 0; t < 6; t++) for (int k = 0; k <= N; k++) {
        const int len = t == 0 ? M->nx[k] : t == 1 ? M->nu[k] : t < 5 ? M->nx[k] + M->nu[k] + M->ng[k] : (k < N ? M->nx[k + 1] : 0);
        M->seedp[t * (N + 1) + k] = p;
        if (len > 0 && !(t == 1 && k == N) && !(t == 5 && k == N)) bad |= get1(M, f[t], k, p) != 0;
        p += len;
    }
    if (bad) seed_free(M);
}
static void seed_give(BriskMpc *M) {
    if (!M->seed || !M->ipm) { seed_free(M); return; }
    const int N = M->N; const double **q = M->seedp;
    mpc_ipm_seed(M->ipm, &M->oq, q, q + (N + 1), q + 5 * (N + 1), q + 2 * (N + 1), q + 3 * (N + 1), q + 4 * (N + 1));
    seed_free(M);
}
/* after a solve on the route chosen automatically: the iterations seen, and the switch when the other route's warm solve
 * costs clearly less (choose_route's rule) */
/* (10 December 2026) the condensed route's time of a step (us) from its counted work w (the active-set method's multiply-adds,
 * qpas_last_work, and the step's own products): 1.65e-4 us a unit times max(1, MB)^0.141, MB the megabytes of the method's
 * dense arrays (J, R, L, G: nv^2 each; A by rows: nv mr), whose passes slow down as they leave the caches. Fitted on 66
 * configurations (54 mass-spring chains of 2-16 masses, horizons 10-100, hard and soft bounds, diagonal and dense costs;
 * the owner's 12 MPC QPs: Q217-0365/0370/0375/0410/0413/0428, vehicle, spring, thermal, integrator): 64 within a factor 1.5
 * of the measured time, 55 within 1.25; the price per iteration ((iterations + 1) 8 nv^2) had 44 within 1.5 and missed
 * Q217-0375 (QP: 10 active-set iterations a step, each with removals of constraints) by a factor 2 (bench/qp_r10/mpc/wfit). */
static double as_cost(const BriskMpc *M, double w) {
    const double mb = 8e-6 * (4.0 * M->nv * M->nv + (double)M->nv * M->mr);
    return 1.65e-4 * w * pow(mb > 1 ? mb : 1.0, 0.141);
}
/* after a solve on the route chosen automatically: the step's cost seen (us; the condensed route's from its counted work,
 * else its iterations at route_work's price), and the switch when the other route's warm solve costs clearly less
 * (choose_route's rule) */
static void route_seen(BriskMpc *M, double its) {
    static int env = -2; if (env == -2) { const char *e = getenv("BRISK_MPCROUTE"); env = e ? atoi(e) : -1; }
    if (env >= 0 || M->force >= 0 || !(its >= 0)) return;
    const int w = M->nwarm++;                      /* (the first solve on a route is cold) */
    if (w == 0) return;
    static int cw = -1; if (cw < 0) { const char *e = getenv("BRISK_MPCASWORK"); cw = !(e && atoi(e) == 0); }
    const double v = M->route == 0 ? (cw && M->wlast > 0 ? as_cost(M, M->wlast) : M->wit_as * (its + 1)) : M->wit_ric * (its + 2), a = w <= 8 ? 1.0 / w : 0.125;
    double *e = M->route == 0 ? &M->ewa_as : &M->ewa_ric;
    *e = w == 1 ? v : (1 - a) * *e + a * v;
    /* (10 December 2026) a clear excess of the active-set steps (their mean over 1.5 times the stage-wise estimate) moves after
     * 4 warm solves: the steps are priced by their counted work, and the move costs little (the stage-wise method starts
     * from the condensed route's last solution, seed_take). Q217-0375 (QP), the chains of 12 masses (horizon 60) and 16
     * (horizon 30) with hard bounds: 1.8, 2.9 and 1.3 times the stage-wise method's step on the active-set method */
    static int ew = -1; if (ew < 0) { const char *x = getenv("BRISK_MPCEARLY"); ew = !(x && atoi(x) == 0); }
    if (w < 8 && !(ew && w >= 4 && M->route == 0 && M->ewa_as > 1.5 * 7 * M->wit_ric)) return;
    if (M->route == 0 && M->ewa_as > 1.25 * 7 * M->wit_ric) {
        M->next = 2; M->rebuild = 1;
        if (getenv("BRISK_MPCCHOICE")) fprintf(stderr, "[mpc choice: to the stage-wise method after %d solves, %.0f us an active-set solve, %.0f a stage-wise one estimated]\n", M->nwarm, M->ewa_as, 7 * M->wit_ric);
    } else if (M->route == 2 && M->mchg == 0 && M->wit_as > 0 && qp_dense_fits_bytes(M->mem_as) && 1.25 * (M->ewa_as > 0 ? M->ewa_as : 4 * M->wit_as) + (getenv("BRISK_MPCBUILD") && atoi(getenv("BRISK_MPCBUILD")) == 0 ? 0 : M->bld_as / (M->N > 0 ? M->N : 1)) < M->ewa_ric) {
        M->next = 0; M->rebuild = 1;
        if (getenv("BRISK_MPCCHOICE")) fprintf(stderr, "[mpc choice: to the active-set method after %d solves, %.0f us a stage-wise solve, %.0f an active-set one]\n", M->nwarm, M->ewa_ric, M->ewa_as > 0 ? M->ewa_as : 4 * M->wit_as);
    }
}

/* the step by the general QP solver's interior-point method on the problem in all its variables (route 1, and route 2's
 * fallback when its own method does not reach a solution: the general method settles infeasibility) */
static int solve_general(BriskMpc *M, const double *x0, double *u0, double *inf, int allb) {
    int rc; const int nx0 = M->nx[0];
    const int n = M->sn, m = M->sm, m0 = M->sm0, nu0 = M->nu[0];
    /* the step's vectors: u_0's cost r_0 + S_0 x0; the bounds of the rows that x0 enters */
    memcpy(M->src, M->sc, sizeof(double) * (size_t)n);
    {   const double *S = M->d[F_S][0]; double *cu = M->src + M->sou[0];
        for (int j = 0; j < nx0; j++) { const double v = x0[j]; if (v != 0) for (int i = 0; i < nu0; i++) cu[i] += S[i + (size_t)j * nu0] * v; } }
    memcpy(M->srl, M->slo, sizeof(double) * (size_t)m); memcpy(M->sru, M->shi, sizeof(double) * (size_t)m);
    for (int r = 0; r < m0; r++) {
        double e = 0; for (int j = 0; j < nx0; j++) e += M->sE0[r + (size_t)j * m0] * x0[j];
        const int i = M->sr0[r];
        if (fin(M->srl[i])) M->srl[i] += e;
        if (fin(M->sru[i])) M->sru[i] += e;
    }
    rc = brisk_qp_update_resolve(M->qp, M->src, (allb || M->vbnd) ? M->svl : NULL, (allb || M->vbnd) ? M->svu : NULL, M->srl, M->sru, M->sx, M->sy, M->sz, inf);
    /* the objective: plus 1/2 x0'Q_0 x0 + q_0'x0 */
    {   const double *Q = M->d[F_Q][0], *q = M->d[F_q][0]; double kap = 0;
        for (int i = 0; i < nx0; i++) { double a = 0; for (int j = 0; j < nx0; j++) a += Q[i + (size_t)j * nx0] * x0[j]; kap += x0[i] * (0.5 * a + q[i]); }
        inf[2] += kap; }
    if (u0) memcpy(u0, M->sx + M->sou[0], sizeof(double) * (size_t)nu0);
    return rc;
}

static int mpc_solve_body(void *hv, const double *x0, double *u0, double *info);
/* (10 December 2026) the step with the BLAS library on one thread throughout, as the QP solver's calls run (blas_one.h): the
 * condensed route's products outside the condensed QP's own solve (the cost's constant, the multipliers) ran on the library's
 * threads, which then competed with the solve: a step of Q217-0370 (QP, 4 cores) took 16 ms against 0.6 ms on one thread */
static int mpc_solve_fn(void *a) { MpcCall *c = a; c->rc = mpc_solve_body(c->hv, c->x0, c->u0, c->info); return 0; }
BRISK_API int brisk_mpc_solve(void *hv, const double *x0, double *u0, double *info) { BRISK_API_GUARD();
    BriskMpc *M = hv;
    if (!M || M->bad) return -1;
    MpcCall c = { 0 }; c.hv = hv; c.x0 = x0; c.u0 = u0; c.info = info; c.rc = -1; int ab = 0;
    blas_one_begin(); brisk_guarded(mpc_solve_fn, &c, &ab, 0); blas_one_end();
    if (ab) { M->bad = 1; M->solved = 0; return -1; }
    return c.rc;
}
static int mpc_solve_body(void *hv, const double *x0, double *u0, double *info) {
    BriskMpc *M = hv;
    if (!M || !x0) return -1;
    const double t0 = now();
    const int nx0 = M->nx[0];
    for (int i = 0; i < nx0; i++) if (!isfinite(x0[i])) return -1;
    M->mchg = M->matchg ? M->mchg + 1 : 0; M->matchg = 0;
    if (M->mats && !M->rebuild && M->built && M->route == 2) {
        /* new matrix values on the stage-wise route: its fallback's copy dropped (made again when needed), the vectors made */
        if (M->qp) {
            brisk_qp_destroy(M->qp); M->qp = NULL;
            sparse_free(M);
            free(M->rk); free(M->ri); free(M->rsl); free(M->rsu); M->rk = M->ri = M->rsl = M->rsu = NULL;
        }
        M->vecs = 1;
    }
    M->mats = 0;
    if (M->rebuild || !M->built) {
        const double tb_ = now();
        int r = choose_route(M), rc = r == 2 ? ripm_build(M) : r == 1 ? sparse_build(M, 0) : condense(M);
        if (getenv("BRISK_MPCCHOICE")) fprintf(stderr, "[mpc choice: route %d built in %.3f ms]\n", r, 1e3 * (now() - tb_));
        if (rc == 4 && r == 0 && M->force < 0) { cond_free(M); r = 2; rc = ripm_build(M); }   /* (chosen automatically, the condensed arrays or its QP model
                                                                                    * not made: the stage-wise method) */
        if (rc) { cond_free(M); seed_free(M); M->rebuild = 1; return -1; }
        if (r == 2) seed_give(M); else seed_free(M);
    } else if (M->vecs) {
        if (M->route == 0) { cond_cx(M); cond_f(M); cond_w(M); }
        else if (M->route == 2) { ripm_bounds(M); if (M->qp) sparse_fill(M, NULL, NULL, NULL, NULL); }
        else sparse_fill(M, NULL, NULL, NULL, NULL);
        M->vecs = 0;
    }
    memcpy(M->x0, x0, sizeof(double) * (size_t)nx0);
    double inf[9], fb_its = 0;
    int rc = -1;
    if (M->route == 0) {
        const int nU = M->nU, mr = M->mr, nX = M->nX;
        /* the step's vectors: c = F x0 + f, the rows' bounds w + E x0 (the plain loops: a few dozen entries a column) */
        memcpy(M->c, M->f, sizeof(double) * (size_t)M->nv);
        for (int j = 0; j < nx0; j++) { const double v = x0[j]; if (v != 0) { const double *Fj = M->F + (size_t)j * nU; for (int i = 0; i < nU; i++) M->c[i] += Fj[i] * v; } }
        for (int i = 0; i < mr; i++) M->rl[i] = 0;
        for (int j = 0; j < nx0; j++) { const double v = x0[j]; if (v != 0) { const double *Ej = M->E + (size_t)j * mr; for (int i = 0; i < mr; i++) M->rl[i] += Ej[i] * v; } }
        for (int i = 0; i < mr; i++) { const double e = M->rl[i]; M->rl[i] = fin(M->wl[i]) ? M->wl[i] + e : -INFINITY; M->ru[i] = fin(M->wu[i]) ? M->wu[i] + e : INFINITY; }
        /* (10 December 2026) the route chosen automatically: the step's active-set iterations bounded by twice the stage-wise
         * method's estimated solve (20 of its iterations for a cold solve, 7 for a warm one, at wit_ric each, over wit_as an
         * active-set iteration; the user's -maxit when lower). A step that reaches the bound is solved by the stage-wise
         * method, and the model stays there. Q217-0481 (QP, a microgrid, 1,720 inputs): the targets move every step and an
         * active-set step took 49-250 iterations of 6 ms (the first solve 1.9 s and the first step 1.2 s, both stopped by
         * the limit of 250 the user had set), the stage-wise method's estimate 19 ms */
        int bud_ = 0;
        {   static int ab_ = -1; if (ab_ < 0) { const char *e = getenv("BRISK_MPCASBUDGET"); ab_ = !(e && atoi(e) == 0); }
            const char *re_ = getenv("BRISK_MPCROUTE");
            if (ab_ && M->force < 0 && !re_ && M->wit_as > 0 && M->wit_ric > 0) {
                const double b = ceil(2.0 * (M->nwarm == 0 ? 20.0 : 7.0) * M->wit_ric / M->wit_as);
                bud_ = b > 1e9 ? 1000000000 : b < 10 ? 10 : (int)b;
                brisk_qp_set_maxit(M->qp, M->maxit > 0 && M->maxit < bud_ ? M->maxit : bud_);
            }
        }
        (void)qpas_last_work();
        rc = brisk_qp_update_resolve(M->qp, M->c, M->vbnd ? M->vl : NULL, M->vbnd ? M->vu : NULL, M->rl, M->ru, M->U, M->y, M->z, inf);
        if (bud_ && rc >= 0 && inf[0] == 3) {
            const double its0 = inf[1], wa = its0 * M->wit_as;
            if (getenv("BRISK_MPCCHOICE")) fprintf(stderr, "[mpc choice: an active-set step stopped at %.0f iterations: this step and the next ones by the stage-wise method]\n", its0);
            if (ripm_build(M)) { cond_free(M); seed_free(M); M->rebuild = 1; return -1; }
            seed_free(M);
            memcpy(M->x0, x0, sizeof(double) * (size_t)nx0);
            M->nwarm = 0; M->ewa_ric = 0; M->ewa_as = wa;     /* (the attempt's cost: no move back unless the stage-wise steps cost more) */
            fb_its = its0;
        }
        if (M->route == 0) {
        {   const double w_ = qpas_last_work(); double sx_ = 0; for (int k = 0; k <= M->N; k++) sx_ += (double)M->nx[k] * M->nx[k];
            M->wlast = w_ >= 0 ? w_ + (double)(nU + mr + nX) * nx0 + sx_ + 2.0 * (M->nv + mr) : -1; }
        /* the objective of the MPC problem: the condensed QP's plus the part of x0 alone, sum_k 1/2 xh_k'Q_k xh_k + q_k'xh_k
         * with xh = Phi x0 + cx */
        double kap = 0;
        for (int k = 0; k <= M->N; k++) {
            const int nx = M->nx[k], o = M->ox[k]; const double *Q = M->d[F_Q][k], *q = M->d[F_q][k];
            double *xk = M->xh + o;
            for (int i = 0; i < nx; i++) { double a = M->cx[o + i]; for (int j = 0; j < nx0; j++) a += M->Phi[o + i + (size_t)j * nX] * x0[j]; xk[i] = a; }
            for (int i = 0; i < nx; i++) { double a = 0; for (int j = 0; j < nx; j++) a += Q[i + (size_t)j * nx] * xk[j]; kap += xk[i] * (0.5 * a + q[i]); }
        }
        inf[2] += kap;
        if (u0) memcpy(u0, M->U, sizeof(double) * (size_t)M->nu[0]);
        }
    }
    if (M->route == 2) {
        rc = mpc_ipm_solve(M->ipm, &M->oq, x0, M->tol, M->maxit, M->tlim, getenv("BRISK_MPCWARM") ? atoi(getenv("BRISK_MPCWARM")) : 2, M->rx, M->ru2, M->rsl2, M->rsu2, inf);
        if (rc && inf[0] != 6 && (M->qp || !sparse_build(M, 1))) {      /* (a step stopped by the time limit returns the point reached) */
            /* no solution reached (an infeasible step, a breakdown): the step by the general method, whose result says
             * which (the info's method: 1, the general interior-point method) */
            const double its = inf[1];
            rc = solve_general(M, x0, NULL, inf, 1);
            inf[1] += its;
            const int N = M->N;
            for (int k = 0; k <= N; k++) {
                memcpy(M->rx + M->ox[k], k == 0 ? x0 : M->sx + M->sox[k], sizeof(double) * (size_t)M->nx[k]);
                if (k < N) memcpy(M->ru2 + M->ou[k], M->sx + M->sou[k], sizeof(double) * (size_t)M->nu[k]);
            }
            memset(M->rsl2, 0, sizeof(double) * (size_t)M->oc[N + 1]); memset(M->rsu2, 0, sizeof(double) * (size_t)M->oc[N + 1]);
            for (int i = 0; i < M->sm; i++) if (M->rk[i] >= 0) {
                if (M->rsl[i] >= 0) M->rsl2[M->oc[M->rk[i]] + M->ri[i]] = M->sx[M->rsl[i]];
                if (M->rsu[i] >= 0) M->rsu2[M->oc[M->rk[i]] + M->ri[i]] = M->sx[M->rsu[i]];
            }
        }
        if (u0) memcpy(u0, M->ru2, sizeof(double) * (size_t)M->nu[0]);
        M->dsrc = inf[7] == 5 ? 2 : 1;      /* (the stage-wise method 5; its fallback, the general method on all the variables, 2) */
        inf[1] += fb_its;                   /* (the stopped active-set attempt's iterations counted) */
    } else if (M->route == 1) rc = solve_general(M, x0, u0, inf, 0);
    if (M->route == 0) M->dsrc = 0; else if (M->route == 1) M->dsrc = 1;
    M->vbnd = 0;
    M->xdone = 0; M->solved = rc >= 0; M->ddone = 0;
    if (rc >= 0 && inf[0] == 0) { route_seen(M, inf[1]); if (M->route == 0 && M->next == 2 && !getenv("BRISK_MPCNOSEED")) seed_take(M); }
    inf[6] = now() - t0;
    memcpy(M->info, inf, sizeof inf);
    if (info) memcpy(info, inf, sizeof inf);
    return rc;
}

/* the size of a field at stage k (k = -1: at the first stage that has it) as rows and columns: the fields of brisk_mpc_set,
 * and those of brisk_mpc_get ("u", "x", "sl", "su"); 0, or 1 for an unknown field or a stage without it (for the interfaces'
 * checks of their arguments) */
BRISK_API int brisk_mpc_size(void *hv, const char *field, int k, int *rows, int *cols) { BRISK_API_GUARD();
    BriskMpc *M = hv;
    if (!M || !field || !rows || !cols || k < -2 || k > M->N) return 1;
    if (!strcmp(field, "u") || !strcmp(field, "x") || !strcmp(field, "sl") || !strcmp(field, "su") || !strcmp(field, "lam") || !strcmp(field, "pi")) {
        /* (the results of brisk_mpc_get: k = -2 their number over every stage that has them, as one column) */
        const int pu = field[0] == 'u' || field[0] == 'p';
        if (k == -2) {
            long t = 0;
            for (int kk = 0; kk <= M->N; kk++) if (!(pu && kk == M->N)) t += field[0] == 'u' ? M->nu[kk] : field[0] == 'x' ? M->nx[kk] : field[0] == 'p' ? M->nx[kk + 1] : M->nx[kk] + M->nu[kk] + M->ng[kk];
            if (t > 2147483647L) return 1;
            *rows = (int)t; *cols = 1;
            return 0;
        }
        if (k < 0 || (pu && k == M->N)) return 1;
        *rows = field[0] == 'u' ? M->nu[k] : field[0] == 'x' ? M->nx[k] : field[0] == 'p' ? M->nx[k + 1] : M->nx[k] + M->nu[k] + M->ng[k]; *cols = 1;
        return 0;
    }
    int f = 0; while (f < F_NUM && strcmp(field, g_fname[f])) f++;
    if (f == F_NUM) return 1;
    if (k == -2) {           /* (the stacked values of brisk_mpc_set's k = -2: their number, as one column) */
        long t = 0; int any = 0, r, c;
        for (int kk = 0; kk <= M->N; kk++) { const int s = fsize(M, f, kk, &r, &c); if (s >= 0) { t += s; any = 1; } }
        if (!any || t > 2147483647L) return 1;
        *rows = (int)t; *cols = 1;
        return 0;
    }
    for (int kk = k < 0 ? 0 : k; kk <= (k < 0 ? M->N : k); kk++) if (fsize(M, f, kk, rows, cols) >= 0) return 0;
    return 1;
}

static int mpc_duals(BriskMpc *M);
/* the condensed route's states by the dynamics from x0 and U (once a solve) */
static void mpc_states(BriskMpc *M) {
    if (M->xdone) return;
    memcpy(M->xh, M->x0, sizeof(double) * (size_t)M->nx[0]);
    for (int s = 0; s < M->N; s++) {
        const int nx = M->nx[s], nx1 = M->nx[s + 1], nu = M->nu[s];
        const double *A = M->d[F_A][s], *B = M->d[F_B][s], *b = M->d[F_b][s], *xs = M->xh + M->ox[s], *us = M->U + M->ou[s];
        double *x1 = M->xh + M->ox[s + 1];
        for (int i = 0; i < nx1; i++) x1[i] = b[i];
        for (int j = 0; j < nx; j++) for (int i = 0; i < nx1; i++) x1[i] += A[i + (size_t)j * nx1] * xs[j];
        for (int j = 0; j < nu; j++) for (int i = 0; i < nx1; i++) x1[i] += B[i + (size_t)j * nx1] * us[j];
    }
    M->xdone = 1;
}
static int get1(BriskMpc *M, const char *field, int k, double *v) {
    if (!strcmp(field, "lam") || !strcmp(field, "pi")) {
        if (field[0] == 'p' && k == M->N) return 1;
        if (!M->ddone && mpc_duals(M)) return 1;
        if (field[0] == 'l') memcpy(v, M->dl + M->dco[k], sizeof(double) * (size_t)(M->dco[k + 1] - M->dco[k]));
        else memcpy(v, M->dpi + M->dpo[k], sizeof(double) * (size_t)(M->dpo[k + 1] - M->dpo[k]));
        return 0;
    }
    if (M->route == 2) {
        if (!strcmp(field, "u")) { if (k == M->N) return 1; memcpy(v, M->ru2 + M->ou[k], sizeof(double) * (size_t)M->nu[k]); return 0; }
        if (!strcmp(field, "x")) { memcpy(v, M->rx + M->ox[k], sizeof(double) * (size_t)M->nx[k]); return 0; }
        if (!strcmp(field, "sl") || !strcmp(field, "su")) { memcpy(v, (field[1] == 'u' ? M->rsu2 : M->rsl2) + M->oc[k], sizeof(double) * (size_t)(M->nx[k] + M->nu[k] + M->ng[k])); return 0; }
        return 1;
    }
    if (M->route == 1) {
        if (!strcmp(field, "u")) { if (k == M->N) return 1; memcpy(v, M->sx + M->sou[k], sizeof(double) * (size_t)M->nu[k]); return 0; }
        if (!strcmp(field, "x")) { memcpy(v, k == 0 ? M->x0 : M->sx + M->sox[k], sizeof(double) * (size_t)M->nx[k]); return 0; }
        if (!strcmp(field, "sl") || !strcmp(field, "su")) {
            const int up = field[1] == 'u';
            memset(v, 0, sizeof(double) * (size_t)(M->nx[k] + M->nu[k] + M->ng[k]));
            for (int i = 0; i < M->sm; i++) if (M->rk[i] == k) { const int col = up ? M->rsu[i] : M->rsl[i]; if (col >= 0) v[M->ri[i]] = M->sx[col]; }
            return 0;
        }
        return 1;
    }
    if (!strcmp(field, "u")) { if (k == M->N) return 1; memcpy(v, M->U + M->ou[k], sizeof(double) * (size_t)M->nu[k]); return 0; }
    if (!strcmp(field, "x")) {
        mpc_states(M);
        memcpy(v, M->xh + M->ox[k], sizeof(double) * (size_t)M->nx[k]);
        return 0;
    }
    if (!strcmp(field, "sl") || !strcmp(field, "su")) {
        const int up = field[1] == 'u', nc = M->nx[k] + M->nu[k] + M->ng[k];
        memset(v, 0, sizeof(double) * (size_t)nc);
        for (int i = 0; i < M->mr; i++) if (M->rk[i] == k) {
            const int j = M->rt[i] == 0 ? M->ri[i] : M->rt[i] == 1 ? M->nx[k] + M->ri[i] : M->nx[k] + M->nu[k] + M->ri[i];
            const int col = up ? M->rsu[i] : M->rsl[i];
            if (col >= 0) v[j] = M->U[col];
        }
        return 0;
    }
    return 1;
}

static int mpc_get_body(void *hv, const char *field, int k, double *v);
static int mpc_get_fn(void *a) { MpcCall *c = a; c->rc = mpc_get_body(c->hv, c->field, c->k, c->v); return 0; }
BRISK_API int brisk_mpc_get(void *hv, const char *field, int k, double *v) { BRISK_API_GUARD();
    BriskMpc *M = hv;
    if (!M || M->bad || !field || !v || !M->solved || k < -2 || k == -1 || k > M->N) return 1;
    MpcCall c = { 0 }; c.hv = hv; c.field = field; c.k = k; c.v = v; c.rc = 1; int ab = 0;
    blas_one_begin();      /* (the multipliers' recursion: BLAS on one thread, as the solve) */
    brisk_guarded(mpc_get_fn, &c, &ab, 0);
    blas_one_end();
    if (ab) { M->bad = 1; M->solved = 0; return 1; }
    return c.rc;
}
static int mpc_get_body(void *hv, const char *field, int k, double *v) {
    BriskMpc *M = hv;
    int rc = 0;
    if (k >= 0) rc = get1(M, field, k, v);
    else {     /* k = -2 (10 December 2026): every stage that has the field, stacked in stage order */
        /* the fields the model keeps stacked in that order (the multipliers; the states and inputs of the condensed route and
         * of the stage-wise method): one copy (the QP model's MPC route read them stage by stage: a third of a step's work on
         * a QP of 10 stages, 6 states and 2 inputs) */
        const double *src = NULL; size_t len = 0;
        if (!strcmp(field, "lam") || !strcmp(field, "pi")) {
            if (!M->ddone && mpc_duals(M)) return 1;
            if (field[0] == 'l') { src = M->dl; len = (size_t)M->dco[M->N + 1]; } else { src = M->dpi; len = (size_t)M->dpo[M->N]; }
        } else if ((M->route == 0 || M->route == 2) && (!strcmp(field, "x") || !strcmp(field, "u"))) {
            if (field[0] == 'x') { if (M->route == 0) mpc_states(M); src = M->route == 2 ? M->rx : M->xh; len = (size_t)M->ox[M->N + 1]; }
            else { src = M->route == 2 ? M->ru2 : M->U; len = (size_t)M->ou[M->N]; }
        }
        if (src) { if (len) memcpy(v, src, sizeof(double) * len); return 0; }
        int r, c; size_t o = 0;
        for (int kk = 0; kk <= M->N && !rc; kk++) {
            if (brisk_mpc_size(hv, field, kk, &r, &c)) continue;
            rc = get1(M, field, kk, v + o);
            o += (size_t)r;
        }
    }
    return rc;
}

/* (10 December 2026) the multipliers of the last solve in the general QP's convention (H x + c - A'y - z = 0, a multiplier
 * positive at a lower side and negative at an upper one): the constraints' from the method that solved (the condensed QP's
 * rows and bounds, the problem's in all its variables, or the stage-wise method's pairs); the dynamics', of the rows
 * x_{k+1} - A_k x_k - B_k u_k = b_k, by the costate recursion that the stationarity in the states gives:
 *     pi_{N-1} = Q_N x_N + q_N - C_N'y_N - z_N,
 *     pi_{k-1} = Q_k x_k + S_k'u_k + q_k + A_k'pi_k - C_k'y_k - z_k   (k = N-1, ..., 1),
 * y_k the multipliers of stage k's rows, z_k those of its states' bounds (Q_k taken symmetric, as the problem's 1/2 x'Q x). */
static int mpc_duals(BriskMpc *M) {
    const int N = M->N;
    double *dl = M->dl;
    memset(dl, 0, sizeof(double) * (size_t)M->dco[N + 1]);
    if (M->dsrc == 2) for (int k = 0; k <= N; k++) mpc_ipm_mult(M->ipm, k, dl + M->dco[k]);
    else if (M->dsrc == 1) {
        for (int k = 1; k <= N; k++) for (int j = 0; j < M->nx[k]; j++) dl[M->dco[k] + j] = M->sz[M->sox[k] + j];
        for (int k = 0; k < N; k++) for (int j = 0; j < M->nu[k]; j++) dl[M->dco[k] + M->nx[k] + j] = M->sz[M->sou[k] + j];
        for (int i = 0; i < M->sm; i++) if (M->rk[i] >= 0) dl[M->dco[M->rk[i]] + M->ri[i]] += M->sy[i];
    } else {
        for (int k = 0; k < N; k++) for (int j = 0; j < M->nu[k]; j++) dl[M->dco[k] + M->nx[k] + j] = M->z[M->ou[k] + j];
        for (int r = 0; r < M->mr; r++) {
            const int k = M->rk[r], i = M->rt[r] == 0 ? M->ri[r] : M->rt[r] == 1 ? M->nx[k] + M->ri[r] : M->nx[k] + M->nu[k] + M->ri[r];
            dl[M->dco[k] + i] += M->y[r];
        }
    }
    /* (10 December 2026) the stage-wise method's own dynamics multipliers: its stationarity in the states holds to its
     * tolerance, as in the inputs (the recursion below made it exact in the states at a cost of a product with every
     * A_k, Q_k and S_k: 0.3 ms of a 6 ms step of the owner's vehicle QP of 100 stages, 48 states, 16 inputs) */
    if (M->dsrc == 2) { for (int k = 0; k < N; k++) mpc_ipm_pi(M->ipm, k, M->dpi + M->dpo[k]); M->ddone = 1; return 0; }
    int wmax = 1; for (int k = 0; k <= N; k++) if (M->nx[k] + M->nu[k] > wmax) wmax = M->nx[k] + M->nu[k];
    double *xw = malloc(sizeof(double) * (size_t)(2 * wmax + 2));
    if (!xw) return 1;
    double *uw = xw + wmax + 1;
    if (M->route == 0) mpc_states(M);
    for (int k = N; k >= 1; k--) {
        const int nx = M->nx[k], nu = k < N ? M->nu[k] : 0, ng = M->ng[k];
        const double *xk, *uk;      /* (the condensed route's states and inputs read where they are kept; the others copied) */
        if (M->route == 0) { xk = M->xh + M->ox[k]; uk = M->U + M->ou[k]; }
        else { if (get1(M, "x", k, xw) || (nu && get1(M, "u", k, uw))) { free(xw); return 1; } xk = xw; uk = uw; }
        double *p = M->dpi + M->dpo[k - 1];
        const double *Q = M->d[F_Q][k], *q = M->d[F_q][k], *y = dl + M->dco[k];
        for (int i = 0; i < nx; i++) {
            double a = q[i] - y[i];
            for (int j = 0; j < nx; j++) a += 0.5 * (Q[i + (size_t)j * nx] + Q[j + (size_t)i * nx]) * xk[j];
            if (nu) { const double *S = M->d[F_S][k]; for (int j = 0; j < nu; j++) a += S[j + (size_t)i * nu] * uk[j]; }
            if (k < N) { const double *A = M->d[F_A][k], *pn = M->dpi + M->dpo[k]; const int nx1 = M->nx[k + 1]; for (int j = 0; j < nx1; j++) a += A[j + (size_t)i * nx1] * pn[j]; }
            if (ng) { const double *C = M->d[F_C][k]; for (int g = 0; g < ng; g++) a -= C[g + (size_t)i * ng] * y[nx + nu + g]; }
            p[i] = a;
        }
    }
    free(xw);
    M->ddone = 1;
    return 0;
}
