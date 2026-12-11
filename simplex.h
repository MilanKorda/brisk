/* simplex.h - the simplex method for linear programs in general form (simplex.c):
 *     min / max  c'x + c0,   rl <= A x <= ru,   l <= x <= u        (infinite bounds: +-LP_INF)
 * by the dual or the primal simplex method; the result is an optimal basic solution with its basis. */
#ifndef BRISK_SIMPLEX_H
#define BRISK_SIMPLEX_H
#include "lpio.h"

/* (4 November 2026) the race's log: the simplex method stores its iteration count (all of a solve's rounds counted) at each
 * iteration, one plain store, and its objective and largest violation on the problem as read at the end of an optimal solve,
 * which it computes anyway; nothing is computed for the log. The default route's log reads them (main.c) for display only */
typedef struct { volatile long it; volatile double obj, pinf; volatile int started, ended;
                 volatile long ninf, nsamp; volatile double tpub, ninf0, tpub0;
                 volatile double zs, zst; volatile long zn; volatile int zdir; } SimplexProgress;   /* (10 November 2026: the infeasible rows every
                 1,000 dual iterations (ninf at tpub; the first sample ninf0 at tpub0; nsamp the samples), for the race's retirement rule) */

typedef struct {
    int method;                 /* 0 automatic (the dual simplex method; with two free threads or more the interior-point
                                   method and the crossover beside it once a first budget of work is spent, the first to end
                                   optimal wins; on one thread, or with deterministic, the interior-point method when the
                                   simplex method passes its predicted work), 1 dual simplex,
                                   2 primal simplex, 3 the interior-point method, then the crossover to an optimal basis */
    double tol_primal;          /* feasibility tolerance on the scaled problem; <= 0: 1e-6 */
    double tol_dual;            /* optimality (dual feasibility) tolerance; <= 0: 1e-6 */
    double timelimit;           /* seconds; <= 0: none */
    long maxit;                 /* <= 0: none */
    int verbose;                /* 0 silent, 1 summary lines, 2 iteration log */
    int noscale, noperturb;     /* switches for experiments */
    int nopresolve;             /* 1: no presolve */
    double *ray;                /* if not NULL (m): on a primal infeasible result, the row multipliers of the proof
                                   (Farkas): the row r of B^{-1} that no column can make feasible, by the rows as read */
    const volatile int *stop;   /* set to nonzero from outside to stop (may be NULL) */
    const volatile int *threads;  /* (the race) if not NULL and positive: the threads the method may use now, read at every
                                     iteration (the interior-point method beside it takes the others while it runs) */
    const int *cstat0, *rstat0; /* a starting basis (statuses as below; NULL: the basis of the logicals) */
    const double *xstart;       /* an optimal point that is not basic (n): a basis by the crossover (pushes), then the
                                   primal method; NULL: none */
    const double *ystart;       /* with xstart: optimal row duals (m, as returned in y), for the dual pushes; may be NULL */
    int ipm_maxit;              /* (a test, 23 November 2026) > 0: the iteration limit of that interior-point method (0: its own) */
    double ipm_tol;             /* (a test, 23 November 2026) > 0: the tolerance of the interior-point method that gives the crossover its point (0: 1e-8) */
    double xo_workcap;          /* with xstart (a test, 23 November 2026), > 0: the pushes stop (status 9, SimplexInfo.xo_gaveup) when the work they
                                   still need, by the work of those made, exceeds this many entries touched */
    int nosymmetry;             /* 1: no reduction by the problem's symmetry */
    double workbudget;          /* > 0: stop (status 6) once the work (entries touched, SimplexInfo.work) exceeds it */
    double (*budget_cb)(void *ctx, double work);   /* if set: called then; a value above the work is the new budget */
    void *budget_ctx;
    int deterministic;          /* method 0 with two free threads or more: 1 = the choice of the method by counted work
                                   (the same result on every run and at every thread count); 0 = the race by the clock:
                                   the interior-point method beside the simplex method, the first to end optimal wins */
    const struct SxOrig *orig;  /* (internal, set by simplex_solve for its routes: the problem as read and the presolve's
                                   maps, for the interior-point method's second attempt; callers leave it NULL) */
    int given_perturb;          /* (internal, the sifting on rows: a given basis that is dual feasible is solved with the
                                   costs perturbed, as from the slack basis, instead of the dual method's phase 2 alone) */
    int dual_race;              /* (internal: dual_route as one of the race's two simplex routes, the direct one beside it) */
    int on_dual;                /* (internal: the problem being solved is the dual of the one given, built by dual_route) */
    int in_dual;                /* (internal: the interior-point route on the dual of a tall problem; dual_route then runs
                                   the interior-point method and the crossover on the dual, which is not dualized again) */
    int ipm_kcorr;              /* the interior-point method's centrality correctors per iteration, plus one (0: chosen
                                   from the cost of a factorization against a solve; k + 1: k, the command line's -lpcorr k) */
    int no_dual_route;          /* (28 October 2026) 1: not through the dual problem of a tall problem (the direct job beside
                                   another simplex job that takes that route) */
    SimplexProgress *prog;      /* (4 November 2026) if not NULL: the progress the race's log shows (above) */
    volatile int *volatile direct_peer;  /* (7 November 2026) if not NULL: set to 1 when this solve declines its route
                                   through the dual problem (the presolved problem or its dual fails the route's tests), so
                                   that a job beside it that solves the problem itself, which would repeat this solve, stops;
                                   read by simplex_solve at its top level only (its routes get NULL) */
    int *dr_declined;           /* (internal, set by simplex_solve for dual_route: 1 when the route declines) */
    int prog_noobj;             /* (3 December 2026; internal) 1: the solve is of an auxiliary problem with another objective (the
                                   crossover's corner step): its objectives are not published as bounds for race_pause */
    int prog_neg; double prog_off;   /* (3 December 2026; internal) the map from this solve's objective (minimized, with the problem's
                                   constant) to that of the problem the race runs on: z = (prog_neg ? -1 : 1) * objective + prog_off.
                                   The route through the dual problem sets it for its solve; the dual simplex method's second phase
                                   publishes z in SimplexProgress (zs at the time zst, the count zn, zdir = +1 when z rises to the
                                   optimal value, -1 when it falls to it), for race_pause */
    int in_rowsift;             /* (internal) a solve on a set of rows of the row sifting */
    /* (2 December 2026; internal) the interior-point job's hooks in the default route's race (simplex.c, race_pause): called
     * at each iteration of the interior-point method (LpIpmOpts.iter_cb) and when its iterations have ended; the wall time of
     * its last factorization in milliseconds (LpIpmOpts.fact_ms) */
    void (*ipm_iter)(void *ctx, int it, double pobj, double err, double zp, double zd, double zpc, double zdc); void (*ipm_end)(void *ctx); void *ipm_ctx; volatile int *ipm_fact_ms;
    /* (2 December 2026; internal, a test) the crossover's pushes in the same race: called about every 50 ms of the pushes with
     * the phase (0 the dual pushes, 1 the primal ones, 2 their end), the pushes made in the phase and the pushes left of each
     * kind (race_xo_push, simplex.c) */
    void (*xo_push)(void *ctx, int phase, long done, long dleft, long pleft);
} SimplexOpts;

/* basis status of a column or row */
enum { SX_BASIC = 0, SX_LOWER = 1, SX_UPPER = 2, SX_ZERO = 3, SX_FIXED = 4 };

typedef struct {
    int status;                 /* 0 optimal, 1 primal infeasible, 2 dual infeasible (unbounded), 3 iteration limit,
                                   4 numerical difficulties, 6 time limit or stopped */
    long iters, iters_dual, iters_primal, iters_phase1;
    int nfactor, nflips;
    double obj;                 /* the objective as in the file (sense and constant included) */
    double pinf, dinf;          /* largest primal and dual violation on the problem as read (absolute) */
    double time, t_factor, t_ftran, t_btran, t_price, t_presolve;
    long iters_post;            /* iterations on the problem as read after the postsolve */
    int have_ray;               /* the ray is in o->ray: a column j can help only if ray_sign * (ray'a_j) * dir_j > 0,
                                   dir_j = +1 for a column that may increase, -1 for one that may decrease */
    int ray_sign;
    int m_reduced, n_reduced;   /* the presolved problem's size */
    int n_narrow;               /* (24 November 2026) columns the presolve took as fixed because their bounds differ by less than the accuracy */
    int dualized;               /* 1: solved through its dual problem (a tall problem), then from the dual's basis */
    int sym_m, sym_n;           /* > 0: solved on the classes of its symmetry (rows x columns), then the crossover */
    long pushes;                /* the crossover's pushes */
    double t_xo;                /* the crossover's time: its pushes and the simplex iterations that follow them */
    double xo_rest;             /* (with xo_gaveup) the work the pushes still needed by their estimate, in entries touched */
    int xo_gaveup;              /* (23 November 2026, a test) the crossover's pushes stopped at their work limit (SimplexOpts.xo_workcap) */
    int ipm_iters; double t_ipm;  /* method 3: the interior-point method's iterations and time */
    int auto_ipm;               /* (2: because the memory left did not hold both methods at once, 8 December 2026) method 0: the interior-point method was chosen, after iters_first iterations of the
                                   simplex method in t_first seconds (counted in iters and time) */
    long iters_first; double t_first;
    int raced;                  /* method 0: the interior-point method ran beside the simplex method (the race by the clock) */
    double work;                /* entries touched by the solves, the pricing and the factorizations (the same on every
                                   run and at every thread count: a clock for decisions that must not depend on time) */
    char why[96];
    int asread_check;           /* 1: the presolved problem was found infeasible (st_presolved 1) or unbounded (2) in t_presolved
                                   seconds, and the result is that of the problem as read solved without the presolve */
    int st_presolved; double t_presolved;
    int fin_target;             /* status 4 only from the final check on the problem as given: its violations stayed above the
                                   target while the basis is optimal by the method's own tolerances */
    int fin_above;              /* status 0 with a basis above the target: the final rounds tried the target, did not reach it,
                                   and accepted a basis within 1e-6 on the scaled problem (8 December 2026) */
} SimplexInfo;

/* x (n), the row activities ax (m, may be NULL), the row duals y (m) and the reduced costs z (n) with z = c - A'y
 * (for a maximization: of the problem as written, so that z >= 0 at a lower bound means optimal for the minimum of -c);
 * the basis status of the columns cstat (n) and of the rows rstat (m) (may be NULL). Returns the status. */
/* (28 October 2026) whether the simplex method would solve L through its dual problem (its size rule on L as read) */
int simplex_dual_route_possible(const LpProb *L);
/* every column at the bound its cost prefers, when that point satisfies every row: optimal (1, the outputs filled as
 * simplex_solve fills them, every row's logical basic, y = 0), else 0; any output may be NULL. BRISK_SXBOUNDPT=0: off */
int sx_bound_point(const LpProb *L, double *x, double *ax, double *y, double *z, int *cstat, int *rstat, SimplexInfo *info);
int simplex_solve(const LpProb *L, const SimplexOpts *o, double *x, double *ax, double *y, double *z, int *cstat, int *rstat,
                  SimplexInfo *info);
/* (4 November 2026) the crossover of a tall problem through its dual: the point x0 (n) and the row duals y0 (m, as
 * simplex_solve returns them) of L mapped to its dual problem (sxpre_dualize), the crossover there (a basis of as many
 * rows as L has columns), its basis mapped back by complementarity (sxpre_dual_basis), and the simplex method on L from
 * that basis (o's limits and switches; its xstart, ystart and starting basis ignored). x (n) as simplex_solve; returns its
 * status, or -1 when it did not apply (info then untouched) */
/* (4 November 2026) a postsolved basic solution (sxpre_postsolve's x, y and statuses) taken when it is optimal on L within
 * 1e-9: returns 1 with x in xout and info set, 0 otherwise */
int simplex_postsolved_check(const LpProb *L, const double *x, const double *ymin, const int *cs, const int *rs, double *xout, SimplexInfo *info);
int simplex_crossover_dual(const LpProb *L, const SimplexOpts *o, const double *x0, const double *y0, double *x, SimplexInfo *info);
/* a linear program in the cone form min c'x, A x = b, x = (free part K.f, nonnegative part K.l), as the interfaces give it
 * (P->nq = P->nr = P->ns = 0), by simplex_solve (method 0 when o is NULL: the automatic choice and its race): x (n), y (m)
 * and z = c - A'y (n), *pobj = c'x, *dobj = b'y, with the cone solver's conventions for a primal infeasible problem (y
 * with b'y = 1, z = -A'y, x = 0, pobj 0, dobj 1). Returns the status as simplex_solve, or -1 when the problem is not a
 * linear program in that form or is infeasible or unbounded without a certificate at hand (the caller then uses the cone
 * solver, which gives one). */
int simplex_solve_sedumi(const SedumiProb *P, const SimplexOpts *o, double *x, double *y, double *z, double *pobj, double *dobj,
                         SimplexInfo *info);
/* (24 October 2026) the LP interior-point method on the problem the simplex method's presolve left (main.c's route of
 * -lpmethod 1) declines when the problem as read is clearly cheaper, as the interior-point route of the simplex method
 * does: a context for LpIpmOpts.analyzed (sx_asread_cb), whether it declined, and its release */
void *sx_asread_new(const LpProb *asread, const LpProb *presolved, int verbose);
int sx_asread_cb(void *ctx, double flops);
int sx_asread_declined(const void *ctx);
double sx_asread_dthr(const void *ctx);   /* (16 November 2026: the dense-column choice the comparison made on the problem as read) */
void sx_asread_free(void *ctx);
#endif
