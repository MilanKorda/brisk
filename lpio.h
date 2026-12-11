/* lpio.h - linear programs in general form and their files (lpio.c):
 *     min / max  c'x + c0,   rl <= A x <= ru,   l <= x <= u        (infinite bounds: +-LP_INF)
 * read from an MPS file (fixed or free format), presolved, and brought to the standard form
 * A x = b, x in (free) x (nonnegative) that the cone solver takes (sedumi.h), with the map back. */
#ifndef BRISK_LPIO_H
#define BRISK_LPIO_H
#include <stddef.h>
#include "sedumi.h"
#define LP_INF 1e30
typedef struct {
    int m, n;
    int *Ap, *Ai; double *Ax;       /* A by columns */
    double *c, *rl, *ru, *l, *u;
    double c0; int maxim;           /* objective constant; 1 = maximize */
    char **rname, **cname;          /* names (may be NULL) */
    char name[64];
} LpProb;
/* the map from the solution of the standard form back to the general form */
typedef struct {
    int n0, m0;                     /* columns and rows of the problem as read */
    int *ckind;                     /* per original column: 0 x = lo + x', 1 x = up - x', 2 free, 3 fixed (value in cval) */
    int *cpos;                      /* its column in the standard form (-1: none) */
    double *cval;                   /* the shift lo or up, or the fixed value */
    double c0;                      /* objective constant of the standard form (c'x_std + c0 = the objective, before the sign) */
    int maxim;
    int status;                     /* 0 a problem to solve, 1 primal infeasible found by the presolve, 2 unbounded (dual infeasible) */
    int nrow_removed, ncol_removed; long nnz_removed;
    int *rpos;                      /* per original row: its row in the standard form (-1: removed by the presolve) */
    int *rsgn;                      /* its sign there: y_orig = rsgn * y_std */
    void *ps;                       /* (23 November 2026) the operations of the presolve that made this standard form, for the
                                       recovery of the point and of the duals (lpio.c; freed by lp_map_free) */
} LpMap;
int  lp_read_mps(const char *fname, LpProb *L, char *msg, size_t nmsg);
/* the mixed-integer program of an MPS file: lp_read_mps, and *isint (n, allocated; 1 for an integer column) read in the
 * same pass; an integer column of a marker section (INTORG / INTEND) with no bound in BOUNDS is binary, [0, 1], as
 * MIPLIB 2017's solution checker and Gurobi read it (lp_read_mps leaves it [0, +inf)). Returns as lp_read_mps. */
int  lp_read_mps_mip(const char *fname, LpProb *L, signed char **isint, char *msg, size_t nmsg);
void lp_free(LpProb *L);
/* a column whose cost improves without limit in a direction no row or bound stops (the problem as read is then infeasible or
 * unbounded, exactly, by the signs of the data): its index, or -1 */
int  lp_ray_column(const LpProb *L);
/* (3 November 2026) dual infeasibility by the bounds on the duals that the rows' sides and the singleton columns imply: a
 * column whose reduced cost cannot take its sign; its index and the checked primal ray in d (n, may be NULL), or -1 */
int  lp_ray_singletons(const LpProb *L, double *d);
/* the caller's stop flag for the standard presolve (per thread; NULL: none): its eliminator stops between substitutions */
void lp_set_stop(const volatile int *f);
const volatile int *lp_get_stop(void);
/* presolve (level 0: none) and standard form; S and M are allocated */
int  lp_to_sedumi(LpProb *L, int presolve, int verbose, SedumiProb *S, LpMap *M);
/* the same in the bounded form (ub != NULL): upper bounds returned in *ub (per column, LP_INF: none), no bound rows */
int  lp_to_std(LpProb *L, int presolve, int verbose, SedumiProb *S, LpMap *M, double **ub);
/* x of the general form from the standard form's solution; returns the objective (file convention) */
double lp_recover(const LpProb *L, const LpMap *M, const double *xstd, double *x);
int lp_presolve_nops(void);   /* (11 November 2026, a diagnostic) the operations of the last presolve */
void lp_dual_postsolve(const LpProb *L, const LpMap *M, const double *x, double *y);   /* (11 November 2026) the removed rows' duals */
double lp_rowviol_act(const LpProb *L, const double *x);
/* errors of x on the problem as read: max bound and row violations, relative */
void lp_errors(const LpProb *L, const double *x, double *ebound, double *erow);
/* the largest absolute bound and row violations of x on L (as Gurobi's BoundVio and ConstrVio) */
void lp_errors_abs(const LpProb *L, const double *x, double *ebound, double *erow);
void lp_map_free(LpMap *M);
int  lp_is_mps(const char *fname);
/* CBF files (CBLIB): continuous problems with linear and second-order cones, in SeDuMi form;
 * the objective of the file is +-(c'x) + c0 (maxim: the file maximizes, c is negated) */
int  cbf_is_file(const char *fname);
int  cbf_read(const char *fname, SedumiProb *S, double *c0, int *maxim, int *nint, char *msg, size_t nmsg);
int  cbf_read_ex(const char *fname, SedumiProb *S, double *c0, int *maxim, int *nint, int **intcol, signed char **intsgn, char *msg, size_t nmsg);
/* (28 October 2026) linearly dependent equality rows among the caller's (by rows: ep, ej, ev; sides eb; columns in [0, n)):
 * dep[t] = 1 for a row that is a combination of rows that stay, with a consistent side; the number found (lpio.c) */
int lp_dependent_rows(int me, int n, const long *ep, const int *ej, const double *ev, const double *eb, char *dep, const volatile int *stop);
/* (28 October 2026) 1: lp_to_std of the calling thread skips its search for dependent rows (its input is the simplex method's
 * presolved problem, which has had them removed); the caller sets it back to 0 */
void lp_set_nodeprows(int v);
/* (12 November 2026) what -y and -z on a CBF file need: rmap[i] the solver's row of constraint i (-1: a free constraint), and for the
 * n0 variables fixed at zero (L=), dropped from the solver's form, their costs and columns (CSC over the solver's rows) */
typedef struct { int ncon, n0; int *rmap; double *c0col; long *zp; int *zi; double *zx; } CbfDualMap;
int  cbf_read_vmap(const char *fname, SedumiProb *S, double *c0, int *maxim, int *nint, int **vmap, signed char **vmsgn, int *nvar, CbfDualMap *dm, char *msg, size_t nmsg);
void cbf_dualmap_free(CbfDualMap *dm);
/* (8 December 2026, ISSUES 978) the certificates of infeasibility and the dual objective of a problem in general form,
 *     min (sg = 1) or max (sg = -1)  c'x + 1/2 x'Hx  s.t.  rl <= A x <= ru,  xl <= x <= xu,  x in cones,
 * checked on the data as given (the LP, QP and SOCP calls of the C library, an MPS file). A bound or side of magnitude binf
 * or more is absent; NULL arrays: none of that kind. The cones are lists of variables as brisk_solve_socp takes them. */
typedef struct {
    int n, m;
    const int *Ap, *Ai; const double *Ax;          /* A by columns */
    const double *c, *rl, *ru, *xl, *xu;
    int sg;                                        /* 1: minimized, -1: maximized */
    double binf;                                   /* a bound of this magnitude or more is absent (1e20 the calls', 1e29 LpProb's) */
    const int *Hp, *Hi; const double *Hx;          /* H's lower triangle by columns (Hp NULL: none) */
    int nq; const int *qp, *qi; int nr; const int *rp, *ri;   /* second-order and rotated cones (lists of variables) */
} LpgForm;
void lpg_from_lp(LpgForm *F, const LpProb *L);    /* F over L (its arrays, not copied) */
/* a direction d of unbounded improvement (the certificate of dual infeasibility): sg c'd < 0, H d = 0, (A d)_i >= 0 where
 * rl_i is finite and <= 0 where ru_i is, d_j >= 0 where xl_j is finite and <= 0 where xu_j is, d in the cones. Normalized
 * to sg c'd = -1, each violation at most 1e-6 (a row's and H's relative to 1 + the size of their terms). Returns 1 when d
 * is such a direction, 0 otherwise; *viol (may be NULL) the largest violation */
int lpg_ray_check(const LpgForm *F, const double *d, double *viol);
/* a Farkas certificate of primal infeasibility (y, m): z = -A'y (written to z, n, when z is not NULL), y_i > 0 only where
 * rl_i is finite and < 0 only where ru_i is, z_j > 0 only where xl_j is finite and < 0 only where xu_j is (on a variable
 * of a cone, w_j, the part of z_j that belongs to the variable's own bounds, takes that rule and z_j - w_j the cone's: in
 * the dual cone; w NULL: 0), and the support value sum_i y_i (rl_i or ru_i by its sign) + sum_j w_j (xl_j or xu_j) > 0.
 * The certificate is independent of the objective's sense. Normalized to a support value of 1, each violation at most 1e-6
 * (z_j's relative to 1 + the size of its terms). Returns 1 or 0 as lpg_ray_check */
int lpg_farkas_check(const LpgForm *F, const double *y, const double *w, double *z, double *viol);
/* the dual objective of a dual point y (m) of an LP (H none): z = c - A'y and
 *     c0 + sum_i y_i (rl_i if sg y_i > 0, ru_i if sg y_i < 0) + sum_j z_j (xl_j if sg z_j > 0, xu_j if sg z_j < 0),
 * the bound of the multiplier's sign taken when finite, else the other finite one (the multiplier is then a small
 * infeasibility of the dual point), else the term dropped */
double lpg_dual_objective(const LpgForm *F, double c0, const double *y);
#endif
