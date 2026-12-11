/* mpcipm.h - the interior-point method for MPC problems given by their stages, the Newton systems by the Riccati recursion
 * (mpcipm.c; 9 December 2026, the QP developer, plan item 5) */
#ifndef MPCIPM_H
#define MPCIPM_H

/* The problem, stages k = 0..N, z_k = (x_k, u_k) (nu[N] = 0):
 *   minimize    sum_k 1/2 z_k'[Q_k S_k'; S_k R_k] z_k + q_k'x_k + r_k'u_k + the soft constraints' costs
 *   subject to  x_{k+1} = A_k x_k + B_k u_k + b_k,   x_0 = x0 given,
 *               lo_k <= (x_k, u_k, C_k x_k + D_k u_k) <= hi_k   (nc_k = nx + nu + ng entries; the bounds of x_0 are ignored)
 * A side of a constraint is soft when its weight zl or Zl (zu or Zu) is positive: lo - s_l <= . <= hi + s_u, s >= 0, with
 * the cost zl s_l + 1/2 Zl s_l^2 (and the same for the upper side). Every matrix dense by columns; the arrays are read at
 * each solve (the caller may change their values; the pattern of the finite and soft sides is fixed at mpc_ipm_new). */
typedef struct {
    int N;
    const int *nx, *nu, *ng;
    double *const *A, *const *B, *const *b, *const *Q, *const *S, *const *R, *const *q, *const *r, *const *C, *const *D;
    double *const *lo, *const *hi, *const *zl, *const *zu, *const *Zl, *const *Zu;
    unsigned mver;      /* the matrices' version (A, B, Q, S, R, C, D), changed with any of their values: a solve copies them into
                         * its layout only when it differs from the last solve's; 0: unknown (copied at every solve) */
} MpcQp;

typedef struct MpcIpm MpcIpm;
MpcIpm *mpc_ipm_new(const MpcQp *P);
void mpc_ipm_free(MpcIpm *W);
/* solve from x0 (warm: start from the last solution, shifted by one stage); x: the states x_0..x_N stacked, u: the inputs,
 * sl, su: the slacks (stacked over the stages' nc), info[9] as brisk_qp_resolve_lean's (status, iterations, objective,
 * primal, dual and complementarity errors, time, method, 0). Returns 0 solved, 1 not (iteration limit, a breakdown). */
int mpc_ipm_solve(MpcIpm *W, const MpcQp *P, const double *x0, double tol, int maxit, double tlim, int warm, double *x, double *u, double *sl, double *su, double *info);
/* (10 December 2026) after a solve: stage k's constraints' multipliers (y: nx + nu + ng, the order of the bounds of x_k, of
 * u_k, the rows) in the general QP's convention (H z + c - A'y - ... = 0: positive at a lower side, negative at an upper) */
void mpc_ipm_mult(const MpcIpm *W, int k, double *y);
/* the stop test on the duality gap relative to the objective (the QP solver's), in place of the complementarity's average */
void mpc_ipm_gap_relative(MpcIpm *W, int on);
void mpc_ipm_pi(const MpcIpm *W, int k, double *pi);
void mpc_ipm_seed(MpcIpm *W, const MpcQp *P, const double *const *x, const double *const *u, const double *const *pi, const double *const *y,
                  const double *const *sl, const double *const *su);

#endif
