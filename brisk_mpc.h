/* brisk_mpc.h: BRISK's model predictive control (MPC) model, the C interface of the shared library libbrisk.
 *
 * A linear MPC problem is given stage by stage once, then solved again at every sampling instant from the measured state.
 * Stages k = 0..N-1 have nx[k] states and nu[k] inputs, the end stage N has nx[N] states:
 *
 *   minimize    sum_{k<N} 1/2 [x_k; u_k]'[Q_k S_k'; S_k R_k][x_k; u_k] + q_k'x_k + r_k'u_k  +  1/2 x_N'Q_N x_N + q_N'x_N
 *               + the costs of the soft constraints' violations
 *   subject to  x_{k+1} = A_k x_k + B_k u_k + b_k   (k < N),   x_0 given,
 *               xl_k <= x_k <= xu_k   (k = 1..N),   ul_k <= u_k <= uu_k   (k < N),
 *               gl_k <= C_k x_k + D_k u_k <= gu_k   (k = 0..N; no D_N).
 *
 * Sizes: A_k is nx[k+1] x nx[k], B_k nx[k+1] x nu[k], b_k nx[k+1]; Q_k nx[k] x nx[k], S_k nu[k] x nx[k], R_k nu[k] x nu[k],
 * q_k and xl_k, xu_k nx[k]; r_k and ul_k, uu_k nu[k]; C_k ng[k] x nx[k], D_k ng[k] x nu[k], gl_k, gu_k ng[k]. Matrices are
 * dense and stored column by column (column-major, as in Fortran, MATLAB and Julia; a row-major C array A[i][j] is the
 * transpose: store A[j][i]). Infinite bounds are -INFINITY and INFINITY.
 *
 * Soft constraints: any bound of a state or an input, or any row, may be soft. Its two sides get slacks s_l, s_u >= 0,
 * lo - s_l <= value <= hi + s_u, at the cost zl s_l + zu s_u + 1/2 (Zl s_l^2 + Zu s_u^2). The weights zl, zu, Zl, Zu of a
 * stage are vectors over its constraints in the order: the bounds of x_k (nx[k] entries), the bounds of u_k (nu[k]), the
 * rows (ng[k]); stage N has no inputs, so its vectors have nx[N] + ng[N] entries. A side is soft when one of its weights is
 * positive. With linear weights zl, zu larger than the hard problem's multipliers the solution is the hard problem's
 * whenever that problem is feasible.
 *
 * Use:
 *   1. once:      h = brisk_mpc_create(...); brisk_mpc_set(h, field, k, values) for each field the problem has;
 *   2. each step: brisk_mpc_solve(h, x0, u0, info) with the measured state x0; apply u0. Fields may be set again between
 *                 the steps: a reference or a bound (q, r, xl, ...) costs little; a matrix makes the active-set method
 *                 condense the problem again at the next step; a bound becoming finite or infinite, or a side becoming
 *                 soft or hard, prepares the problem again.
 *   3. at the end: brisk_mpc_destroy(h).
 * Each step starts from the previous step's solution. A model is used by one thread at a time; separate models may be used
 * from separate threads. Build: cc prog.c -I<brisk> -L<brisk> -lbrisk (libbrisk: make libbrisk).
 */
#ifndef BRISK_MPC_H
#define BRISK_MPC_H

#ifdef __cplusplus
extern "C" {
#endif

/* Creates a model of N >= 1 stages. nx: N + 1 entries; nu: N entries (or N + 1, the last ignored); ng: N + 1 entries,
 * or NULL for no rows. Every matrix and vector starts at zero, every bound infinite, every constraint hard.
 * opts: nopt option strings, as on BRISK's command line:
 *   "-mpcas"        the active-set method on the condensed problem (the states eliminated once; each step from the
 *                   previous active set): small and medium problems;
 *   "-mpcipm"       the stage-wise interior-point method (Newton systems by the Riccati recursion; work linear in N):
 *                   long horizons and many states; neither: BRISK chooses at the first step;
 *   "-tol", "1e-8"  the tolerance;   "-maxit", "100"  the iteration limit;   "-timelimit", "0.01"  seconds a step;
 *   "-v"            BRISK's log (the default is silent).
 * Returns the model, or NULL (bad sizes, an unknown option, out of memory). */
void *brisk_mpc_create(int N, const int *nx, const int *nu, const int *ng, int nopt, const char *const *opts);

/* Sets a field: "A", "B", "b", "Q", "S", "R", "q", "r", "xl", "xu", "ul", "uu", "C", "D", "gl", "gu", "zl", "zu", "Zl", "Zu".
 *   k = 0..N  stage k only (A, B, b, S, R, r, ul, uu, D exist at stages 0..N-1; the others at 0..N);
 *   k = -1    every stage that has the field, the same value (a time-invariant problem in one call a field; stage N
 *             takes the soft weights of the states and the rows from the given vector);
 *   k = -2    every stage that has the field, one value each, stacked in stage order (a matrix column by column):
 *             a reference trajectory or a time-varying model in one call.
 * v holds the values (brisk_mpc_size gives how many). Returns 0; 1 for an unknown field or a stage without it (or, for
 * k = -1, a field whose size differs between the stages); 2 for an entry that is not a number, an infinite matrix entry,
 * or a negative weight. The values are copied. */
int brisk_mpc_set(void *h, const char *field, int k, const double *v);

/* The size of a field at stage k (k = -2: of all stages stacked, as one column): *rows x *cols values. The results of
 * brisk_mpc_get ("u", "x", "sl", "su", "lam", "pi") have sizes too. Returns 0, or 1 when stage k has no such field. */
int brisk_mpc_size(void *h, const char *field, int k, int *rows, int *cols);

/* Solves the step from the state x0 (nx[0] entries). u0 receives the inputs to apply now (nu[0] entries); info, when not
 * NULL, 9 numbers: [0] the status (0 optimal, 1 primal infeasible, 2 dual infeasible, 3 iteration limit, 4 numerical
 * difficulties, 5 solved to reduced accuracy, 6 time limit), [1] the iterations, [2] the objective, [3..5] the errors
 * (primal, dual, gap), [6] the time in seconds, [7] the method (1 the condensed active-set method, 5 the stage-wise
 * interior-point method, 2 the general interior-point method), [8] 1 if interrupted. Returns 0 solved, 1 not solved to
 * the tolerance (info[0] says why), < 0 failure (x0 not finite, or out of memory). */
int brisk_mpc_solve(void *h, const double *x0, double *u0, double *info);

/* After a solve, the step's solution at stage k (k = -2: every stage that has it, stacked in stage order):
 *   "u"    the inputs (k < N),            "x"   the states (k = 0..N; x_0 is the given state),
 *   "sl", "su"  the slacks of the stage's constraints, in the soft weights' order (0 where hard),
 *   "lam"  the multipliers of the stage's constraints, in that order (positive at a lower side, negative at an upper one),
 *   "pi"   the multipliers of the dynamics x_{k+1} - A_k x_k - B_k u_k = b_k (k < N).
 * v receives brisk_mpc_size(h, field, k, ...) values. Returns 0, or 1 (no solution yet, or an unknown field or stage). */
int brisk_mpc_get(void *h, const char *field, int k, double *v);

/* Frees the model. */
void brisk_mpc_destroy(void *h);

#ifdef __cplusplus
}
#endif

#endif /* BRISK_MPC_H */
