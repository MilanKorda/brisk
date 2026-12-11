/* Model predictive control with BRISK's MPC model (C).
 *
 * Two carts on a line: cart 1 is tied to the wall by a spring, the carts to each other by a spring and a damper, and a
 * force acts on each cart. State x = (p1, p2, v1, v2) (positions, velocities), input u = (F1, F2) (forces). At every
 * sampling instant the controller solves, over the next N stages, from the measured state x_0,
 *
 *   minimize    sum_{k<N} 1/2 (x_k - xr)'Q (x_k - xr) + 1/2 (u_k - ur)'R (u_k - ur)  +  1/2 (x_N - xr)'P (x_N - xr)
 *               + 1000 (the violations of the soft constraints)
 *   subject to  x_{k+1} = A x_k + B u_k,
 *               -1 <= F1, F2 <= 1         hard: the actuators' limits
 *               -0.5 <= v1, v2 <= 0.5     soft: velocity limits on the states
 *               -0.6 <= p1 - p2 <= 0.6    soft: the spring's stretch (a constraint row C x)
 *
 * and applies the first input u_0. The reference (xr, ur) enters only the linear terms q = -Q xr, r = -R ur (BRISK takes
 * the cost as 1/2 x'Qx + q'x + 1/2 u'Ru + r'u; constants are dropped). Matrices are stored column by column.
 *
 * Build (in BRISK's directory: make libbrisk):
 *   cc -O2 mpc_example.c -I<brisk> -L<brisk> -lbrisk -lm -Wl,-rpath,<brisk> -o mpc_example
 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "brisk_mpc.h"

enum { NX = 4, NU = 2, N = 30 };                         /* states, inputs, horizon */
static const double m1 = 1, m2 = 2, k1 = 1, k12 = 0.5, c12 = 0.2, dt = 0.1;   /* masses, springs, damper; sampling time */
static double A[NX * NX], B[NX * NU], Q[NX * NX], P[NX * NX], R[NU * NU];    /* column by column: M[i + j * rows] */

/* the plant, discretized with a zero-order hold: exp([Ac Bc; 0 0] dt) = [A B; 0 I] by its Taylor series */
static void discretize(void) {
    enum { n = NX + NU };
    const double Ac[NX][NX] = { { 0, 0, 1, 0 }, { 0, 0, 0, 1 },
                                { -(k1 + k12) / m1, k12 / m1, -c12 / m1, c12 / m1 },
                                { k12 / m2, -k12 / m2, c12 / m2, -c12 / m2 } };
    const double Bc[NX][NU] = { { 0, 0 }, { 0, 0 }, { 1 / m1, 0 }, { 0, 1 / m2 } };
    double M[n * n] = { 0 }, E[n * n] = { 0 }, T[n * n] = { 0 }, T2[n * n];
    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NX; j++) M[i + j * n] = Ac[i][j] * dt;
        for (int j = 0; j < NU; j++) M[i + (NX + j) * n] = Bc[i][j] * dt;
    }
    for (int i = 0; i < n; i++) E[i + i * n] = T[i + i * n] = 1;
    for (int t = 1; t < 20; t++) {                        /* T = T M / t, E = E + T */
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int l = 0; l < n; l++) s += T[i + l * n] * M[l + j * n];
                T2[i + j * n] = s / t;
            }
        memcpy(T, T2, sizeof T);
        for (int i = 0; i < n * n; i++) E[i] += T[i];
    }
    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NX; j++) A[i + j * NX] = E[i + j * n];
        for (int j = 0; j < NU; j++) B[i + j * NX] = E[i + (NX + j) * n];
    }
}

/* y = s M x for an r x c matrix M */
static void matvec(int r, int c, const double *M, const double *x, double s, double *y) {
    for (int i = 0; i < r; i++) {
        double t = 0;
        for (int j = 0; j < c; j++) t += M[i + j * r] * x[j];
        y[i] = s * t;
    }
}

/* the state (p, v) and the forces that move the carts with positions p, velocities v, accelerations a */
static void reference(const double p[2], const double v[2], const double a[2], double xr[NX], double ur[NU]) {
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = v[0]; xr[3] = v[1];
    ur[0] = m1 * a[0] + (k1 + k12) * p[0] - k12 * p[1] + c12 * (v[0] - v[1]);
    ur[1] = m2 * a[1] - k12 * p[0] + k12 * p[1] + c12 * (v[1] - v[0]);
}

/* the moving reference p1 = 0.4 sin(0.4 t), p2 = 0.4 sin(0.4 t - 0.5) */
static void moving(double t, double xr[NX], double ur[NU]) {
    const double ph[2] = { 0.4 * t, 0.4 * t - 0.5 };
    const double p[2] = { 0.4 * sin(ph[0]), 0.4 * sin(ph[1]) }, v[2] = { 0.16 * cos(ph[0]), 0.16 * cos(ph[1]) },
                 a[2] = { -0.064 * sin(ph[0]), -0.064 * sin(ph[1]) };
    reference(p, v, a, xr, ur);
}

/* a new set point: the carts at rest at (p1, p2); only the linear terms change */
static int set_point(void *mdl, double p1, double p2) {
    const double p[2] = { p1, p2 }, z[2] = { 0, 0 };
    double xr[NX], ur[NU], q[NX], qN[NX], r[NU];
    reference(p, z, z, xr, ur);
    matvec(NX, NX, Q, xr, -1, q); matvec(NX, NX, P, xr, -1, qN); matvec(NU, NU, R, ur, -1, r);
    return brisk_mpc_set(mdl, "q", -1, q) | brisk_mpc_set(mdl, "q", N, qN) | brisk_mpc_set(mdl, "r", -1, r);
}

static void plant(double x[NX], const double u[NU]) {    /* here the model itself; in practice, a measurement */
    double ax[NX], bu[NX];
    matvec(NX, NX, A, x, 1, ax); matvec(NX, NU, B, u, 1, bu);
    for (int i = 0; i < NX; i++) x[i] = ax[i] + bu[i];
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmp(const void *a, const void *b) { const double d = *(const double *)a - *(const double *)b; return (d > 0) - (d < 0); }

int main(void) {
    discretize();
    memset(Q, 0, sizeof Q); memset(R, 0, sizeof R);
    Q[0] = Q[5] = 10; Q[10] = Q[15] = 1;                  /* Q = diag(10, 10, 1, 1) */
    for (int i = 0; i < NX * NX; i++) P[i] = 10 * Q[i];   /* the terminal weight */
    R[0] = R[3] = 0.1;

    /* ---- 1. once: the model and its data -------------------------------------------------------------------------
     * k = -1 gives every stage the same value, k = 0..N one stage. Unset fields are zero, unset bounds infinite.
     * No option: BRISK chooses the method at the first solve ("-mpcas" or "-mpcipm" ask for one). */
    int nx[N + 1], nu[N], ng[N + 1];                      /* N stages; 4 states, 2 inputs, 1 constraint row at each */
    for (int k = 0; k <= N; k++) { nx[k] = NX; ng[k] = 1; if (k < N) nu[k] = NU; }
    void *mdl = brisk_mpc_create(N, nx, nu, ng, 0, NULL);
    if (!mdl) { fprintf(stderr, "brisk_mpc_create failed\n"); return 1; }
    const double ul[NU] = { -1, -1 }, uu[NU] = { 1, 1 };
    const double xl[NX] = { -INFINITY, -INFINITY, -0.5, -0.5 }, xu[NX] = { INFINITY, INFINITY, 0.5, 0.5 };
    const double C[NX] = { 1, -1, 0, 0 }, gl[1] = { -0.6 }, gu[1] = { 0.6 };   /* the row p1 - p2 (1 x 4) */
    /* soft constraints: a stage's weights run over its constraints in the order (bounds of x, bounds of u, rows); a
     * positive weight makes that side soft. Soft: the velocities' bounds and the row; hard: the positions and forces. */
    const double w[NX + NU + 1] = { 0, 0, 1000, 1000,  0, 0,  1000 };
    int rc = brisk_mpc_set(mdl, "A", -1, A) | brisk_mpc_set(mdl, "B", -1, B)
           | brisk_mpc_set(mdl, "Q", -1, Q) | brisk_mpc_set(mdl, "Q", N, P) | brisk_mpc_set(mdl, "R", -1, R)
           | brisk_mpc_set(mdl, "ul", -1, ul) | brisk_mpc_set(mdl, "uu", -1, uu)
           | brisk_mpc_set(mdl, "xl", -1, xl) | brisk_mpc_set(mdl, "xu", -1, xu)
           | brisk_mpc_set(mdl, "C", -1, C) | brisk_mpc_set(mdl, "gl", -1, gl) | brisk_mpc_set(mdl, "gu", -1, gu)
           | brisk_mpc_set(mdl, "zl", -1, w) | brisk_mpc_set(mdl, "zu", -1, w);

    /* ---- 2. each step: the measured state in, the forces out ------------------------------------------------------ */
    rc |= set_point(mdl, 0.5, 0.8);
    if (rc) { fprintf(stderr, "a field could not be set\n"); return 1; }
    double x[NX] = { 0, 0, 1, 0 };                        /* cart 1 pushed to 1 m/s, above its soft limit 0.5 */
    double u[NU], info[9], times[120];
    for (int step = 0; step < 120; step++) {
        if (step == 60) set_point(mdl, -0.4, 0.1);       /* a new set point */
        const double t = now();
        if (brisk_mpc_solve(mdl, x, u, info) < 0) { fprintf(stderr, "step %d failed\n", step); return 1; }   /* the call */
        times[step] = now() - t;
        if (step % 20 == 0 || step == 1)
            printf("step %3d  p = (%+.3f, %+.3f)  v = (%+.3f, %+.3f)  u = (%+.3f, %+.3f)  %d iterations\n",
                   step, x[0], x[1], x[2], x[3], u[0], u[1], (int)info[1]);
        plant(x, u);
    }
    qsort(times, 120, sizeof *times, cmp);
    printf("after 120 steps p = (%.4f, %.4f); a step: median %.0f us (%s method)\n", x[0], x[1], 1e6 * times[60],
           info[7] == 1 ? "active-set (condensed)" : info[7] == 5 ? "stage-wise interior-point" : "interior-point (all variables)");
    double X[(N + 1) * NX];                               /* the last step's predicted states, stage after stage */
    brisk_mpc_get(mdl, "x", -2, X);
    printf("predicted positions at stages 0, 10, N: (%.4f, %.4f) (%.4f, %.4f) (%.4f, %.4f)\n",
           X[0], X[1], X[10 * NX], X[10 * NX + 1], X[N * NX], X[N * NX + 1]);

    /* ---- 3. each step: a reference known ahead (one value per stage, k = -2), then the state ---------------------- */
    double q[(N + 1) * NX], r[N * NU], xr[NX], ur[NU], err = 0;
    for (int step = 0; step < 150; step++) {
        for (int k = 0; k <= N; k++) {                    /* stacked stage after stage */
            moving((step + k) * dt, xr, ur);
            matvec(NX, NX, k < N ? Q : P, xr, -1, q + k * NX);
            if (k < N) matvec(NU, NU, R, ur, -1, r + k * NU);
        }
        brisk_mpc_set(mdl, "q", -2, q); brisk_mpc_set(mdl, "r", -2, r);   /* every stage in one call */
        if (brisk_mpc_solve(mdl, x, u, info) < 0) { fprintf(stderr, "step %d failed\n", step); return 1; }
        plant(x, u);
        if (step >= 50) { moving((step + 1) * dt, xr, ur); err = fmax(err, fmax(fabs(x[0] - xr[0]), fabs(x[1] - xr[1]))); }
    }
    printf("moving reference: largest position error after 5 s %.1e\n", err);
    brisk_mpc_destroy(mdl);
    return 0;
}
