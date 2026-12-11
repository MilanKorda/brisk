/* mpc_test.c (9 December 2026, the QP developer): checks of brisk_mpc (mpc.c), the MPC problems given by their stages.
 * Random problems with stage-varying dimensions, hard and soft bounds and rows, cross terms S; every step from a new
 * initial state is compared with the general QP solver (the interior-point method, tolerance 1e-10) on the same problem
 * written out in all its variables (the states, the inputs, the slacks, the dynamics as equality rows). Also: vectors
 * changed between steps (a reference, a bound), a matrix changed (the condensing redone), a pattern change (a bound made
 * infinite), the k = -1 and k = -2 forms of brisk_mpc_set, the argument checks.   make mpctest */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "brisk_mpc.h"   /* (10 December 2026) the MPC model's public header */
void *brisk_qp_create(int n, int m, const int *Hp, const int *Hi, const double *Hx, const double *c, double c0,
                      const int *Ap, const int *Ai, const double *Ax, const double *rl, const double *ru,
                      const double *xl, const double *xu, int nopt, const char *const *opts);
int brisk_qp_resolve_lean(void *h, double *x, double *y, double *z, double *info);
void brisk_qp_destroy(void *h);

static unsigned long long rs = 88172645463325252ULL;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
static double nrand(void) { double u = urand() + 1e-300, v = urand(); return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }
static int irand(int a, int b) { return a + (int)(urand() * (b - a + 1)); }

#define MAXN 16
typedef struct {
    int N, nx[MAXN + 1], nu[MAXN + 1], ng[MAXN + 1];
    double *A[MAXN], *B[MAXN], *b[MAXN], *Q[MAXN + 1], *S[MAXN], *R[MAXN], *q[MAXN + 1], *r[MAXN];
    double *xl[MAXN + 1], *xu[MAXN + 1], *ul[MAXN], *uu[MAXN], *C[MAXN + 1], *D[MAXN], *gl[MAXN + 1], *gu[MAXN + 1];
    double *zl[MAXN + 1], *zu[MAXN + 1], *Zl[MAXN + 1], *Zu[MAXN + 1];
} Prob;

static double *vec(int n) { return calloc((size_t)n + 1, sizeof(double)); }

/* a random problem: N stages, the dimensions varying (or fixed when tv = 0), soft constraints with probability psoft */
static void rand_prob(Prob *P, int N, int tv, double psoft, int withS) {
    memset(P, 0, sizeof *P); P->N = N;
    const int nx0 = irand(2, 5), nu0 = irand(1, 3), ng0 = irand(0, 2);
    for (int k = 0; k <= N; k++) { P->nx[k] = tv ? irand(2, 5) : nx0; P->nu[k] = k < N ? (tv ? irand(1, 3) : nu0) : 0; P->ng[k] = tv ? irand(0, 2) : ng0; }
    for (int k = 0; k <= N; k++) {
        const int nx = P->nx[k], nu = P->nu[k], ng = P->ng[k], nc = nx + nu + ng, nz = nx + nu;
        /* the stage's Hessian [Q S'; S R] = L L' + diag: positive definite */
        double *W = vec(nz * nz), *L = vec(nz * nz); for (int i = 0; i < nz * nz; i++) L[i] = nrand() * 0.5;
        for (int i = 0; i < nz; i++) for (int j = 0; j < nz; j++) { double s = 0; for (int p = 0; p < nz; p++) s += L[i + p * nz] * L[j + p * nz]; W[i + j * nz] = s + (i == j ? (i < nx ? 0.1 : 0.5) : 0); }
        if (!withS) for (int i = nx; i < nz; i++) for (int j = 0; j < nx; j++) W[i + j * nz] = W[j + i * nz] = 0;
        P->Q[k] = vec(nx * nx); for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) P->Q[k][i + j * nx] = W[i + j * nz];
        P->q[k] = vec(nx); for (int i = 0; i < nx; i++) P->q[k][i] = nrand() * 0.3;
        if (k < N) {
            P->R[k] = vec(nu * nu); P->S[k] = vec(nu * nx); P->r[k] = vec(nu);
            for (int i = 0; i < nu; i++) { for (int j = 0; j < nu; j++) P->R[k][i + j * nu] = W[nx + i + (nx + j) * nz]; for (int j = 0; j < nx; j++) P->S[k][i + j * nu] = W[nx + i + j * nz]; P->r[k][i] = nrand() * 0.3; }
            const int nx1 = P->nx[k + 1];
            P->A[k] = vec(nx1 * nx); P->B[k] = vec(nx1 * nu); P->b[k] = vec(nx1);
            for (int i = 0; i < nx1; i++) { for (int j = 0; j < nx; j++) P->A[k][i + j * nx1] = (i == j ? 1.0 : 0) + 0.15 * nrand(); for (int j = 0; j < nu; j++) P->B[k][i + j * nx1] = 0.4 * nrand(); P->b[k][i] = 0.05 * nrand(); }
            P->ul[k] = vec(nu); P->uu[k] = vec(nu);
            for (int i = 0; i < nu; i++) { P->ul[k][i] = urand() < 0.1 ? -INFINITY : -(0.5 + urand()); P->uu[k][i] = urand() < 0.1 ? INFINITY : 0.5 + urand(); }
            P->D[k] = vec(ng * nu); for (int i = 0; i < ng * nu; i++) P->D[k][i] = nrand();
        }
        free(W); free(L);
        P->xl[k] = vec(nx); P->xu[k] = vec(nx);
        for (int i = 0; i < nx; i++) { P->xl[k][i] = urand() < 0.3 ? -INFINITY : -(1 + 2 * urand()); P->xu[k][i] = urand() < 0.3 ? INFINITY : 1 + 2 * urand(); }
        P->C[k] = vec(ng * nx); for (int i = 0; i < ng * nx; i++) P->C[k][i] = nrand();
        P->gl[k] = vec(ng); P->gu[k] = vec(ng);
        for (int i = 0; i < ng; i++) { P->gl[k][i] = urand() < 0.3 ? -INFINITY : -(1 + 2 * urand()); P->gu[k][i] = 1 + 2 * urand(); }
        P->zl[k] = vec(nc); P->zu[k] = vec(nc); P->Zl[k] = vec(nc); P->Zu[k] = vec(nc);
        for (int i = 0; i < nc; i++) {
            if (urand() < psoft) { P->zl[k][i] = 5 + 50 * urand(); P->Zl[k][i] = urand() < 0.5 ? 0 : 1 + urand(); }
            if (urand() < psoft) { P->zu[k][i] = 5 + 50 * urand(); P->Zu[k][i] = urand() < 0.5 ? 0 : 1 + urand(); }
        }
    }
}
static void free_prob(Prob *P) {
    for (int k = 0; k <= P->N; k++) {
        if (k < P->N) { free(P->A[k]); free(P->B[k]); free(P->b[k]); free(P->S[k]); free(P->R[k]); free(P->r[k]); free(P->ul[k]); free(P->uu[k]); free(P->D[k]); }
        free(P->Q[k]); free(P->q[k]); free(P->xl[k]); free(P->xu[k]); free(P->C[k]); free(P->gl[k]); free(P->gu[k]);
        free(P->zl[k]); free(P->zu[k]); free(P->Zl[k]); free(P->Zu[k]);
    }
}

/* every field of P into the model, stage by stage */
static int load(void *h, const Prob *P) {
    int rc = 0;
    for (int k = 0; k <= P->N; k++) {
        if (k < P->N) { rc |= brisk_mpc_set(h, "A", k, P->A[k]); rc |= brisk_mpc_set(h, "B", k, P->B[k]); rc |= brisk_mpc_set(h, "b", k, P->b[k]);
                        rc |= brisk_mpc_set(h, "S", k, P->S[k]); rc |= brisk_mpc_set(h, "R", k, P->R[k]); rc |= brisk_mpc_set(h, "r", k, P->r[k]);
                        rc |= brisk_mpc_set(h, "ul", k, P->ul[k]); rc |= brisk_mpc_set(h, "uu", k, P->uu[k]); if (P->ng[k]) rc |= brisk_mpc_set(h, "D", k, P->D[k]); }
        rc |= brisk_mpc_set(h, "Q", k, P->Q[k]); rc |= brisk_mpc_set(h, "q", k, P->q[k]);
        rc |= brisk_mpc_set(h, "xl", k, P->xl[k]); rc |= brisk_mpc_set(h, "xu", k, P->xu[k]);
        if (P->ng[k]) { rc |= brisk_mpc_set(h, "C", k, P->C[k]); rc |= brisk_mpc_set(h, "gl", k, P->gl[k]); rc |= brisk_mpc_set(h, "gu", k, P->gu[k]); }
        rc |= brisk_mpc_set(h, "zl", k, P->zl[k]); rc |= brisk_mpc_set(h, "zu", k, P->zu[k]); rc |= brisk_mpc_set(h, "Zl", k, P->Zl[k]); rc |= brisk_mpc_set(h, "Zu", k, P->Zu[k]);
    }
    return rc;
}

/* the reference: the problem in all its variables (x_0..x_N, u_0..u_{N-1}, the slacks), solved by the general QP solver's
 * interior-point method; returns its status, the objective and u_0 */
static int reference(const Prob *P, const double *x0, double *obj, double *u0, double *xall) {
    const int N = P->N;
    int ox[MAXN + 2], ou[MAXN + 2]; ox[0] = 0;
    for (int k = 0; k <= N; k++) ox[k + 1] = ox[k] + P->nx[k];
    ou[0] = ox[N + 1];
    for (int k = 0; k < N; k++) ou[k + 1] = ou[k] + P->nu[k];
    int nsl = 0, mrow = 0;
    for (int k = 0; k < N; k++) mrow += P->nx[k + 1];
    /* the soft constraints: one row each (a soft bound becomes a row), two slack columns at most */
    for (int k = 0; k <= N; k++) for (int i = 0; i < P->nx[k] + P->nu[k] + P->ng[k]; i++) {
        double lo, hi; const int nx = P->nx[k], nu = P->nu[k];
        if (i < nx) { lo = P->xl[k][i]; hi = P->xu[k][i]; } else if (i < nx + nu) { lo = P->ul[k][i - nx]; hi = P->uu[k][i - nx]; } else { lo = P->gl[k][i - nx - nu]; hi = P->gu[k][i - nx - nu]; }
        if (i < nx && k == 0) continue;
        const int sl = isfinite(lo) && (P->zl[k][i] > 0 || P->Zl[k][i] > 0), su = isfinite(hi) && (P->zu[k][i] > 0 || P->Zu[k][i] > 0);
        if (i >= nx + nu || sl || su) { if (isfinite(lo) || isfinite(hi)) mrow++; }
        nsl += sl + su;
    }
    const int n = ou[N] + nsl, m = mrow;
    double *H = calloc((size_t)n * n, sizeof(double)), *Ad = calloc((size_t)m * n + 1, sizeof(double));
    double *c = calloc(n, sizeof(double)), *rl = malloc(sizeof(double) * (m + 1)), *ru = malloc(sizeof(double) * (m + 1));
    double *vl = malloc(sizeof(double) * n), *vu = malloc(sizeof(double) * n);
    for (int j = 0; j < n; j++) { vl[j] = -INFINITY; vu[j] = INFINITY; }
    for (int i = 0; i < P->nx[0]; i++) vl[i] = vu[i] = x0[i];
    for (int k = 0; k <= N; k++) {
        const int nx = P->nx[k], nu = P->nu[k];
        for (int i = 0; i < nx; i++) { c[ox[k] + i] = P->q[k][i]; for (int j = 0; j < nx; j++) H[ox[k] + i + (size_t)(ox[k] + j) * n] = P->Q[k][i + j * nx]; }
        if (k < N) for (int i = 0; i < nu; i++) {
            c[ou[k] + i] = P->r[k][i];
            for (int j = 0; j < nu; j++) H[ou[k] + i + (size_t)(ou[k] + j) * n] = P->R[k][i + j * nu];
            for (int j = 0; j < nx; j++) { H[ou[k] + i + (size_t)(ox[k] + j) * n] = P->S[k][i + j * nu]; H[ox[k] + j + (size_t)(ou[k] + i) * n] = P->S[k][i + j * nu]; }
        }
    }
    int row = 0, s = ou[N];
    for (int k = 0; k < N; k++) {             /* x_{k+1} - A x_k - B u_k = b_k */
        const int nx = P->nx[k], nx1 = P->nx[k + 1], nu = P->nu[k];
        for (int i = 0; i < nx1; i++, row++) {
            Ad[row + (size_t)(ox[k + 1] + i) * m] = 1;
            for (int j = 0; j < nx; j++) Ad[row + (size_t)(ox[k] + j) * m] -= P->A[k][i + j * nx1];
            for (int j = 0; j < nu; j++) Ad[row + (size_t)(ou[k] + j) * m] -= P->B[k][i + j * nx1];
            rl[row] = ru[row] = P->b[k][i];
        }
    }
    for (int k = 0; k <= N; k++) for (int i = 0; i < P->nx[k] + P->nu[k] + P->ng[k]; i++) {
        double lo, hi; const int nx = P->nx[k], nu = P->nu[k];
        if (i < nx) { lo = P->xl[k][i]; hi = P->xu[k][i]; } else if (i < nx + nu) { lo = P->ul[k][i - nx]; hi = P->uu[k][i - nx]; } else { lo = P->gl[k][i - nx - nu]; hi = P->gu[k][i - nx - nu]; }
        if (i < nx && k == 0) continue;
        const int sl = isfinite(lo) && (P->zl[k][i] > 0 || P->Zl[k][i] > 0), su = isfinite(hi) && (P->zu[k][i] > 0 || P->Zu[k][i] > 0);
        const int col = i < nx ? ox[k] + i : i < nx + nu ? ou[k] + i - nx : -1;
        if (i < nx + nu && !sl && !su) { vl[col] = lo; vu[col] = hi; continue; }
        if (!isfinite(lo) && !isfinite(hi)) continue;
        if (col >= 0) Ad[row + (size_t)col * m] = 1;
        else { const int g = i - nx - nu, ng = P->ng[k]; for (int j = 0; j < nx; j++) Ad[row + (size_t)(ox[k] + j) * m] = P->C[k][g + j * ng];
               if (k < N) for (int j = 0; j < nu; j++) Ad[row + (size_t)(ou[k] + j) * m] = P->D[k][g + j * ng]; }
        rl[row] = lo; ru[row] = hi;
        if (sl) { Ad[row + (size_t)s * m] = 1; H[s + (size_t)s * n] = P->Zl[k][i]; c[s] = P->zl[k][i]; vl[s] = 0; s++; }
        if (su) { Ad[row + (size_t)s * m] = -1; H[s + (size_t)s * n] = P->Zu[k][i]; c[s] = P->zu[k][i]; vl[s] = 0; s++; }
        row++;
    }
    int *Hp = malloc(sizeof(int) * (n + 1)), *Hi = malloc(sizeof(int) * ((size_t)n * n + 1)), *Ap = malloc(sizeof(int) * (n + 1)), *Ai = malloc(sizeof(int) * ((size_t)m * n + 1));
    double *Hx = malloc(sizeof(double) * ((size_t)n * n + 1)), *Ax = malloc(sizeof(double) * ((size_t)m * n + 1));
    int nh = 0, na = 0; Hp[0] = Ap[0] = 0;
    for (int j = 0; j < n; j++) {
        for (int i = j; i < n; i++) if (H[i + (size_t)j * n] != 0) { Hi[nh] = i; Hx[nh++] = H[i + (size_t)j * n]; }
        for (int i = 0; i < m; i++) if (Ad[i + (size_t)j * m] != 0) { Ai[na] = i; Ax[na++] = Ad[i + (size_t)j * m]; }
        Hp[j + 1] = nh; Ap[j + 1] = na;
    }
    const char *opts[] = { "-qpipm", "-tol", "1e-10", "-q", "-qpmpc", "0" };
    void *qh = brisk_qp_create(n, m, Hp, Hi, Hx, c, 0.0, Ap, Ai, Ax, rl, ru, vl, vu, 6, opts);
    double *x = malloc(sizeof(double) * n), *y = malloc(sizeof(double) * (m + 1)), *z = malloc(sizeof(double) * n), info[9];
    int st = -9;
    if (qh) { brisk_qp_resolve_lean(qh, x, y, z, info); st = (int)info[0]; *obj = info[2]; for (int i = 0; i < P->nu[0]; i++) u0[i] = x[ou[0] + i]; if (xall) memcpy(xall, x, sizeof(double) * ou[0]); brisk_qp_destroy(qh); }
    free(H); free(Ad); free(c); free(rl); free(ru); free(vl); free(vu); free(Hp); free(Hi); free(Ap); free(Ai); free(Hx); free(Ax); free(x); free(y); free(z);
    return st;
}

static int fails = 0, checks = 0;
static double g_ekkt = 0;            /* the largest relative stationarity error in the inputs, over the solves checked */
static const char *g_route[3] = { "-mpcas", "-tol", "1e-10" };     /* the route under test (the interior-point method to 1e-10, as the reference) */
static int g_nr = 1;
static void check(int ok, const char *what) { checks++; if (!ok) { fails++; printf("  FAIL  %s\n", what); } }

/* the steps of one problem: each from a new x0; returns the largest relative differences of the objective and of u0 */
static void steps(void *h, const Prob *P, int nsteps, double *eobj, double *eu, int *nopt, int *its) {
    double x0[8], u0[8], ur[8], info[9], obj, xall[MAXN * 8 + 8];
    for (int t = 0; t < nsteps; t++) {
        for (int i = 0; i < P->nx[0]; i++) x0[i] = 1.5 * nrand();
        const int rc = brisk_mpc_solve(h, x0, u0, info);
        const int st = reference(P, x0, &obj, ur, xall);
        *its += (int)info[1];
        if (st != (int)info[0]) { printf("  status %d (brisk_mpc, rc %d) vs %d (the general QP solver)\n", (int)info[0], rc, st); fails++; continue; }
        if (st != 0) continue;
        (*nopt)++;
        const double d = fabs(info[2] - obj) / (1 + fabs(obj));
        if (d > *eobj) *eobj = d;
        for (int i = 0; i < P->nu[0]; i++) { const double e = fabs(u0[i] - ur[i]) / (1 + fabs(ur[i])); if (e > *eu) *eu = e; }
        /* the states from brisk_mpc_get against the reference's (the solution is unique: the Hessian is positive definite) */
        for (int k = 0; k <= P->N; k++) { double xk[8]; int o = 0; for (int j = 0; j < k; j++) o += P->nx[j];
            if (brisk_mpc_get(h, "x", k, xk)) { fails++; printf("  get x failed\n"); break; }
            for (int i = 0; i < P->nx[k]; i++) { const double e = fabs(xk[i] - xall[o + i]) / (1 + fabs(xall[o + i])); if (e > *eu) *eu = e; } }
        /* the multipliers (brisk_mpc_get "lam", "pi"): the stationarity in the inputs, R u + S x + r + B'pi - D'y - z = 0,
         * and each multiplier's sign: not negative at a lower side that is not the upper too, not positive likewise */
        for (int k = 0; k < P->N; k++) {
            const int nx = P->nx[k], nu = P->nu[k], ng = P->ng[k], nx1 = P->nx[k + 1];
            double xk[8], uk[8], lam[32], pi[8];
            if (k == 0) memcpy(xk, x0, sizeof(double) * nx); else brisk_mpc_get(h, "x", k, xk);
            if (brisk_mpc_get(h, "u", k, uk) || brisk_mpc_get(h, "lam", k, lam) || brisk_mpc_get(h, "pi", k, pi)) { fails++; printf("  get lam or pi failed\n"); break; }
            double sc = 1;
            for (int i = 0; i < nu; i++) {
                double a = P->r[k][i], m = fabs(a);
                for (int j = 0; j < nu; j++) { const double v = 0.5 * (P->R[k][i + j * nu] + P->R[k][j + i * nu]) * uk[j]; a += v; m = fmax(m, fabs(v)); }
                for (int j = 0; j < nx; j++) { const double v = P->S[k][i + j * nu] * xk[j]; a += v; m = fmax(m, fabs(v)); }
                for (int j = 0; j < nx1; j++) { const double v = P->B[k][j + i * nx1] * pi[j]; a += v; m = fmax(m, fabs(v)); }
                for (int g = 0; g < ng; g++) { const double v = P->D[k][g + i * ng] * lam[nx + nu + g]; a -= v; m = fmax(m, fabs(v)); }
                a -= lam[nx + i]; m = fmax(m, fabs(lam[nx + i]));
                sc = fmax(sc, m);
                const double e = fabs(a) / sc; if (e > g_ekkt) g_ekkt = e;
            }
        }
    }
}

/* (10 December 2026) the QP model's route through the MPC model (qpmpc.c): the problem written as a general QP, its variables
 * and rows in a random order, the initial state fixed by rows of one entry (coefficients a_i), each dynamics row scaled by a
 * factor d (sign included), the rows C x + D u as inequality rows; hard constraints only. G: the QP in CSC; pc[j]: the QP's
 * column of the natural variable j (x_0..x_N, then u_0..u_{N-1}); r0[i]: the row of x0_i, a0[i] its coefficient */
typedef struct { int n, m, *Hp, *Hi, *Ap, *Ai, *pc, *r0, *rd; double *Hx, *Ax, *c, *rl, *ru, *xl, *xu, *a0, *dd; int nd; } Gen;
static void gen_free(Gen *G) { free(G->Hp); free(G->Hi); free(G->Ap); free(G->Ai); free(G->pc); free(G->r0); free(G->rd); free(G->Hx); free(G->Ax); free(G->c); free(G->rl); free(G->ru); free(G->xl); free(G->xu); free(G->a0); free(G->dd); }
static void gen_form(const Prob *P, const double *x0, Gen *G) {
    const int N = P->N; int ox[MAXN + 2], ou[MAXN + 2]; ox[0] = 0;
    for (int k = 0; k <= N; k++) ox[k + 1] = ox[k] + P->nx[k];
    ou[0] = ox[N + 1]; for (int k = 0; k < N; k++) ou[k + 1] = ou[k] + P->nu[k];
    int m = P->nx[0]; for (int k = 0; k < N; k++) m += P->nx[k + 1]; for (int k = 0; k <= N; k++) m += P->ng[k];
    const int n = ou[N]; G->n = n; G->m = m;
    int *pc = malloc(sizeof(int) * n), *pr = malloc(sizeof(int) * m);
    for (int j = 0; j < n; j++) pc[j] = j; for (int i = 0; i < m; i++) pr[i] = i;
    for (int j = n - 1; j > 0; j--) { const int t = irand(0, j), v = pc[j]; pc[j] = pc[t]; pc[t] = v; }
    for (int i = m - 1; i > 0; i--) { const int t = irand(0, i), v = pr[i]; pr[i] = pr[t]; pr[t] = v; }
    double *H = calloc((size_t)n * n, sizeof(double)), *Ad = calloc((size_t)m * n + 1, sizeof(double));
    G->c = calloc(n, sizeof(double)); G->rl = malloc(sizeof(double) * (m + 1)); G->ru = malloc(sizeof(double) * (m + 1));
    G->xl = malloc(sizeof(double) * n); G->xu = malloc(sizeof(double) * n); G->pc = pc;
    G->r0 = malloc(sizeof(int) * P->nx[0]); G->a0 = malloc(sizeof(double) * P->nx[0]);
    G->rd = malloc(sizeof(int) * (m + 1)); G->dd = malloc(sizeof(double) * (m + 1)); G->nd = 0;
#define HH(i, j) H[pc[i] + (size_t)pc[j] * n]
#define AA(i, j) Ad[pr[i] + (size_t)pc[j] * m]
    for (int k = 0; k <= N; k++) {
        const int nx = P->nx[k], nu = P->nu[k];
        for (int i = 0; i < nx; i++) { G->c[pc[ox[k] + i]] = P->q[k][i]; G->xl[pc[ox[k] + i]] = P->xl[k][i]; G->xu[pc[ox[k] + i]] = P->xu[k][i];
                                       for (int j = 0; j < nx; j++) HH(ox[k] + i, ox[k] + j) = P->Q[k][i + j * nx]; }
        if (k < N) for (int i = 0; i < nu; i++) {
            G->c[pc[ou[k] + i]] = P->r[k][i]; G->xl[pc[ou[k] + i]] = P->ul[k][i]; G->xu[pc[ou[k] + i]] = P->uu[k][i];
            for (int j = 0; j < nu; j++) HH(ou[k] + i, ou[k] + j) = P->R[k][i + j * nu];
            for (int j = 0; j < nx; j++) { HH(ou[k] + i, ox[k] + j) = P->S[k][i + j * nu]; HH(ox[k] + j, ou[k] + i) = P->S[k][i + j * nu]; }
        }
    }
    int row = 0;
    for (int i = 0; i < P->nx[0]; i++, row++) { const double a = (urand() < 0.5 ? -1 : 1) * (0.5 + 1.5 * urand());
        AA(row, i) = a; G->rl[pr[row]] = G->ru[pr[row]] = a * x0[i]; G->r0[i] = pr[row]; G->a0[i] = a; }
    for (int k = 0; k < N; k++) {
        const int nx = P->nx[k], nx1 = P->nx[k + 1], nu = P->nu[k];
        for (int i = 0; i < nx1; i++, row++) {
            const double d = (urand() < 0.5 ? -1 : 1) * (0.5 + 2.5 * urand());
            AA(row, ox[k + 1] + i) = d;
            for (int j = 0; j < nx; j++) AA(row, ox[k] + j) -= d * P->A[k][i + j * nx1];
            for (int j = 0; j < nu; j++) AA(row, ou[k] + j) -= d * P->B[k][i + j * nx1];
            G->rl[pr[row]] = G->ru[pr[row]] = d * P->b[k][i]; G->rd[G->nd] = pr[row]; G->dd[G->nd++] = d;
        }
    }
    for (int k = 0; k <= N; k++) for (int g = 0; g < P->ng[k]; g++, row++) {
        const int ng = P->ng[k];
        for (int j = 0; j < P->nx[k]; j++) AA(row, ox[k] + j) = P->C[k][g + j * ng];
        if (k < N) for (int j = 0; j < P->nu[k]; j++) AA(row, ou[k] + j) = P->D[k][g + j * ng];
        G->rl[pr[row]] = P->gl[k][g]; G->ru[pr[row]] = P->gu[k][g];
    }
#undef HH
#undef AA
    G->Hp = malloc(sizeof(int) * (n + 1)); G->Hi = malloc(sizeof(int) * ((size_t)n * n + 1)); G->Ap = malloc(sizeof(int) * (n + 1)); G->Ai = malloc(sizeof(int) * ((size_t)m * n + 1));
    G->Hx = malloc(sizeof(double) * ((size_t)n * n + 1)); G->Ax = malloc(sizeof(double) * ((size_t)m * n + 1));
    int nh = 0, na = 0; G->Hp[0] = G->Ap[0] = 0;
    for (int j = 0; j < n; j++) {
        for (int i = j; i < n; i++) if (H[i + (size_t)j * n] != 0) { G->Hi[nh] = i; G->Hx[nh++] = H[i + (size_t)j * n]; }
        for (int i = 0; i < m; i++) if (Ad[i + (size_t)j * m] != 0) { G->Ai[na] = i; G->Ax[na++] = Ad[i + (size_t)j * m]; }
        G->Hp[j + 1] = nh; G->Ap[j + 1] = na;
    }
    free(H); free(Ad); free(pr);
}
/* the QP model on G with the options given; the steps (a new x0 and a new cost each) re-solved; the objectives, the solutions
 * and the info of every step into obj, X (n a step), inf (9 a step) */
static void gen_steps(Gen *G, const Prob *P, int nst, int nopt, const char *const *opts, double *obj, double *X, double *inf, unsigned long long seed) {
    void *h = brisk_qp_create(G->n, G->m, G->Hp, G->Hi, G->Hx, G->c, 0.0, G->Ap, G->Ai, G->Ax, G->rl, G->ru, G->xl, G->xu, nopt, opts);
    if (!h) { for (int t = 0; t < nst; t++) obj[t] = NAN; return; }
    double *y = malloc(sizeof(double) * (G->m + 1)), *z = malloc(sizeof(double) * G->n), *c = malloc(sizeof(double) * G->n), *rl = malloc(sizeof(double) * (G->m + 1)), *ru = malloc(sizeof(double) * (G->m + 1));
    memcpy(c, G->c, sizeof(double) * G->n); memcpy(rl, G->rl, sizeof(double) * G->m); memcpy(ru, G->ru, sizeof(double) * G->m);
    const unsigned long long rs0 = rs; rs = seed;
    for (int t = 0; t < nst; t++) {
        if (t > 0) {     /* a new x0 and a new reference */
            for (int i = 0; i < P->nx[0]; i++) rl[G->r0[i]] = ru[G->r0[i]] = G->a0[i] * (0.8 * (urand() - 0.5));
            for (int j = 0; j < G->n; j++) c[j] = G->c[j] + 0.2 * nrand();
        }
        brisk_qp_update_resolve(h, c, NULL, NULL, rl, ru, X + (size_t)t * G->n, y, z, inf + 9 * t);
        obj[t] = inf[9 * t] == 0 ? inf[9 * t + 2] : NAN;
    }
    rs = rs0;
    free(y); free(z); free(c); free(rl); free(ru);
    brisk_qp_destroy(h);
}

/* (10 December 2026) the reproducibility test's part for the MPC model (tools/repro_suite.sh; CLAUDE.md, "Reproducible
 * results"): `mpc_test repro` prints one hash for each stream of 8 steps (status, iterations, objective, u0 and every
 * stage's x): two problems of the same dimensions alternated in one process, three rounds, through the condensed
 * active-set method, the stage-wise method, the automatic choice and the QP model's route (the problem as a general QP).
 * The suite runs it at 1, 2 and all threads and compares the lines */
static unsigned long long fnv(unsigned long long h, const void *p, size_t n) { const unsigned char *c = p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ULL; } return h; }
static unsigned long long repro_stream(const Prob *P, const char *route) {
    const char *opts[3] = { route, "-tol", "1e-8" };
    void *h = brisk_mpc_create(P->N, P->nx, P->nu, P->ng, 3, opts);
    if (!h || load(h, P)) { if (h) brisk_mpc_destroy(h); return 0; }
    unsigned long long H = 1469598103934665603ULL; const unsigned long long rs0 = rs; rs = 12345;
    double x0[8], u0[8], info[9], v[8];
    for (int t = 0; t < 8; t++) {
        for (int i = 0; i < P->nx[0]; i++) x0[i] = 1.5 * nrand();
        brisk_mpc_solve(h, x0, u0, info);
        H = fnv(H, info, sizeof(double) * 3); H = fnv(H, u0, sizeof(double) * P->nu[0]);
        for (int k = 0; k <= P->N; k++) if (!brisk_mpc_get(h, "x", k, v)) H = fnv(H, v, sizeof(double) * P->nx[k]);
    }
    rs = rs0; brisk_mpc_destroy(h); return H;
}
static int repro_main(void) {
    Prob P[2];
    rs = 777; rand_prob(&P[0], 10, 0, 0.5, 1); rs = 777; rand_prob(&P[1], 10, 0, 0.5, 1);
    rs = 999; for (int k = 0; k <= P[1].N; k++) { for (int i = 0; i < P[1].nx[k]; i++) P[1].q[k][i] += nrand(); if (k < P[1].N) for (int i = 0; i < P[1].nu[k]; i++) P[1].r[k][i] += nrand(); }
    const char *routes[3] = { "-mpcas", "-mpcipm", "-q" };
    Gen G[2]; double x0[8];
    for (int p = 0; p < 2; p++) { for (int i = 0; i < P[p].nx[0]; i++) x0[i] = 0.3; gen_form(&P[p], x0, &G[p]); }
    const char *oa[] = { "-qpauto", "-tol", "1e-9", "-q" };
    for (int round = 0; round < 3; round++) {
        for (int r = 0; r < 3; r++) for (int p = 0; p < 2; p++) printf("mpc problem %d %s %016llx\n", p, routes[r], repro_stream(&P[p], routes[r]));
        for (int p = 0; p < 2; p++) {
            double *X = malloc(sizeof(double) * G[p].n * 6), o[8], in[9 * 8];
            gen_steps(&G[p], &P[p], 6, 4, oa, o, X, in, 4242);
            unsigned long long H = fnv(1469598103934665603ULL, X, sizeof(double) * G[p].n * 6);
            for (int t = 0; t < 6; t++) { H = fnv(H, in + 9 * t, sizeof(double) * 6); H = fnv(H, in + 9 * t + 7, sizeof(double) * 2); }   /* (not info[6], the time) */
            printf("mpc problem %d the QP model's route %016llx\n", p, H); free(X);
        }
    }
    for (int p = 0; p < 2; p++) { gen_free(&G[p]); free_prob(&P[p]); }
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "repro")) return repro_main();
    printf("brisk_mpc against the general QP solver on the same problems in all their variables\n");
    const double tol = 1e-6;
    for (int route = 0; route < 3; route++) {
    g_route[0] = route == 1 ? "-mpcipm" : route == 0 ? "-mpcas" : "-q"; g_nr = route == 0 ? 1 : 3;      /* (the automatic choice may take the interior-point method: its tolerance as the reference's) */
    printf(" %s\n", route == 1 ? "the stage-wise interior-point method, the Newton systems by the Riccati recursion (-mpcipm)" : route == 0 ? "the condensed QP by the active-set method (-mpcas)" : "the automatic choice");
    rs = 88172645463325252ULL;
    /* 1. random problems: fixed and stage-varying dimensions, with and without soft constraints and cross terms */
    for (int pass = 0; pass < 4; pass++) {
        const int tv = pass & 1, withS = pass >> 1;
        double eobj = 0, eu = 0; int nopt = 0, its = 0, nst = 0;
        for (int p = 0; p < 25; p++) {
            Prob P; rand_prob(&P, irand(2, 12), tv, p % 3 == 0 ? 0.0 : 0.5, withS);
            void *h = brisk_mpc_create(P.N, P.nx, P.nu, P.ng, g_nr, g_route);
            if (!h || load(h, &P)) { check(0, "create and set"); free_prob(&P); continue; }
            steps(h, &P, 6, &eobj, &eu, &nopt, &its); nst += 6;
            brisk_mpc_destroy(h); free_prob(&P);
        }
        printf("  %s dimensions, %s cross terms: %d steps (%d optimal), %.1f iterations a step; largest relative "
               "difference: objective %.1e, inputs and states %.1e; stationarity in the inputs %.1e\n", tv ? "stage-varying" : "fixed", withS ? "with" : "without",
               nst, nopt, (double)its / nst, eobj, eu, g_ekkt);
        check(eobj < tol && eu < 1e-5, "random problems agree with the general QP solver");
        check(g_ekkt < 1e-6, "the multipliers meet the stationarity in the inputs"); g_ekkt = 0;
    }
    /* 2. changes between steps: a reference (q), a bound (vectors only), a matrix (condensing redone), a bound made
     *    infinite (the pattern changes), soft weights changed; the k = -1 form */
    {   Prob P; rand_prob(&P, 8, 0, 0.5, 1);
        void *h = brisk_mpc_create(P.N, P.nx, P.nu, P.ng, g_nr, g_route);
        check(h && !load(h, &P), "create and set (changes)");
        double eobj = 0, eu = 0; int nopt = 0, its = 0;
        steps(h, &P, 3, &eobj, &eu, &nopt, &its);
        for (int k = 0; k <= P.N; k++) for (int i = 0; i < P.nx[k]; i++) P.q[k][i] = 0.7 * nrand();
        for (int k = 0; k <= P.N; k++) brisk_mpc_set(h, "q", k, P.q[k]);
        steps(h, &P, 3, &eobj, &eu, &nopt, &its);
        /* the k = -2 form: every stage's q in one call, stacked; a refused call (a NaN) changes nothing */
        {   int tot = 0; for (int k = 0; k <= P.N; k++) tot += P.nx[k];
            double *qs = vec(tot); int o = 0;
            for (int k = 0; k <= P.N; k++) for (int i = 0; i < P.nx[k]; i++) { P.q[k][i] = 0.5 * nrand(); qs[o++] = P.q[k][i]; }
            check(!brisk_mpc_set(h, "q", -2, qs), "set q at every stage, stacked (k = -2)");
            steps(h, &P, 3, &eobj, &eu, &nopt, &its);
            qs[tot - 1] = NAN; check(brisk_mpc_set(h, "q", -2, qs) == 2, "a stacked NaN is refused");
            free(qs);
        }
        P.uu[2][0] = 0.3; brisk_mpc_set(h, "uu", 2, P.uu[2]);
        steps(h, &P, 3, &eobj, &eu, &nopt, &its);
        P.A[3][0] += 0.2; brisk_mpc_set(h, "A", 3, P.A[3]);
        steps(h, &P, 3, &eobj, &eu, &nopt, &its);
        /* a time-varying model: a matrix changed before every step (the stage-wise method keeps its build and its warm
         * start; the automatic choice takes it) */
        for (int t = 0; t < 6; t++) { P.A[2][1] += 0.03; P.B[4][0] -= 0.02; brisk_mpc_set(h, "A", 2, P.A[2]); brisk_mpc_set(h, "B", 4, P.B[4]); steps(h, &P, 1, &eobj, &eu, &nopt, &its); }
        P.xu[4][0] = INFINITY; P.xl[4][1] = -INFINITY; brisk_mpc_set(h, "xu", 4, P.xu[4]); brisk_mpc_set(h, "xl", 4, P.xl[4]);
        steps(h, &P, 3, &eobj, &eu, &nopt, &its);
        for (int i = 0; i < P.nx[5] + P.nu[5] + P.ng[5]; i++) { P.zl[5][i] = 20; P.Zu[5][i] = 0.5; }
        brisk_mpc_set(h, "zl", 5, P.zl[5]); brisk_mpc_set(h, "Zu", 5, P.Zu[5]);
        steps(h, &P, 3, &eobj, &eu, &nopt, &its);
        /* the k = -1 form: S zero and R the same at every stage (the stage Hessians stay positive semidefinite) */
        const int nu = P.nu[0], nx = P.nx[0]; double *R = vec(nu * nu), *S = vec(nu * nx); for (int i = 0; i < nu; i++) R[i + i * nu] = 2.0;
        check(!brisk_mpc_set(h, "S", -1, S) && !brisk_mpc_set(h, "R", -1, R), "set S and R at every stage");
        for (int k = 0; k < P.N; k++) { memcpy(P.R[k], R, sizeof(double) * nu * nu); memcpy(P.S[k], S, sizeof(double) * nu * nx); }
        free(S);
        steps(h, &P, 3, &eobj, &eu, &nopt, &its);
        free(R);
        printf("  changes between steps: %d steps optimal; largest relative difference: objective %.1e, inputs and states %.1e\n", nopt, eobj, eu);
        check(eobj < tol && eu < 1e-5, "changes between steps agree with the general QP solver");
        /* the argument checks */
        double bad[64]; for (int i = 0; i < 64; i++) bad[i] = 0;
        check(brisk_mpc_set(h, "Y", 0, bad) == 1, "an unknown field is refused");
        check(brisk_mpc_set(h, "A", P.N, bad) == 1, "A at the end stage is refused");
        check(brisk_mpc_set(h, "Q", P.N + 1, bad) == 1, "a stage beyond N is refused");
        bad[0] = NAN; check(brisk_mpc_set(h, "q", 0, bad) == 2, "a NaN is refused");
        bad[0] = INFINITY; check(brisk_mpc_set(h, "Q", 0, bad) == 2, "an infinite matrix entry is refused");
        bad[0] = -1; check(brisk_mpc_set(h, "zl", 0, bad) == 2, "a negative weight is refused");
        bad[0] = INFINITY; check(brisk_mpc_set(h, "xu", 1, bad) == 0, "an infinite bound is accepted");
        brisk_mpc_destroy(h); free_prob(&P);
    }
    }
    /* 4. (10 December 2026) the QP model's route through the MPC model: the problem as a general QP in a random order, solved
     *    by the route (-qpipm: the stage-wise method; -qpauto: the automatic choice) and by the general method (-qpmpc 0) */
    printf(" the QP model on the problem written as a general QP (variables and rows in a random order, scaled rows)\n");
    for (int pass = 0; pass < 4; pass++) {
        const int tv = pass & 1, withS = pass >> 1; const int nst = 5;
        double eobj = 0, ex = 0, eerr = 0; int nsol = 0, nric = 0, nall = 0, nipm = 0;
        for (int p = 0; p < 15; p++) {
            Prob P; rand_prob(&P, irand(2, 12), tv, 0.0, withS);
            for (int k = 0; k <= P.N; k++) {      /* (hard constraints only: bounds wider, so that most steps are feasible) */
                for (int i = 0; i < P.nx[k]; i++) { P.xl[k][i] *= 4; P.xu[k][i] *= 4; }
                for (int i = 0; i < P.ng[k]; i++) { P.gl[k][i] *= 4; P.gu[k][i] *= 4; } }
            double x0[8]; for (int i = 0; i < P.nx[0]; i++) x0[i] = 0.8 * (urand() - 0.5);
            Gen G; gen_form(&P, x0, &G);
            const char *og[] = { "-qpipm", "-tol", "1e-10", "-q", "-qpmpc", "0" }, *oi[] = { "-qpipm", "-tol", "1e-9", "-q" }, *oa[] = { "-qpauto", "-tol", "1e-9", "-q" };
            double *X0 = malloc(sizeof(double) * G.n * nst), *X1 = malloc(sizeof(double) * G.n * nst), o0[8], o1[8], i0[9 * 8], i1[9 * 8];
            const unsigned long long sd = rs;
            gen_steps(&G, &P, nst, 6, og, o0, X0, i0, sd);
            for (int r = 0; r < 2; r++) {
                gen_steps(&G, &P, nst, 4, r ? oa : oi, o1, X1, i1, sd);
                for (int t = 0; t < nst; t++) {
                    nall++;
                    if (!(o0[t] == o0[t])) continue;          /* (the reference not optimal: an infeasible step) */
                    if (!(o1[t] == o1[t])) { eobj = INFINITY; continue; }
                    nsol++; if (!r) { nipm++; if (i1[9 * t + 7] == 5) nric++; else if (getenv("MPCTEST_DBG")) printf("    [problem %d step %d: method %g, iterations %g]\n", p, t, i1[9 * t + 7], i1[9 * t + 1]); }
                    eobj = fmax(eobj, fabs(o1[t] - o0[t]) / (1 + fabs(o0[t])));
                    for (int j = 0; j < G.n; j++) ex = fmax(ex, fabs(X1[(size_t)t * G.n + j] - X0[(size_t)t * G.n + j]) / (1 + fabs(X0[(size_t)t * G.n + j])));
                    eerr = fmax(eerr, fmax(i1[9 * t + 3], fmax(i1[9 * t + 4], i1[9 * t + 5])));
                }
            }
            free(X0); free(X1); gen_free(&G); free_prob(&P);
        }
        printf("  %s dimensions, %s cross terms: %d solves (%d optimal; %d of the %d interior-point ones by the stage-wise method); largest "
               "relative difference: objective %.1e, solution %.1e; largest error on the QP as given %.1e\n", tv ? "stage-varying" : "fixed", withS ? "with" : "without",
               nall, nsol, nric, nipm, eobj, ex, eerr);
        check(eobj < 1e-6 && ex < 1e-4, "the route agrees with the general method");
        check(eerr < 1e-8, "the route's solutions meet the tolerance on the QP as given (primal, dual with the multipliers recovered, gap)");
        check(nric * 10 >= nipm * 9, "the route is taken (the stage-wise method on the interior-point solves)");
    }
    /* 3. stage-varying dimensions with k = -1: refused when the sizes differ */
    {   int nx[3] = { 2, 3, 2 }, nu[2] = { 1, 2 };
        void *h = brisk_mpc_create(2, nx, nu, NULL, 0, NULL);
        double v[8] = { 0 };
        check(h && brisk_mpc_set(h, "q", -1, v) == 1, "k = -1 refused when the stages' sizes differ");
        int r = 0, c = 0;
        check(h && !brisk_mpc_size(h, "q", -2, &r, &c) && r == 7 && c == 1 && !brisk_mpc_set(h, "q", -2, v), "k = -2 takes every stage's size");
        const char *badopt[] = { "-nonsense" };
        check(!brisk_mpc_create(2, nx, nu, NULL, 1, badopt), "an unknown option is refused");
        brisk_mpc_destroy(h);
    }
    printf("mpc_test: %d checks, %s\n", checks, fails ? "FAILURES" : "all passed");
    return fails != 0;
}
