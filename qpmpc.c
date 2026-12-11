/* qpmpc.c (10 December 2026, the QP developer; plan items 8 and 9, bench/qp_r10/PLAN.md): the QP model's route through the
 * MPC model (mpc.c) for a QP written as a linear model predictive control problem.
 *
 * The owner, 9 December 2026: "Can the general QP be updated such that it makes use of the Riccati recursion in the same
 * way as the MPC IPM?". A receding-horizon controller is often given to a QP solver in its sparse form: the states and
 * inputs of every stage as variables, the initial state fixed by equality rows of one entry each, the dynamics as equality
 * rows, a cost and constraints stage by stage. The MPC model solves that problem with methods made for it (the condensed
 * active-set method and the stage-wise interior-point method of the Riccati recursion, chosen by their work); here the QP
 * model recognizes the form once, builds an MPC model from it, and solves every step through it: no presolve, no symbolic
 * analysis, the MPC model's own warm start. The result (x, y, z) is returned on the QP as given and its errors are measured
 * there; a step that the MPC model does not solve to the tolerance is solved by the general method.
 *
 * The form recognized (the order of the variables and of the rows is free):
 *   - the initial state: equality rows of one entry, a_i x_j = b_i, each fixing a variable of its own (stage 0's states);
 *   - the dynamics: every other equality row joins the states of a stage k, the inputs of stage k and one state of stage
 *     k + 1 (its head, which enters no other row of stage k): d x_{k+1,i} + a'x_k + e'u_k = b, i.e. the row of
 *     x_{k+1} = A_k x_k + B_k u_k + b_k with A_k's row -a/d, B_k's -e/d, b_k's entry b/d. The stages are found from the
 *     initial state forwards: stage k's dynamics rows are the equality rows that touch its states; their other variables
 *     are the next states (the heads) and stage k's inputs (a variable in two of the rows, or in no later row, is an input);
 *   - the cost: H joins only variables of the same stage (Q_k, S_k, R_k);
 *   - the inequality rows: each within one stage (C_k x_k + D_k u_k); a variable in no equality row joins the stage of
 *     the variables it shares a row or a Hessian entry with, as an input (the end stage has no inputs: no such variable);
 *   - the bounds of every variable: the states' and the inputs' bounds (those of stage 0's states only checked: x0 must
 *     lie within them).
 * Anything else (a row across stages, a dynamics row without a head of its own, an equality row within one stage, ...)
 * leaves the QP to the general method.
 *
 * Multipliers (the QP's convention: H x + c - A'y - z = 0): a dynamics row's y is the MPC model's pi (the multiplier of
 * x_{k+1} - A_k x_k - B_k u_k = b_k) over d; a constraint's y or z is the MPC model's lam; an initial-state row's y is
 * stage 0's stationarity, (H x + c - A'y)_j / a_i over the other rows. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qp.h"

void *brisk_mpc_create(int N, const int *nx, const int *nu, const int *ng, int nopt, const char *const *opts);
int brisk_mpc_set(void *h, const char *field, int k, const double *v);
int brisk_mpc_solve(void *h, const double *x0, double *u0, double *info);
int brisk_mpc_get(void *h, const char *field, int k, double *v);
void brisk_mpc_destroy(void *h);
void qp_hmul(const QpProb *P, const double *x, double *y);      /* (qp.c: y = H x from the lower triangle) */

typedef struct QpMpc {
    void *M;
    int N, n, m, nx0, sx, su, sg;  /* sx, su, sg: the states, inputs and rows of all stages */
    int *nx, *nu, *ng;             /* N + 1 */
    int *ox, *ou, *og, *oc;        /* the stacked offsets of the stages' states, inputs, rows, constraints (N + 2) */
    int *xv, *uv, *gr;             /* the QP's column of each stacked state and input, the QP's row of each stacked row */
    int *dr; double *dd;           /* the dynamics row (and its head's coefficient) of each stacked state of stages 1..N */
    int *r0; double *a0;           /* the initial state's rows and coefficients (nx0) */
    double *v[9];                  /* the vectors as last set: q, r, b, xl, xu, ul, uu, gl, gu */
    double *t, *x0, *rx, *ru, *rl, *rp, *hx;    /* scratch; the solution's states, inputs, multipliers; H x */
    int *iw; double *w;            /* the errors' work (qp_errors_hx) */
    int set;                       /* the vectors were set once */
} QpMpc;

static const char *const g_vf[9] = { "q", "r", "b", "xl", "xu", "ul", "uu", "gl", "gu" };
static int fin(double v) { return fabs(v) < QP_INF; }

void qpmpc_free(QpMpc *W) {
    if (!W) return;
    if (W->M) brisk_mpc_destroy(W->M);
    free(W->nx); free(W->nu); free(W->ng); free(W->ox); free(W->ou); free(W->og); free(W->oc);
    free(W->xv); free(W->uv); free(W->gr); free(W->dr); free(W->dd); free(W->r0); free(W->a0);
    for (int f = 0; f < 9; f++) free(W->v[f]);
    free(W->t); free(W->x0); free(W->rx); free(W->ru); free(W->rl); free(W->rp); free(W->hx);
    free(W->w); free(W->iw);
    free(W);
}

/* the form of P recognized: an MPC model built from it (options: the QP model's tolerance, iteration and time limits;
 * ipm: the stage-wise interior-point method asked for); NULL when P is not of the form */
QpMpc *qpmpc_detect(const QpProb *P, const QpOpts *o, int ipm) {
    const int n = P->n, m = P->m;
    if (n < 2 || m < 1 || P->nqc > 0) return NULL;
    const int nz = P->Ap[n];
    /* the initial state's rows first: without them the form does not apply, and nothing else is spent */
    int any = 0;
    for (int j = 0; j < n && !any; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1] && !any; p++) { const int i = P->Ai[p]; any = P->rl[i] == P->ru[i] && fin(P->rl[i]); }
    if (!any) return NULL;
    int *Rp = calloc((size_t)m + 1, sizeof(int)), *Ri = malloc(sizeof(int) * ((size_t)nz + 1)); double *Rx = malloc(sizeof(double) * ((size_t)nz + 1));
    int *st = malloc(sizeof(int) * (size_t)n), *kd = malloc(sizeof(int) * (size_t)n), *x0r = malloc(sizeof(int) * (size_t)n);
    int *rs = malloc(sizeof(int) * (size_t)m), *rh = malloc(sizeof(int) * (size_t)m), *cnt = calloc((size_t)n, sizeof(int)), *lat = calloc((size_t)n, sizeof(int));
    int *cur = malloc(sizeof(int) * (size_t)n), *nxt = malloc(sizeof(int) * (size_t)n), *D = malloc(sizeof(int) * (size_t)m), *Wl = malloc(sizeof(int) * (size_t)n);
    unsigned char *eq = malloc((size_t)m + 1);
    QpMpc *W = NULL; int ok = 0, N = 0;
    if (!Rp || !Ri || !Rx || !st || !kd || !x0r || !rs || !rh || !cnt || !lat || !cur || !nxt || !D || !Wl || !eq) goto done;
    for (int p = 0; p < nz; p++) Rp[P->Ai[p] + 1]++;
    for (int i = 0; i < m; i++) Rp[i + 1] += Rp[i];
    {   int *pos = malloc(sizeof(int) * ((size_t)m + 1)); if (!pos) goto done;
        memcpy(pos, Rp, sizeof(int) * (size_t)m);
        for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int q = pos[P->Ai[p]]++; Ri[q] = j; Rx[q] = P->Ax[p]; }
        free(pos); }
    for (int i = 0; i < m; i++) { eq[i] = P->rl[i] == P->ru[i] && fin(P->rl[i]); rs[i] = -1; rh[i] = -1; }
    for (int j = 0; j < n; j++) { st[j] = -1; kd[j] = -1; x0r[j] = -1; }
    /* stage 0's states: the variables fixed by equality rows of one entry (rs = -2) */
    int ncur = 0;
    for (int i = 0; i < m; i++) if (eq[i] && Rp[i + 1] - Rp[i] == 1) {
        const int j = Ri[Rp[i]];
        if (Rx[Rp[i]] == 0 || x0r[j] >= 0) goto done;
        x0r[j] = i; st[j] = 0; kd[j] = 0; rs[i] = -2;
    }
    for (int j = 0; j < n; j++) if (x0r[j] >= 0) cur[ncur++] = j;
    if (!ncur) goto done;
    /* the stages forwards */
    for (int k = 0;; k++) {
        if (k > n) goto done;
        int nd = 0;
        for (int t = 0; t < ncur; t++) { const int j = cur[t]; for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { const int i = P->Ai[p]; if (eq[i] && rs[i] == -1) { rs[i] = k; D[nd++] = i; } } }
        if (!nd) { N = k; break; }
        int nw = 0;
        for (int t = 0; t < nd; t++) { const int i = D[t];
            for (int q = Rp[i]; q < Rp[i + 1]; q++) { const int j = Ri[q];
                if (st[j] == -1) { if (cnt[j]++ == 0) Wl[nw++] = j; }
                else if (st[j] != k || kd[j] != 0) goto done; } }
        for (int t = 0; t < nw; t++) { const int j = Wl[t]; lat[j] = 0;
            for (int p = P->Ap[j]; p < P->Ap[j + 1] && !lat[j]; p++) { const int i = P->Ai[p]; lat[j] = eq[i] && rs[i] == -1; } }
        int nn = 0;
        for (int t = 0; t < nd; t++) { const int i = D[t]; int nl = 0, nc = 0, hl = -1, hc = -1;
            for (int q = Rp[i]; q < Rp[i + 1]; q++) { const int j = Ri[q];
                if (st[j] != -1 || cnt[j] != 1 || Rx[q] == 0) continue;
                nc++; if (j > hc) hc = j;
                if (lat[j]) { nl++; hl = j; } }
            if (nl > 1 || nc == 0) goto done;
            const int h = nl == 1 ? hl : hc;
            rh[i] = h; st[h] = k + 1; kd[h] = 0; nxt[nn++] = h; }
        for (int t = 0; t < nw; t++) { const int j = Wl[t]; cnt[j] = 0;
            if (st[j] == -1) { if (lat[j]) goto done; st[j] = k; kd[j] = 1; } }
        /* (the next stage's states in the order of the columns) */
        ncur = 0;
        for (int t = 0; t < nn; t++) cur[ncur++] = nxt[t];
        for (int a = 1; a < ncur; a++) { const int v = cur[a]; int b = a - 1; while (b >= 0 && cur[b] > v) { cur[b + 1] = cur[b]; b--; } cur[b + 1] = v; }
    }
    if (N < 1) goto done;
    for (int i = 0; i < m; i++) if (eq[i] && rs[i] == -1) goto done;      /* (an equality row the stages did not reach) */
    /* the variables in no equality row: the stage of the variables they share an inequality row or a Hessian entry with */
    for (int pass = 0, chg = 1; chg && pass < 4; pass++) {
        chg = 0;
        for (int i = 0; i < m; i++) { if (eq[i]) continue; int s = -1;
            for (int q = Rp[i]; q < Rp[i + 1]; q++) if (st[Ri[q]] >= 0) { s = st[Ri[q]]; break; }
            if (s < 0) continue;
            for (int q = Rp[i]; q < Rp[i + 1]; q++) if (st[Ri[q]] == -1) { if (s >= N) goto done; st[Ri[q]] = s; kd[Ri[q]] = 1; chg = 1; } }
        if (P->Hp) for (int j = 0; j < n; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) { const int i = P->Hi[p];
            if ((st[i] >= 0) == (st[j] >= 0)) continue;
            const int s = st[i] >= 0 ? st[i] : st[j], u = st[i] >= 0 ? j : i;
            if (s >= N) goto done;
            st[u] = s; kd[u] = 1; chg = 1; }
    }
    for (int j = 0; j < n; j++) if (st[j] == -1) { st[j] = 0; kd[j] = 1; }    /* (alone: a cost and bounds of its own) */
    /* the cost and the inequality rows within a stage */
    if (P->Hp) for (int j = 0; j < n; j++) for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) if (P->Hx[p] != 0 && st[P->Hi[p]] != st[j]) goto done;
    for (int i = 0; i < m; i++) { if (eq[i]) continue;
        if (Rp[i + 1] == Rp[i]) goto done;
        const int s = st[Ri[Rp[i]]];
        for (int q = Rp[i]; q < Rp[i + 1]; q++) if (st[Ri[q]] != s && Rx[q] != 0) goto done;
        rs[i] = s; }
    /* the MPC model */
    if (!(W = calloc(1, sizeof *W))) goto done;
    W->N = N; W->n = n; W->m = m;
    W->nx = calloc((size_t)N + 1, sizeof(int)); W->nu = calloc((size_t)N + 1, sizeof(int)); W->ng = calloc((size_t)N + 1, sizeof(int));
    W->ox = calloc((size_t)N + 2, sizeof(int)); W->ou = calloc((size_t)N + 2, sizeof(int)); W->og = calloc((size_t)N + 2, sizeof(int)); W->oc = calloc((size_t)N + 2, sizeof(int));
    if (!W->nx || !W->nu || !W->ng || !W->ox || !W->ou || !W->og || !W->oc) goto done;
    for (int j = 0; j < n; j++) { if (kd[j] == 0) W->nx[st[j]]++; else W->nu[st[j]]++; }
    for (int i = 0; i < m; i++) if (!eq[i]) W->ng[rs[i]]++;
    if (W->nu[N] > 0) goto done;
    for (int k = 0; k <= N; k++) { W->ox[k + 1] = W->ox[k] + W->nx[k]; W->ou[k + 1] = W->ou[k] + W->nu[k]; W->og[k + 1] = W->og[k] + W->ng[k];
                                   W->oc[k + 1] = W->oc[k] + W->nx[k] + W->nu[k] + W->ng[k]; }
    W->nx0 = W->nx[0]; W->sx = W->ox[N + 1]; W->su = W->ou[N + 1]; W->sg = W->og[N + 1];
    const int sx = W->sx, su = W->su, sg = W->sg;
    W->xv = malloc(sizeof(int) * ((size_t)sx + 1)); W->uv = malloc(sizeof(int) * ((size_t)su + 1)); W->gr = malloc(sizeof(int) * ((size_t)sg + 1));
    W->dr = malloc(sizeof(int) * ((size_t)sx + 1)); W->dd = malloc(sizeof(double) * ((size_t)sx + 1));
    W->r0 = malloc(sizeof(int) * ((size_t)W->nx0 + 1)); W->a0 = malloc(sizeof(double) * ((size_t)W->nx0 + 1));
    if (!W->xv || !W->uv || !W->gr || !W->dr || !W->dd || !W->r0 || !W->a0) goto done;
    /* the stacked order: within a stage, the order of the columns (of the rows); loc: a variable's index within its stage */
    int *loc = cnt;     /* (cnt is zero again: reused) */
    {   int *fx = calloc((size_t)N + 1, sizeof(int)), *fu = calloc((size_t)N + 1, sizeof(int)), *fg = calloc((size_t)N + 1, sizeof(int));
        if (!fx || !fu || !fg) { free(fx); free(fu); free(fg); goto done; }
        for (int j = 0; j < n; j++) { const int k = st[j];
            if (kd[j] == 0) { loc[j] = fx[k]; W->xv[W->ox[k] + fx[k]++] = j; } else { loc[j] = fu[k]; W->uv[W->ou[k] + fu[k]++] = j; } }
        for (int i = 0; i < m; i++) if (!eq[i]) { const int k = rs[i]; W->gr[W->og[k] + fg[k]++] = i; }
        free(fx); free(fu); free(fg); }
    for (int i = 0; i < m; i++) if (eq[i] && rs[i] >= 0) { const int h = rh[i], t = W->ox[st[h]] + loc[h];
        W->dr[t] = i; W->dd[t] = 0; for (int q = Rp[i]; q < Rp[i + 1]; q++) if (Ri[q] == h) W->dd[t] = Rx[q]; }
    for (int t = 0; t < W->nx0; t++) { const int j = W->xv[t], i = x0r[j]; W->r0[t] = i; W->a0[t] = Rx[Rp[i]]; }
    {   const char *op[12]; char s1[32], s2[32], s3[32]; int no = 0;
        snprintf(s1, sizeof s1, "%.17g", o->tol > 0 ? o->tol : 1e-8); op[no++] = "-tol"; op[no++] = s1;
        if (o->maxit > 0) { snprintf(s2, sizeof s2, "%d", o->maxit); op[no++] = "-maxit"; op[no++] = s2; }
        if (o->timelimit > 0) { snprintf(s3, sizeof s3, "%.17g", o->timelimit); op[no++] = "-timelimit"; op[no++] = s3; }
        if (ipm) op[no++] = "-mpcipm";
        op[no++] = "-mpcgaprel";      /* (the stage-wise method stops on the QP solver's gap measure) */
        op[no++] = "-q";
        W->M = brisk_mpc_create(N, W->nx, W->nu, W->ng, no, op); }
    if (!W->M) goto done;
    /* the matrices, stage by stage (dense, by columns) */
    {   size_t mx = 1;
        for (int k = 0; k <= N; k++) { const size_t a = W->nx[k], b = W->nu[k], c = W->ng[k], d = k < N ? W->nx[k + 1] : 0;
            const size_t s = a * a > b * b ? a * a : b * b, s2 = d * (a > b ? a : b), s3 = c * (a > b ? a : b);
            const size_t s4 = a * b, t1 = s > s2 ? s : s2, t2 = s3 > s4 ? s3 : s4, t = t1 > t2 ? t1 : t2;
            if (t > mx) mx = t; }
        double *T = malloc(sizeof(double) * mx);
        if (!T) goto done;
        int bad = 0;
        for (int k = 0; k <= N && !bad; k++) {
            const int a = W->nx[k], b = W->nu[k], c = W->ng[k];
            /* Q_k, S_k, R_k from H's lower triangle */
            for (int f = 0; f < 3 && !bad; f++) {
                if (f > 0 && k == N) break;
                const int r = f == 0 ? a : b, cc = f == 2 ? b : a;
                memset(T, 0, sizeof(double) * (size_t)r * (size_t)cc);
                if (P->Hp) for (int t = 0; t < (f == 0 ? a : b); t++) {
                    const int j = f == 0 ? W->xv[W->ox[k] + t] : W->uv[W->ou[k] + t];
                    for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) { const int i = P->Hi[p]; const double v = P->Hx[p];
                        if (st[i] != k) continue;      /* (an explicit zero across stages) */
                        if (f == 0 && kd[i] == 0) { T[loc[i] + (size_t)a * loc[j]] += v; if (i != j) T[loc[j] + (size_t)a * loc[i]] += v; }
                        else if (f == 2 && kd[i] == 1) { T[loc[i] + (size_t)b * loc[j]] += v; if (i != j) T[loc[j] + (size_t)b * loc[i]] += v; } }
                }
                if (f == 1 && P->Hp) for (int t = 0; t < a + b; t++) {    /* S_k (nu x nx): the entries between a state and an input */
                    const int j = t < a ? W->xv[W->ox[k] + t] : W->uv[W->ou[k] + t - a];
                    for (int p = P->Hp[j]; p < P->Hp[j + 1]; p++) { const int i = P->Hi[p]; const double v = P->Hx[p];
                        if (kd[i] == kd[j] || st[i] != k) continue;
                        const int iu = kd[i] == 1 ? i : j, ix = kd[i] == 1 ? j : i;
                        T[loc[iu] + (size_t)b * loc[ix]] += v; }
                }
                if (r * cc > 0) bad |= brisk_mpc_set(W->M, f == 0 ? "Q" : f == 1 ? "S" : "R", k, T) != 0;
            }
            /* A_k, B_k from the dynamics rows */
            if (k < N) for (int f = 0; f < 2 && !bad; f++) {
                const int d = W->nx[k + 1], cc = f == 0 ? a : b;
                memset(T, 0, sizeof(double) * (size_t)d * (size_t)cc);
                for (int t = 0; t < d; t++) { const int i = W->dr[W->ox[k + 1] + t]; const double dv = W->dd[W->ox[k + 1] + t];
                    for (int q = Rp[i]; q < Rp[i + 1]; q++) { const int j = Ri[q];
                        if (j == rh[i] || kd[j] != f) continue;
                        T[t + (size_t)d * loc[j]] -= Rx[q] / dv; } }
                if (d * cc > 0) bad |= brisk_mpc_set(W->M, f == 0 ? "A" : "B", k, T) != 0;
            }
            /* C_k, D_k from the inequality rows */
            if (c > 0) for (int f = 0; f < 2 && !bad; f++) {
                if (f == 1 && k == N) break;
                const int cc = f == 0 ? a : b;
                memset(T, 0, sizeof(double) * (size_t)c * (size_t)cc);
                for (int t = 0; t < c; t++) { const int i = W->gr[W->og[k] + t];
                    for (int q = Rp[i]; q < Rp[i + 1]; q++) if (kd[Ri[q]] == f && st[Ri[q]] == k) T[t + (size_t)c * loc[Ri[q]]] += Rx[q]; }
                if (c * cc > 0) bad |= brisk_mpc_set(W->M, f == 0 ? "C" : "D", k, T) != 0;
            }
        }
        free(T);
        if (bad) goto done;
    }
    {   const size_t L = (size_t)(sx > su ? sx : su) + (size_t)sg + (size_t)W->oc[N + 1] + 1;
        const int len[9] = { sx, su, sx - W->nx0, sx, sx, su, su, sg, sg };
        for (int f = 0; f < 9; f++) if (!(W->v[f] = malloc(sizeof(double) * ((size_t)len[f] + 1)))) goto done;
        W->t = malloc(sizeof(double) * L); W->x0 = malloc(sizeof(double) * ((size_t)W->nx0 + 1));
        W->rx = malloc(sizeof(double) * ((size_t)sx + 1)); W->ru = malloc(sizeof(double) * ((size_t)su + 1));
        W->rl = malloc(sizeof(double) * ((size_t)W->oc[N + 1] + 1)); W->rp = malloc(sizeof(double) * ((size_t)sx + 1));
        W->hx = malloc(sizeof(double) * ((size_t)n + 1));
        W->w = malloc(sizeof(double) * (2 * (size_t)n + 2 * (size_t)m + 2)); W->iw = malloc(sizeof(int) * ((size_t)m + 1));
        if (!W->t || !W->x0 || !W->rx || !W->ru || !W->rl || !W->rp || !W->hx || !W->w || !W->iw) goto done; }
    ok = 1;
done:
    free(Rp); free(Ri); free(Rx); free(st); free(kd); free(x0r); free(rs); free(rh); free(cnt); free(lat); free(cur); free(nxt); free(D); free(Wl); free(eq);
    if (!ok) { qpmpc_free(W); return NULL; }
    return W;
}

/* the step: P's vectors set (those that changed), the MPC model solved, (x, y, z) and the errors on P in R (R->x, y, z: n + 1,
 * m + 1, n + 1, made when NULL). Returns the MPC model's method (1 the condensed active-set method, 2 the interior-point method
 * on all variables, 5 the stage-wise interior-point method) when R holds a solution within the tolerance, 0 when the form does
 * not hold for these vectors or the solve did not end so (R's status is then not to be used), -1 when the MPC model failed
 * (it is not to be used again) */
int qpmpc_solve(QpMpc *W, const QpProb *P, const QpOpts *o, QpRes *R) {
    const int n = P->n, m = P->m, N = W->N, nx0 = W->nx0, sx = W->sx, su = W->su, sg = W->sg;
    /* the initial state (its rows still equalities, x0 within its own bounds) and the dynamics rows still equalities */
    for (int t = 0; t < nx0; t++) { const int i = W->r0[t], j = W->xv[t];
        if (P->rl[i] != P->ru[i] || !fin(P->rl[i])) return 0;
        const double v = P->rl[i] / W->a0[t];
        if (v < P->xl[j] - 1e-9 * (1 + fabs(v)) || v > P->xu[j] + 1e-9 * (1 + fabs(v))) return 0;
        W->x0[t] = v; }
    for (int t = nx0; t < sx; t++) { const int i = W->dr[t]; if (P->rl[i] != P->ru[i] || !fin(P->rl[i])) return 0; }
    /* the vectors, each set when it changed */
    for (int f = 0; f < 9; f++) {
        double *T = W->t; int len = 0;
        switch (f) {
        case 0: for (int t = 0; t < sx; t++) T[t] = P->c[W->xv[t]]; len = sx; break;
        case 1: for (int t = 0; t < su; t++) T[t] = P->c[W->uv[t]]; len = su; break;
        case 2: for (int t = nx0; t < sx; t++) T[t - nx0] = P->rl[W->dr[t]] / W->dd[t]; len = sx - nx0; break;
        case 3: case 4: for (int t = 0; t < sx; t++) T[t] = t < nx0 ? (f == 3 ? -QP_INF : QP_INF) : (f == 3 ? P->xl : P->xu)[W->xv[t]]; len = sx; break;
        case 5: case 6: for (int t = 0; t < su; t++) T[t] = (f == 5 ? P->xl : P->xu)[W->uv[t]]; len = su; break;
        default: for (int t = 0; t < sg; t++) T[t] = (f == 7 ? P->rl : P->ru)[W->gr[t]]; len = sg; break;
        }
        if (len == 0 || (W->set && !memcmp(T, W->v[f], sizeof(double) * (size_t)len))) continue;
        if (brisk_mpc_set(W->M, g_vf[f], -2, T)) return 0;
        memcpy(W->v[f], T, sizeof(double) * (size_t)len);
    }
    W->set = 1;
    double inf[9] = { 0 };
    const int rc = brisk_mpc_solve(W->M, W->x0, NULL, inf);
    if (rc < 0) return -1;
    if (!(inf[0] == 0 || inf[0] == 5)) return 0;
    if (brisk_mpc_get(W->M, "x", -2, W->rx) || (su > 0 && brisk_mpc_get(W->M, "u", -2, W->ru)) || brisk_mpc_get(W->M, "lam", -2, W->rl) || brisk_mpc_get(W->M, "pi", -2, W->rp)) return -1;
    if (!R->x) { R->x = calloc((size_t)n + 1, sizeof(double)); R->y = calloc((size_t)m + 1, sizeof(double)); R->z = calloc((size_t)n + 1, sizeof(double)); }
    if (!R->x || !R->y || !R->z) return -1;
    double *x = R->x, *y = R->y, *z = R->z;
    for (int t = 0; t < sx; t++) x[W->xv[t]] = W->rx[t];
    for (int t = 0; t < su; t++) x[W->uv[t]] = W->ru[t];
    for (int k = 0; k <= N; k++) {
        const int a = W->nx[k], b = W->nu[k], c = W->ng[k], o0 = W->oc[k];
        for (int t = 0; t < a; t++) z[W->xv[W->ox[k] + t]] = k > 0 ? W->rl[o0 + t] : 0;
        for (int t = 0; t < b; t++) z[W->uv[W->ou[k] + t]] = W->rl[o0 + a + t];
        for (int t = 0; t < c; t++) y[W->gr[W->og[k] + t]] = W->rl[o0 + a + b + t];
    }
    for (int t = nx0; t < sx; t++) y[W->dr[t]] = W->rp[t - nx0] / W->dd[t];
    /* the initial state's rows: stage 0's stationarity in its states */
    double *hx = W->hx;
    qp_hmul(P, x, hx);
    for (int t = 0; t < nx0; t++) y[W->r0[t]] = 0;
    for (int t = 0; t < nx0; t++) { const int j = W->xv[t]; double g = hx[j] + P->c[j];
        for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) g -= P->Ax[p] * y[P->Ai[p]];
        y[W->r0[t]] = g / W->a0[t]; }
    /* the errors on P as qp_errors measures them, from H x and A by rows, without allocations */
    double ep, ed, eg, obj;
    qp_errors_hx(P, x, y, z, hx, NULL, NULL, NULL, W->w, W->iw, &ep, &ed, &eg, &obj);     /* (by A's columns: one pass) */
    const double tol = o->tol > 0 ? o->tol : 1e-8, e = fmax(ep, fmax(ed, eg));
    R->pres = ep; R->dres = ed; R->gap = eg; R->obj = obj; R->iter = (int)inf[1];
    if (!(e <= 10 * tol) && !(inf[0] == 5 && e <= fmax(1e-6, 100 * tol))) {
        if (getenv("BRISK_QPMPCDBG")) fprintf(stderr, "[qpmpc: errors on the QP %.1e %.1e %.1e above the tolerance; the MPC model's own %.1e %.1e %.1e]\n", ep, ed, eg, inf[3], inf[4], inf[5]);
        return 0; }
    R->status = e <= 10 * tol ? QP_OPTIMAL : QP_REDUCED;
    R->method = (int)inf[7] == 1 ? QP_METHOD_ACTIVESET : QP_METHOD_IPM;
    return (int)inf[7] > 0 ? (int)inf[7] : 2;
}
