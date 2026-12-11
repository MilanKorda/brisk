/* sedumi.h - problems in SeDuMi format (sedumi.c): min c'x, A x = b, x in K, with
 * K = free (K.f) x nonnegative (K.l) x second-order cones (K.q) x rotated second-order cones
 * (K.r) x semidefinite blocks (K.s, each as its d*d entries by columns), and its dual
 * max b'y, c - A'y = z in K*. */
#ifndef BRISK_SEDUMI_H
#define BRISK_SEDUMI_H
#include <stddef.h>
#include "brisk.h"
typedef struct {
    int m, n;                       /* rows and columns of A */
    int *Ap, *Ai; double *Ax;       /* A by columns (compressed sparse columns, 0-based) */
    double *b, *c;
    int nf, nl;                     /* K.f, K.l */
    int nq; int *q;                 /* K.q: x0 >= |x(1:)| */
    int nr; int *r;                 /* K.r: 2 x0 x1 >= |x(2:)|^2, x0, x1 >= 0 */
    int ns; int *s;                 /* K.s */
} SedumiProb;
typedef struct {
    int status;                     /* as BriskResult: 0 optimal, 1 primal infeasible, 2 dual infeasible, 3 iteration
                                       limit, 4 numerical difficulties, 5 reduced accuracy, 6 time limit; -1 not solved */
    char status_str[40];
    int exit_code, iters, have_x, m, n;
    double *x, *y, *z;              /* x (n), y (m), z = c - A'y (n) */
    double pobj, dobj;              /* c'x, b'y */
    double err[6];                  /* DIMACS errors 1..6 */
    double time;
    int cone;                       /* 1: solved by the cone solver (0: by the semidefinite solver, which reports itself) */
    int lpm;                        /* (3 November 2026) a problem without cones: 1 solved by the LP interior-point method;
                                       2 that method tried first (lpm_time, lpm_why) and the SOCP solver gave the result */
    double lpm_time; char lpm_why[160];
    char lpm_how[200];              /* (1 December 2026) the LP solver's route, when the LP took the route of an LP file: for the Summary */
    /* bound mode (-bound p|d|pd), per side as BriskResult's bnd: [0] p, an upper bound c'x from the
     * certificate x (n); [1] d, a lower bound b'y from the certificate y (m). The returned x, y
     * above are the solve's own point */
    struct {
        int asked, have, valid, certified;
        double value, resid, lammin, rigorous;
        char src[200];
        double *x, *y;
    } bnd[2];
} SedumiRes;
int  sedumi_is_mat(const char *fname);
int  sedumi_read_mat(const char *fname, SedumiProb *P, char *msg, size_t nmsg);
void sedumi_free(SedumiProb *P);
int  sedumi_solve(const SedumiProb *P, int argc, char **argv, SedumiRes *R,
                  int (*run_sdp)(const BriskData *d, int argc, char **argv, BriskResult *res));
void sedumi_result_free(SedumiRes *R);
/* (3 November 2026) 1: a problem without cones goes to the SOCP solver directly, not first to the LP interior-point
 * method (set by the LP method's own route, whose call here follows that method's failure) */
extern int g_sedumi_nolpm;
/* main.c: solve with the options argv[0..argc-1] (no program name); in the library build the
 * call is protected as brisk_run */
int  brisk_run_sedumi(const SedumiProb *P, int argc, char **argv, SedumiRes *R);
/* (8 December 2026, ISSUES 978) the certificates checked on P's data (sedumi.c). A ray x (dual infeasible): c'x < 0,
 * A x = 0, x in K; a Farkas certificate y (primal infeasible): b'y > 0, z = -A'y in K* (z written to z, n, when not NULL).
 * Normalized to c'x = -1 or b'y = 1, each violation at most 1e-6 (a row of A x and a free or nonnegative entry of z
 * relative to 1 + the size of its terms, a cone's absolutely). Return 1 for a certificate, 0 otherwise. */
int  sedumi_ray_check(const SedumiProb *P, const double *x, double *viol);
int  sedumi_farkas_check(const SedumiProb *P, const double *y, double *z, double *viol);
int  sedumi_cert_check_arrays(int m, int n, const int *Ap, const int *Ai, const double *Ax, const double *b, const double *c,
                              int nf, int nl, int nq, const int *q, int nr, const int *r, int kind, const double *v, double *z);   /* (kind 2 a ray, 1 a Farkas y; no K.s) */
/* the kinds of a result (BriskResult's pkind and dkind) from its status and arrays, the certificates checked on P: status 1,
 * dkind 2 when y is a Farkas certificate (z then -A'y), else 0, and pkind 0; status 2, pkind 2 when x is a ray, else 0, and
 * dkind 0; any other status, pkind 1 with have_x and x, dkind 1 with y */
void sedumi_kinds(const SedumiProb *P, int status, int have_x, const double *x, const double *y, double *z, int *pkind, int *dkind);
#endif
