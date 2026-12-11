/* socp.h - BRISK's solver for linear and second-order cone programs (socp.c) */
#ifndef BRISK_SOCP_H
#define BRISK_SOCP_H
enum { SOCP_OPTIMAL = 0, SOCP_PINF = 1, SOCP_DINF = 2, SOCP_MAXIT = 3, SOCP_NUMERR = 4, SOCP_REDUCED = 5, SOCP_TIME = 6, SOCP_INPUT = 7, SOCP_CUTOFF = 8 };
typedef struct {
    int m, n;                       /* rows and columns of A */
    const int *Ap, *Ai; const double *Ax;   /* A by columns (compressed sparse columns, 0-based) */
    const double *b, *c;
    int nf, nl;                     /* free variables, nonnegative variables (in this order, first) */
    int nq; const int *q;           /* second-order cones x0 >= |x(1:)| and their dimensions */
    int nr; const int *r;           /* rotated cones 2 x0 x1 >= |x(2:)|^2, x0, x1 >= 0 */
} SocpProb;
typedef struct { double tol; int maxit; double timelimit; int verbose; int equil;
                 double step;        /* fraction of the way to the boundary (0: the default 0.99) */
                 int attempt;        /* internal: 0 a single solve, 1 the first attempt, 2 a shorter-step retry, 3 a centred-start retry */
                 /* (22 October 2026) a warm start: a point (x, y, z) of this problem (x and z in its cones, for example a
                  * related problem's solution with the entries of new variables set inside their cones), started from as
                  * wlam (x, y, z) + (1 - wlam) (e, 0, e), e the cones' identity (Skajaa, Andersen and Ye 2013); the
                  * problem is then solved as given (no presolve, no dual form). NULL wx: the usual start */
                 const double *wx, *wy, *wz; double wlam;
                 double cutoff;      /* (22 October 2026) stop (SOCP_CUTOFF) once the lower bound b'y - |c - A'y - z| max(1, |x|) of an
                                        iterate exceeds it, z in the dual cone and x the iterate (a branch and bound's incumbent:
                                        the node cannot improve on it); the bound counts the iterate's size for that of a
                                        feasible point, so it is a test, not a proof. Default: +inf (off) */
                 double wsave;       /* > 0: keep the first iterate with a relative gap at most wsave and residuals below 1e-2 (a
                                        centred point to warm-start related problems from) in SocpRes cx, cy, cz; such a solve
                                        is also done as given (no presolve, no dual form) */
                 int noretry;        /* (25 October 2026) 1: no second attempt with shorter steps after a first attempt that ends at
                                        reduced accuracy (errors within 1e-6; the QCQP route, whose polishing and second pass
                                        recover such a point); one that ends in numerical difficulties is repeated; default 0 */
                 int fr;             /* (11 November 2026) facial reduction (-socpfr): 0 none (a failed solve that shows a face
                                        of the feasible set says so, socp_face_advice); 1 the face a failed solve shows is solved again;
                                        2 also the faces single rows prove, removed before the solve (default, 23 November 2026) */
                 double ddrelax;     /* (24 November 2026, the owner's rule) the tolerance is multiplied by this factor once the
                                        solve's final iterations are factored in double-double arithmetic: 10 by default (1e-8 ->
                                        1e-7); 1 wherever the caller gives a tolerance (-tol, -acc), which is then reached as given */
} SocpOpts;
typedef struct {
    int status, iters;
    double *x, *y, *z;              /* x (n), y (m), z (n): the dual slack of the iteration, in K* and equal to c - A'y up to
                                       the dual residual; a certificate when infeasible */
    double pobj, dobj, err[4], maxerr, time;
    long lnz;
    double *cx, *cy, *cz;           /* the centred iterate kept with SocpOpts.wsave (NULL when none) */
    int stalled;                    /* (3 November 2026) the solve stopped by the stall rule: no second attempt */
    double start_err[2];            /* (15 November 2026) the start's primal and dual residuals on the equilibrated problem, relative to
                                       1 + the sizes of its b and c (a measure that rescaled rows do not change; the dual form's test) */
    double tolf;                    /* (24 November 2026) the factor the solve's tolerance was multiplied by: SocpOpts.ddrelax when it
                                       stopped in double-double arithmetic, else 1 (0, as zeroed, reads as 1: socp_tolf) */
} SocpRes;
static inline double socp_tolf(const SocpRes *R) { return R && R->tolf > 1.0 ? R->tolf : 1.0; }
void socp_default_opts(SocpOpts *o);
int socp_recheck_original(void);
/* (22 November 2026, the SOCP developer) a result is OPTIMAL when the error it is judged on is at most this many times the tolerance,
 * SOLVED TO REDUCED ACCURACY above: one rule for the SOCP solver's own status and for every re-measure of a result on the problem
 * as given (the facial reduction's, the coupled columns', the caller's in sedumi.c); the re-measures used 1 times the tolerance, so
 * a result of the solver's OPTIMAL became reduced accuracy only because it was measured again (socp_socopf_300_ieee, SOCP, -socpfr 2) */
#define SOCP_OPTIMAL_FACTOR 10.0
double socp_judged_error(const double *e);   /* the six errors on the problem as given -> the error a result is judged on (a face's result: the primal as given, the dual on the face) */
int socp_original_errors(const SocpProb *P, const double *x, const double *y, const double *z,
                         double err[6], double *pobj, double *dobj);
int socp_solve(const SocpProb *P, const SocpOpts *opt, SocpRes *R);
void socp_result_free(SocpRes *R);
const char *socp_status_str(int s);
extern int (*socp_printf)(const char *fmt, ...);   /* where the solver prints (default: printf) */
extern void (*socp_note)(const char *fmt, ...);    /* 5.8: lines for the caller's summary (NULL: none) */
volatile int *socp_stop_never(void);                /* the default of socp_stop (never set) */
extern volatile int *socp_stop;                    /* a flag that stops the solve when it becomes nonzero */
extern _Thread_local volatile int *socp_stop_call; /* a second one, the calling thread's (NULL: none; the caller sets and restores it) */
#endif
