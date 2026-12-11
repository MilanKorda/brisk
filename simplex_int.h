/* simplex_int.h - internal structures of the simplex method (simplex*.c): sparse work vectors and the
 * factorization of the basis with its updates (simplex_lu.c). Not part of the API (simplex.h).
 *
 * Rows of the basis are identified by their row index i (0..m-1). After a factorization the basis is
 * reordered so that the column in position i has its pivot in row i: solves take and return vectors
 * indexed by rows, and B^{-1} a gives in entry i the coefficient of the basic variable of position i. */
#ifndef BRISK_SIMPLEX_INT_H
#define BRISK_SIMPLEX_INT_H
#include <stddef.h>

/* a vector of length n kept dense (val) with the list of its nonzero positions (idx[0..cnt-1]);
 * cnt < 0: the list is not kept (the vector is treated as dense) */
typedef struct {
    int n, cnt;
    int *idx;
    double *val;
    unsigned char *mark;    /* scratch: a position is in idx (used while a list is built) */
} SxVec;
void sxv_init(SxVec *v, int n);
void sxv_free(SxVec *v);
void sxv_clear(SxVec *v);                   /* all zero (by the list when it is short) */
void sxv_reindex(SxVec *v);                 /* rebuild the list from val (drops exact zeros) */
void sxv_copy(SxVec *dst, const SxVec *src);

/* the factorization B = L U of the basis, with Forrest-Tomlin updates (row etas R):
 *   B^{-1} = U^{-1} R_k ... R_1 L^{-1}.
 * L: column etas in pivot order (lrow[k] the pivot row, entries (row, multiplier));
 * U: upper triangular in the order uord[] (row ids; -1 a pivot moved away by an update), diagonal
 *    udiag[row]; stored by columns (ucol: per row id r the entries (row id i, u) of the pivots before r)
 *    and by rows (urow: per row id r the entries (row id j, u) of the pivots after r);
 * R: row etas (rpiv[e]: the row they change; entries (row id j, eta)). */
typedef struct {
    int m;
    /* L */
    int nl;                         /* L columns (pivots with a nonempty eta) */
    int *lrow, *lstart;             /* lstart[nl] = end */
    int *lidx; double *lval; int lcap;
    int *lrstart, *lridx; double *lrval;   /* L by rows: per row id i the entries (row id of the pivot, multiplier) */
    int *lpos;                      /* per row id: its L column (-1: none) */
    int *lcs_row, *lcl_row;         /* per row id: start and length of its L column (for the depth-first search) */
    int *lrlen;                     /* per row id: length of its row of L */
    int *lrorder, nlrorder;         /* rows with entries in L, by decreasing pivot step (BTRAN order) */
    /* (24 November 2026) the dense block of L (the blocked dense kernel's remainder; dk_n = 0: none), kept as a dense array
     * for the solves that sweep all of L: dk_L (dk_n x dk_n, column-major: the multipliers below the diagonal of its first
     * dk_nce columns), dk_row (the row id of each of its positions), its columns of L [dk_nl0, dk_nl1), the number of its
     * rows at the head of lrorder (dk_nro), and per position the entries of its row of L before the block (dk_lrpre) */
    int dk_n, dk_nce, dk_nl0, dk_nl1, dk_nro, dk_leaf; int *dk_row, *dk_lrpre; double *dk_L;     /* (dk_leaf: the forward searches stop at the block's pivots) */
    /* the dense block of U in the same array (its upper triangle with the diagonal, order dk_nce; dk_un = 0: not in use):
     * per row id its position in the block (dk_upos; -1: not a pivot of the block, or one that left the basis since), and
     * per position the entries at the head of its lists that the dense solve does not cover: of its column of U, those in
     * rows of pivots before the block (dk_ucpre); of its row of U, those in the block (dk_urin: the rest, added by the
     * updates, are swept) */
    int dk_un; int *dk_upos, *dk_ucpre, *dk_urin;
    /* U */
    int *uord, nord, ordcap;        /* pivot order of U (row ids; -1 deleted) */
    int *uordpos;                   /* per row id: its position in uord */
    int *uz, nuz, uzcap, *uzpos;    /* the pivots of uord whose column is not empty or whose diagonal is not 1 (-1 deleted) */
    double *udiag, *urecip;          /* (urecip: 1 / udiag, the solves multiply) */
    int *ucs, *ucl, *ucc;           /* column lists: start, length, capacity in (uci, ucv) */
    int *uci; double *ucv; int ucend, ucap;
    int *ucp;                       /* per entry of the column lists: its row's position in uord (kept in step with uci and uordpos) */
    int *urs, *url, *urc;           /* row lists in (uri, urv) */
    int *uri; double *urv; int urend, urcap;
    /* R */
    int nr, rcapn;
    int *rpiv, *rstart;             /* rstart[nr] = end */
    int *ridx; double *rval; int rcap;
    int *rthead, *rtcnt;            /* per row id: the last R entry that reads it (its readers linked newest first), their count */
    int *rnext, *reta;              /* per R entry: the next older entry reading the same row, its eta (24 October 2026) */
    /* statistics */
    long nnz_l, nnz_u0, nnz_r;      /* entries after the factorization; R entries */
    long nnz_u;                     /* entries of U now (the updates change it) */
    double factor_work;             /* multiply-adds of the last factorization (for the refactorization rule) */
    double factor_wd, factor_wf;    /* the part of factor_work made by the dense kernel, and by the block factorization's fronts (sxlu_factor_time) */
    int nupd;                       /* updates since the factorization */
    int rank_deficient;             /* columns that could not be pivoted at the last factorization */
    /* work */
    int *stack, *wmark, *wlist, nwlist; double *wval;
    int *dfs_pos;
    unsigned char *dmark;              /* the depth-first searches' marks (one byte a row: the searches' edge scans read them at random) */
    /* density estimates of the results (for the choice between the hypersparse and the sparse solves) */
    double pivthr;                  /* threshold of the partial pivoting (<= 0: 0.1) */
    double solves_hint;             /* the solves the caller expects through these factors (0: not known, many); few of them move the
                                     * switch to the dense kernel to a lower density (simplex_lu.c, SX_DENSE_FRAC_FEW) */
    double pivcanc;                 /* a pivot below this times its column's largest entry in B is refused (0: none; the
                                       crossover's start basis, 22 October 2026) */
    long nflops;                    /* work counter (entries touched), for the cost model of refactorization */
    long nflops_dk;                 /* (3 December 2026) the part of nflops made in the dense block's triangles by the solves of the factorization's own workspace: vectorized, 0.3 ns each against 1.5 ns for an indexed operation */
    unsigned long long *ubm, *ubs;  /* (31 October 2026) the bitmaps of the sweep of U's positions (ftran_u_bits), kept zero */
    double pass_sp;                 /* (2 December 2026) the share of the recent passes over U's pivots whose result was sparse (a running mean; sxlu_ftran_ws) */
    double hy_canc; int hy_cp;      /* (31 October 2026) the share of the forward solve with U's reach that ends zero (a running mean,
                                       measured by the depth-first solves) and the solves until the next such measure */
    double hy_e[2]; int hy_p[2];    /* the depth-first searches' edges per hypersparse solve (a running mean), forward and
                                       backward, and the solves until the next trial (sxlu_ftran, sxlu_btran; 24 October 2026) */
    struct SxFws *fws;              /* (5 November 2026) the factorization's work arrays, kept between factorizations (simplex_lu.c) */
    long nedges;                    /* the edges the solves' depth-first searches examined (not in nflops: a separate count for the
                                       choice of the steepest-edge weights' solve, ftran2) */
    int fk_first; double fk_t0;     /* (2 December 2026) the block factorization took over from the elimination (simplex_lu.c, fk_numeric): the next
                                       factorizations start with it; its modelled time at that switch */
    int lazy_rows;                  /* (23 November 2026) > 0: sxlu_factor only chooses a basis among more candidates than rows (the rows from
                                       lazy_rows on are empty) and takes the candidates in batches (simplex_lu.c, lazy_back) */
    const volatile int *stopf; double deadline;   /* (14 November 2026, ISSUES 884) a stop request and a deadline (CLOCK_MONOTONIC
                                       seconds, 0: none) for sxlu_factor: past them it pivots no more, and the columns left are
                                       replaced by logicals as the columns it cannot pivot are, so the factorization stays valid */
} SxLU;

/* the scratch space of a solve: one per solve that runs at the same time as another (the factorization's own, F->stack
 * and the others above, serves the solves called without one) */
typedef struct { int m; int *stack, *wmark, *wlist, *dfs_pos; unsigned char *dmark; long nflops, nedges, ndk;
                 unsigned long long *ubm, *ubs;   /* (31 October 2026) the bitmaps of the sweep of U's positions, kept zero (2m positions) */ } SxWs;
void sxws_init(SxWs *W, int m);
void sxws_free(SxWs *W);

/* the basis: for position i, var[i] (< n: column of A; >= n: the logical of row var-n, column e_{var-n}).
 * Factorizes, reorders var[] (pivot of position i in row i). Columns that could not be pivoted are
 * replaced by logicals; their variables are returned in out[] (count returned), the logicals that took
 * their place have been put in var[]. Returns the number replaced (0: a regular basis). */
int  sxlu_factor(SxLU *F, int m, int n, const int *Ap, const int *Ai, const double *Ax, int *var, int *out);
void sxlu_drop_empty_rows(SxLU *F, int m);   /* (a factorization with empty rows from m on becomes that of the first m rows) */
void sxlu_free(SxLU *F);
void sxlu_copy(SxLU *dst, const SxLU *src);   /* a copy with its updates (dst freed first) */
/* B x = rhs in place (rhs indexed by rows; on return x indexed by positions = rows).
 * spike != NULL: the partial result after L and R is saved there (for the update) */
void sxlu_ftran(SxLU *F, SxVec *x, double expdens, SxVec *spike);
void sxlu_ftran_spike(SxLU *F, SxVec *x, double expdens);
double sxlu_factor_time(const SxLU *F);
/* (3 November 2026) sxlu_ftran(x1, d1, spike1) and sxlu_ftran(x2, d2, NULL) in one pass over the factor when neither is
 * hypersparse; the same results */
void sxlu_ftran_pair(SxLU *F, SxVec *x1, double d1, SxVec *spike1, SxVec *x2, double d2);
int sxlu_ftran_multi(SxLU *F, int nb, double **x);     /* (nb solves at once through fresh factors with a dense block; 0: not in that state) */
int sxlu_btran_multi(SxLU *F, int nb, double **y);     /* (nb backward solves at once through factors with a dense block of L; 0: no such block) */
/* the same with the scratch space W (W->m == m): solves with different W may run at the same time */
void sxlu_ftran_ws(SxLU *F, SxWs *W, SxVec *x, double expdens, SxVec *spike);
/* B x = rhs wanted at the positions pat[0..npat-1] only: those entries are exact; the others may be zero or computed;
 * the list holds the computed positions. W2: a second scratch space (W2->m == m). Returns the nonzeros after L and R
 * (-1: not counted) */
int  sxlu_ftran_part(SxLU *F, SxWs *W2, SxVec *x, double expdens, const int *pat, int npat);
/* B' y = rhs in place; upart != NULL: the partial result after U' is saved there (for the update) */
void sxlu_btran(SxLU *F, SxVec *y, double expdens, SxVec *upart);
void sxlu_btran_ws(SxLU *F, SxWs *W, SxVec *y, double expdens);   /* (the primal steepest-edge weights' solve) */
void sxlu_btran_upart(SxLU *F, SxVec *y, double expdens, SxVec *upart);
/* replace the column in position r by the entering column whose spike (from sxlu_ftran) and the
 * partial btran of e_r (upart) are given; alpha = (B^{-1} a_q)_r. Returns 0, or 1 if the update is
 * numerically doubtful (refactorize). */
int  sxlu_update(SxLU *F, int r, SxVec *spike, SxVec *upart, double alpha);
#endif
