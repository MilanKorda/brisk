/* netsimplex.h - the network simplex method for LPs whose matrix is a network matrix (netsimplex.c) */
#ifndef BRISK_NETSIMPLEX_H
#define BRISK_NETSIMPLEX_H
#include "lpio.h"
typedef struct {
    int status;                 /* as returned */
    int nodes; long arcs;       /* rows and columns of the LP */
    long pivots, pivots1;       /* pivots in all, and those of the first phase */
    long flips, degenerate;     /* pivots that only moved the entering arc to its other bound; pivots without flow */
    double subtree;             /* the mean number of nodes whose potential a pivot changed */
    double time;
} NetInfo;
/* An optimal basis of L by the network simplex method: the columns' statuses in cstat (n) and the rows' in rstat (m), as
 * simplex.h names them. Returns 0: found; 1: the matrix is not a network matrix (nothing was done); 2: the method found
 * the LP infeasible or unbounded (left to the general method to prove); 3: stopped by the time limit or the stop flag.
 * warm = 1: cstat and rstat hold a basis to start from; 4 is returned when it is not primal feasible (nothing is changed). */
int net_simplex_basis(const LpProb *L, int *cstat, int *rstat, int warm, double timelimit, const volatile int *stop, int verbose, NetInfo *info);
#endif
