/* deprows.h: the linearly dependent equality rows (deprows.c) */
#ifndef BRISK_DEPROWS_H
#define BRISK_DEPROWS_H
int dep_rows_elim(int me, int n, const long *ep, const int *ej, const double *ev, const double *eb, const double *prio, char *dep, const volatile int *stop, int *capped, int *ninc);
int lp_dependent_rows(int me, int n, const long *ep, const int *ej, const double *ev, const double *eb, char *dep, const volatile int *stop);
#endif
