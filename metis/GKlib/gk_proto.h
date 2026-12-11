/*!
\file gk_proto.h
\brief This file contains function prototypes

\date   Started 3/27/2007
\author George
\version\verbatim $Id: gk_proto.h 22010 2018-05-14 20:20:26Z karypis $ \endverbatim
*/

#ifndef _GK_PROTO_H_
#define _GK_PROTO_H_

#ifdef __cplusplus
extern "C" {
#endif

/*-------------------------------------------------------------
 * blas.c 
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * io.c
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * fs.c
 *-------------------------------------------------------------*/
int gk_rmpath(char *);

/*-------------------------------------------------------------
 * memory.c
 *-------------------------------------------------------------*/
GK_MKALLOC_PROTO(gk_idx,  gk_idx_t)

int    gk_malloc_init();
void   gk_malloc_cleanup(int showstats);
void  *gk_malloc(size_t nbytes, char *msg);
void  *gk_realloc(void *oldptr, size_t nbytes, char *msg);
void   gk_free(void **ptr1,...);
size_t gk_GetCurMemoryUsed();
size_t gk_GetMaxMemoryUsed();

/*-------------------------------------------------------------
 * seq.c
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * error.c
 *-------------------------------------------------------------*/
void errexit(char *,...);
void gk_errexit(int signum, char *,...);
int gk_sigtrap();
int gk_siguntrap();
void gk_sigthrow(int signum);

/*-------------------------------------------------------------
 * util.c
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * time.c
 *-------------------------------------------------------------*/
double gk_CPUSeconds(void);

/*-------------------------------------------------------------
 * string.c
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * sort.c 
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * Selection routines
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * Priority queue 
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * HTable routines
 *-------------------------------------------------------------*/
 

/*-------------------------------------------------------------
 * Tokenizer routines
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * Encoder/Decoder
 *-------------------------------------------------------------*/

/*-------------------------------------------------------------
 * random.c
 *-------------------------------------------------------------*/
void gk_randinit(uint64_t);
uint64_t gk_randint64(void);
uint32_t gk_randint32(void);

/*-------------------------------------------------------------
 * OpenMP fake functions
 *-------------------------------------------------------------*/
#if !defined(__OPENMP__)
#endif /* __OPENMP__ */

/*-------------------------------------------------------------
 * CSR-related functions
 *-------------------------------------------------------------*/

/* itemsets.c */

/* evaluate.c */

/* mcore.c */
gk_mcore_t *gk_mcoreCreate(size_t coresize);
gk_mcore_t *gk_gkmcoreCreate();
void gk_mcoreDestroy(gk_mcore_t **r_mcore, int showstats);
void gk_gkmcoreDestroy(gk_mcore_t **r_mcore, int showstats);
void *gk_mcoreMalloc(gk_mcore_t *mcore, size_t nbytes);
void gk_mcorePush(gk_mcore_t *mcore);
void gk_gkmcorePush(gk_mcore_t *mcore);
void gk_mcorePop(gk_mcore_t *mcore);
void gk_gkmcorePop(gk_mcore_t *mcore);
void gk_mcoreAdd(gk_mcore_t *mcore, int type, size_t nbytes, void *ptr);
void gk_gkmcoreAdd(gk_mcore_t *mcore, int type, size_t nbytes, void *ptr);
void gk_gkmcoreDel(gk_mcore_t *mcore, void *ptr);

/* rw.c */

/* graph.c */

/* cache.c */

#ifdef __cplusplus
}
#endif

#endif

