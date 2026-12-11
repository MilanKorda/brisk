/*
 * (8 December 2026, the C library's audit, ISSUES 978) The registry of a solve's allocations, in the library only.
 *
 * In the library an aborted solve (an allocation that fails, an invalid option found late: exit() is brisk_exit, which
 * jumps back to the entry point) left everything it had allocated in the host process: a host that runs for a long time
 * (MATLAB, Python, Julia) was left out of memory by one solve that ran out of memory. Here every allocation of the solver's
 * sources made during a solve is recorded (its address, in a hash table; no header on the blocks), and on an abort the
 * entry point frees every block the solve still holds.
 *
 * - malloc, calloc, realloc, free, posix_memalign, aligned_alloc and strdup are mapped to the brisk_t* functions in every
 *   source of the library (brisk.h includes this header; the sources that do not include brisk.h include it themselves).
 *   AMD and METIS keep the C library's (they free only what they allocate).
 * - Tracking is on only inside a solve: brisk_track_begin and brisk_track_end (main.c: brisk_run, and brisk_guarded for the
 *   calls it tracks). Outside a solve the functions are the C library's behind one test of a global.
 * - Each tracked block carries the generation of the tracked call that made it. At a call's normal end nothing is freed:
 *   the outermost call's end ends the tracking, and what the solve hands on (the result, the caches) is no longer tracked.
 *   At an abort every block of the aborted call's generation or a later one is freed (alloc.c, brisk_track_end).
 * - realloc keeps a block's state: a tracked block stays tracked with its generation, an untracked one stays untracked.
 * - A block that must outlive the solve whatever happens (a cache or a work buffer kept across solves, pointed to by a
 *   global, static or thread-local pointer) is taken out of the registry where it is allocated: brisk_persist(p) after the
 *   allocation (and after a realloc that may allocate, realloc(NULL, n)). bench/capi_audit_1208/REGISTRY.md lists them.
 * - The command line has none of this: brisk_persist is empty there and nothing is mapped.
 * - (8 December 2026) Out of memory: in the library an allocation through these functions that fails, of any size, ends the
 *   call (main.c, brisk_oom: the out-of-memory error, the solve's memory freed), wherever that jump can be taken: the
 *   caller's thread outside parallel regions, a helper thread under its guard, a thread inside a region under
 *   BRISK_PAR_GUARD at its level. Inside a parallel region without a guard the null pointer is returned and the failure is
 *   remembered (the region's own handling applies; brisk_oom_resume). The calls not tracked (the small-QP call, the models'
 *   re-solves) end the same way, their memory not reclaimed. So a caller needs no test of the pointer.
 * - A caller that deliberately recovers from a failed allocation (it takes a method that needs less memory, returns the
 *   best point reached, or skips an optional step) calls a try variant instead: brisk_try_malloc, brisk_try_calloc,
 *   brisk_try_realloc, brisk_try_memalign (posix_memalign's contract), and the _c ones on the C library's allocator itself
 *   (socp.c). In the library they are tracked as usual and return the null pointer on a failure of any size, without ending
 *   the solve; on the command line they are the C library's functions. bench/capi_audit_1208/RECOVERY.md lists the callers.
 */
#ifndef BRISK_ALLOC_H
#define BRISK_ALLOC_H
#include <stddef.h>
#if defined(BRISK_LIBRARY)
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
void *brisk_tmalloc(size_t n);
void *brisk_tcalloc(size_t k, size_t n);
void *brisk_trealloc(void *p, size_t n);
void  brisk_tfree(void *p);
int   brisk_tposix_memalign(void **p, size_t a, size_t n);
void *brisk_taligned_alloc(size_t a, size_t n);
char *brisk_tstrdup(const char *s);
/* the same on the C library's allocator itself, never brisk.h's aligned one of macOS (socp.c: its own checked allocators
 * called the C library's directly) */
void *brisk_tmalloc_c(size_t n);
void *brisk_tcalloc_c(size_t k, size_t n);
void *brisk_trealloc_c(void *p, size_t n);
/* the try variants: a failure returns the null pointer (or posix_memalign's error code) and nothing else, whatever the size */
void *brisk_ttry_malloc(size_t n);
void *brisk_ttry_calloc(size_t k, size_t n);
void *brisk_ttry_realloc(void *p, size_t n);
int   brisk_ttry_memalign(void **p, size_t a, size_t n);
void *brisk_ttry_malloc_c(size_t n);
void *brisk_ttry_calloc_c(size_t k, size_t n);
void *brisk_ttry_realloc_c(void *p, size_t n);
/* the files a solve opens, closed after an abort (as its blocks are freed); getline's buffer, allocated by the C library,
 * recorded as the solve's */
#include <stdio.h>
FILE *brisk_tfopen(const char *path, const char *mode);
FILE *brisk_tfdopen(int fd, const char *mode);
int   brisk_tfclose(FILE *f);
long  brisk_tgetline(char **line, size_t *cap, FILE *f);
/* the block p is no longer tracked (a cache or buffer that outlives the solve); nothing when p is NULL or not tracked */
void  brisk_persist(const void *p);
/* (main.c) a tracked call begins; its end, aborted (1: every block of the call is freed) or not */
void  brisk_track_begin(void);
void  brisk_track_end(int aborted);
/* a solver's own out-of-memory return point: its call under a generation of its own (alloc.c); 1 when begun */
int   brisk_track_nest_begin(void);
int   brisk_track_depth(void);
void  brisk_track_end_at(int d0, int aborted);
/* (main.c, BRISK_THREAD_GUARD) a helper thread's guarded call: its allocations under a generation of their own, freed when
 * the call is ended by a fatal error (aborted 1) while the solve goes on */
void  brisk_thread_track_begin(void);
void  brisk_thread_track_end(int aborted);
/* the solver's helper threads (the LP methods' jobs, simplex.c): an abort stops them and waits for them before the
 * jump back to the caller (brisk_exit), so that none of them still runs when the solve's blocks are freed. add: after
 * pthread_create (stop: the job's stop flag); joined: after the owner's pthread_join; detached: the owner left the
 * thread to end by itself; quiet: the thread's stop flag is about to be freed (the thread frees its own context), no stop
 * is written to it any more; done: the thread's last touch of the solve's memory (after it freed its context: an abort waits
 * for it, and only then frees the solve's blocks). */
void  brisk_helper_add(pthread_t th, volatile int *stop);
void  brisk_helper_joined(pthread_t th);
void  brisk_helper_detached(pthread_t th);
void  brisk_helper_quiet(void);
void  brisk_helper_done(void);
void  brisk_helpers_stop(void);
void  brisk_helpers_stop_own(void);     /* (only the helpers this thread started: a helper's guard, main.c) */
/* (main.c) a solver's own way out of a failed allocation is about to be taken: the solve ends instead when an allocation
 * failed earlier where it could not end at once (inside a parallel region without a guard) */
void  brisk_oom_resume(void);
#if defined(BRISK_ALLOC_TEST)
/* test builds (tools/alloc_fault_test.sh): the k-th tracked allocation from now fails (0: none); the count of tracked
 * allocations since; the bytes of the registry's own tables; the tracked blocks still live at the end of the last
 * outermost call (each site printed to stderr with BRISK_ALLOC_SURVIVORS=1); BRISK_ALLOC_FAILSTACK=1: the stack of the
 * allocation made to fail (AddressSanitizer's) */
void  brisk_alloc_test_arm(long k);
long  brisk_alloc_test_count(void);
size_t brisk_alloc_test_own_bytes(void);
#endif
/* (8 December 2026) An allocation may end the solve (the jump back to the caller, main.c's brisk_oom): the compiler must not
 * move a store to memory across it. It did: in aop_map_build (solver.c) the store of NULL into a static pointer just freed
 * was dropped as dead, the pointer being assigned the next allocation's result, and when that allocation ended the solve the
 * pointer still held the freed block, which the next solve freed again. The library's allocations are therefore made
 * through these inline functions: a compiler barrier (the stores the source makes before the call are made before it),
 * then the call. Nothing is executed for the barrier itself. */
#if defined(__GNUC__) || defined(__clang__)
#define BRISK_ALLOC_BARRIER() __asm__ __volatile__("" ::: "memory")
#else
#define BRISK_ALLOC_BARRIER() ((void)0)
#endif
static inline void *brisk_bmalloc(size_t n) { BRISK_ALLOC_BARRIER(); return brisk_tmalloc(n); }
static inline void *brisk_bcalloc(size_t k, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_tcalloc(k, n); }
static inline void *brisk_brealloc(void *p, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_trealloc(p, n); }
static inline int brisk_bposix_memalign(void **p, size_t a, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_tposix_memalign(p, a, n); }
static inline void *brisk_baligned_alloc(size_t a, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_taligned_alloc(a, n); }
static inline char *brisk_bstrdup(const char *s) { BRISK_ALLOC_BARRIER(); return brisk_tstrdup(s); }
static inline void *brisk_bmalloc_c(size_t n) { BRISK_ALLOC_BARRIER(); return brisk_tmalloc_c(n); }
static inline void *brisk_bcalloc_c(size_t k, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_tcalloc_c(k, n); }
static inline void *brisk_brealloc_c(void *p, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_trealloc_c(p, n); }
/* (the barrier here too: a caller of a try variant may end the solve, or jump to its own return point, right after it) */
static inline void *brisk_try_malloc(size_t n) { BRISK_ALLOC_BARRIER(); return brisk_ttry_malloc(n); }
static inline void *brisk_try_calloc(size_t k, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_ttry_calloc(k, n); }
static inline void *brisk_try_realloc(void *p, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_ttry_realloc(p, n); }
static inline int brisk_try_memalign(void **p, size_t a, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_ttry_memalign(p, a, n); }
static inline void *brisk_try_malloc_c(size_t n) { BRISK_ALLOC_BARRIER(); return brisk_ttry_malloc_c(n); }
static inline void *brisk_try_calloc_c(size_t k, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_ttry_calloc_c(k, n); }
static inline void *brisk_try_realloc_c(void *p, size_t n) { BRISK_ALLOC_BARRIER(); return brisk_ttry_realloc_c(p, n); }
#if !defined(BRISK_ALLOC_IMPL)
#undef malloc
#undef calloc
#undef realloc
#undef free
#undef posix_memalign
#undef aligned_alloc
#undef strdup
#undef fopen
#undef fdopen
#undef fclose
#undef getline
#define malloc(n) brisk_bmalloc(n)
#define calloc(k, n) brisk_bcalloc(k, n)
#define realloc(p, n) brisk_brealloc(p, n)
#define free(p) brisk_tfree(p)
#define posix_memalign(p, a, n) brisk_bposix_memalign(p, a, n)
#define aligned_alloc(a, n) brisk_baligned_alloc(a, n)
#define strdup(s) brisk_bstrdup(s)
#define fopen(p, m) brisk_tfopen(p, m)
#define fdopen(d, m) brisk_tfdopen(d, m)
#define fclose(f) brisk_tfclose(f)
#define getline(l, c, f) brisk_tgetline(l, c, f)
#endif
#else
static inline void brisk_persist(const void *p) { (void)p; }
static inline void brisk_oom_resume(void) { }
/* (the command line: the try variants are the C library's functions, through brisk.h's mapping where a file has it) */
#define brisk_try_malloc(n) malloc(n)
#define brisk_try_calloc(k, n) calloc(k, n)
#define brisk_try_realloc(p, n) realloc(p, n)
#define brisk_try_memalign(p, a, n) posix_memalign(p, a, n)
#define brisk_try_malloc_c(n) (malloc)(n)
#define brisk_try_calloc_c(k, n) (calloc)(k, n)
#define brisk_try_realloc_c(p, n) (realloc)(p, n)
#endif
#endif
