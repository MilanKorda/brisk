/*
 * (8 December 2026, the C library's audit, ISSUES 978) The registry of a solve's allocations (alloc.h says what it is for
 * and how the solver uses it). Library only: the command line compiles this file to nothing.
 *
 * The table: the addresses of the live tracked blocks, in 64 stripes chosen by a hash of the address, each an open-addressing
 * table (linear probing) of its own with its own lock (a spin lock: the work under it is a few loads and stores), grown by
 * doubling when half full. An entry holds the address and the generation of the tracked call that made the block. An entry
 * whose generation is below the outermost call's first one (g_base) is an empty slot: when the outermost call ends, the
 * whole table is empty without a pass over it. Removal moves the entries that follow back (no tombstones), so a probe ends
 * at the first empty slot.
 */
#if defined(BRISK_LIBRARY)
#if defined(BRISK_ALLOC_TEST) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE        /* (dladdr's Dl_info) */
#endif
#define BRISK_ALLOC_IMPL
#define BRISK_NO_IO_MACROS
#include "brisk.h"
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <sched.h>
#include <time.h>
#include <pthread.h>
#if defined(BRISK_ALLOC_TEST)
#include <dlfcn.h>
#endif

/* (main.c) a failed allocation of a tracked solve: returns when the null pointer is to be returned, else ends the solve */
void brisk_oom(size_t n);
/* the allocator under the registry: brisk.h's (on macOS the blocks of 128 bytes or more aligned to 256 bytes; elsewhere the C
 * library's), and the C library's own for the callers that asked for it */
static inline void *u_malloc(size_t n) { return malloc(n); }
static inline void *u_calloc(size_t k, size_t n) { return calloc(k, n); }
static inline void *u_realloc(void *p, size_t n) { return realloc(p, n); }
static inline int u_memalign(void **p, size_t a, size_t n) { return posix_memalign(p, a, n); }

typedef struct {
    uintptr_t a; uint64_t g;
#if defined(BRISK_ALLOC_TEST)
    void *site, *site1;      /* (the allocation's caller, and its caller: the test build has frame pointers) */
#endif
} Ent;
typedef struct {
    int lk; uint64_t base; size_t n, cap; Ent *t;
} __attribute__((aligned(64))) Stripe;
#define NSTRIPE 64
static Stripe g_st[NSTRIPE];
static uint64_t g_gen;      /* the generation of the blocks allocated now; 0: no tracking (outside a solve) */
static uint64_t g_base;     /* the outermost tracked call's generation: entries below it are empty slots */
static uint64_t g_next;     /* the last generation given (atomic: helper threads take theirs, brisk_thread_track_begin) */
/* a helper thread's own generation while it runs under its guard (BRISK_THREAD_GUARD, brisk.h): its blocks are freed when
 * its guarded call is ended by a fatal error, while the solve goes on (0: the solve's) */
static _Thread_local uint64_t t_gen; static _Thread_local int t_depth;
static inline uint64_t gen_of(uint64_t g) { return t_gen ? t_gen : g; }
#define NLEVEL 32
static int g_depth;
static pthread_t g_owner;     /* the thread that began the outermost tracked call (brisk_track_nest_begin) */
static uint64_t g_lv[NLEVEL];

static inline uint64_t ahash(uintptr_t a) { return (uint64_t)(a >> 4) * 0x9E3779B97F4A7C15ull; }
static inline Stripe *stripe_of(uint64_t h) { return &g_st[h >> 58]; }
static inline size_t home(uint64_t h, size_t cap) { return (size_t)(h >> 20) & (cap - 1); }
static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
static inline void s_lock(Stripe *s) {
    int k = 0;
    while (__atomic_exchange_n(&s->lk, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(&s->lk, __ATOMIC_RELAXED)) { if (++k < 2000) cpu_relax(); else sched_yield(); }
}
static inline void s_unlock(Stripe *s) { __atomic_store_n(&s->lk, 0, __ATOMIC_RELEASE); }
/* the stripe as of this outermost call: empty when it was last used under another */
static inline void s_fresh(Stripe *s, uint64_t base) { if (s->base != base) { s->base = base; s->n = 0; } }

static int s_grow(Stripe *s, uint64_t base) {
    const size_t cap = s->cap ? 2 * s->cap : 256;
    Ent *t = calloc(cap, sizeof(Ent));
    if (!t) return -1;
    for (size_t i = 0; i < s->cap; i++) if (s->t[i].g >= base) {
        size_t j = home(ahash(s->t[i].a), cap);
        while (t[j].g) j = (j + 1) & (cap - 1);
        t[j] = s->t[i];
    }
    free(s->t); s->t = t; s->cap = cap;
    return 0;
}
/* under the stripe's lock; -1 when the table could not grow */
static int s_insert(Stripe *s, uint64_t h, uintptr_t a, uint64_t g, uint64_t base, void *site, void *site1) {
    s_fresh(s, base);
    if (2 * (s->n + 1) > s->cap && s_grow(s, base)) return -1;
    const size_t m = s->cap - 1;
    size_t i = home(h, s->cap);
    while (s->t[i].g >= base && s->t[i].a != a) i = (i + 1) & m;
    if (s->t[i].g < base) s->n++;       /* (else: an address freed outside the registry and given again; its entry replaced) */
    s->t[i].a = a; s->t[i].g = g;
#if defined(BRISK_ALLOC_TEST)
    s->t[i].site = site; s->t[i].site1 = site1;
#else
    (void)site; (void)site1;
#endif
    return 0;
}
/* under the stripe's lock: the entry of a, removed; its generation (0: none) */
static uint64_t s_remove(Stripe *s, uint64_t h, uintptr_t a, uint64_t base) {
    if (s->base != base || !s->n) return 0;
    const size_t m = s->cap - 1;
    size_t i = home(h, s->cap);
    while (s->t[i].g >= base) {
        if (s->t[i].a == a) {
            const uint64_t g = s->t[i].g;
            for (size_t j = i;;) {          /* the entries that follow and may move back into the hole */
                j = (j + 1) & m;
                if (s->t[j].g < base) break;
                const size_t k = home(ahash(s->t[j].a), s->cap);
                if (i <= j ? (i < k && k <= j) : (i < k || k <= j)) continue;
                s->t[i] = s->t[j]; i = j;
            }
            s->t[i].a = 0; s->t[i].g = 0;
            s->n--;
            return g;
        }
        i = (i + 1) & m;
    }
    return 0;
}

#if defined(BRISK_ALLOC_TEST)
static long g_ft_k, g_ft_n;
void brisk_alloc_test_arm(long k) { __atomic_store_n(&g_ft_n, 0, __ATOMIC_RELAXED); __atomic_store_n(&g_ft_k, k, __ATOMIC_RELAXED); }
long brisk_alloc_test_count(void) { return __atomic_load_n(&g_ft_n, __ATOMIC_RELAXED); }
void __sanitizer_print_stack_trace(void) __attribute__((weak));
/* (BRISK_ALLOC_FAILMIN=<bytes>: only the allocations of at least that many bytes are counted, and the k-th of them fails: a
 * large block made to fail at a chosen place) */
static size_t ft_min(void) { static long long m = -1; if (m < 0) { const char *e = getenv("BRISK_ALLOC_FAILMIN"); m = e ? atoll(e) : 0; } return (size_t)m; }
static inline int ft_fail(size_t sz) {
    if (sz < ft_min()) return 0;
    const long n = __atomic_add_fetch(&g_ft_n, 1, __ATOMIC_RELAXED);
    static int ls = -1; if (ls < 0) ls = getenv("BRISK_ALLOC_LISTSTACK") != NULL;   /* (every counted allocation listed, for a study) */
    if (ls && __sanitizer_print_stack_trace) { fprintf(stderr, "counted allocation %ld: %zu bytes\n", n, sz); __sanitizer_print_stack_trace(); }
    if (n != __atomic_load_n(&g_ft_k, __ATOMIC_RELAXED)) return 0;
    static int st = -1; if (st < 0) st = getenv("BRISK_ALLOC_FAILSTACK") != NULL;     /* (the failing site, for a study) */
    if (st && __sanitizer_print_stack_trace) __sanitizer_print_stack_trace();
    return 1;
}
#define SITE __builtin_return_address(0)
#define SITE1 __builtin_return_address(1)
#else
#define ft_fail(sz) 0
#define SITE NULL
#define SITE1 NULL
#endif

/* p (just allocated, tracking on) recorded with generation g; NULL (p freed) when the table could not grow */
static void *track(void *p, uint64_t g, void *site, void *site1) {
    if (!p) return NULL;
    const uint64_t h = ahash((uintptr_t)p), base = __atomic_load_n(&g_base, __ATOMIC_RELAXED);
    Stripe *s = stripe_of(h);
    s_lock(s); const int r = s_insert(s, h, (uintptr_t)p, g, base, site, site1); s_unlock(s);
    if (r) { free(p); return NULL; }
    return p;
}
static uint64_t untrack(const void *p) {
    const uint64_t h = ahash((uintptr_t)p), base = __atomic_load_n(&g_base, __ATOMIC_RELAXED);
    Stripe *s = stripe_of(h);
    s_lock(s); const uint64_t g = s_remove(s, h, (uintptr_t)p, base); s_unlock(s);
    return g;
}

/* (8 December 2026, ISSUES 978) a failed allocation, of any size: brisk_oom (main.c) ends the call (the solve, or an untracked
 * call: the small-QP call, the models' re-solves) where its jump can be taken, else the null pointer is returned (inside a
 * parallel region without a guard: the failure is remembered, the region's own handling applies; outside any call: the C
 * library's behaviour). The try variants (brisk_try_*, alloc.h) never come here: their callers take their own way out */
static void *fail(size_t n) { brisk_oom(n); return NULL; }
static inline size_t prod(size_t k, size_t n) { return n && k > (size_t)-1 / n ? (size_t)-1 : k * n; }
/* t: a try variant (the null pointer returned, nothing else); c: the C library's allocator itself (socp.c) */
static inline __attribute__((always_inline)) void *a_malloc(size_t n, int t, int c, void *site, void *site1) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    if (!g) { void *p = c ? (malloc)(n) : u_malloc(n); return p || t ? p : fail(n); }
    void *p = ft_fail(n) ? NULL : track(c ? (malloc)(n) : u_malloc(n), gen_of(g), site, site1);
    return p || t ? p : fail(n);
}
static inline __attribute__((always_inline)) void *a_calloc(size_t k, size_t n, int t, int c, void *site, void *site1) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    if (!g) { void *p = c ? (calloc)(k, n) : u_calloc(k, n); return p || t ? p : fail(prod(k, n)); }
    void *p = ft_fail(prod(k, n)) ? NULL : track(c ? (calloc)(k, n) : u_calloc(k, n), gen_of(g), site, site1);
    return p || t ? p : fail(prod(k, n));
}
void *brisk_tmalloc(size_t n) { return a_malloc(n, 0, 0, SITE, SITE1); }
void *brisk_tcalloc(size_t k, size_t n) { return a_calloc(k, n, 0, 0, SITE, SITE1); }
void *brisk_tmalloc_c(size_t n) { return a_malloc(n, 0, 1, SITE, SITE1); }
void *brisk_tcalloc_c(size_t k, size_t n) { return a_calloc(k, n, 0, 1, SITE, SITE1); }
void *brisk_ttry_malloc(size_t n) { return a_malloc(n, 1, 0, SITE, SITE1); }
void *brisk_ttry_calloc(size_t k, size_t n) { return a_calloc(k, n, 1, 0, SITE, SITE1); }
void *brisk_ttry_malloc_c(size_t n) { return a_malloc(n, 1, 1, SITE, SITE1); }
void *brisk_ttry_calloc_c(size_t k, size_t n) { return a_calloc(k, n, 1, 1, SITE, SITE1); }
/* realloc keeps the block's state: tracked with its generation, or untracked. A failure leaves the block as it was (the C
 * library's rule); realloc(p, 0) that frees p is no failure */
static inline __attribute__((always_inline)) void *re(void *p, size_t n, int t, int c, void *site, void *site1) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    if (!g) { void *q = c ? (realloc)(p, n) : u_realloc(p, n); return q || t || !n ? q : fail(n); }
    if (!p) { void *q = ft_fail(n) ? NULL : track(c ? (malloc)(n) : u_malloc(n), gen_of(g), site, site1); return q || t ? q : fail(n); }
#if defined(__GLIBC__)
    if (n == 0) { untrack(p); free(p); return NULL; }     /* (glibc's realloc(p, 0): free(p)) */
#endif
    if (ft_fail(n)) return t ? NULL : fail(n);
    const uint64_t pg = untrack(p);
    void *q = c ? (realloc)(p, n) : u_realloc(p, n);
    if (pg) {
        /* (when the table cannot grow, q stays untracked: it is valid, and the old block is gone) */
        const uint64_t h = ahash((uintptr_t)(q ? q : p)), base = __atomic_load_n(&g_base, __ATOMIC_RELAXED);
        Stripe *s = stripe_of(h);
        s_lock(s); (void)s_insert(s, h, (uintptr_t)(q ? q : p), pg, base, site, site1); s_unlock(s);
    }
    return q || t ? q : fail(n);
}
void *brisk_trealloc(void *p, size_t n) { return re(p, n, 0, 0, SITE, SITE1); }
void *brisk_trealloc_c(void *p, size_t n) { return re(p, n, 0, 1, SITE, SITE1); }
void *brisk_ttry_realloc(void *p, size_t n) { return re(p, n, 1, 0, SITE, SITE1); }
void *brisk_ttry_realloc_c(void *p, size_t n) { return re(p, n, 1, 1, SITE, SITE1); }
void brisk_tfree(void *p) {
    if (!p) return;
    if (__atomic_load_n(&g_gen, __ATOMIC_RELAXED)) untrack(p);
    free(p);
}
static inline __attribute__((always_inline)) int a_memalign(void **p, size_t a, size_t n, int t, void *site, void *site1) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    if (!g) { const int r = u_memalign(p, a, n); if (r && !t) fail(n); return r; }
    if (ft_fail(n)) { if (!t) fail(n); return ENOMEM; }
    const int r = u_memalign(p, a, n);
    if (r) { if (!t) fail(n); return r; }
    if (!track(*p, gen_of(g), site, site1)) { *p = NULL; if (!t) fail(n); return ENOMEM; }
    return 0;
}
int brisk_tposix_memalign(void **p, size_t a, size_t n) { return a_memalign(p, a, n, 0, SITE, SITE1); }
int brisk_ttry_memalign(void **p, size_t a, size_t n) { return a_memalign(p, a, n, 1, SITE, SITE1); }
void *brisk_taligned_alloc(size_t a, size_t n) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    if (!g) { void *p = aligned_alloc(a, n); return p ? p : fail(n); }
    void *p = ft_fail(n) ? NULL : track(aligned_alloc(a, n), gen_of(g), SITE, SITE1);
    return p ? p : fail(n);
}
char *brisk_tstrdup(const char *s) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    if (!g) { char *p = strdup(s); return p ? p : fail(strlen(s) + 1); }
    char *p = ft_fail(strlen(s) + 1) ? NULL : track(strdup(s), gen_of(g), SITE, SITE1);
    return p ? p : fail(strlen(s) + 1);
}
/* ---- the files of a solve: a short list (a solve has a few open at a time) ---- */
static struct { FILE *f; uint64_t g; } *g_fl; static int g_nfl, g_capfl;
static pthread_mutex_t g_fl_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE *file_track(FILE *f, uint64_t g) {
    if (!f) return NULL;
    pthread_mutex_lock(&g_fl_mu);
    int ok = 1;
    if (g_nfl == g_capfl) {
        const int cap = g_capfl ? 2 * g_capfl : 16;
        void *t = realloc(g_fl, sizeof(*g_fl) * (size_t)cap);
        if (t) { g_fl = t; g_capfl = cap; } else ok = 0;
    }
    if (ok) { g_fl[g_nfl].f = f; g_fl[g_nfl].g = g; g_nfl++; }
    pthread_mutex_unlock(&g_fl_mu);
    if (!ok) { fclose(f); errno = ENOMEM; return NULL; }
    return f;
}
FILE *brisk_tfopen(const char *path, const char *mode) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    FILE *f = fopen(path, mode);
    return g ? file_track(f, g) : f;
}
FILE *brisk_tfdopen(int fd, const char *mode) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    FILE *f = fdopen(fd, mode);
    return g ? file_track(f, g) : f;
}
int brisk_tfclose(FILE *f) {
    if (f && __atomic_load_n(&g_nfl, __ATOMIC_RELAXED)) {
        pthread_mutex_lock(&g_fl_mu);
        for (int k = g_nfl - 1; k >= 0; k--) if (g_fl[k].f == f) { g_fl[k] = g_fl[--g_nfl]; break; }
        pthread_mutex_unlock(&g_fl_mu);
    }
    return fclose(f);
}
/* the files of generation L or later closed (an aborted call); the ones of a finished outermost call forgotten */
static void files_end(uint64_t L, int close_them) {
    pthread_mutex_lock(&g_fl_mu);
    for (int k = g_nfl - 1; k >= 0; k--) if (g_fl[k].g >= L) { if (close_them) fclose(g_fl[k].f); g_fl[k] = g_fl[--g_nfl]; }
    pthread_mutex_unlock(&g_fl_mu);
}
/* getline: the buffer is the C library's (it may move it); its record moved with it, a new one recorded as the solve's */
long brisk_tgetline(char **line, size_t *cap, FILE *f) {
    const uint64_t g = __atomic_load_n(&g_gen, __ATOMIC_RELAXED);
    if (!g) return (long)getline(line, cap, f);
    const uint64_t pg = *line ? untrack(*line) : g;
    const long r = (long)getline(line, cap, f);
    if (*line && pg) {
        const uint64_t h = ahash((uintptr_t)*line), base = __atomic_load_n(&g_base, __ATOMIC_RELAXED);
        Stripe *s = stripe_of(h);
        s_lock(s); (void)s_insert(s, h, (uintptr_t)*line, pg, base, SITE, SITE1); s_unlock(s);
    }
    return r;
}
void brisk_persist(const void *p) {
    if (p && __atomic_load_n(&g_gen, __ATOMIC_RELAXED)) untrack(p);
}

#if defined(BRISK_ALLOC_TEST)
/* (a test: BRISK_ALLOC_SURVIVORS=1) the tracked blocks still live at an outermost call's normal end, by the place that
 * allocated them: the result handed to the caller, the caches kept across solves (each must be in REGISTRY.md, taken out
 * of the registry), and what the solve did not free */
static void survivors(void) {
    static int on = -1; if (on < 0) on = getenv("BRISK_ALLOC_SURVIVORS") != NULL;
    if (!on) return;
    for (int k = 0; k < NSTRIPE; k++) {
        Stripe *s = &g_st[k];
        if (s->base != g_base) continue;
        for (size_t i = 0; i < s->cap; i++) if (s->t[i].g >= g_base) {
            Dl_info d; memset(&d, 0, sizeof d);
            if (dladdr(s->t[i].site, &d) && d.dli_fbase)
                fprintf(stderr, "[alloc survivor] 0x%lx 0x%lx\n", (unsigned long)((char *)s->t[i].site - (char *)d.dli_fbase), (unsigned long)((char *)s->t[i].site1 - (char *)d.dli_fbase));
            else fprintf(stderr, "[alloc survivor] %p\n", s->t[i].site);
        }
    }
}
#endif

/* every block of generation L or later freed (an aborted call): the stripes rebuilt from the entries that stay */
#if defined(BRISK_ALLOC_TEST)
/* the bytes of the registry's own tables (the fault-injection driver subtracts them from the heap it measures) */
size_t brisk_alloc_test_own_bytes(void) {
    size_t b = 0;
    for (int k = 0; k < NSTRIPE; k++) b += g_st[k].cap * sizeof(Ent);
    pthread_mutex_lock(&g_fl_mu); b += (size_t)g_capfl * sizeof(*g_fl); pthread_mutex_unlock(&g_fl_mu);
    return b;
}
#endif
/* every tracked block of generation L or later (exact: of generation L only) freed */
static void reclaim(uint64_t L, int exact) {
    const uint64_t base = g_base;
    for (int k = 0; k < NSTRIPE; k++) {
        Stripe *s = &g_st[k];
        s_lock(s);
        if (s->base == base && s->n) {
            size_t keep = 0;
            for (size_t i = 0; i < s->cap; i++) if (s->t[i].g >= base) { if (exact ? s->t[i].g == L : s->t[i].g >= L) { free((void *)s->t[i].a); s->t[i].g = 0; } else keep++; }
            /* (the freed entries emptied; the kept ones put back in order) */
            Ent *kept = keep ? malloc(keep * sizeof(Ent)) : NULL;
            size_t nk = 0;
            if (kept) for (size_t i = 0; i < s->cap; i++) if (s->t[i].g >= base) kept[nk++] = s->t[i];
            memset(s->t, 0, s->cap * sizeof(Ent)); s->n = 0;
            for (size_t i = 0; i < nk; i++) {
                size_t j = home(ahash(kept[i].a), s->cap);
                while (s->t[j].g) j = (j + 1) & (s->cap - 1);
                s->t[j] = kept[i]; s->n++;
            }
            free(kept);       /* (kept could not be allocated: those blocks stay, untracked) */
        }
        s_unlock(s);
    }
}

void brisk_track_begin(void) {
    uint64_t g;
    g = __atomic_add_fetch(&g_next, 1, __ATOMIC_RELAXED);
    if (g_depth == 0) { __atomic_store_n(&g_base, g, __ATOMIC_RELAXED); g_owner = pthread_self(); }
    if (g_depth < NLEVEL) g_lv[g_depth] = g; else g = g_lv[NLEVEL - 1];
    g_depth++;
#if defined(BRISK_ALLOC_TEST)
    if (g_depth == 1) {
        static int env = 1;
        if (env) { env = 0; const char *e = getenv("BRISK_ALLOC_FAIL"); if (e) brisk_alloc_test_arm(atol(e)); }
    }
#endif
    __atomic_store_n(&g_gen, g, __ATOMIC_RELEASE);
}
/* (9 December 2026, ISSUES 978) a solver's own way out of a failed allocation that returns to its caller (the SOCP solver's
 * outermost return point, socp.c): its call under a generation of its own, so that the return point frees what the failed
 * attempt held (brisk_track_end(1)) while the solve goes on. Only on the thread that runs the solve, outside a helper's guard
 * (and the caller outside parallel regions): elsewhere 0 and nothing begun. */
/* the depth of tracked calls now; brisk_track_end_at(d0, aborted): the end of the call begun at depth d0, the levels a jump
 * past their own end left above it ended with it (an abort frees every generation from that call's on) */
int brisk_track_depth(void) { return g_depth; }
void brisk_track_end_at(int d0, int aborted) {
    if (d0 < 0) d0 = 0;
    if (g_depth > d0 + 1) g_depth = d0 + 1;
    brisk_track_end(aborted);
}
int brisk_track_nest_begin(void) {
    if (!__atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) || t_depth > 0 || g_depth <= 0 || !pthread_equal(g_owner, pthread_self())) return 0;
    brisk_track_begin();
    return 1;
}
void brisk_track_end(int aborted) {
    if (g_depth <= 0) return;
    const int d = --g_depth;
    /* (beyond NLEVEL nested calls share the deepest generation: only the call at depth NLEVEL - 1 reclaims it) */
    if (aborted && d < NLEVEL) { files_end(g_lv[d], 1); reclaim(g_lv[d], 0); }
    else if (d == 0) files_end(g_lv[0], 0);
#if defined(BRISK_ALLOC_TEST)
    if (d == 0 && !aborted) survivors();
#endif
    __atomic_store_n(&g_gen, d ? g_lv[d - 1 < NLEVEL ? d - 1 : NLEVEL - 1] : 0, __ATOMIC_RELEASE);
}

void brisk_thread_track_begin(void) {
    if (t_depth++ > 0) return;      /* (a guard inside a guard: the outer one's generation) */
    t_gen = __atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) ? __atomic_add_fetch(&g_next, 1, __ATOMIC_RELAXED) : 0;
}
void brisk_thread_track_end(int aborted) {
    if (t_depth <= 0 || --t_depth > 0) return;
    /* (the solve still running: its other threads use the table meanwhile, each stripe under its lock) */
    if (aborted && t_gen && __atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) && t_gen >= __atomic_load_n(&g_base, __ATOMIC_RELAXED)) reclaim(t_gen, 1);
    t_gen = 0;
}
/* ---- the solver's helper threads, stopped before an abort's jump (alloc.h) ---- */
#define NHELPER 32
static struct { pthread_t th, owner; volatile int *stop; int used, detached, done; } g_hl[NHELPER];
static pthread_mutex_t g_hl_mu = PTHREAD_MUTEX_INITIALIZER;
static int hl_find(pthread_t th) { for (int k = 0; k < NHELPER; k++) if (g_hl[k].used && pthread_equal(g_hl[k].th, th)) return k; return -1; }
void brisk_helper_add(pthread_t th, volatile int *stop) {
    pthread_mutex_lock(&g_hl_mu);
    for (int k = 0; k < NHELPER; k++) if (!g_hl[k].used) {
        g_hl[k].th = th; g_hl[k].owner = pthread_self(); g_hl[k].stop = stop; g_hl[k].used = 1; g_hl[k].detached = g_hl[k].done = 0;
        break;
    }
    pthread_mutex_unlock(&g_hl_mu);
}
void brisk_helper_joined(pthread_t th) {
    pthread_mutex_lock(&g_hl_mu); const int k = hl_find(th); if (k >= 0) g_hl[k].used = 0; pthread_mutex_unlock(&g_hl_mu);
}
void brisk_helper_detached(pthread_t th) {
    pthread_mutex_lock(&g_hl_mu);
    const int k = hl_find(th);
    if (k >= 0) { if (g_hl[k].done) g_hl[k].used = 0; else g_hl[k].detached = 1; }
    pthread_mutex_unlock(&g_hl_mu);
}
void brisk_helper_quiet(void) {
    pthread_mutex_lock(&g_hl_mu);
    const int k = hl_find(pthread_self());
    if (k >= 0) g_hl[k].stop = NULL;
    pthread_mutex_unlock(&g_hl_mu);
}
void brisk_helper_done(void) {
    pthread_mutex_lock(&g_hl_mu);
    const int k = hl_find(pthread_self());
    if (k >= 0) { if (g_hl[k].detached) g_hl[k].used = 0; else g_hl[k].done = 1; }
    pthread_mutex_unlock(&g_hl_mu);
}
/* every helper told to stop; the ones this thread started joined; the detached ones (they end by themselves) waited for */
/* all: every helper; else only the ones this thread started (a helper thread's guard: its own jobs, never the solve's others) */
static void helpers_stop(int all) {
    const pthread_t self = pthread_self();
    pthread_t mine[NHELPER]; int nm = 0;
    pthread_mutex_lock(&g_hl_mu);
    for (int k = 0; k < NHELPER; k++) if (g_hl[k].used && (all || pthread_equal(g_hl[k].owner, self))) {
        if (!g_hl[k].done && g_hl[k].stop) __atomic_store_n(g_hl[k].stop, 1, __ATOMIC_RELEASE);
        if (!g_hl[k].detached && pthread_equal(g_hl[k].owner, self)) mine[nm++] = g_hl[k].th;
    }
    pthread_mutex_unlock(&g_hl_mu);
    for (int k = 0; k < nm; k++) { pthread_join(mine[k], NULL); brisk_helper_joined(mine[k]); }
    for (;;) {
        int left = 0;
        pthread_mutex_lock(&g_hl_mu);
        for (int k = 0; k < NHELPER; k++) if (g_hl[k].used && g_hl[k].detached && (all || pthread_equal(g_hl[k].owner, self))) left++;
        pthread_mutex_unlock(&g_hl_mu);
        if (!left) break;
        const struct timespec ts = { 0, 1000000 }; nanosleep(&ts, NULL);
    }
}
void brisk_helpers_stop(void) { helpers_stop(1); }
void brisk_helpers_stop_own(void) { helpers_stop(0); }
#else
typedef int brisk_alloc_unused_;     /* (the command line: nothing here) */
#endif
