/* mpcipm.c (9 December 2026, the QP developer; plan item 5, bench/qp_r10/PLAN.md): the primal-dual interior-point method
 * for MPC problems given by their stages (mpcipm.h), the Newton systems solved by the Riccati recursion.
 *
 * Every finite side of a constraint (a bound of a state or an input, or a row C x + D u) has its slack t >= 0 and its
 * multiplier lam >= 0: t = sg (e'z - bound) + s, sg = +1 on a lower side and -1 on an upper one, e the constraint's row in
 * the stage's variables; s >= 0 (multiplier mu) only on a soft side. A Newton step eliminates t, lam, s and mu side by
 * side: with a = lam / t and b = mu / s, a hard side adds a e e' to the stage's Hessian and a soft one a (Z + b) / (Z + a +
 * b) e e' (its slack s eliminated in its own row), so the Newton system keeps the stages' structure,
 *
 *     minimize  sum_k 1/2 dz_k' Ht_k dz_k + gt_k' dz_k   subject to  dx_{k+1} = A_k dx_k + B_k du_k + rb_k,  dx_0 = 0,
 *
 * solved by the Riccati recursion (Rao, Wright and Rawlings 1998) in its square-root form (HPIPM's, Frison and Diehl 2020):
 * with L_{k+1} a lower factor of P_{k+1}, the stage's matrix M_k = Ht_k + [B'; A'] P_{k+1} [B A] (the inputs first) is
 * formed as Ht_k + W W', W = [B'; A'] L_{k+1}, and factored, M_k = F F'. F's input block factors the inputs' reduced
 * Hessian, its lower left block is the gain's transpose K', its state block is a factor of P_k = M_xx - K'K (the next
 * stage's L). The solve: backward w = L (L' rb) + p, [h; f] = gt + [B'; A'] w, h <- F_uu^-1 h, p_k = f - K'h; forward du =
 * -F_uu^-T (K dx + h), dx_{k+1} = A dx + B du + rb, the dynamics' multipliers pi_k = L (L' dx_{k+1}) + p_{k+1}. One
 * factorization an iteration and two solves (Mehrotra's predictor and corrector), work linear in N and cubic in a stage's
 * size.
 *
 * The layout: a stage's variables in the order (u, x), its vectors and the columns of its matrices padded with zeros to a
 * multiple of four entries and aligned, so that every inner loop runs over whole groups of four (no remainder, one vector
 * operation a group); the upper triangle of each factor is kept zero, so that products with a factor's state block run
 * over whole aligned columns. The sums are in a fixed order (the same bits at any thread count). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdio.h>
#include "mpcipm.h"
static int g_dbg = -1;

#define R4(n) (((n) + 3) & ~3)

struct MpcIpm {
    int gaprel;         /* (10 December 2026) the stop test on the duality gap relative to the objective, as the QP solver's (the QP
                         * model's route, qpmpc.c); 0: the complementarity's average, as HPIPM */
    int N, *nx, *nu, *ng, *ld, *oz, *ox1, *sp, nsd, nzt, nxt, wmax;
    int *si, *pos, *gix, *nxs, nsoft; signed char *sg; char *soft;
    double *t, *lam, *s, *mu, *dt, *dl, *ds, *dm, *rt, *rs, *aa, *bb, *aef, *kp, *rho, *den, *rc, *rm, *bdv, *zwv, *Zwv, *it;
    double *z, *dz, *hz, *gt, *cv, *hh, *pi, *pin, *rb, *wk;
    size_t *oH, *oB, *oM, *oD; /* the stages' matrices: H0 and F (ld x nz), BA (ld x nx1: [B A]'), BAm (R4(nx1) x nz: [B A], for the
                                * forward sweep's product by rows), DC (ld x ng) */
    double *H0, *F, *BA, *BAm, *DC;
    int have;
    double wmu0;               /* the complementarity of the last cold start (the warm start's test against it) */
    int wlvl, wused;           /* the warm start's level (0: the residual's hundredth, 1: low), the one this solve used (-1: none) */
    unsigned mver;             /* the version of the matrices in the layout (MpcQp's mver; 0: none) */
    double *rd0;               /* the dual residual's terms without the multipliers (kept for the pass after a warm start's re-centring) */
    char *hdg;                 /* the stages whose cost matrix H0 is diagonal (S = 0, Q and R diagonal) */
    double *kd;                /* (10 December 2026) a direction kept while a centrality corrector is tried: dz, pin, dt, dl, ds, dm */
    double fsr, cgam, cgsum;   /* a factorization's work in solves; the correctors' expected share of their step and its sums */
    double *sv;                /* (10 December 2026) the warm start's other candidate while both are measured: z, pi, t, lam, s, mu,
                                * and the first one's residual pass (rb, hz, rd0); allocated at the first use */
    double *od; int odok;      /* (10 December 2026) the last solution's data (c, b, the sides' bounds and soft weights), valid (odok)
                                * while the matrices are the same: the last solution's residual on new data from their change */
    int cgn, ncorr;
};

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int fin(double v) { return fabs(v) < 1e20; }
static double *aal(size_t n) {      /* zeroed, 64-byte aligned */
    const size_t b = ((n + 8) * sizeof(double) + 63) & ~(size_t)63;
    double *p = aligned_alloc(64, b);
    if (p) memset(p, 0, b);
    return p;
}

/* the kernels: n a multiple of four, the arrays aligned and padded with zeros */
static inline void ax(int n, double *restrict y, const double *restrict x, double a) {          /* y += a x */
    for (int i = 0; i < n; i += 4) { y[i] += x[i] * a; y[i + 1] += x[i + 1] * a; y[i + 2] += x[i + 2] * a; y[i + 3] += x[i + 3] * a; }
}
static inline void ax4(int n, double *restrict y, const double *restrict x0, const double *restrict x1, const double *restrict x2, const double *restrict x3,
                       double a0, double a1, double a2, double a3) {                            /* y += a0 x0 + a1 x1 + a2 x2 + a3 x3, in that order */
    for (int i = 0; i < n; i += 4)
        for (int l = 0; l < 4; l++) y[i + l] = (((y[i + l] + x0[i + l] * a0) + x1[i + l] * a1) + x2[i + l] * a2) + x3[i + l] * a3;
}
/* y += X a (X's columns of ld, m columns) */
static inline void gemv(int n, int m, const double *X, int ld, const double *a, double *restrict y) {
    int j = 0;
    for (; j + 4 <= m; j += 4) ax4(n, y, X + (size_t)j * ld, X + (size_t)(j + 1) * ld, X + (size_t)(j + 2) * ld, X + (size_t)(j + 3) * ld, a[j], a[j + 1], a[j + 2], a[j + 3]);
    for (; j < m; j++) ax(n, y, X + (size_t)j * ld, a[j]);
}
static inline double dotp(int n, const double *restrict a, const double *restrict b) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < n; i += 4) { s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3]; }
    return (s0 + s1) + (s2 + s3);
}

#if (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))) && !defined(BRISK_MPCIPM_NOSIMD)
#include <immintrin.h>
#define MK 1
#define HFMA(a, b, c) fma(a, b, c)   /* a product with a diagonal matrix, as the kernels' fused sums */
/* Register-blocked tiles for the factorization (the general QP solver's stage kernels, qpstage.c's qk_tile, with this
 * method's pivot rule): a tile of the result of up to MR = MNV MV rows and MV columns (MV doubles a vector register: 8
 * with AVX-512, 4 with AVX2) is kept in the registers over the whole inner sum, C := C +- X[:, p0:p1] Y[:, p0:p1]'. With
 * fac (a diagonal tile) its first nc columns are then factored in the registers: an input column's pivot that is not
 * positive sets *fail; a state column's pivot at or below 1e-14 of its value before the elimination (pd0) makes the
 * column zero (the factor's state block stays a factor of a semidefinite P_k). With T: the tile := tile T^-T (T lower;
 * a zero diagonal entry: a zero column). Each entry's sum runs over p in increasing order whatever the tile's shape, so
 * the two instruction sets give the same bits. Y's entry (c, p) is Y[c ycs + p ldy]. */
#if defined(__AVX512F__)
#define MV 8
typedef __m512d mv_t; typedef __mmask8 mm_t;
static inline mm_t mm_lanes(int lo, int hi) { const unsigned a = hi >= 8 ? 0xFFu : hi <= 0 ? 0u : (1u << hi) - 1u, b = lo <= 0 ? 0xFFu : (0xFFu << lo) & 0xFFu; return (mm_t)(a & b); }
#define MLOADM(m, p) _mm512_maskz_loadu_pd(m, p)
#define MSTOREM(p, m, v) _mm512_mask_storeu_pd(p, m, v)
#define MLOAD(p) _mm512_loadu_pd(p)
#define MSTORE(p, v) _mm512_storeu_pd(p, v)
#define MSET1(x) _mm512_set1_pd(x)
#define MZERO() _mm512_setzero_pd()
#define MFMA(a, b, c) _mm512_fmadd_pd(a, b, c)
#define MFNMA(a, b, c) _mm512_fnmadd_pd(a, b, c)
#define MMUL(a, b) _mm512_mul_pd(a, b)
#define MLANE(v, c) _mm512_permutexvar_pd(_mm512_set1_epi64(c), v)
#define MPUT(v, c, x) _mm512_mask_blend_pd((__mmask8)(1u << (c)), v, _mm512_set1_pd(x))
static inline double mv_first(mv_t v) { return _mm512_cvtsd_f64(v); }
#define MNV 3
#else
#define MV 4
typedef __m256d mv_t; typedef __m256i mm_t;
static inline mm_t mm_lanes(int lo, int hi) { return _mm256_setr_epi64x(lo <= 0 && 0 < hi ? -1 : 0, lo <= 1 && 1 < hi ? -1 : 0, lo <= 2 && 2 < hi ? -1 : 0, lo <= 3 && 3 < hi ? -1 : 0); }
#define MLOADM(m, p) _mm256_maskload_pd(p, m)
#define MSTOREM(p, m, v) _mm256_maskstore_pd(p, m, v)
#define MLOAD(p) _mm256_loadu_pd(p)
#define MSTORE(p, v) _mm256_storeu_pd(p, v)
#define MSET1(x) _mm256_set1_pd(x)
#define MZERO() _mm256_setzero_pd()
#define MFMA(a, b, c) _mm256_fmadd_pd(a, b, c)
#define MFNMA(a, b, c) _mm256_fnmadd_pd(a, b, c)
#define MMUL(a, b) _mm256_mul_pd(a, b)
static inline mv_t mv_lane(mv_t v, int c) { const __m256i ix = _mm256_setr_epi32(2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1);
    return _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(v), ix)); }
static inline mv_t mv_put(mv_t v, int c, double x) { return _mm256_blendv_pd(v, _mm256_set1_pd(x), _mm256_castsi256_pd(mm_lanes(c, c + 1))); }
#define MLANE(v, c) mv_lane(v, c)
#define MPUT(v, c, x) mv_put(v, c, x)
static inline double mv_first(mv_t v) { return _mm256_cvtsd_f64(v); }
#define MNV 2
#endif
#define MR (MNV * MV)
static inline __attribute__((always_inline)) void mk_tile(const int NV, int rows, const int nc, int p0, int p1, const double *X, int ldx, const double *Y, int ldy, int ycs,
        double *C, int ldc, int diag, const int sub, const double *T, int ldt, const double *pd0, int nuc, int *fail, int z0) {
    mv_t acc[3][MV];
    const int rl = rows - MV * (NV - 1), full = rl == MV;
    const mm_t ml = mm_lanes(0, rl);
    #pragma GCC unroll 8
    for (int c = 0; c < MV; c++) {
        #pragma GCC unroll 3
        for (int v = 0; v < NV; v++) {
            if (!(c < nc) || z0) { acc[v][c] = MZERO(); continue; }
            const int lo = v == 0 && diag ? c : 0, hi = v == NV - 1 ? rl : MV;
            acc[v][c] = lo == 0 && hi == MV ? MLOAD(C + (size_t)c * ldc + MV * v) : MLOADM(mm_lanes(lo, hi), C + (size_t)c * ldc + MV * v);
        }
    }
    for (int p = p0; p < p1; p++) {
        mv_t x[3]; const double *xp = X + (size_t)p * ldx, *yp = Y + (size_t)p * ldy;
        #pragma GCC unroll 3
        for (int v = 0; v < NV; v++) x[v] = v == NV - 1 && !full ? MLOADM(ml, xp + MV * v) : MLOAD(xp + MV * v);
        #pragma GCC unroll 8
        for (int c = 0; c < MV; c++) if (c < nc) {
            const mv_t b = MSET1(yp[(size_t)c * ycs]);
            #pragma GCC unroll 3
            for (int v = 0; v < NV; v++) acc[v][c] = sub ? MFNMA(x[v], b, acc[v][c]) : MFMA(x[v], b, acc[v][c]);
        }
    }
    if (pd0) {
        #pragma GCC unroll 8
        for (int c = 0; c < MV; c++) if (c < nc) {
            const double d = mv_first(MLANE(acc[0][c], c));
            double l, il;
            if (c < nuc) { if (!(d > 0)) { *fail = 1; l = il = 1; } else { l = sqrt(d); il = 1.0 / l; } }
            else if (!(d > 1e-14 * pd0[c]) || !(d < HUGE_VAL)) l = il = 0;
            else { l = sqrt(d); il = 1.0 / l; }
            const mv_t iv = MSET1(il);
            #pragma GCC unroll 3
            for (int v = 0; v < NV; v++) acc[v][c] = MMUL(acc[v][c], iv);
            acc[0][c] = MPUT(acc[0][c], c, l);
            #pragma GCC unroll 8
            for (int q = 0; q < MV; q++) if (q > c && q < nc) {
                const mv_t b = MLANE(acc[0][c], q);
                #pragma GCC unroll 3
                for (int v = 0; v < NV; v++) acc[v][q] = MFNMA(acc[v][c], b, acc[v][q]);
            }
        }
    }
    if (T) {
        #pragma GCC unroll 8
        for (int c = 0; c < MV; c++) if (c < nc) {
            #pragma GCC unroll 8
            for (int q = 0; q < MV; q++) if (q < c) {
                const mv_t b = MSET1(T[(size_t)q * ldt + c]);
                #pragma GCC unroll 3
                for (int v = 0; v < NV; v++) acc[v][c] = MFNMA(acc[v][q], b, acc[v][c]);
            }
            const double tc = T[(size_t)c * ldt + c];
            const mv_t d = MSET1(tc != 0 ? 1.0 / tc : 0);
            #pragma GCC unroll 3
            for (int v = 0; v < NV; v++) acc[v][c] = MMUL(acc[v][c], d);
        }
    }
    #pragma GCC unroll 8
    for (int c = 0; c < MV; c++) if (c < nc) {
        #pragma GCC unroll 3
        for (int v = 0; v < NV; v++) {
            const int lo = v == 0 && diag ? c : 0, hi = v == NV - 1 ? rl : MV;
            if (lo == 0 && hi == MV) MSTORE(C + (size_t)c * ldc + MV * v, acc[v][c]);
            else MSTOREM(C + (size_t)c * ldc + MV * v, mm_lanes(lo, hi), acc[v][c]);
        }
    }
}
static void mk_tile_any(int rows, int nc, int p0, int p1, const double *X, int ldx, const double *Y, int ldy, int ycs, double *C, int ldc,
                        int diag, int sub, const double *T, int ldt, const double *pd0, int nuc, int *fail, int z0) {
    const int nv = (rows + MV - 1) / MV;
#define MK_CALL(NV_, NC_, SUB_) mk_tile(NV_, rows, NC_, p0, p1, X, ldx, Y, ldy, ycs, C, ldc, diag, SUB_, T, ldt, pd0, nuc, fail, z0)
#define MK_NV(NC_, SUB_) do { if (MNV >= 3 && nv >= 3) MK_CALL(MNV >= 3 ? 3 : 2, NC_, SUB_); else if (nv == 2) MK_CALL(2, NC_, SUB_); else MK_CALL(1, NC_, SUB_); } while (0)
    if (sub) { if (nc == MV) MK_NV(MV, 1); else MK_NV(nc, 1); }
    else { if (nc == MV) MK_NV(MV, 0); else MK_NV(nc, 0); }
#undef MK_NV
#undef MK_CALL
}
/* Products with a stage's matrices for the residuals and the solves. vgemv: y[0:n] += X[0:n, 0:m] a (columns of ld), each
 * entry's sum in column order by fused multiply-adds, the rows in register blocks of up to four vectors; with tri X is
 * lower triangular (its column j has no entry above row j). vgemvt: t[c] += X[:, c]' v over the rows from (tri ? c & ~3 :
 * 0) to n, in four lanes (row mod 4), each in row order, then (l0 + l1) + (l2 + l3). Both give the same bits with AVX2
 * and AVX-512. */
static inline __attribute__((always_inline)) void vg_blk(const int NV, int r0, int rows, int m, const double *X, int ld, const double *a, double *y) {
    mv_t acc[4]; const int rl = rows - MV * (NV - 1); const mm_t ml = mm_lanes(0, rl);
    #pragma GCC unroll 4
    for (int v = 0; v < NV; v++) acc[v] = v == NV - 1 ? MLOADM(ml, y + r0 + MV * v) : MLOAD(y + r0 + MV * v);
    for (int j = 0; j < m; j++) {
        const mv_t b = MSET1(a[j]); const double *x = X + (size_t)j * ld + r0;
        #pragma GCC unroll 4
        for (int v = 0; v < NV; v++) acc[v] = MFMA(v == NV - 1 ? MLOADM(ml, x + MV * v) : MLOAD(x + MV * v), b, acc[v]);
    }
    #pragma GCC unroll 4
    for (int v = 0; v < NV; v++) { if (v == NV - 1) MSTOREM(y + r0 + MV * v, ml, acc[v]); else MSTORE(y + r0 + MV * v, acc[v]); }
}
static void vgemv(int n, int m, const double *X, int ld, const double *a, double *y, int tri) {
    for (int r0 = 0; r0 < n; r0 += 4 * MV) {
        const int rows = n - r0 < 4 * MV ? n - r0 : 4 * MV, nv = (rows + MV - 1) / MV, me = tri && r0 + rows < m ? r0 + rows : m;
        if (nv == 4) vg_blk(4, r0, rows, me, X, ld, a, y); else if (nv == 3) vg_blk(3, r0, rows, me, X, ld, a, y);
        else if (nv == 2) vg_blk(2, r0, rows, me, X, ld, a, y); else vg_blk(1, r0, rows, me, X, ld, a, y);
    }
}
static inline double vg_red(__m256d s) { const __m128d lo = _mm256_castpd256_pd128(s), hi = _mm256_extractf128_pd(s, 1);
    const __m128d p = _mm_add_pd(lo, _mm_unpackhi_pd(lo, lo)), q = _mm_add_pd(hi, _mm_unpackhi_pd(hi, hi)); return _mm_cvtsd_f64(_mm_add_sd(p, q)); }
static void vgemvt(int n, int m, const double *X, int ld, const double *v, double *t, int tri) {
    const int n4 = n & ~3; const __m256i mt = _mm256_setr_epi64x(n4 < n ? -1 : 0, n4 + 1 < n ? -1 : 0, n4 + 2 < n ? -1 : 0, 0);
    const __m256d vt = _mm256_maskload_pd(v + n4, mt);
    int c = 0;
    for (; c + 4 <= m; c += 4) {
        const double *x0 = X + (size_t)c * ld, *x1 = x0 + ld, *x2 = x1 + ld, *x3 = x2 + ld;
        __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
        for (int i = tri ? c : 0; i < n4; i += 4) { const __m256d w = _mm256_loadu_pd(v + i);
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x0 + i), w, s0); s1 = _mm256_fmadd_pd(_mm256_loadu_pd(x1 + i), w, s1);
            s2 = _mm256_fmadd_pd(_mm256_loadu_pd(x2 + i), w, s2); s3 = _mm256_fmadd_pd(_mm256_loadu_pd(x3 + i), w, s3); }
        if (n4 < n && (!tri || c < n)) { s0 = _mm256_fmadd_pd(_mm256_maskload_pd(x0 + n4, mt), vt, s0); s1 = _mm256_fmadd_pd(_mm256_maskload_pd(x1 + n4, mt), vt, s1);
                                         s2 = _mm256_fmadd_pd(_mm256_maskload_pd(x2 + n4, mt), vt, s2); s3 = _mm256_fmadd_pd(_mm256_maskload_pd(x3 + n4, mt), vt, s3); }
        t[c] += vg_red(s0); t[c + 1] += vg_red(s1); t[c + 2] += vg_red(s2); t[c + 3] += vg_red(s3);
    }
    for (; c < m; c++) {
        const double *x0 = X + (size_t)c * ld; __m256d s0 = _mm256_setzero_pd();
        for (int i = tri ? c & ~3 : 0; i < n4; i += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x0 + i), _mm256_loadu_pd(v + i), s0);
        if (n4 < n) s0 = _mm256_fmadd_pd(_mm256_maskload_pd(x0 + n4, mt), vt, s0);
        t[c] += vg_red(s0);
    }
}
#else
#define MK 0
#define HFMA(a, b, c) ((c) + (a) * (b))
static void vgemv(int n, int m, const double *X, int ld, const double *a, double *y, int tri) {
    for (int j = 0; j < m; j++) { const double *x = X + (size_t)j * ld; for (int i = tri ? j : 0; i < n; i++) y[i] += x[i] * a[j]; }
}
static void vgemvt(int n, int m, const double *X, int ld, const double *v, double *t, int tri) {
    for (int c = 0; c < m; c++) { const double *x = X + (size_t)c * ld; double s = 0; for (int i = tri ? c : 0; i < n; i++) s += x[i] * v[i]; t[c] += s; }
}
#endif

void mpc_ipm_free(MpcIpm *W) {
    if (!W) return;
    free(W->nx); free(W->nu); free(W->ng); free(W->ld); free(W->oz); free(W->ox1); free(W->sp); free(W->si); free(W->pos); free(W->sg); free(W->soft);
    free(W->t); free(W->z); free(W->pi); free(W->wk); free(W->oH); free(W->oB); free(W->oM); free(W->oD); free(W->gix); free(W->nxs);
    free(W->H0); free(W->F); free(W->BA); free(W->BAm); free(W->DC); free(W->hdg); free(W->kd); free(W->sv); free(W->od);
    free(W);
}

MpcIpm *mpc_ipm_new(const MpcQp *P) {
    const int N = P->N;
    MpcIpm *W = calloc(1, sizeof *W);
    if (!W) return NULL;
    W->N = N;
    W->nx = malloc(sizeof(int) * (N + 1)); W->nu = malloc(sizeof(int) * (N + 1)); W->ng = malloc(sizeof(int) * (N + 1)); W->ld = malloc(sizeof(int) * (N + 2));
    W->oz = malloc(sizeof(int) * (N + 2)); W->ox1 = malloc(sizeof(int) * (N + 2)); W->sp = malloc(sizeof(int) * (N + 2));
    W->oH = malloc(sizeof(size_t) * (N + 2)); W->oB = malloc(sizeof(size_t) * (N + 2)); W->oM = malloc(sizeof(size_t) * (N + 2)); W->oD = malloc(sizeof(size_t) * (N + 2));
    if (!W->nx || !W->nu || !W->ng || !W->ld || !W->oz || !W->ox1 || !W->sp || !W->oH || !W->oB || !W->oM || !W->oD) { mpc_ipm_free(W); return NULL; }
    int nsd = 0, wmax = 4;
    W->oz[0] = W->ox1[0] = 0; W->oH[0] = W->oB[0] = W->oM[0] = W->oD[0] = 0;
    for (int k = 0; k <= N; k++) {
        const int nx = W->nx[k] = P->nx[k], nu = W->nu[k] = k < N ? P->nu[k] : 0, ng = W->ng[k] = P->ng ? P->ng[k] : 0, nz = nx + nu, ld = W->ld[k] = R4(nz);
        const int nx1 = k < N ? P->nx[k + 1] : 0;
        W->oz[k + 1] = W->oz[k] + ld; W->ox1[k + 1] = W->ox1[k] + R4(nx1);
        W->oH[k + 1] = W->oH[k] + (size_t)ld * nz; W->oB[k + 1] = W->oB[k] + (size_t)ld * nx1; W->oM[k + 1] = W->oM[k] + (size_t)R4(nx1) * nz;
        W->oD[k + 1] = W->oD[k] + (size_t)ld * ng;
        if (ld > wmax) wmax = ld;
        W->sp[k] = nsd;
        for (int i = (k == 0 ? nx : 0); i < nz + ng; i++) nsd += fin(P->lo[k][i]) + fin(P->hi[k][i]);
    }
    W->ld[N + 1] = 4;
    W->sp[N + 1] = nsd; W->nsd = nsd; W->nzt = W->oz[N + 1]; W->nxt = W->ox1[N + 1]; W->wmax = wmax;
    const size_t ns = (size_t)nsd + 1;
    W->si = malloc(sizeof(int) * ns); W->pos = malloc(sizeof(int) * ns); W->sg = malloc(ns); W->soft = malloc(ns); W->gix = malloc(sizeof(int) * ns); W->nxs = malloc(sizeof(int) * ns);
    W->t = calloc(22 * ns, sizeof(double));
    W->z = aal((size_t)7 * W->nzt);
    W->pi = aal((size_t)3 * W->nxt);
    W->wk = aal((size_t)2 * wmax * wmax + 8 * (size_t)wmax);
    W->kd = aal((size_t)W->nzt + W->nxt + 4 * ((size_t)nsd + 1));
    W->H0 = aal(W->oH[N + 1]); W->F = aal(W->oH[N + 1]); W->BA = aal(W->oB[N + 1]); W->BAm = aal(W->oM[N + 1]); W->DC = aal(W->oD[N + 1]); W->hdg = calloc((size_t)N + 2, 1);
    if (!W->hdg || !W->si || !W->pos || !W->sg || !W->soft || !W->t || !W->z || !W->pi || !W->wk || !W->H0 || !W->F || !W->BA || !W->BAm || !W->DC || !W->gix || !W->nxs || !W->kd) { mpc_ipm_free(W); return NULL; }
    double *a = W->t;
    W->lam = a + ns; W->s = a + 2 * ns; W->mu = a + 3 * ns; W->dt = a + 4 * ns; W->dl = a + 5 * ns; W->ds = a + 6 * ns; W->dm = a + 7 * ns;
    W->rt = a + 8 * ns; W->rs = a + 9 * ns; W->aa = a + 10 * ns; W->bb = a + 11 * ns; W->aef = a + 12 * ns; W->kp = a + 13 * ns;
    W->rho = a + 14 * ns; W->den = a + 15 * ns; W->rc = a + 16 * ns; W->rm = a + 17 * ns;
    W->bdv = a + 18 * ns; W->zwv = a + 19 * ns; W->Zwv = a + 20 * ns; W->it = a + 21 * ns;
    W->dz = W->z + W->nzt; W->hz = W->dz + W->nzt; W->gt = W->hz + W->nzt; W->cv = W->gt + W->nzt; W->hh = W->cv + W->nzt; W->rd0 = W->hh + W->nzt;
    W->pin = W->pi + W->nxt; W->rb = W->pin + W->nxt;
    nsd = 0;
    for (int k = 0; k <= N; k++) {
        const int nx = W->nx[k], nu = W->nu[k], nz = nx + nu;
        for (int i = (k == 0 ? nx : 0); i < nz + W->ng[k]; i++) for (int side = 0; side < 2; side++) {
            const double bd = side ? P->hi[k][i] : P->lo[k][i];
            if (!fin(bd)) continue;
            W->si[nsd] = i; W->sg[nsd] = side ? -1 : 1;
            W->pos[nsd] = i < nx ? nu + i : i < nz ? i - nx : -1 - (i - nz);
            W->soft[nsd] = side ? (P->zu[k][i] > 0 || P->Zu[k][i] > 0) : (P->zl[k][i] > 0 || P->Zl[k][i] > 0);
            W->gix[nsd] = W->pos[nsd] >= 0 ? W->oz[k] + W->pos[nsd] : -1; W->nsoft += W->soft[nsd];
            nsd++;
        }
    }
    for (int k = 0; k <= N; k++) {               /* the same side (variable, side) in the next stage: the shifted warm start */
        int q = k < N ? W->sp[k + 1] : 0;
        for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
            W->nxs[j] = -1;
            if (k == N) continue;
            const int key = 2 * W->si[j] + (W->sg[j] < 0);
            while (q < W->sp[k + 2] && 2 * W->si[q] + (W->sg[q] < 0) < key) q++;
            if (q < W->sp[k + 2] && 2 * W->si[q] + (W->sg[q] < 0) == key && W->soft[q] == W->soft[j]) W->nxs[j] = q;
        }
    }
    /* (10 December 2026) a factorization's work in solves, for the centrality correctors' test (the general QP method's rule,
     * qpipm.c): operation counts by stage (the Riccati factorization: the input block's Cholesky, the products with [B A] and
     * the next stage's matrix; a solve: the backward and the forward sweep and the sides' passes), the factorization's count
     * divided by the rate at which its dense kernels run against a solve's (the stages' mean width over 32, between 1 and 6) */
    {   double ff = 0, fs = 0, wz = 0;
        for (int k = 0; k <= N; k++) {
            const double nz = W->nx[k] + W->nu[k], nn = k < N ? W->nx[k + 1] : 0;
            ff += nz * nz * nz / 3 + nz * nz * nn + nz * nn * nn;
            fs += 2 * (nz * nz + 2 * nz * nn) + 10.0 * (W->sp[k + 1] - W->sp[k]) + 4.0 * W->ng[k] * nz; wz += nz;
        }
        const double rate = fmin(fmax(wz / (N + 1) / 32.0, 1.0), 6.0);
        W->fsr = fmax(ff / fmax(fs, 1.0) / rate, 1.0);
    }
    return W;
}

/* e'v for side j of stage k (v: a vector of the stage, (u, x)) and v += c e */
static inline double sdot(const MpcIpm *W, int k, int j, const double *v) {
    const int p = W->pos[j];
    if (p >= 0) return v[p];
    return dotp(W->ld[k], W->DC + W->oD[k] + (size_t)(-1 - p) * W->ld[k], v);
}
static inline void saxpy(const MpcIpm *W, int k, int j, double c, double *v) {
    const int p = W->pos[j];
    if (p >= 0) { v[p] += c; return; }
    ax(W->ld[k], v, W->DC + W->oD[k] + (size_t)(-1 - p) * W->ld[k], c);
}

/* The factorization: each stage's F from its Hessian, the sides' weights aef, reg I and the next stage's factor (see the
 * top). A state pivot that is not positive (P_k semidefinite: a state with no cost and no effect on the future cost) leaves
 * its column zero, so that F's state block is still a factor of P_k; an input pivot that is not positive is a failure (the
 * caller regularizes). Returns 1 on such a failure. */
static void ric_back_start(MpcIpm *W);
static void ric_back_stage(MpcIpm *W, int k);
/* with fuse, each stage just factored gets the solve's backward step (the right-hand side gt set before) */
static int ric_factor(MpcIpm *W, double reg, int fuse) {
    const int N = W->N;
    for (int k = N; k >= 0; k--) {
        const int nx = W->nx[k], nu = W->nu[k], nz = nx + nu, ld = W->ld[k], nr = k == 0 ? nu : nz, nrp = R4(nr), nx1 = k < N ? W->nx[k + 1] : 0;
        const double *H = W->H0 + W->oH[k];
        double *F = W->F + W->oH[k];
#if MK
        (void)nrp;
        const int wm = W->wmax;
        double *Wm = W->wk, *d0 = Wm + (size_t)wm * wm;
        int fail = 0;
        /* F = H0 + reg I + the sides' terms (the lower triangle only: the upper one stays zero) */
        if (W->hdg[k]) for (int j = 0; j < nr; j++) { double *f = F + j + (size_t)j * ld; memset(f, 0, sizeof(double) * (size_t)(nr - j)); f[0] = H[j + (size_t)j * ld] + reg; }
        else for (int j = 0; j < nr; j++) { memcpy(F + j + (size_t)j * ld, H + j + (size_t)j * ld, sizeof(double) * (size_t)(nr - j)); F[j + (size_t)j * ld] += reg; }
        for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
            const int p = W->pos[j]; const double ae = W->aef[j];
            if (p >= 0) { if (p < nr) F[p + (size_t)p * ld] += ae; continue; }
            const double *e = W->DC + W->oD[k] + (size_t)(-1 - p) * ld;
            for (int c = 0; c < nr; c++) { const double v = ae * e[c]; if (v != 0) { double *f = F + (size_t)c * ld; for (int i = c; i < nr; i++) f[i] += e[i] * v; } }
        }
        if (nx1) {
            const int nu1 = W->nu[k + 1], ld1 = W->ld[k + 1];
            const double *L1 = W->F + W->oH[k + 1] + nu1 + (size_t)nu1 * ld1, *BA = W->BA + W->oB[k];
            /* W = [B'; A'] L_{k+1} (L's entry (p, c) the tiles' right factor's (c, p)), then F += W W' */
            for (int j0 = 0; j0 < nx1; j0 += MV) {
                const int nc = nx1 - j0 < MV ? nx1 - j0 : MV;
                for (int i0 = 0; i0 < nr; i0 += MR) { const int rows = nr - i0 < MR ? nr - i0 : MR;
                    mk_tile_any(rows, nc, j0, nx1, BA + i0, ld, L1 + (size_t)j0 * ld1, 1, ld1, Wm + (size_t)j0 * ld + i0, ld, 0, 0, NULL, 0, NULL, 0, &fail, 1); }
            }
            for (int j0 = 0; j0 < nr; j0 += MV) {
                const int nc = nr - j0 < MV ? nr - j0 : MV;
                for (int i0 = j0; i0 < nr; i0 += MR) { const int rows = nr - i0 < MR ? nr - i0 : MR;
                    mk_tile_any(rows, nc, 0, nx1, Wm + i0, ld, Wm + j0, ld, 1, F + (size_t)j0 * ld + i0, ld, i0 == j0, 0, NULL, 0, NULL, 0, &fail, 0); }
            }
        }
        /* the Cholesky factor by panels of MV columns: the panel's first MR rows updated and factored in the registers, its
         * rows below updated and solved with the panel's diagonal block */
        for (int j = 0; j < nr; j++) d0[j] = F[j + (size_t)j * ld];
        for (int j0 = 0; j0 < nr; j0 += MV) {
            const int nb = nr - j0 < MV ? nr - j0 : MV;
            for (int i0 = j0; i0 < nr; i0 += MR) {
                const int rows = nr - i0 < MR ? nr - i0 : MR;
                if (i0 == j0) mk_tile_any(rows, nb, 0, j0, F + i0, ld, F + j0, ld, 1, F + (size_t)j0 * ld + i0, ld, 1, 1, NULL, 0, d0 + j0, nu - j0, &fail, 0);
                else mk_tile_any(rows, nb, 0, j0, F + i0, ld, F + j0, ld, 1, F + (size_t)j0 * ld + i0, ld, 0, 1, F + (size_t)j0 * ld + j0, ld, NULL, 0, &fail, 0);
            }
        }
        if (fail) return 1;
#else
        for (int j = 0; j < nr; j++) { const int j4 = j & ~3; memcpy(F + j4 + (size_t)j * ld, H + j4 + (size_t)j * ld, sizeof(double) * (size_t)(nrp - j4)); F[j + (size_t)j * ld] += reg; }
        for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
            const int p = W->pos[j]; const double ae = W->aef[j];
            if (p >= 0) { if (p < nr) F[p + (size_t)p * ld] += ae; continue; }
            const double *e = W->DC + W->oD[k] + (size_t)(-1 - p) * ld;
            for (int c = 0; c < nr; c++) { const double v = ae * e[c]; if (v != 0) { const int c4 = c & ~3; ax(nrp - c4, F + c4 + (size_t)c * ld, e + c4, v); } }
        }
        if (nx1) {
            const int nu1 = W->nu[k + 1], ld1 = W->ld[k + 1];
            const double *L1 = W->F + W->oH[k + 1] + nu1 + (size_t)nu1 * ld1, *BA = W->BA + W->oB[k];
            double *Wm = W->wk;                     /* W = [B'; A'] L_{k+1} (nr x nx1, columns of ld) */
            for (int j = 0; j < nx1; j++) {
                double *c = Wm + (size_t)j * ld; const double *l = L1 + (size_t)j * ld1;
                { const double v = l[j]; const double *b = BA + (size_t)j * ld; for (int i = 0; i < nrp; i++) c[i] = b[i] * v; }
                gemv(nrp, nx1 - j - 1, BA + (size_t)(j + 1) * ld, ld, l + j + 1, c);
            }
            double *wr = W->wk + (size_t)W->wmax * W->wmax;     /* (row j of W) */
            for (int j = 0; j < nr; j++) {          /* F += W W' (the lower triangle, by aligned groups) */
                const int j4 = j & ~3;
                for (int m = 0; m < nx1; m++) wr[m] = Wm[j + (size_t)m * ld];
                gemv(nrp - j4, nx1, Wm + j4, ld, wr, F + j4 + (size_t)j * ld);
            }
        }
        double *fr = W->wk + (size_t)W->wmax * W->wmax;
        for (int j = 0; j < nr; j++) {              /* the Cholesky factor, by columns (left-looking) */
            const int j4 = j & ~3;
            double *f = F + (size_t)j * ld;
            const double d0 = f[j];
            for (int m = 0; m < j; m++) fr[m] = -F[j + (size_t)m * ld];
            gemv(nrp - j4, j, F + j4, ld, fr, f + j4);
            const double d = f[j];
            if (j < nu) { if (!(d > 0)) return 1; }
            else if (!(d > 1e-14 * d0)) { for (int i = j4; i < nrp; i++) f[i] = 0; continue; }
            const double sd = sqrt(d), iv = 1 / sd;
            for (int i = j4; i < nrp; i++) f[i] *= iv;
            f[j] = sd;
            for (int i = j4; i < j; i++) f[i] = 0;
        }
#endif
        if (fuse) { if (k == N) ric_back_start(W); else ric_back_stage(W, k); }
    }
    return 0;
}

/* the solve with the factors: gt, rb -> dz, the multipliers pin. Its backward sweep stage by stage (ric_back_start, then
 * ric_back_stage for k = N - 1 down to 0), so that the factorization can run it on each stage just factored (ric_factor's
 * fuse: the stage's matrices still in the cache), then the forward sweep (ric_forward) */
static void ric_back_start(MpcIpm *W) {
    /* backward: p_k in the state part of the stage's slot of dz (overwritten by the forward pass) */
    memcpy(W->dz + W->oz[W->N], W->gt + W->oz[W->N], sizeof(double) * (size_t)W->nx[W->N]);
}
static void ric_back_stage(MpcIpm *W, int k) {
    const int wm = W->wmax;
    double *dz = W->dz, *v1 = W->wk, *w = v1 + wm, *hb = w + wm, *x1 = hb + wm, *tq = x1 + wm; (void)x1;
    {
        const int nx = W->nx[k], nu = W->nu[k], ld = W->ld[k], nr = k == 0 ? nu : nx + nu, nrp = R4(nr), nx1 = W->nx[k + 1], nu1 = W->nu[k + 1], nx1p = R4(nx1);
        (void)nr;
        const double *F = W->F + W->oH[k], *BA = W->BA + W->oB[k], *p1 = dz + W->oz[k + 1] + nu1;
        /* w = P_{k+1} rb + p_{k+1} = L (L' rb) + p_{k+1} (L the state block of the next stage's factor) */
        const int ld1 = W->ld[k + 1]; const double *L1 = W->F + W->oH[k + 1] + nu1 + (size_t)nu1 * ld1;
        memcpy(w, p1, sizeof(double) * (size_t)nx1); memset(w + nx1, 0, sizeof(double) * (size_t)(nx1p - nx1));
        memset(tq, 0, sizeof(double) * (size_t)nx1); vgemvt(nx1, nx1, L1, ld1, W->rb + W->ox1[k], tq, 1); vgemv(nx1, nx1, L1, ld1, tq, w, 1);
        /* [h; f] = gt + [B'; A'] w; then F's input columns: h <- F_uu^-1 h, f <- f - K'h (the next p_k) */
        memcpy(hb, W->gt + W->oz[k], sizeof(double) * (size_t)ld);
        vgemv(nrp, nx1, BA, ld, w, hb, 0);
        for (int j = 0; j < nu; j++) { const int j4 = j & ~3; const double *f = F + (size_t)j * ld; const double v = hb[j] / f[j]; ax(nrp - j4, hb + j4, f + j4, -v); hb[j] = v; }
        memcpy(W->hh + W->oz[k], hb, sizeof(double) * (size_t)nu);
        if (k > 0) memcpy(dz + W->oz[k] + nu, hb + nu, sizeof(double) * (size_t)nx);
    }
}
static void ric_forward(MpcIpm *W) {
    const int N = W->N, wm = W->wmax;
    double *dz = W->dz, *v1 = W->wk, *w = v1 + wm, *hb = w + wm, *x1 = hb + wm, *tq = x1 + wm; (void)w; (void)hb;
    /* forward: dx_0 = 0 */
    memset(dz + W->oz[0] + W->nu[0], 0, sizeof(double) * (size_t)W->nx[0]);
    for (int k = 0; k < N; k++) {
        const int nx = W->nx[k], nu = W->nu[k], ld = W->ld[k], nx1 = W->nx[k + 1], nu1 = W->nu[k + 1], nx1p = R4(nx1);
        const double *F = W->F + W->oH[k], *BAm = W->BAm + W->oM[k], *hh = W->hh + W->oz[k];
        double *zk = dz + W->oz[k], *z1 = dz + W->oz[k + 1];
        /* du = -F_uu^-T (K dx + h) (K dx: F's input columns times (0, dx)) */
        if (k > 0) {
            const int nu4 = nu & ~3;
            memset(v1, 0, sizeof(double) * (size_t)nu); memcpy(v1 + nu, zk + nu, sizeof(double) * (size_t)(ld - nu));
            memcpy(zk, hh, sizeof(double) * (size_t)nu); vgemvt(ld - nu4, nu, F + nu4, ld, v1 + nu4, zk, 0);
        } else memcpy(zk, hh, sizeof(double) * (size_t)nu);
        for (int j = nu - 1; j >= 0; j--) { const double *f = F + (size_t)j * ld; double v = zk[j]; for (int i = j + 1; i < nu; i++) v -= f[i] * zk[i]; zk[j] = v / f[j]; }
        for (int i = 0; i < nu; i++) zk[i] = -zk[i];
        /* dx_{k+1} = [B A] dz_k + rb */
        memcpy(x1, W->rb + W->ox1[k], sizeof(double) * (size_t)nx1p);
        /* (10 December 2026) by rows from [B A] (BAm): the sweep reads one copy of the stage's dynamics whichever it is, and
         * the product by rows has no sum across a register per entry (by the columns of BA: the 26 November package's
         * level-4 MPC QPs, 24 states and 8 inputs, 2-4 % slower a step) */
        vgemv(nx1, k > 0 ? nx + nu : nu, BAm, nx1p, zk, x1, 0);
        /* pi_k = P_{k+1} dx_{k+1} + p_{k+1} = L (L' dx_{k+1}) + p_{k+1} */
        const int ld1 = W->ld[k + 1]; const double *L1 = W->F + W->oH[k + 1] + nu1 + (size_t)nu1 * ld1;
        double *pn = W->pin + W->ox1[k];
        memcpy(pn, z1 + nu1, sizeof(double) * (size_t)nx1);
        memset(tq, 0, sizeof(double) * (size_t)nx1); vgemvt(nx1, nx1, L1, ld1, x1, tq, 1); vgemv(nx1, nx1, L1, ld1, tq, pn, 1);
        memcpy(z1 + nu1, x1, sizeof(double) * (size_t)nx1);
    }
}
static void ric_solve(MpcIpm *W) {
    ric_back_start(W);
    for (int k = W->N - 1; k >= 0; k--) ric_back_stage(W, k);
    ric_forward(W);
}

/* the right-hand side of a Newton system (the sides' targets rc, rm) and its solve; then the sides' directions (it = 1 / t;
 * den and bb hold 1 / (Zw + a + b) and 1 / s on the soft sides) */
/* the Newton step in two parts: its right-hand side (gt), before the factorization or after it, and the rest after the solve */
static void newton_rhs(MpcIpm *W) {
    const int N = W->N, nsd = W->nsd;
    double *gt = W->gt;
    memcpy(gt, W->hz, sizeof(double) * (size_t)W->nzt);
    for (int j = 0; j < nsd; j++) W->kp[j] = -W->rc[j] * W->it[j] + W->aa[j] * W->rt[j];
    if (W->nsoft) for (int j = 0; j < nsd; j++) if (W->soft[j]) {
        const double a = W->aa[j], rho = -W->rs[j] + W->kp[j] - W->rm[j] * W->bb[j];
        W->rho[j] = rho; W->kp[j] -= a * rho * W->den[j];
    }
    for (int k = 0; k <= N; k++) for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
        const double c = -W->sg[j] * (W->lam[j] + W->kp[j]); const int g = W->gix[j];
        if (g >= 0) gt[g] += c; else saxpy(W, k, j, c, gt + W->oz[k]);
    }
}
static void newton_post(MpcIpm *W) {
    const int N = W->N, nsd = W->nsd;
    double *dz = W->dz;
    for (int k = 0; k <= N; k++) for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
        const int g = W->gix[j];
        W->dt[j] = W->sg[j] * (g >= 0 ? dz[g] : sdot(W, k, j, dz + W->oz[k]));       /* e'dz for now */
    }
    if (W->nsoft) for (int j = 0; j < nsd; j++) if (W->soft[j]) {
        const double ds = (W->rho[j] - W->aa[j] * W->dt[j]) * W->den[j];
        W->ds[j] = ds; W->dm[j] = (-W->rm[j] - W->mu[j] * ds) * W->bb[j];
    }
    for (int j = 0; j < nsd; j++) {
        const double dt = W->dt[j] + W->ds[j] - W->rt[j];
        W->dt[j] = dt; W->dl[j] = -W->rc[j] * W->it[j] - W->aa[j] * dt;
    }
}
/* the largest a with x + a d >= 0 over the entries where d < 0, at most al (each ratio as -x/d: the same bits as a scalar
 * loop) */
static double minratio(int n, const double *x, const double *d, double al) {
    int j = 0;
#if MK && defined(__AVX512F__)
    __m512d m = _mm512_set1_pd(al); const __m512d z = _mm512_setzero_pd();
    for (; j + 8 <= n; j += 8) { const __m512d dv = _mm512_loadu_pd(d + j); const __mmask8 k = _mm512_cmp_pd_mask(dv, z, _CMP_LT_OQ);
        if (k) m = _mm512_mask_min_pd(m, k, m, _mm512_div_pd(_mm512_sub_pd(z, _mm512_loadu_pd(x + j)), dv)); }
    al = _mm512_reduce_min_pd(m);
#elif MK
    __m256d m = _mm256_set1_pd(al); const __m256d z = _mm256_setzero_pd();
    for (; j + 4 <= n; j += 4) { const __m256d dv = _mm256_loadu_pd(d + j), k = _mm256_cmp_pd(dv, z, _CMP_LT_OQ);
        if (_mm256_movemask_pd(k)) m = _mm256_blendv_pd(m, _mm256_min_pd(m, _mm256_div_pd(_mm256_sub_pd(z, _mm256_loadu_pd(x + j)), dv)), k); }
    { const __m128d lo = _mm256_castpd256_pd128(m), hi = _mm256_extractf128_pd(m, 1), q = _mm_min_pd(lo, hi); al = _mm_cvtsd_f64(_mm_min_sd(q, _mm_unpackhi_pd(q, q))); }
#endif
    for (; j < n; j++) if (d[j] < 0 && -x[j] / d[j] < al) al = -x[j] / d[j];
    return al;
}
static double max_step(const MpcIpm *W) {
    double al = minratio(W->nsd, W->t, W->dt, 1e300); al = minratio(W->nsd, W->lam, W->dl, al);
    if (W->nsoft) { al = minratio(W->nsd, W->s, W->ds, al); al = minratio(W->nsd, W->mu, W->dm, al); }
    return al;
}

/* the stages' data in the method's layout (read at each solve: the caller may change the values) */
static void load(MpcIpm *W, const MpcQp *P) {
    /* (10 December 2026) the matrices only when their version differs from the last solve's: a closed loop changes the
     * vectors (the initial state, the references, the bounds), and the copy was 0.8 ms of a warm step of 4.3 ms (the owner's
     * level-5 MPC QPs: 100 stages of 48 states and 16 inputs) */
    const int mats = !P->mver || P->mver != W->mver;
    for (int k = 0; k <= W->N; k++) {
        const int nx = W->nx[k], nu = W->nu[k], ld = W->ld[k], ng = W->ng[k], nx1 = k < W->N ? W->nx[k + 1] : 0;
        double *H = W->H0 + W->oH[k], *c = W->cv + W->oz[k];
        const double *Q = P->Q[k];
        if (mats) for (int j = 0; j < nx; j++) for (int i = 0; i < nx; i++) H[nu + i + (size_t)(nu + j) * ld] = Q[i + (size_t)j * nx];
        for (int i = 0; i < nx; i++) c[nu + i] = P->q[k][i];
        if (nu) {
            const double *S = P->S[k], *R = P->R[k];
            for (int j = 0; j < nu; j++) {
                if (mats) {
                    for (int i = 0; i < nu; i++) H[i + (size_t)j * ld] = R[i + (size_t)j * nu];
                    for (int i = 0; i < nx; i++) H[nu + i + (size_t)j * ld] = H[j + (size_t)(nu + i) * ld] = S[j + (size_t)i * nu];
                }
                c[j] = P->r[k][j];
            }
        }
        if (nx1 && mats) {
            double *BA = W->BA + W->oB[k], *BAm = W->BAm + W->oM[k]; const int nx1p = R4(nx1);
            const double *A = P->A[k], *B = P->B[k];
            for (int j = 0; j < nu; j++) for (int i = 0; i < nx1; i++) BA[j + (size_t)i * ld] = BAm[i + (size_t)j * nx1p] = B[i + (size_t)j * nx1];
            for (int j = 0; j < nx; j++) for (int i = 0; i < nx1; i++) BA[nu + j + (size_t)i * ld] = BAm[i + (size_t)(nu + j) * nx1p] = A[i + (size_t)j * nx1];
        }
        for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
            const int i = W->si[j], lo = W->sg[j] > 0;
            W->bdv[j] = lo ? P->lo[k][i] : P->hi[k][i];
            W->zwv[j] = W->soft[j] ? (lo ? P->zl[k][i] : P->zu[k][i]) : 0; W->Zwv[j] = W->soft[j] ? (lo ? P->Zl[k][i] : P->Zu[k][i]) : 0;
        }
        if (ng && mats) {
            double *DC = W->DC + W->oD[k];
            const double *C = P->C[k], *D = P->D ? P->D[k] : NULL;
            for (int g = 0; g < ng; g++) {
                for (int j = 0; j < nu; j++) DC[j + (size_t)g * ld] = D[g + (size_t)j * ng];
                for (int j = 0; j < nx; j++) DC[nu + j + (size_t)g * ld] = C[g + (size_t)j * ng];
            }
        }
    }
    /* (10 December 2026) the stages with a diagonal cost matrix (most MPC costs: Q and R diagonal, no cross term S): their
     * products with H0 in the residuals and the copy into the factorization's F read the diagonal only. The other entries
     * are zeros, whose products add exact zeros in a full product: the same bits. (The owner's MPC QPs: 214 of 318; the 26
     * November package's four MPC families; a full read of H0 is 60 % of a residual pass's matrix data at 48 states and 24
     * inputs.) */
    if (mats) for (int k = 0; k <= W->N; k++) {
        const int nz = W->nx[k] + W->nu[k], ld = W->ld[k]; const double *H = W->H0 + W->oH[k]; int d = 1;
        for (int j = 0; j < nz && d; j++) for (int i = 0; i < nz; i++) if (i != j && H[i + (size_t)j * ld] != 0) { d = 0; break; }
        W->hdg[k] = (char)d;
    }
    if (mats) W->odok = 0;
    W->mver = P->mver;
}

void mpc_ipm_gap_relative(MpcIpm *W, int on) { if (W) W->gaprel = on; }
/* the dynamics' multipliers of the last solve at stage k < N (nx[k + 1]): pi_k of x_{k+1} - A_k x_k - B_k u_k = b_k in the QP
 * solver's convention (the stationarity H z + c + [B A]'pi_k - pi_{k-1} - the constraints' terms = 0); each stage's block is
 * kept padded to a multiple of four entries (ox1) */
void mpc_ipm_pi(const MpcIpm *W, int k, double *pi) { memcpy(pi, W->pi + W->ox1[k], sizeof(double) * (size_t)W->nx[k + 1]); }
void mpc_ipm_mult(const MpcIpm *W, int k, double *y) {
    memset(y, 0, sizeof(double) * (size_t)(W->nx[k] + W->nu[k] + W->ng[k]));
    for (int j = W->sp[k]; j < W->sp[k + 1]; j++) y[W->si[j]] += W->sg[j] * W->lam[j];
}

/* (10 December 2026) the warm start from a solution of the same problem found by another method (the MPC model's condensed
 * active-set route, when its automatic choice moves to this method): each stage's x_k and u_k, the dynamics' multipliers
 * pi_k, the constraints' multipliers y_k (over the stage's constraints: positive at a lower side, negative at an upper one)
 * and the soft sides' slacks sl_k, su_k (NULL: none). The next solve's warm start takes it as its own last solution (as it
 * is or shifted by one stage, then re-centred), so that the switch costs the iterations of a warm solve, not a cold one. */
void mpc_ipm_seed(MpcIpm *W, const MpcQp *P, const double *const *x, const double *const *u, const double *const *pi, const double *const *y,
                  const double *const *sl, const double *const *su) {
    const int N = W->N;
    memset(W->z, 0, sizeof(double) * (size_t)W->nzt); memset(W->pi, 0, sizeof(double) * (size_t)W->nxt);
    for (int k = 0; k <= N; k++) {
        double *z = W->z + W->oz[k];
        for (int j = 0; j < W->nu[k]; j++) z[j] = u[k][j];
        for (int i = 0; i < W->nx[k]; i++) z[W->nu[k] + i] = x[k][i];
        if (k < N) memcpy(W->pi + W->ox1[k], pi[k], sizeof(double) * (size_t)W->nx[k + 1]);
        for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
            const int i = W->si[j]; const double v = W->sg[j] * y[k][i];
            W->lam[j] = v > 0 ? v : 0; W->s[j] = W->mu[j] = 0;
            if (W->soft[j] && sl && su) {
                const double sv = (W->sg[j] > 0 ? sl : su)[k][i], zw = W->sg[j] > 0 ? P->zl[k][i] : P->zu[k][i], Zw = W->sg[j] > 0 ? P->Zl[k][i] : P->Zu[k][i];
                W->s[j] = sv > 0 ? sv : 0;
                const double m = zw + Zw * W->s[j] - W->lam[j]; W->mu[j] = m > 0 ? m : 0;
            }
        }
    }
    W->have = 1; W->odok = 0;
}

/* the cold start: x_0 given, the rest zero; every side's slack its distance to the bound and at least 1, its multiplier 1 */
static void start_cold(MpcIpm *W, const MpcQp *P, const double *x0) {
    const int N = W->N, nsd = W->nsd;
    memset(W->z, 0, sizeof(double) * (size_t)W->nzt); memset(W->pi, 0, sizeof(double) * (size_t)W->nxt);
    for (int j = 0; j < nsd; j++) { W->lam[j] = 1; W->s[j] = W->soft[j] ? 1 : 0; W->mu[j] = W->soft[j] ? 1 : 0; }
    memcpy(W->z + W->nu[0], x0, sizeof(double) * (size_t)W->nx[0]);
    for (int k = 0; k <= N; k++) for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
        const int i = W->si[j]; const double bd = W->sg[j] > 0 ? P->lo[k][i] : P->hi[k][i];
        const double v = W->sg[j] * (sdot(W, k, j, W->z + W->oz[k]) - bd) + W->s[j];
        W->t[j] = v > 1 ? v : 1;
    }
    /* the soft sides' multipliers with their dual equation met at the start: lam + mu = zw + Zw s, split evenly (a start
     * with lam = mu = 1 leaves a dual error of the size of the penalty weights, which the first steps cannot remove) */
    for (int k = 0; k <= N; k++) for (int j = W->sp[k]; j < W->sp[k + 1]; j++) if (W->soft[j]) {
        const int i = W->si[j]; const double zw = W->sg[j] > 0 ? P->zl[k][i] : P->zu[k][i], Zw = W->sg[j] > 0 ? P->Zl[k][i] : P->Zu[k][i];
        const double h = 0.5 * (zw + Zw * W->s[j]);
        if (h > 1) W->lam[j] = W->mu[j] = h;
    }
}

/* (9 December 2026) the warm start's re-centring, as the general QP method's (qpipm.c, ipm_warm_start): an optimal point is
 * no start as it is (each pair has a member at zero, which an interior-point iteration cannot leave); every pair is set to
 * the product mu: the slack mu / lam where the multiplier lam is the large member (the side stays active, its multiplier
 * kept), the multiplier mu / t where the slack t (the distance to the bound, at least sqrt(mu)) is. A soft side's slack and
 * its multiplier likewise. */
static void recentre(MpcIpm *W, const MpcQp *P, double mu) {
    const double sq = sqrt(mu);
    for (int k = 0; k <= W->N; k++) for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
        if (W->soft[j]) { const double d = W->mu[j] >= sq ? mu / W->mu[j] : sq; if (W->s[j] < d) W->s[j] = d; W->mu[j] = mu / W->s[j]; }
        const int i = W->si[j]; const double bd = W->sg[j] > 0 ? P->lo[k][i] : P->hi[k][i];
        const double v = W->sg[j] * (sdot(W, k, j, W->z + W->oz[k]) - bd) + W->s[j], d = W->lam[j] >= sq ? mu / W->lam[j] : sq;
        W->t[j] = v > d ? v : d; W->lam[j] = mu / W->t[j];
    }
}

/* (10 December 2026) the last solution as a warm point: each side's slack its distance to the bound on the new data (zero where
 * they violate it, so that the violation is the slack's residual), the multipliers kept */
static void warm_slacks(MpcIpm *W, const MpcQp *P) {
    for (int k = 0; k <= W->N; k++) for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
        const int i = W->si[j]; const double bd = W->sg[j] > 0 ? P->lo[k][i] : P->hi[k][i];
        const double v = W->sg[j] * (sdot(W, k, j, W->z + W->oz[k]) - bd) + W->s[j];
        W->t[j] = v > 0 ? v : 0;
    }
}
/* (10 December 2026) the data of the last solution kept (the linear costs, the dynamics' constants, the sides' bounds and soft
 * weights), for the estimate below */
static void keep_data(MpcIpm *W, const MpcQp *P) {
    const size_t nz = (size_t)W->nzt, nx = (size_t)W->nxt, ns = (size_t)W->nsd;
    if (!W->od) W->od = aal(nz + nx + 3 * ns);
    if (!W->od) { W->odok = 0; return; }
    double *o = W->od; memcpy(o, W->cv, nz * sizeof(double)); o += nz;
    for (int k = 0; k < W->N; k++) memcpy(o + W->ox1[k], P->b[k], sizeof(double) * (size_t)W->nx[k + 1]);
    o += nx; memcpy(o, W->bdv, ns * sizeof(double)); o += ns; memcpy(o, W->zwv, ns * sizeof(double)); o += ns; memcpy(o, W->Zwv, ns * sizeof(double));
    W->odok = 1;
}
/* (10 December 2026) the residual of the last solution as it is (kept in sv) on the new data, in the units of the method's
 * measure, from the data's change alone: the last solution's own residuals are within the tolerance, and the matrices are
 * the same. The dynamics: the first stage's residual with the new x0 (rn, the first stage's fit) and the change of the
 * later constants b_k; the stationarity: the change of the linear costs, in the first stage's inputs with the cross cost's
 * term of the change of x0; the sides: each slack is its distance to the new bound, so the residual is the violation (the
 * old slack less the bound's move, and in the first stage the row's change by x0); the soft sides: the change of the
 * weights. (No product with the stages' matrices: a few reads of each vector.) */
static double asis_estimate(MpcIpm *W, const MpcQp *P, const double *x0, double rn, double psc, double dsc) {
    const size_t nz = (size_t)W->nzt, nx = (size_t)W->nxt, ns = (size_t)W->nsd;
    const double *oc = W->od, *ob = oc + nz, *obd = ob + nx, *ozw = obd + ns, *oZw = ozw + ns;
    const double *zl = W->sv, *tl = W->sv + nz + nx, *sl = tl + 2 * ns;
    const int N = W->N, nu0 = W->nu[0], nx0 = W->nx[0], ld0 = W->ld[0];
    double ep = rn, ed = 0;
    for (int k = 1; k < N; k++) for (int i = 0; i < W->nx[k + 1]; i++) { const double d = fabs(P->b[k][i] - ob[W->ox1[k] + i]); if (d > ep) ep = d; }
    for (size_t i = (size_t)W->oz[1]; i < nz; i++) { const double d = fabs(W->cv[i] - oc[i]); if (d > ed) ed = d; }
    double *dz0 = W->wk;                        /* (free between the passes) the first stage's change: (0, x0 - the last x0) */
    for (int i = 0; i < ld0; i++) dz0[i] = 0;
    for (int i = 0; i < nx0; i++) dz0[nu0 + i] = x0[i] - zl[nu0 + i];
    {   const double *H = W->H0 + W->oH[0];
        for (int j = 0; j < nu0; j++) {
            double d = W->cv[j] - oc[j];
            if (!W->hdg[0]) for (int i = 0; i < nx0; i++) d += H[j + (size_t)(nu0 + i) * ld0] * dz0[nu0 + i];
            if (fabs(d) > ed) ed = fabs(d);
        }
    }
    for (int k = 0; k <= N; k++) for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
        double v = tl[j] - W->sg[j] * (W->bdv[j] - obd[j]);
        if (k == 0) v += W->sg[j] * sdot(W, 0, j, dz0);
        if (-v > ep) ep = -v;
        if (W->soft[j]) { const double d = fabs(W->zwv[j] - ozw[j] + (W->Zwv[j] - oZw[j]) * sl[j]); if (d > ed) ed = d; }
    }
    return fmax(ep / psc, ed / dsc);
}
/* the point (z, pi, t, lam, s, mu) exchanged with the one kept in sv */
static void swap_point(MpcIpm *W) {
    const size_t nz = (size_t)W->nzt, nx = (size_t)W->nxt, ns = (size_t)W->nsd;
    double *a[6] = { W->z, W->pi, W->t, W->lam, W->s, W->mu }; const size_t n[6] = { nz, nx, ns, ns, ns, ns };
    double *b = W->sv;
    for (int q = 0; q < 6; q++) { for (size_t i = 0; i < n[q]; i++) { const double v = a[q][i]; a[q][i] = b[i]; b[i] = v; } b += n[q]; }
}

int mpc_ipm_solve(MpcIpm *W, const MpcQp *P, const double *x0, double tol, int maxit, double tlim, int warm, double *x, double *u, double *sl, double *su, double *info) {
    const double t0 = now();
    const int N = W->N, nsd = W->nsd, nu0 = W->nu[0];
    if (g_dbg < 0) { const char *e = getenv("BRISK_MPCIPMV"); g_dbg = e ? atoi(e) : 0; }
    load(W, P);
    W->wused = -1;
    {   static int fx = -2; if (fx == -2) { const char *e = getenv("BRISK_MPCWLVL"); fx = e ? atoi(e) : -1; }   /* (testing: the level fixed) */
        if (fx >= 0) W->wlvl = fx; }
    if (maxit <= 0) maxit = 100;
    if (!(tol > 0)) tol = 1e-8;
    /* the start: x_0 given, the rest zero (or the last solution, see below); the sides' slacks off the boundary */
    /* the warm start: the last solution as it is, or shifted by one stage (each stage's variables taken from the next one's,
     * where the two stages have the same sizes), whichever fits the new x_0 better in the first stage's dynamics, the one
     * equation x_0 enters (the rest of either point meets the dynamics as the last solution did). A closed loop whose x_0
     * follows the last plan favours the shift; an x_0 moved by other inputs (a disturbance, another controller) favours the
     * point as it is. Neither serves when it fits x_0 worse than the cold start (z = 0) does: an unrelated x_0. */
    int uw = warm && W->have, sh = 0, cmp = 0, cmptest = 0; double rn0 = 0;
    if (uw && N >= 1) {
        static double rat = -1; if (rat < 0) rat = getenv("BRISK_MPCWRAT") ? atof(getenv("BRISK_MPCWRAT")) : 1.0;
        static int shm = -1; if (shm < 0) shm = getenv("BRISK_MPCSHIFT") ? atoi(getenv("BRISK_MPCSHIFT")) : 2;   /* (a test: 0 never, 1 always, 2 the better) */
        const int nx1 = W->nx[1], nu1 = W->nu[1], nx = W->nx[0];
        const int s0 = W->nx[0] == W->nx[1] && W->nu[0] == W->nu[1], s1 = N >= 2 && W->nx[1] == W->nx[2] && W->nu[1] == W->nu[2];
        const int ld0 = W->ld[0]; const double *BA0 = W->BA + W->oB[0], *u0n = W->z + W->oz[0], *x1n = W->z + W->oz[1] + nu1;
        const double *u0s = s0 ? W->z + W->oz[1] : u0n, *x1s = s1 ? W->z + W->oz[2] + W->nu[2] : x1n;
        double rc = 0, rn = 0, rs = 0;
        for (int i = 0; i < nx1; i++) {
            double c = P->b[0][i]; for (int j = 0; j < nx; j++) c += BA0[nu0 + j + (size_t)i * ld0] * x0[j];
            double wn = c - x1n[i], ws = c - x1s[i];
            for (int j = 0; j < nu0; j++) { wn += BA0[j + (size_t)i * ld0] * u0n[j]; ws += BA0[j + (size_t)i * ld0] * u0s[j]; }
            if (fabs(c) > rc) rc = fabs(c);
            if (fabs(wn) > rn) rn = fabs(wn);
            if (fabs(ws) > rs) rs = fabs(ws);
        }
        sh = shm >= 2 ? rs < rn : shm == 1; rn0 = rn; cmptest = shm == 4;
        if ((sh ? rs : rn) > rat * rc) uw = 0;
        /* (10 December 2026) where the first stage prefers the shift, both points are measured by their whole residuals (the
         * shifted one in the first pass below, the last solution as it is in the second) and the smaller is kept: the first
         * stage alone does not see a plan whose later stages no longer fit the new data (references, bounds and costs that
         * change along the horizon from step to step; the owner's recorded MPC streams, Q217-S035: the shifted point's
         * dual residual 1.27 against 0.09, 8-11 iterations a step against 4). BRISK_MPCSHIFT=3: the first stage's choice
         * alone (as until then). */
        static int cmpok = -1; if (cmpok < 0) { const char *e = getenv("BRISK_MPCSHIFT"); cmpok = !e || atoi(e) == 2 || atoi(e) == 4; }
        if (uw && sh && warm == 2 && cmpok && shm != 1) {
            if (!W->sv) W->sv = aal((size_t)3 * W->nzt + 2 * (size_t)W->nxt + 4 * (size_t)nsd);
            if (W->sv) cmp = 1;
        }
        if (g_dbg) fprintf(stderr, "  warm start: residual of the cold start %.2e, of the last solution %.2e, shifted %.2e: %s\n", rc, rn, rs, !uw ? "cold" : sh ? "shifted" : "as it is");
    }
    int rec = 0; double rsh = 0;
    if (uw) {
        if (cmp) {      /* the last solution kept for the second candidate */
            double *b = W->sv; const size_t nz = (size_t)W->nzt, nx = (size_t)W->nxt, ns = (size_t)nsd;
            memcpy(b, W->z, nz * sizeof(double)); b += nz; memcpy(b, W->pi, nx * sizeof(double)); b += nx;
            memcpy(b, W->t, ns * sizeof(double)); b += ns; memcpy(b, W->lam, ns * sizeof(double)); b += ns;
            memcpy(b, W->s, ns * sizeof(double)); b += ns; memcpy(b, W->mu, ns * sizeof(double));
        }
        if (sh) {
            for (int k = 0; k + 1 < N; k++) if (W->nx[k] == W->nx[k + 1] && W->nu[k] == W->nu[k + 1])
                memcpy(W->z + W->oz[k], W->z + W->oz[k + 1], sizeof(double) * (size_t)W->ld[k]);
            if (warm == 2) {
                for (int k = 0; k + 2 <= N; k++) if (W->nx[k + 1] == W->nx[k + 2]) memcpy(W->pi + W->ox1[k], W->pi + W->ox1[k + 1], sizeof(double) * (size_t)W->nx[k + 1]);
                for (int j = 0; j < nsd; j++) if (W->nxs[j] >= 0) { const int q = W->nxs[j]; W->t[j] = W->t[q]; W->lam[j] = W->lam[q]; W->s[j] = W->s[q]; W->mu[j] = W->mu[q]; }
            }
        }
        memcpy(W->z + nu0, x0, sizeof(double) * (size_t)W->nx[0]);
        if (warm == 2) {
            /* the last solution as it is: each side's slack its distance to the bound (zero where the new data violate it, so
             * that the violation is the slack's residual), the multipliers kept; the first residuals set the pairs (below).
             * (Until the evening of 9 December 2026 the pairs were raised to floors, the multipliers to 0.01 and the slacks to
             * 0.1: 2.0-3.0 iterations a step on the owner's MPC QPs where the re-centring takes 1.1-2.1, bench/qp_r10/mpc/ab_wrec.) */
            warm_slacks(W, P);
            rec = 1;
        } else {
            /* (BRISK_MPCWARM=1, a test: the last solution with its multipliers and slacks raised to 0.001) */
            for (int j = 0; j < nsd; j++) { if (W->lam[j] < 1e-3) W->lam[j] = 1e-3; if (W->soft[j] && W->mu[j] < 1e-3) W->mu[j] = 1e-3; }
            for (int k = 0; k <= N; k++) for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
                const int i = W->si[j]; const double bd = W->sg[j] > 0 ? P->lo[k][i] : P->hi[k][i];
                const double v = W->sg[j] * (sdot(W, k, j, W->z + W->oz[k]) - bd) + W->s[j];
                W->t[j] = v > 1 ? v : v > 1e-3 ? v : 1;
            }
        }
    }
    if (!uw) start_cold(W, P, x0);
    /* the scales of the tolerances: the data's vectors (the primal one: b, the finite bounds, x0; the dual one: q, r, and at
     * each iteration the sizes of H z and of the multipliers) */
    double psc = 1, dsc0 = 1;
    for (int k = 0; k <= N; k++) {
        for (int i = 0; i < W->nx[k]; i++) if (fabs(P->q[k][i]) > dsc0) dsc0 = fabs(P->q[k][i]);
        for (int i = 0; i < W->nu[k]; i++) if (fabs(P->r[k][i]) > dsc0) dsc0 = fabs(P->r[k][i]);
        if (k < N) for (int i = 0; i < W->nx[k + 1]; i++) if (fabs(P->b[k][i]) > psc) psc = fabs(P->b[k][i]);
        for (int j = W->sp[k]; j < W->sp[k + 1]; j++) { const double bd = W->sg[j] > 0 ? P->lo[k][W->si[j]] : P->hi[k][W->si[j]]; if (fabs(bd) > psc) psc = fabs(bd); }
    }
    for (int i = 0; i < W->nx[0]; i++) if (fabs(x0[i]) > psc) psc = fabs(x0[i]);
    int it = 0, status = 3, small = 0, skipm = 0; double mu = 0, ep = 0, ed = 0, obj = 0, reg = 0, mu0 = 0, dsc = dsc0, al = 1;
    W->cgam = 0.5; W->cgsum = 0; W->cgn = 0;
    for (;; it++) {
        /* the residuals: rb (the dynamics), hz = H z + c (the stationarity without the multipliers' terms), rd, rt, rs */
        /* (10 December 2026) after a warm start's re-centring only the pairs have moved: the products with the stages'
         * matrices (rb, hz and the dual residual's terms without the multipliers, kept in rd0 by the pass before) are not
         * made again (the same bits; one of the three passes of a warm step of one iteration) */
        const int skip = skipm; skipm = 0;
        ep = ed = 0; mu = 0; int np = 0; obj = 0; double fin = 0;
        for (int k = 0; k <= N; k++) {
            const int nx = W->nx[k], nu = W->nu[k], nz = nx + nu, ld = W->ld[k];
            const double *zk = W->z + W->oz[k], *c = W->cv + W->oz[k];
            double *h = W->hz + W->oz[k], *rd = W->dz + W->oz[k];       /* (rd in dz's slot: dz is computed afterwards) */
            /* the dynamics' residual rb_k = b_k + [B A] z_k - x_{k+1}, by the columns of [B'; A'] just before the dual
             * residual's product with the same matrix (in the cache for the second: one read of it a pass, as HPIPM's
             * residuals) */
            if (k < N) {
                const int nx1 = W->nx[k + 1], nu1 = W->nu[k + 1]; const double *z1 = W->z + W->oz[k + 1] + nu1;
                double *rb = W->rb + W->ox1[k];
                if (!skip) { for (int i = 0; i < nx1; i++) rb[i] = P->b[k][i] - z1[i]; vgemvt(nz, nx1, W->BA + W->oB[k], ld, zk, rb, 0); }
                for (int i = 0; i < nx1; i++) if (fabs(rb[i]) > ep) ep = fabs(rb[i]);
            }
            if (!skip) {
                memcpy(h, c, sizeof(double) * (size_t)ld);
                if (W->hdg[k]) { const double *H = W->H0 + W->oH[k]; for (int i = 0; i < nz; i++) h[i] = HFMA(H[i + (size_t)i * ld], zk[i], h[i]); }
                else vgemv(nz, nz, W->H0 + W->oH[k], ld, zk, h, 0);
            }
            for (int i = 0; i < nz; i++) obj += 0.5 * zk[i] * h[i] + 0.5 * zk[i] * c[i];
            if (skip) memcpy(rd, W->rd0 + W->oz[k], sizeof(double) * (size_t)ld);
            else {
                memcpy(rd, h, sizeof(double) * (size_t)ld);
                if (k < N) vgemv(nz, W->nx[k + 1], W->BA + W->oB[k], ld, W->pi + W->ox1[k], rd, 0);
                if (k > 0) { const double *pm = W->pi + W->ox1[k - 1]; for (int i = 0; i < nx; i++) rd[nu + i] -= pm[i]; }
                if (rec) memcpy(W->rd0 + W->oz[k], rd, sizeof(double) * (size_t)ld);
            }
            for (int j = W->sp[k]; j < W->sp[k + 1]; j++) {
                const int g = W->gix[j]; const double sgj = W->sg[j];
                const double e = g >= 0 ? W->z[g] : sdot(W, k, j, zk), r = W->t[j] - (sgj * (e - W->bdv[j]) + W->s[j]);
                W->rt[j] = r; if (fabs(r) > ep) ep = fabs(r);
                const double c = -sgj * W->lam[j];
                if (g >= 0) W->dz[g] += c; else saxpy(W, k, j, c, rd);
                mu += W->t[j] * W->lam[j]; np++;
                if (W->soft[j]) {
                    const double zw = W->zwv[j], Zw = W->Zwv[j];
                    W->rs[j] = zw + Zw * W->s[j] - W->lam[j] - W->mu[j];
                    if (fabs(W->rs[j]) > ed) ed = fabs(W->rs[j]);
                    mu += W->s[j] * W->mu[j]; np++;
                    obj += zw * W->s[j] + 0.5 * Zw * W->s[j] * W->s[j];
                }
            }
            for (int i = 0; i < (k == 0 ? nu : nz); i++) { if (fabs(rd[i]) > ed) ed = fabs(rd[i]); fin += rd[i]; }
        }
        /* (10 December 2026) the complementarity at which the step stops: tol on its average (HPIPM's test), or, with gaprel,
         * on its sum (the duality gap of a point without residuals) relative to 1 + |the objective| (the QP solver's test);
         * the corrector's target is floored at a tenth of it */
        const double mtol = W->gaprel && np ? tol * (1 + fabs(obj)) / np : tol;
        mu = np ? mu / np : 0;
        dsc = dsc0;
        for (int i = 0; i < W->nzt; i++) if (fabs(W->hz[i]) > dsc) dsc = fabs(W->hz[i]);
        for (int j = 0; j < nsd; j++) if (W->lam[j] > dsc) dsc = W->lam[j];
        /* (10 December 2026) a point that is not finite (a direction with a NaN or an infinity, from a factorization that
         * lost its accuracy): the maxima above skip a NaN, so the iterations ran on to the limit (100) with a NaN point; the
         * sums made anyway (the objective over z, the complementarity over the pairs, the dual residual's entries over pi)
         * carry it. The solve ends at once as failed: the MPC model then solves the step by the general method, and the next
         * step starts cold (the general QP method's finiteness test, qpipm.c; bench/qp_r11/ipm_audit row 10) */
        if (!isfinite(obj + mu + fin + ep)) { status = 4; if (g_dbg) fprintf(stderr, "  it %2d  the point is not finite: the solve ends\n", it); break; }
        if (ep <= tol * psc && ed <= tol * dsc && mu <= mtol) { status = 0; break; }
        if (rec) {
            /* the warm start, from the last solution's residuals on the new data (the larger of the primal and the dual one,
             * in the units of the tolerances): a point of the central path with complementarity mu lies at a distance of
             * the order of mu from the solution, and the last solution at a distance of the order of its residual r from
             * the new one; the pairs are set to mu = r / 100 (the general QP method's rule, measured there on 72 MPC streams).
             * A residual at the cold start's own complementarity or above: the point is no better than the cold start. */
            double r = fmax(ep / psc, ed / dsc); const double w0 = W->wmu0 > 0 ? W->wmu0 : 1;
            static double f = -1; if (f < 0) f = getenv("BRISK_MPCWRF") ? atof(getenv("BRISK_MPCWRF")) : 1e-2;
            /* (10 December 2026) the two candidates (see the shift above): the shifted point's pass kept, then the last solution
             * as it is measured; the smaller residual's point goes on, with its own pass (no product made again) */
            if (cmp) {
                const size_t nz = (size_t)W->nzt, nxt = (size_t)W->nxt;
                double *srb = W->sv + nz + nxt + 4 * (size_t)nsd, *shz = srb + nxt, *srd = shz + nz;   /* (after the point: rb, hz, rd0) */
                if (cmp == 1 && W->odok) {
                    /* the last solution's residual estimated from the data's change: measured only where it may be the smaller */
                    const double re = asis_estimate(W, P, x0, rn0, psc, dsc);
                    if (g_dbg) fprintf(stderr, "  warm start: the shifted point's residual %.2e, the last solution's as it is estimated at %.2e%s\n", r, re, r <= re ? ": shifted" : "");
                    if (r <= re && !cmptest) cmp = 0;          /* (BRISK_MPCSHIFT=4, a test: the estimate printed, both measured) */
                }
                if (cmp == 1) {
                    rsh = r; memcpy(srb, W->rb, nxt * sizeof(double)); memcpy(shz, W->hz, nz * sizeof(double)); memcpy(srd, W->rd0, nz * sizeof(double));
                    swap_point(W);
                    memcpy(W->z + nu0, x0, sizeof(double) * (size_t)W->nx[0]); warm_slacks(W, P);
                    if (g_dbg) fprintf(stderr, "  warm start: the shifted point's residual %.2e; the last solution as it is next\n", r);
                    cmp = 2; it--; continue;
                }
                if (cmp == 2) {
                    cmp = 0;
                    if (g_dbg) fprintf(stderr, "  warm start: the last solution's residual %.2e against the shifted point's %.2e: %s\n", r, rsh, rsh < r ? "shifted" : "as it is");
                    if (rsh < r) { swap_point(W); memcpy(W->rb, srb, nxt * sizeof(double)); memcpy(W->hz, shz, nz * sizeof(double)); memcpy(W->rd0, srd, nz * sizeof(double)); r = rsh; }
                }
            }
            rec = 0;
            /* (10 December 2026) with the relative gap's stop (gaprel) the pairs' level is the residual's hundredth, or that times
             * the stop's own scale (mtol / tol, about (1 + |obj|) / the pairs' count: the low level) after a warm solve from the
             * hundredth that ended in one or two iterations, until a warm solve from the low level takes three or more. A warm
             * solve that ends so soon kept the warm point's active set, and then the low level ends a step in one iteration
             * where the hundredth takes two (the owner's level-5 MPC families, QPs of 6,448 variables: 21-33 iterations in 20
             * steps against 36-46); where the active set moves, the low level blocks the steps (Q217-0435/0481/0485/0375, QPs
             * of 1,327-7,636 variables: a first predictor step of 0.05-0.13 against 0.23-0.41 from the hundredth; 28-59
             * iterations in 4-5 steps against 17-38). The first steps of a stream are taken from the hundredth. Without gaprel
             * the two levels are the same. bench/qp_r11/warm_level. */
            W->wused = W->wlvl;
            const double gs = W->wlvl ? mtol / tol : 1.0;
            if (!(r < w0)) { start_cold(W, P, x0); W->wused = -1; } else { recentre(W, P, fmax(f * r * gs, 1e-9 * w0)); skipm = 1; }
            if (g_dbg) fprintf(stderr, "  warm start: residual %.2e (primal %.2e, dual %.2e), %s %.2e\n", r, ep / psc, ed / dsc, r < w0 ? "pairs at" : "cold, above", r < w0 ? fmax(f * r * gs, 1e-9 * w0) : w0);
            it--; continue;       /* (the residuals again, at the start set) */
        }
        if (it == 0) { mu0 = mu; if (!uw) W->wmu0 = mu; }
        /* a step that does not move, or a complementarity that grows without bound: no solution is in reach (an infeasible
         * problem's iterates behave so); the caller settles the step */
        small = al < 1e-8 ? small + 1 : 0;
        if (it >= maxit || small >= 3 || mu > 1e12 * (mu0 > 1 ? mu0 : 1)) { status = 3; break; }
        if (tlim > 0 && now() - t0 >= tlim) { status = 6; break; }
        /* the sides' weights in the Newton system */
        for (int j = 0; j < nsd; j++) { const double it = 1.0 / W->t[j], a = W->lam[j] * it; W->it[j] = it; W->aa[j] = a; W->aef[j] = a; }
        if (W->nsoft) for (int j = 0; j < nsd; j++) if (W->soft[j]) {
            const double a = W->aa[j], is = 1.0 / W->s[j], b = W->mu[j] * is, id = 1.0 / (W->Zwv[j] + a + b);
            W->bb[j] = is; W->den[j] = id; W->aef[j] = a * (W->Zwv[j] + b) * id;
        }
        /* Mehrotra's predictor (targets zero): its right-hand side before the factorization, and the backward sweep of its
         * solve run on each stage as soon as the stage is factored, while the stage's matrices are still in the cache (as
         * HPIPM's factorization with the first solve; Frison and Diehl 2020). The same operations in the same order: the
         * same bits as a separate sweep (498 MPC QPs, every step). A solve's two sweeps stream the stages' matrices, 13-15 MB
         * at 100 stages of 48 states and 24 inputs; the fused sweep saves one of the iteration's five passes (mass-spring
         * MPC, 100 stages: 48 states 0.964, 64 states 0.889 a step; 30 stages: level). (BRISK_MPCFUSE=0: the separate
         * sweep, a test.) */
        for (int j = 0; j < nsd; j++) { W->rc[j] = W->t[j] * W->lam[j]; W->rm[j] = W->soft[j] ? W->s[j] * W->mu[j] : 0; }
        static int fu = -1; if (fu < 0) fu = getenv("BRISK_MPCFUSE") ? atoi(getenv("BRISK_MPCFUSE")) : 1;
        if (fu) newton_rhs(W);
        int fr = ric_factor(W, reg, fu);
        while (fr && reg < 1e-4) { reg = reg ? reg * 100 : 1e-10; fr = ric_factor(W, reg, fu); }
        if (fr) {
            /* (the end of the iterations: the slacks of the active sides near zero make the stages' blocks too ill-conditioned
             * to factor; the point reached is returned, at reduced accuracy when it meets 1000 times the tolerances) */
            status = ep <= 1e3 * tol * psc && ed <= 1e3 * tol * dsc && mu <= 1e3 * tol ? 5 : 4;
            if (g_dbg) { double tmn = 1e300, tmx = 0, lmn = 1e300, lmx = 0; for (int j = 0; j < nsd; j++) { tmn = fmin(tmn, W->t[j]); tmx = fmax(tmx, W->t[j]); lmn = fmin(lmn, W->lam[j]); lmx = fmax(lmx, W->lam[j]); }
                fprintf(stderr, "  it %2d  the factorization failed (reg %.0e); slacks %.1e..%.1e, multipliers %.1e..%.1e\n", it, reg, tmn, tmx, lmn, lmx); }
            break;
        }
        /* the predictor's forward sweep; the centring sigma = (mu_aff / mu)^3, the corrector */
        if (fu) ric_forward(W); else { newton_rhs(W); ric_solve(W); }
        newton_post(W);
        double aa = max_step(W); if (aa > 1) aa = 1;
        double mua = 0;
        for (int j = 0; j < nsd; j++) mua += (W->t[j] + aa * W->dt[j]) * (W->lam[j] + aa * W->dl[j]);
        if (W->nsoft) for (int j = 0; j < nsd; j++) mua += (W->s[j] + aa * W->ds[j]) * (W->mu[j] + aa * W->dm[j]);
        mua = np ? mua / np : 0;
        double sg = mu > 0 ? mua / mu : 0; sg = sg * sg * sg; if (sg > 1) sg = 1;
        /* (9 December 2026) the corrector's complementarity target, sigma mu, is not set below a tenth of the tolerance (or
         * below mu where mu is already there): the stopping test asks no less, and a full step with a centring of 1e-13 took
         * the complementarity from 1e-10 to 1e-23 while the dual residual still had to fall, leaving weights lam / t near
         * 1e21 that the next factorization could not take (two steps of the MPC test at a tolerance of 1e-10 ended at
         * reduced accuracy so). (BRISK_MPCTGT=0: no floor, a test.) */
        {   static int tg = -1; if (tg < 0) tg = getenv("BRISK_MPCTGT") ? atoi(getenv("BRISK_MPCTGT")) : 1;
            if (tg && mu > 0 && sg * mu < 0.1 * mtol) sg = fmin(mu, 0.1 * mtol) / mu; }
        for (int j = 0; j < nsd; j++) {
            W->rc[j] = W->t[j] * W->lam[j] + W->dt[j] * W->dl[j] - sg * mu;
            W->rm[j] = W->soft[j] ? W->s[j] * W->mu[j] + W->ds[j] * W->dm[j] - sg * mu : 0;
        }
        newton_rhs(W); ric_solve(W); newton_post(W);
        /* (10 December 2026) Gondzio's centrality correctors (Gondzio 1996; Colombo and Gondzio 2008), as the general QP
         * method's (qpipm.c): at the trial step a~ = min(1, 1.5 a + 0.1) the products of the pairs outside [0.1 sigma mu,
         * 10 sigma mu] are pulled back into it by a change of the complementarity targets (one more solve with the factor in
         * hand), kept while it lengthens the step by 1 % at least; up to three, each tried only when its expected gain pays
         * for its solve: with r the factorization's work in solves and k correctors taken, (r + 3 + k) log(1 - a) /
         * log(1 - a_e) < r + 2 + k, a_e = a + g (a~ - a), g the share of its way a corrector has given in this solve (one prior
         * trial at 1/2), at least 1 - a. Off by default (BRISK_MPCCORR=1: on, a test): on 206 MPC QPs it cut the first solves'
         * iterations 1,493 -> 1,438 and the steps' 6,430 -> 6,199, but on 16 MPC streams the time did not follow (geometric
         * means: first solve 1.079, median step 1.026, slowest step 1.075; mpc_thermal:4 median step 1.24, Q217-0485 slowest
         * 1.42; Q217-0435 0.84). Measured inside the solve (bench/qp_r11/corr_cost, 20 steps, alternated three times) a
         * corrector costs 2-15 % of an iteration, so its own work is not the loss: the gain model, made for cold solves of tens
         * of iterations, promises warm steps of one to four iterations more than they give (Q217-0435: 75 -> 66 iterations
         * for 102 correctors, the steps' time 1.02-1.21; Q217-0481: 123 -> 100 for 182, level; the level-4 and level-5
         * families: one corrector a step, no iteration saved). bench/qp_r11/corr_ab. */
        {   static int gc = -1; if (gc < 0) gc = getenv("BRISK_MPCCORR") ? atoi(getenv("BRISK_MPCCORR")) : 0;
            double am = gc ? max_step(W) : 2;
            const double sm = sg * mu, bl = 0.1 * sm, bu = 10 * sm;
            for (int kc = 0; kc < 3 && am < 1.0 / 0.995; kc++) {
                const double at = fmin(1.0, 1.5 * fmin(am, 1.0) + 0.1), a0 = fmin(1.0, 0.995 * am), a1 = 0.995 * at, r = W->fsr;
                if (!(a1 > a0) || !(a0 < 1.0)) break;
                const double ae = a0 + fmax(W->cgam, 1.0 - a0) * (a1 - a0);
                if (!(ae > a0) || !((r + 3 + kc) * log1p(-a0) / log1p(-ae) < r + 2 + kc)) break;
                double *kz = W->kd, *kp = kz + W->nzt, *kt = kp + W->nxt, *kl = kt + nsd, *ks = kl + nsd, *km = ks + nsd;
                memcpy(kz, W->dz, sizeof(double) * (size_t)W->nzt); memcpy(kp, W->pin, sizeof(double) * (size_t)W->nxt);
                memcpy(kt, W->dt, sizeof(double) * (size_t)nsd); memcpy(kl, W->dl, sizeof(double) * (size_t)nsd);
                if (W->nsoft) { memcpy(ks, W->ds, sizeof(double) * (size_t)nsd); memcpy(km, W->dm, sizeof(double) * (size_t)nsd); }
                for (int j = 0; j < nsd; j++) {
                    double q = (W->t[j] + at * W->dt[j]) * (W->lam[j] + at * W->dl[j]);
                    W->rc[j] -= q < bl ? bl - q : q > bu ? fmax(bu - q, -bu) : 0;
                    if (W->soft[j]) { q = (W->s[j] + at * W->ds[j]) * (W->mu[j] + at * W->dm[j]); W->rm[j] -= q < bl ? bl - q : q > bu ? fmax(bu - q, -bu) : 0; }
                }
                newton_rhs(W); ric_solve(W); newton_post(W);
                const double an = max_step(W), ak = an >= 1.01 * am ? fmin(1.0, 0.995 * an) : a0;
                W->cgsum += fmin(fmax((ak - a0) / (a1 - a0), 0.0), 1.0); W->cgn++; W->cgam = (W->cgsum + 0.5) / (W->cgn + 1.0);
                if (!(an >= 1.01 * am)) {
                    memcpy(W->dz, kz, sizeof(double) * (size_t)W->nzt); memcpy(W->pin, kp, sizeof(double) * (size_t)W->nxt);
                    memcpy(W->dt, kt, sizeof(double) * (size_t)nsd); memcpy(W->dl, kl, sizeof(double) * (size_t)nsd);
                    if (W->nsoft) { memcpy(W->ds, ks, sizeof(double) * (size_t)nsd); memcpy(W->dm, km, sizeof(double) * (size_t)nsd); }
                    break;
                }
                am = an; W->ncorr++;
            }
        }
        /* the step: the largest one that keeps the sides' pairs positive, damped by a fraction that tends to a bound near 1
         * as that step tends to 1: 0.99 for a short step, the bound for a full one, and no damping beyond it (HPIPM's rule,
         * Frison and Diehl 2020, whose bound is 1 - 1e-7). A fixed fraction of 0.995 cuts the complementarity by at most
         * 200 a step where the predictor would reach the solution (a warm start whose active set does not change), and
         * cost a fourth iteration on QPs that HPIPM solves in three. The bound here: 1 - max(1e-7, sigma), at least 0.995 (a
         * pair may come no closer to its boundary than the centring asks of the complementarity: with HPIPM's bound a
         * blocking pair fell 1e7 while the complementarity fell 1e3, and at a tolerance of 1e-10 the stages' blocks could no
         * longer be factored, two steps of the MPC test ending at reduced accuracy). (BRISK_MPCSTEP=0: the fixed fraction;
         * 1: HPIPM's bound.) */
        {   static int sr = -1; if (sr < 0) sr = getenv("BRISK_MPCSTEP") ? atoi(getenv("BRISK_MPCSTEP")) : 2;
            const double am = max_step(W);
            if (sr == 1) al = am >= 1 ? 1 : am * ((1 - am) * 0.99 + am * 0.9999999);
            else if (sr == 2) { const double hi = fmax(0.995, 1 - fmax(1e-7, sg)); al = am >= 1 ? 1 : am * ((1 - am) * 0.99 + am * hi); }
            else { al = 0.995 * am; if (al > 1) al = 1; } }
        if (g_dbg) fprintf(stderr, "  it %2d  primal %.2e  dual %.2e  mu %.2e  sigma %.2e  step %.3f  reg %.0e\n", it, ep, ed, mu, sg, al, reg);
        for (int i = 0; i < W->nzt; i++) W->z[i] += al * W->dz[i];
        memcpy(W->z + nu0, x0, sizeof(double) * (size_t)W->nx[0]);
        for (int i = 0; i < W->nxt; i++) W->pi[i] += al * (W->pin[i] - W->pi[i]);
        for (int j = 0; j < nsd; j++) {
            W->t[j] += al * W->dt[j]; W->lam[j] += al * W->dl[j]; W->s[j] += al * W->ds[j]; W->mu[j] += al * W->dm[j];
        }
    }
    W->have = status == 0 || status == 5;
    if (W->have) keep_data(W, P); else W->odok = 0;
    if (W->wused == 0 && it <= 2) W->wlvl = 1; else if (W->wused == 1 && it >= 3) W->wlvl = 0;
    if (x) { int o = 0; for (int k = 0; k <= N; k++) { memcpy(x + o, W->z + W->oz[k] + W->nu[k], sizeof(double) * (size_t)W->nx[k]); o += W->nx[k]; } }
    if (u) { int o = 0; for (int k = 0; k < N; k++) { memcpy(u + o, W->z + W->oz[k], sizeof(double) * (size_t)W->nu[k]); o += W->nu[k]; } }
    if (sl || su) {
        int o = 0;
        for (int k = 0; k <= N; k++) {
            const int nc = W->nx[k] + W->nu[k] + W->ng[k];
            if (sl) memset(sl + o, 0, sizeof(double) * (size_t)nc);
            if (su) memset(su + o, 0, sizeof(double) * (size_t)nc);
            for (int j = W->sp[k]; j < W->sp[k + 1]; j++) if (W->soft[j]) { double *v = W->sg[j] > 0 ? sl : su; if (v) v[o + W->si[j]] = W->s[j]; }
            o += nc;
        }
    }
    if (info) { info[0] = status; info[1] = it; info[2] = obj; info[3] = ep; info[4] = ed; info[5] = mu; info[6] = now() - t0; info[7] = 5; info[8] = 0; }
    return status == 0 || status == 5 ? 0 : 1;
}
