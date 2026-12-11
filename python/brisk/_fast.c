/* _fast.c: BRISK's compiled Python module for the calls a small problem makes many times (10 December 2026, the QP developer;
 * the owner's decision of 10 December 2026). The package calls the library through ctypes; for a QP of a few dozen variables
 * ctypes's conversions of the arguments cost about as much as the solve (benchmarker 2, 78 tiny one-shot QPs of the owner's
 * benchmark: time relative to DAQP 0.99 through ctypes, 0.76 through such a module). The module calls five of the library's
 * functions with the arguments the package's ctypes calls take, so the Python code around them is the same:
 *   lean     brisk_solve_qp_lean       a small QP solved once (solve_qp without output)
 *   qupd     brisk_qp_update_resolve   the QP model's step: the changed vectors and the re-solve
 *   qrl      brisk_qp_resolve_lean     the QP model's re-solve
 *   mset     brisk_mpc_set (k = -2)    the MPC model's stage values, every stage at once
 *   msolve   brisk_mpc_solve           the MPC model's step
 * and put, the QP model's five vectors copied into its arrays in one call (update).
 * A pointer argument is None (NULL), an int (an address the package made) or an object with the buffer protocol, C
 * contiguous (a NumPy array: its memory is read without making its address in Python, 0.4 us an array); an empty buffer
 * gives the address of a double nobody reads, as the package's _addr. The library's functions are given by address
 * (init), from the library the package loaded. The Python lock stays the package's; the GIL is released during the call,
 * as ctypes does.
 *
 * Built from this file and pyabi3.h (the declarations of Python's stable interface it uses) by a C compiler alone, as
 * _fast.abi3.so: one file for every Python from 3.9 on (`make libbrisk`). A Python that does not load it (a free-threaded
 * build) or a package without it uses the ctypes calls; BRISK_PYFAST=0 asks for them. */
#include <stdint.h>
#include <string.h>
#include "pyabi3.h"

typedef int (*lean_t)(int, int, const int *, const int *, const double *, const double *, double, const int *, const int *,
                      const double *, const double *, const double *, const double *, const double *, int, const char *const *,
                      double *, double *, double *, double *);
typedef int (*qupd_t)(void *, const double *, const double *, const double *, const double *, const double *, double *, double *,
                      double *, double *);
typedef int (*qrl_t)(void *, double *, double *, double *, double *);
typedef int (*mset_t)(void *, const char *, int, const double *);
typedef int (*msolve_t)(void *, const double *, double *, double *);
static lean_t f_lean; static qupd_t f_qupd; static qrl_t f_qrl; static mset_t f_mset; static msolve_t f_msolve;
static double g_empty[2];

/* the pointer of an argument: None, an int, or a C-contiguous buffer (released by the caller when *got) */
static int arg_ptr(PyObject *o, Py_buffer *b, int *got, int writable, void **p) {
    *got = 0; *p = NULL;
    if (o == &_Py_NoneStruct) return 0;
    if (PyType_GetFlags(o->ob_type) & Py_TPFLAGS_LONG_SUBCLASS) {
        *p = PyLong_AsVoidPtr(o);
        return *p == NULL && PyErr_Occurred() ? -1 : 0;
    }
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0))) return -1;
    *got = 1; *p = b->len > 0 ? b->buf : (void *)g_empty;
    return 0;
}
#define MAXP 16
typedef struct { Py_buffer b[MAXP]; int got[MAXP]; int k; } Args;
static void args_release(Args *A) { for (int i = 0; i < A->k; i++) if (A->got[i]) PyBuffer_Release(&A->b[i]); }
/* the pointers of a[i0 .. i0 + cnt - 1] into p (wmask: the writable ones, bit i for a[i0 + i]); -1 with the error set */
static int args_get(Args *A, PyObject *const *a, int i0, int cnt, unsigned wmask, void **p) {
    for (int i = 0; i < cnt; i++) {
        if (A->k >= MAXP) { PyErr_SetString(PyExc_TypeError, "brisk._fast: too many arguments"); return -1; }
        const int j = A->k++;
        if (arg_ptr(a[i0 + i], &A->b[j], &A->got[j], (wmask >> i) & 1, &p[i])) { A->k--; return -1; }
    }
    return 0;
}
static int nargs(Py_ssize_t n, Py_ssize_t want, const char *usage) {
    if (n == want) return 0;
    PyErr_SetString(PyExc_TypeError, usage);
    return -1;
}

/* init(lean, qupd, qrl, mset, msolve): the library's functions by address (0: not in the library) */
static PyObject *init(PyObject *self, PyObject *const *a, Py_ssize_t n) {
    (void)self;
    if (nargs(n, 5, "init(lean, qupd, qrl, mset, msolve)")) return NULL;
    void *p[5];
    for (int i = 0; i < 5; i++) { p[i] = PyLong_AsVoidPtr(a[i]); if (!p[i] && PyErr_Occurred()) return NULL; }
    f_lean = (lean_t)(uintptr_t)p[0]; f_qupd = (qupd_t)(uintptr_t)p[1]; f_qrl = (qrl_t)(uintptr_t)p[2];
    f_mset = (mset_t)(uintptr_t)p[3]; f_msolve = (msolve_t)(uintptr_t)p[4];
    return PyLong_FromLong(0);
}
static int missing(void *f) {
    if (f) return 0;
    PyErr_SetString(PyExc_TypeError, "brisk._fast: the library has no such function (init)");
    return 1;
}

/* lean(n, m, Pp, Pi, Px, q, c0, Ap, Ai, Ax, rl, ru, xl, xu, nopt, opts, buf): buf of 2 n + max(m, 1) + 9 doubles takes x, y,
 * z and the result's numbers, as the package's _qp_lean lays them out */
static PyObject *lean(PyObject *self, PyObject *const *a, Py_ssize_t na) {
    (void)self;
    if (nargs(na, 17, "lean(n, m, Pp, Pi, Px, q, c0, Ap, Ai, Ax, rl, ru, xl, xu, nopt, opts, buf)") || missing((void *)f_lean)) return NULL;
    const long n = PyLong_AsLong(a[0]), m = PyLong_AsLong(a[1]); const double c0 = PyFloat_AsDouble(a[6]); const long nopt = PyLong_AsLong(a[14]);
    if (PyErr_Occurred()) return NULL;
    Args A; A.k = 0; void *p1[4], *p2[7], *po[2];
    if (args_get(&A, a, 2, 4, 0, p1) || args_get(&A, a, 7, 7, 0, p2) || args_get(&A, a, 15, 2, 2u, po)) { args_release(&A); return NULL; }
    double *b = po[1]; const long m1 = m > 1 ? m : 1; int rc;
    PyThreadState *ts = PyEval_SaveThread();
    rc = f_lean((int)n, (int)m, p1[0], p1[1], p1[2], p1[3], c0, p2[0], p2[1], p2[2], p2[3], p2[4], p2[5], p2[6], (int)nopt,
                (const char *const *)po[0], b, b + n, b + n + m1, b + 2 * n + m1);
    PyEval_RestoreThread(ts);
    args_release(&A);
    return PyLong_FromLong(rc);
}
/* qupd(h, q, lb, ub, l, u, buf, n, m1) */
static PyObject *qupd(PyObject *self, PyObject *const *a, Py_ssize_t na) {
    (void)self;
    if (nargs(na, 9, "qupd(h, q, lb, ub, l, u, buf, n, m1)") || missing((void *)f_qupd)) return NULL;
    const long n = PyLong_AsLong(a[7]), m1 = PyLong_AsLong(a[8]);
    if (PyErr_Occurred()) return NULL;
    Args A; A.k = 0; void *p[7];
    if (args_get(&A, a, 0, 7, 64u, p)) { args_release(&A); return NULL; }
    double *b = p[6]; int rc;
    PyThreadState *ts = PyEval_SaveThread();
    rc = f_qupd(p[0], p[1], p[2], p[3], p[4], p[5], b, b + n, b + n + m1, b + 2 * n + m1);
    PyEval_RestoreThread(ts);
    args_release(&A);
    return PyLong_FromLong(rc);
}
/* qrl(h, buf, n, m1) */
static PyObject *qrl(PyObject *self, PyObject *const *a, Py_ssize_t na) {
    (void)self;
    if (nargs(na, 4, "qrl(h, buf, n, m1)") || missing((void *)f_qrl)) return NULL;
    const long n = PyLong_AsLong(a[2]), m1 = PyLong_AsLong(a[3]);
    if (PyErr_Occurred()) return NULL;
    Args A; A.k = 0; void *p[2];
    if (args_get(&A, a, 0, 2, 2u, p)) { args_release(&A); return NULL; }
    double *b = p[1]; int rc;
    PyThreadState *ts = PyEval_SaveThread();
    rc = f_qrl(p[0], b, b + n, b + n + m1, b + 2 * n + m1);
    PyEval_RestoreThread(ts);
    args_release(&A);
    return PyLong_FromLong(rc);
}
/* mset(h, field (bytes), k, values) */
static PyObject *mset(PyObject *self, PyObject *const *a, Py_ssize_t na) {
    (void)self;
    if (nargs(na, 4, "mset(h, field, k, values)") || missing((void *)f_mset)) return NULL;
    const char *field = PyBytes_AsString(a[1]); const long k = PyLong_AsLong(a[2]);
    if (!field || PyErr_Occurred()) return NULL;
    Args A; A.k = 0; void *h, *v;
    if (args_get(&A, a, 0, 1, 0, &h) || args_get(&A, a, 3, 1, 0, &v)) { args_release(&A); return NULL; }
    int rc;
    PyThreadState *ts = PyEval_SaveThread();
    rc = f_mset(h, field, (int)k, v);
    PyEval_RestoreThread(ts);
    args_release(&A);
    return PyLong_FromLong(rc);
}
/* msolve(h, x0, u0, info) */
static PyObject *msolve(PyObject *self, PyObject *const *a, Py_ssize_t na) {
    (void)self;
    if (nargs(na, 4, "msolve(h, x0, u0, info)") || missing((void *)f_msolve)) return NULL;
    Args A; A.k = 0; void *p[4];
    if (args_get(&A, a, 0, 4, 12u, p)) { args_release(&A); return NULL; }
    int rc;
    PyThreadState *ts = PyEval_SaveThread();
    rc = f_msolve(p[0], p[1], p[2], p[3]);
    PyEval_RestoreThread(ts);
    args_release(&A);
    return PyLong_FromLong(rc);
}

/* put(dst, src, dst, src, ...): each src that is not None copied into its dst (the model's array of doubles) when it is a
 * C-contiguous buffer of doubles of dst's length; returns the mask of the pairs not copied (bit i for pair i: a src of another
 * type, format or length), which the package copies its own way (np.copyto, with its conversions, checks and messages). One
 * call for the five vectors of the QP model's step (update): 2.5 us by five np.copyto on a QP of 7 variables and 13 rows */
static PyObject *put(PyObject *self, PyObject *const *a, Py_ssize_t na) {
    (void)self;
    if (na % 2 || na > 2 * 30) { PyErr_SetString(PyExc_TypeError, "put(dst, src, dst, src, ...)"); return NULL; }
    long bad = 0;
    for (Py_ssize_t i = 0; i < na; i += 2) {
        if (a[i + 1] == &_Py_NoneStruct) continue;
        Py_buffer d, s;
        if (PyObject_GetBuffer(a[i], &d, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) return NULL;
        if (PyObject_GetBuffer(a[i + 1], &s, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) { PyErr_Clear(); PyBuffer_Release(&d); bad |= 1L << (i / 2); continue; }
        const char *fm = s.format ? s.format : "B";
        if (*fm == '@' || *fm == '=' || *fm == '<') fm++;
        if (s.len == d.len && s.itemsize == 8 && fm[0] == 'd' && fm[1] == 0 && d.itemsize == 8) { if (d.len > 0) memcpy(d.buf, s.buf, (size_t)d.len); }
        else bad |= 1L << (i / 2);
        PyBuffer_Release(&s); PyBuffer_Release(&d);
    }
    return PyLong_FromLong(bad);
}

static PyMethodDef methods[] = {
    { "init", (void *)init, METH_FASTCALL, "init(lean, qupd, qrl, mset, msolve): the library's functions by address" },
    { "lean", (void *)lean, METH_FASTCALL, "brisk_solve_qp_lean" },
    { "qupd", (void *)qupd, METH_FASTCALL, "brisk_qp_update_resolve" },
    { "qrl", (void *)qrl, METH_FASTCALL, "brisk_qp_resolve_lean" },
    { "mset", (void *)mset, METH_FASTCALL, "brisk_mpc_set" },
    { "msolve", (void *)msolve, METH_FASTCALL, "brisk_mpc_solve" },
    { "put", (void *)put, METH_FASTCALL, "put(dst, src, ...): vectors of doubles copied into the model's arrays" },
    { NULL, NULL, 0, NULL } };
static PyModuleDef module = { PyModuleDef_HEAD_INIT, "_fast", "BRISK's compiled calls (Python's stable interface)", -1, methods,
                              NULL, NULL, NULL, NULL };
/* a free-threaded Python (3.13t and later) has another layout of every object, the module definition's included: Python 3.14t
 * loads a module named for the stable interface and would crash in PyModule_Create2. The module refuses to start there (the
 * package does not import it there either), and the package uses its ctypes calls */
PyMODINIT_FUNC PyInit__fast(void) {
    if (strstr(Py_GetVersion(), "free-threading")) {
        PyErr_SetString(PyExc_ImportError, "brisk._fast is not built for a free-threaded Python: the package uses ctypes");
        return NULL;
    }
    return PyModule_Create2(&module, PYTHON_ABI_VERSION);
}
