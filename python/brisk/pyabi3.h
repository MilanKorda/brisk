/* pyabi3.h: the declarations of Python's stable interface (its "stable ABI", PEP 384 and PEP 652) that BRISK's compiled
 * Python module (_fast.c) uses, so that the module is compiled with a C compiler alone, without Python's header files, and
 * one compiled file serves every Python from 3.9 on (the module is named _fast.abi3.so: the name Python gives a module of
 * its stable interface).
 *
 * Every function, structure and constant below is part of Python's stable interface: their layout and meaning are
 * guaranteed not to change in Python 3 (the buffer functions are listed in it from Python 3.11; they and Py_buffer are the
 * same since Python 3.3). The values are those of Python's headers (object.h, pybuffer.h, methodobject.h, moduleobject.h,
 * modsupport.h). The free-threaded Python builds (3.13t and later) have another layout of every object: 3.13t does not
 * load a module named for the stable interface, and 3.14t loads it but would crash in it; the package does not import the
 * module there (_core.py), and the module refuses to start there (_fast.c), so the package uses its ctypes calls.
 * (10 December 2026, the QP developer; the owner: "let's go with the version independent build with the headers included
 * in the package") */
#ifndef BRISK_PYABI3_H
#define BRISK_PYABI3_H
#include <stddef.h>
#include <sys/types.h>

typedef ssize_t Py_ssize_t;
typedef struct _object { Py_ssize_t ob_refcnt; struct _typeobject *ob_type; } PyObject;     /* (PyObject_HEAD) */
typedef struct _typeobject PyTypeObject;
typedef struct _ts PyThreadState;

/* the buffer protocol (pybuffer.h) */
typedef struct {
    void *buf; PyObject *obj; Py_ssize_t len, itemsize; int readonly, ndim; char *format;
    Py_ssize_t *shape, *strides, *suboffsets; void *internal;
} Py_buffer;
#define PyBUF_WRITABLE     0x0001
#define PyBUF_FORMAT       0x0004
#define PyBUF_ND           0x0008
#define PyBUF_STRIDES      (0x0010 | PyBUF_ND)
#define PyBUF_C_CONTIGUOUS (0x0020 | PyBUF_STRIDES)

/* functions and modules (methodobject.h, moduleobject.h, modsupport.h) */
typedef struct { const char *ml_name; void *ml_meth; int ml_flags; const char *ml_doc; } PyMethodDef;
#define METH_FASTCALL 0x0080
typedef struct { PyObject ob_base; PyObject *(*m_init)(void); Py_ssize_t m_index; PyObject *m_copy; } PyModuleDef_Base;
typedef struct {
    PyModuleDef_Base m_base; const char *m_name, *m_doc; Py_ssize_t m_size; PyMethodDef *m_methods;
    void *m_slots, *m_traverse, *m_clear, *m_free;
} PyModuleDef;
#define PyModuleDef_HEAD_INIT { { 1, NULL }, NULL, 0, NULL }
#define PYTHON_ABI_VERSION 3

/* type flags (object.h): an int (or a subclass of int) */
#define Py_TPFLAGS_LONG_SUBCLASS (1UL << 24)

extern PyObject _Py_NoneStruct;          /* None */
extern PyObject *PyExc_TypeError;
extern PyObject *PyExc_ImportError;

unsigned long PyType_GetFlags(PyTypeObject *);
void *PyLong_AsVoidPtr(PyObject *);
long PyLong_AsLong(PyObject *);
PyObject *PyLong_FromLong(long);
double PyFloat_AsDouble(PyObject *);
char *PyBytes_AsString(PyObject *);
int PyObject_GetBuffer(PyObject *, Py_buffer *, int);
void PyBuffer_Release(Py_buffer *);
PyObject *PyErr_Occurred(void);
void PyErr_Clear(void);
void PyErr_SetString(PyObject *, const char *);
PyThreadState *PyEval_SaveThread(void);
void PyEval_RestoreThread(PyThreadState *);
PyObject *PyModule_Create2(PyModuleDef *, int);
const char *Py_GetVersion(void);         /* sys.version */

#if defined(__GNUC__) || defined(__clang__)
#define PyMODINIT_FUNC __attribute__((visibility("default"))) PyObject *
#else
#define PyMODINIT_FUNC PyObject *
#endif
#endif
