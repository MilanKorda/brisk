"""python -m pytest python/tests   (make pytest)

Needs libbrisk (built by pip install ./python, or make libbrisk for an editable install). The
CVXPY tests need cvxpy >= 1.9 and compare with Clarabel (installed with cvxpy)."""
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

import brisk

# a small SDPA problem (the SDPA manual's example 1); SDPA optimum c'x = -41.9
# F0 = [[-11,0],[0,23]], F1 = [[10,4],[4,0]], F2 = [[0,0],[0,-8]], F3 = [[0,-8],[-8,-2]]
EX1 = dict(blocksizes=[2], c=[48.0, -8.0, 20.0], mat=[0, 0, 1, 1, 2, 3, 3], blk=[1] * 7,
           i=[1, 2, 1, 1, 2, 1, 2], j=[1, 2, 1, 2, 2, 2, 2],
           v=[-11.0, 23.0, 10.0, 4.0, -8.0, -8.0, -2.0])


def maxcut_sdpa(n, seed=0):
    """min sum x_i  s.t.  diag(x) - L/4 >= 0 (the dual of the max-cut relaxation)."""
    rng = np.random.default_rng(seed)
    W = np.triu(rng.random((n, n)) < 0.1, 1).astype(float)
    W = W + W.T
    L = np.diag(W.sum(1)) - W
    iu = np.triu_indices(n)
    v0 = L[iu] / 4
    nz = v0 != 0
    mat = np.concatenate((np.zeros(nz.sum(), int), np.arange(1, n + 1)))
    i = np.concatenate((iu[0][nz] + 1, np.arange(1, n + 1)))
    j = np.concatenate((iu[1][nz] + 1, np.arange(1, n + 1)))
    v = np.concatenate((v0[nz], np.ones(n)))
    return dict(blocksizes=[n], c=np.ones(n), mat=mat, blk=np.ones(mat.size, int), i=i, j=j, v=v)


# a first-order solve that runs until stopped
LONG = {"threads": 1, "fom": 1, "tol": 1e-14, "fomtol": 1e-14, "fommaxit": 10**8, "fomssn": 0}


def test_version():
    assert brisk.version() == "1.7.2"
    assert os.path.exists(brisk.library_path())


def test_solve_sdpa_and_file(tmp_path):
    r = brisk.solve_sdpa(**EX1, verbose=False)
    assert r.status == 0 and r.status_str == "OPTIMAL" and not r.interrupted
    assert np.isclose(np.dot(EX1["c"], r.x), -41.9, atol=1e-6) and np.isclose(r.dobj, 41.9)
    assert r.X[0].shape == (2, 2) and np.max(np.abs(r.dimacs)) < 1e-7
    f = tmp_path / "ex1.dat-s"
    brisk.write_sdpa(f, **EX1)
    r2 = brisk.solve_file(str(f), {"acc": "high"}, verbose=False)
    assert r2.status == 0 and np.allclose(r2.y, r.y, atol=1e-6)


def test_output(capsys):
    brisk.solve_sdpa(**EX1, verbose=True)
    assert "OPTIMAL" in capsys.readouterr().out
    brisk.solve_sdpa(**EX1, verbose=False)
    assert capsys.readouterr().out == ""


def test_advice_in_the_callers_syntax(capsys):
    """1.3.2: the last lines of the log say how to get more accuracy and a guaranteed bound, in
    the syntax of the command that was called."""
    # (31 October 2026, ISSUES 725: no advice after an OPTIMAL result in the default log; the diagnosis, "v", keeps it)
    brisk.solve_sdpa(**EX1, options={"v": True}, verbose=True)
    out = capsys.readouterr().out
    assert "For higher accuracy, in brisk.solve_sdpa(..., options={...}):" in out
    assert '"acc": "high"' in out and '"prec": "dd"' in out
    assert "For a guaranteed bound on the optimal value" in out and '"bound": "d"' in out
    assert '"certify": True' not in out                                            # (a bound is always checked rigorously)
    brisk.solve_sdpa(**EX1, options={"acc": "high", "bound": "d", "v": True}, verbose=True)   # what was asked for is not advised
    out = capsys.readouterr().out
    assert '"acc": "high"' not in out and "For a guaranteed bound" not in out and "For a rigorous check of the bound" not in out
    brisk.solve_sdpa(**EX1, options={"prec": "dd", "v": True}, verbose=True)                  # high precision: the bound only
    out = capsys.readouterr().out
    assert "For higher accuracy" not in out and '"bound": "d"' in out and "in brisk.solve_sdpa(" in out
    import scipy.sparse as sp                                                      # the cone solver ends the same way
    brisk.solve_sedumi(sp.csc_matrix(np.array([[1.0, 1.0, 1.0]])), [1.0], [1.0, 2.0, 3.0], dict(l=3), options={"v": True}, verbose=True)
    out = capsys.readouterr().out
    assert out.count("Summary") == 1 and "in brisk.solve_sedumi(..., options={...}):" in out


def test_advice_cvxpy(capsys):
    cp = pytest.importorskip("cvxpy", minversion="1.9")
    X = cp.Variable((3, 3), PSD=True)
    prob = cp.Problem(cp.Minimize(cp.trace(X)), [X[0, 1] == 1])
    prob.solve(solver=brisk.BRISK(), verbose=True, v=True)   # (ISSUES 725: the advice after OPTIMAL in the diagnosis)
    out = capsys.readouterr().out
    assert "For higher accuracy, in prob.solve(solver=brisk.BRISK(), ...):" in out
    assert 'acc="high"' in out and 'prec="dd"' in out and 'bound="dual"' in out and "certify=True" not in out
    x = cp.Variable(3)                                                             # a second-order cone program
    cp.Problem(cp.Minimize(cp.norm(x, 2)), [cp.sum(x) == 1]).solve(solver=brisk.BRISK(), verbose=True, v=True)
    out = capsys.readouterr().out
    assert "in prob.solve(solver=brisk.BRISK(), ...):" in out and 'acc="high"' in out


def test_bad_option():
    with pytest.raises(RuntimeError):
        brisk.solve_sdpa(**EX1, options=["-nosuchoption"], verbose=False)


def test_options_to_argv():
    assert brisk.options_to_argv({"acc": "high", "-tol": 1e-9, "x": True, "y": None}) == \
        ["-acc", "high", "-tol", "1e-09", "-x"]
    assert brisk.options_to_argv("-acc high") == ["-acc", "high"]
    # an underscore stands for a dash
    assert brisk.options_to_argv({"certify_y": "y.txt", "fomstart_x": "x.txt"}) == \
        ["-certify-y", "y.txt", "-fomstart-x", "x.txt"]


def band_sdpa(n=120):
    """max-cut-type SDP on a path: a tridiagonal (chordal) pattern, X_ii = 1."""
    i, j, v, mat = [], [], [], []
    for k in range(1, n + 1):
        mat.append(0); i.append(k); j.append(k); v.append(-0.25 * (1 if k in (1, n) else 2))
        if k < n:
            mat.append(0); i.append(k); j.append(k + 1); v.append(0.25)
    for k in range(1, n + 1):
        mat.append(k); i.append(k); j.append(k); v.append(1.0)
    return dict(blocksizes=[n], c=np.ones(n), mat=mat, blk=[1] * len(mat), i=i, j=j, v=v)


@pytest.mark.parametrize("chordal, converted", [(-1, True), (0, False), (1, True)])
def test_option_chordal(capsys, chordal, converted):
    """the options reach the solver: chordal decomposition automatic / off / forced."""
    r = brisk.solve_sdpa(**band_sdpa(), options={"chordal": chordal}, verbose=True)
    out = capsys.readouterr().out
    # (31 October 2026, ISSUES 725: the presolve line names the search either way; the Summary's step says it applied)
    assert r.status == 0 and ("chordal decomposition:" in out and "split into cliques" in out) == converted
    r0 = brisk.solve_sdpa(**band_sdpa(), verbose=False)
    assert np.isclose(r.pobj, r0.pobj, rtol=1e-6)


def test_option_symalg(capsys):
    """the *-algebra symmetry reduction (a hidden symmetry under a random orthogonal
    basis): on by default, off with symalg=0, the same objective either way."""
    f = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "hidden_symmetry23.dat-s")
    r = brisk.solve_file(f, options={"v": True}, verbose=True)   # (the presolve's lines: the diagnosis, ISSUES 725)
    out = capsys.readouterr().out
    assert r.status == 0 and "algebra symmetry: block 1: 23 -> 5 3(x2) 4(x3)" in out
    r0 = brisk.solve_file(f, options={"symalg": 0, "v": True}, verbose=True)
    out = capsys.readouterr().out
    assert r0.status == 0 and "algebra symmetry" not in out
    assert np.isclose(r.pobj, r0.pobj, rtol=1e-7)
    assert r.X[0].shape == (23, 23) and np.linalg.eigvalsh(r.X[0]).min() > -1e-8


@pytest.mark.parametrize("how", ["forced", "automatic"])
def test_burer_monteiro(monkeypatch, how):
    """the Burer-Monteiro solver on a max-cut relaxation: the interior-point value, X and y returned"""
    p = maxcut_sdpa(200, seed=1)
    r0 = brisk.solve_sdpa(**p, options={"bm": 0}, verbose=False)
    if how == "automatic":
        monkeypatch.setenv("BRISK_BMAUTON", "100")   # the route from order 100 instead of 2000
        r = brisk.solve_sdpa(**p, verbose=False)
    else:
        r = brisk.solve_sdpa(**p, options={"bm": 1}, verbose=False)
    assert r0.status == 0 and r.status == 0
    assert abs(r.dobj - r0.dobj) <= 1e-7 * (1 + abs(r0.dobj))
    X = r.X[0]
    assert X.shape == (200, 200) and np.allclose(np.diag(X), 1.0, atol=1e-9)
    assert np.min(np.linalg.eigvalsh(X)) > -1e-9
    assert np.allclose(r.y, r0.y, atol=1e-4 * (1 + np.max(np.abs(r0.y))))


def test_missing_file_and_returnx():
    """a missing file is a FileNotFoundError; returnx=0 on a chordal problem returns no X
    (the point is verified on the cliques), returnx=1 and the default return it."""
    with pytest.raises(FileNotFoundError):
        brisk.solve_file("no_such_file.dat-s", verbose=False)
    r0 = brisk.solve_sdpa(**band_sdpa(), options={"chordal": 1, "returnx": 0}, verbose=False)
    assert r0.status == 0 and r0.X is None and r0.y is not None
    for o in ({"chordal": 1}, {"chordal": 1, "returnx": 1}):
        r = brisk.solve_sdpa(**band_sdpa(), options=o, verbose=False)
        assert r.status == 0 and r.X[0].shape == (120, 120) and np.isclose(r.pobj, r0.pobj, atol=1e-6)
        assert np.linalg.eigvalsh(r.X[0]).min() > -1e-7


def test_option_flags_and_values():
    """Flags take True/False and 1/0; numeric options reach the solver."""
    for opts in ({"nohsd": True}, {"nohsd": 1}, {"nohsd": 0}, {"hsd": True}, {"sym": "none"},
                 {"dir": "nt"}, {"nofr": 1}, {"dualize": 0}, {"freeelim": 0}, {"threads": 1}):
        r = brisk.solve_sdpa(**EX1, options=opts, verbose=False)
        assert r.status == 0, opts
    r = brisk.solve_sdpa(**maxcut_sdpa(60), options={"maxit": 2, "nodd": True}, verbose=False)
    assert r.status in (3, 6) or r.iterations <= 2 * 3
    # 1.3.2: the restoration switch and the first-method rule's fraction reach the solver
    r0 = brisk.solve_sdpa(**maxcut_sdpa(60), verbose=False)
    for opts in ({"nopolishr": True}, {"hsdfirstasm": 0}, {"hsdfirstasm": 0.5}):
        r = brisk.solve_sdpa(**maxcut_sdpa(60), options=opts, verbose=False)
        assert r.status == 0 and abs(r.pobj - r0.pobj) <= 1e-7 * (1 + abs(r0.pobj)), opts
    with pytest.raises(RuntimeError):
        brisk.solve_sdpa(**EX1, options={"chordal": "notanumber"}, verbose=False)


def test_interrupt_from_thread():
    threading.Timer(0.5, brisk.interrupt).start()
    t = time.time()
    r = brisk.solve_sdpa(**maxcut_sdpa(150), options=LONG, verbose=False)
    assert r.interrupted and r.status in (5, 6) and r.status_str == "INTERRUPTED"   # 5: the point was already within 1e-6
    assert time.time() - t < 30 and r.y is not None
    r = brisk.solve_sdpa(**EX1, verbose=False)            # the next solve is not affected
    assert r.status == 0 and not r.interrupted


def _sigint_default():
    """The child starts with SIGINT at its default, as under a terminal: a shell runs a background job with SIGINT
    ignored, and Python then leaves it ignored, so a Ctrl-C sent before the library installs its handler was lost."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def test_ctrl_c():
    """SIGINT (Ctrl-C) in a script: the solve stops and returns; a second one abandons it."""
    code = textwrap.dedent(f"""
        import os, signal, threading, sys, time
        sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
        import brisk, test_brisk as T
        threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        r = brisk.solve_sdpa(**T.maxcut_sdpa(150), options=T.LONG, verbose=False)
        print("FIRST", r.status_str, flush=True)
        class Slow:                     # keeps the solver busy in its output callback
            def write(self, s):
                time.sleep(0.05)
            def flush(self):
                pass
        sys.stdout = Slow()
        for dt in (0.3, 0.6):
            threading.Timer(dt, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        try:
            brisk.solve_sdpa(**T.EX1, verbose=True)
        except KeyboardInterrupt:
            sys.__stdout__.write("SECOND KeyboardInterrupt\\n")
        sys.stdout = sys.__stdout__
        print("THIRD", brisk.solve_sdpa(**T.EX1, verbose=False).status_str, flush=True)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, preexec_fn=_sigint_default)
    assert "FIRST INTERRUPTED" in out.stdout, out.stdout + out.stderr
    assert "SECOND KeyboardInterrupt" in out.stdout, out.stdout + out.stderr
    assert "THIRD OPTIMAL" in out.stdout, out.stdout + out.stderr


# ---------------------------------------------------------------------------------- CVXPY
# BRISK's CVXPY layer needs cvxpy >= 1.9 (the last cvxpy for Python 3.9 and 3.10 is 1.7.5): without it,
# only the CVXPY tests are skipped.
try:
    import cvxpy as cp
    from brisk.cvxpy_solver import cone_program_to_sdpa  # noqa: E402
except ImportError:
    cp = None
needs_cvxpy = pytest.mark.skipif(cp is None, reason="the CVXPY layer needs cvxpy 1.9 or later")



def test_ctrl_c_before_the_library_starts():
    """(24 October 2026, ISSUES 272) a Ctrl-C after the solve was handed to the worker thread and before the library
    starts it: the worker held back 0.3 s, the signal at 0.1 s; the solve must stop at once (the library cleared such
    an interrupt when it started, and the solve ran to its end)."""
    code = textwrap.dedent(f"""
        import os, signal, threading, sys, time
        sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
        import brisk, test_brisk as T
        from brisk import _core
        class SlowStart(_core._Worker):
            def _loop(self):
                while True:
                    job = self.jobs.get(); time.sleep(0.3); job()
        _core._worker = SlowStart()
        d = T.maxcut_sdpa(150)
        threading.Timer(0.1, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        r = brisk.solve_sdpa(**d, options=T.LONG, verbose=False)
        print("RESULT", r.status_str, r.interrupted, flush=True)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, preexec_fn=_sigint_default)
    assert "RESULT INTERRUPTED True" in out.stdout, out.stdout + out.stderr

def _rng(seed):
    return np.random.default_rng(seed)


def p_maxcut(n=12):
    rng = _rng(1)
    W = np.triu(rng.random((n, n)) < 0.4, 1).astype(float)
    W = W + W.T
    L = np.diag(W.sum(1)) - W
    X = cp.Variable((n, n), symmetric=True)
    return cp.Problem(cp.Maximize(cp.trace(L @ X) / 4), [X >> 0, cp.diag(X) == 1])


def p_lp_soc_eq():
    rng = _rng(2)
    A = rng.standard_normal((6, 10))
    b = A @ rng.random(10)
    x = cp.Variable(10)
    return cp.Problem(cp.Minimize(cp.norm(x - 1, 2) + cp.sum(x)), [A @ x == b, x >= 0, x <= 3])


def p_lmi_offset():
    rng = _rng(3)
    M = rng.standard_normal((5, 5))
    M = M + M.T
    t = cp.Variable()
    return cp.Problem(cp.Minimize(t + 2.5), [t * np.eye(5) - M >> 0])


def p_psd_variable():
    rng = _rng(4)
    C = rng.standard_normal((6, 6))
    X = cp.Variable((6, 6), PSD=True)
    return cp.Problem(cp.Minimize(cp.trace((C + C.T) @ X)), [cp.trace(X) == 1, X[0, 1] >= 0.05])


def p_socs():
    rng = _rng(5)
    A = rng.standard_normal((30, 20))
    b = rng.standard_normal(30)
    x = cp.Variable(20)
    return cp.Problem(cp.Minimize(cp.norm(A @ x - b) + 0.5 * cp.norm(x[:3]) + cp.norm(x, 1)),
                      [cp.sum(x) == 1])


def p_mixed():
    X = cp.Variable((4, 4), symmetric=True)
    y = cp.Variable(3)
    return cp.Problem(cp.Minimize(cp.trace(X) + cp.sum(y)),
                      [X >> 0.1 * np.eye(4), X[0, 1] == y[0], cp.norm(y) <= X[2, 2], y >= -1,
                       X[3, 3] + y[1] >= 2])


PROBLEMS = [p_maxcut, p_lp_soc_eq, p_lmi_offset, p_psd_variable, p_socs, p_mixed]


@pytest.mark.parametrize("make", PROBLEMS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("form,soc", [("auto", "auto"), ("image", "arrow"), ("image", "tree"),
                                      ("kernel", "arrow"), ("kernel", "tree")])
@needs_cvxpy
def test_cvxpy_against_clarabel(make, form, soc):
    prob = make()
    prob.solve(solver=cp.CLARABEL)
    ref = prob.value
    duals = [np.asarray(c.dual_value, float) for c in prob.constraints]
    prob.solve(solver=brisk.BRISK(), form=form, soc=soc)
    assert prob.status == cp.OPTIMAL
    if form != "auto":
        assert prob.solver_stats.extra_stats["form"] == form
    assert np.isclose(prob.value, ref, rtol=1e-6, atol=1e-7)
    for c, d in zip(prob.constraints, duals):
        # p_psd_variable's dual is not unique in the off-diagonal part: loose tolerance
        tol = 2e-3 if make is p_psd_variable else 2e-4
        assert np.allclose(np.asarray(c.dual_value, float), d, atol=tol, rtol=tol)


@needs_cvxpy
def test_cvxpy_lambda_max():
    prob = p_lmi_offset()
    prob.solve(solver=brisk.BRISK(), acc="high")
    M = prob.constraints[0].args[0].value + prob.variables()[0].value * 0   # t I - M
    assert np.isclose(np.linalg.eigvalsh(M)[0], 0, atol=1e-7)


@needs_cvxpy
def test_cvxpy_log_keyword(capfd):
    """log=True: BRISK's log without CVXPY's own messages (4 November 2026, the owner on the CVXPY example's output)."""
    prob = p_lmi_offset()
    prob.solve(solver=brisk.BRISK(), log=True)
    out = capfd.readouterr().out
    assert "Summary" in out and "(CVXPY)" not in out
    prob.solve(solver=brisk.BRISK())
    assert capfd.readouterr().out == ""


def test_printed_result():
    r = brisk.solve_sdpa(**EX1, verbose=False)
    t = repr(r)
    assert t.startswith("brisk.Result: OPTIMAL") and "primal objective" in t and "dual objective" in t


@needs_cvxpy
def test_cvxpy_options_and_write(tmp_path):
    prob = p_maxcut()
    f = tmp_path / "maxcut.dat-s"
    prob.solve(solver=brisk.BRISK(), write_sdpa=str(f), options=["-acc", "high"], threads=1)
    assert prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and f.exists()
    r = brisk.solve_file(str(f), verbose=False)
    assert np.isclose(abs(r.pobj), abs(prob.value), rtol=1e-7)
    with pytest.raises(cp.error.SolverError):
        prob.solve(solver=brisk.BRISK(), nosuchoption=1)


def _certificate_ok(prob, form):
    """Solve an infeasible problem and check the returned Farkas certificate on CVXPY's data."""
    prob.solve(solver=brisk.BRISK(), form=form)
    assert prob.status == cp.INFEASIBLE, prob.status
    assert all(c.dual_value is not None for c in prob.constraints)
    data, _, _ = prob.get_problem_data(solver=brisk.BRISK())
    s = brisk.BRISK()
    res = s.solve_via_data(data, False, False, {"form": form})
    z = s._certificate(res["res"], res["info"], np.asarray(data["b"], float))
    # CVXPY's convention: PSD duals are matrix entries; for the checks take the adjoint
    from brisk.cvxpy_solver import _duals
    ze = _duals(res["res"], res["info"], ray=True, euclid=True)
    ze = ze * (np.linalg.norm(z) / np.linalg.norm(_duals(res["res"], res["info"], ray=True)))
    A = data["A"]
    assert np.isclose(float(np.asarray(data["b"]) @ ze), -1, rtol=1e-6)
    assert np.max(np.abs(A.T @ ze)) < 1e-5


@needs_cvxpy
@pytest.mark.parametrize("form", ["image", "kernel"])
def test_cvxpy_infeasible_certificates(form):
    x = cp.Variable(2)
    _certificate_ok(cp.Problem(cp.Minimize(x[0]), [x >= 1, x[0] + x[1] <= 1]), form)
    t = cp.Variable()
    _certificate_ok(cp.Problem(cp.Minimize(t), [t * np.eye(3) - np.diag([1.0, 2, 3]) >> 0, t <= 0]), form)
    y = cp.Variable(3)
    _certificate_ok(cp.Problem(cp.Minimize(0), [cp.norm(y) <= 1, y[0] >= 2]), form)
    _certificate_ok(cp.Problem(cp.Minimize(cp.sum(y)), [y >= 0, cp.sum(y) == -1]), form)


@needs_cvxpy
@pytest.mark.parametrize("form", ["image", "kernel", "auto"])
def test_cvxpy_unbounded(form):
    x = cp.Variable(2)
    p = cp.Problem(cp.Minimize(x[0]), [x[1] >= 1])            # x[0] in no constraint
    p.solve(solver=brisk.BRISK(), form=form)
    assert p.status in (cp.UNBOUNDED, cp.UNBOUNDED_INACCURATE)
    p = cp.Problem(cp.Minimize(x[0] + x[1]), [x[0] >= x[1] - 1, x[1] <= 5])
    p.solve(solver=brisk.BRISK(), form=form)
    assert p.status in (cp.UNBOUNDED, cp.UNBOUNDED_INACCURATE)


@needs_cvxpy
def test_cvxpy_auto_form():
    def form_of(prob):
        data, _, _ = prob.get_problem_data(solver=brisk.BRISK())
        return cone_program_to_sdpa(data["A"], data["b"], data["c"], data["dims"])[-1]["form"]
    assert form_of(p_maxcut(30)) == "kernel"             # a PSD variable: its entries are X
    y = cp.Variable(10)                                  # a small LMI in few variables
    M = sum(y[k] * np.diag(np.arange(30) == k).astype(float) for k in range(10))
    assert form_of(cp.Problem(cp.Minimize(cp.sum(y)), [M + np.eye(30) >> 0])) == "image"


@needs_cvxpy
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_cvxpy_time_limit_inaccurate():
    prob = p_maxcut(60)
    prob.solve(solver=brisk.BRISK(), maxit=3)
    assert prob.status in (cp.USER_LIMIT, cp.OPTIMAL_INACCURATE)
    prob.solve(solver=brisk.BRISK(), maxit=3, inaccurate_tol=1e30)
    assert prob.status == cp.OPTIMAL_INACCURATE and prob.value is not None


# ------------------------------------------------------------------- 4.38 bound mode
def _read_sdpa_exact(path):
    """(m, bs, c, entries) with Fractions: the test's own exact reader (an oracle, independent
    of libbrisk)."""
    import re
    from fractions import Fraction
    toks = []
    for line in open(path):
        s = line.strip()
        if s and s[0] not in '"*':
            toks.extend(x for x in re.split(r"[\s,{}()]+", s) if x)
    m, nb = int(toks[0]), int(toks[1])
    bs = [int(float(x)) for x in toks[2:2 + nb]]
    c = [Fraction(x) for x in toks[2 + nb:2 + nb + m]]
    rest = toks[2 + nb + m:]
    ent = []
    for q in range(0, len(rest) - 4, 5):
        t, k, i, j, v = int(rest[q]), int(rest[q + 1]) - 1, int(rest[q + 2]) - 1, int(rest[q + 3]) - 1, Fraction(rest[q + 4])
        ent.append((t, k, min(i, j), max(i, j), v))
    return m, bs, c, ent


def test_bound_mode_low_level(tmp_path):
    """-bound p / d / pd on the max-cut SDPA problem: certificates returned beside the solution
    (never in its place), rigorously certified in libbrisk (always, and by brisk.certify on the
    returned certificates), bracketing the optimum."""
    data = maxcut_sdpa(30, seed=3)
    f = tmp_path / "mc.dat-s"
    brisk.write_sdpa(f, **data)
    r0 = brisk.solve_file(str(f), {"acc": "high"}, verbose=False)
    opt = r0.pobj
    rp = brisk.solve_file(str(f), {"bound": "p"}, verbose=False)
    assert rp.bound["side"] == "p" and rp.bound["valid"] >= 1 and rp.bound["certified"]
    assert set(rp.bounds) == {"p"}
    bp = rp.bounds["p"]
    assert bp["certified"] and bp["rigorous"] == rp.bound["rigorous"] and bp["X"] is not None
    assert bp["rigorous"] >= opt - 1e-7 * (1 + abs(opt))
    cp_ = brisk.certify(str(f), "p", X=bp["X"])
    assert cp_["certified"] and abs(cp_["bound"] - bp["rigorous"]) <= 1e-12 * (1 + abs(opt))
    assert np.max(np.abs(rp.dimacs)) < 1e-6                 # the returned pair is the solve's own point
    rd = brisk.solve_file(str(f), {"bound": "d"}, verbose=False)
    assert rd.bound["side"] == "d" and rd.bound["certified"] and set(rd.bounds) == {"d"}
    cd = brisk.certify(str(f), "d", y=rd.bounds["d"]["y"])
    assert cd["certified"] and cd["bound"] <= opt + 1e-7 * (1 + abs(opt))
    assert cd["bound"] <= cp_["bound"] and abs(cp_["bound"] - cd["bound"]) < 1e-5 * (1 + abs(opt))
    # in memory (exact data) as well
    cm = brisk.certify(data, "d", y=rd.bounds["d"]["y"])
    assert cm["certified"]
    # both sides in one solve
    rb = brisk.solve_file(str(f), {"bound": "pd"}, verbose=False)
    assert set(rb.bounds) == {"p", "d"} and rb.bounds["p"]["certified"] and rb.bounds["d"]["certified"]
    assert rb.bounds["d"]["rigorous"] <= opt + 1e-7 * (1 + abs(opt)) and rb.bounds["p"]["rigorous"] >= opt - 1e-7 * (1 + abs(opt))
    # without -bound: no bound evaluated
    rn = brisk.solve_file(str(f), {}, verbose=False)
    assert rn.bound is None and rn.bounds is None
    # a certificate that is not one: refused by the margin check; with the a-priori bound
    # tr X <= n (diag(X) = 1) any y gives a valid, weaker, lower bound
    bad = brisk.certify(str(f), "d", y=rd.bounds["d"]["y"] * 1.1 + 1.0, prior=False)
    assert not bad["certified"] and bad["reason"]
    badp = brisk.certify(str(f), "d", y=rd.bounds["d"]["y"] * 1.1 + 1.0)
    assert badp["certified"] and badp["bound"] <= opt + 1e-7 * (1 + abs(opt)) and badp["bound"] < cd["bound"]


def test_certify_against_exact_rationals(tmp_path):
    """libbrisk's certificate for the SDPA manual's example 1, checked in exact rational
    arithmetic by the test's own reader: Z(y) positive definite (LDL' in Fractions) and the
    rigorous bound below b'y."""
    from fractions import Fraction
    f = tmp_path / "ex1.dat-s"
    brisk.write_sdpa(f, **EX1)
    rd = brisk.solve_file(str(f), {"bound": "d"}, verbose=False)
    assert rd.bound["certified"]
    m, bs, c, ent = _read_sdpa_exact(str(f))
    yq = [Fraction(float(v)) for v in rd.bounds["d"]["y"]]
    n = bs[0]
    Z = [[Fraction(0)] * n for _ in range(n)]
    for t, k, i, j, v in ent:
        coef = -v if t == 0 else -yq[t - 1] * v
        Z[i][j] += coef
        if i != j:
            Z[j][i] += coef
    A = [row[:] for row in Z]
    for p in range(n):
        assert A[p][p] > 0
        for i in range(p + 1, n):
            f_ = A[i][p] / A[p][p]
            for j in range(p, n):
                A[i][j] -= f_ * A[p][j]
    assert Fraction(rd.bound["rigorous"]) <= sum(bi * yi for bi, yi in zip(c, yq))


@needs_cvxpy
def test_bound_cvxpy():
    prob = p_maxcut(14)
    prob.solve(solver=cp.CLARABEL)
    ref = prob.value                       # Maximize: CVXPY minimizes -f
    for bound, kind in (("primal", "upper"), ("dual", "lower")):
        for form in ("image", "kernel"):
            prob.solve(solver=brisk.BRISK(), bound=bound, form=form, certify=True)
            b = prob.solver_stats.extra_stats["bound"]
            assert b["kind"] == kind and b["valid"] >= 1 and b["certified"]
            assert (b["rigorous"] >= b["value"] - 1e-9) if kind == "upper" else (b["rigorous"] <= b["value"] + 1e-9)
            # the conic problem is  min -f:  an upper bound U >= -ref, a lower bound L <= -ref
            if kind == "upper":
                assert b["value"] >= -ref - 1e-6
            else:
                assert b["value"] <= -ref + 1e-6
    # both sides in one solve: a certified upper and lower bound around the value
    for form in ("image", "kernel"):
        prob.solve(solver=brisk.BRISK(), bound="both", form=form)
        bb = prob.solver_stats.extra_stats["bounds"]
        assert set(bb) == {"upper", "lower"} and bb["upper"]["certified"] and bb["lower"]["certified"]
        assert bb["lower"]["rigorous"] <= -ref + 1e-6 <= bb["upper"]["rigorous"] + 2e-6
    with pytest.raises(ValueError):
        prob.solve(solver=brisk.BRISK(), bound="sideways")


def test_resolve_note_and_cause_fields():
    r = brisk.solve_sdpa(**EX1, verbose=False)
    assert r.n_resolves == 0 and r.cause == "" and r.bound is None


# ---- high precision ----------------------------------------------------------------------
@pytest.mark.parametrize("prec, digits, tol", [("dd", 31, 1e-22), ("qd", 63, 1e-45), (80, 82, 1e-58)])
def test_high_precision_ipm(prec, digits, tol):
    r = brisk.solve_sdpa(**EX1, options={"prec": prec}, verbose=False)
    assert r.status == 0 and r.status_str == "OPTIMAL"
    assert np.max(np.abs(r.dimacs)) < tol
    assert abs(r.dobj - 41.9) < 1e-12
    h = brisk.hp_solution()
    assert h["digits"] >= digits and h["blocksizes"] == [2]
    assert abs(h["pobj"] - h["dobj"]) < tol * 100 and len(h["y"]) == 3 and h["X"][0].shape == (2, 2)
    # all the digits: the dual value agrees with 41.9 far beyond double precision
    import decimal
    assert abs(h["dobj"] - decimal.Decimal("41.9")) < decimal.Decimal(tol) * 100
    assert brisk.hp_solution(str)["y"].dtype == object


@pytest.mark.parametrize("method", ["fom", "lralm"])
def test_high_precision_first_order(method):
    p = maxcut_sdpa(30, seed=1)
    r0 = brisk.solve_sdpa(**p, options={"prec": "dd"}, verbose=False)
    r = brisk.solve_sdpa(**p, options={"prec": "dd", method: 1}, verbose=False)
    assert r.status == 0 and np.max(np.abs(r.dimacs)) < 1e-17
    assert abs(r.dobj - r0.dobj) < 1e-12 * (1 + abs(r0.dobj))


def test_high_precision_reductions(monkeypatch):
    """Theta of the odd cycle C_n is n cos(pi/n) / (1 + cos(pi/n)): the permutation symmetry (a
    dihedral group) and the block structure of the data are used in high precision, and the
    value of the problem as read has all the digits."""
    n = 41
    mat, i, j = [], [], []
    for a in range(1, n + 1):
        for b in range(a, n + 1):
            mat.append(0); i.append(a); j.append(b)                     # F0 = J
    for a in range(1, n + 1):
        mat.append(1); i.append(a); j.append(a)                         # trace
    for a in range(1, n + 1):
        b = a % n + 1
        mat.append(a + 1); i.append(min(a, b)); j.append(max(a, b))     # the edges of the cycle
    c = np.zeros(n + 1); c[0] = 1.0
    p = dict(blocksizes=[n], c=c, mat=mat, blk=[1] * len(mat), i=i, j=j, v=np.ones(len(mat)))
    import decimal
    exact = decimal.Decimal("20.46988027350041917143212453303")
    monkeypatch.setenv("BRISK_HPREDSMALL", "1")                         # (a problem this small skips the analysis otherwise)
    r = brisk.solve_sdpa(**p, options={"prec": "dd", "threads": 1}, verbose=False)
    assert r.status == 0 and np.max(np.abs(r.dimacs)) < 1e-22
    h = brisk.hp_solution()
    assert abs(abs(h["dobj"]) - exact) < decimal.Decimal("1e-20")
    assert h["X"][0].shape == (n, n) and abs(float(np.trace(r.X[0])) - 1.0) < 1e-12
    # X of the problem as read is invariant under the rotation of the cycle
    X = r.X[0]
    assert np.max(np.abs(X - np.roll(np.roll(X, 1, 0), 1, 1))) < 1e-12
    monkeypatch.setenv("BRISK_HPNORED", "all")
    brisk.solve_sdpa(**p, options={"prec": "dd", "threads": 1}, verbose=False)
    assert abs(abs(brisk.hp_solution()["dobj"]) - exact) < decimal.Decimal("1e-20")


def test_high_precision_cleared_by_double_solve():
    brisk.solve_sdpa(**EX1, options={"prec": "dd"}, verbose=False)
    assert brisk.hp_solution() is not None
    brisk.solve_sdpa(**EX1, verbose=False)
    assert brisk.hp_solution() is None


def _free_pair_problem():
    """EX1 with a split free variable f = x1 - x2 (an LP block of two, columns +-a, cost +-1)."""
    p = dict(blocksizes=[2, -2], c=EX1["c"], mat=list(EX1["mat"]), blk=list(EX1["blk"]),
             i=list(EX1["i"]), j=list(EX1["j"]), v=list(EX1["v"]))
    for con, a in ((1, 1.0), (3, 1.0), (0, 1.0)):
        for s, idx in ((1.0, 1), (-1.0, 2)):
            p["mat"].append(con); p["blk"].append(2); p["i"].append(idx); p["j"].append(idx); p["v"].append(s * a)
    return p


def test_high_precision_presolve_free_variable(monkeypatch):
    p = _free_pair_problem()
    r = brisk.solve_sdpa(**p, options={"prec": "qd"}, verbose=False)
    assert r.status == 0 and np.max(np.abs(r.dimacs)) < 1e-40
    assert np.min(r.X[1]) >= 0 and np.prod(r.X[1]) == 0          # the pair: one of the two is zero
    monkeypatch.setenv("BRISK_HPNOPRE", "1")                      # the same without the presolve
    r2 = brisk.solve_sdpa(**p, options={"prec": "qd"}, verbose=False)
    assert abs(r.dobj - r2.dobj) < 1e-10 * (1 + abs(r.dobj))


def test_high_precision_presolve_face():
    """min <C,X>, diag(X) = 1, <ee',X> = 0: no interior; the presolve restricts X to e-perp."""
    n = 6
    rng = np.random.default_rng(3)
    C = rng.standard_normal((n, n)); C = C + C.T
    mat, blk, ii, jj, vv = [], [], [], [], []
    for a in range(n):
        for b in range(a, n):
            mat.append(0); blk.append(1); ii.append(a + 1); jj.append(b + 1); vv.append(-C[a, b])   # F0 = -C
            mat.append(n + 1); blk.append(1); ii.append(a + 1); jj.append(b + 1); vv.append(1.0)
        mat.append(a + 1); blk.append(1); ii.append(a + 1); jj.append(a + 1); vv.append(1.0)
    c = [1.0] * n + [0.0]
    r = brisk.solve_sdpa([n], c, mat, blk, ii, jj, vv, options={"prec": "dd"}, verbose=False)
    assert r.status == 0 and np.max(np.abs(r.dimacs)) < 1e-18
    assert np.max(np.abs(r.X[0] @ np.ones(n))) < 1e-12 and np.allclose(np.diag(r.X[0]), 1.0)


def test_high_precision_extension():
    """A tolerance below what double-double reaches (1e-36): without the extension levels the
    solve ends at its precision limit, with them (the default) it continues in quad-double."""
    n = 5
    rng = np.random.default_rng(11)
    C = rng.standard_normal((n, n)); C = C + C.T
    mat, blk, ii, jj, vv = [], [], [], [], []
    for a in range(n):
        for b in range(a, n):
            mat.append(0); blk.append(1); ii.append(a + 1); jj.append(b + 1); vv.append(-C[a, b])   # F0 = -C
        mat.append(a + 1); blk.append(1); ii.append(a + 1); jj.append(a + 1); vv.append(1.0)
    c = [1.0] * n
    opts = {"prec": "dd", "hptol": 1e-36}
    r0 = brisk.solve_sdpa([n], c, mat, blk, ii, jj, vv, options=dict(opts, hpext=0), verbose=False)
    r = brisk.solve_sdpa([n], c, mat, blk, ii, jj, vv, options=opts, verbose=False)
    assert r0.status != 0 and np.max(np.abs(r0.dimacs)) < 1e-18
    assert r.status == 0 and np.max(np.abs(r.dimacs)) <= 1e-36


def test_high_precision_file_with_header_text(tmp_path):
    """The SDPA manual's layout: text after the numbers of the header lines ("3 =mDIM",
    "2 =bLOCKsTRUCT"); the high-precision reader stopped at the block sizes' text."""
    f = tmp_path / "ex1.dat-s"
    f.write_text('"Example 1 of the SDPA manual\n3 =mDIM\n1 =nBLOCK\n2 =bLOCKsTRUCT\n48 -8 20\n'
                 '0 1 1 1 -11\n0 1 2 2 23\n1 1 1 1 10\n1 1 1 2 4\n2 1 2 2 -8\n3 1 1 2 -8\n3 1 2 2 -2\n')
    r = brisk.solve_file(str(f), {"prec": "dd"}, verbose=False)
    assert r.status == 0 and abs(r.dobj - 41.9) < 1e-12 and np.max(np.abs(r.dimacs)) < 1e-20


def test_high_precision_block_split(monkeypatch):
    """One 6x6 block whose data couple only {1,3,5} and {2,4,6}: solved as two 3x3 blocks,
    returned in the original shape, the same optimum as without the split."""
    n = 6
    rng = np.random.default_rng(5)
    mat, blk, ii, jj, vv = [], [], [], [], []
    for g in (0, 1):
        idx = [g + 1, g + 3, g + 5]
        C = rng.standard_normal((3, 3)); C = C + C.T
        for a in range(3):
            for b in range(a, 3):
                mat.append(0); blk.append(1); ii.append(idx[a]); jj.append(idx[b]); vv.append(-C[a, b])
    for a in range(n):
        mat.append(a + 1); blk.append(1); ii.append(a + 1); jj.append(a + 1); vv.append(1.0)
    c = [1.0] * n
    r = brisk.solve_sdpa([n], c, mat, blk, ii, jj, vv, options={"prec": "dd"}, verbose=False)
    h = brisk.hp_solution()
    assert r.status == 0 and np.max(np.abs(r.dimacs)) < 1e-22
    assert h["blocksizes"] == [n] and r.X[0].shape == (n, n) and r.Z[0].shape == (n, n)
    assert np.allclose(np.diag(r.X[0]), 1.0) and np.all(r.X[0][0::2, 1::2] == 0)
    monkeypatch.setenv("BRISK_HPNOSPLIT", "1")
    r2 = brisk.solve_sdpa([n], c, mat, blk, ii, jj, vv, options={"prec": "dd"}, verbose=False)
    assert r2.status == 0 and abs(r.dobj - r2.dobj) < 1e-12 * (1 + abs(r.dobj))


def test_high_precision_certificates(tmp_path):
    """-prec dd with -bound d / p on the SDPA manual's example 1: rigorous bounds that bracket
    the optimum to 20 digits; the d certificate checked in exact rational arithmetic by the
    test's own reader; brisk.certify(prec=...) on the returned certificates."""
    from fractions import Fraction
    from decimal import Decimal
    f = tmp_path / "ex1.dat-s"
    brisk.write_sdpa(f, **EX1)
    rd = brisk.solve_file(str(f), {"prec": "dd", "bound": "d"}, verbose=False)
    assert rd.status == 0 and rd.bound["side"] == "d" and rd.bound["certified"]
    hd = brisk.hp_solution()
    L = hd["bound"]
    assert isinstance(L, Decimal) and hd["digits"] >= 30 and set(hd["bounds"]) == {"d"} and hd["bounds"]["d"]["bound"] == L
    yc = hd["bounds"]["d"]["y"]                                # the certificate, with all the digits of its check
    assert max(len(v.as_tuple().digits) for v in yc) >= 60
    # exact oracle: Z(y) is positive definite and the bound is below b'y
    m, bs, c, ent = _read_sdpa_exact(str(f))
    yq = [Fraction(v) for v in yc]
    n = bs[0]
    Z = [[Fraction(0)] * n for _ in range(n)]
    for t, k, i, j, v in ent:
        coef = -v if t == 0 else -yq[t - 1] * v
        Z[i][j] += coef
        if i != j:
            Z[j][i] += coef
    A = [row[:] for row in Z]
    for p in range(n):
        assert A[p][p] > 0
        for i in range(p + 1, n):
            f_ = A[i][p] / A[p][p]
            for j in range(p, n):
                A[i][j] -= f_ * A[p][j]
    by = sum(bi * yi for bi, yi in zip(c, yq))
    assert Fraction(L) <= by and by - Fraction(L) < Fraction(1, 10 ** 25) * (1 + abs(by))
    cd = brisk.certify(str(f), "d", y=yc, prec="dd")
    assert cd["certified"] and abs(cd["bound"] - L) <= Decimal("1e-28") * (1 + abs(L))
    rp = brisk.solve_file(str(f), {"prec": "dd", "bound": "p"}, verbose=False)
    assert rp.bound["side"] == "p" and rp.bound["certified"]
    hp_ = brisk.hp_solution()
    U = hp_["bound"]
    assert L <= U and U - L < Decimal("1e-20") * (1 + abs(L))
    assert rd.bound["rigorous"] <= float(L) and float(U) <= rp.bound["rigorous"]
    cp_ = brisk.certify(str(f), "p", X=hp_["bounds"]["p"]["X"], prec="dd")
    assert cp_["certified"] and cp_["bound"] >= L
    # both sides in one solve: the same bounds; the solution is the solve's own
    rb = brisk.solve_file(str(f), {"prec": "dd", "bound": "pd"}, verbose=False)
    hb = brisk.hp_solution()
    assert rb.status == 0 and set(hb["bounds"]) == {"p", "d"}
    assert hb["bounds"]["d"]["bound"] == L and hb["bounds"]["p"]["bound"] == U
    assert rb.bounds["p"]["certified"] and rb.bounds["d"]["certified"] and rb.bounds["p"]["X"] is not None
    # a wrong certificate is not certified
    bad = brisk.certify(str(f), "d", y=[v * 2 + 1 for v in yc], prec="dd")
    assert not bad["certified"]
    # without a bound option there is no bound
    brisk.solve_file(str(f), {"prec": "dd"}, verbose=False)
    assert brisk.hp_solution()["bound"] is None and brisk.hp_solution()["bounds"] == {}


# ---- problems in SeDuMi format, second-order cones ----------------------------------------------
def _cone_point(rng, K, slack=False):
    """A point in the interior of K (zeros on the free part of a slack)."""
    v = [np.zeros(K.get("f", 0)) if slack else rng.standard_normal(K.get("f", 0)), rng.random(K.get("l", 0)) + 0.1]
    for d in K.get("q", []):
        t = rng.standard_normal(d - 1)
        v.append(np.r_[np.linalg.norm(t) + 0.1 + rng.random(), t])
    for d in K.get("r", []):
        t = rng.standard_normal(d - 2)
        a = 0.5 + rng.random()
        v.append(np.r_[a, t @ t / (2 * a) + 0.1 + rng.random(), t])
    for d in K.get("s", []):
        G = rng.standard_normal((d, d))
        v.append((G @ G.T / d + 0.1 * np.eye(d)).ravel(order="F"))
    return np.concatenate(v)


def _sedumi_problem(K, m, seed=0):
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    x, z = _cone_point(rng, K), _cone_point(rng, K, slack=True)
    A = sp.random(m, x.size, 0.4, random_state=rng, format="csc", data_rvs=rng.standard_normal)
    return A, A @ x, A.T @ rng.standard_normal(m) + z


def _cone_violation(v, K, dual=False):
    w, p = 0.0, K.get("f", 0)
    if dual and p:
        w = np.abs(v[:p]).max()
    if K.get("l", 0):
        w = max(w, -v[p:p + K["l"]].min())
    p += K.get("l", 0)
    for d in K.get("q", []):
        w = max(w, np.linalg.norm(v[p + 1:p + d]) - v[p])
        p += d
    for d in K.get("r", []):
        w = max(w, v[p + 2:p + d] @ v[p + 2:p + d] - 2 * v[p] * v[p + 1], -v[p], -v[p + 1])
        p += d
    for d in K.get("s", []):
        M = v[p:p + d * d].reshape(d, d)
        w = max(w, -np.linalg.eigvalsh((M + M.T) / 2).min())
        p += d * d
    return w


@pytest.mark.parametrize("K, m", [(dict(l=30), 10), (dict(f=3, l=5, q=[4, 7, 3], r=[5, 3]), 10),
                                  (dict(q=[30] * 8), 60), (dict(f=2, l=4, q=[4, 6], r=[4], s=[3, 1, 5]), 12),
                                  (dict(s=[6, 4]), 8)])
def test_solve_sedumi(K, m):
    A, b, c = _sedumi_problem(K, m)
    r = brisk.solve_sedumi(A, b, c, K, verbose=False)
    assert isinstance(r, brisk.ConeResult) and r.status == 0
    z = c - A.T @ r.y
    assert np.linalg.norm(A @ r.x - b) < 1e-7 * (1 + np.linalg.norm(b))
    assert abs(c @ r.x - b @ r.y) < 1e-7 * (1 + abs(c @ r.x))
    assert _cone_violation(r.x, K) < 1e-7 and _cone_violation(z, K, dual=True) < 1e-7
    assert np.allclose(r.z, z, atol=1e-6 * (1 + np.abs(z).max()))      # the cone solver returns its slack: in the cone, equal to c - A'y within the tolerance
    assert abs(r.pobj - c @ r.x) < 1e-9 * (1 + abs(r.pobj))


def test_solve_sedumi_cone_and_sdp_solver_agree():
    K = dict(f=3, l=5, q=[4, 7, 3], r=[5, 3])
    A, b, c = _sedumi_problem(K, 10, seed=3)
    r1 = brisk.solve_sedumi(A, b, c, K, verbose=False)
    r2 = brisk.solve_sedumi(A, b, c, K, {"socpsolver": 0}, verbose=False)
    r3 = brisk.solve_sedumi(A, b, c, K, {"prec": "dd"}, verbose=False)
    assert r1.status == 0 and r2.status in (0, 5) and r3.status == 0
    assert abs(r1.pobj - r2.pobj) < 1e-6 * (1 + abs(r1.pobj))
    assert abs(r1.pobj - r3.pobj) < 1e-7 * (1 + abs(r1.pobj)) and np.max(np.abs(r3.dimacs)) < 1e-18
    # (5 November 2026, the SOCP developer) x compared at high accuracy: the default tolerance bounds the residuals and the
    # gap (the DIMACS errors, 1e-8), not the distance of x to the optimum, which is that bound times the problem's
    # conditioning. Here the optimum is unique and strictly complementary, yet at the default tolerance the free variables
    # are 1.1e-4 from it (DIMACS errors 9.8e-9); at -acc high 1e-6, at tolerance 1e-12 3e-7.
    r4 = brisk.solve_sedumi(A, b, c, K, {"acc": "high"}, verbose=False)
    assert r4.status == 0 and np.allclose(r4.x, r3.x, atol=1e-5 * (1 + np.abs(r3.x).max()))


def test_solve_sedumi_infeasible_and_unbounded():
    import scipy.sparse as sp
    # x in the cone of dimension 3 with x1 = -1: primal infeasible, farkas_y the certificate (b'y = 1; 8 December 2026: apart
    # from y, which holds dual points only)
    r = brisk.solve_sedumi(sp.csc_matrix([[1.0, 0, 0]]), [-1.0], [1.0, 0, 0], dict(q=[3]), verbose=False)
    assert r.status == 1 and r.dual_kind == 2 and r.y is None and abs(-r.farkas_y[0] - 1) < 1e-8
    # min x1 + 2 x3 on the cone with x2 = 0: unbounded along (1, 0, -1), ray the certificate (c'x = -1)
    r = brisk.solve_sedumi(sp.csc_matrix([[0.0, 1.0, 0]]), [0.0], [1.0, 0, 2.0], dict(q=[3]), verbose=False)
    d = r.ray
    assert r.status == 2 and r.primal_kind == 2 and r.x is None and abs(d[0] + 2 * d[2] + 1) < 1e-8 and d[0] >= np.linalg.norm(d[1:]) - 1e-9
    with pytest.raises(ValueError):
        brisk.solve_sedumi(sp.csc_matrix([[1.0, 0, 0]]), [1.0], [1.0, 0, 0], dict(q=[4]), verbose=False)


def test_solve_socp_general_form():
    """(10 November 2026) brisk.solve_socp: rows l <= A x <= u, bounds lb <= x <= ub, cones as lists of variables"""
    import scipy.sparse as sp
    inf = np.inf
    # min t  s.t.  |(x1, x2)| <= t,  x1 + x2 >= 1: x1 = x2 = 1/2, t = 1/sqrt(2); y > 0 at the row's lower bound
    r = brisk.solve_socp([1.0, 0, 0], A=sp.csc_matrix([[0.0, 1, 1]]), l=[1.0], u=[inf], q=[[0, 1, 2]], verbose=False)
    assert r.status == 0 and abs(r.pobj - np.sqrt(0.5)) < 1e-7 and np.allclose(r.x[1:], 0.5, atol=1e-6) and r.y[0] > 0
    assert np.allclose(r.z, np.array([1.0, 0, 0]) - sp.csc_matrix([[0.0, 1, 1]]).T @ r.y, atol=1e-12)
    # boxes, a ranged row, a row with no bound, an upper bound on a cone's head, c0: min 10 - x1 - x2 with |(x1, x2)| <= t <= 1, 0 <= x1 <= 1/2
    A = sp.csc_matrix([[0.0, 1, -1], [0.0, 1, 7]])
    r = brisk.solve_socp([0.0, -1, -1], A=A, l=[-2.0, -inf], u=[2.0, inf], lb=[-inf, 0, -inf], ub=[1.0, 0.5, inf], q=[[0, 1, 2]],
                         c0=10.0, verbose=False)
    assert r.status == 0 and abs(r.pobj - (10 - (1 + np.sqrt(3)) / 2)) < 1e-6 and abs(r.x[1] - 0.5) < 1e-6 and r.y[1] == 0.0
    # a rotated cone with a fixed head: min x2  s.t.  2 x0 x1 >= x2^2,  x0 = 1,  x1 <= 2: x2 = -2
    r = brisk.solve_socp([0.0, 0, 1], lb=[1.0, -inf, -inf], ub=[1.0, 2.0, inf], r=[[0, 1, 2]], verbose=False)
    assert r.status == 0 and abs(r.pobj + 2) < 1e-6 and abs(r.x[0] - 1) < 1e-7
    # primal infeasible and unbounded
    r = brisk.solve_socp([0.0, 1, 0], A=sp.csc_matrix([[1.0, 0, 0]]), l=[2.0], lb=[0, -inf, -inf], ub=[1.0, inf, inf], q=[[1, 2]],
                         verbose=False)
    assert r.status == 1
    r = brisk.solve_socp([-1.0, 0], ub=[inf, 1.0], q=[[0, 1]], verbose=False)
    assert r.status == 2 and r.primal_kind == 2 and r.ray[0] > 0
    # bad data: a variable in two cones
    with pytest.raises((ValueError, RuntimeError)):
        brisk.solve_socp([1.0, 0, 0], q=[[0, 1], [0, 2]], verbose=False)


def test_solve_lp_general_form():
    """(10 November 2026) brisk.solve_lp: rows l <= A x <= u, bounds lb <= x <= ub, the path of an MPS file"""
    import scipy.sparse as sp
    inf = np.inf
    # min -x1 - 2 x2 + 10  s.t.  x1 + x2 <= 4,  x1 + 3 x2 <= 6,  -1 <= x1 - x2 <= 3,  0 <= x1 <= 3,  x2 >= 0:  x = (3, 1), 5
    A = sp.csc_matrix([[1.0, 1], [1, 3], [1, -1]])
    kw = dict(A=A, l=[-inf, -inf, -1], u=[4.0, 6, 3], lb=[0.0, 0], ub=[3.0, inf], c0=10.0, verbose=False)
    r = brisk.solve_lp([-1.0, -2], options=["-threads", "1"], **kw)
    assert r.status == 0 and abs(r.obj - 5) < 1e-9 and np.allclose(r.x, [3, 1], atol=1e-9)
    for meth in ("1", "2", "3", "4", "5"):
        r = brisk.solve_lp([-1.0, -2], options=["-threads", "1", "-lpmethod", meth], **kw)
        assert r.status == 0 and abs(r.obj - 5) < 1e-7, meth
        if r.y is not None:      # the duals: z = c - A'y, y <= 0 at the upper sides, 0 on the inactive row, z_2 = 0, z_1 <= 0 at x1's bound
            assert np.allclose(r.z, np.array([-1.0, -2]) - A.T @ r.y, atol=1e-9) and r.y[0] <= 1e-9 and r.y[1] <= 1e-9 and abs(r.y[2]) <= 1e-9
            assert abs(r.z[1]) <= 1e-7 and r.z[0] <= 1e-7 and abs(4 * r.y[0] + 6 * r.y[1] + 3 * r.z[0] + 10 - r.obj) < 1e-7, meth
    r = brisk.solve_lp([-1.0, -2], options=["-threads", "1", "-lpmethod", "2"], **kw)
    assert r.y is not None and r.z is not None
    # a dense A and a free variable (no lb): min x  s.t.  x >= 1 (a row): x = 1
    r = brisk.solve_lp([1.0], A=np.array([[1.0]]), l=[1.0], verbose=False)
    assert r.status == 0 and abs(r.x[0] - 1) < 1e-9
    # primal infeasible, unbounded
    r = brisk.solve_lp([1.0], A=sp.csc_matrix([[1.0]]), l=[2.0], lb=[0.0], ub=[1.0], verbose=False)
    assert r.status == 1
    r = brisk.solve_lp([-1.0, 0], A=sp.csc_matrix([[1.0, -1]]), u=[1.0], lb=[0.0, 0], verbose=False)
    assert r.status == 2
    # bad data: a NaN cost, crossed bounds
    with pytest.raises((ValueError, RuntimeError)):
        brisk.solve_lp([np.nan, 1.0], A=A[:, :2], verbose=False)
    with pytest.raises((ValueError, RuntimeError)):
        brisk.solve_lp([1.0, 1.0], lb=[2.0, 0], ub=[1.0, 1], verbose=False)


def test_solve_lp_agrees_with_mps_file(tmp_path):
    """the same LP as an MPS file and as arrays: the same status and objective (one thread)"""
    import scipy.sparse as sp
    p = tmp_path / "t.mps"
    p.write_text("NAME T\nROWS\n N obj\n L r0\n L r1\n G r2\nCOLUMNS\n x1 obj -1 r0 1\n x1 r1 1 r2 1\n x2 obj -2 r0 1\n x2 r1 3 r2 -1\n"
                 "RHS\n rhs r0 4 r1 6\n rhs r2 -1\nRANGES\n rng r2 4\nBOUNDS\n UP bnd x1 3\nENDATA\n")
    f = brisk.solve_file(str(p), options=["-threads", "1"], verbose=False)
    r = brisk.solve_lp([-1.0, -2], A=sp.csc_matrix([[1.0, 1], [1, 3], [1, -1]]), l=[-np.inf, -np.inf, -1], u=[4.0, 6, 3],
                       lb=[0.0, 0], ub=[3.0, np.inf], options=["-threads", "1"], verbose=False)
    assert f.status == r.status == 0 and f.pobj == r.obj


def test_solve_socp_agrees_with_sedumi_form():
    """the same random SOCP with boxes and inequality rows written by hand in SeDuMi's form (slacks, shifts) and given to
    solve_socp: the same optimal value"""
    import scipy.sparse as sp
    rng = np.random.default_rng(7)
    n, m = 12, 5
    A = rng.standard_normal((m, n))
    x0 = np.r_[3.0, 0.2 * rng.standard_normal(5), np.abs(rng.standard_normal(6)) * 0.3]   # a strictly feasible point
    lo, up = A @ x0 - 1.0, A @ x0 + 1.0
    c = rng.standard_normal(n); c[0] = 1.0
    lb = np.r_[-np.inf * np.ones(6), np.zeros(6)]; ub = np.r_[np.inf * np.ones(6), np.ones(6)]
    r = brisk.solve_socp(c, A=sp.csc_matrix(A), l=lo, u=up, lb=lb, ub=ub, q=[[0, 1, 2, 3, 4, 5]], verbose=False)
    # the SeDuMi form by hand: variables [cone (6) | s = x[6:] >= 0 (6) | t box slacks (6) | row slacks below (m) | above (m)]
    N = 6 + 6 + 6 + m + m
    Aeq = np.zeros((m + 6 + m, N)); b = np.zeros(m + 6 + m); cc = np.zeros(N)
    Aeq[:m, :12] = A; Aeq[:m, 18:18 + m] = -np.eye(m); b[:m] = lo            # A x - s1 = lo
    Aeq[m:m + 6, 6:12] = np.eye(6); Aeq[m:m + 6, 12:18] = np.eye(6); b[m:m + 6] = 1.0     # x + t = 1 on the boxed variables
    Aeq[m + 6:, 18:18 + m] = np.eye(m); Aeq[m + 6:, 18 + m:] = np.eye(m); b[m + 6:] = up - lo   # s1 + s2 = up - lo
    cc[:12] = c
    K = dict(l=N - 6, q=[6])
    perm = np.r_[np.arange(6, N), np.arange(6)]           # SeDuMi's order: the nonnegative block first, then the cone
    rs = brisk.solve_sedumi(sp.csc_matrix(Aeq[:, perm]), b, cc[perm], K, verbose=False)
    assert r.status == 0 and rs.status == 0
    assert abs(r.pobj - rs.pobj) <= 1e-6 * (1 + abs(rs.pobj))
    assert np.all(r.x[6:] >= -1e-8) and np.all(r.x[6:] <= 1 + 1e-8) and np.all(A @ r.x >= lo - 1e-6) and np.all(A @ r.x <= up + 1e-6)


@pytest.mark.parametrize("compress", [True, False])
def test_sedumi_mat_file(tmp_path, compress):
    import scipy.io as sio
    K = dict(f=2, l=4, q=[4, 6], r=[4], s=[3, 1, 5])
    A, b, c = _sedumi_problem(K, 12, seed=1)
    Kd = {k: np.array(v, dtype=float).reshape(1, -1) for k, v in K.items()}
    f = str(tmp_path / "p.mat")
    sio.savemat(f, {"A": A, "b": b.reshape(-1, 1), "c": c.reshape(-1, 1), "K": Kd}, do_compression=compress)
    r0 = brisk.solve_sedumi(A, b, c, K, verbose=False)
    r1 = brisk.solve_file(f, verbose=False)
    assert isinstance(r1, brisk.ConeResult) and r1.status == 0 and np.array_equal(r0.y, r1.y) and np.array_equal(r0.x, r1.x)
    sio.savemat(f, {"At": A.T.tocsc(), "b": b, "c": c, "K": Kd})
    r2 = brisk.solve_file(f, verbose=False)
    assert np.array_equal(r0.y, r2.y)
    lib = brisk.library_path()
    exe = os.path.join(os.path.dirname(lib), "brisk")
    if os.path.exists(exe):                     # the command line on the same file
        xf = str(tmp_path / "x.txt")
        out = subprocess.run([exe, f, "-x", xf, "-v"], capture_output=True, text=True)   # (the file's header line: the diagnosis)
        assert out.returncode == 0 and "SeDuMi problem" in out.stdout
        assert np.allclose(np.loadtxt(xf), r0.x, atol=1e-6 * (1 + np.abs(r0.x).max()))


def test_sedumi_free_variables_substituted():
    """Free variables determined by short rows are substituted out by the cone solver's presolve
    (exact postsolve of x and y), also when nothing is left to solve (a square system)."""
    import scipy.sparse as sp
    A = sp.csc_matrix(np.array([[1.0, 2.0], [0.0, 1.0]])); b = np.array([5.0, 1.0]); c = np.array([1.0, 1.0])
    r = brisk.solve_sedumi(A, b, c, dict(f=2, l=0, q=[], r=[]), verbose=False)
    assert r.status == 0 and r.iterations == 0
    assert np.allclose(r.x, [3.0, 1.0]) and np.allclose(r.y, [1.0, -1.0]) and abs(r.pobj - 4.0) < 1e-12
    # a cone problem with its free variable then fixed by a singleton row at its optimal value: the
    # row is substituted out, the optimum is the same, and the row's multiplier makes c - A'y vanish
    K = dict(f=1, l=3, q=[3], r=[])
    A, b, c = _sedumi_problem(K, 5, seed=11)
    r0 = brisk.solve_sedumi(A, b, c, K, verbose=False)
    assert r0.status == 0
    row = np.zeros(A.shape[1]); row[0] = 2.0
    A2 = sp.vstack([sp.csc_matrix(A), sp.csr_matrix(row)]).tocsc(); b2 = np.r_[b, 2.0 * r0.x[0]]
    r = brisk.solve_sedumi(A2, b2, c, K, verbose=False)
    assert r.status == 0 and abs(r.x[0] - r0.x[0]) < 1e-7 * (1 + abs(r0.x[0]))
    assert abs(r.pobj - r0.pobj) <= 1e-7 * (1 + abs(r0.pobj))
    assert np.linalg.norm(A2 @ r.x - b2) <= 1e-7 * (1 + np.linalg.norm(b2))
    z = c - A2.T @ r.y
    assert abs(z[0]) <= 1e-7 * (1 + np.abs(c).max())           # the free variable's dual slack is zero


def test_sedumi_split_free_variables():
    """Free variables written as differences of nonnegative ones (two columns a, -a with costs
    c, -c) are merged by the cone solver's presolve; x comes back as the positive and negative
    parts, and the result is that of the problem with K.f."""
    import scipy.sparse as sp
    K = dict(f=3, l=5, q=[4, 3], r=[3])
    A, b, c = _sedumi_problem(K, 9, seed=5)
    r0 = brisk.solve_sedumi(A, b, c, K, verbose=False)
    A = sp.csc_matrix(A)
    f = K["f"]
    A2 = sp.hstack([A[:, :f], -A[:, :f], A[:, f:]]).tocsc()
    c2 = np.r_[c[:f], -c[:f], c[f:]]
    K2 = dict(K, f=0, l=K["l"] + 2 * f)
    r1 = brisk.solve_sedumi(A2, b, c2, K2, verbose=False)
    assert r0.status == 0 and r1.status == 0
    assert abs(r1.pobj - r0.pobj) <= 1e-6 * (1 + abs(r0.pobj))
    x = r1.x
    assert (x[:2 * f] >= 0).all() and (np.minimum(x[:f], x[f:2 * f]) == 0).all()         # the two parts
    assert np.allclose(x[:f] - x[f:2 * f], r0.x[:f], atol=1e-5 * (1 + np.abs(r0.x).max()))
    assert np.linalg.norm(A2 @ x - b) <= 1e-7 * (1 + np.linalg.norm(b))
    assert (r1.z[:2 * f] >= 0).all()


def test_cvxpy_cone_solver():
    cp = pytest.importorskip("cvxpy", minversion="1.9")
    rng = np.random.default_rng(0)
    n = 30
    A, b = rng.standard_normal((50, n)), rng.standard_normal(50)
    x = cp.Variable(n)
    cons = [cp.norm(x[:10]) <= 1, x[10:] >= -1, cp.sum(x) == 0.5, cp.quad_over_lin(x[5:15], 1) <= 2]
    prob = cp.Problem(cp.Minimize(cp.norm(A @ x - b) + cp.norm1(x)), cons)
    v1 = prob.solve(solver=brisk.BRISK())
    assert prob.status == "optimal" and prob.solver_stats.extra_stats["form"] == "cone"
    x1, d1 = x.value.copy(), [np.atleast_1d(c.dual_value).copy() for c in cons[1:3]]
    v2 = prob.solve(solver=brisk.BRISK(), socpsolver=0)
    assert prob.solver_stats.extra_stats["form"] != "cone" and abs(v1 - v2) < 1e-6 * (1 + abs(v1))
    assert np.allclose(x1, x.value, atol=1e-4)
    for a, c in zip(d1, cons[1:3]):
        assert np.allclose(a, np.atleast_1d(c.dual_value), atol=1e-4)
    v3 = prob.solve(solver=cp.CLARABEL)
    assert abs(v1 - v3) < 1e-6 * (1 + abs(v1))
    p2 = cp.Problem(cp.Minimize(cp.sum(x)), [cp.norm(x) <= 1, x[0] >= 2])
    p2.solve(solver=brisk.BRISK())
    assert p2.status == "infeasible"
    p3 = cp.Problem(cp.Minimize(cp.sum(x)), [cp.norm(x[1:]) <= x[0]])
    p3.solve(solver=brisk.BRISK())
    assert p3.status == "unbounded"
    p4 = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 1, x[:3] <= 4])       # a linear program
    assert abs(p4.solve(solver=brisk.BRISK()) - 30) < 1e-6 and p4.solver_stats.extra_stats["form"] == "cone"


def test_a_priori_bounds_without_a_margin(tmp_path):
    """(D) without an interior: Z(y) = [1 y; y 0] >= 0 forces y = 0 (d* = 0), and the optimal X of
    (P) (min X11 s.t. X12 = -1/2) is not attained. A certificate X without a margin cannot be
    checked the usual way; the a-priori bound |y| <= 0 that Z(y) >= 0 implies (its 2 x 2 minor)
    gives a rigorous upper bound anyway (-boundprior, on by default). The d side of max-cut: a y
    pushed outside the feasible set, rescued by diag(X) = 1 (tr X <= n)."""
    f = tmp_path / "nointerior.dat-s"
    f.write_text("1\n1\n2\n1.0\n0 1 1 1 -1.0\n1 1 1 2 -1.0\n")
    X = [np.array([[1e-6, -0.5], [-0.5, 250000.0]])]          # singular: no margin at all
    c = brisk.certify(str(f), "p", X=X)
    assert c["certified"] and 0.0 <= c["bound"] <= 1e-6 * (1 + 1e-9)
    c0 = brisk.certify(str(f), "p", X=X, prior=False)          # the margin check alone fails
    assert not c0["certified"] and c0["bound"] is not None and not np.isfinite(c0["bound"])
    Xbad = [np.array([[1e-6, -0.5], [-0.5, 240000.0]])]       # not even positive semidefinite: a valid, weaker bound
    cb = brisk.certify(str(f), "p", X=Xbad)
    assert cb["certified"] and cb["bound"] >= 0.0
    # max-cut: y + 1e-4 makes Z indefinite; the bound stays below the optimum
    data = maxcut_sdpa(30, seed=3)
    g = tmp_path / "mc.dat-s"
    brisk.write_sdpa(g, **data)
    r = brisk.solve_file(str(g), {"acc": "high"}, verbose=False)
    cd = brisk.certify(str(g), "d", y=r.y + 1e-4)
    assert cd["certified"] and cd["bound"] <= r.pobj + 1e-7 * (1 + abs(r.pobj))


# ---- convex QPs (brisk.solve_qp; 22 October 2026) ----------------------------------------------------------------------
def _hs21():
    # min 0.01 x1^2 + x2^2 - 100  s.t.  10 x1 - x2 >= 10,  2 <= x1 <= 50,  -50 <= x2 <= 50;  optimum -99.96 at (2, 0)
    return dict(P=np.diag([0.02, 2.0]), q=[0.0, 0.0], A=[[10.0, -1.0]], l=[10.0], u=None, lb=[2.0, -50.0], ub=[50.0, 50.0], c0=-100.0)


def test_qp_hs21():
    r = brisk.solve_qp(**_hs21(), verbose=False)
    assert r.status == 0 and r.status_str == "OPTIMAL"
    assert abs(r.obj - (-99.96)) < 1e-7
    assert np.allclose(r.x, [2.0, 0.0], atol=1e-6)
    assert np.all(r.errors <= 1e-8)


def test_qp_multipliers_stationarity():
    rng = np.random.default_rng(3)
    n, m = 30, 20
    M = rng.standard_normal((n, n))
    P = M @ M.T + 0.1 * np.eye(n)
    q = rng.standard_normal(n)
    A = rng.standard_normal((m, n))
    l = -rng.random(m); u = rng.random(m)
    r = brisk.solve_qp(P, q, A, l, u, lb=-np.ones(n), ub=np.ones(n), verbose=False)
    assert r.status == 0
    res = P @ r.x + q - A.T @ r.y - r.z
    assert np.max(np.abs(res)) <= 1e-6 * (1 + np.max(np.abs(q)))
    assert np.all(A @ r.x >= l - 1e-7) and np.all(A @ r.x <= u + 1e-7)


def test_qp_triangle_and_lp():
    import scipy.sparse as sp
    d = _hs21()
    full = brisk.solve_qp(**d, verbose=False)
    d2 = dict(d); d2["P"] = sp.triu(sp.csc_matrix(d["P"]))          # one triangle is accepted
    assert abs(brisk.solve_qp(**d2, verbose=False).obj - full.obj) < 1e-9
    lp = brisk.solve_qp(None, [1.0, 1.0], [[1.0, 1.0]], [1.0], None, [0.0, 0.0], None, verbose=False)   # an LP
    assert lp.status == 0 and abs(lp.obj - 1.0) < 1e-7


def test_qp_infeasible():
    r = brisk.solve_qp(np.eye(2), [0.0, 0.0], [[1.0, 1.0]], [3.0], None, [0.0, 0.0], [1.0, 1.0], verbose=False)
    assert r.status == 1, r.status_str


def test_qp_not_convex():
    # (24 October 2026) min x1 x2 over a box: a product without square terms, refused before any method (status -1, not
    # solved); until then the interior-point method reported OPTIMAL at 0 against the minimum -1
    r = brisk.solve_qp([[0.0, 1.0], [1.0, 0.0]], [0.0, 0.0], [[1.0, 1.0]], None, [1.5], [-1.0, -1.0], [1.0, 1.0], verbose=False)
    assert r.status == -1 and r.status_str == "NOT SOLVED", (r.status, r.status_str)


def test_qp_active_set_and_file(tmp_path):
    d = _hs21()
    r = brisk.solve_qp(**d, options=["-qpas"], verbose=False)
    assert r.status == 0 and abs(r.obj - (-99.96)) < 1e-7
    f = tmp_path / "hs21.qps"
    f.write_text(textwrap.dedent("""\
        NAME          HS21
        ROWS
         N  obj
         G  c1
        COLUMNS
            x1        c1          10.0
            x2        c1          -1.0
        RHS
            rhs       obj         100.0
            rhs       c1          10.0
        BOUNDS
         LO bnd       x1          2.0
         UP bnd       x1          50.0
         LO bnd       x2          -50.0
         UP bnd       x2          50.0
        QUADOBJ
            x1        x1          0.02
            x2        x2          2.0
        ENDATA
        """))
    rf = brisk.solve_file(str(f), verbose=False)
    assert isinstance(rf, brisk.QpResult) and rf.status == 0 and abs(rf.obj - (-99.96)) < 1e-7


def test_cvxpy_qp_solver():
    cp = pytest.importorskip("cvxpy", minversion="1.9")
    rng = np.random.default_rng(1)
    n, m = 30, 15
    M = rng.standard_normal((40, n)); b0 = rng.standard_normal(40)
    A = rng.standard_normal((m, n)); c = A @ (0.1 * rng.standard_normal(n)); F = rng.standard_normal((10, n))
    x = cp.Variable(n, bounds=[-1, 1])
    cons = [A @ x == c, F @ x <= 0.1, cp.sum(x) >= 0.5]
    prob = cp.Problem(cp.Minimize(cp.sum_squares(M @ x - b0) + 0.3 * cp.sum(x) + 7), cons)
    vals, duals = [], []
    for kw in ({}, {"active_set": True}):
        vals.append(prob.solve(solver=brisk.BRISK_QP(), **kw)); duals.append(np.concatenate([cons[1].dual_value, [cons[2].dual_value]]))
        assert prob.status == "optimal"
    ref = prob.solve(solver="CLARABEL")
    rd = np.concatenate([cons[1].dual_value, [cons[2].dual_value]])
    for v, d in zip(vals, duals):
        assert abs(v - ref) <= 1e-6 * (1 + abs(ref)) and np.max(np.abs(d - rd)) <= 1e-4 * (1 + np.max(np.abs(rd)))


def test_cvxpy_qp_infeasible_unbounded():
    cp = pytest.importorskip("cvxpy", minversion="1.9")
    y = cp.Variable(2)
    p = cp.Problem(cp.Minimize(cp.sum_squares(y)), [y >= 1, cp.sum(y) <= 1]); p.solve(solver=brisk.BRISK_QP())
    assert p.status == "infeasible"
    z = cp.Variable(2)
    p = cp.Problem(cp.Minimize(z[0] - z[1]), [z >= 0]); p.solve(solver=brisk.BRISK_QP())
    assert p.status == "unbounded"


def test_qp_model_warm_branch_and_bound():
    rng = np.random.default_rng(2)
    n = 10
    M = rng.standard_normal((n, n)); P = M @ M.T + np.eye(n); q = rng.standard_normal(n) * 5
    lb0, ub0 = np.zeros(n), np.full(n, 5.0)
    keep = lb0.copy()
    res = {}
    for aset in (True, False):
        mdl = brisk.QpModel(P, q, np.ones((1, n)), [10.0], [10.0], lb0, ub0, active_set=aset)
        best = [np.inf]; its = [0]

        def bb(lb, ub):
            for j in range(n):
                mdl.set_var_bounds(j, lb[j], ub[j])
            r = mdl.solve(); its[0] += r.iterations
            if r.status != 0 or r.obj >= best[0] - 1e-9:
                return
            f = np.abs(r.x - np.round(r.x)); j = int(np.argmax(f))
            if f[j] < 1e-6:
                best[0] = r.obj; return
            u2 = ub.copy(); u2[j] = np.floor(r.x[j]); bb(lb, u2)
            l2 = lb.copy(); l2[j] = np.ceil(r.x[j]); bb(l2, ub)
        bb(lb0.copy(), ub0.copy())
        res[aset] = (best[0], its[0]); mdl.close()
    assert abs(res[True][0] - res[False][0]) <= 1e-6 * (1 + abs(res[False][0]))
    assert np.array_equal(lb0, keep)                     # the caller's arrays untouched
    m2 = brisk.QpModel(P, q, np.ones((1, n)), [10.0], [10.0], lb0, ub0)
    r1 = m2.solve(); m2.set_cost(q + 1.0); r2 = m2.solve()
    assert r1.status == 0 and r2.status == 0 and abs(r2.obj - brisk.solve_qp(P, q + 1.0, np.ones((1, n)), [10.0], [10.0], lb0, ub0, verbose=False).obj) <= 1e-7 * (1 + abs(r2.obj))

    # a method named in the options is kept: no automatic choice appended after it (as Julia's and MATLAB's models)
    mk = lambda **kw: brisk.QpModel(P, q, np.ones((1, n)), [10.0], [10.0], lb0, ub0, **kw).solve()
    ri, ra, ro = mk(active_set=False), mk(active_set=True), mk(options={"qpipm": True})
    assert not np.array_equal(ri.x, ra.x) and np.array_equal(ro.x, ri.x) and ro.iterations == ri.iterations


def test_qp_model_receding_horizon_update():
    # a linear MPC QP in the sparse form (the dynamics as equality rows, the equality rows eliminated inside the model):
    # re-solves over moving initial states, by update (whole vectors) and by the per-row setters, against cold solves
    import scipy.sparse as sp
    rng = np.random.default_rng(5)
    nx, nu, N = 3, 1, 12
    Ad = np.eye(nx) + 0.1 * rng.standard_normal((nx, nx)); Bd = rng.standard_normal((nx, nu))
    nX, n = (N + 1) * nx, (N + 1) * nx + N * nu
    E = sp.lil_matrix((nX, n))
    for i in range(nx): E[i, i] = 1.0
    for s in range(N):
        for i in range(nx):
            E[(s + 1) * nx + i, (s + 1) * nx + i] = 1.0
            for j in range(nx): E[(s + 1) * nx + i, s * nx + j] = -Ad[i, j]
            for j in range(nu): E[(s + 1) * nx + i, nX + s * nu + j] = -Bd[i, j]
    A = sp.csc_matrix(E); P = sp.diags(np.r_[np.ones(nX), 0.1 * np.ones(N * nu)]).tocsc()
    lb = np.r_[-5 * np.ones(nX), -1 * np.ones(N * nu)]; ub = -lb; q = np.zeros(n)
    x0 = rng.standard_normal(nx); l = np.zeros(nX); l[:nx] = x0
    m1 = brisk.QpModel(P, q, A, l, l.copy(), lb, ub); m2 = brisk.QpModel(P, q, A, l, l.copy(), lb, ub)
    for step in range(6):
        x0 = 0.8 * x0 + 0.3 * rng.standard_normal(nx); l = np.zeros(nX); l[:nx] = x0; qq = 0.01 * rng.standard_normal(n)
        m1.update(q=qq, l=l, u=l)
        m2.set_cost(qq)
        for i in range(nx): m2.set_row_bounds(i, x0[i], x0[i])
        r1, r2 = m1.solve(), m2.solve()
        c = brisk.solve_qp(P, qq, A, l, l, lb, ub, verbose=False)
        assert r1.status == 0 and r2.status == 0 and c.status == 0
        assert abs(r1.obj - c.obj) <= 1e-7 * (1 + abs(c.obj)) and abs(r2.obj - c.obj) <= 1e-7 * (1 + abs(c.obj))
        assert np.max(np.abs(A @ r1.x - l)) <= 1e-7
    with pytest.raises(ValueError):
        m1.update(l=np.zeros(nX + 1))
    m1.close(); m2.close()


def test_socp_model_warm_branch_and_bound():
    # the nearest integer point to p in the plane, min t, (t, x - p) in a second-order cone, x integer: branch and bound
    # on the SOCP model, each node warm from the last optimal point, against enumeration; then the cutoff
    import scipy.sparse as sp
    p = np.array([0.3, 0.6])
    A = sp.csc_matrix(np.array([[-1.0, 0, 0, 1.0, 0], [0, -1.0, 0, 0, 1.0]]))
    b = -p; c = np.array([0, 0, 1.0, 0, 0]); K = {"f": 2, "q": [3]}
    mdl = brisk.SocpModel(A, b, c, K)
    r0 = mdl.solve()
    assert r0.status == 0 and abs(r0.pobj) <= 1e-6
    best = [np.inf, None]; nodes = [0]

    def bb(lo, hi):
        for j in range(2):
            mdl.set_var_bounds(j, lo[j], hi[j])
        r = mdl.solve(); nodes[0] += 1
        if r.status != 0 or r.pobj >= best[0] - 1e-9:
            return
        x = r.x[:2]; f = np.abs(x - np.round(x)); j = int(np.argmax(f))
        if f[j] < 1e-6:
            best[0], best[1] = r.pobj, np.round(x); return
        pt = mdl.save_point()                  # each child from its parent's point
        h2 = hi.copy(); h2[j] = np.floor(x[j]); bb(lo, h2)
        mdl.restore_point(pt)
        l2 = lo.copy(); l2[j] = np.ceil(x[j]); bb(l2, hi)
    bb(np.full(2, -np.inf), np.full(2, np.inf))
    assert abs(best[0] - 0.5) <= 1e-6 and np.array_equal(best[1], [0.0, 1.0]), (best, nodes)
    # the cutoff: with x1 >= 1 the node's value 0.7 exceeds 0.5, the solve stops (status 9)
    mdl.set_var_bounds(0, lo=1.0, hi=np.inf); mdl.set_var_bounds(1, lo=-np.inf, hi=np.inf); mdl.set_cutoff(0.5)
    assert mdl.solve().status == 9
    mdl.set_cutoff(np.inf)
    r = mdl.solve()
    assert r.status == 0 and abs(r.pobj - 0.7) <= 1e-6
    with pytest.raises(ValueError):
        brisk.SocpModel(A, b, c, {"f": 2, "l": 1, "q": [3]})
    mdl.close()


def test_socp_model_audit_checks():
    """(31 October 2026) the owner's SOCP benchmark audit: a point of another model refused; a rejected bound update leaves
    the bounds as they were; cone sizes must be integers; NaN data refused at the solver's entry"""
    import scipy.sparse as sp
    # min t  s.t.  t >= |x|, x1 + x2 = 1   (x free; t, x as a cone of 3)
    A = sp.csc_matrix(np.array([[0.0, 1.0, 1.0]])); b = np.array([1.0]); c = np.array([1.0, 0.0, 0.0])
    m1 = brisk.SocpModel(A, b, c, {"q": [3]})
    assert m1.solve().status == 0
    pt = m1.save_point()
    A2 = sp.csc_matrix(np.array([[0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0]])); b2 = np.array([1.0, 1.0]); c2 = np.array([1.0, 0, 0, 1.0, 0])
    m2 = brisk.SocpModel(A2, b2, c2, {"q": [3, 2]})
    with pytest.raises(ValueError):
        m2.restore_point(pt)                         # another model's point: refused
    m1.restore_point(pt)                             # its own: taken
    with pytest.raises(ValueError):
        m1.set_var_bounds(1, lo=2.0, hi=1.0)         # lo > hi
    with pytest.raises(IndexError):
        m1.set_var_bounds(-1, lo=0.0)
    m1.set_var_bounds(1, hi=0.3)                     # the lower side kept as it was (-inf), not the rejected 2.0
    r = m1.solve()
    assert r.status == 0 and r.x[1] <= 0.3 + 1e-7
    m1.close(); m2.close()
    with pytest.raises(ValueError):
        brisk.solve_sedumi(A, b, c, {"q": [3.9]})    # a fractional cone size
    with pytest.raises(ValueError):
        brisk.solve_sedumi(A, b, c, {"q": [-3]})
    with pytest.raises(RuntimeError, match="invalid problem data"):
        brisk.solve_sedumi(A, b, np.array([np.nan, 0.0, 0.0]), {"q": [3]})   # a NaN cost: an input error


# ---- (8 December 2026, ISSUES 978) what a result holds: points in x, y, z; certificates apart, checked on the data ----
def _farkas_viol(A, l, u, lb, ub, y, z):
    """the Farkas certificate's violation, normalized to a support value of 1 (inf when it is not positive): z = -A'y,
    y_i > 0 only at a finite l_i, < 0 only at a finite u_i, z likewise with lb and ub"""
    A = np.asarray(A, float)
    fin = lambda v, k: v is not None and np.isfinite(v[k])
    sup, v = 0.0, float(np.max(np.abs(-A.T @ y - z), initial=0.0))
    for k in range(len(y)):
        if y[k] > 0: (sup := sup + y[k] * l[k]) if fin(l, k) else (v := max(v, y[k]))
        if y[k] < 0: (sup := sup + y[k] * u[k]) if fin(u, k) else (v := max(v, -y[k]))
    for j in range(len(z)):
        if z[j] > 0: (sup := sup + z[j] * lb[j]) if fin(lb, j) else (v := max(v, z[j]))
        if z[j] < 0: (sup := sup + z[j] * ub[j]) if fin(ub, j) else (v := max(v, -z[j]))
    return v / sup if sup > 0 else np.inf


def test_result_kinds_lp():
    import scipy.sparse as sp
    inf = np.inf
    A = sp.csc_matrix([[1.0, 1], [1, 3], [1, -1]])
    kw = dict(A=A, l=[-inf, -inf, -1], u=[4.0, 6, 3], lb=[0.0, 0], ub=[3.0, inf], c0=10.0, verbose=False)
    for meth in ("2", "4", "5"):        # an optimal basic solution: the dual point and its dual objective
        r = brisk.solve_lp([-1.0, -2], options=["-threads", "1", "-lpmethod", meth], **kw)
        assert r.primal_kind == 1 and r.dual_kind == 1 and r.ray is None and r.farkas_y is None, meth
    # infeasible (no single row or bound shows it): x1 + 2 x2 >= 4, 2 x1 + x2 >= 4, x1 + x2 <= 2, x >= 0
    A2 = np.array([[1.0, 2], [2, 1], [1, 1]]); l2, u2, lb2 = [4.0, 4, -inf], [inf, inf, 2.0], [0.0, 0]
    nf = 0
    for meth in ("0", "1", "2", "5"):
        r = brisk.solve_lp([1.0, 1], A=sp.csc_matrix(A2), l=l2, u=u2, lb=lb2, options=["-threads", "1", "-lpmethod", meth], verbose=False)
        assert r.status == 1 and r.x is None and r.y is None and r.primal_kind == 0, meth
        if r.dual_kind == 2:
            nf += 1
            assert _farkas_viol(A2, l2, u2, lb2, None, r.farkas_y, r.farkas_z) <= 1e-6, meth
    assert nf >= 1
    # unbounded, with a shifted bound (the ray has no shift): min -x1 s.t. x1 - x2 <= 1, x1 >= 0, x2 >= 5
    for meth in ("0", "1", "2", "5"):
        r = brisk.solve_lp([-1.0, 0], A=sp.csc_matrix([[1.0, -1]]), u=[1.0], lb=[0.0, 5.0], options=["-threads", "1", "-lpmethod", meth],
                           verbose=False)
        d = r.ray
        assert r.status == 2 and r.primal_kind == 2 and r.x is None and r.dual_kind == 0, meth
        assert -d[0] < 0 and d[0] - d[1] <= 1e-9 * abs(d[0]) and min(d) >= -1e-9 * abs(d[0]), meth


def test_result_kinds_qp():
    import scipy.sparse as sp
    H = sp.csc_matrix(np.diag([2.0, 0.0]))
    # infeasible: min x1^2 s.t. x1 + x2 >= 3, 0 <= x <= 1, through the general route (verbose) and the lean one
    for verbose in (False, True):
        for opt in (["-qpipm"], ["-qpas"]):
            r = brisk.solve_qp(sp.csc_matrix(np.diag([2.0, 1e-3])), [0.0, 0], sp.csc_matrix([[1.0, 1]]), [3.0], None, [0.0, 0], [1.0, 1],
                               options=opt, verbose=verbose)
            assert r.status == 1 and r.x is None and r.y is None and r.primal_kind == 0, (verbose, opt)
            if r.dual_kind == 2:
                assert _farkas_viol([[1.0, 1]], [3.0], None, [0.0, 0], [1.0, 1], r.farkas_y, r.farkas_z) <= 1e-6
            if opt == ["-qpipm"]:
                assert r.dual_kind == 2, verbose
    # unbounded: min x1^2 - x2, x2 >= 0: the ray (0, 1)
    for verbose in (False, True):
        r = brisk.solve_qp(H, [0.0, -1], sp.csc_matrix((0, 2)), None, None, [-np.inf, 0], None, options=["-qpipm"], verbose=verbose)
        assert r.status == 2 and r.x is None and r.primal_kind == 2 and r.ray[1] > 0 and abs(r.ray[0]) <= 1e-6 * r.ray[1], verbose
    # optimal: the point and the dual point
    r = brisk.solve_qp(H + sp.eye(2), [1.0, 1], sp.csc_matrix([[1.0, 1]]), [1.0], None, verbose=False)
    assert r.status == 0 and r.primal_kind == 1 and r.dual_kind == 1 and r.x is not None and r.ray is None


def test_result_kinds_socp_and_sdp():
    import scipy.sparse as sp
    inf = np.inf
    # the general SOCP form: infeasible (x0 >= 2 against x0 <= 1), the Farkas certificate on the rows and bounds
    A = sp.csc_matrix([[1.0, 0, 0]])
    r = brisk.solve_socp([0.0, 1, 0], A=A, l=[2.0], lb=[0, -inf, -inf], ub=[1.0, inf, inf], q=[[1, 2]], verbose=False)
    assert r.status == 1 and r.dual_kind == 2 and r.y is None and np.isnan(r.dobj)
    assert _farkas_viol(A.toarray(), [2.0], None, [0, -inf, -inf], [1.0, inf, inf], r.farkas_y, r.farkas_z) <= 1e-6
    # optimal: dobj measured from the dual point, equal to pobj
    r = brisk.solve_socp([1.0, 0, 0], A=sp.csc_matrix([[0.0, 1, 1]]), l=[1.0], u=[inf], q=[[0, 1, 2]], c0=2.0, verbose=False)
    assert r.status == 0 and r.dual_kind == 1 and abs(r.dobj - r.pobj) <= 1e-7 * (1 + abs(r.pobj))
    # an SDP: X >= 0 of order 2 with <I, X> = -1: infeasible, farkas_Z = -y I
    r = brisk.solve_sdpa([2], [-1.0], [1, 1], [1, 1], [1, 2], [1, 2], [1.0, 1.0], verbose=False)
    assert r.status == 1 and r.dual_kind == 2 and r.Z is None and r.farkas_y[0] < 0
    assert np.allclose(r.farkas_Z[0], -r.farkas_y[0] * np.eye(2), atol=1e-9 * abs(r.farkas_y[0]))


def _mpc_sparse_qp(A, B, Q, R, N, x0, ul, uu, xl, xu, soft_w):
    """the MPC problem of test_mpc_model in all its variables (x_1..x_N, u_0..u_{N-1}, slacks), for solve_qp"""
    nx, nu = B.shape
    nX, nU = N * nx, N * nu
    ns = 2 * N * nx if soft_w else 0
    n = nX + nU + ns
    P = np.zeros((n, n)); q = np.zeros(n)
    for k in range(N):
        P[k * nx:(k + 1) * nx, k * nx:(k + 1) * nx] = Q
        P[nX + k * nu:nX + (k + 1) * nu, nX + k * nu:nX + (k + 1) * nu] = R
    rows, lo, hi = [], [], []
    for k in range(N):                    # x_{k+1} - A x_k - B u_k = 0 (A x0 at k = 0)
        for i in range(nx):
            a = np.zeros(n); a[k * nx + i] = 1
            if k > 0:
                a[(k - 1) * nx:k * nx] -= A[i]
            a[nX + k * nu:nX + (k + 1) * nu] -= B[i]
            rhs = A[i] @ x0 if k == 0 else 0.0
            rows.append(a); lo.append(rhs); hi.append(rhs)
    lb = np.full(n, -np.inf); ub = np.full(n, np.inf)
    lb[nX:nX + nU] = np.tile(ul, N); ub[nX:nX + nU] = np.tile(uu, N)
    s = nX + nU
    for k in range(N):
        for i in range(nx):
            if soft_w:                    # lo <= x + s_l - s_u <= hi
                a = np.zeros(n); a[k * nx + i] = 1; a[s] = 1; a[s + 1] = -1
                q[s] = q[s + 1] = soft_w; lb[s] = lb[s + 1] = 0
                rows.append(a); lo.append(xl[i]); hi.append(xu[i]); s += 2
            else:
                lb[k * nx + i] = xl[i]; ub[k * nx + i] = xu[i]
    obj0 = 0.5 * x0 @ Q @ x0
    return P, q, np.array(rows), np.array(lo), np.array(hi), lb, ub, obj0


@pytest.mark.parametrize("active_set", [True, False])
def test_mpc_model(active_set):
    """brisk.MpcModel against solve_qp on the same problem in all its variables: a chain of two masses, 12 stages, hard
    input bounds and soft position bounds, a receding horizon of 8 steps"""
    dt = 0.2
    A = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [-2 * dt, dt, 1, 0], [dt, -2 * dt, 0, 1]])
    B = np.array([[0, 0], [0, 0], [dt, 0], [-dt, dt]])
    nx, nu, N = 4, 2, 12
    Q, R = np.diag([1.0, 1.0, 0.1, 0.1]), 0.1 * np.eye(2)
    ul, uu = -0.5 * np.ones(nu), 0.5 * np.ones(nu)
    xl, xu = np.array([-0.8, -0.8, -np.inf, -np.inf]), np.array([0.8, 0.8, np.inf, np.inf])
    mdl = brisk.MpcModel(N, nx, nu, active_set=active_set, options={"tol": 1e-10})
    for f, v in (("A", A), ("B", B), ("Q", Q), ("R", R), ("ul", ul), ("uu", uu), ("xl", xl), ("xu", xu)):
        mdl.set(f, v)
    w = np.zeros(nx + nu); w[:nx] = 100.0
    mdl.set("zl", w); mdl.set("zu", w)
    x = np.array([0.7, -0.6, 0.3, 0.0])
    for step in range(8):
        u0 = mdl.solve(x)
        assert mdl.info["status"] == 0
        P, q, Aq, lo, hi, lb, ub, obj0 = _mpc_sparse_qp(A, B, Q, R, N, x, ul, uu, xl, xu, 100.0)
        r = brisk.solve_qp(P, q, Aq, lo, hi, lb, ub, options={"tol": 1e-10}, verbose=False)
        assert r.status == 0
        assert abs(mdl.info["obj"] - (r.obj + obj0)) <= 1e-6 * (1 + abs(r.obj))
        assert np.allclose(u0, r.x[N * nx:N * nx + nu], atol=1e-5)
        assert np.allclose(mdl.get("x", 1), r.x[:nx], atol=1e-5)
        assert np.allclose(mdl.get("x", 0), x)
        # the multipliers (the general QP's convention): stationarity in each stage's inputs, R u_k + B'pi_k - lam_u = 0,
        # the stacked forms equal to the stages' values in order, a multiplier's sign by the side it is at
        lam, pi, us = mdl.get("lam"), mdl.get("pi"), mdl.get("u")
        assert lam.size == (N + 1) * nx + N * nu and pi.size == N * nx and us.size == N * nu
        for k in range(N):
            lk, pk, uk = mdl.get("lam", k), mdl.get("pi", k), mdl.get("u", k)
            assert np.array_equal(lk, lam[k * (nx + nu):(k + 1) * (nx + nu)]) and np.array_equal(pk, pi[k * nx:(k + 1) * nx])
            assert np.allclose(R @ uk + B.T @ pk - lk[nx:], 0, atol=1e-6)
            assert np.all(lk[nx:][uk >= uu - 1e-6] <= 1e-8) and np.all(lk[nx:][uk <= ul + 1e-6] >= -1e-8)
        x = A @ x + B @ u0 + 0.05 * np.array([0.0, 0.0, 1.0, -1.0]) * (-1) ** step
    # a time limit too short for one iteration: the point reached, status 6 (the time limit), whatever the method
    mt = brisk.MpcModel(N, nx, nu, active_set=active_set, options={"timelimit": 1e-12})
    for f, v in (("A", A), ("B", B), ("Q", Q), ("R", R), ("ul", ul), ("uu", uu), ("xl", xl), ("xu", xu)):
        mt.set(f, v)
    mt.solve(np.array([0.7, -0.6, 0.3, 0.0]))
    assert mt.info["status"] in (0, 6) and (active_set or mt.info["status"] == 6)
    mt.close()
    with pytest.raises(ValueError):
        mdl.set("A", np.eye(3))
    with pytest.raises(KeyError):
        mdl.set("Y", np.eye(4))
    with pytest.raises(IndexError):
        mdl.set("A", A, k=N)
    mdl.close()


def test_mpc_model_layouts_checked():
    """(10 December 2026) MpcModel.set and set_stages refuse a value of the right number of entries in another layout (a
    transposed matrix, a 2-D array with one column per stage, a list entry of another shape): such values were taken
    silently in the wrong order. The accepted forms give the same model."""
    N, nx, nu = 5, 4, 2
    m = brisk.MpcModel(N, nx, nu, ng=1)
    B = np.arange(8.0).reshape(4, 2)
    for f in (lambda: m.set("B", B.T), lambda: m.set("q", np.ones((2, 2))), lambda: m.set_stages("q", np.zeros((nx, N + 1))),
              lambda: m.set_stages("r", np.zeros((nu, N))), lambda: m.set_stages("B", [B.T] * N),
              lambda: m.set_stages("q", [np.ones((2, 2))] * (N + 1)), lambda: m.set_stages("q", [np.ones(nx)] * N)):
        with pytest.raises(ValueError):
            f()
    m.set("A", np.eye(nx)); m.set("B", B); m.set("Q", np.eye(nx)); m.set("R", np.eye(nu)); m.set("C", np.ones(nx))
    m.set("ul", -np.ones(nu)); m.set("uu", np.ones(nu))
    q = np.arange((N + 1) * nx, dtype=float).reshape(N + 1, nx) / 10      # one row per stage
    x0 = np.array([0.3, -0.2, 0.1, 0.0])
    sols = []
    for v in (q, q.ravel(), [q[k] for k in range(N + 1)], np.asfortranarray(q)):
        m.set_stages("q", v); sols.append(m.solve(x0))
    for k in range(N + 1):
        m.set("q", q[k], k=k)
    sols.append(m.solve(x0))
    assert all(np.array_equal(s, sols[0]) for s in sols)
    m.close()


def test_mpc_example_program():
    """(10 December 2026) examples/mpc/mpc_example.py (the website's MPC example) runs and tracks its references"""
    import os, subprocess, sys
    ex = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "mpc", "mpc_example.py")
    if not os.path.exists(ex):
        pytest.skip("examples/mpc not in this tree")
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, ex], capture_output=True, text=True, env=env, timeout=300).stdout.strip().split("\n")
    assert out[-1].startswith("moving reference: largest position error") and float(out[-1].split()[-1]) < 1e-3
    assert "after 120 steps p = (-0.4000, 0.1001)" in out[-3]
