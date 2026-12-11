# BRISK from Python and CVXPY

The `brisk` Python package runs the BRISK SDP solver from Python. It has two layers:

- **low level**: SDPA files or the numbers of an SDPA problem (`brisk.solve_file`,
  `brisk.solve_sdpa`), with numpy arrays in and out;
- **CVXPY**: a conic solver, `prob.solve(solver=brisk.BRISK())`, for models with linear,
  second-order cone and semidefinite constraints.

The solver is BRISK's compiled C library, `libbrisk`, the same code as the `./brisk` command
line. Python calls it through `ctypes` (the standard library's foreign-function interface): the
problem data are handed over as pointers to numpy arrays and the whole solve runs in C. The calls
repeated in a loop (a QP model's and an MPC model's update and solve, a small QP solved at once)
go through a small compiled module, `brisk/_fast.abi3.so`, which passes the arguments in a
fraction of the time `ctypes` takes. `pip install` builds `libbrisk` and this module
with BRISK's Makefile and puts both inside the package. The module needs only the C compiler
that builds `libbrisk`, not Python's development headers: it uses Python's stable interface, so
one file serves every Python from 3.9 on. Where it cannot be loaded (the free-threaded Python
builds, which do not load such modules), the package calls the library through `ctypes`, with
the same results; `BRISK_PYFAST=0` does the same on purpose.

## Contents

1. [Installation on Linux](#installation-on-linux)
2. [Installation on macOS](#installation-on-macos)
3. [A first example](#a-first-example)
4. [CVXPY](#cvxpy)
5. [Convex quadratic programs](#convex-quadratic-programs)
6. [Low level: SDPA data](#low-level-sdpa-data)
7. [Interrupting a solve](#interrupting-a-solve)
8. [Reference](#reference)
9. [Troubleshooting](#troubleshooting)

## Installation on Linux

**1. Compiler, make, BLAS/LAPACK.** BRISK needs a C compiler with OpenMP (gcc), `make`, and
BLAS/LAPACK with their development links. OpenBLAS is recommended: the reference BLAS works,
but it is several times slower (theta3: 2.1 s against 0.4 s).

| distribution | command |
|---|---|
| Debian, Ubuntu | `sudo apt install build-essential liblapack-dev libopenblas-dev python3-venv` |
| Fedora, RHEL | `sudo dnf install gcc make openblas-devel` (then build with `BRISK_MAKEFLAGS="BLASLIB=-lopenblas"`) |
| Arch | `sudo pacman -S base-devel openblas` (then build with `BRISK_MAKEFLAGS="BLASLIB=-lopenblas"`) |
| no root access | nothing: build against SciPy's bundled OpenBLAS with `BRISK_MAKEFLAGS="BLAS=scipy"` (step 3) |

On Debian and Ubuntu, `libopenblas-dev` registers OpenBLAS as the system `libblas`/`liblapack`, so
the default `-llapack -lblas` links OpenBLAS.

**2. Python.** Python 3.9 or later, numpy and scipy; CVXPY 1.9 or later for the CVXPY
interface. A virtual environment keeps things separate:

```sh
unzip brisk-1.5.3.zip        # or: tar xzf brisk-1.5.3.tar.gz
cd brisk-1.5.3
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
```

**3. Install.** From the BRISK source directory:

```sh
pip install "./python[cvxpy]"         # the package, libbrisk, and CVXPY
```

`pip` runs `make libbrisk` in the source directory; that takes about a minute. Extra `make`
arguments go through `BRISK_MAKEFLAGS`, for example:

```sh
BRISK_MAKEFLAGS="BLASLIB=-lopenblas" pip install "./python[cvxpy]"   # Fedora
pip install numpy scipy setuptools                                   # no system BLAS: SciPy's
BRISK_MAKEFLAGS="BLAS=scipy" pip install --no-build-isolation "./python[cvxpy]"
BRISK_MAKEFLAGS="-j4" pip install "./python[cvxpy]"                  # parallel build
```

`BLAS=scipy` links the OpenBLAS of the SciPy installed in the environment. The build must see
that SciPy, which pip's isolated build environment hides, hence `--no-build-isolation`. If you
later upgrade or remove SciPy, reinstall `brisk`. A build whose BLAS cannot be linked fails at
link time (`-Wl,--no-undefined`), not at import.

**4. Check.**

```sh
python -c "import brisk; print(brisk.version(), brisk.library_path())"
python python/examples/quickstart.py
pip install "./python[test]" && python -m pytest python/tests     # 85 tests, about 10 s
```

## Installation on macOS

**1. Compiler.** Apple's command-line tools provide clang and make:

```sh
xcode-select --install
```

Nothing else is needed. BLAS and LAPACK come from Apple's Accelerate framework, and threads
from BRISK's own OpenMP runtime (`omp/`), since Apple's clang ships no OpenMP library. No
Homebrew packages are required.

**2. Python.** Python 3.9 or later: from python.org, Homebrew (`brew install python`) or conda.

```sh
unzip brisk-1.5.3.zip        # or: tar xzf brisk-1.5.3.tar.gz
cd brisk-1.5.3
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
```

**3. Install and check.**

```sh
pip install "./python[cvxpy]"         # builds libbrisk.dylib (Accelerate, bundled OpenMP)
python -c "import brisk; print(brisk.version(), brisk.library_path())"
python python/examples/quickstart.py
pip install "./python[test]" && python -m pytest python/tests
```

The build is for the machine's own processor (`-mcpu=native` on Apple silicon, `-march=native`
on Intel).

Status: the macOS build of `libbrisk` has not yet been run on a Mac. If the
build fails, run `make omptest` in the source directory and report its output. A link error
naming a `__kmpc_*` symbol means the bundled OpenMP runtime lacks an entry point that Apple's
clang uses.

## A first example

`python/examples/quickstart.py`, the max-cut relaxation of a random graph:

```python
import cvxpy as cp
import numpy as np
import brisk

rng = np.random.default_rng(0)
n = 20
W = np.triu(rng.random((n, n)) < 0.3, 1).astype(float)
W = W + W.T                                     # adjacency matrix
L = np.diag(W.sum(1)) - W                       # Laplacian

X = cp.Variable((n, n), symmetric=True)
prob = cp.Problem(cp.Maximize(cp.trace(L @ X) / 4), [X >> 0, cp.diag(X) == 1])
prob.solve(solver=brisk.BRISK(), threads=2)     # any ./brisk option as a keyword

print(prob.status, prob.value)                  # optimal 38.822515...
print(prob.solver_stats.extra_stats["dimacs"])  # DIMACS errors, all below 1e-9
print(prob.constraints[1].dual_value[:5])       # duals of diag(X) == 1
```

The other examples:

- `examples/sos_univariate.py`: a sum-of-squares lower bound on the minimum of
  x⁴ − 3x² + x (exact: −3.5139050).
- `examples/sdpa_lowlevel.py`: an SDPA problem given as numbers and as a file, without CVXPY.

## CVXPY

```python
prob.solve(solver=brisk.BRISK(), log=True, acc="high", timelimit=600, threads=4)
```

Pass an instance of `brisk.BRISK` as the solver; CVXPY 1.9 or later is required.

**Constraints.** Supported: equalities, inequalities, second-order cones (including everything
CVXPY reduces to them: norms, quadratic objectives and constraints) and semidefinite constraints
(`X >> 0`, `PSD=True` variables). Not supported: exponential and power cones; integer variables.

**Options.** Every keyword that is not one of the interface's own options below is passed to
BRISK as a command-line option: `acc="high"` becomes `-acc high`, `threads=4` becomes
`-threads 4`, `chordal=0` turns the chordal decomposition off, `sym="none"` the symmetry
reduction. A flag takes `True` (or 1): `nohsd=True`. An underscore stands for a dash. Every
option is listed and explained in [OPTIONS.md](../OPTIONS.md); `./brisk` with no arguments
prints the same list. The interface's own:

| option | default | meaning |
|---|---|---|
| `form` | `"auto"` | how the model is handed to BRISK: `"image"`, `"kernel"` or `"auto"` (below) |
| `soc` | `"auto"` | second-order cones as `"arrow"` blocks, as a `"tree"` of 2×2 blocks, or `"auto"` (arrow in the image form, tree in the kernel form) |
| `soc_arrow_max` | none | with `soc="arrow"`: cones larger than this use the tree |
| `log` | `False` | `True`: BRISK's log, without CVXPY's own messages (CVXPY's `verbose=True` prints both) |
| `options` | none | raw command-line strings, e.g. `options=["-acc", "high"]` |
| `write_sdpa` | none | a file name: write the SDPA problem handed to BRISK, for `./brisk` or other solvers |
| `bound` | none | `"primal"` or `"sos"` (a feasible point of the model, e.g. the SOS Gram matrices: a guaranteed bound on the value), `"dual"` (a feasible dual), `"both"` (both sides in one solve). Always checked rigorously; the solution stays the solve's own. The bound, on CVXPY's minimisation form min c'x + offset, is in `extra_stats["bound"]` (`value`, `kind` upper/lower, `valid`, `certified`, `rigorous`; with `"both"`: `extra_stats["bounds"]["upper"]` and `["lower"]`); for a Maximize model CVXPY minimises −f, so the sign and kind flip |
| `inaccurate_tol` | `1e-4` | after an iteration or time limit, an interrupt or numerical difficulties: `OPTIMAL_INACCURATE` when the largest DIMACS error is at most this, else `USER_LIMIT` / `SOLVER_ERROR` |

**Forms.** CVXPY gives the solver `min c'x  s.t.  b − A x ∈ K`. The interface writes this as an
SDPA problem in one of two ways, as the Julia package does:

- **image form**: CVXPY's variables become the SDPA variables, and each cone becomes a block of
  the matrix `Σ xᵢ Fᵢ − F₀ ⪰ 0`. Equalities become pairs of inequalities, which BRISK's
  presolve eliminates. This is the natural form of moment relaxations (free moments in LMIs).
- **kernel form**: the cones become BRISK's matrix variable `X`, with one equality per entry.
  A cone entry that is exactly one variable (a `PSD=True` or symmetric matrix variable in
  `X >> 0`, or `x >= 0`) *is* that entry of `X`, and needs no equality. This is the natural form of
  SOS programs and SDPs over matrix variables.

`form="auto"` takes the form that leaves BRISK fewer rows after its presolve, using the same rule
as the Julia package and BRISK's own dual form. The form used is reported in
`prob.solver_stats.extra_stats["form"]`.

**Results.**

- `prob.value`, `x.value` and `constraint.dual_value` follow CVXPY's conventions. The dual of a
  PSD constraint is the dual matrix.
- `prob.solver_stats.extra_stats` holds BRISK's status string, the DIMACS errors, the exit code,
  the form, the block sizes, and whether the solve was interrupted.

**Statuses.**

| BRISK | CVXPY |
|---|---|
| OPTIMAL | `OPTIMAL` |
| REDUCED ACCURACY | `OPTIMAL_INACCURATE` |
| infeasible | `INFEASIBLE`, with a Farkas certificate in the duals (`A'z = 0`, `b'z = −1`, `z ∈ K*`) |
| unbounded | `UNBOUNDED` |
| iteration or time limit, interrupt, numerical difficulties | `OPTIMAL_INACCURATE` if the DIMACS errors are at most `inaccurate_tol`, else `USER_LIMIT` or `SOLVER_ERROR` |

BRISK's statuses refer to its own (P) and (D). The interface translates them, since in the image
form BRISK's (P) is CVXPY's dual problem.

## Linear programs

```python
import numpy as np, scipy.sparse as sp, brisk
# min c'x + c0  s.t.  l <= A x <= u,  lb <= x <= ub   (None or +-inf: no bound; a variable without lb is free)
A = sp.csc_matrix([[1.0, 1], [1, 3], [1, -1]])
r = brisk.solve_lp([-1.0, -2], A=A, l=[-np.inf, -np.inf, -1], u=[4.0, 6, 3], lb=[0.0, 0], ub=[3.0, np.inf])
print(r.status_str, r.obj, r.x)      # OPTIMAL -5.0 [3. 1.]
```

`solve_lp` solves the LP as an MPS file of the same LP would be solved (by default an optimal basic solution: the dual simplex method and the interior-point method followed by a crossover to an optimal basic solution, the first to finish giving it; `options=["-crossover", "0"]`: the interior-point method's
solution without a crossover, optimal but not necessarily basic; `options=["-lpmethod", "2"]` and the other LP options of the command line) and returns an `LpResult`: status,
status_str, obj, x (None when no point is returned), y (the rows' multipliers: >= 0 at l, <= 0 at u) and z = c - A'y (>= 0 at
lb, <= 0 at ub), iterations, time. y and z come from the simplex methods and the crossover always (the default), from the interior-point
method without a crossover (`-crossover 0`, `-lpmethod 1`) when its duals, carried through the presolves, pass the measure of optimality (signs, and a duality gap within 1e-6;
otherwise None: `options=["-lpmethod", "4"]` gives them).

## Convex quadratic programs

```python
import numpy as np, brisk
# min 1/2 x'Px + q'x + c0  s.t.  l <= A x <= u,  lb <= x <= ub
r = brisk.solve_qp(P=np.diag([0.02, 2.0]), q=[0, 0], A=[[10.0, -1.0]], l=[10.0], u=None,
                   lb=[2.0, -50.0], ub=[50.0, 50.0], c0=-100.0, verbose=False)
print(r.status_str, r.obj, r.x)      # OPTIMAL -99.96 [2. 0.]
```

`P` is symmetric (both triangles) or one triangle of it (upper or lower), dense or scipy sparse, or `None` for an LP;
`A` is dense or scipy sparse; an absent bound is `None` or ±inf, and an equality row has `l = u`. The result
(`brisk.QpResult`): `status` (0 optimal, 1 primal infeasible, 2 dual infeasible, 3 the iteration limit, 4 numerical
difficulties, 5 reduced accuracy, 6 the time limit), `status_str`, `obj`, `x`, `y` (the rows' multipliers), `z` (the
bounds' multipliers), with `P x + q - A'y - z = 0`, `errors` (primal, dual and gap errors on the problem as given),
`iterations`. By default the solver chooses its method: a strictly convex QP with `P` diagonal and only equality rows (at
most 128) is tried first by Newton's method on its dual, kept when it meets the tolerance; otherwise the dual active-set
method of Goldfarb and Idnani first for a QP
that is small (its dense work, about 2n³ + 2n(nnz(A) + n + m) flops, at most 4·10⁶: up to about a hundred variables, such
as the QPs of model predictive control) or whose set-up costs less than the interior-point method's estimated work (its
budget); `P` may be positive definite or semidefinite. The interior-point method solves the QP when the budget runs out or
the active-set method does not end optimal (the log's Summary then lists both solves);
`options=["-qpas"]` asks for the active-set method, `options=["-qpipm"]` for the interior-point method. `brisk.solve_file("problem.qps")` reads a QPS file (also with quadratic
constraints, QCMATRIX: a convex QCQP) and returns a `QpResult`.

From CVXPY, a problem with a quadratic objective and linear constraints goes to the QP method, with
`prob.solve(solver=brisk.BRISK())` (a quadratic objective with second-order or semidefinite cones goes to the cones, as
CVXPY writes it) or with the QP class, which also takes the method's choice:

```python
prob.solve(solver=brisk.BRISK_QP())                    # the solver's choice of method
prob.solve(solver=brisk.BRISK_QP(), active_set=True)   # the dual active-set method
prob.solve(solver=brisk.BRISK_QP(), active_set=False)  # the interior-point method
```

(other options as keywords: `tol`, `maxit`, `timelimit`, `threads`; the duals in CVXPY's convention).

For a receding horizon (model predictive control) or branch and bound on a mixed-integer QP, `brisk.QpModel` keeps the
problem and re-solves it after changes of bounds, row bounds or the cost. BRISK chooses the model's method: the dual
active-set method, each solve from the previous active set, when the QP is small or when eliminating its equality rows
leaves a problem that a stream of solves pays for (an MPC QP written with its states); the interior-point method
otherwise, which keeps its setup between solves and starts from the last solution. `active_set=True` or `False` asks for
one of the two:

```python
mdl = brisk.QpModel(P, q, A, l, u, lb, ub)
r = mdl.solve()                         # cold
mdl.set_var_bounds(j, lo=2.0)           # a branch: x_j >= 2
r = mdl.solve()                         # from the parent's active set
mdl.set_var_bounds(j, lo=lb[j])         # back
mdl.set_row_bounds(i, lo, hi); mdl.set_cost(q2); mdl.close()
```

A depth-first branch and bound on a 12-variable integer QP (117 nodes): 282 iterations warm against 723 interior-point
iterations cold. `brisk.BRISK()`
solves the same problem through its conic form, CVXPY having turned the objective into a second-order cone.

A QP written in the form of a linear MPC problem (the initial state's variables fixed by equality rows of one entry, the
dynamics as equality rows, the cost and the inequality rows stage by stage, in any order of the variables and rows) is
recognized at the model's first solve and solved through `brisk.MpcModel` (below), with its methods and warm starts; the
result is returned on the QP as given. This holds under the model's own choice of method and with `active_set=False`
(then by the stage-wise interior-point method); a solve that does not reach the tolerance that way is solved by the
general method. `options={"qpmpc": 0}` turns the recognition off.

For branch and bound on a mixed-integer SOCP, `brisk.SocpModel` keeps an SOCP in SeDuMi format (min c'x, A x = b,
x in K; K as `solve_sedumi`'s, without semidefinite blocks) and re-solves it after bound changes on any column, each solve
after an optimal one warm-started from it; a cutoff stops a node that cannot beat the incumbent (status 9):

```python
mdl = brisk.SocpModel(A, b, c, {"f": 2, "q": [3]})
r = mdl.solve()                         # cold
mdl.set_var_bounds(j, lo=1.0)           # a branch: x_j >= 1 (a row of its own with a slack)
mdl.set_cutoff(incumbent)               # stop once the node's lower bound exceeds the incumbent
r = mdl.solve()                         # warm, from the last optimal point
mdl.set_var_bounds(j, lo=-np.inf)       # back
```

`pt = mdl.save_point()` at a node and `mdl.restore_point(pt)` before each child start the children from their parent's
point rather than from the last solve's. A depth-first branch and bound on CBLIB's 123 mixed-integer SOCPs (300 nodes
each): the warm node solves take 0.666 of the cold iterations, with the same values.

### MPC problems given by their stages: `brisk.MpcModel`

`brisk.MpcModel` holds a linear model predictive control problem given stage by stage and solves it again for each new
initial state x_0: stages k = 0, ..., N-1 with states x_k and inputs u_k, and the end stage N with states only:

```
minimize    sum_{k<N} 1/2 [x_k; u_k]'[Q_k S_k'; S_k R_k][x_k; u_k] + q_k'x_k + r_k'u_k  +  1/2 x_N'Q_N x_N + q_N'x_N
            + the soft constraints' costs
subject to  x_{k+1} = A_k x_k + B_k u_k + b_k  (k < N),   x_0 given,
            xl_k <= x_k <= xu_k  (k = 1..N),   ul_k <= u_k <= uu_k  (k < N),   gl_k <= C_k x_k + D_k u_k <= gu_k  (k = 0..N, no D_N)
```

The numbers of states, inputs and rows, nx_k, nu_k and ng_k, may change from stage to stage: A_k is nx_{k+1} x nx_k,
B_k nx_{k+1} x nu_k, S_k nu_k x nx_k, C_k ng_k x nx_k, D_k ng_k x nu_k; the matrices are dense. The bounds of x_0 are
not used, x_0 being given. Any side of a bound or a row can be soft, lo - s_l <= a'z <= hi + s_u with slacks s_l, s_u >= 0
that cost zl s_l + zu s_u + 1/2 (Zl s_l^2 + Zu s_u^2): a stage's weights `zl`, `zu`, `Zl`, `Zu` are vectors over its
constraints in the order the bounds of x_k, the bounds of u_k, the rows (nx_k + nu_k + ng_k entries), and a finite side is
soft when its linear or quadratic weight is positive. With linear weights above the multipliers of the problem with hard
constraints, the solution is that problem's whenever it is feasible.

`brisk.MpcModel(N, nx, nu, ng=None, active_set=None, options=None, verbose=False)` creates the model: `nx` has N + 1
entries (or is one number for every stage), `nu` N entries (or one number), `ng` N + 1 entries, one number or `None` (no
rows). Every matrix and vector starts at zero, every bound infinite, every constraint hard. The data are set by field:

- `mdl.set(field, value, k=None)`, with `field` one of `A`, `B`, `b`, `Q`, `S`, `R`, `q`, `r`, `xl`, `xu`, `ul`, `uu`,
  `C`, `D`, `gl`, `gu`, `zl`, `zu`, `Zl`, `Zu`: at stage `k`, or with `k=None` the same value at every stage that has
  the field (stages 0 to N-1 for `A`, `B`, `b`, `S`, `R`, `r`, `ul`, `uu`, `D`; 0 to N for the others), which then
  have the same size; the end stage, which has no inputs, takes the entries of the states and the rows from the soft
  weights given for the others. A 1 x 1 matrix may be a number, a matrix of one row or column a vector.
- `mdl.set_stages(field, values)`: a different value at every stage that has the field, in one call (a reference
  trajectory, bounds that vary along the horizon, a time-varying model): a list with one value per stage, a 2-D array
  with one row per stage (a vector field), or one vector of the stages' values in stage order (a matrix by columns). For example
  `mdl.set_stages("q", [-Q @ xr for xr in xref])` sets q_k = -Q x_ref,k at the N + 1 stages. A value whose shape does not fit
  (a transposed matrix, a 2-D array with one column per stage, a list entry of another shape) is refused with an error:
  such a value has the right number of entries, and would otherwise be read in the wrong order. A complete example (two
  carts, soft limits on the states, a set point and a moving reference): `examples/mpc/mpc_example.py`; the same program
  in MATLAB/Octave, Julia and C is next to it.

`u0 = mdl.solve(x0)` solves the problem from `x0` and returns u_0, the input to apply now. `mdl.info` holds `status` (0
optimal), `status_str`, `iterations`, `obj` (the objective of the problem above, the terms in x_0 included), `errors`,
`time` and `method`, the method that solved the step; `status` is 0 optimal, 1 primal infeasible, 2 dual infeasible, 3
the iteration limit, 4 numerical difficulties, 5 solved to reduced accuracy, 6 the time limit (`-timelimit`, seconds a
step), whatever the method. A step that cannot be set up (`x0` not finite) raises an error; a step without a solution (an
infeasible one: hard constraints that no input meets) gives its status in `mdl.info`. After a solve, `mdl.get(field, k)`
returns stage k's `"u"` (its inputs, k < N), `"x"` (its states, k = 0..N, the predicted trajectory), `"sl"` or `"su"`
(its slacks, over its constraints in the order of the weights; 0 where hard), `"lam"` (the multipliers of its
constraints, over the same entries: positive at a lower side, negative at an upper one) or `"pi"` (the multipliers of
the dynamics from stage k to k + 1, k < N); `mdl.get(field)` returns every stage's, stacked in stage order. Any field can
be changed between two solves: the vectors (`b`, `q`, `r`, the bounds, `zl`, `zu`) at little cost; a new matrix is
condensed again (the stage-wise method takes it as it is); `Zl`, `Zu`, or a side that becomes finite, infinite, soft or
hard prepares the problem again.

Two methods solve it, each warm-started from the previous step: the active-set method on the condensed problem (the
states eliminated once, the dense QP in the inputs and slacks solved by the dual active-set method, each step from the
previous step's active set) and the stage-wise interior-point method (the problem in all its variables, its Newton
systems solved stage by stage by the Riccati recursion, each step from the previous solution, as it is or shifted by one
stage). By default (`active_set=None`) BRISK chooses between them from an estimate of their work on the problem's
dimensions, and revises the choice from the work and iterations of the warm solves: it moves to the other method when
that one's step costs clearly less, and to the stage-wise method when the matrices change before every solve. The choice
follows counted work and iterations, not the clock, so the same data give the same results. `active_set=True` asks for
the active-set method on the condensed problem (the option `-mpcas`), `active_set=False` for the stage-wise
interior-point method (`-mpcipm`); `options` takes `-tol` (default 1e-8) and `-maxit`.

```python
import numpy as np, brisk
dt, N = 0.1, 20                                   # a double integrator: x = (position, velocity), u = acceleration
A = np.array([[1.0, dt], [0.0, 1.0]]); B = np.array([[0.5 * dt**2], [dt]])
mdl = brisk.MpcModel(N, 2, 1)                     # N stages, 2 states and 1 input at every stage
mdl.set("A", A); mdl.set("B", B)                  # every stage
mdl.set("Q", np.diag([1.0, 0.1])); mdl.set("R", 0.01)
mdl.set("Q", np.diag([10.0, 1.0]), k=N)           # the terminal cost
mdl.set("ul", -1.0); mdl.set("uu", 1.0)           # |u_k| <= 1, hard
mdl.set("xl", [-np.inf, -0.8]); mdl.set("xu", [np.inf, 0.8])   # |velocity| <= 0.8, soft:
mdl.set("zl", [0.0, 100.0, 0.0]); mdl.set("zu", [0.0, 100.0, 0.0])   # (x bounds, u bound)
x = np.array([3.0, 0.0])
for step in range(60):                            # the closed loop
    u0 = mdl.solve(x)                             # the input to apply now
    x = A @ x + B @ u0
print(mdl.info["status_str"], mdl.info["method"], np.round(x, 4))
# OPTIMAL active-set (condensed) [-0.0007  0.0021]
xN = mdl.get("x", N)                              # the last step's predicted end state
mdl.close()
```

`python/examples/mpc_quickstart.py` is this example with its comments.

## Low level: SDPA data

```python
import brisk
r = brisk.solve_file("theta3.dat-s", {"acc": "high"})           # as ./brisk theta3.dat-s -acc high
r = brisk.solve_sdpa(blocksizes, c, mat, blk, i, j, v, options=["-threads", "2"], verbose=False)
brisk.write_sdpa("problem.dat-s", blocksizes, c, mat, blk, i, j, v)
```

The problem is the numbers of an SDPA sparse file:

    min c'x   s.t.   x₁F₁ + … + x_mF_m − F₀ ⪰ 0.

- `blocksizes` lists the block sizes; LP (diagonal) blocks are negative.
- The entries are `(mat[q], blk[q], i[q], j[q], v[q])`, 1-based as in the file: matrix
  (0 = F₀), block, row, column, value. An entry with `i > j` is swapped; only the upper
  triangle is needed.
- Nothing is copied: numpy arrays of any integer and float types are accepted.

`examples/sdpa_lowlevel.py` shows a complete call. The result, a `brisk.Result`:

| field | contents |
|---|---|
| `status`, `status_str` | 0 `OPTIMAL`, 1 `PRIMAL INFEASIBLE`, 2 `DUAL INFEASIBLE`, 3 iteration limit, 4 numerical difficulties, 5 reduced accuracy, 6 time limit (`INTERRUPTED` after an interrupt) |
| `x`, `y` | the SDPA variable x, and BRISK's y = −x |
| `X`, `Z` | lists of numpy arrays per block (n×n, or a vector for an LP block): X is the SDPA dual matrix, Z = F(x) |
| `pobj`, `dobj` | BRISK's ⟨C, X⟩ and b'y (the SDPA value c'x is −dobj) |
| `dimacs` | the six DIMACS errors on the data as given (with `prec`: in the working precision) |
| `iterations`, `time`, `exit_code`, `blocksizes`, `interrupted` | |
| `bound` | with the option `bound` (`-bound p\|d\|pd`): the first side asked for: `side`, `kind` (upper/lower bound on BRISK's (P) value), `value`, `resid`, `lammin`, `valid` (2 with the margin, 1 PSD, 0 not), `certified`, `rigorous` |
| `bounds` | each side asked for (`"p"`, `"d"`): `kind`, `have`, `value`, `resid`, `lammin`, `valid`, `certified`, `rigorous` (a bound only when certified), `src`, and the certificate: `X` (blocks; `x` for a problem in SeDuMi form) for p, `y` for d |
| `n_resolves`, `t_resolves`, `cause` | re-solves run and their time; the likely cause when the tolerance is missed |

Conventions are those of the command line (`brisk.h`): BRISK solves (P) min ⟨C, X⟩ s.t.
⟨Aᵢ, X⟩ = bᵢ, X ⪰ 0 and (D) max b'y s.t. C − Σ yᵢAᵢ = Z ⪰ 0, with C = −F₀, Aᵢ = Fᵢ and b = c.

Options are those of the command line ([OPTIONS.md](../OPTIONS.md)), given as a dict
(`{"acc": "high", "tol": 1e-9, "chordal": 0}`; `True` or 1 gives a bare flag, `None`/`False`
drops the option; an underscore stands for a dash), a list of strings, or one string. Bad
options raise `RuntimeError`. `verbose=True` sends the solver's output through `sys.stdout`,
so it shows in Jupyter. The log ends with how to get more accuracy and a guaranteed bound,
written as entries of `options` for the function that was called (`"prec": "dd"`,
`"bound": "d"`) or as keywords of `prob.solve` under CVXPY (`prec="dd"`, `bound="dual"`).
A bound is always checked rigorously; `Result.bounds` holds each side asked for (`"p"`, `"d"`,
or both with `"bound": "pd"`) with its certificate (`X` for p, `y` for d; `x` for a problem
in SeDuMi format), beside the solution, which stays the solve's own point. Under CVXPY,
`bound="both"` gives `extra_stats["bounds"]["upper"]` and `["lower"]`.

**Very large chordal problems.** When BRISK decomposes a large sparse block into cliques
(AC-OPF relaxations), the dense `X` and `Z` of that block are returned only if they fit in
memory: above 30% of the memory, `r.X` and `r.Z` are `None`, the point is verified on the
cliques, and the status and `r.dimacs` are as usual. `options={"returnx": 0}` never forms the
dense X (fastest), `"returnx": 1` always does. `r.y` is always returned.

**The low-rank augmented Lagrangian** (`options={"lralm": 1}`, experimental) works with factors R of X = R Rᵀ and
never forms X: `r.X` and `r.Z` are `None`; `r.y`, the objectives, the status and `r.dimacs` are returned.

## SeDuMi format, linear and second-order cone programs

```python
import numpy as np, scipy.sparse as sp, brisk
# min c'x  s.t.  A x = b,  x in K;   K: f free, l nonnegative, q second-order cones (x0 >= |x(1:)|),
# r rotated cones (2 x0 x1 >= |x(2:)|^2), s semidefinite blocks (d*d entries by columns), in this order
A = sp.csc_matrix([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
r = brisk.solve_sedumi(A, b=[2.0, 1.0], c=[1.0, 0.0, 0.0, 1.0], K={"l": 1, "q": [3]})
r.status, r.status_str, r.pobj, r.dobj, r.x, r.y, r.z, r.dimacs, r.iterations, r.time
r = brisk.solve_file("problem.mat")          # a MAT-file with A (or At), b, c, K
```

Without semidefinite blocks the problem is solved by BRISK's SOCP solver (a separate
interior-point code for linear and second-order cone programs); its options are `tol`, `acc`,
`maxit`, `timelimit`, `threads`. With semidefinite blocks, or with `socpsolver=0`, `prec`,
`bound`, `certify`, `fom`, `mfipm`, `lralm`, the semidefinite solver is used (second-order
cones as arrow blocks) with all its options. The result is a `brisk.ConeResult`: `x`, `y`,
`z = c - A'y` in the SeDuMi order, points only; for an infeasible problem the certificate is
`farkas_y` with `farkas_z = -A'y` (status 1, b'y = 1) or `ray` (status 2, c'x = −1), each checked
on the data as given, and `dual_kind` resp. `primal_kind` is 2 (0 when none was found). Every
result (`Result`, `ConeResult`, `QpResult`, `LpResult`) carries `primal_kind` (0 nothing, 1 a
point, 2 a ray) and `dual_kind` (0 nothing, 1 a dual point, 2 a Farkas certificate) with these
fields (`farkas_Z`, the blocks of -A'y, for `Result`); `dobj` is measured from the dual point,
NaN without one.

In CVXPY nothing changes: a model without PSD constraints (LP, QP, SOCP) goes to the cone
solver, `prob.solve(solver=brisk.BRISK(), socpsolver=0)` forces the semidefinite solver.

## Interrupting a solve

A call into C cannot be interrupted by Python. So a solve started from the main thread runs in
a worker thread, and the main thread waits for it:

- **Ctrl-C** (or `brisk.interrupt()` from any thread) stops the solver as if its time limit had
  been reached. You get the current iterate with `status_str == "INTERRUPTED"`, and CVXPY gets
  `USER_LIMIT` or `OPTIMAL_INACCURATE`. The solver checks at every iteration.
- **A second Ctrl-C** abandons the solve and raises `KeyboardInterrupt`. The solver finishes its
  current step in the background, and the next solve waits for it. The symmetry search and the
  presolve do not check for interrupts, so on very large problems the first Ctrl-C can take a
  while.
- `brisk.set_interruptible(False)` runs solves in the calling thread instead; Ctrl-C then waits
  until the solve ends. Solves started from other threads always run in their own thread.
- A small QP (`solve_qp`, `QpModel`: fewer than 20,000 entries, rows and variables together) is
  solved in the calling thread: it finishes within milliseconds, and handing it to the worker
  thread would cost about as much as the solve.

The library is not reentrant, so solves are serialized by a lock. Solves started from several
threads run one after the other.

## Reference

| function | |
|---|---|
| `brisk.BRISK()` | the CVXPY solver |
| `brisk.BRISK_QP()` | the CVXPY solver for QPs (a quadratic objective, linear constraints) |
| `brisk.QpModel(P, q, A, l, u, lb, ub)` | a QP re-solved after `set_var_bounds`, `set_row_bounds`, `set_cost` (`solve()`, `close()`) |
| `brisk.MpcModel(N, nx, nu, ng=None)` | an MPC problem given by its stages (`set(field, value, k)`, `set_stages(field, values)`, `solve(x0)`, `get(field, k)`, `close()`) |
| `brisk.SocpModel(A, b, c, K)` | an SOCP re-solved warm after `set_var_bounds`, `set_cost`, `set_cutoff` (`solve()`, `save_point()`, `restore_point(p)`, `close()`) |
| `brisk.solve_file(path, options=None, verbose=True)` | solve an SDPA file, a SeDuMi MAT-file (`ConeResult`) or a QPS file (`QpResult`) |
| `brisk.solve_lp(c, A, l, u, lb, ub, c0=0.0, options=None, verbose=True)` | solve an LP in general form (above) |
| `brisk.solve_qp(P, q, A, l, u, lb, ub, c0=0.0, options=None, verbose=True)` | solve a convex QP (above) |
| `brisk.solve_sdpa(blocksizes, c, mat, blk, i, j, v, options=None, verbose=True)` | solve SDPA data |
| `brisk.write_sdpa(path, blocksizes, c, mat, blk, i, j, v)` | write an SDPA file |
| `brisk.hp_solution(convert=None)` | all the digits of the last high-precision solve (see below) |
| `brisk.interrupt()` | stop the running solve |
| `brisk.set_interruptible(flag)` | run main-thread solves in a worker thread (default `True`) |
| `brisk.version()`, `brisk.library_path()`, `brisk.load_library(path)` | the loaded library |
| `brisk.options_to_argv(options)` | the command-line strings for an options dict or list |
| `brisk.cvxpy_solver.cone_program_to_sdpa(A, b, c, dims, form, soc)` | CVXPY's conic data as SDPA data (for inspection) |

**Where the library is found.** The first match wins:

1. `$BRISK_LIBRARY`;
2. the copy inside the installed package;
3. the source tree (`python/brisk/../../libbrisk.so`).

On Linux it is opened with `RTLD_DEEPBIND`, so that its BLAS/LAPACK calls go to the library it
was linked with, not to one that numpy or another host library has already loaded. This was
tested with a host library exporting `dgemm_`/`dpotrf_`: with `RTLD_DEEPBIND` the solve is correct;
without it the host's `dpotrf_` is called. macOS's two-level namespaces make this automatic.

**Development install.** `make libbrisk` in the source directory, then
`pip install -e "./python[test]"`; the editable package uses `../libbrisk.so`. `make pytest` runs
the tests.

**Build variables.**

| variable | effect |
|---|---|
| `BRISK_MAKEFLAGS` | extra `make` arguments (`BLAS=scipy`, `BLASLIB=...`, `OMP=0`, `-j4`) |
| `BRISK_NO_BUILD=1` | do not run `make`: use an existing `libbrisk` in the source directory |
| `MAKE` | the make program |

The library is built for the build machine's processor (`-march=native`). For a wheel meant for
other machines, set `BRISK_MAKEFLAGS="ARCHFLAG=-march=x86-64-v2"`.

## High precision

The option `prec` solves in double-double (`"dd"`, about 32 digits), quad-double (`"qd"`,
about 64) or a variable precision (a number of digits):

```python
r = brisk.solve_file("theta1.dat-s", {"prec": 100})        # or prob.solve(solver=brisk.BRISK(), prec="qd")
h = brisk.hp_solution()                                    # all the digits, as decimal.Decimal
h["digits"], h["pobj"], h["dobj"], h["y"], h["X"][0], h["Z"][0]
h = brisk.hp_solution(mpmath.mpf)                          # or any type built from a string
```

`r` holds the solution rounded to doubles and the errors measured in the working precision.
With `solve_file` the numbers of the file are read exactly as written; data passed as
arrays (`solve_sdpa`, CVXPY) are doubles and are taken exactly as given. See OPTIONS.md
(`prec`, `hptol`, `hpext`) for the tolerance, the extension levels and the status PRECISION LIMIT.

Rigorous bounds in high precision: with `bound` the certificate is built and checked in the
precision of `prec`.

```python
r = brisk.solve_file("theta1.dat-s", {"prec": "dd", "bound": "d"})
r.bound["certified"], r.bound["rigorous"]                  # the bound rounded outward to a double
h = brisk.hp_solution()
h["bound"]                                                 # the rigorous lower bound, all digits
yc = h["bounds"]["d"]["y"]                                 # its certificate (h["y"] is the solution)
c = brisk.certify("theta1.dat-s", "d", y=yc, prec="dd")    # checks a certificate again
```

## Troubleshooting

- **`libbrisk not found`**: install with `pip install ./python` from the source directory, run
  `make libbrisk` for an editable install, or set `BRISK_LIBRARY` to the library's path.
- **`cannot find -llapack` / `-lblas`**: the development packages are missing (step 1).
  Alternatively, build with `BRISK_MAKEFLAGS="BLASLIB=-lopenblas"` or `"BLAS=scipy"`.
- **The solver is slow**: check which BLAS the library uses (`ldd $(python -c "import brisk;
  print(brisk.library_path())")` on Linux). Reference BLAS is several times slower than OpenBLAS.
  Set `threads=` explicitly.
- **`SolverError: ... bad options`**: a keyword is not a BRISK option; `./brisk` lists them.
- **CVXPY says `Solution may be inaccurate`**: BRISK stopped at reduced accuracy or at a limit.
  The DIMACS errors in `prob.solver_stats.extra_stats["dimacs"]` show how far off it is. Try
  `acc="high"` or a longer `timelimit`.
