# BRISK 1.7.2: the solver in detail

BRISK solves block-diagonal semidefinite programs with LP blocks:

```
(P)  min <C,X>  s.t. <A_i,X> = b_i,  X in K        (D)  max b'y  s.t.  sum y_i A_i + Z = C,  Z in K
```

It reads SDPA sparse files (`.dat-s`), so SDPLIB and Mittelmann's instances run unchanged.
It can also be called from Python/CVXPY, Julia/JuMP and MATLAB/Octave. All interfaces run the
same C code (about 57,000 lines on BLAS/LAPACK).

**Installation: see [INSTALL.md](INSTALL.md).** In short: `make && ./brisk examples/theta1.dat-s`.

## Linear and second-order cone programs, the SeDuMi format

`./brisk problem.mat` reads a problem in SeDuMi format (a MAT-file with `A` or `At`, `b`, `c`
and `K`): min c'x, A x = b, x in K, with K.f (free), K.l (nonnegative), K.q (second-order
cones), K.r (rotated second-order cones) and K.s (semidefinite blocks). The same data are
taken by `brisk.solve_sedumi` (Python), `Brisk.solve_sedumi` (Julia), `brisk_sedumi`
(MATLAB/Octave) and `brisk_solve_sedumi` (C). A problem without semidefinite blocks is solved
by a separate SOCP solver for linear and second-order cone programs; with semidefinite blocks
(or with `-socpsolver 0`, `-prec`, `-bound`, `-certify`) the semidefinite solver takes the
second-order cones as arrow blocks. CVXPY and JuMP models with second-order cone constraints
are routed the same way.

## Linear programs (MPS) and CBF files

`./brisk problem.mps` reads a linear program in MPS format (free or fixed), presolves it and
solves it to an optimal basic solution: the dual simplex method and an interior-point method for linear
programs (upper bounds kept as bounds, normal equations) followed by a crossover to an optimal basic solution run
at the same time, and the first to finish gives the result (when the memory left does not hold both methods at
once, the dual simplex method runs first and briefly, then the interior-point method alone). `-crossover 0` returns the interior-point method's
solution without a crossover (optimal, not necessarily basic), with the dual simplex method beside it on one thread
(on a problem with many more rows than columns and four threads or more (five elsewhere than on Linux), two dual
simplex methods, one on the problem and one on its dual); `-lpmethod 1`: the interior-point method alone, without a
crossover unless `-crossover 1`; infeasible and unbounded problems are handed to the SOCP solver, which returns the
certificate. `-x file` writes x of the problem as read.
`-lpmethod 2` and `3` (the dual and the primal simplex method), `4` (the interior-point method
followed by a crossover) and `5` (chosen automatically between 2 and 4) return an optimal basic
solution. `./brisk problem.cbf` (or `.cbf.gz`) reads the conic benchmark format of CBLIB for
linear and second-order cone problems; integer variables are relaxed.

## Quadratic programs (QPS) and convex QCQPs

`./brisk problem.qps` reads a convex quadratic program in the QPS format (an MPS file with a
QUADOBJ, QMATRIX or QSECTION section): min ½ x'Hx + c'x subject to linear rows with ranges and
bounds on x. A strictly convex QP with a diagonal quadratic term and only equality rows (at most
128) is tried first by Newton's method on its dual, kept when it meets the tolerance. Otherwise a QP
is solved first by the dual active-set method of Goldfarb and Idnani when it is
small (as the QPs of model predictive control often are) or when its set-up costs less than the
interior-point method's estimated work, and by an interior-point method for QPs otherwise, or when
that work runs out or the active-set method does not end optimal (`-qpas` and `-qpipm` choose the
method). Infeasible and unbounded QPs are reported
with a certificate, and a QP that is not convex is refused. A QPS file with QCMATRIX sections
(convex quadratic constraints) is solved by the SOCP solver, each quadratic constraint a
second-order cone, and its point is polished to the QCQP's own optimality conditions. The same
solvers are called by `brisk.solve_qp` and `brisk.solve_file` (Python), `brisk.BRISK_QP()`
(CVXPY) and `brisk_solve_qp` (C). For branch and bound, `brisk.QpModel` and `brisk_qp_create` keep a
QP and re-solve it after changes of its bounds and costs from the previous active set, and
`brisk.SocpModel` and `brisk_socp_create` do the same for an SOCP, warm-started from the previous
point. The QP solver is also called from Julia (`Brisk.solve_qp`, `Brisk.QpModel`, JuMP) and MATLAB/Octave (`brisk_qp`, `BriskQpModel`).

For model predictive control, the MPC model holds a linear MPC problem given by its stages (for k < N the stage cost
½ [x;u]'[Q S'; S R][x;u] + q'x + r'u, the dynamics x_{k+1} = A_k x_k + B_k u_k + b_k, bounds on x_k and u_k, rows
gl ≤ C_k x_k + D_k u_k ≤ gu; a terminal cost and bounds at stage N; soft constraints with linear and quadratic slack
weights; numbers of states, inputs and rows that may change from stage to stage) and solves it for each new initial state,
returning the first input and, on request, the predicted trajectories and the multipliers. Two methods solve it, each
warm-started from the previous step: the active-set method on the condensed problem (the states eliminated) and the
stage-wise interior-point method, whose Newton systems are solved by the Riccati recursion; by default BRISK chooses
between them and revises the choice from the work of the warm solves (`-mpcas`, `-mpcipm`: that method). It is
`brisk.MpcModel` (Python), `Brisk.MpcModel` (Julia), `BriskMpcModel` (MATLAB/Octave) and the C functions
`brisk_mpc_create`, `brisk_mpc_set`, `brisk_mpc_size`, `brisk_mpc_solve`, `brisk_mpc_get` and `brisk_mpc_destroy`
(below). A QP model (`brisk.QpModel`, `brisk_qp_create`, ...) whose QP has the form of a linear MPC problem (the initial
state fixed by equality rows of one entry, the dynamics as equality rows, the cost and the inequality rows stage by
stage) recognizes it at its first solve and solves it through the MPC model, under its own choice of method and under
`-qpipm`; `-qpmpc 0` turns this off.

## Interfaces

- **Command line:** `./brisk problem.dat-s [options]` (or `problem.mat`, SeDuMi format; `.mps`, `.cbf`, `.qps`). `./brisk` alone lists every option.
- **Python / CVXPY** ([python/README.md](python/README.md)): `pip install "./python[cvxpy]"`.
  Then `prob.solve(solver=brisk.BRISK())` in CVXPY (`brisk.BRISK_QP()` for QPs), or
  `brisk.solve_file` / `brisk.solve_sdpa` on SDPA data and `brisk.solve_qp` on a QP.
- **Julia / JuMP** ([julia/Brisk/README.md](julia/Brisk/README.md)): `Model(Brisk.Optimizer)`,
  a MathOptInterface optimizer, plus direct calls on SDPA files or data.
- **MATLAB / Octave** ([matlab/README.md](matlab/README.md)): a MEX interface taking SeDuMi
  data (`brisk_sedumi(A, b, c, K)`) or SDPA data (`brisk_sdpa`).
- **C:** the shared library `libbrisk` (`make libbrisk`, interface in `capi.c`; the MPC model in `mpc.c`). The MPC
  model's functions, declared in the header `brisk_mpc.h` (`#include "brisk_mpc.h"`; each function documented there;
  a complete program: `examples/mpc/mpc_example.c`):

  ```c
  void *brisk_mpc_create(int N, const int *nx, const int *nu, const int *ng, int nopt, const char *const *opts);
  int   brisk_mpc_set(void *h, const char *field, int k, const double *v);
  int   brisk_mpc_size(void *h, const char *field, int k, int *rows, int *cols);
  int   brisk_mpc_solve(void *h, const double *x0, double *u0, double *info);
  int   brisk_mpc_get(void *h, const char *field, int k, double *v);
  void  brisk_mpc_destroy(void *h);
  ```

  `nx` has N + 1 entries, `nu` N, `ng` N + 1 (`NULL`: no rows); options `-tol`, `-maxit`, `-v`, `-mpcas`, `-mpcipm`.
  `brisk_mpc_set` takes a field (`A`, `B`, `b`, `Q`, `S`, `R`, `q`, `r`, `xl`, `xu`, `ul`, `uu`, `C`, `D`, `gl`, `gu`,
  `zl`, `zu`, `Zl`, `Zu`; matrices dense, by columns) at stage `k`, with `k = -1` one value for every stage that has
  the field and `k = -2` one value each, stacked in stage order; it returns 0, 1 for an unknown field or stage (or, with
  `k = -1`, a field whose size differs between the stages), 2 for an entry that is not a number. `brisk_mpc_solve` writes u_0 and `info[9]`: `info[0]` the status (0 optimal, 1 primal infeasible, 2 dual infeasible, 3 the iteration limit, 4 numerical difficulties, 5 solved to reduced accuracy, 6 the time limit, whatever the method),
  `info[1]` the iterations, `info[2]` the objective, `info[3..5]` the errors, `info[6]` the time, `info[7]` the method
  (1 the active-set method on the condensed problem, 5 the stage-wise interior-point method, 2 the general QP solver's
  interior-point method), `info[8]` 1 when the solve was interrupted; it returns 0 solved, 1 not, < 0 a failure. `brisk_mpc_get` gives, after a solve, stage `k`'s `u`, `x`, `sl`, `su` (the slacks), `lam` (the
  constraints' multipliers) or `pi` (the dynamics' multipliers), `k = -2` every stage's stacked; `brisk_mpc_size` gives
  a field's size at stage `k`.

## Running

```
./brisk problem.dat-s [-acc low|default|high] [-tol 1e-8] [-q|-v] [-timelimit s] [-threads k]
                      [-y y.txt] [-x X.txt] [-z Z.txt] ...
```

All options, and how to pass them from Python, Julia and MATLAB, are in [OPTIONS.md](OPTIONS.md).
For example, `-chordal 0` turns the chordal decomposition off, and `-sym none` the symmetry
reduction.

**Accuracy:**
- `-acc low|default|high` sets the tolerance to 1e-6 / 1e-8 / 1e-10. `-tol` sets it directly. Without either, a point
  of a semidefinite program within 1e-7 counts as optimal (no re-solve is started for it), and the SOCP solver stops at
  1e-7 when its last iterations need double-double arithmetic.
  For a second-order cone program, `-acc low` also stops at the limit of double precision and returns the best point
  at reduced accuracy. At the default and high accuracy the solve goes on: on the normal equations when every free
  variable could be substituted away (their matrix is then positive definite), otherwise in double-double arithmetic.
- The returned X, y and Z, the printed DIMACS errors and the status all refer to the problem
  as read. Presolve reductions are undone, and the errors are measured on the original data.
- The printed optimal value uses the SDPA/SDPLIB convention (max tr(F0 Y)), so it compares
  directly with SDPLIB's table. BRISK's "primal infeasible" refers to SDPA's dual.

**The summary at the end of the log (1.3):** every run closes with a block that says what
happened — the problem as read; every preprocessing step applied and what it changed (sign
and permutation symmetries, the *-algebra block diagonalisation, the dual form, free
variables eliminated, the trace bound, the moment-form conversion, the chordal
decomposition, the facial reduction); the engine and the method (interior-point with the
infeasible start or the self-dual embedding and its direction, matrix-free, first-order,
low-rank); every re-solve, method switch (e.g. the matrix-free attempt and the standard
method continuing from its iterate), double-double endgame, crossover and
bound; the time; the number of threads; the six DIMACS errors on the data as read; and the closing line "Solved to
DIMACS error e" (or "Primal/Dual infeasible" with whether the returned point is a
certificate). The `status:` line with the classification (OPTIMAL, SOLVED TO REDUCED
ACCURACY, ...) and the exit code are unchanged. `BRISK_NOSUMMARY=1` leaves the block out.
After a solve in standard precision the log ends with the ways to more accuracy:
`-acc high` (tolerance 1e-10, still in double precision arithmetic) and the high-precision
solver, `-prec dd` (about 31 digits), `-prec qd` (about 63) or `-prec <digits>`; after
`-acc high` only the latter, for a linear program `-tol`. It also says how to get a
guaranteed bound on the optimal value from a certified feasible point (`-bound d` or `p`,
and `-certify` for the rigorous check); a high-precision log ends with that part. The
options are written in the syntax of whoever called the solver: on the command line as
above, from Python as `"acc": "high"` in `brisk.solve_sdpa(..., options={...})`, from CVXPY
as `acc="high"`, from Julia as the keyword `acc = "high"`, from JuMP as
`set_attribute(model, "acc", "high")`, from MATLAB as `opts.acc = 'high'`, from C as the
option strings `"-acc", "high"`; what was already asked for is not advised again.

**Exit codes:**

| code | meaning |
|---|---|
| 0 | optimal |
| 10 | reduced accuracy (max error ≤ 1e-6); with `-prec`: PRECISION LIMIT, the tolerance was not reached |
| 11 / 12 | primal / dual infeasible |
| 13 | iteration limit |
| 14 | numerical difficulties |
| 15 | time limit |
| 1 / 2 | usage / input error |

**Threads:** `-threads k` or `OMP_NUM_THREADS` (default: all cores, within the container's CPU quota on Linux), an upper limit. Tiny
problems run on one thread, and on Linux the interior-point solve uses fewer threads while other
processes occupy the cores it may use, and more again when they are free (`-v` shows the
changes; `BRISK_NOBUSY=1` keeps the count exactly as asked). On macOS, with a machine where
other processes occupy cores, use fewer threads or `OMP_WAIT_POLICY=passive`. The BLAS runs on
one thread under BRISK's own (OpenBLAS; Accelerate too: BRISK asks it for one thread on macOS 15
and later, and sets `VECLIB_MAXIMUM_THREADS=1` in its process on earlier versions unless the
variable is set; `BRISK_BLASMT=1` keeps the BLAS threads).

**Ctrl-C** stops the solve and returns the current point. Pressing it twice aborts.

## What is chosen automatically

Every automatic choice below can be overridden from the command line.

- **Method.** A Mehrotra predictor-corrector path-following method in two variants: the
  homogeneous self-dual embedding and the infeasible-start method.
  - The embedding runs first when its extra dense work is small next to the Schur
    factorization (12·Σn³ ≤ m³/3) or next to factorization and assembly together (at most
    half of their estimated work, `-hsdfirstasm`), when the problem is tiny, when there are
    many split free pairs, or in the chordal moment form.
  - The infeasible start runs first only on large dense blocks with a cheap Schur complement
    (max-cut and graph-partitioning type problems).
  - Each method is the other's fallback, and a first run that ends above 1e-7 (1e-5 for
    the embedding) is followed by the other one, and so is a result that misses 1e-6 on the
    original data. After an embedding whose primal iterate ended at least 10 times its start's
    size, the second run is the embedding again with its start at that size (`-hsdx0` sets it).
  - `-hsd` / `-nohsd` force one method.
  - The solve stops once the best iterate meets the tolerance, with a factor two to spare, in
    the DIMACS errors the status is set from, and an iteration does not improve on it.
- **Direction.** HKM or NT: NT where its extra dense work is cheap next to the Schur
  factorization, HKM otherwise (`-dir`). In the embedding: NT on moment relaxations as given
  (the largest block a moment matrix, localizing blocks, no LP part or free variables), with the
  centred start 0.3 I, I (`-hsddir`, `-init 3`), and on the chordal moment form.
- **Large blocks with a sparse dual matrix.** With HKM, an SDP block of order ≥ 200 whose Z
  keeps a sparse pattern (max-cut, box-QP, structural design) gets Z⁻¹, its products and the
  dual step length from a sparse Cholesky factor of Z with at most 0.1 n² nonzeros; X stays
  dense (`-zsparse`, `-zsparsefill`). One large block uses all cores (a task-graph Cholesky,
  threaded products and solves) with the same bits for any thread count.
- **Schur complement.** Assembled by fused sparse kernels, row products, dense BLAS-3, a
  low-rank route, a dictionary route (also over the factors of low-rank constraints among sparse
  ones), an entry-class route (localizing matrices of moment relaxations) or a Walsh–Hadamard route
  for Pauli-string constraints, chosen by a cost model. It is factored dense (mixed
  precision: factored in single precision far from the solution, with conjugate-gradient
  refinement, where the self-dual embedding also forms its large products in single precision;
  in double precision once the residuals and the gap are below 1e-6), by envelope, or by a
  supernodal sparse Cholesky.
- **Presolve:**
  - equality constraints that are linear combinations of others removed (their dual values are 0; `-deprows 0` off);
  - facial reduction;
  - sign and permutation symmetry reduction (`-sym none` turns it off);
  - block structure shared by all data matrices of an SDP block, in any orthogonal basis: each
    block of size up to 1000 is split along the matrix algebra its data generate. This covers
    a symmetry group that fixes every constraint matrix (any such group, not only
    permutations), commuting data and hidden direct sums. It does not cover symmetries that
    map the constraints onto each other, unless they are permutations (the item above).
    `-symalg 0` turns it off, `-symalg 1` checks every block;
  - elimination of split free variables;
  - the dual form, when it has at most half the rows and the problem has an objective;
  - a moment relaxation (order ≥ 3) over an ellipsoid is solved in coordinates in which the
    ellipsoid is the unit ball, and its solution mapped back and measured on the problem as
    given;
  - chordal decomposition, when it lowers the cost per iteration.
- **Problems too large for the Schur complement.** The first-order engine (an ADMM/
  Douglas–Rachford splitting with Anderson acceleration, then an augmented Lagrangian with
  semismooth Newton-CG) is chosen automatically when the *dense* Schur complement would not
  fit in memory (8 m² bytes > half the memory), with at most 64 SDP blocks and one of them at
  least 200 × 200 (blocks with arrow data, solved as second-order cones, not counted). A large block with a very sparse pattern (≤ 1% dense, e.g. AC-OPF relaxations)
  first gets the chordal conversion, and the first-order engine runs only if nothing converts.
  `-fom 1` forces it. The envelope and sparse Schur paths have no such limit.
  At a tolerance of 1e-6 or looser (`-acc low`) the engine also runs *first* on such
  few-large-dense-block problems when their Gram matrix A A' is sparse (theta-type problems)
  and the interior-point solve is estimated at 20 s or more:
  with `-fomrace 0.2` it gets 20% of that time (off by default), and the interior-point method
  follows if it has not reached the tolerance.
  At the default tolerance or looser the engine also runs *first*, whether the Schur complement fits
  or not, on such problems whose constraints almost all fix a single entry of X (at least 99 %, a
  few dense rows such as the trace allowed: theta problems, matrix completion) and barely overlap,
  when the interior-point solve is estimated at 20 s or more from the sizes (`-fomfirst 1`, the
  default); it hands over to the interior-point method when its projected work exceeds the
  interior-point method's, unless its errors are already at most 1e-6, in which case its result is
  returned at reduced accuracy and the log names `-fomfirst 0`. Not at `-acc high`.

- **The matrix-free method first.** On problems with one to four dense blocks of order 100 or
  more that the presolve leaves unchanged and whose Schur factorization is estimated at 3.5
  times a matrix-free solve or more — at least equal when every constraint has an entry in an
  LP block and each LP variable is in one constraint at most — (truss topology problems, SOS relaxations with a low-rank Gram matrix; not moment
  relaxations with localizing blocks), the matrix-free interior-point method (`-mfipm 1` below) runs first. The
  attempt is stopped when a solve away from the optimum needs more CG steps than a sixth of
  one factorization costs, when the steps of a solve grow geometrically (three times the last
  iteration's, or the next solve past that bound at the same growth), or after a quarter of
  the work of the solve with the factored Schur complement; unless it ends
  OPTIMAL the interior-point method with the factored Schur complement follows (from the attempt's iterate of merit 1e-3 if it got that far). `-mftry 0` turns this off. The attempt is also made when the dense Schur complement does
  not fit in memory: the first-order engine is then the fallback and a result at reduced
  accuracy is kept; when neither the Schur complement nor the engine's factor of A A' fits,
  the matrix-free method runs as well.
- **A double-double endgame for small problems that end short of the tolerance** (m ≤ 1,200,
  the blocks within the memory): a few iterations with all the linear algebra in double-double arithmetic,
  within a work budget; the result is kept when it is better. `-nodd` turns it off. The log
  ends with the ways to more accuracy (`-acc high`, `-prec`) and to a guaranteed bound
  (`-bound`, `-certify`), in the syntax of the calling interface.
- **A point that missed the tolerance has its primal feasibility restored before it is
  returned** (1.3.2): X ← X^½ (I + W) X^½ with W chosen so that A(X) = b. On problems without
  an interior the primal residual rises to about 1e-6 in the last iterations while the dual
  residual and the complementarity keep falling; this correction removes the primal residual
  (to 1e-12), keeps X positive semidefinite and leaves the complementarity where it was. It
  starts from the iterate with the smallest dual residual and complementarity. `-nopolishr`
  turns it off.

## Optional methods

- **`-prec dd | qd | <digits>`:** high precision. The solve runs in double-double (about 32
  digits), quad-double (about 64) or a variable precision; the solve aims at an error of 1e-24, 1e-48,
  or 1e-77 at 100 digits (`-hptol` sets a tolerance). The data are read exactly as written in the file, and
  `-x`, `-y`, `-z` write all the digits. With `-fom 1` or `-lralm 1` a first-order method
  runs in high precision instead of the interior-point method. Blocks whose data are block diagonal
  after a permutation are split; the reductions of the double solver are applied to the data
  in the working precision (sign and permutation symmetry, with the group verified entry by
  entry; the block diagonalisation of the data; the chordal decomposition where the banded
  factorization can use it); a presolve in the working
  precision removes free variables and simple faces, and the solve starts from a double
  solve by the default method. Problems without an interior that the presolve does not
  reduce reach about half the digits of a precision; the solve then continues in the next
  precision (up to `-hpext 2` times), with the tolerance unchanged. Status PRECISION LIMIT:
  the tolerance was not reached.
- **`-mfipm 1`:** a matrix-free interior-point method. Its Newton systems are solved by
  preconditioned CG, so the Schur complement is never formed. It suits problems with a
  low-rank optimal side, e.g. SOS relaxations with a low-rank Gram matrix, or truss topology
  problems (m = 41,616 in 2.5 minutes on one core, where a Schur complement would need 14 GB). **`-mfipm 2`** is
  the hybrid: the matrix-free iteration while its CG is cheap, then the interior-point method with the factored Schur complement from
  that iterate (a few Schur factorizations instead of thirty; the hand-off at a merit of 1e-3, `-mfhand`). The default does the same by itself when its
  matrix-free attempt gets near but does not end OPTIMAL.
- **The Burer-Monteiro solver** (`-bm`): X = R Rᵀ, nothing of size n² formed. By default a problem
  with one semidefinite block of order 500 or more whose constraints all fix diagonal entries
  (max-cut and its relatives) is solved this way: coordinate steps on the spheres and a Riemannian
  trust region, stopped on a certified bound, the interior-point method if it misses (`-bm 0`
  turns this off). `-bm 1` uses it for any problem with one semidefinite block (an augmented
  Lagrangian with an exact line search; X is not returned above order 20,000); by default also
  when every constraint fixes one entry (matrix completion) and the interior-point method's Schur
  complement does not fit in memory.
- **`-lralm 1` (experimental):** a low-rank augmented Lagrangian method (X = R Rᵀ) for very large
  sparse SDPs such as AC-OPF relaxations beyond the interior-point method's reach. Its Newton
  steps use a sparse n × n preconditioner, so its memory stays O(nnz + n·rank). It reports
  b'y as a lower bound when Z = C − A'y passes a sparse Cholesky test. It never forms X: the
  interfaces return y, the objectives, the status and the errors, without X and Z. It converges
  slowly on mid-size problems; see `./brisk` for its options.
- **`-dual`:** a sparse dual-scaling method. It keeps Z sparse and never forms X, and is fast on
  sparse relaxations such as max-cut and box-QP.
- **`-bound p|d|pd`:** returns *guaranteed* bounds on the optimal value beside the solution (the
  returned point and its status stay the solve's own; `-boundx` / `-boundy` write the certificates).
  - `p`: the feasible X with the smallest <C,X>, an upper bound on the optimum even when the
    solve does not converge.
  - `d`: the feasible y with the largest b'y (Z ⪰ 0 verified), a lower bound.
  - `pd`: both, in one solve.
  - For SOS programs from GloptiPoly or SeDuMi, use `-bound p` (`opts.bound = 'sos'` in
    MATLAB; `bound="sos"` in CVXPY and Julia).
  - Every certificate is checked rigorously (the file's decimals in intervals, directed rounding, a
    verified λmin); only a certified one is a bound. When the other side has no interior, a-priori
    bounds found from the problem certify a certificate without a margin (`-boundprior`).
  - `brisk problem.dat-s -certify-x X.txt` (or `-certify-y y.txt`) checks a given certificate,
    from BRISK or any solver, without solving.
  - With `-prec` the certificate is built and checked in high precision: the rigorous bound
    is printed with all the digits (for `-prec dd` typically within 1e-24 of the optimal
    value), `-x` / `-y` write the certificate with all the digits of its check, and
    `-certify-x` / `-certify-y` with `-prec` check a given one.

## Reproducibility

For a given build and BLAS library a run gives the same bits for any thread count: the threaded
loops add their parts in an order fixed by the data and by fixed sizes, never by the number of
threads or the schedule, and no random seed varies. A few decisions are taken by the clock, so a
run on a loaded or slower machine can take another path: the budget of the symmetry search, the
time allowed to the automatic matrix-free attempt, the first-order engine's stall caps, and a
time limit. Two things outside BRISK can make two runs differ:

- **A BLAS whose threaded rounding varies from run to run** (reported with macOS/Accelerate). The
  differences start at the level of a rounding error, and the single-precision Schur
  factorizations used far from the optimum (m ≥ 1000) amplify them to 1e-7 … 1e-5 in the early
  iterates; the result is the same to the tolerance, the iteration count can change by a few.
  `-mixed 0` (`mixed = 0`) keeps every factorization in double; one BLAS thread
  (`VECLIB_MAXIMUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`; BRISK sets both itself) removes the source.
- **A different BLAS** (or another build of BRISK): other rounding, same remarks.

## Files

| path | contents |
|---|---|
| `INSTALL.md` | installation of the command line and all interfaces |
| `OPTIONS.md` | every solver option, explained, and how to pass it from each interface |
| `Makefile` | build (`make`, `make libbrisk`, `make capitest`, `make pytest`) |
| `*.c`, `brisk.h` | the solver |
| `capi.c`, `libbrisk.map`, `libbrisk.exp` | C interface of the shared library `libbrisk` |
| `tools/capi_test.c` | test and example of the C interface |
| `amd/` | the AMD ordering (SuiteSparse, BSD 3-clause, `amd/LICENSE_AMD.txt`) |
| `omp/` | a small OpenMP runtime for compilers without one (macOS clang) |
| `python/` | Python package: ctypes binding of `libbrisk`, CVXPY solver, examples, tests |
| `julia/Brisk/` | Julia package: MOI/JuMP optimizer, examples, tests |
| `matlab/` | MEX gateway, SeDuMi and SDPA wrappers, build script, tests |
| `examples/` | small SDPLIB problems (theta1, theta3, control1, truss1, arch0, mcp250-1); `afiro.mps` (a linear program of Netlib), `soc_small.cbf` and `soc_small.mat` (a second-order cone program in CBF and in SeDuMi format) |
