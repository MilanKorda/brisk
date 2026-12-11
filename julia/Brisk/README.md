# Brisk.jl: BRISK from Julia and JuMP

`Brisk.jl` calls BRISK through its shared library `libbrisk` (C interface `capi.c`). The
solver is the same code as the command line: the same presolve, method choice and
fallbacks, and bit-identical results on the same problem.

## Install

1. Build the shared library in the BRISK source directory:

   ```sh
   make libbrisk            # libbrisk.so (Linux) or libbrisk.dylib (macOS)
   make capitest            # optional: the C interface against the file path
   ```

   It takes the same options as the command-line build, e.g. `make libbrisk OMP=bundled`
   or `BLASLIB=...`. On macOS it uses Accelerate and BRISK's bundled OpenMP runtime, so
   there is nothing else to install.

2. Add the package to your Julia environment (Julia ≥ 1.9):

   ```julia
   using Pkg
   Pkg.develop(path = "/path/to/brisk/julia/Brisk")
   ```

   This is done once; afterwards a session only needs `using JuMP, Brisk`. Use the full
   path (a relative one is read from the directory Julia was started in), and keep the BRISK
   directory in place: Julia records the path and the package loads the library from there.

   The package finds the library in the BRISK directory that contains `julia/Brisk`. To use
   a library somewhere else, set `ENV["BRISK_LIBRARY"] = "/path/to/libbrisk.so"` before
   `using Brisk`, or call `Brisk.load_library(path)`.

3. Check the installation: `using Brisk; Brisk.version()`, then `Pkg.test("Brisk")`. The
   tests take about 12 minutes on 2 cores, most of it MathOptInterface's test suite (3 698
   checks in all); set `ENV["BRISK_TEST_MOI"] = "0"` to skip that part (40 s).

## JuMP

```julia
using JuMP, Brisk, LinearAlgebra
C = [2.0 1 0; 1 3 1; 0 1 1]
model = Model(Brisk.Optimizer)
@variable(model, X[1:3, 1:3], PSD)
@constraint(model, tr(X) == 1)
@objective(model, Max, dot(C, X))
optimize!(model)
objective_value(model), value.(X)
```

Options:

| what | how |
|---|---|
| any BRISK option ([OPTIONS.md](../../OPTIONS.md); `./brisk` without arguments prints the list) | `set_attribute(model, "acc", "high")`, `set_attribute(model, "chordal", 0)` (chordal decomposition off; -1 auto, 1 force), `set_attribute(model, "sym", "none")`, `set_attribute(model, "fom", 1)`; a flag takes `true` or 1: `set_attribute(model, "nohsd", true)`; an underscore stands for a dash. In the low-level calls the same as keywords: `Brisk.solve_sdpa(file; chordal = 0, acc = "high")` |
| no output | `set_silent(model)` |
| time limit | `set_time_limit_sec(model, 60)` (BRISK's `-timelimit`) |
| threads | `MOI.set(model, MOI.NumberOfThreads(), 2)` (BRISK's `-threads`) |
| where the output goes | `set_attribute(model, "output", :julia)` (the default: Julia's `stdout`, so it works in notebooks and with `redirect_stdout`), `:stdout` (written by C, as on the command line), `:silent` |
| the SDPA file of the model | `set_attribute(model, "write_sdpa", "model.dat-s")`: written before each solve, so `./brisk model.dat-s` reproduces it |
| the SDPA form the model is passed in | `set_attribute(model, "form", "auto")` (the default), `"kernel"` or `"image"`: see "How the model is passed" |

After the solve, `MOI.get(model, Brisk.DIMACSErrors())` returns BRISK's six DIMACS
errors, and `MOI.get(model, Brisk.RawResult())` returns the `Brisk.Result` in BRISK's
convention.

Supported: linear and convex quadratic objectives, and affine functions in `Zeros`, `Nonnegatives` and
`PositiveSemidefiniteConeTriangle`. Through MOI's bridges this covers equalities,
inequalities, variable bounds, `PSDCone()` in both square and triangle forms,
`SecondOrderCone`, `RotatedSecondOrderCone`, the nuclear and spectral norm cones, and the
Hermitian PSD cone. There are no integer variables, and no exponential or power cones.

**Quadratic programs.** A quadratic objective with linear constraints only is solved by BRISK's QP solver (Newton's
method on the dual first for a strictly convex QP with a diagonal quadratic term and only equality rows, at most 128, kept
when it meets the tolerance; the dual active-set method first for a small QP or one whose set-up costs less than the interior-point method's estimated work, the
interior-point method for QPs otherwise and when the active-set method uses up that work;
`set_attribute(model, "qpas", 1)` or `"qpipm"` chooses; the QP solver also takes `tol`, `acc`, `maxit` and the time
limit, and refuses other options). After a change of variable bounds, right-hand sides or the objective's linear
part, the next `optimize!` starts from the previous active set:

```julia
model = Model(Brisk.Optimizer)
@variable(model, 2 <= x1 <= 50); @variable(model, -50 <= x2 <= 50)
@constraint(model, 10x1 - x2 >= 10)
@objective(model, Min, 0.01x1^2 + x2^2 - 100)
optimize!(model)                  # x = (2, 0), -99.96
set_lower_bound(x1, 3)
optimize!(model)                  # one iteration: x = (3, 0), -99.91
```

Beside second-order cone or PSD constraints, the objective's quadratic part becomes a rotated second-order cone
constraint (`2t >= |L x|^2` with `L'L = Q`) and the model goes to the cone solvers. An objective that is not convex
(not concave when maximizing) is an error.

SumOfSquares.jl works (`SOSModel(Brisk.Optimizer)`, see `examples/sos.jl`). Its Gram
matrices reach BRISK as the X blocks of the kernel form.

Measured on 2 cores, with warm timings and the time inside BRISK:

| model | form, rows | time |
|---|---|---|
| max-cut, 200 × 200 PSD variable | kernel, 200 | 0.10 s |
| max-cut, 400 × 400 PSD variable | kernel, 400 | 0.23 s |
| max-cut, 800 × 800 PSD variable | kernel, 800 | 1.7 s (`optimize!` 2.3 s) |
| SOS lower bound of a quartic in 8 variables | kernel, 495 | 0.7 s (image form: 2.3 s) |
| SOS lower bound of a quartic in 12 variables | kernel, 1 820 | 2.6 s (image form: 8.4 s) |

## Without JuMP

```julia
r = Brisk.solve_sdpa("theta3.dat-s"; acc = "high", threads = 2)
r.status, r.primal_objective, r.y, r.X, r.Z, r.dimacs

# the numbers of an SDPA file, in memory (nothing written to disk)
r = Brisk.solve_sdpa_data(m, blocksizes, c, mat, blk, i, j, v; output = :silent)
Brisk.write_sdpa("same.dat-s", m, blocksizes, c, mat, blk, i, j, v)
```

The log ends with how to get more accuracy and a guaranteed bound, written as keywords of the
function that was called (`prec = "dd"`, `bound = "d"`) or, under JuMP, as
`set_attribute(model, "prec", "dd")`. A bound is always checked rigorously; `bounds` holds each
side asked for (`bound = "p"`, `"d"` or `"pd"`) with its certificate, beside the solution.

`Brisk.Result` uses BRISK's convention: (P) min ⟨C,X⟩ s.t. ⟨A_i,X⟩ = b_i, X ∈ K, and
(D) max b'y s.t. C − Σ y_i A_i = Z ∈ K, with C = −F0, A_i = F_i and b = c of the SDPA
file. The SDPA x is −y, and "primal/dual infeasible" refer to (P)/(D).

Every result (`Result`, `ConeResult`, `QpResult`, `LpResult`) carries `primal_kind` (0 nothing,
1 a point, 2 a ray) and `dual_kind` (0 nothing, 1 a dual point, 2 a Farkas certificate). The
point fields hold points only; a certificate is in `ray` (a vector, or blocks for `Result`) or in
`farkas_y` with `farkas_z = -A'y` (`farkas_Z`, blocks, for `Result`), checked on the data as
given; `dual_objective` is NaN without a dual point. Under JuMP an infeasibility certificate is
reported (`INFEASIBILITY_CERTIFICATE`) only when BRISK returned one.

**SeDuMi format; linear and second-order cone programs.**

```julia
using SparseArrays
# min c'x  s.t.  A x = b,  x in K;  K: f free, l nonnegative, q second-order cones, r rotated cones, s PSD blocks
r = Brisk.solve_sedumi(sparse([1.0 1 0 0; 0 0 1 0]), [2.0, 1.0], [1.0, 0, 0, 1], (l = 1, q = [3]))
r.status, r.status_string, r.primal_objective, r.dual_objective, r.x, r.y, r.z, r.dimacs
r = Brisk.solve_sedumi("problem.mat")        # a MAT-file with A (or At), b, c, K
```

Without semidefinite blocks the problem is solved by BRISK's SOCP solver; with them, or with
`socpsolver = 0`, `prec`, `bound`, `certify`, `fom`, `mfipm`, `lralm`, by the semidefinite
solver (second-order cones as arrow blocks). In JuMP, `SecondOrderCone` and
`RotatedSecondOrderCone` constraints are supported; a model without PSD constraints goes to
the SOCP solver (`set_attribute(model, "socpsolver", 0)` forces the semidefinite solver).

**Linear programs.**

```julia
# min c'x + c0  s.t.  l <= A x <= u,  lb <= x <= ub   (nothing: no bounds of that kind; no default lower bound 0)
r = Brisk.solve_lp(c, A, l, u, lb, ub; c0 = 0.0, lpmethod = 2)
r.status, r.status_string, r.objective, r.x, r.y, r.z, r.iterations      # z = c - A'y
```

The LP takes the path of an MPS file of the same LP (by default an optimal basic solution: the dual simplex method and
the interior-point method followed by a crossover to an optimal basic solution; `crossover = 0`: the interior-point
method's solution without a crossover; `lpmethod = 1`-`5` as on the command line). `x` is `nothing` when no point is returned; `y` (the rows' multipliers:
>= 0 at a row's lower side, <= 0 at its upper side) and `z` are `nothing` when the route gives no exact duals (the
simplex methods and the crossover always give them; the interior-point method's point when its duals, carried through
the presolves, pass the measure of optimality: signs and a duality gap within 1e-6).

**Quadratic programs.**

```julia
# min 1/2 x'Hx + c'x + c0  s.t.  l <= A x <= u,  lb <= x <= ub   (nothing: no bounds of that kind)
r = Brisk.solve_qp(H, c, A, l, u, lb, ub; c0 = -100)
r.status, r.status_string, r.objective, r.x, r.y, r.z, r.dimacs      # H x + c - A'y - z = 0

mdl = Brisk.QpModel(H, c, A, l, u, lb, ub)          # kept for re-solves (output = :silent by default)
r = Brisk.solve!(mdl)
Brisk.set_var_bounds!(mdl, 1, 3.0, 50.0)            # or set_row_bounds!(mdl, i, lo, hi), set_cost!(mdl, c)
r = Brisk.solve!(mdl)                               # from the previous active set
r = Brisk.solve_file("problem.qps")                 # a QPS file: a convex QP or QCQP (a Brisk.QpResult)
```

`H` symmetric, or one triangle of it, dense or sparse. By default a strictly convex QP with `H` diagonal and only equality rows (at most 128) is tried first by
Newton's method on its dual, kept when it meets the tolerance; otherwise a small QP (or one whose set-up costs less than the interior-point method's estimated work) is solved by
the dual active-set method, with that work as its budget, and the interior-point method for QPs solves it when the budget
runs out or the active-set method does not end optimal (`qpas = true`, `qpipm = true`: that method); a `Brisk.QpModel` chooses its method for the stream of solves: the active-set method, each solve from the
previous active set, for a small QP and where eliminating the equality rows leaves a problem that the stream pays for;
the interior-point method otherwise, which keeps its setup between the solves and starts from the last solution
(`qpas = true`, `qpipm = true`: that method). A QP that is not convex is refused (a `Brisk.BriskError`). `Brisk.solve_file` reads every format the command
line reads and returns the result of its kind (`Brisk.Result`, `Brisk.ConeResult` for a MAT-file, `Brisk.QpResult`).
A `Brisk.QpModel` whose QP has the form of a linear MPC problem (the initial state's variables fixed by equality rows of
one entry, the dynamics as equality rows, the cost and the inequality rows stage by stage, in any order) recognizes it at
its first solve and solves it through the MPC model below, with its methods and warm starts, the result returned on the
QP as given; this holds under the model's own choice of method and with `qpipm = true` (then by the stage-wise
interior-point method), and a solve that does not reach the tolerance that way is solved by the general method.
`qpmpc = 0` turns the recognition off.

**MPC problems given by their stages.**

```julia
# stages k = 0..N-1 (states x_k, inputs u_k) and the end stage N (states only):
# min  sum_{k<N} 1/2 [x_k; u_k]'[Q_k S_k'; S_k R_k][x_k; u_k] + q_k'x_k + r_k'u_k + 1/2 x_N'Q_N x_N + q_N'x_N
#      + the soft constraints' costs
# s.t. x_{k+1} = A_k x_k + B_k u_k + b_k (k < N), x_0 given, xl_k <= x_k <= xu_k (k = 1..N),
#      ul_k <= u_k <= uu_k (k < N), gl_k <= C_k x_k + D_k u_k <= gu_k (k = 0..N, no D_N)
mdl = Brisk.MpcModel(N, nx, nu; ng = nothing, active_set = nothing, tol = nothing, maxit = nothing)
Brisk.set!(mdl, field, value)                       # every stage that has the field
Brisk.set!(mdl, field, value; k = 3)                # stage k (0..N, numbered as above)
Brisk.set_stages!(mdl, field, values)               # every stage that has the field, one value each
u0, info = Brisk.solve!(mdl, x0)                    # the step from x0: the input to apply now
v = get(mdl, field, k)                              # after a solve: "u", "x", "sl", "su", "lam", "pi" at stage k
Brisk.free!(mdl)                                    # (also done when the model is garbage collected)
```

`nx` has N + 1 entries (or is one number for every stage), `nu` N entries (or one number), `ng` (the rows) N + 1
entries, one number or `nothing`: the numbers of states, inputs and rows may change from stage to stage (A_k is
nx_{k+1} x nx_k, B_k nx_{k+1} x nu_k, S_k nu_k x nx_k, C_k ng_k x nx_k, D_k ng_k x nu_k; dense matrices). The fields are
`A`, `B`, `b`, `Q`, `S`, `R`, `q`, `r`, `xl`, `xu`, `ul`, `uu`, `C`, `D`, `gl`, `gu`, `zl`, `zu`, `Zl`, `Zu`; every
matrix and vector starts at zero, every bound at `-Inf` or `Inf`, every constraint hard; the bounds of x_0 are not used,
x_0 being given. `set!` without `k` sets the same value at every stage that has the field (stages 0 to N-1 for `A`, `B`,
`b`, `S`, `R`, `r`, `ul`, `uu`, `D`; 0 to N for the others), which then have the same size. `set_stages!` sets a
different value at each of them in one call (a reference trajectory, bounds along the horizon, a time-varying model): a
vector with one array per stage, a matrix with one column per stage (a vector field), or one vector of the stages'
values in stage order (a matrix by columns). A value whose shape does not fit (a transposed matrix, a matrix with one
row per stage, a list entry of another shape) is refused with a `DimensionMismatch`: it has the right number of entries
and would otherwise be read in the wrong order. A complete example (two carts, soft limits on the states, a set point
and a moving reference): `examples/mpc/mpc_example.jl` of the BRISK package. A soft side of a bound or a row has a slack s >= 0 that costs z s + 1/2 Z s^2:
a stage's weights `zl`, `zu` (linear) and `Zl`, `Zu` (quadratic), for the lower and the upper sides, are vectors over its
constraints in the order the bounds of x_k, the bounds of u_k, the rows, and a finite side is soft when one of its weights
is positive (with linear weights above the hard problem's multipliers, the solution is the hard problem's whenever it is
feasible). Given without `k`, the weights' entries of the states and the rows also serve the end stage, which has no
inputs.

`info` is a named tuple: `status` (0 optimal), `status_str`, `iterations`, `obj` (the objective of the problem above, the
terms in x_0 included), `errors`, `time`, `method` (the method that solved the step). `get` returns stage k's inputs
(`"u"`, k < N), states (`"x"`, k = 0..N: the predicted trajectory), slacks (`"sl"`, `"su"`, over its constraints in the
order of the weights, 0 where hard), multipliers of its constraints (`"lam"`, in that order: positive at a lower side,
negative at an upper one) or of its dynamics x_{k+1} - A_k x_k - B_k u_k = b_k (`"pi"`, k < N); `k = -2` returns the
values of every stage that has the field, stacked in stage order. Any field can be changed between two solves: the
vectors at little cost; a new matrix is condensed again (the stage-wise method takes it as it is); `Zl`, `Zu`, or a side
that becomes finite, infinite, soft or hard prepares the problem again. Two methods solve it, each warm-started from the previous step: the active-set method on the condensed problem
(the states eliminated once, the dense QP in the inputs and slacks solved by the dual active-set method from the previous
step's active set) and the stage-wise interior-point method (the problem in all its variables, its Newton systems solved
stage by stage by the Riccati recursion, from the previous solution). By default BRISK chooses between them from an
estimate of their work, and revises the choice from the work and iterations of the warm solves (not from the clock: the
same data give the same results); `active_set = true` asks for the active-set method on the condensed problem, `false`
for the stage-wise interior-point method. `tol` (default 1e-8), `maxit`.

```julia
dt, N = 0.1, 20                                     # a double integrator: x = (position, velocity), u = acceleration
A = [1.0 dt; 0.0 1.0]; B = reshape([0.5 * dt^2, dt], 2, 1)
mdl = Brisk.MpcModel(N, 2, 1)                       # N stages, 2 states and 1 input at every stage
Brisk.set!(mdl, "A", A); Brisk.set!(mdl, "B", B)    # every stage
Brisk.set!(mdl, "Q", [1.0 0.0; 0.0 0.1]); Brisk.set!(mdl, "R", 0.01)
Brisk.set!(mdl, "Q", [10.0 0.0; 0.0 1.0]; k = N)    # the terminal cost (stage N)
Brisk.set!(mdl, "ul", -1.0); Brisk.set!(mdl, "uu", 1.0)              # |u_k| <= 1, hard
Brisk.set!(mdl, "xl", [-Inf, -0.8]); Brisk.set!(mdl, "xu", [Inf, 0.8])   # |velocity| <= 0.8, soft:
Brisk.set!(mdl, "zl", [0.0, 100.0, 0.0]); Brisk.set!(mdl, "zu", [0.0, 100.0, 0.0])   # (x bounds, u bound)
x = [3.0, 0.0]
for step in 1:60                                    # the closed loop
    u0, info = Brisk.solve!(mdl, x)                 # the input to apply now
    global x = A * x + B * u0
end
xN = get(mdl, "x", N)                               # the last step's predicted end state
```

**Very large chordal problems.** When BRISK decomposes a large sparse block into cliques
(AC-OPF relaxations), the dense `X` and `Z` of that block are returned only if they fit in
memory. Above 30% of the memory, `X` is `nothing`, the large blocks of `Z` are empty matrices,
and the point is verified on the cliques; the status and `dimacs` are as usual. The option
`returnx = 0` never forms the dense X (fastest), `returnx = 1` always does.

**High precision.** The option `prec` solves in double-double (`"dd"`, about 32 digits),
quad-double (`"qd"`, about 64) or a variable precision (a number of digits):

```julia
r = Brisk.solve_sdpa("theta1.dat-s"; prec = 100)           # with JuMP: set_attribute(model, "prec", "qd")
h = Brisk.hp_solution()                                     # all the digits, as BigFloat
h.digits, h.pobj, h.dobj, h.y, h.X[1], h.Z[1]
```

`r` holds the solution rounded to `Float64` and the errors measured in the working
precision. With `solve_sdpa` on a file the numbers are read exactly as written; data passed
as arrays (`solve_sdpa_data`, JuMP) are `Float64` and are taken exactly as given. See
OPTIONS.md (`prec`, `hptol`, `hpext`) for the tolerance, the extension levels and the status PRECISION LIMIT.
With `bound = "d"` (or `"p"`) the certificate is built and checked in the precision of
`prec`: `Brisk.hp_solution().bound` is the rigorous bound with all the digits (`nothing`
without a certificate), and `Brisk.hp_solution().bounds[:d]` (or `[:p]`) holds that bound and the certificate
`y` (or `X`) with all the digits of its check; `y`, `X`, `Z` are the solution (`bound = "pd"`: both sides).

## How the model is passed (for developers)

**The forms.** After MOI's bridges a model is `min a0'x s.t. A_k x + b_k ∈ K_k`, with
K_k ∈ {Zeros, Nonnegatives, PSDConeTriangle}. The wrapper (`src/MOI_wrapper.jl`) hands it
to BRISK in one of two SDPA forms:

- **Image form.** x is free: the SDPA primal `Σ x_j F_j − F0 ⪰ 0`.
  - Each PSD constraint is an SDP block, and the Nonnegatives rows go into one LP block.
  - A Zeros row becomes a ± pair in the LP block: split free variables of BRISK's (P),
    which its presolve eliminates.
  - This is the natural form of moment relaxations (free moments in LMIs). BRISK's rows are
    the variables.
- **Kernel form.** BRISK's (P), `min ⟨C,X⟩ s.t. ⟨A_i,X⟩ = b_i, X ∈ K`.
  - A *variable block* is a cone constraint whose rows are distinct variables with
    coefficient 1 and no constant, which is what JuMP creates for
    `@variable(model, X[1:n,1:n], PSD)` and for `x >= 0`. Its variables are entries of X.
  - Every other cone constraint gets a slack block S = A x + b, with one row per entry. A
    Nonnegatives row that repeats another's bound on one variable (the same variable, coefficient
    and constant) is written once; its dual is 0 and the first row carries the bound's
    multiplier. `X .>= 0` on a symmetric matrix variable states each off-diagonal bound twice:
    written once, the bounds on X's entries reach BRISK as its first-order method takes them
    natively (the k-means relaxation with 90 points: 0.11 s against 3.1 s). The automatic form
    takes the kernel form for such bounds when they are at least half of at least 4,000 rows
    (BRISK's rule for that method); below, the rule above with the repeats counted as rows (the
    bounds are then cheaper in the image form: theta-plus with 70 vertices).
  - Every Zeros row is a row.
  - Free variables become split pairs.
  - This is the natural form of SOS programs and of SDPs over matrix variables. BRISK's
    rows are the equalities plus the slack entries.
- **`form = "auto"`** (the default) counts the rows left once the split pairs are
  eliminated, which BRISK does at one row per pair. It takes the form with fewer pairs
  unless the other has fewer than half its rows, the rule of BRISK's own dual form. JuMP's
  PSD-variable models therefore go in the kernel form and moment relaxations in the image
  form. `set_attribute(model, "form", "kernel")` or `"image"` forces a form.
  - Forcing the form is for experiments. MOI's suite passes with every model in the image
    form. With every model in the kernel form, a few bridged problems whose variables are
    all free (a geometric-mean cone, an SOC) lose accuracy: their variables are then
    differences of split pairs, accurate to about 1e-4.
- **Why the choice is made here.** BRISK's automatic dual form would find the cheap side of
  either file, but only after paying for the presolve of the expensive one. Also, its
  automatic first-order rule looks at the row count as read. A max-cut over a
  400 × 400 PSD variable in the image form has 80 200 rows as read, so BRISK went to the
  first-order engine (337 s); in the kernel form it is 400 rows.
- Variables that appear in no constraint are left out. If one has an objective
  coefficient, the model is reported unbounded when the rest is feasible.

**The results.** BRISK returns X of (P), and y and Z = C − A'y of (D). MOI's
`PSDConeTriangle` is self-dual under `set_dot`, which doubles off-diagonal products, so the
dual of entry (i, j) is entry (i, j) of the dual matrix.

| | variable values | duals |
|---|---|---|
| image form | x = −y | PSD row (i, j): X_ij; Nonnegatives row: X_lp; Zeros row: X_lp(+) − X_lp(−) |
| kernel form | x from X; a free variable is X_lp(+) − X_lp(−) | variable-block row: Z at the variable's entry; slack row: Z at the slack entry; Zeros row: y_i |

In both forms the constraint primals A x + b are computed in Julia from the data, and the
dual objective is computed from the duals.

**Infeasibility.** BRISK's statuses refer to its (P) and (D).

- In the image form, (P) is MOI's dual. BRISK's `PRIMAL INFEASIBLE` is `DUAL_INFEASIBLE`
  with the primal ray −y, and `DUAL INFEASIBLE` is `INFEASIBLE` with a dual ray from X.
- In the kernel form, (P) is MOI's primal, so the two are swapped. The dual ray comes from
  y and Z − C.
- BRISK returns the diverging iterate (for example an X of norm 1e8 with A(X) = c), so
  certificates are scaled to unit max-norm. After scaling they satisfy the ray equations to
  about 1e-8.

**Statuses.**

| BRISK status | MOI status |
|---|---|
| OPTIMAL | `OPTIMAL` |
| SOLVED TO REDUCED ACCURACY | `ALMOST_OPTIMAL` |
| ITERATION LIMIT | `ITERATION_LIMIT` |
| NUMERICAL DIFFICULTIES | `NUMERICAL_ERROR` |
| TIME LIMIT | `TIME_LIMIT` |

The primal and dual result statuses come from the DIMACS errors of the side that is MOI's
primal and of the side that is MOI's dual. Errors 1 and 2 belong to (P) and errors 3 and 4
to (D); which of them is MOI's primal depends on the form.

**The C interface** (`capi.c`, `brisk.h`):

- `brisk_solve_data` and `brisk_solve_file` take plain C arrays and option strings, and
  fill an opaque result that is read through accessor functions. Callers never depend on
  the layout of a struct.
- The in-memory path (`brisk_run_data`, `problem_from_sdpa_data`) feeds the same pipeline
  as the file. Retries rebuild the problem from the same arrays, so the Julia wrapper keeps
  them alive during the solve.
- The library exports only the `brisk_*` symbols, through a version script (Linux) or an
  exported-symbols list (macOS).
- On Linux the package opens it with `RTLD_DEEPBIND`. Julia's `libblastrampoline` exports
  the LP64 BLAS names (`dgemm_`, ...) and forwards them to an ILP64 backend, so without
  deep binding BRISK's calls would go there. With deep binding they reach the BLAS it was
  linked with.
- `OPENBLAS_NUM_THREADS=1` is set while that BLAS loads, as the command line does for its
  OpenMP threads.

**Limits.**

- One solve at a time per process: the solver has global state, and the package holds a
  lock.
- A solve cannot be interrupted with Ctrl-C (use a time limit).
- While BRISK runs, the Julia thread that called it doesn't reach a GC safepoint, so other
  Julia threads that need a garbage collection wait for the solve to finish.
- The bridged SOC tests of MOI's suite need `acc = "high"` for 1e-4 duals, because on a
  curved face the duals are accurate to about √tol. `crossover = 1` makes them exact.
- Windows is not supported (neither is the command line).

The tests are in `test/runtests.jl`:

- the low-level interface against the file path (bit-identical results);
- small JuMP models with known answers in each form (`auto`, `image`, `kernel`): both
  senses, a PSD variable, the moment form, a mixed model, SOC through bridges, infeasible
  and unbounded models;
- the options and the SDPA dump;
- `MOI.Test.runtests`.
