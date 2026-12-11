# BRISK for MATLAB (and GNU Octave)

A MEX interface to the BRISK SDP solver. It runs the same code as the command-line solver
(the whole pipeline: presolve, dual form, free-variable handling, the fallbacks, and the
verification of the returned point on the data as given).

## Build (macOS, Apple Silicon M1–M4)

1. Install the Xcode command-line tools: `xcode-select --install`.
2. In MATLAB, once: `mex -setup C` (it should find Xcode's clang).
3. In MATLAB:
   ```matlab
   cd brisk-1.5.3/matlab
   build_brisk_mex            % about a minute; produces brisk_mex.mexmaca64
   test_brisk                 % every line should say PASS
   addpath(pwd); savepath     % keep it on the path
   ```

Nothing else needs to be installed. BLAS and LAPACK come from Apple's Accelerate framework,
the AMD ordering is bundled (`../amd`, BSD 3-clause), and so is the OpenMP runtime (`../omp`): Apple's clang compiles the OpenMP pragmas but ships no OpenMP library, so BRISK
brings its own — a small runtime (`omp/brisk_omp.c`, POSIX threads) compiled into the MEX
file. BRISK's threads then run the Schur assembly, the sparse Cholesky, the block algebra
and the correctors in parallel, with Accelerate on one thread under them (asked for one
thread on macOS 15 and later; earlier, `VECLIB_MAXIMUM_THREADS=1` is set in the MATLAB process
unless it is set; `BRISK_BLASMT=1` keeps Accelerate's threads); there is no dylib to
find at run time and no clash with an OpenMP runtime MATLAB may load itself (the runtime's
symbols are internal to the MEX file). The thread count follows `OMP_NUM_THREADS` (set before
starting MATLAB) or `opts.threads = 8`; the default is every core.

The default target is `-mcpu=apple-m1`, which runs on every Apple Silicon chip (M1 to M4);
`build_brisk_mex('cpu', 'apple-m3')` targets the M3 if your Xcode's clang knows that name.
`build_brisk_mex('openmp', 'system')` uses Homebrew's libomp instead (`brew install libomp`),
`build_brisk_mex('openmp', false)` builds without threads of BRISK's own.

Linux: `build_brisk_mex` with gcc and a system BLAS/LAPACK (OpenBLAS); gcc's own OpenMP
runtime (libgomp, part of gcc) is used. GNU Octave: the same script (it uses `mkoctfile
--mex`); with `CC=clang` in the environment, `build_brisk_mex('openmp', 'bundled')` works on
Linux too (that is how the bundled runtime was tested there).

### Linux: MATLAB's BLAS

On Linux, MATLAB's own BLAS/LAPACK (MKL, 64-bit integers) is what every MEX file ends up calling,
whatever library it was linked with. `build_brisk_mex` therefore compiles BRISK through an
integer-widening layer (`../blas64.c`) and links `-lmwblas -lmwlapack` by default
(`'blas', 'matlab'`); nothing has to be installed, and it is faster than a system OpenBLAS.
Octave links the system BLAS/LAPACK with 32-bit integers (`'blas', 'system'`); an Octave built
for a 64-bit-integer BLAS takes `'blas', 'system64'`. (Before version 1.2 the Linux MATLAB build linked the
system libraries and crashed on the first BLAS call.)

## Use

### SeDuMi format

```matlab
[x, y, info] = brisk_sedumi(A, b, c, K)          % same call as sedumi(A, b, c, K)
[x, y, info] = brisk_sedumi(A, b, c, K, opts)
[x, y, info, z] = brisk_sedumi(...)              % z = c - A'*y
```

`min c'x  s.t.  A x = b, x in K`, with `K.f` (free), `K.l` (nonnegative), `K.q` (second-order
cones `x(1) >= norm(x(2:end))`), `K.r` (rotated cones `2*x(1)*x(2) >= norm(x(3:end))^2`) and
`K.s` (PSD blocks, `vec(X)` column-major, the symmetric part of the data is used — as in
SeDuMi). A problem without `K.s` is solved by BRISK's SOCP solver for linear and second-order
cone programs (`opts.socpsolver = 0` forces the semidefinite solver, which takes the cones as
arrow blocks). Complex data are not supported. `info` has SeDuMi's
`pinf`, `dinf`, `numerr` (0 solved, 1 reduced accuracy, 2 failure), `iter`, `cpusec`, plus
`pobj`, `dobj`, `dimacs` (the six DIMACS errors, measured on your data; with `prec`, in the working precision), `status`.
As in SeDuMi, `y` is the infeasibility certificate when `pinf` is 1 and `x` when `dinf` is 1; each certificate is checked on
your data, and `info.brisk.dual_kind` resp. `info.brisk.primal_kind` is 2 when one was returned (0 when none was found: `y`
resp. `x` is then zero). `brisk_qp`, `brisk_lp` and `brisk_sdpa` give points only in their outputs; their `info` carries
`primal_kind` (0 nothing, 1 a point, 2 a ray), `dual_kind` (0 nothing, 1 a dual point, 2 a Farkas certificate), `ray`,
`farkas_y` and `farkas_z` (`farkas_Z`, blocks, for `brisk_sdpa`).

A problem exported by NCTSSOS/TSSOS/YALMIP in SeDuMi format can be passed as is (the free
variables, e.g. the bound of a polynomial optimization problem, go in `K.f`).

### SDPA format

```matlab
[objVal, x, X, Y, INFO] = brisk_sdpa('problem.dat-s')                    % a file
[objVal, x, X, Y, INFO] = brisk_sdpa(mDIM, nBLOCK, bLOCKsTRUCT, c, F)    % SDPA-M data
[objVal, x, X, Y, INFO] = brisk_sdpa(mDIM, nBLOCK, bLOCKsTRUCT, c, T)    % triplets
... (..., opts)
```

The SDPA pair: `min c'x s.t. X = sum_i F_i x_i - F_0 psd` and `max F_0.Y s.t. F_i.Y = c_i,
Y psd`. `F` is the SDPA-M cell array `F{k, i+1}` (block `k` of `F_i`; LP blocks as vectors),
`T` an `nnz x 5` array `[i k r s value]` (the body of a `.dat-s` file). Outputs follow SDPA-M:
`objVal = [c'x, F_0.Y]`, `X`, `Y` cell arrays (LP blocks as column vectors).

### Linear programs

```matlab
% min f'x  s.t.  l <= A x <= u,  lb <= x <= ub
[x, info] = brisk_lp(f, A, l, u, lb, ub)
[x, info] = brisk_lp(f, A, l, u, lb, ub, struct('lpmethod', 2))
```

The LP takes the path of an MPS file of the same LP (by default an optimal basic solution: the dual simplex method and
the interior-point method followed by a crossover to an optimal basic solution; `opts.crossover = 0`: the interior-point
method's solution without a crossover; `opts.lpmethod = 1`-`5` as on the command line). An absent bound is `-Inf` or `Inf`, `[]` means none of that kind (no
default lower bound 0). `info`: `status`, `statuscode`, `obj`, `y` (the rows' multipliers: >= 0 at a row's lower side,
<= 0 at its upper side), `z = f - A'y`, `iter`, `time`; `y` and `z` are `[]` when the route gives no exact duals (the
simplex methods and the crossover always give them; the interior-point method's point when its duals, carried through
the presolves, pass the measure of optimality), `x` is `[]` when no point is returned.

### Quadratic programs

```matlab
% min 1/2 x'Hx + f'x  s.t.  l <= A x <= u,  lb <= x <= ub
[x, info] = brisk_qp(H, f, A, l, u, lb, ub)
[x, info] = brisk_qp(H, f, A, l, u, lb, ub, opts)
[x, info] = brisk_qp('problem.qps', opts)          % a QPS file (a convex QP or QCQP), as ./brisk problem.qps

mdl = BriskQpModel(H, f, A, l, u, lb, ub, opts);   % kept for re-solves
[x, info] = mdl.solve();
mdl.set_var_bounds(j, lo, hi);                     % or set_row_bounds(i, lo, hi), set_cost(f)
[x, info] = mdl.solve();                           % from the previous active set
delete(mdl)
```

`H` symmetric, or one of its triangles; `H`, `A` full or sparse; an absent bound is `-Inf` or `Inf`, `[]` means none
of that kind; an equality row has `l(i) = u(i)`. `info`: `status`, `statuscode` (0 optimal, 1 primal infeasible, 2
dual infeasible, 3 iteration limit, 4 numerical difficulties, 5 reduced accuracy, 6 time limit), `obj`, `y` (the
rows' multipliers), `z` (the bounds' multipliers; `H x + f - A'y - z = 0`), `iter`, `time`, `errors`. By default a
strictly convex QP with `H` diagonal and only equality rows (at most 128) is tried first by Newton's method on its dual,
kept when it meets the tolerance; otherwise a small QP (or one whose set-up costs less than the interior-point method's estimated work) is solved by the dual
active-set method, with that work as its budget, and the interior-point method for QPs solves it when the budget runs out
or the active-set method does not end optimal; `opts.qpas = true` or `opts.qpipm = true` chooses. A QP that is not convex is refused with an error. A
`BriskQpModel` chooses its method for the stream of solves: the active-set method, each solve from the previous active
set, for a small QP and where eliminating the equality rows leaves a problem that the stream pays for; the
interior-point method otherwise, which keeps its setup between the solves and starts from the last solution
(`opts.qpas = true` or `opts.qpipm = true`: that method). A `BriskQpModel` whose QP has the form of a linear MPC problem
(the initial state's variables fixed by equality rows of one entry, the dynamics as equality rows, the cost and the
inequality rows stage by stage, in any order) recognizes it at its first solve and solves it through the MPC model below,
with its methods and warm starts, the result returned on the QP as given; this holds under the model's own choice of
method and with `opts.qpipm = true` (then by the stage-wise interior-point method), and a solve that does not reach the
tolerance that way is solved by the general method. `opts.qpmpc = 0` turns the recognition off.

### MPC problems given by their stages

```matlab
% stages k = 0..N-1 (states x_k, inputs u_k) and the end stage N (states only):
% min  sum_{k<N} 1/2 [x_k; u_k]'[Q_k S_k'; S_k R_k][x_k; u_k] + q_k'x_k + r_k'u_k + 1/2 x_N'Q_N x_N + q_N'x_N
%      + the soft constraints' costs
% s.t. x_{k+1} = A_k x_k + B_k u_k + b_k (k < N), x_0 given, xl_k <= x_k <= xu_k (k = 1..N),
%      ul_k <= u_k <= uu_k (k < N), gl_k <= C_k x_k + D_k u_k <= gu_k (k = 0..N, no D_N)
mdl = BriskMpcModel(N, nx, nu);                    % or BriskMpcModel(N, nx, nu, ng, opts)
mdl.set(field, value);                             % every stage that has the field
mdl.set(field, value, k);                          % stage k (0..N, numbered as above)
mdl.set_stages(field, values);                     % every stage that has the field, one value each
[u0, info] = mdl.solve(x0);                        % the step from x0: the input to apply now
v = mdl.get(field, k);                             % after a solve: 'u', 'x', 'sl', 'su', 'lam', 'pi' at stage k
delete(mdl)
```

`nx` has N+1 entries (or is one number for every stage), `nu` N entries (or one number), `ng` (the rows) N+1 entries,
one number or `[]`: the numbers of states, inputs and rows may change from stage to stage (A_k is nx_{k+1} x nx_k, B_k
nx_{k+1} x nu_k, S_k nu_k x nx_k, C_k ng_k x nx_k, D_k ng_k x nu_k; full matrices). The fields are `A`, `B`, `b`, `Q`,
`S`, `R`, `q`, `r`, `xl`, `xu`, `ul`, `uu`, `C`, `D`, `gl`, `gu`, `zl`, `zu`, `Zl`, `Zu`; every matrix and vector starts
at zero, every bound at `-Inf` or `Inf`, every constraint hard; the bounds of x_0 are not used, x_0 being given.
`mdl.set` without `k` sets the same value at every stage that has the field (stages 0 to N-1 for `A`, `B`, `b`, `S`,
`R`, `r`, `ul`, `uu`, `D`; 0 to N for the others), which then have the same size. `mdl.set_stages` sets a different
value at each of them in one call (a reference trajectory, bounds along the horizon, a time-varying model): a cell array
with one entry per stage, a matrix with one column per stage (a vector field), or one vector of the stages' values in
stage order (a matrix by columns; for a matrix field also the stages' matrices side by side or stacked in the third
dimension). A value whose shape does not fit (a transposed matrix, a matrix with one row per stage, a cell entry of
another shape) is refused with an error: it has the right number of entries and would otherwise be read in the wrong
order. A complete example (two carts, soft limits on the states, a set point and a moving reference):
`examples/mpc/mpc_example.m`. A soft side of a bound or a row has a slack s >= 0 that costs z s + 1/2 Z s^2: a
stage's weights `zl`, `zu` (linear) and `Zl`, `Zu` (quadratic), for the lower and the upper sides, are vectors over its
constraints in the order the bounds of x_k, the bounds of u_k, the rows, and a finite side is soft when one of its
weights is positive (with linear weights above the hard problem's multipliers, the solution is the hard problem's
whenever it is feasible). Given without `k`, the weights' entries of the states and the rows also serve the end stage,
which has no inputs.

`info`: `status` (`'OPTIMAL'`, `'PRIMAL INFEASIBLE'`, ...), `iterations`, `obj` (the objective of the problem above, the
terms in x_0 included), `errors`, `time`, `method` (the method that solved the step). `u0 = mdl.solve(x0)`, with one output, builds no
`info` (in a tight loop on a tiny problem the struct is a large part of a step: in Octave, 30 against 50 microseconds for
a step whose solve takes 4). `mdl.get` returns stage k's inputs
(`'u'`, k < N), states (`'x'`, k = 0..N: the predicted trajectory), slacks (`'sl'`, `'su'`, over its constraints in the
order of the weights, 0 where hard), multipliers of its constraints (`'lam'`, in that order: positive at a lower side,
negative at an upper one) or of its dynamics x_{k+1} - A_k x_k - B_k u_k = b_k (`'pi'`, k < N); `k = -2` returns the
values of every stage that has the field, stacked in stage order. Any field can be changed between two solves: the
vectors at little cost; a new matrix is condensed again (the stage-wise method takes it as it is); `Zl`, `Zu`, or a side
that becomes finite, infinite, soft or hard prepares the problem again.

Two methods solve it, each warm-started from the previous step: the active-set method on the condensed problem (the
states eliminated once, the dense QP in the inputs and slacks solved by the dual active-set method from the previous
step's active set) and the stage-wise interior-point method (the problem in all its variables, its Newton systems solved
stage by stage by the Riccati recursion, from the previous solution). By default BRISK chooses between them from an
estimate of their work, and revises the choice from the work and iterations of the warm solves (not from the clock: the
same data give the same results); `opts.active_set = true` asks for the active-set method on the condensed problem,
`false` for the stage-wise interior-point method. `opts.tol` (default 1e-8), `opts.maxit`, `opts.verbose`.

```matlab
dt = 0.1; N = 20;                          % a double integrator: x = (position, velocity), u = acceleration
A = [1 dt; 0 1]; B = [0.5*dt^2; dt];
mdl = BriskMpcModel(N, 2, 1);              % N stages, 2 states and 1 input at every stage
mdl.set('A', A); mdl.set('B', B);          % every stage
mdl.set('Q', diag([1 0.1])); mdl.set('R', 0.01);
mdl.set('Q', diag([10 1]), N);             % the terminal cost (stage N)
mdl.set('ul', -1); mdl.set('uu', 1);       % |u_k| <= 1, hard
mdl.set('xl', [-Inf; -0.8]); mdl.set('xu', [Inf; 0.8]);   % |velocity| <= 0.8, soft:
mdl.set('zl', [0 100 0]); mdl.set('zu', [0 100 0]);       % (x bounds, u bound)
x = [3; 0];
for step = 1:60                            % the closed loop
    [u0, info] = mdl.solve(x);             % the input to apply now
    x = A*x + B*u0;
end
xN = mdl.get('x', N);                      % the last step's predicted end state
delete(mdl);
```

### Options

```matlab
opts.verbose   = 0;          % 0 quiet (default), 1 the log (iterations and summary), 2 the diagnosis, 3 internals; the log ends with how to get
                             % more accuracy and a guaranteed bound, as fields of opts (opts.prec = 'dd', ...)
opts.acc       = 'high';     % 'low' | 'default' | 'high'  (1e-6 / 1e-8 / 1e-10)
opts.tol       = 1e-9;       % overrides acc
opts.maxit     = 200;
opts.timelimit = 3600;       % seconds
opts.threads   = 8;          % threads for this solve (0 or not set: automatic, every core; a later solve starts from automatic again)
opts.prec      = 'qd';       % high precision: 'dd', 'qd' or a number of digits (results returned as doubles;
                             % all the digits: command line with -x / -y / -z)
opts.mfipm     = 1;          % matrix-free interior-point method, for problems with a low-rank optimal side
opts.sym       = 'none';     % symmetry reduction: 'auto' (default) finds the sign and
                             % permutation symmetries of the data and uses them exactly; 'none' (or false) off
opts.symalg    = 0;          % block structure shared by all data matrices of a block (matrix-algebra splitting):
                             % -1 auto (default, blocks up to opts.symalgmax = 1000), 0 off, 1 every block
opts.chordal   = 0;          % chordal decomposition: -1 automatic (default), 0 off, 1 force
opts.nohsd     = true;       % a flag: true (or 1) sets it, false (or 0) leaves it out
opts.fom       = 1;          % first-order engine; opts.lralm = 1: low-rank ALM (experimental)
opts.bm        = 0;          % Burer-Monteiro solver: -1 automatic (default: one block of order >= 500 with a fixed
                             % diagonal, or one whose constraints fix single entries when the Schur complement
                             % does not fit), 0 off, 1 always
opts.returnx   = 0;          % X of a chordal-decomposed block: -1 returned unless its dense form
                             % exceeds 30% of the memory (default), 0 never (fastest), 1 always.
                             % Blocks that are not returned are empty; info.have_x says which case
opts.args      = '-nofr';    % raw command-line options (string or cell array)
```

Every option of the command line can be a field: `opts.<name> = value` gives
`-<name> value`, and an underscore in the name stands for a dash. The list with explanations is
[OPTIONS.md](../OPTIONS.md). An unknown field is an error, not silently ignored. Output files
(`opts.x`, `opts.y`, `opts.z`) are refused: the solution is returned.

The low-level gateway is `[y, X, Z, info] = brisk_mex(m, blocksizes, b, T, args)` or
`brisk_mex(filename, args)`, in BRISK's own convention: `min <C,X> s.t. <A_i,X> = b_i`,
`max b'y s.t. Z = C - sum y_i A_i psd`, with `C = -F_0`, `A_i = F_i`.

## Notes

- The data is handed to the solver through a temporary SDPA file in `$TMPDIR` (written
  with 17 significant digits, deleted after the solve); for large problems that costs a
  fraction of a second per million nonzeros.
- Ctrl-C does not interrupt a running solve; use `opts.timelimit`.
- An invalid option or an out-of-memory condition inside the solver raises a MATLAB error
  (`brisk:aborted`) instead of ending MATLAB; the memory of that aborted solve is not
  reclaimed until MATLAB is restarted (`clear mex` does not help).
- Tested with GNU Octave 8.4 on Linux (the MEX API), including a comparison with SeDuMi, with
  gcc/libgomp and with clang and the bundled OpenMP runtime (threaded solves, `clear mex`
  with the thread pool alive, reloads); the macOS build itself could not be run where this
  package was made — run `test_brisk` after building.
