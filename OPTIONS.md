# BRISK options

Every option of the command line can be set from every interface. This file has three parts:

1. how to pass options in each interface;
2. the options most users need, explained;
3. the full list, generated from the solver itself (`./brisk` without arguments prints it too).

Defaults are automatic choices, so most problems need no options at all.

## 1. Passing options

An option `-name value` of the command line is the key `name` with that value. A flag such as
`-nohsd` takes `true` (or `1`); `false` (or `0`) leaves it out. An underscore in a key stands
for a dash: `certify_y` is `-certify-y`.

| interface | example: chordal decomposition off, high accuracy, 60 s, 2 threads |
|---|---|
| command line | `./brisk problem.dat-s -chordal 0 -acc high -timelimit 60 -threads 2` |
| Python, low level | `brisk.solve_file("problem.dat-s", options={"chordal": 0, "acc": "high", "timelimit": 60, "threads": 2})` |
| Python, CVXPY | `prob.solve(solver=brisk.BRISK(), chordal=0, acc="high", timelimit=60, threads=2)` |
| Julia, JuMP | `set_attribute(model, "chordal", 0); set_attribute(model, "acc", "high")`; time limit and threads also through `set_time_limit_sec` and `MOI.NumberOfThreads()` |
| Julia, low level | `Brisk.solve_sdpa("problem.dat-s"; chordal = 0, acc = "high", timelimit = 60)` |
| MATLAB / Octave | `opts.chordal = 0; opts.acc = 'high'; opts.timelimit = 60; opts.threads = 2; brisk_sdpa('problem.dat-s', opts)` (same `opts` for `brisk_sedumi`) |

Further forms:
- Python's `options` also takes a list (`["-chordal", "0"]`) or a string (`"-chordal 0"`).
- CVXPY's `options=[...]` passes raw strings.
- MATLAB's `opts.args` takes a string or a cell array of raw options.

An unknown option or a bad value is an error ("unknown option ..."), never silently ignored.

Interface-specific settings, handled by the interface rather than the solver:

| interface | settings |
|---|---|
| Python | `verbose=` (low level), CVXPY's `verbose`, `form` (`"auto"`/`"kernel"`/`"image"`), `soc`, `write_sdpa`, `inaccurate_tol`, `bound` (`"p"`/`"d"`/`"pd"`; CVXPY: `"primal"`/`"dual"`/`"sos"`/`"both"`), `certify` (implied by `bound`) |
| Julia | `"output"` (`:julia`, `:stdout`, `:silent`), `"form"`, `"write_sdpa"`, `"bound"`, `set_silent` |
| MATLAB | `opts.verbose` (0 quiet, 1 summary, 2 iterations), `opts.bound` (`'p'`, `'d'`, `'pd'` or `'both'`, `'sos'`), `opts.sym` (also `true`/`false`) |

Output files (`-x`, `-y`, `-z`) and the stand-alone certificate checks (`-certify-x`,
`-certify-y`) belong to the command line. The interfaces return the solution in memory.

## 2. The options most users need

### Accuracy, limits, output

| option | meaning | default |
|---|---|---|
| `acc` | `low`, `default` or `high`: tolerance 1e-6 / 1e-8 / 1e-10 (with `fomrace` > 0 the first-order engine may run first at `low`) | `default` |
| `tol` | the tolerance itself (overrides `acc`) | 1e-8; unless `tol` or `acc` is given, a point within 1e-7 counts as optimal for the SDP solver, and the SOCP solver stops at 1e-7 when its last iterations need double-double arithmetic |
| `maxit` | iteration limit | 100 |
| `timelimit` | wall-clock limit in seconds | none |
| `threads` | OpenMP threads for this solve. A positive k forces k threads (no automatic reduction); 0 or absent is automatic: `OMP_NUM_THREADS`, else all cores within the container's CPU quota (cgroup `cpu.max`, Linux), problems too small for threads run on one, and on Linux the interior-point solve uses fewer while other processes occupy the cores it may use, more again when they are free (`BRISK_NOBUSY=1` keeps the count). The choice is for the solve only: a later solve in the same process (MATLAB, Python, Julia) starts again from the automatic count. The log states the count at its start and in the Summary: `Number of threads: k`, with `(forced by user)` or `(problem too small for MT)` when that is the reason. | automatic: `OMP_NUM_THREADS`, else all cores (within the container's CPU quota on Linux) |
| `q`, `v` | quiet, verbose (command line) | |
| `returnx` | library calls (MATLAB, Python, Julia): the dense X of a chordal-decomposed block is returned unless that needs more than 30% of the memory (`-1`), never (`0`; the point is verified on the cliques, fastest), always (`1`). A block that is not returned is empty (`None` in Python). | `-1` |

### Presolve

| option | meaning | default |
|---|---|---|
| `chordal` | chordal decomposition of sparse blocks: `-1` automatic (when it lowers the cost per iteration), `0` off, `1` force | `-1` |
| `cliquemax`, `chordalmin` | largest clique accepted; smallest block tried | 160; 100 |
| `sym` | exact symmetry reduction: `auto` (sign symmetries and permutation automorphisms found and used), `none`, or a file of generators | `auto` |
| `symmin` | apply the reduction only when it shrinks the problem by this factor: the constraints, Σn³ of the blocks, or (at most 4 SDP blocks, m ≤ 20,000) the estimated work m³/3 + 30 Σn³ | 1.5 |
| `symtime`, `symnodes` | the automatic search's budget: at least `symtime` and 1 % of the expected solve (up to 900 s), at most 15 % of it, counted in operations, not on the clock; the node cap | 20 s, 500 nodes |
| `symalg` | block structure shared by all the data matrices of an SDP block. The matrix *-algebra that C and the constraint matrices of the block generate is block-diagonalised numerically: the block splits into its components, and equal copies are kept once. This finds a symmetry group that leaves every constraint matrix unchanged (any such group, not only permutations, also in a rotated basis), commuting data (the block becomes an LP block) and hidden direct sums. It does not find a symmetry that maps the constraints onto each other; for permutations `sym` does that. −1 auto: blocks up to `symalgmax`, applied when the gain is ≥ `symmin`; an O(nnz) test first skips the blocks it proves irreducible. 0 off; 1 every block, any gain. `sym none` turns it off too. The gain counts the Schur assembly on the transformed (dense) data as well as the block algebra. | −1 |
| `symalgmax` | largest block `symalg −1` checks. The check costs one eigendecomposition and two n × n products: 0.2 s at n = 1000. | 1000 |
| `nofr` / `fr` | facial reduction off / whatever its depth | on (skipped at depth ≥ 2 when it saves little and rests on a certificate that holds only to a tolerance) |
| `frdual` | the duals of the constraints the facial reduction removed, when zero is not a dual of the problem as read (the problem has no strictly feasible point): they are rebuilt level by level from the reduction's certificates; when that fails, `0` they are returned as NaN, not being determined by the reduced problem (the dual's errors are measured on its face); `1` a second solve finds the dual of least violation on the problem as read with the optimal value held; `2` the rebuilt duals are returned as they are, at reduced accuracy. After the dual form, the same holds for the entries of X | `0` |
| `deprows` | remove the equality constraints that are linear combinations of others (found by a factorization of the matrix of inner products ⟨A_i, A_j⟩, each one verified in the data with its right-hand side; their dual values are 0; inconsistent right-hand sides are reported and nothing is removed): `1` on, `0` off | `1` |
| `freeelim` | eliminate split free variables (kernel-form SOS): `-1` auto, `0` off, `1` on | `-1` |
| `dualize` | solve the dual form when its Schur complement is at most half the size and the problem has an objective (not for a feasibility problem): `-1` auto, `0` off, `1` force | `-1` |
| `tracebound` | trace bound with the free elimination | `-1` auto |

### Method

| option | meaning | default |
|---|---|---|
| `hsd` / `nohsd` | force / forbid the homogeneous self-dual embedding | automatic, each method the other's fallback |
| `hsdx0` | the self-dual embedding's primal start scaled by this factor; when the embedding ends above 1e-5 with its primal iterate at least 10 times its start's size (Frobenius norm), the second solve is the embedding again with its start at that size (the advice names the factor) | as computed |
| `hsdfirst` | automatic order: `1` the embedding first where it is cheap: its extra dense work 12·Σn³ is at most m³/3 (`hsdfirstc` 12), or at most half of m³/3 plus the estimated work of the Schur assembly (`hsdfirstasm` 0.5: problems whose iteration is mostly assembly), or the problem is tiny | 1 |
| `dir` | search direction `auto`, `hkm`, `nt` | `auto` |
| `hsddir` | direction inside the embedding: `0` HKM, `1` NT; automatic: NT on moment relaxations as given (the largest block a moment matrix, localizing blocks, no LP part, free variables or symmetry reduction; with the centred start `init 3`) and on the chordal moment form, HKM otherwise | automatic |
| `init` | starting point: `0` SDPT3-style, `1` least squares with a shift, `2` with balancing, `3` the centred start X = 0.3 I, Z = I, y = 0 | `1`; `3` on moment relaxations |
| `zsparse`, `zsparsefill` | HKM direction: an SDP block of order ≥ `zsparse` whose dual matrix Z keeps a sparse pattern (max-cut, box-QP, structural design) gets Z⁻¹, its products and the dual step length from a sparse Cholesky factor of Z when that factor has at most `zsparsefill` n² nonzeros; X stays dense; `zsparse 0` off | 200; 0.1 |
| `cls` | entry-class route of the Schur assembly: a block whose entries fall into classes with the same coefficients in the same constraints (localizing matrices of moment relaxations) is assembled from the much smaller Schur complement of its classes: `-1` auto, `0` off, `1` force | `-1` |
| `dual` | sparse dual-scaling method (falls back to the primal-dual method unless certified) | off |
| `fom` | first-order engine: `-1` automatic (dense Schur complement does not fit), `0` off, `1` force | `-1` |
| `fombound` | constraints g X_ij + a s = b whose extra variable s ≥ 0 appears in no other constraint and has no cost are bounds on single entries of X (doubly nonnegative programs: k-means and theta-plus relaxations): the first-order engine solves the problem without them, with the bounds as a cone of their own on X; when at least half the constraints are such bounds and there are 4,000 or more, it runs *first* (not at `acc high`), within an iteration cap of about twice the interior-point method's estimated time, and the interior-point method follows if it misses the tolerance; `0` off | 1 |
| `fomfirst` | the first-order engine *first*, at the default tolerance or looser (not `acc high`), on problems with at most 64 SDP blocks, one of order ≥ 200, a sparse Gram matrix A A', constraints that barely overlap and at least 99 % of them fixing a single entry of X (theta problems, matrix completion; a few dense rows such as the trace allowed), when the interior-point work is estimated at 20 s or more from the sizes (the same on every host); the matrix-free attempt is not made before it; it hands over to the interior-point method when its projected work exceeds that method's in two windows of 50 iterations in a row, unless its DIMACS errors are at most 1e-6 (the result kept at reduced accuracy, the log names `fomfirst 0`) or at most 1e-5 with the interior-point estimate above twice its work so far; `0` off | `1` |
| `fomrace` | at tolerance ≥ 1e-6 (`acc low`): share of the estimated interior-point time the first-order engine gets *first* on few-large-dense-block problems with a sparse Gram matrix A A' (theta-type; interior-point estimate ≥ 20 s); the interior-point method follows if it misses the tolerance; `0` off (the default since 19 October 2026: it lost wherever it ran on the sets) | 0 |
| `mfipm` | matrix-free interior-point method (problems with a low-rank optimal side); `2` the hybrid: matrix-free while its CG is cheap (merit > `mfhand` 1e-3, under `mfhandcg` 600 CG steps an iteration), then the interior-point method with the factored Schur complement from that iterate | 0 |
| `mftry` | the matrix-free interior-point method *first*, automatically, on problems with one to four dense blocks of order ≥ 100 that the presolve leaves unchanged (not moment relaxations with localizing blocks) and whose Schur factorization is estimated at 3.5 matrix-free solves or more (at one or more when every constraint has an entry in an LP block and each LP variable is in one constraint at most); the attempt is limited in work (CG steps a solve worth a sixth of a factorization, and stopped earlier when the steps of a solve grow geometrically; a quarter of the solve with the factored Schur complement in all), and the interior-point method with the factored Schur complement follows unless it ends OPTIMAL (from the attempt's best iterate between merits 1e-3 and 1e-5, if it got below 1e-3); also when the Schur complement does not fit (the first-order engine follows then); `0` off | `1` |
| `lralm` | low-rank augmented Lagrangian (experimental; very large sparse SDPs such as AC-OPF) | 0 |
| `bm` | the Burer-Monteiro solver (X = R Rᵀ, nothing of size n² formed): `1` always, `0` never, `-1` automatically for one block of order n ≥ 500 whose constraints fix its diagonal (max-cut and its relatives; stopped on a certified bound, the interior-point method if it misses), or for one block whose constraints each fix one entry (matrix completion) when the dense Schur complement does not fit in memory (the first-order engine if it misses) | -1 |
| `blkscale` | diagonal congruence scaling of the semidefinite blocks (X = D X' D, D from the data): `2` by the size of the data at each index, `1` by Ruiz iterations; `-2`, `-1` the same only on blocks whose factors spread by 4 or more; `0` off | 0 |
| `crossover` | SDP crossover after the solve: `0` off, `1` on, `-1` when cheap | 0 |

### The end of the solve: best iterate, endgame, polishing

After the iterations the interior-point method can change the point it returns. Each step is
kept only if it lowers the largest DIMACS error, and each prints a line (`-v`, the default
verbosity of the command line). All are flags: `true` or `1` turns the step off (`0` or `false`
leaves the flag out, so the step stays on).

| step (log line) | what it does | off with |
|---|---|---|
| `returning best iterate (iteration k)` | the iterate with the smallest error is kept and returned, not the last one | `nopolish` |
| `HSD: polish probe …`, `polishing: score … (the probe's candidate)` | during the iterations of the embedding: the primal residual of the iterate corrected in the metric of the last iteration with the Schur factor at hand (NT direction), else its Euclidean polish; the solve stops when the corrected point meets the tolerance | `nopolish` |
| `restoring the primal feasibility …`, `square-root-metric polishing: …` | a point that missed the tolerance in its primal residual: X ← X^½ (I + W) X^½ with W chosen so that A(X) = b (X stays positive semidefinite, the complementarity stays), from the iterate with the smallest dual residual and complementarity, during the iterations and at the end | `nopolishr` (or `nopolish`) |
| `dd k pinf …`, `high-precision endgame: …` | a small problem (m ≤ 1,200, the blocks within the memory) that ends short of the tolerance is continued in double-double arithmetic within a work budget | `nodd` |
| `augmented-system end phase: polished … against …, kept` | where the double-double endgame is skipped (too many constraints, blocks too large for the memory, or fewer than three of its iterations within its budget): a few interior-point iterations whose Newton system is solved in its augmented form (MINRES with the factored Schur complement as the preconditioner), which keeps the primal equations that the Schur complement formed in double precision loses at a degenerate optimum; within the same budget (`ddfactor`), kept only if it ends better after the polish | `nodd` |
| `X-metric polishing: …` | the returned point corrected in the metric of X (X stays positive definite); also tried as a probe during the iterations | `nopolishx` (or `nopolish`) |
| `polishing: score … (Gram CG residual …)` | the Euclidean projection onto A(X) = b, when the steps above leave the point above the tolerance | `nopolish` |

To get the interior-point iterate as it is: `nopolish`, `nopolishx` and `nodd`. Command line:
`-nopolish -nopolishx -nodd`; JuMP: `set_attribute(model, "nopolish", true)` and the same for
the other two; Python: `nopolish=True, nopolishx=True, nodd=True`; MATLAB: `opts.nopolish = 1`.
A correction that is accepted lowers the errors of the presolved problem; the errors printed at
the end are those of the problem as read.

### Linear and second-order cone programs (SeDuMi format)

| option | meaning | default |
|---|---|---|
| `socpsolver` | `1`: a problem in SeDuMi form (a `.mat` file, `solve_sedumi`, `brisk_sedumi`, a CVXPY or JuMP model) without semidefinite blocks is solved by the SOCP solver, and so is a problem whose semidefinite blocks are all of order 1 or 2 or have arrow data (a block of order 2 as a second-order cone of dimension 3); `0`: by the semidefinite solver, with the second-order cones as arrow blocks. The semidefinite solver is also used whenever one of `prec`, `bound`, `certify`, `fom`, `mfipm`, `lralm` is given. | 1 |
| `soc` | `1`: semidefinite blocks whose data are arrow matrices (the second-order cones of a problem with semidefinite blocks, and norm constraints written as matrix inequalities) are solved as second-order cones in the self-dual embedding, O(q) work per cone of dimension q instead of O(q³); `0`: as semidefinite blocks. A solve with cones that ends worse than reduced accuracy is repeated with them as semidefinite blocks. | 1 |
| `socmin` | the smallest order of an arrow block that `soc` solves as a cone | 3 |

The SOCP solver takes `tol`, `acc` (low 1e-6, default 1e-8, high 1e-10; by default the tolerance is 1e-7 when the last
iterations need double-double arithmetic, while a `tol` or `acc` given is reached as given), `maxit`, `timelimit`,
`threads`, `q`, `v`, and on the command line `-x`, `-y`, `-z` (x, y and z = c − A'y, one value
per line). Its statuses are those of the semidefinite solver (OPTIMAL, SOLVED TO REDUCED
ACCURACY, PRIMAL/DUAL INFEASIBLE with a certificate, …).

### High precision

| option | meaning | default |
|---|---|---|
| `prec` | `dd` (double-double, about 32 digits), `qd` (quad-double, about 64 digits) or a number of decimal digits (variable precision). The interior-point method runs in that precision; with `fom = 1` the augmented Lagrangian / semismooth Newton method, with `lralm = 1` the low-rank augmented Lagrangian method. The data of a file are read exactly as written. Blocks whose data are block diagonal after a permutation are split; the reductions of the double solver are applied to the data in the working precision (sign and permutation symmetry with the group verified entry by entry, the block diagonalisation of the data, the chordal decomposition where the banded factorization can use it; governed by `sym`, `symalg`, `chordal` as in double; not with `bound`, `fom`, `lralm`); a presolve in the working precision removes split free variables and simple faces; the solve starts from a double solve by the default method; the result and its errors are those of the problem as read. | off |
| `hpext` | interior-point method: when the precision is exhausted short of the tolerance, the solve continues in the next precision (dd, qd, then more bits), at most this many times and while that gains a digit; 0: off. The tolerance and the digits returned stay those of `prec` | 2 |
| `hptol` | tolerance of the high-precision solve | the solve aims at 1e-24 (dd), 1e-48 (qd), 1e-77 (100 digits) and a result within 1e-19, 1e-38, 1e-62 counts as optimal; `fom` / `lralm` aim at the latter |

Problems without an interior that the presolve does not reduce reach about half the digits
of a precision; the extension levels (`hpext`) then continue in the next one. The status
`PRECISION LIMIT` means that the solve ended above the tolerance all the same.
The command line prints the objective with all digits and `-x`, `-y`, `-z` write them; in
Python `brisk.hp_solution()` and in Julia `Brisk.hp_solution()` return the solution with all
digits (the usual result holds it rounded to doubles).

### Bounds and certificates

| option | meaning | default |
|---|---|---|
| `bound` | guaranteed bounds on the optimal value, beside the solution: `p` from a feasible X (an upper bound <C,X>), `d` from a feasible y (a lower bound b'y), `pd` both in one solve. The returned point, its status and `-x` / `-y` stay the solve's own; each certificate is checked rigorously on the problem as read and only a certified one is a bound. Python and Julia: `Result.bounds` (per side, with the certificate); MATLAB: `info.bounds.p`, `info.bounds.d`; CVXPY and JuMP: `bound = "primal"`, `"dual"`, `"sos"` or `"both"` | off |
| `certify` | the rigorous check of a certificate (interval arithmetic, directed rounding, a verified λmin); implied by `bound`, accepted for compatibility | implied |
| `boundx`, `boundy` | command line: write the certificate X of side p, the y of side d (the `-x` / `-y` formats) | – |
| `boundprior` | when a certificate has no eigenvalue margin (the other side has no interior): a rigorous bound from a-priori bounds of the other side found from the problem (y bounded through Z(y) ⪰ 0, including pairs y_a ± y_b written by the symmetry reduction; the diagonal of X through equations with positive diagonal entries); `0` off; `2` that bound first, on the returned point, and a certificate only when it fails (cheaper where the a-priori bounds exist, the bound weaker by about |λmin| times the a-priori bound; the certificate returned is the returned point) | 1 |
| `boundprec` | the λmin checks of the bound mode beyond double when only their rounding allowance fails them: `-1` automatic (192 bits, then 384), `0` double only, a number ≥ 128 that many bits | -1 |
| `bound` with `prec` | the certificate is built and checked in high precision on the problem as read; the rigorous bound has all the digits of `prec`, and the certificate is returned (and written by `-boundx` / `-boundy`) with all the digits of its check; `-x` / `-y` write the solution with the digits of `prec`. `-certify-x` / `-certify-y` with `prec` check a given certificate | – |
| `boundtol`, `boundmargin` | residual and eigenvalue margin required of a certificate | 1e-10, 1e-13 |


### Linear programs from MPS files

| option | meaning | default |
|---|---|---|
| `lppresolve` | `0` none; `1` rows and columns (empty, singleton, redundant, forcing rows; fixed and empty columns; dual fixing; linearly dependent equality rows); `2` also the substitutions: costless one-direction columns, free column singletons, opposite column pairs as free variables, implied upper bounds dropped, the eliminator (implied free columns through their equality rows); `3` with `lpmethod` 1, first parallel rows and columns, doubleton equations and slack columns, then as `2` | 3 |
| `lpmethod` | not given: an optimal basic solution is returned (below 1,000 nonzeros or for a network matrix the dual simplex method alone; otherwise as `5`: the dual simplex method and the LP interior-point method followed by a crossover to an optimal basic solution, the first to finish giving the result; it can then differ from run to run; `-threads 1` gives the same result every run; when the memory left does not hold both methods at once, the dual simplex method runs first and briefly, then the interior-point method alone); with `-crossover 0`: the LP interior-point method without a crossover and, with two threads or more, the dual simplex method beside it on one thread (on a problem with many more rows than columns and four threads or more (five elsewhere than on Linux), two dual simplex methods, one on the problem and one on its dual; a result at reduced accuracy waits for the dual simplex method at most twice the time taken); `1` the LP interior-point method alone (bounds as bounds, normal equations; no crossover unless `-crossover 1`; when it stops near the optimum its point goes to the crossover; the SOCP solver takes over when it gives up and the crossover cannot finish), `0` the SOCP solver directly (also for an LP given in SeDuMi form, from CVXPY or JuMP, which otherwise takes the route of the same LP given as a file), `2`-`5` the simplex method, `4` and `5` with a crossover to an optimal basic solution (see the full list) | not given |
| `crossover` | a linear program: the crossover from the interior-point method's solution to an optimal basic solution, wherever the interior-point method is used: `1` on, `0` off (the interior-point method's solution is returned: optimal, but not necessarily basic). For an SDP it is the SDP solver's crossover (see the full list) | `1` for a linear program, except with `lpmethod 1` (off unless given) |
| `lpcorr` | the interior-point method's centrality correctors per iteration (`lpmethod` 1, 4 and 5) | 0–3 from the cost of a factorization against a solve (flop ratio above 10, 30, 50) |

Also `tol` (1e-8), `maxit` (200), `timelimit`, `q`, `v`, and `-x file` (x of the problem as read).
The mfipm options `mfproj` (0: no projection of the primal direction; 1: the earlier scheme)
and `mfeta` (0.1: CG runs until its residual is this fraction of the primal infeasibility)
belong to `mfipm`.

### Quadratic programs solved step after step: the QP model and the MPC model

The QP model (C `brisk_qp_create`; Python `brisk.QpModel`, MATLAB/Octave `BriskQpModel`, Julia `Brisk.QpModel`, the JuMP
wrapper) and the MPC model (C `brisk_mpc_create`; Python `brisk.MpcModel`, MATLAB/Octave `BriskMpcModel`, Julia
`Brisk.MpcModel`) take their options when they are made. The QP model's method: `qpas` (the C model's default), `qpipm`,
`qpauto` (the default of the Python, MATLAB, Julia and JuMP models); also `tol`, `maxit`, `timelimit`, `threads`, `q`,
`v`, `vv`.

| option | meaning | default |
|---|---|---|
| `qpmpc` | QP model: `1` a QP in the form of a linear MPC problem (the initial state fixed by equality rows of one entry, the dynamics as equality rows, the cost and the inequality rows stage by stage, in any order) is solved through the MPC model when the model's method is `qpauto` or `qpipm` (then the stage-wise method), x and the multipliers returned on the QP as given; a step it does not solve within the tolerance goes to the general method, and after three such steps in a row, or a failure of the MPC model, the model keeps the general method; `0` never | 1 |
| `qpmodelpresolve` | QP model, the interior-point method's presolve scans (doubleton equality rows, columns of cost zero between two inequality rows, parallel rows) on its re-solves: `0` at the first solve only, `1` again only when they may find something new (they found something last time, or the matrices, which rows are equalities, which costs are zero or which bounds are finite or fixed changed), `2` at every solve | 1 |
| `mpcas`, `mpcipm` | MPC model: the condensed active-set method (the states eliminated once, each step from the previous active set) / the stage-wise interior-point method (the Riccati recursion); neither: the automatic choice by the work of a warm step. Python and Julia `active_set=True` / `False`, MATLAB `opts.active_set` | automatic |
| `tol` | MPC model: the tolerance of a step | 1e-8 |
| `maxit` | MPC model: the iteration limit of a step | the stage-wise method 100; the condensed route the QP solver's |
| `timelimit` | MPC model: the time limit of a step, in seconds | none |
| `q`, `v`, `vv` | MPC model: silent, the methods' logs, more | `q` |
| `mpcgaprel` | MPC model: the stop on the duality gap relative to the objective (accepted; the default) | on |

The MPC model takes no other option: with any other, it is not made (NULL in C). `tol`, `maxit` and `timelimit` also
reach the condensed route's QP model.

## 3. Full list

Generated by `tools/gen_options_md.sh` from `./brisk` (do not edit by hand).

<!-- BEGIN GENERATED -->
```text
usage: brisk problem.dat-s [options]      (an SDPA sparse file)
       brisk problem.mat [options]        (SeDuMi format: a MAT-file with A (or At), b, c, K;
                                           K.f, K.l, K.q, K.r, K.s; MAT versions 5 to 7)
       brisk problem.mps [options]        (a linear program: MPS, free or fixed format; problem.mps.gz is read through gzip)
       brisk problem.cbf[.gz] [options]   (CBF, the format of CBLIB: linear and second-order cones;
                                           integer variables are relaxed; -x <file> writes x in the
                                           file's own variables, one value per line)
       brisk problem.qps [options]        (a convex quadratic program: an MPS file with a QUADOBJ,
                                           QMATRIX or QSECTION section; QCMATRIX: quadratic constraints)
A convex QP read from a QPS file is solved by the QP solver: first by the dual active-set method of
Goldfarb and Idnani when it is small or when its set-up costs less than the interior-point method's
estimated work (which is then its budget; the quadratic term may be semidefinite), then, when the budget
runs out or it does not end optimal, by the QP interior-point method (-qpas, -qpipm: that method). A
strictly convex QP with a diagonal quadratic term and only equality rows (at most 128) is tried first by
Newton's method on its dual, its point kept when it meets the tolerance. A
convex QCQP is solved by the SOCP solver, each quadratic
constraint a second-order cone, and its point polished to the QCQP's own optimality conditions. A QP
that is not convex is refused. Their options: -qpas, -qpipm, -tol, -maxit, -timelimit, -threads,
-x <file> (x, one value per line), -q, -v.
A linear program read from an MPS file is presolved and solved, by default to an optimal basic
solution, by the dual simplex method and the LP interior-point method (bounds kept as bounds, normal
equations) followed by a crossover; the SOCP solver takes over when the interior-point method gives up
and the crossover cannot finish (infeasible or unbounded problems: it returns the certificates). Its options: -tol, -maxit,
-timelimit, -q, -v, -x <file> (x of the problem as read, one value per line), and
  -lppresolve <k>  0 none, 1 rows and columns (fixed, singleton, redundant, forcing, dual fixing;
                   linearly dependent equality rows),
                   2 also substitutions: free column singletons, opposite column pairs, implied free
                   columns by their equality rows; 3 (default) with -lpmethod 1, first parallel rows
                   and columns, doubleton equations and slack columns, then as 2
  -lpmethod <k>    not given (default): an optimal basic solution is returned. Below 1,000 nonzeros, or
                   when the matrix is a network matrix (every column at most two entries, each +-1), the dual
                   simplex method alone; otherwise as 5 below: the dual simplex method and the interior-point
                   method followed by a crossover to an optimal basic solution. With -crossover 0 the default
                   is the LP interior-point method without a crossover and, with two threads or more, the
                   dual simplex method beside it on one thread (on a problem with many more rows than columns
                   and four threads or more, a second one at a low priority, on the problem's dual and on the problem
                   itself; five threads elsewhere than on Linux);
                   the first to end with a result gives it, which
                   can then differ from run to run (-threads 1: the interior-point method alone, the same result
                   every run); a result at reduced accuracy waits for the dual simplex method at most twice the
                   time taken; 1 the LP interior-point method alone (no crossover unless -crossover 1), 0 the SOCP solver directly (also for an
                   LP given in SeDuMi form, from CVXPY or JuMP, which otherwise takes the route of the same LP given as a file),
                   2 the dual simplex method, 3 the primal simplex method, 4 the interior-point method
                   followed by a crossover, 5 chosen automatically between 2 and 4 (2-5: an optimal basic solution;
                   with 5 and two threads or more, 2 and 4 run at the same time and the first to finish gives
                   the result, which can then differ from run to run; -threads 1 gives the same result every run;
                   when the memory left does not hold both methods at once, 2 runs first and briefly, then 4 alone)
  -crossover <k>   for a linear program: the crossover from the interior-point method's solution to an
                   optimal basic solution, wherever the interior-point method is used: 1 on (the default, and
                   with -lpmethod 4 and 5; with -lpmethod 1 it is off unless -crossover 1 is given), 0 off (the
                   interior-point method's solution is returned: optimal, but not necessarily basic)
  -lpcorr <k>      the interior-point method's centrality correctors per iteration (-lpmethod 1, 4
                   and 5; default: 0-3 from the cost of a factorization against a solve)
A problem in SeDuMi format without semidefinite blocks (a linear or second-order cone program)
is solved by the SOCP solver: its options are -tol, -acc, -maxit, -timelimit, -q,
-v, and -x, -y, -z (x, y and z = c - A'y of the SeDuMi form, one value per line). With
semidefinite blocks, or with -socpsolver 0, -prec, -bound, -fom, -mfipm, -lralm, the problem
goes to the semidefinite solver (second-order cones as arrow blocks, which its self-dual embedding
solves as second-order cones again: -soc) with all the options below. A problem whose semidefinite
blocks are all of order 1 or 2 or have arrow data (an SOCP written in semidefinite form) is again
solved by the SOCP solver, a block of order 2 as a second-order cone of dimension 3 (-socpsolver 0: not).
output
  -q | -v          quiet | the diagnosis: every step of the solver (the default log shows the problem, the
                   presolve's changes, the method, one line per iteration and the Summary)
                   (Ctrl-C: stop and return the current point; twice: abort)
  -y <file>        write y (SDPA primal x = -y), one value per line, original numbering
  -x <file>        write X of the original problem (SDPA sparse-like: block i j value, upper triangle)
  -z <file>        write Z = C - A'y of the original problem, same format
                   (a CBF file of an LP or SOCP: -x one value per variable, -y one multiplier per constraint,
                   -z = c - A'y one value per variable, CBF's dual; a maximized file: y and z negated)
termination
  -acc <level>     accuracy: low (tol 1e-6), default (1e-8) or high (1e-10). low also scales the
                   re-solve thresholds (10 tol, 100 tol after the embedding) and the reduced-
                   accuracy class (100 tol); high keeps the default ones. -tol/-retryacc override it.
                   For a second-order cone program, at 1e-6 or looser the solve also stops at the limit
                   of double precision (reduced accuracy, the best point); at default and high it goes on,
                   on the normal equations when every free variable was substituted away, otherwise in
                   double-double arithmetic
  -tol <t>         relative gap / infeasibility tolerance (1e-8; unless -tol or -acc is given, a point within 1e-7
                   counts as optimal for the SDP solver, and the SOCP solver stops at 1e-7 when its last iterations
                   need double-double arithmetic); a looser one moves the re-solve and reduced-accuracy
                   thresholds with it (10 t and 100 t). For the simplex methods of a linear
                   program: the feasibility and optimality tolerances on the scaled problem (1e-6)
  -maxit <k>       iteration limit (100); below 100 it is the run's budget: no re-solve after it
  -timelimit <s>   wall-clock limit in seconds (0 = none)
  -bound p|d|pd    also return GUARANTEED bounds on the optimal value, on the sides asked for:
                   p: a feasible X of (P) (A(X) = b to -boundtol, X > 0 with a margin), <C,X> an
                   upper bound on the optimal value even when the solve does not converge; d: a
                   feasible y (Z = C - A'y > 0 verified), b'y a lower bound; pd: both, in one
                   solve. (P) is the SDPA dual (min <C,X>, C = -F0): SOS certificates from
                   SeDuMi/GloptiPoly are -bound p; relaxations of minimisation problems take the
                   lower bound from -bound d. Each certificate is checked rigorously on the
                   problem as read; only a certified one is a bound. The returned point, its
                   status and -x / -y stay the solve's own (-boundx / -boundy write the
                   certificates). Only the sides asked for are evaluated. See README (bound mode).
  -boundx <f>      with -bound p or pd: write the certificate X (the -x format)
  -boundy <f>      with -bound d or pd: write the certificate y (the -y format)
  -boundanchor <f> with -bound d: a y (the -y format, as read) whose Z = C - A'y is positive
                   definite, e.g. from a solve of the problem with the largest margin; a
                   candidate whose Z is not positive semidefinite is blended with it
  -boundtol <t>    relative residual required of a -bound p certificate (1e-10)
  -boundmargin <e> eigenvalue margin of the certificate, relative to 1 + max diagonal; at least
                   8 n^2 u per block of order n, what a rigorous check needs (1e-13)
  -boundtrack <t>  residual below which iterates are tracked as candidates (100 x -boundtol)
  -boundprec <k>   the lambda_min checks of the bound mode beyond double, when only their rounding
                   allowance fails them (about n^2 u on a unit diagonal): -1 automatic (192 bits,
                   then 384), 0 double only, > 0 that many bits (mpx arithmetic, a-priori error bounds)
  -boundprior <k>  when a certificate has no margin (the other side without an interior): a rigorous
                   bound from a-priori bounds of the other side found from the problem (1, the
                   default; 0 off): y bounded through Z(y) >= 0 (moment relaxations with a ball or
                   box constraint), the diagonal of X through equations of positive diagonal entries;
                   2: that bound first, on the returned point, and a certificate only when there is
                   none (cheaper where the a-priori bounds exist; the bound is weaker by about
                   |lambda_min| times the a-priori bound, the certificate is the returned point)
  -certify         (implied by -bound) the rigorous check of a certificate on the problem as
                   read: the file's decimals enclosed in intervals, directed rounding, a
                   verified lambda_min; the rigorous bound is printed
  -certify-x <f>   no solve: rigorously check the X in f (-x format: block i j value) as a
  -certify-y <f>   ... p certificate, or the y in f (-y format) as a d certificate; exit code 0
                   when certified, 20 when not (certificates of any solver in these formats)
  -stallwin <k>    non-improving iterations tolerated once below 1e-6 (5)
high precision
  -prec <p>        solve in high precision: dd (double-double, about 32 digits), qd (quad-double,
                   about 64 digits) or a number of decimal digits (variable precision; up to 31
                   digits is dd, up to 63 qd; the tolerance is limited to 1e-290, the measured
                   errors being double-precision numbers). The data are read exactly as written in the file.
                   Blocks whose data are block diagonal after a permutation are split. The
                   reductions of the double solver are applied to the data in the working
                   precision: sign and permutation symmetry (the group verified entry by entry),
                   the block diagonalisation of the data (-symalg), the chordal decomposition
                   where the banded factorization can use it (not with -bound, -fom, -lralm). A
                   presolve in the working precision plus guard digits removes split free
                   variables and simple faces (rank-one, diagonal, LP certificates); the result
                   and its errors are those of the problem as read. The solve starts from a
                   double solve by the default method and goes up a ladder dd -> qd -> variable
                   precision; the interior-point method ends quadratically (centring steps, then
                   one long step per level). With -fom 1 the augmented Lagrangian / semismooth
                   Newton method runs in high precision instead, with -lralm 1 the low-rank
                   (X = R R') augmented Lagrangian method. -x/-y/-z write all the digits.
                   Status PRECISION LIMIT: the accuracy the precision reaches on the problem
                   With -bound p|d|pd the certificate of each side is built in high precision on
                   the problem as read and checked rigorously (in the precision of -prec plus guard
                   limbs, with a-priori error bounds of the arithmetic); the rigorous bound is
                   printed with all digits, and -boundx / -boundy write the certificates with all
                   the digits of their check (-x / -y: the solution, with the digits of -prec).
                   -certify-x / -certify-y with -prec check a given certificate
                   the same way (p needs an interior of (P), d one of (D))
  -hpext <k>       interior-point method: when the precision is exhausted short of the tolerance
                   (problems without an interior that the presolve does not reduce reach about
                   half the digits), the solve continues in the next precision (dd -> qd -> more
                   bits), at most k times and while that gains a digit (2; 0: off). The tolerance
                   and the digits written stay those of -prec
  -hptol <t>       tolerance of the high-precision solve. Default: the solve aims at 2^(-0.75 bits)
                   (1e-24 for dd, 1e-48 for qd, 1e-77 for 100 digits) and a result within
                   2^(-0.6 bits) (1e-19, 1e-38, 1e-62) counts as OPTIMAL; -fom / -lralm aim at the latter
method
  -socpsolver 0    a problem in SeDuMi format without semidefinite blocks, or one whose semidefinite
                   blocks are all of order 1 or 2 or have arrow data: by the semidefinite solver
                   (second-order cones as arrow blocks) instead of the SOCP solver (default 1)
  -socpfr <k>      facial reduction in the SOCP solver (LPs and SOCPs it solves): 0 none (a solve that
                   fails because the problem has no strictly feasible point says so in the Summary); 1 the
                   face of the feasible set that such a solve shows (variables zero and cones on one ray in
                   every feasible point) is solved again and its result returned; 2 also the faces single
                   constraints prove (a row whose terms are all of one sign with right-hand side 0),
                   removed before the solve (default 2)
  -dual            dual-scaling method (DSDP-style: potential reduction, correctors, verified
                   certificates); falls back to the primal-dual method unless certified
  -hsd | -nohsd    force | forbid the self-dual embedding (default: automatic - the embedding first
                   on most problems, the infeasible start first on large dense blocks with a cheap
                   Schur complement; each method is the other's fallback)
  -hsdfirst <0|1>  automatic method: the embedding first when its extra dense work is small or the
                   problem tiny (1; 0: the infeasible start first); many split free pairs and the chordal moment
                   form use the embedding either way
  -hsdfirstc <c>   ... i.e. when c * sum n^3 <= m^3/3 (12),
  -hsdfirstasm <f> ... or <= f * (m^3/3 + the estimated work of the Schur assembly) (0.5; 0: off)
  -stdslow <k>     infeasible-start method: stop for the retry when the best score has not halved in k iterations (10; 0 off)
  -hsdx0 <f>       the self-dual embedding's primal start scaled by f (default: as computed). When the embedding
                   ends above 1e-5 with its primal iterate at least 10 times its start's size (Frobenius norm), the
                   second solve is the embedding again with its start at that size (the log names the factor)
  -retryacc <a>    retry with the embedding only if the first result is worse than a (1e-7)
  -warm <l>        re-solve from l x (first point) + (1 - l) x (standard start) (0 = off; measured slower)
  -dir auto|hkm|nt search direction of the interior-point method, with either start (auto;
                   -hsddir sets the self-dual embedding's alone)
  -zsparse <n>     HKM direction: blocks of order >= n whose dual matrix Z keeps a sparse
                   pattern (max-cut, structural designs) use a sparse Cholesky factor of Z for
                   Z^{-1}, its products and the dual step length; X stays dense (200; 0 off)
  -zsparsefill <f> ... when the factor has at most f n^2 nonzeros (0.1)
  -ntfast <k>      NT: form dX on the pattern of dZ (1) or by dense transforms (0, default)
  -nodd            no double-double endgame (nor the end phase on the augmented Newton system)
  -ddfactor <f>    endgame work budget as a multiple of the solve's work (1.0); also the time of the end
                   phase on the augmented Newton system, where the double-double endgame is too large
  -ddminwork <w>   ... but at least this many flop-equivalents (1e11)
  -ddmaxm <k>      size limit for the endgame (1200)
  -ddmaxn2 <s>     ... and the largest sum of the squares of the block orders (0: from the memory limit)
  -ddit <k>        endgame iteration limit (40)
  -nopolish        no polishing: the last iterate is returned as it is (not the best one), without
                   the corrections at the end and the polish probes of the embedding (-nopolishx:
                   also the X-metric probe; -nodd: also the double-double endgame)
  -crossover <k>   for an SDP: a crossover after the solve (Newton on the rank-revealed KKT system; kept only if
                   the errors on the original data fall): 0 off (default), 1 on, -1 when cheap
presolve
  -nofr            no facial-reduction presolve
  -frdepth <k>     facial reduction cut at depth k: the reductions resting on k earlier ones are not made
                   (default: no limit; 0: none, as -nofr); a shallower reduction keeps more of the dual (the
                   multipliers, e.g. the moments of a moment relaxation) recoverable
  -fr              facial reduction whatever its depth (default: skipped when of depth >= 2, saving < frgain
                   and resting on a certificate that holds only to a tolerance)
  -frgain <g>      per-iteration saving that justifies a facial reduction of depth >= 2 resting on a
                   certificate that holds only to a tolerance (4)
  -lpface <k>      search, by linear programs, for faces of the feasible set hidden behind free variables, at
                   most k levels (each level removes what the one before found and searches again; -1: until a
                   level finds nothing), and report them in the Summary; the problem is not changed (default 0:
                   no search). It runs where the free variables' elimination was refused near its break-even
  -lpfaceall 1     the search of -lpface wherever free variables are left as split pairs
  -soc <0|1>       semidefinite blocks whose data are arrow matrices (second-order cones written
                   as matrix inequalities; the SeDuMi reader writes cones so next to semidefinite
                   blocks) solved as second-order cones in the self-dual embedding (1)
  -socmin <n>      ... blocks of at least this order (3)
  -nofrretry       no re-solve when the removed duals are not recovered and the reduced solve misses the tolerance
  -frdual <k>      the duals of the constraints the facial reduction removed, when zero is not a dual of the
                   problem as read: they are rebuilt level by level from the reduction's certificates; when that fails:
                   0 (default) they are returned as NaN (the reduced problem does not determine them), the dual's
                   errors measured on its face; 1 a second solve finds a dual on the problem as read: the dual of
                   least violation whose objective equals the optimal value of the first solve (X and the value are
                   kept; about one solve of the problem as read); 2 the rebuilt duals are returned as they are,
                   SOLVED TO REDUCED ACCURACY. After the dual form the same holds for the entries of X
  -frfallback <f>  removed duals not rebuilt though the reduced solve is good: with f > 0 the problem is solved again
                   without facial reduction, within f times the solve's time (0, the default: no re-solve; the reduced
                   solve is returned with the undetermined duals as NaN, -frdual)
  -symfallback <f> a solve after an automorphism reduction that ends worse than reduced accuracy is repeated
                   without the reduction, within this multiple of the solve's time (4; 0 = never)
  -deprows <k>     remove the equality constraints that are linear combinations of others (their dual values
                   are 0): 1 on (default), 0 off
  -freeelim <k>    eliminate split free-variable pairs by pivoting: -1 auto (kernel-form SOS
                   problems: few SDP blocks, pairs >= 1% of the rows), 0 off, 1 on
  -tracebound <R>  with the elimination: the row sum tr(X) + s = R that keeps the Gram side
                   bounded (-1 auto: 1e7 (1 + max|b|), 0 off)
  -dualize <k>     solve the dual form (Z + sum y_i A_i = C entrywise, y eliminated) when its
                   Schur complement is at most half the size and the problem has an objective
                   (not for a feasibility problem): -1 auto, 0 off, 1 force
  -mfipm <k>       matrix-free interior-point method: NT Mehrotra steps, Newton systems
                   by preconditioned CG, no Schur complement (1 on, 0 off); for problems with
                   a low-rank optimal side (moment-SOS with few atoms). 2: the hybrid - the
                   matrix-free iteration until its merit is below -mfhand (1e-3) or an
                   iteration needs more than -mfhandcg (600) CG steps, then the standard
                   method from that iterate (a few Schur factorizations instead of thirty;
                   truss topology problems with m = 7,000-14,000: 2.5-3x faster). Its options:
  -mftry <k>       the matrix-free method first, automatically (1; 0 off): on problems with one
                   to four dense blocks of order >= 100 whose Schur factorization is
                   estimated at 3.5 times a matrix-free solve or more (at least equal when
                   every constraint has an entry in an LP block and each LP variable is in
                   one constraint at most: a diagonal LP part), and that the presolve
                   leaves unchanged; not on moment relaxations (see -hsddir). The attempt
                   ends when a solve away from the
                   optimum needs more CG steps than a sixth of a Schur factorization costs,
                   or the steps of a solve grow geometrically (three times the last
                   iteration's, or the next solve past that bound at the same growth),
                   or the attempt more than a quarter of the solve with the factored Schur
                   complement; unless it ends OPTIMAL, the interior-point method with the
                   factored Schur complement follows (from the attempt's best iterate
                   between merits 1e-3 and 1e-5, if it got below 1e-3); also when the Schur complement does
                   not fit in memory (the first-order engine follows then)
  -mfrho <r>, -mfrmax <k>, -mfdrop <d>, -mfkmax <k>   preconditioner: bulk spread (10), outlier
                   eigenvectors per block (4), dropped pairs (0.5), largest capacitance (8000)
  -mfproj <k>, -mfeta <e>   0 (default): no projection of the primal direction, CG until its
                   residual is below e (0.1) times the primal infeasibility; 1: the direction
                   projected onto A(dX) = Rp by a second CG (the earlier scheme)
  -mfcgmax <k>, -mfcgtol <t>, -mfcgtolmax <t>   CG: steps per solve (3000), tolerance
                   clamp(1e-2 mu/mu0, t, tmax) (1e-10, 1e-3)
  -mfwarm <k>, -mfstall <k>, -mfdiag <k>   corrector CG started from the predictor (1);
                   stop after k iterations without progress once CG hit its budget, best
                   iterate returned (5); exact diag(M) as the base of the preconditioner (0)
  -fom <k>         first-order engine (dual splitting + augmented Lagrangian / semismooth
                   Newton-CG; no Schur complement): -1 auto (when the dense Schur complement
                   does not fit in memory; a very sparse large block waits for the
                   chordal conversion first), 0 off, 1 force (-1)
  -bm <k>          the Burer-Monteiro solver (X = R R', nothing of size n^2 formed) for large sparse
                   SDPs with low-rank solutions (with 1 also several semidefinite blocks and LP
                   variables):
                   1 always, 0 never, -1 (default) automatically when the problem has one block of
                   order n >= 500 and every constraint fixes a diagonal entry, once the linearly
                   dependent constraints are removed (max-cut and its
                   relatives; then coordinate steps on the spheres and a Riemannian trust region,
                   stopped on a certified bound; the interior-point method follows if it misses),
                   or when every constraint fixes one entry (matrix completion) and the dense
                   Schur complement does not fit in memory (the first-order engine if it misses).
                   Other constraints: an augmented Lagrangian with L-BFGS and an exact line search.
  -lralm <k>       experimental: low-rank augmented Lagrangian (Burer-Monteiro, X = R R')
                   for large sparse SDPs such as AC-OPF relaxations: Newton-CG on R with a sparse
                   n x n preconditioner, inequality slacks in closed form, rank 1 first and
                   escapes along negative eigenvectors of Z; no presolve; Z = C - A'y checked by
                   a sparse Cholesky, so b'y with a positive semidefinite Z is a lower bound
                   (1 on, 0 off, the default). Its options: -lrrank (1), -lrrmax (32), -lrsigma (10),
                   -lrtol (1e-6), -lrouter (500), -lrnewton (Newton steps a subproblem, 60; 0: L-BFGS),
                   -lrescape (1), -lrtrace R (with tr X <= R: report b'y - R lambda as a lower bound,
                   Z >= -lambda I by a sparse Cholesky ladder); SDP blocks above n = 46 340 are
                   accepted on this path
  -fomfirst <0|1>  on problems with few large dense blocks and a sparse A A' whose interior-point solve
                   is expected to be long (by its work, counted from the sizes), the first-order
                   engine first; it hands over to the interior-point method when its projected work
                   exceeds the interior-point method's, unless its errors are at most 1e-6; taken where at
                   least 99 0f the constraints fix a single entry of X (theta problems, matrix
                   completion) and at the default tolerance or looser (default 1; 0: off)
  -fomrace <f>     at a tolerance of 1e-6 or looser (-acc low), on problems with few large dense
                   and a sparse Gram matrix A A' (theta-type problems)
                   that the presolve leaves as they are (no chordal conversion, no dual form)
                   and whose interior-point solve is expected to take 20 s or more, the
                   first-order engine runs first for the fraction f of that time (default 0: off;
                   it lost wherever it ran on the sets, e.g. 0.2);
                   the interior-point method follows if it has not reached the tolerance
  -fombound <0|1>  constraints g X_ij + a s = b whose extra variable s >= 0 appears in no
                   other constraint are bounds on single entries of X (doubly nonnegative
                   programs: k-means and theta-plus relaxations). With 1 (the default) the
                   first-order engine solves the problem without them, with the bounds as a
                   cone of their own on X; when at least half the constraints are such bounds
                   and there are 4,000 or more, it runs first, within an iteration cap of about
                   twice the interior-point method's estimated time, and the interior-point method
                   follows if it has not reached the tolerance (not with -acc high). 0: off
  -fomstart-x <f>  start the first-order engine from the X in f (the -x format) ...
  -fomstart-y <f>  ... and the y in f (the -y format): continuing a long run (needs -nosym
                   when a symmetry was found, and a problem the presolve keeps as read)
  -fomhalpern <k>  ... Halpern-restarted Peaceman-Rachford (1) or ADMM with step 1.618 (0)
  -fommaxit <k>    ... iteration limit (100000)
  -fomtol <t>      ... stopping tolerance on the residuals (max(tol, 1e-6))
  -fomsigma <s>    ... fixed penalty parameter (0: adaptive)
  -fomsigma0 <s>   ... starting penalty when adaptive (1); -fomaasafe <f>: an Anderson step
                   is rejected when its residual exceeds f times the last (2); -fomaa <k>:
                   Anderson memory (25, up to 32,
                   capped by a 1.5 GB history budget); -fomaadr <k>: the acceleration on the
                   Douglas-Rachford variable X/sigma + A*y - C, step 1 (1), or on (X, Z), step 1.618 (0)
  -sym auto|none|<file>  exact symmetry reduction (default auto): sign symmetries and
                   permutation automorphisms of the data are found, the constraints aggregated over
                   the orbits and the blocks split by irreducible representation; the point is
                   mapped back to the file. <file>: generators as index permutations (line 1: SDP
                   block sizes; one per line, global 0-based SDP indices). -nosym = -sym none
  -symtime <s>, -symnodes <k>   the automatic search's budget: at least s (20 s) and 1 % of the
                   expected solve up to 900 s, at most 15 % of it; counted in operations, not on the
                   clock; 500 nodes; an incomplete search only reduces less, never wrongly
  -symbd <k>       ... symmetry-adapted basis: the blocks split into one block per irreducible
                   representation (1 on, 0 off)
  -symsign <k>     ... -sym auto: sign symmetries (D A D = ±A, D diagonal ±1) first: blocks split by
                   sign pattern, odd constraints dropped (1 on, 0 off)
  -symrref <k>     ... -sym auto: when no sign symmetry is found, the equality constraints in
                   reduced row echelon form and the search again (finds the symmetries that
                   sums of constraints hide; 1 on, 0 off, the default)
  -symsigned <k>   ... -sym auto: signed permutations (x_i -> ±x_g(i)): a second search on the
                   absolute values of the data, signs lifted over GF(2), exact (1 on, 0 off)
  -symmin <f>      ... -sym auto applies the reduction only when the constraints, the block
                   algebra or (at most 4 blocks, m <= 20000) the work m^3/3 + 30 sum n^3
                   shrink by this factor (1.5; 1: always search and apply); a file's
                   generators are always applied
  -symalg <k>      ... then block structure shared by all data matrices of an SDP block: the
                   *-algebra they generate is block-diagonalised numerically (blocks split into
                   components, equal copies kept once). Finds a group that fixes every constraint
                   matrix (any group, also in a rotated basis), commuting data, hidden direct sums;
                   not a symmetry that maps the constraints onto each other (-sym does, for
                   permutations). -1 auto (blocks up to -symalgmax; an O(nnz) test skips the blocks
                   it proves irreducible), 0 off, 1 every block (any gain); -nosym turns it off too
  -symalgmax <n>   ... -symalg -1: largest block tried (1000; the check costs about one
                   eigendecomposition and two n x n products per block: 0.2 s at n = 1000,
                   1.3 s at n = 1860)
  -blkscale <k>    diagonal congruence scaling of the semidefinite blocks, X = D X' D with D from the
                   data in powers of two: 2 by the size of the data at each index (D = 1 / the largest
                   |coefficient| there, within 2^-20..2^20), 1 by Ruiz iterations; -2, -1 the same when
                   a block's factors spread by 4 or more; 0 off (the default). When the scaled solve
                   misses the tolerance the problem is solved as given and the better answer kept
  -chordal <k>     chordal decomposition: -1 auto, 0 off, 1 force
  -chordalmin <n>  only blocks at least this large (100)
  -returnx <k>     library calls (MATLAB, Python, Julia): X of a chordal-decomposed block is
                   -1 returned as a dense matrix unless that needs more than 30% of the memory
                   (then the point is verified on the cliques and no X is returned), 0 never
                   returned (fastest), 1 always returned. The command line returns X with -x
  -cliquemax <c>   largest clique accepted (160)
Schur complement and linear algebra
  -sparse <k>      sparse (envelope/supernodal) Schur complement: -1 auto, 0 off, 1 force
  -lowrank <k>     low-rank Schur route: -1 auto, 0 off, 1 force
  -dict <k>        dictionary (shared-vector) Schur route: -1 auto, 0 off, 1 force
  -cls <k>         entry-class Schur route (entries in the same constraints with the same
                   values grouped: localizing matrices): -1 auto, 0 off, 1 force
  -mixed <k>       single-precision Schur factor + PCG: -1 auto (m>=1000), 0 off, 1 on
  -route <r>       force Schur route of sparse constraints: 0 sparse-sparse, 1 row-product, 3 row-product on the union pattern
  -threads <k>     OpenMP threads for this solve: k >= 1 is a limit, at most the CPUs the process
                   can run on or its container's CPU quota; under it the automatic rules apply (problems
                   too small for threads run on one; on Linux fewer while other processes occupy the
                   cores, BRISK_NOBUSY=1 keeps the count). 0 or absent: automatic (OMP_NUM_THREADS, a
                   limit too, else all cores within the CPU quota). For this solve only: a later solve
                   of the same process starts again from the automatic count. The log states it
                   ("Number of threads: k", "(at most k as set by the user)", "(problem too small for
                   multithreading)"). An LP's interior-point method and the dual simplex method beside it
                   share the threads
  -parblocks <k>   threads over blocks: -1 auto (several blocks, all n <= 256), 0 off, 1 on
  -cblas <c>       routing cost of a BLAS-3 flop relative to a sparse flop (0.05)
  -densemem <MB>   memory for dense constraint copies and the low-rank routes' products (768)
  -pivtol <p>      squared-pivot threshold of the Schur factor (1e-14)
  -regill <r>      fixed lowest regularization when it is violated (0: automatic: from m times
                   the unit roundoff, raised after short steps)
iteration details
  -gmax <g>        step-length factor cap (0.99)
  -lanczos <k>     max Lanczos steps for step lengths (30)
  -sigma <k>       centering rule: 0 SDPT3 adaptive, 1 Mehrotra cubic, 2 cubic+safeguard
  -sigmamin <s>    floor for sigma (0)
  -corr <k>        max centrality correctors per iteration (0)
  -init <k>        start: 0 SDPT3-style, 1 least-squares+shift, 2 +balancing, 3 the centred start
                   0.3 I, I, y = 0 (1; 3 automatically on moment relaxations, see -hsddir)
  -balance <b>     raise sigma when infeasibility > b * complementarity (0 = off)
  -feasgrow <f>    cap primal steps that grow the residual (0 = off)
  -hsdsig <k>      self-dual embedding: sigma candidates (3)
  -hsdpat <k>      self-dual embedding: products on the data pattern (1) or dense (0)
  -hsdbeta <b>     self-dual embedding: neighbourhood floor (1e-3)
  -hsdcorr <k>     self-dual embedding: centrality correctors per iteration (3)
  -hsdhoc <k>      self-dual embedding: passes that re-evaluate the second-order term at the chosen
                   direction, kept when they predict a larger reduction (4; 0 = off)
  -hsdnb <b>       self-dual embedding: after kept passes the step may go to 0.9995 of the boundary
                   while lambda_min(XZ) >= b mu (0.3; 0 = off)
  -hsdcfrac <f>    ... their time budget as a fraction of Schur assembly+factorization (1)
  -hsdcbmin <b>, -hsdcbmax <b>   ... target box for the scaled products (0.1, 10)
  -hsdrefine <k>   self-dual embedding: passes enforcing the primal Newton equation (2)
  -hsdfree <k>     self-dual embedding: free variables given as split LP pairs:
                   -1 auto, 0 keep split, 1 augmented Lagrangian, 3 saddle factorization (-1)
  -hsddir <k>      self-dual embedding direction: 0 HKM, 1 NT (auto: NT on the chordal moment form
                   and, with the centred start -init 3, on moment relaxations as given (the
                   largest block a moment matrix, a localizing block, no LP part, free
                   variables or symmetry reduction); HKM otherwise)
  -hsdpivtol <p>   self-dual embedding: squared-pivot threshold of the Schur factor (1e-20)
  -hsdstall <k>    self-dual embedding: iterations without a better iterate before stopping (12)
  -split / -nosplit, -ntls <k>, -ntlsgap <g>   experimental NT residual split
dual method
  -dualrho <r>     potential parameter rho (3)
  -dualcert <k>    certificate search steps (12)
  -dualmargin <f>  back-off factor from the certificate boundary (1.5)
  -dualgiveup <k>  iterations without a certificate before falling back (40)
  -dualold         the first dual-scaling code (for comparison)
  -dualtau <t>     corrector target: Newton decrement (0.9)
  -dualtaunb <t>   decrement that sets mu while no bound is certified (2)
  -dualtauub <t>   with a bound, mu may go below gap/(rho n) down to this decrement (1; 0 off)
  -dualcorr <k>    corrector steps per Schur factorization (12)
  -dualmudrop <f>  mu drops at most by this factor per iteration once a bound exists (0.1)
  -dualgstart <0|1> Gershgorin diagonal start when every diagonal is in the range of A' (1)
  -dualcorrauto <0|1> limit correctors when Z^-1 is as costly as the Schur matrix (1)
  -dualsparse <n>  sparse Cholesky of Z for sparse SDP blocks with n >= this (300; 0 off)
  -dualverifyn <n> blocks this large verify certificates only now and then (500)
  -dualls <0|1>    potential line search over several step lengths (1)
  -dualmurule <k>  0 potential reduction (default), 1 adaptive long step
  -dualtaulong <t> decrement of the long step (murule 1)
  -dualmured <0|1> old heuristic mu reduction without a bound (0)
  -dualgamma <g>   phase-1 objective eps b'y - r, eps = 1/g (0: off)
expert and tuning options (listed for completeness; the defaults are the tested ones)
  -vv | -vvv       per-iteration internals | everything
  -knownfeas       a solution is known to exist: no infeasibility exits
  -nopolishr       no restoration of the primal feasibility of a point that missed the tolerance
                   (the log's "square-root-metric polishing"; the other corrections stay)
                   (the correction in the square-root metric of X; the older polishes stay)
  -nopolishx       no X-metric polish of the returned point and no X-metric probe during the
                   iterations (the log's "X-metric polishing"; the Euclidean polish stays)
  -mixedfrac <f>   float Schur factor for 1000 <= m < 4000 when the factorization is at least
                   this fraction of an iteration's work (0.4)
  -freefill <f>    free elimination: no pivot whose Markowitz count exceeds this (1e4)
  -chordalform <k> 1 moment form (shared entries; default), 0 overlap equalities
  -chordalsup <k>  constraint supports up to this size join the pattern as cliques (-1 auto: tried
                   at 8, 4, 12, 0; 0 off)
  -chordalmerge <f> merge a clique into its parent when the separator is at least this fraction (0.6)
  -chordaldens <f> blocks denser than this are not tried (0.3)
  -ddtime <s>      double-double endgame: time cap in seconds (0 = none, the default; the budget
                   is the work of -ddfactor / -ddminwork); -ddbudget <n> is accepted and has no effect
  -hsdrefine <k>, -hsdstall <k>, -hsdbatch <0|1>, -hsdreghint <0|1>, -hsdqscale <0|1|2>,
  -hsdsoltol <t>, -hsdcacc <f>, -hsdcgain <f>, -hsdctarget <0|1>, -hsdctrace <0|1>,
  -hsdcucap <f>, -hsdfomega <f>, -hsdpshrink <f>   embedding internals: refinement passes (2),
                   stall window (12), batched solves (1), regularization hint (1), scaling of
                   the kappa/tau rows (0), solve tolerance (0 auto), corrector acceptance (1.02)
                   and gain (0), corrector target (0 trial mean, 1 sigma mu), trace-free shift (1),
                   downward cap (0 auto), free-pair weight (1e2), free-pair shrink (0)
  -fomsigint <k>, -fomsigrule <k>, -fomsigmax <f>   first-order penalty: checked every k (20),
                   rule (2), largest change factor (2)
  -fomsingle <r>   first-order projections in single precision above this residual (1e-4; 0 never)
  -fomssn <0|1>    first-order phase II (ALM + semismooth Newton-CG) (1); -fomssnafter <k> (300),
                   -fomssnres <r> (1e-3): when it starts (phase II begins as soon as the
                   residual is below -fomssnres, whatever -fomssnafter says; to delay it,
                   lower both); -fomssnrho (3), -fomssnsig0 (10),
                   -fomssnprec (1 Gram), -fomssneta (0.1), -fomssnwarm (0), -fomssnouter (200),
                   -fomssnnewton (30), -fomssncg (200), -fomssnstall (6)
  -fombm <0|1>     first-order kernel B (Burer-Monteiro ALM after the splitting; experimental, 0);
                   -fombmrank0 (10), -fombmouter (100), -fombminner (300), -fombmrho (1),
                   -fombmgtol (1e-7), -fombmnegtol (1e-6)
  -mfcgtime <s>, -mfrecycle <k>   matrix-free IPM: time cap of one CG solve (0 none), recycled
                   Ritz vectors (0)
  -lrinner <k>, -lrprec <0|1>   low-rank ALM with -lrnewton 0 (L-BFGS): steps per subproblem
                   (2000), diagonal preconditioner (1)
exit code: 0 optimal, 10 reduced accuracy, 11 primal infeasible, 12 dual infeasible,
           13 iteration limit, 14 numerical difficulties, 15 time limit, 16 solved but a file of the
           solution (-x, -y, -z) not written completely (a full disk: said in the Summary), 1 usage,
           2 input error
```
<!-- END GENERATED -->
