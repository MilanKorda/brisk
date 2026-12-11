# BRISK change log

## Version 1.7.2 (December 2026)

Semidefinite and second-order cone programs:
- **The default accuracy:** an SDP solution whose largest error is below 1e-7 is optimal and starts no re-solve, and the
  SOCP solver stops at 1e-7 when its last iterations need double-double arithmetic; a tolerance given is met as given.
- **SDP:** a faster dense Cholesky factorization of the Schur complement; the self-dual embedding projects its last point
  onto the constraints as soon as its directions lose primal accuracy; the advice names `-fr` when the presolve undid a
  facial reduction and the result missed the tolerance.
- **SOCP:** faster factorizations (subtrees on the threads, large nodes in pieces, METIS's order where it pays, a cheaper
  analysis); the primal or dual form and the linear system chosen by their work; doubleton equations presolved; a factor
  beyond the memory ends with a message instead of a crash.

Linear programs:
- **An LP in conic form** (CVXPY, JuMP, `solve_sedumi`, `brisk_sedumi`) takes the route of the same LP given as a file:
  the presolve, the dual simplex method beside the interior-point method with its crossover; much faster on large LPs.
- **Faster:** the crossover, network LPs (a network simplex method in sifting), LPs with linking columns, and columns
  whose bounds differ by less than the accuracy fixed by the presolve.
- **More robust:** nearly proportional equality rows presolved; a factor that does not fit ends the interior-point method
  at once, with a message; the primal simplex method claims infeasibility only with a proof; the time limit is honoured
  before a factorization. The Summary shows the crossover's work.

Quadratic programs and model predictive control:
- **A model for linear MPC problems given by their stages:** `brisk_mpc_create` ... (C, header `brisk_mpc.h`), `brisk.MpcModel` (Python),
  `BriskMpcModel` (MATLAB/Octave), `Brisk.MpcModel` (Julia): stage costs with cross terms, sizes that may differ from
  stage to stage, soft constraints; each step from a new initial state by the active-set method on the condensed problem
  or a stage-wise interior-point method (the Riccati recursion), chosen by their work and warm-started; `set_stages` for a
  trajectory or a time-varying model in one call. A QP model recognizes a QP written in this form and solves it through
  the MPC model where it would use the interior-point method (`-qpmpc 0`: never). One example program in Python,
  MATLAB/Octave, Julia and C: `examples/mpc/`.
- **Newton's method on the dual** first for a strictly convex QP with a diagonal quadratic term and at most 128 equality
  rows; a larger presolve (dependent and implied rows, parallel rows merged, forcing rows); faster set-up of a QP with a
  dense quadratic term and faster iterations; the thread option honoured from every interface.
- **A QP model's step in one call** (`brisk_qp_update_resolve`, `update`, `Brisk.update!`); its re-solves skip the
  presolve when it cannot find anything new (`-qpmodelpresolve`).

The C library and the interfaces:
- **One solve at a time:** solves from several threads of one process wait for each other. **No failure ends the
  program:** a failed solve returns an error code and gives its memory back, in the QP, SOCP and MPC models as well;
  every entry point checks its arrays and options.
- **Results say what they hold:** `brisk_result_primal_kind` (a point or a ray), `brisk_result_dual_kind` (a dual
  point or a Farkas certificate), `brisk_result_have_dual`; rays and certificates through their own accessors
  (`brisk_result_ray_sx`, `_ray_X`, `_farkas_y`, `_farkas_sz`, `_farkas_Z`), checked on the data as given; the
  Python, CVXPY, Julia/JuMP and MATLAB/Octave interfaces read them.
- **Changed for C users:** the dual objective is measured from the dual point, NaN when there is none; a ray or a Farkas
  certificate no longer comes through the point accessors (`brisk_result_sx`, `brisk_result_X`, `brisk_result_y`, ...).
- Python's repeated calls (the QP and MPC models) through a compiled module; a plain `make` compiles on every core.

## Version 1.7 (November 2026)

Semidefinite programs:
- **The Burer-Monteiro method on several blocks.** `-bm 1` now takes problems with several semidefinite blocks, LP
  variables and rows beside a fixed diagonal, solves the presolved problem (after the sign symmetry and the scaling),
  and widens a block's factor when the gap misses the tolerance and the dual slack shows why. Its certificate checks
  cost a few dense factorizations instead of tens.
- **The first-order method first where it pays:** on theta problems and matrix completion, by default, when the
  interior-point method's estimated work is large; it hands over to the interior-point method when its own projected
  work exceeds that method's.
- **Symmetry:** a symmetric block is split however large its irreducible representations; sign symmetries include free
  variables and are no longer hidden by redundant constraints; `-symrref 1` also finds sign symmetries hidden by sums
  of the constraints. The symmetry search's pretest runs on the threads.
- **Faster iterations:** the Schur complement of the NT direction with about half the products on large blocks; sparse
  triangular solves on the threads for factors of few supernodes; the low-rank data's dense constraints factored on the
  threads; the projection after the iterations preconditioned by a factored A A'.
- **Facial reduction:** the removed entries are rebuilt by default, also on the problem as read; duals or entries that
  the reduced problem does not determine are returned as NaN instead of an arbitrary value; a reduction made of exact
  certificates is kept whatever its depth.
- **Endings and time limits:** no re-solve starts when the time left cannot hold it; the end phases no longer depend on
  the clock and stop when they cannot beat the polished point; the matrix-free attempt hands over its iterate earlier.

Second-order cone programs:
- **An SOCP in general form** from memory: `brisk_solve_socp` (C) and `brisk.solve_socp` (Python), with row and variable
  bounds and cones given as lists of variables; the result in the problem's own variables and rows.
- **The dual form chosen better** for problems with free variables, by comparing how near each form's start is to
  feasibility; the linear system chosen by its work, and the normal equations left when their directions fail.
- **More robust:** a blocked step after leaving the normal equations continues on the full system; consistent starts
  for cones whose scale the problem fixes; the double-double factorizations regularized at their own precision and on
  the threads; a full system that does not fit in memory ends with a message instead of a crash.
- **Faster factorizations:** METIS's order where it pays, and the triangular solves of a large supernode on the threads.
- The command line writes the duals of a CBF file (`-y`, `-z`). `-socpsolver` replaces `-conesolver` (still accepted).

Quadratic programs:
- **Model predictive control:** a QP with stage structure (whatever the order of its variables) is factored stage by
  stage on dense blocks, in work linear in the horizon, chosen automatically; a QP model kept for a stream of solves
  chooses its method for the stream, and its interior-point re-solve keeps its setup and starts from its last solution.
- **Large QPs whose factorization fills in:** the Newton systems by preconditioned conjugate gradients, without
  factoring H (a bounded regression of 34,000 variables: 4 s instead of 10 minutes).
- **The same result whatever the thread count** of the solver or of the BLAS library.
- **Faster small and mid-size solves:** a column-by-column factorization where supernodes do not pay, a cheaper
  convexity test of H, fewer passes in the setup and in each iteration; a stall next to the boundary is left by
  raising the centring target; the presolve's test for dependent rows on scaled data.

Linear programs:
- **An LP in general form from memory:** `brisk_solve_lp` (C), `brisk.solve_lp` (Python), `Brisk.solve_lp` (Julia),
  `brisk_lp` (MATLAB/Octave), with the duals (the rows' multipliers and the reduced costs) carried through the presolves.
- **Faster:** small LPs and network LPs by the dual simplex method alone; the choice between solving the problem and
  its dual priced more cheaply; the interior-point method's start without a factorization when it is heavy and its
  early iterations without one; dense-column candidates skipped by the ordering's count; the dual simplex method's
  re-solves and ties cost less; the presolve no longer rescans long rows, substitutes more columns, and removes the same
  columns whatever the order of the rows.
- **More robust:** an LP whose factor does not fit beside the rest of the solve no longer ends with "out of memory";
  the crossover honours the time limit; the method run beside the interior-point method gives up its thread when it
  cannot finish first, and is no longer starved where it would win; a simplex solve stopped by a limit returns no
  point; the MPS reader checks its numbers.

Threads:
- **A given thread count is a limit** in every solver: at most the CPUs the process may use (and its container's
  quota); below it, the count is chosen as without it. METIS is bundled, and its nested dissection runs on the threads,
  in the MATLAB/Octave interface as well.

## Version 1.6.5 (November 2026)

Semidefinite programs:
- **Facial reduction and its duals.** When the dual of the constraints removed by the facial reduction cannot be rebuilt,
  `-frdual 1` computes it by a second solve with the optimal value held; `-frdepth <k>` limits the depth of the
  reduction. The log says when the recovery failed and offers both, with `-nofr`. A semidefinite constraint with a zero
  right-hand side is removed whenever it is a sum of rank-one terms, and the rebuilt duals are scaled down when that
  gives smaller errors.
- **The symmetry search costs less.** Its time budget is set from the problem that is actually solved after the facial
  reduction, it stops early on searches that cannot finish within their limit, and it no longer analyses the Schur
  complement's pattern when it does not need it.
- **Faster factorizations of the Schur complement:** large sparse factors use relaxed supernodes, the Schur matrix of
  problems made of a few big blocks is ordered from its blocks, dense columns of the linear part are kept out of the
  sparse factor, and the regularization follows the steps of the method.
- **More robust endings:** the dual of a problem whose dual optimum is not attained is lifted by a chosen amount, a dual
  whose feasibility cannot be decided is no longer reported feasible, an infeasibility verdict is given only with a
  certificate on the problem as read, a looser `-tol` also loosens the thresholds derived from it, and the end phases
  check their memory.
- **Low-rank data** is used through its factors in the constraint operator and in the checks, on the threads.
- **First-order and low-rank methods:** the Burer-Monteiro attempt stops when its rank is too small, the matrix-free
  attempt hands over its best iterate, and the first-order attempt with entrywise bounds stops when it cannot reach the
  tolerance in time. One deadline covers the whole solve.

Second-order cone programs and quadratic programs:
- **Faster SOCP solver:** the normal equations factored in place and as one dense block when they are dense, large dense
  blocks and the products with the constraint matrix on all threads, a node with many small sources updated in chunks,
  the constant part of a cone over all rows factored once, dense problems with few more columns than rows solved in the
  null space of their constraints, and a step that goes closer to the boundary when the iterate needs no centring.
- **More robust SOCP solves:** the equilibration no longer depends on how the variables are scaled, the normal equations
  are kept past a dependent row with an exact correction, rotated cones are handled in the dual form, and the time limit
  holds during the setup. At `-acc low` the solve stops at the limit of double precision.
- **Quadratic programs:** small problems with equality rows by a triangular basis, dense routes for a dense quadratic
  term, large sparse MPC problems with the normal equations formed on the threads, and the automatic choice of method
  from measured costs.

Linear programs:
- **Simplex methods:** sifting for the primal simplex method on wide problems, a better starting point for the primal
  method, the dual simplex method from a given basis, a faster ratio test, and fewer passes per iteration.
- **Presolve:** dependent equations found the same way whatever the order and the scaling of the rows, long rows handled
  without scans, tiny entries in badly scaled rows dropped, dual infeasibility detected before any method runs.
- **Interior-point method:** dense columns factored as border rows of the normal equations, nested dissection when the
  minimum-degree factor does not fit, scaling of badly scaled data, a proof of dual infeasibility from diverging
  iterates, and a crossover that works on the reduced problem.

Logs and interfaces:
- **A clean default log for every solver:** the problem, an iteration table for the LP, SOCP, QP and SDP methods, and a
  Summary with the solves, the time, the status, the DIMACS errors and advice in the syntax of the interface used.
  `-v` shows the diagnosis.
- **Solution files are checked:** a file of the solution (`-x`, `-y`, `-z`) that cannot be written completely, for
  instance on a full disk, is named in the Summary with the reason, and the command line exits with code 16.
- Linear programs in SeDuMi form and CVXPY's quadratic programs go to their own methods. Input is checked at every
  entry point (unknown options, cone sizes, NaN and infinity). SeDuMi's options are accepted by `brisk_sedumi`. The
  version is printed at the start of the log, and the thread count applies per solve.

## Version 1.6.1 (October 2026)

Quadratic programs from MATLAB and Julia:
- **MATLAB and Octave:** `[x, info] = brisk_qp(H, f, A, l, u, lb, ub, opts)` solves a convex QP, and `brisk_qp('problem.qps')`
  a QPS file; `BriskQpModel` keeps one for re-solves after changes of variable bounds, row bounds or the cost
  (`set_var_bounds`, `set_row_bounds`, `set_cost`), each from the previous active set, as in model predictive control or
  branch and bound.
- **Julia and JuMP:** `Brisk.solve_qp`, `Brisk.QpModel` and `Brisk.solve_file` on a QPS file; a JuMP model with a quadratic
  objective and linear constraints is solved by the QP solver, and after a change of variable bounds, right-hand sides or
  the objective's linear part the next `optimize!` starts from the previous active set. Beside second-order cone or
  semidefinite constraints, the objective's quadratic part is passed as a rotated second-order cone. An objective that is
  not convex is an error.
- BRISK is described as an interior-point solver for conic programs (the README and the citation).

Semidefinite programs:
- **The same results from solve to solve and at every thread count.** Repeated solves in one process (MATLAB, Python,
  Julia, the C library) could give different results: a few sums depended on the thread schedule, state kept between
  solves was keyed by an array's address, and MKL took BRISK's thread count. Every sum now has a fixed order, nothing
  outlives a solve unless it belongs to it, and every BLAS library runs on one thread a call (MKL in its reproducible
  mode). The release is tested for it at 1, 2 and all threads, with thread changes during a solve and alternating
  problems in one process.
- **Many small blocks and cones.** A semidefinite program whose blocks all have order 1 or 2, or are cones written as
  arrow blocks, is solved by the SOCP solver. Problems with many small second-order cones next to semidefinite blocks
  run about ten times faster, and the loops over many small blocks run on the threads without waiting at OpenBLAS's
  lock (a problem with 50,000 blocks of order 2 to 5: about half the time).
- **Long second-order cones next to semidefinite blocks** no longer make the Schur complement dense, and cones with more
  than 46,340 coordinates, refused until now, are solved as cones (from the SeDuMi format: MATLAB, Python, CVXPY,
  `.mat` files). A re-solve that would need such a cone as a dense matrix is not started when it cannot fit in memory.
- **Faster on structured problems:** FIR filter designs about 1.7 times faster and more of them to full accuracy (the
  free-variable elimination's cost estimate); blocks with many low-rank constraints (metric learning) without two dense
  matrices of the order of the total rank; a regularized Schur factorization starts at the level that last worked.
- **On Apple Silicon** the default thread count is the number of performance cores (8 threads on an M3 took 1.06 to 1.57
  times as long as 4); `-threads` and `OMP_NUM_THREADS` still decide.
- **Bounds:** `-boundprior 2` tries the a-priori bound first, and the rigorous bounds after the primal restoration are
  tighter.
- `-maxit k` below the default of 100 is the run's budget: a solve stopped by it is not retried by another method. The
  reported total time is the wall time of the whole run. BRISK builds without OpenMP again (`make OMP=0`).

Linear programs:
- **The default LP route runs the dual simplex method beside the interior-point method** (two threads or more, no
  `-lpmethod` given), and the first to end with a result gives it; when the interior-point method gives up, the dual
  simplex method gets all the threads and the SOCP solver starts beside it. `-lpmethod 1` is the interior-point method
  alone, and `-threads 1` runs one method at a time with the same result every run.
- **Linearly dependent equality rows are removed** by the LP presolves; an infeasible or unbounded verdict on the
  presolved problem is checked on the problem as read; an unbounded LP that one column proves is recognised at once.
- `brisk problem.mps.gz` reads a compressed MPS file (as MIPLIB distributes them); names beginning with `$` after a line's
  first field start a comment, as in other MPS readers.
- Faster presolves and simplex factorizations, and the time limit kept by every phase of every route.

Second-order cone programs:
- **Through the library** (Python, CVXPY, JuMP, MATLAB, the C API) the SOCP solver no longer lets OpenBLAS start threads
  inside its own parallel loops: an SOCP that took 7.0 s on four threads takes 1.2 s.
- **Symmetry:** a problem whose rows and variables fall into classes of equal data is solved in the class averages
  (data fitting with repeated observations: up to ten times faster).
- **The same problem written differently costs about the same:** scaled rows and variables, repeated rows, rows that are
  sums of others and permutations no longer change the solve's path.
- The factorization's choice between the normal equations and the full system by their work; SOCP solves on several
  threads at once in one process; `-x` on a CBF file writes x in the file's own variables.

## Version 1.6 (October 2026)

New: quadratic programs
- **Convex quadratic programs (QP).** `brisk problem.qps` reads a QP in the QPS format (an MPS file with a QUADOBJ,
  QMATRIX or QSECTION section). A small QP whose quadratic term is positive definite (as in model predictive control)
  is solved by the dual active-set method of Goldfarb and Idnani, any other by an interior-point method for QPs (the
  regularized quasi-definite system, or the normal equations when the quadratic term is diagonal, with a presolve);
  `-qpas` and `-qpipm` choose the method. Infeasible and unbounded QPs are reported with a certificate; a QP that is
  not convex is refused. All 138 QPs of the Maros-Meszaros set are solved.
- **Convex quadratically constrained programs (QCQP)**, QPS files with QCMATRIX sections: each quadratic constraint
  becomes a second-order cone, the SOCP solver solves the problem, and a few sequential QP steps polish the point to
  the QCQP's own optimality conditions.
- **From Python, CVXPY and C:** `brisk.solve_qp(P, q, A, l, u, lb, ub)`, `brisk.solve_file` on a QPS file,
  `prob.solve(solver=brisk.BRISK_QP())` in CVXPY, `brisk_solve_qp` in the C library.
- **Re-solves for branch and bound:** a QP object (`brisk.QpModel`, `brisk_qp_create` ... `brisk_qp_resolve`)
  re-solves after changes of bounds, row bounds and costs from the previous active set, and an SOCP object
  (`brisk.SocpModel`, `brisk_socp_create` ...) re-solves an SOCP after bound changes, warm-started from the previous
  point, with a cutoff for the incumbent. The QP and QCQP solvers are not yet in the Julia and MATLAB interfaces.

Semidefinite programs:
- **Doubly nonnegative programs.** Constraints X_ij >= 0 on the entries of a semidefinite block, which a model writes
  as one equality row with an extra nonnegative variable each, are recognised and solved by the first-order engine
  with the bounds as a cone of their own (only the other rows enter its linear system), before the interior-point
  method. k-means and theta-plus relaxations are solved to 1e-8 many times faster: a k-means relaxation with 240
  points from over a quarter of an hour, at reduced accuracy, to under a minute (`-fombound 0` turns it off).
- **The end of a solve at a degenerate optimum:** a few final iterations whose Newton system is solved in its
  augmented form, which keeps the equations satisfied where the Schur complement has lost its accuracy (Mittelmann's
  buck3, buck4, vibra3, rose15 and SDPLIB's equalG11, equalG51, control10 now OPTIMAL). The point returned at the end
  of a solve is chosen by the same measure as the one reported, on the problem as read.
- **Time limits are kept by every method**, the presolve's steps, the matrix-free method, the high-precision solver
  and the postsolve included, and the reported time counts every attempt of the run.
- **Faster presolve on large sparse problems** (the clique search of the chordal conversion, the ordering of the
  dependent-constraint check: an AC power flow with 13,659 buses 35 -> 10 s of presolve) and on problems where it finds
  nothing; the symmetry search finds the whole group of vertex-transitive problems (DIMACS hamming_10_2 111 -> 6 s,
  hamming_11_2 solved).
- **Faces exposed by the linear constraints of a lifted relaxation** are removed by the facial reduction (Mittelmann's
  cancer_100); **quantum state tomography** problems are solved in complex arithmetic of half the order; second-order
  cones in SeDuMi files stay cones through to the output.
- **The threaded sparse solves** group small subtrees into tasks of a minimum size: a problem of 30,000 blocks of
  order 2 from 7.9 to 2.5 s, with the same results.
- **The high-precision solver** checks its infeasibility verdicts with a certificate on the problem as read, keeps its
  time limit, and returns the double-precision solution it started from when it cannot improve on it.

Linear programs:
- **The automatic choice of method (`-lpmethod 5`)** runs the dual simplex method and the interior-point method with
  its crossover at the same time when it has two threads or more, and the first to finish gives the result; the
  crossover is more stable and cheaper, and the interior-point method solves a tall problem through its dual.
- **Sifting on the rows:** the dual simplex method solves the problem on a working set of rows, which grows until
  every row is satisfied.
- **A stronger presolve for the simplex method** (dominated columns, forcing and redundant rows, bounded substitution,
  the problem's symmetry), faster solves and factorizations in the simplex method, and claims of infeasibility only
  with a proof.
- The ordering of the interior-point method's normal equations is the same on every run and at any thread count;
  `-threads` is honoured by every LP method; the MPS reader is faster and refuses, with a message, the sections it does not support (indicator constraints,
  special ordered sets).

Second-order cone programs:
- **Warm starts** for sequences of related SOCPs (the SOCP object above): in a branch and bound on 123 mixed-integer SOCPs of
  CBLIB the node solves take about two thirds of the iterations of cold starts.
- **Robustness:** badly scaled, nearly infeasible and degenerate SOCPs, dense rows kept as one dense block, the time
  limit kept between iterations, files cut short refused.

## Version 1.5.5 (October 2026)

Semidefinite programs:
- **Large blocks at the end of a solve.** The high-precision final steps run on all threads for blocks of order 128
  and more (with the same results at any thread count), and for blocks of order 512 and more their step length comes
  from one eigenvalue computation in double precision, confirmed in high precision; their cost is estimated as
  measured, so they are not started where they cannot pay. A Mittelmann problem with large blocks (shmup5): 1,238 ->
  397 s, OPTIMAL.
- **The symmetry reduction also reduces the LP variables.** LP variables that a symmetry of the problem exchanges
  become one variable per orbit in the reduced problem. They were kept apart, which gave the reduced problem
  duplicate columns and, for free variables, a singular linear system: clique relaxations from CBLIB 34 -> 11
  iterations, 2.6 -> 1.1 s.
- **Re-solves always run.** A re-solve after the first solve (the check of an infeasibility found on the presolved
  problem, the solve without the elimination of free variables or without the symmetry reduction, ...) could stop at
  its start when the problem called for another method first, and the first answer was kept: a moment relaxation of
  Mittelmann's set (e_moment_quadknap_17_100) was reported dual infeasible under small perturbations of its data. It
  is now solved to OPTIMAL.
- **Linearly dependent equality constraints are removed in the presolve** (`-deprows 1`, the default). Constraints
  that are linear combinations of others (exact multiples, and the rest found by a factorization of the constraints'
  Gram matrix, each one verified on the data) are removed, with dual value 0; inconsistent right-hand sides are
  reported as an infeasible problem. On a moment relaxation of frame design with 2,610 dependent constraints of 4,604,
  the dual of the problem as read goes from an error of 7e-2 to 5.5e-8, without the facial reduction it needed before.
- **The objective-drift guard is on by default** (`BRISK_DRIFT=0` turns it off): a stop at the tolerance is held
  back while the objective still moves by more than the remaining gap allows, and the high-precision endgame is not
  run after such a hold-back. On problems with a thin optimal face (SDPLIB control and qap9, relaxations of frame
  design) the values reported OPTIMAL without it were up to 1e-5 off; with it they agree with the high-precision value
  to 1e-8, at 1-3 % more time on those sets.
- **The high-precision solver's log ends with a Summary** like the standard solver's: the problem as read, each
  preprocessing step applied, the solve (method, precision, iterations), the time and the errors on the problem as
  read; the optimal value is printed to ten digits (all digits with `-v`).
- The end of the log names `-blkscale -2` when a solve misses the tolerance on semidefinite blocks whose data differ
  in scale by a factor 4 or more between indices.
- The Summary gives the sizes as the problem was written (equality constraints, semidefinite blocks, nonnegative and
  free variables); a re-solve is reported there as "Solve 1", "Solve 2", with the option that avoids it.
- `-dir nt` and `-dir hkm` also set the direction of the self-dual embedding (they set only the infeasible-start
  method's before).

Linear programs:
- **A stronger presolve before the LP interior-point method** (`-lppresolve 3`, the new default; `-lppresolve 2` is
  the former one): constraints that are multiples of another are merged into one range constraint, an equation in
  two variables expresses one through the other, and a variable that appears in one constraint only with zero cost
  (a slack) is removed with the inequality restored. If the method gives up on the reduced problem, it solves the
  problem again with the former presolve.
- **The stopping test measures the gap against the objective as written in the file**, its constant included: two
  MIPLIB relaxations were reported optimal with objectives wrong in the 5th and 7th digit.
- **Every constraint of the problem as read is checked after the solve:** one violated by more than 1e-6 of its size
  gives SOLVED TO REDUCED ACCURACY instead of OPTIMAL.
- **Primal-dual regularization late in a solve**, when the linear system of the iteration becomes numerically
  singular (centred at the current point, so the answer does not change): rail01 97.7 -> 30.7 s, splice1k1 90.2 ->
  44.4 s, and three MIPLIB relaxations no longer fall back to the SOCP solver.
- The search for classes of interchangeable rows and columns (the folding below) and the folded problem are built
  much faster (neos-631710 32 -> 1 s, chromaticindex1024-7 94 -> 0.6 s), and the estimates that choose between
  the problem and its dual stop as soon as an option is clearly too expensive.
- When a problem is solved a second time, the Summary lists "Solve 1", "Solve 2" with the method, time and reason,
  and the advice names the option that avoids it.
- **Folding by symmetry.** A linear program whose rows and columns fall into classes with equal sums (the coarsest
  equitable partition of its constraint graph) is solved in the class averages and the solution spread back: QAP
  linearizations fold to a quarter of their size (qap15 45.7 -> 1.1 s, qap12 2.0 -> 0.2 s). The partition is given up
  as soon as it would keep more than 80 % of the problem. `BRISK_LPNOFOLD=1` turns it off.
- **Mehrotra's centering parameter bounded** (at most 0.3): on transportation problems the method no longer
  re-centres for dozens of iterations (transport_300 38 -> 24 iterations, transport_1000 95 -> 86); over 142 LPs the
  same statuses with 2 % fewer iterations.

Second-order cone programs:
- **Relaxed supernodes** in the SOCP solver's factorization when its columns are long: nonnegative least-squares
  deblurring 201.6 -> 68.3 s.
- **Rotated cones of more than four entries start on their own central path** (the epigraph of a quadratic): TV
  denoising 15-17 -> 12-13 iterations; the lasso, least-squares and SVM models start closer to the central path.
- **The dual point is checked by its cone membership at the end:** two scheduling problems of the DIMACS set from
  reduced accuracy to OPTIMAL, 3 % fewer iterations over 122 SOCPs.
- **The primal error is also checked row by row** at an accepted point: a point whose residual is small only
  against the largest right-hand side is no longer reported OPTIMAL.
- **After a step direction that is not finite, the factorization in double-double precision first:** a portfolio
  problem with 20,000 assets from reduced accuracy to OPTIMAL.
- A faster dense kernel for large dense nodes of the factorization: sparse-feature SVMs 520 -> 453 s.
- **Dense columns in the normal equations.** Dense linear columns and small cones with dense columns enter the normal
  equations as a dense block computed by matrix-matrix kernels, and the full system is analysed only if needed: two
  CBLIB problems 68.8 -> 26.3 s and 233 -> 57 s, a group lasso 4.7 -> 3.0 s.
- **Fewer iterations with rotated cones:** the boost of a rotated cone now maps the dual residual too (a model
  predictive control problem 17 -> 10 iterations); free copies of a variable at any scale are taken as renamings.
- The iterative refinement stops when it no longer gains (a degenerate problem 28.6 -> 21.5 s; one CBLIB problem from
  reduced accuracy to OPTIMAL).

## Version 1.5.4 (October 2026)

Semidefinite programs:
- **The self-dual embedding's end of run.** When a run misses the tolerance, the iterate with the best objective is
  returned rather than an early one with a slightly smaller residual, and a primal breakdown at the accuracy floor
  stops the run instead of continuing for several useless iterations. An optional rule, `BRISK_DRIFT=1` (off by
  default), holds the tolerance stops back while the objective still changes by more than the tolerance: on problems
  with a thin optimal face it avoids OPTIMAL answers whose value is wrong in the fifth or sixth digit, at the cost of
  a few more iterations and the high-precision endgame. Contributed by a user.
- **Guaranteed bounds beside the solution.** `-bound p|d|pd` now reports rigorous bounds on the optimal value next to
  the returned solution instead of replacing one side of it, and `-bound pd` gives both sides in one run, each built
  in high precision. A-priori bounds on y need no margin (`-boundprior`), and the smallest-eigenvalue checks are
  repeated beyond double precision when only rounding fails them (`-boundprec`): more problems get a certificate
  (relaxations of structural design: 10 -> 12 upper bounds of 24) in half the time. Contributed by a user.
- **Block scaling by the size of the data, `-blkscale 2`** (off by default): each index of a semidefinite block is
  scaled by the reciprocal of its largest coefficient, in powers of two. It helps problems whose data differ in
  scale by orders of magnitude between indices (a region-of-attraction LMI: the value from 2e-3 off to 1e-6). After
  a solve in scaled coordinates that misses the tolerance, the better of the scaled and the unscaled answers is
  returned.
- The first-order engine tried before the interior-point method is off by default (`-fomrace 0.2` restores it).
- The memory cap of the best-iterate copies scales with the available memory.

Second-order cone programs:
- **Small problems at high accuracy.** On the normal-equations route the SOCP solver's dual regularization is now
  below the target accuracy; at `acc = "high"` two-row problems with the optimum on the cone's boundary ended
  ALMOST_OPTIMAL (two of MathOptInterface's tests), now OPTIMAL in 6 iterations.
- A large cone's product for the normal equations by matrix-matrix kernels on dense panels when a cost model says
  so (a CBLIB filter design problem: setup 417 -> 27 s, solve 516 -> 166 s, the same iterations).

Interfaces and library:
- **MATLAB on Linux:** the MEX build against MATLAB's 64-bit-integer MKL links again (four routines of the dense
  LDL' factorization were missing from the integer-widening layer in 1.5.3). Contributed by a user. `make
  blas64test` checks this layer against an ILP64 OpenBLAS without MATLAB, also in CI.
- **Julia:** MathOptInterface's full test suite passes (`BRISK_TEST_MOI=1 Pkg.test("Brisk")`), also in CI.
- **Two memory leaks fixed:** in every solve with a second-order cone and in the Schur assembly; a process solving
  many problems through the library no longer grows.
- `tools/release_check.sh` runs every interface and every regression guard on a source tree.

## Version 1.5.3 (October 2026)

Semidefinite programs:
- **Free variables eliminated by a cost model.** When a problem has free variables (equality-constrained
  multipliers, polynomial coefficients), the solver now compares the cost of eliminating them with the cost
  of the saddle-point system and takes the cheaper form. On polynomial optimization over the sphere with
  free multiplier coefficients this gives the moment form and no saddle system at all: about 10 s → 1.1 s on
  a problem with 16 variables. When the saddle system is kept, its symmetric indefinite factorization and
  its solves run on all threads from order 512, with the same results at any thread count.
- **Random sparse constraint matrices: the Schur complement by one symmetric product.** When every
  constraint matrix is sparse and unstructured, the rows of the Schur complement are formed by one
  symmetric rank-2k product with the constraints gathered by columns: 22-24 % faster on such problems.
- **The matrix-free attempt only where it can pay.** It is tried only when each linear variable enters one
  constraint; a random SDP with a linear block is solved twice as fast.
- **The sparse Schur factor at half the memory.** Chained sum-of-squares relaxations: 1306 → 625 MB at
  20 million entries of the factor, the same iterates and time. The limit on the factor's size was raised
  accordingly, so larger sparse Schur complements stay on the sparse path (a chain of 100 such blocks: solved
  in 98 s in 3 GB, where it took the dense path before).
- **Faster sparse Cholesky.** The panels of the supernodal factorization are factored by
  recursion on the matrix product with short loops at the leaves, instead of the BLAS library's triangular
  solve and Cholesky (which run at a third of its product rate on narrow panels): the factorizations of
  AC-OPF relaxations 20-35 % faster, of chained sum-of-squares relaxations 15-20 %. The triangular solves take four columns
  per pass, the symbolic analysis sorts by radix and the nested dissection keeps its gains current (an
  LP's ordering a third faster), all with the same results.
- **The polishing's products over many small blocks on the threads**, in block order (the same results).

Linear programs:
- **The dual form when it is cheaper.** Regressions in the L1 norm, the maximum norm and quantile
  regressions (many residuals, few coefficients) are solved through their dual: from minutes, killed runs
  or out of memory to a few seconds (an L1 regression with 2,000 residuals: 32 s → 0.1 s).
- **Dense columns, large factors.** The normal equations are formed by one symmetric product when dense;
  dense columns that lose the accuracy of their low-rank correction go to the SOCP solver instead of a
  dense factor; the factor's fill is capped by the memory and `-timelimit` is honoured before a
  factorization; the large nodes of the factor run as a task graph; no nested dissection on a nearly dense
  pattern, and a second ordering trial where the first is expensive (set covering 2-3x faster, a staircase
  LP that ran out of memory solved in under a minute).

Second-order cone programs:
- **Free-variable substitution in time proportional to the rows it changes.** One large cone tied to a few
  dense rows took time quadratic in the cone's dimension: 426 s → about 3 s for a cone of 50,000 entries.
- **Fewer rows and iterations.** Free copies of cone entries in many rows are substituted by columns,
  nonnegative variables that their cone keeps nonnegative are treated as free copies, the dual form is
  taken when every cone is a slack of the rows and its factor is smaller, and rotated cones are balanced
  during the iteration: total-variation denoising 1.3-4x faster, group lasso and portfolio problems
  1.5-2x. Blocks in no row are fixed or proved unbounded in the presolve (100,000 small cones: 4.7 → 0.3 s).
  More of the solver's passes run on the threads, with the same results at any thread count.
- **`-vv` prints the SOCP solver's iteration log.**

## Version 1.5.1 (October 2026)

- **Threads on small problems with second-order cones next to semidefinite blocks.** A problem
  whose work per iteration is small runs on one thread, and the estimate of that work counted a
  second-order cone like a block of linear variables, far below its cost in the Schur complement.
  So models with a norm constraint beside a PSD matrix and up to a few hundred constraints (JuMP,
  for example) ran on one thread, with `Number of threads: 1` in the log. A cone is now counted by
  its Schur complement term. The results are the same; only the number of threads changes.
- **Linear variables that enter many constraints: their Schur complement term on all threads.**
  The term of the free and nonnegative variables was formed pair by pair on one thread. When a
  variable enters many constraints that was most of a solve, while the log reported all threads.
  Such variables come, for example, from the linear equality constraints of JuMP models (the
  wrapper passes each as a free variable whose column holds the constraint's coefficients) and
  from SeDuMi or SDPA data. When the columns are dense, the term is now one matrix product on all
  threads, with the same result at any thread count. A JuMP model with a PSD block, four cones of
  1,000 coordinates and 300 equality constraints over all variables: 57.5 → 16.4 s; an SDPA file
  with 4,000 constraints and 600 such variables: 28 → 3.4 s (Apple M3, eight threads). Problems
  without such variables are solved as before.
- **The Burer-Monteiro method's certified bound is the same in every run.** The bisection that
  refines the bound at the end of the method (max-cut-type problems of order 500 and more) was
  limited by the clock, so two runs of the same problem could end with slightly different bounds.
  Its limit is now counted in operations: the same result run after run and at any thread count.

## Version 1.5 (October 2026)

- **A double-double endgame on more problems.** A solve that stalls short of the tolerance on a
  small problem (at most 1,200 constraints and a work budget) is continued for a few iterations
  with all the linear algebra in double-double arithmetic. The endgame now starts from a point
  moved inside the cone (the final iterate of the main solve is outside it by rounding on
  degenerate problems), its work budget has a floor, its result is judged by the solver's own
  measure and accepted only after the polish, its Schur assembly is several times cheaper and
  its dense factorization runs on exact double products that scale with the threads. SDPLIB: 70 →
  74 problems at the tolerance 1e-8 (the qap family), a set of occupation-measure relaxations 35 →
  42, option-pricing relaxations 68 → 69; a set of 491 problems run by a user: four more at 1e-6
  at 2 % more time. `-ddfactor` raises the budget (`-ddfactor 4 -ddmaxm 10000`: a structural
  relaxation with 6,034 constraints from reduced accuracy to the tolerance at four times the
  solve's cost), `-nodd` turns the endgame off.
- **High precision: the ladder follows long creeps instead of giving up.** On moment-SOS
  hierarchies whose certificates have huge norms (Gram matrices of norm 1e13, condition numbers
  1e21; a user's problems with exact reference values), the interior-point method creeps for a
  hundred iterations and more before it takes off, and three rules of the precision ladder ended
  every level inside the creep and restarted it from an old iterate. A level is now exhausted only
  when its measures no longer follow its steps (an infeasible-start method reduces each residual
  by the product of 1 − α over its steps; a residual that stays where the steps should have halved
  it is at the floor of the precision), the iterate handed to the next precision may have a gap
  below zero down to the complementarity, and on a step below a tenth of the step to the boundary
  the fraction taken is 0.5 instead of 0.9 (the latter drove the iterate off the central path on
  every tiny step). Two of the user's hierarchies are solved to 1e-49 where every setting failed
  before; SDPLIB and the occupation-measure set at `-prec dd` keep their statuses and values on
  every file, six of the H∞ files a decade more accurate.
- **High precision: two measurement defects.** The dual error's search for the smallest shift that
  makes Z positive definite stopped at the end of a grid and reported an error of 1.0 at 100
  digits for an iterate at 4.6e-4; it now searches until the factorization succeeds. The
  tolerances and the measured errors are double-precision numbers: beyond about 400 digits they
  underflowed, and the solve ran until its errors read 0.0e+00. The tolerance is now limited to
  1e-290 and the log says so.
- **Threads on problems with many small blocks and a few huge ones** (a user's structural designs:
  hundreds of blocks of order 3–20 beside one or two of order 1,000–3,000). The loop over the blocks
  ran in parallel over them, and inside it every dense kernel on one thread, so the huge blocks,
  where the work is, ran single-threaded. The few large blocks now run after the loop with all
  threads in their kernels. Same results; the user's 24 files at two threads 1.11 times faster on
  average (one file 2.2×), SDPLIB unchanged.
- **Portability and interfaces.** The task clauses of the threaded sparse Cholesky passed const
  scalars, which gcc before version 9 shares among the tasks instead of copying: wrong
  factorizations with those compilers (a user's cluster with gcc 8); fixed. The MATLAB MEX build on
  Linux failed to link against 64-bit BLAS (five routines without a wrapper); fixed, with a check
  script in the build. The MEX file flushes its log line by line where MATLAB allows it.
- **Facial reduction: a correct dual, or a status that says it is missing.** When the duals of the
  constraints a facial reduction removed could not be rebuilt from the reduced solve, the run was
  reported OPTIMAL by the reduced solve's accuracy while the returned y was infeasible on the problem
  as read (a benchmark of 491 problems: taha1b and four chained-Wood SOS relaxations, dual error 1.0).
  The reduced solve's dual need not extend to the removed constraints even when the dual optimum is
  attained, so the problem is now solved again without the reduction, within `-frfallback` (4) times
  the solve's time, and the better answer returned; failing that, the status is SOLVED TO REDUCED
  ACCURACY with a note that y is not dual feasible for the removed constraints, never OPTIMAL.
- **A symmetry reduction that hurts is undone.** Two CBLIB clique-partitioning problems converged
  badly after an exact automorphism reduction (NUMERICAL DIFFICULTIES at 3e-3 after 50 iterations;
  1e-9 in 12 without it). A solve after such a reduction that ends short of reduced accuracy is now
  repeated without the reduction within `-symfallback` (4) times the solve's time.
- **The automorphism search keeps to its budget.** Its colour refinement ran outside the work budget
  and the gain test came after it: on large sparse polynomial relaxations whose data are all
  distinct the search announced 0.2 s and spent 5 s finding nothing (pop_broyden_1000: 9.2 → 3.9 s
  on one thread). The refinement now counts against the budget, round by round, inside the search
  as well, and stops as soon as its classes rule out a gain.
- **The double-double endgame on larger blocks.** Its fixed size cap (a block of order about 450,
  silent) is replaced by what the memory holds, the work budget deciding (`-ddfactor 4` brings
  trto4, vibra3 and shmup3 to the tolerance); the log says when the endgame is skipped and why. Two
  rules corrected: a first step that leaves the measure where it was no longer ends the endgame,
  and the polished iterate is kept when it wins the comparison with the endgame's point.
- **A dense constraint of low rank** (the row ⟨J, X⟩ = 0 of min-bisection relaxations) has a route
  of its own: 3 n² r operations instead of 2 n³ (G40_mb: the Schur assembly 10.4 → 1.1 s).
- **Memory and input.** A retry with the other method that would not fit in memory is not started:
  the result in hand is returned with a note (diamond_patch had been killed by the system in that
  retry). A non-numeric token in the data section of an SDPA file is an error, no longer a warning
  followed by a solve of a garbled problem.
- **Status notes.** A high-precision run that ends short of its tolerance with a trace of X far
  beyond the data says that either the optimum is not attained or the solution's scale is that
  large (moment-SOS certificates of high order are), and that the primal objective is still a bound.

## Version 1.4.4 (October 2026)

- **Second-order cones next to semidefinite blocks are solved as cones** (`-soc`, `-socmin`). In a
  problem with semidefinite blocks a cone of dimension q used to be solved as a q x q arrow block
  (O(q³) work an iteration and q² unknowns). The self-dual embedding now treats every such cone, and
  every semidefinite block whose data are arrow matrices (a norm constraint written as a matrix
  inequality), as a second-order cone: Nesterov-Todd scaling W = β(2vvᵀ − J), the cone's term of the
  Schur complement β²(A Aᵀ + rank two) formed on the threads, the step length from a quadratic, X
  returned as the rank-two completion of the cone point. A run that ends worse than reduced accuracy
  is repeated with the cones as semidefinite blocks; `-soc 0` keeps the old treatment, `-socmin` sets
  the smallest order. Four threads, before → now (MOSEK 11 for comparison): a synthetic family with
  two cones of dimension 1024, 28.1 → 0.24 s (0.05 s); nearest correlation matrices of order 100,
  30.7 → 5.4 s (21.5 s); noisy matrix completion of order 60, 3.0 → 0.45 s (1.1 s); PhaseLift with
  n = 40, 0.68 → 0.31 s (0.37 s); a robust portfolio with 100 assets, 6.1 → 5.8 s (8.6 s). About
  half the iterations; DIMACS filter48_socp 2.0 → 1.1 s. The errors of large cones on the problem as
  read are computed in closed form (λ_min of an arrow matrix, of the rank-two completion) instead of
  by a dense factorization: two cones of 8192, 15.1 → 4.3 s at one thread.
- **More accurate on ill-posed problems.** The self-dual embedding eliminates the homogenizing
  variable τ through a scalar equation whose terms grow with X; on problems whose solutions are large
  (no strictly feasible point, or nearly so) that equation lost its digits late in the solve. Its
  column is now formed from X, Z and the dual residual alone (the substitution dy = dy' + (dτ/τ) y),
  each iteration in whichever of the two forms has the smaller estimated error (and no longer in the
  first once a step in it leaves the primal residual above twice its prediction). One thread, against
  1.4.3: SDPLIB OPTIMAL 68 → 70 of 92 (hinf1, hinf6); 56 occupation-measure relaxations OPTIMAL 32 → 35,
  numerical difficulties 8 → 7; 69 option-pricing relaxations, numerical difficulties 1 → 0; a user's 23
  structural-optimization relaxations (two threads) OPTIMAL 14 → 19, numerical difficulties 3 → 1, total
  time 2376 → 2016 s. `BRISK_HSDSHIFT=0` turns it off.
- **Facial reduction: the reduced solve is returned when the duals of the removed constraints
  cannot be rebuilt** (the dual optimum of the problem as read is not attained, or a long chain of
  reductions loses them). If the reduced solve is good in itself, its X (feasible for the problem as
  read) is returned with the optimal value in [b'y, ⟨C,X⟩] and a note that y is not dual feasible for
  the removed constraints; before, the problem was solved twice more (the reduced problem by the
  embedding, then the problem without the reduction) and the better of the answers kept. On a user's
  structural-optimization relaxation: numerical difficulties in 205 s → OPTIMAL in 4.2 s, the value
  within 1.2e-8 of the double-double one. `BRISK_FRKEEP=0`: the re-solves as before.
- **The embedding's stall rules follow its path.** In exact arithmetic its residuals fall as θR₀
  (θ the product of the 1 − α(1 − σ)); once a residual exceeds twice that, the progress of the
  current iterate no longer keeps a run going. A frame relaxation without an interior: 33 → 19
  iterations, the same answer; no status changes on SDPLIB, the occupation measures, option pricing
  and the sphere relaxations.
- **The same result at any thread count and under any load, also with several blocks of which one
  is large.** The inverse of Z of a large block was computed by one routine at one thread and by
  another inside the parallel loop over blocks, and the single-precision frame changes of the NT
  scaling were chosen by whether a parallel region was active: now the same arithmetic in both cases.
  The symmetry search's budget is counted in units of work instead of seconds, so a busy machine no
  longer stops it at another point.
- **Fixes.** The chordal conversion's density test (and three other tests of the pattern density of
  large blocks) counted an entry once for every constraint that touches it; they count the union of
  the patterns now (an AC-OPF relaxation with the line limits as cones: 4.8 → 0.74 s). A data race in
  the threaded Schur assembly (its tile settings read lazily by several threads; found with
  ThreadSanitizer). The library's copy of X did not check its allocations: under a memory cap it
  crashed after the solve; now it reports that X cannot be returned and returns y and the objectives.
- **macOS on Intel: the post-link check no longer removes good binaries.** Clang places switch jump
  tables inside the code on x86-64, and the check took those bytes, which no disassembler decodes,
  for a damaged link and deleted `brisk` and `libbrisk.dylib`. It now compares the linked file with
  the objects that went into it: a word counts as damage only if the compiler did not write it.
  The MATLAB build, which keeps no objects, is checked only on Apple silicon. Thanks to the user who
  found the cause.

## Version 1.4.3 (October 2026)

- **macOS: the same result from run to run and for any thread count.** Two properties of Apple's
  Accelerate made runs of the same problem differ in the last digits, which the interior-point
  method can amplify into other iteration counts:
  - before macOS 15, Accelerate ran threads of its own even under `-threads 1`; BRISK now sets
    `VECLIB_MAXIMUM_THREADS=1` in its process unless the variable is set (on macOS 15 and later it
    asks Accelerate for one thread, as before; `BRISK_BLASMT=1` keeps Accelerate's threads);
  - Accelerate rounds some vector operations differently depending on where the vectors lie in
    memory; BRISK now aligns its arrays to 256 bytes on macOS and keeps its work vectors in the
    same place whatever the thread count.

  Measured on an Apple M3 under macOS 14: before, 3–5 % of the runs of SDPLIB theta4 at one thread
  and 1–8 % of those of gpp124-1 at seven threads ended differently (other iteration counts, once
  with a reduced-accuracy status), and one thread gave other digits than several on theta3 and
  theta6; now every run gives the same result, at 1 to 8 threads. SDPLIB at one thread about 7 %
  faster, at four threads unchanged.
- **The same result when a problem is solved again in the same process** (Python, Julia, MATLAB,
  the C library), on every platform. Two randomized steps of the presolve, the detection of
  low-rank constraint matrices and the block diagonalization of the symmetry reduction, now start
  from their seeds at each solve; before, a second solve of the same problem could take other
  low-rank factors and end with other digits or, rarely, another status. Results from the command
  line are unchanged.
- **macOS build: the linked binaries are checked.** The linker of the command-line tools of Xcode
  15.0 corrupted one instruction of the solver (a crash with "illegal instruction" in the cone
  solver). With that linker the build now uses Apple's classic linker, and on macOS every link
  (the command-line program, the library, the MATLAB MEX file) is followed by a check that
  disassembles the result (`tools/link_check.sh`); a damaged binary is linked again with the
  classic linker, or removed with a message. `BRISK_LINKCHECK=0` turns the check off. Updating
  the command-line tools is recommended.

## Version 1.4.2 (October 2026)

- **A Burer-Monteiro solver for large sparse problems with low-rank solutions** (`-bm`). X = R Rᵀ
  with R of n × r; every operation is a product of a sparse matrix on the data's pattern with the
  factor, and nothing of size n² is formed. It runs by default, before the interior-point method,
  on two kinds of problems with one semidefinite block:
  - every constraint fixes a diagonal entry and the order is 500 or more (max-cut and the other
    relaxations over {−1,1}ⁿ): coordinate steps on the product of spheres, then a Riemannian trust
    region, until the gap to a lower bound is within the tolerance. The bound comes from the dual
    matrix Z made positive semidefinite by a shift δ that a sparse Cholesky factorization of Z + δI
    confirms (where that factorization would fill, the bound is reported as an estimate);
  - every constraint fixes one entry (matrix completion) and the interior-point method's Schur
    complement does not fit in memory: an augmented Lagrangian method with L-BFGS and an exact line
    search.

  If it misses the tolerance within half the time limit, the interior-point method with the factored Schur complement follows; `-bm 0` turns
  it off, `-bm 1` uses it for any problem with one semidefinite block. Four threads, the default
  tolerance 1e-8, the same optimal values: maxG55 (order 5000) 46 → 1.5 s, maxG60 (7000) 79 → 3.3 s,
  G55mc 39 → 1.8 s, checker_1.5 23.5 → 0.9 s, ice_2.0 119 → 4.4 s, p_auss2_3.0 127 → 8.9 s; a
  matrix-completion problem with 59,937 constraints 53 → 0.4 s. Against LoRADS (its CPU release, on
  the classes of its paper; BRISK at `-tol 1e-6` with a certified bound): matrix completion 4-9 times
  faster (1.5 million constraints in 9.6 s, where LoRADS did not finish in 900 s), max-cut on Gset
  graphs 2.3 times faster in the geometric mean, Mittelmann's checker_1.5, ice_2.0 and p_auss2_3.0
  6-41 times faster, and planar graphs of 65,536 to 262,144 nodes solved in 5 to 14 minutes.
- **`-blkscale 1`**: a diagonal congruence scaling of the semidefinite blocks (X = D X' D, D from
  Ruiz iterations on the data, powers of two), off by default.

## Version 1.4.1 (October 2026)

- **macOS: the dense Cholesky factorization runs as a task graph again.** The OpenMP runtime that
  BRISK bundles for compilers without one (Apple's clang on macOS, and the MATLAB MEX file there)
  now supports task dependences (`depend` clauses). The macOS build of 1.4 used the
  factorization's panel loop instead (the updates of each panel in parallel, the panels one after
  another); with the task graph the panels overlap again. Measured on Linux with the bundled
  runtime, four threads: factorizations of order 3000 to 11000 take 9–22 % less time than with
  the panel loop and are within 10 % of GCC's runtime, with the same factor bit for bit; nine
  problems with large dense blocks take 0.95 of the panel loop's time in the geometric mean. Builds
  with GCC (Linux) are unchanged.

## Version 1.4 (October 2026)

Faster on large dense blocks and on moment relaxations of polynomial optimization, the same
result for any thread count, and a thread count that follows the free cores of a busy machine.
On 121 problems taken from every class of the development benchmark (SDPLIB, Mittelmann's
benchmark, max-cut and theta families, moment and sum-of-squares relaxations, structural
design, truss and vibration problems, AC optimal power flow, DIMACS, second-order cone and
linear programs; four threads, one machine) 1.4 takes 0.76 of 1.3.2's time in the geometric
mean and 0.46 in total (0.40 of MOSEK 11's in the geometric mean), and solves 119 of the 121
against 117 (MOSEK: 111). No class is slower: the classes near parity, timed four times, are
within 3 % of 1.3.2 in their medians. Five problems end with a better status, one (qap9, at
1.1e-8 against the tolerance 1e-8) with a worse one.

- **Large blocks whose dual matrix stays sparse: dense X, sparse Z.** In max-cut, box-QP and
  structural-design relaxations the dual matrix Z = C − A'(y) keeps the pattern of the data while
  X is dense. In the HKM direction the inverse of Z, its products and the dual step length now
  come from a sparse Cholesky factor of Z under a fill-reducing ordering; X keeps its dense
  factor. Automatic for blocks of order 200 or more whose factor has at most 0.1 n² nonzeros
  (`-zsparse`, `-zsparsefill`).
- **One large block uses all cores, and the result does not depend on how many there are.** The
  dense Cholesky factorization runs as a task graph of tiles that grow with the order; products
  and triangular solves with many right-hand sides, the passes over the n² entries of a block,
  the reduction to tridiagonal form and the dense Schur solves with one right-hand side run on
  the threads. Every sum is taken in a fixed order, so the iterates are the same bits for any
  thread count, also when the count changes during a solve (checked at one to four threads and
  with a count changing from iteration to iteration, on every path:
  dense, sparse and envelope Schur complements, chordal and symmetry reductions, the first-order,
  matrix-free, cone, LP, low-rank and high-precision solvers; decisions taken by the clock, such
  as the time budget of the symmetry search, still depend on the machine's speed and load). With
  the sparse Z above, at four
  threads: maxG32 (order 2000) 21.4 → 3.4 s, G40mc 25.9 → 5.9 s, checker_1.5 143 → 21 s,
  theta12 145 → 76 s, vibra5 506 → 149 s.
- **Moment relaxations of polynomial optimization.** On a user's benchmark of 72 relaxations of
  random polynomial problems over a ball, a box and an ellipsoid (four threads), 1.3.2 took
  1828 s and MOSEK 11 1546 s; 1.4 takes 575 s with fewer iterations than MOSEK (477 against
  532), all solved to 1e-8. What changed:
  - the Schur complement of a localizing block is assembled from the much smaller one of its
    classes of entries (entries that appear in the same constraints with the same values;
    automatic, `-cls`);
  - a relaxation whose largest block is a moment matrix with localizing blocks is solved in the
    self-dual embedding with the NT direction from the centred start X = 0.3 I, Z = I, y = 0
    (`-hsddir`, `-init 3`);
  - the Schur complement is assembled in single precision while the residuals are above 1e-3
    (it was already factored in single precision, with conjugate-gradient refinement), and
    factored in double precision once the residuals and the gap are below 1e-6;
  - at the end, a longer last step when the predicted measures meet the tolerance, and the
    primal residual corrected in the metric of the last iteration with the factor at hand,
    instead of further iterations;
  - a relaxation over an ellipsoid is rewritten in coordinates in which the ellipsoid is the
    unit ball, solved, and its solution mapped back and checked on the problem as given (the
    user's 24 ellipsoid relaxations: 170 → 139 iterations; MOSEK 162).
- **The solve stops on the measures it is judged by.** Once the best iterate meets the tolerance
  in the DIMACS measures from which the status is set, with a factor two to spare, and an
  iteration does not improve on it, the solve returns it. The loop's own measures are scaled
  differently (by the 2-norms of b and C instead of the 1-norms) and could keep it iterating at
  their floor: thetaG51 now takes 14 iterations whatever the last bits of b (13–19 before, with
  b perturbed by a few units in the last place).
- **The thread count follows the free cores; `-threads k` is an upper limit.** On Linux the
  interior-point solve uses fewer threads while other processes occupy its cores, and more again
  when they are free; a cpuset or a container counts only its own cores. On four cores with
  three taken, 29 test problems went from 147 to 61 s. `BRISK_NOBUSY=1` keeps exactly k threads.
- **macOS 15 and later: Accelerate on one thread under BRISK's own.** Accelerate threaded its own
  calls (200–400 % CPU at `-threads 1`, and different iterates from run to run).
- **The end of the solve, option by option.** OPTIONS.md names, for each line at the end of the
  log, the flag that turns it off and how it is given in each interface; the texts of
  `nopolish`, `nopolishr` and `nopolishx` corrected.
- **Fixed:** on large problems under a memory limit (`ulimit -v`) a segmentation fault where
  "out of memory" was meant.

## Version 1.3.2 (October 2026)

- **A point that missed the tolerance has its primal feasibility restored in the square-root
  metric of X** before it is returned. On problems without an interior (many relaxations of
  polynomial optimization) the Schur complement is numerically singular in the last
  iterations: the Newton direction no longer satisfies the primal equations, the primal
  residual rises to about 1e-6 while the dual residual and the complementarity keep falling,
  and the correction applied so far, which solves with that same matrix, could not repair
  it. The new correction, X ← X^½ (I + W) X^½ with W chosen so that A(X) = b, keeps X positive
  semidefinite and the complementarity where it was, and its matrix has the square root of the
  condition number. It is applied to the iterate with the smallest dual residual and
  complementarity, which is now kept as well as the iterate with the smallest largest error.
  On a set of 56 moment-SOS relaxations: 32 → 34 solved to 1e-8, six more accurate
  (attr_henon_d10_K 2.9e-7 → 1.2e-8, roa_dint_d8_K 3.9e-8 → 3.7e-9, roa_vdp_d12_I
  7.7e-8 → 1.1e-8), none less; SDPLIB unchanged. On a user's relaxations of structural
  optimization (blocks of order 450): primal residual 2e-7 → 7e-14, largest error
  8e-8 → 6e-11 on one, and on another a re-solve by the other method that took two thirds of
  the time is no longer needed. `-nopolishr` turns it off. Where the error is in the
  complementarity itself the result stays at reduced accuracy; `-prec dd` is the way there.

- **The same correction is a stopping test in the self-dual embedding:** once the dual
  residual and the complementarity are within half the tolerance and only the primal residual
  is not, the current iterate is corrected and the run stops if the corrected point passes
  all six error measures. The iterations this replaces could not repair the primal residual.
- **The automatic choice of the first method counts the assembly of the Schur complement.**
  The embedding ran first when its extra dense work was small next to the factorization of
  the Schur complement. On problems with a few thousand constraints that have wide rows on
  blocks of order 250–800 the assembly, not the factorization, is most of an iteration; they
  started with the infeasible-start method, which fails on problems without an interior, and
  then ran the embedding as well. The embedding is now also first when its extra work is at
  most half of factorization plus assembly (`-hsdfirstasm`). On eight such relaxations (two
  threads) the total time went from 1487 to 738 s, with two more solved to 1e-8; where the
  first method had succeeded the solve is 10–30 % slower. Max-cut, graph-partitioning and the
  other problems with large dense blocks and a cheap Schur complement are not affected.
- **The advice at the end of the log is written in the caller's syntax and names the way to a
  guaranteed bound.** The last lines of a log say how to get more accuracy (`acc high`, the
  high-precision solver `prec dd`) and now also how to get a guaranteed bound on the optimal
  value from a certified feasible point (`bound`, and `certify` for the rigorous check).
  Each option is shown as it is typed where the solve was started: `-acc high` on the command
  line, `"acc": "high"` in the `options` of the Python function that was called,
  `acc="high"` in CVXPY's `prob.solve`, `acc = "high"` as a keyword in Julia,
  `set_attribute(model, "acc", "high")` in JuMP, `opts.acc = 'high'` in MATLAB, the strings
  `"-acc", "high"` in C. What was already asked for is not advised again, and a
  high-precision log ends with the lines on the bound. A second-order cone problem solved
  through an interface now ends with the summary block as well.
- **Fixes:** MATLAB/Octave `brisk_sedumi` failed on a problem with a single constraint; a
  SeDuMi or CBF file without PSD blocks solved with `-conesolver 0` printed its summary twice.

## Version 1.3.1 (October 2026)

- **The high-precision solver applies the reductions of the double-precision solver**
  (`-prec dd`, `qd`, digits): sign symmetries; permutation symmetries (the constraints of an
  orbit summed, blocks that the group exchanges reduced to one), with the group verified
  entry by entry in the working precision; the block diagonalisation of the data's matrix
  \*-algebra, with a basis computed and verified in the working precision; and the chordal
  decomposition where the banded factorization of the Schur complement can use it. The
  solution is mapped back and measured on the problem as read. One core, `-prec dd`:
  roa_brockett_d4_I 0.60 → 0.07 s, roa_acrobot_d4_I 23.9 → 5.2 s, neu2 (3,003 constraints, a
  block of 252, group of order 120) 487 → 6 s, cnhil10 more than 600 → 0.3 s, a banded
  max-cut problem with n = 1000 87 → 5.6 s. Not with `-bound`, `-fom`, `-lralm`.
- **The double-double endgame handles free variables** (a bordered system instead of two
  nonnegative columns without an interior), factors the Schur complement as a sparse matrix
  and skips linearly dependent rows. The 69 option-pricing relaxations of the POEMA database:
  38 optimal in 1.2.1 → 68, in less time (5.1 against 7.4 s in all).
- **The double-double continuation of 1.3 is removed.** It ran the high-precision solver from
  the returned point of a small problem and could double the time of a run; the endgame now
  does that work inside the solve.
- **The log ends with the ways to more accuracy** after a solve in standard precision:
  `-acc high` (tolerance 1e-10, still in double precision arithmetic) and the high-precision
  solver `-prec dd`, `-prec qd`, `-prec <digits>`.
- **Schur formation:** the choice between the two row-product paths follows the block order
  (suggested by a user and fitted on his relaxations of structural optimization): 5–20 %
  faster formation on blocks of order 550–800 whose staircase holds 67–86 % of the products.
- **Fix: the symmetry search missed every permutation symmetry of a problem whose objective
  matrix has off-diagonal entries of the same value throughout** (the theta problem of a
  vertex-transitive graph, C = J): the initial colouring of the indices depended on their
  order.
- **Fix: bound OpenMP threads all ran on one core on the command line** (`OMP_PROC_BIND`,
  `OMP_PLACES`; reported with an analysis and a patch by a user). The solver restarts itself
  once so that OpenBLAS starts with one thread, and the restarted process inherited the
  affinity mask of the initial thread, which the OpenMP runtime had already pinned. The mask
  is now restored to the runtime's places before the restart (theta6 with six bound threads:
  9.7 → 4.7 s in the report). The interfaces were not affected. `make bindtest` checks it.

## Version 1.3 (October 2026)

- **A summary at the end of every log:** the problem as read, every preprocessing step
  applied and what it changed, the engine and method, every re-solve, method switch,
  double-double endgame or continuation, crossover and bound, the time, the number of
  threads, the six DIMACS errors, and the closing line `Solved to DIMACS error e` (or the infeasibility verdict with
  whether the returned point is a certificate). The `status:` line and the exit codes are
  unchanged; `BRISK_NOSUMMARY=1` leaves the block out.
- **Double-double continuation of small problems** (removed in 1.3.1)**:** a problem with at most 1,200 constraints
  that ends short of the tolerance in double precision continues in double-double from its
  point, within twice the double time; the double result stands when that does not do
  better. The 69 option-pricing relaxations of the POEMA database: 38 optimal → 69; on SDPLIB
  hinf12, hinf13, gpp124-1, qap6, qap7 and qap8 become optimal. `-nodd` turns it off.
- **The matrix-free interior-point method is tried first automatically** (`-mftry`, default 1)
  on problems with one to four dense blocks whose Schur factorization is estimated at 3.5
  matrix-free solves or more — also when it would not fit in memory, where the first-order
  engine is the fallback. The attempt is limited in work; unless it ends optimal the standard
  method follows, from the attempt's iterate when it got near. Truss topology and vibration
  problems (POEMA): tru11 108 → 3 s, vib11 123 → 16 s, tru13 905 → 305 s, tru15 and vib15
  (25,200 constraints) and tru17 (41,616) solved where 1.2 ran out of memory; an SOS
  relaxation with 46,375 constraints 24 s instead of a time limit.
- **The matrix-free method itself** (`-mfipm 1`): the preconditioner takes the scaling matrix
  scaled or unscaled per block; truss and vibration problems 3–4× faster than in 1.2. The
  hybrid `-mfipm 2` hands off at a merit of 1e-3 (`-mfhand`).
- **A faster embedding step:** the second-order term re-evaluated at the direction that is
  taken, and a longer step after kept passes (`-hsdhoc 4`, `-hsdnb 0.3`); dense moment
  relaxations take 6–7 iterations where 1.2 took 7–10.
- **Linear programs:** a faster sparse factorization (relaxed supernodes, a left-looking
  update); Netlib 25 % faster.
- **Schur formation through precomputed positions** (contributed by a user): 17–20 % off the
  assembly where it is the cost (Bex2_1_5, neosfbr25).
- **Memory limits follow the machine:** the limit of the process's own cgroup, `ulimit -v`;
  the internal caps grow with the memory above 8 GB; `-v` prints the limit.
- **Infeasibility verdicts** say whether the returned point is a Farkas ray of the data as
  read (after a facial reduction it need not be: a weakly infeasible problem has no ray).
- **Fixes:** a double free in the symmetry reduction and a heap overflow in the free-variable
  elimination (reported with patches by a user); the algebra block diagonalisation no longer
  applies where it would make the data dense; a late dense Schur complement restarts with the
  first-order engine instead of exiting with advice; the first-order engine's single-precision
  phase no longer stalls; a segmentation fault where neither the Schur complement nor the
  Gram factor fits; the `-fomssnafter` text.

## Version 1.2.1 (October 2026)

- The log states the number of threads the solver uses: a line `Number of threads: k` after
  the solver's banner, in every interface (not in quiet mode). The SOCP solver and the solver
  for linear programs are sequential and report 1.

## Version 1.2 (October 2026)

- **Second-order cones.** Problems with free variables, linear variables, second-order and
  rotated second-order cones, with or without semidefinite blocks. A problem without
  semidefinite blocks goes to an SOCP solver of its own (homogeneous model, sparse
  factorization of the reduced KKT system), which returns certificates of infeasibility.
  - Input in SeDuMi format: `brisk problem.mat` (a MAT-file with `A`, `b`, `c`, `K`),
    `brisk_solve_sedumi` in the C library, `brisk.solve_sedumi` in Python,
    `Brisk.solve_sedumi` in Julia, `brisk_sedumi` with `K.q` and `K.r` in MATLAB and Octave.
  - Second-order and rotated second-order cone constraints in CVXPY and JuMP models.
  - CBF files (the format of CBLIB), plain or gzipped: `brisk problem.cbf`. Integer variables
    are relaxed with a message.
- **Linear programs from MPS files**: `brisk problem.mps` (free or fixed format). A presolve
  with an exact postsolve and an interior-point method for linear programs (upper bounds as
  bounds, a nested dissection ordering). Options `-lppresolve`, `-lpmethod`, `-lpcorr`. The
  solution is an interior one: there is no crossover to a basis.
- **Matrix-free interior-point method** (`-mfipm 1`): no projection of the primal direction, a
  step length without cancellation. Truss topology problems with tens of thousands of
  constraints are solved in minutes on one core (the largest ones to an accuracy of 1e-7
  rather than 1e-8). The method is not chosen automatically. `-mfipm 2` is a hybrid: the matrix-free method
  while its conjugate gradients are cheap, then the interior-point method with the factored Schur complement from its iterate.
- **Semidefinite programs**: the Schur complement of constraint matrices with small row
  supports is assembled only where later constraints read it (dense moment relaxations
  without symmetry: 10-40 % faster); a symmetry reduction is also applied when the estimated
  work shrinks by `symmin` (few blocks, many constraints).
- **Rigorous bounds for large problems**: `-certify` beyond 6,000 constraints (sparse Gram
  matrix); `-boundanchor <file>`.
- **MATLAB on Linux**: `build_brisk_mex` links MATLAB's own BLAS and LAPACK.
- When the homogeneous embedding stops early and the solve continues with the standard
  method, the log says why.
- README: a section on the reproducibility of runs (a threaded BLAS can change the last digits
  from run to run; BRISK's own code path is deterministic).

## Version 1.1 (October 2026)

- **High precision**: `-prec dd | qd | <digits>` solves in double-double (about 32 digits),
  quad-double (about 64) or a variable precision, with the solver's own arithmetic: no
  external library. From every interface (`prec` in Python, Julia, MATLAB and Octave).
  - The interior-point method starts from the double-precision solution and goes up a ladder
    of precisions; it ends quadratically (one to three iterations in the higher precisions).
    With `-fom 1` or `-lralm 1` a first-order method runs in high precision instead.
  - The numbers of an SDPA file are read exactly as written. A presolve in the working
    precision (free variables, simple faces) with an exact postsolve; blocks are split by
    their sparsity pattern; a sparse Schur complement (many small blocks) is reordered and
    factored within its envelope.
  - `-hptol` sets the tolerance. When the precision is exhausted short of it (problems
    without an interior), the solve continues in the next precision (`-hpext`). New status
    PRECISION LIMIT (exit code 10).
- **Rigorous bounds in high precision**: `-bound p|d` with `-prec` builds and checks the
  certificate in high precision and prints the bound with all the digits; `-certify-x` /
  `-certify-y` with `-prec` check a given certificate.
- **All the digits of a high-precision solution**: `-x`, `-y`, `-z` files; `brisk_hp_text` in
  the library; `brisk.hp_solution()` in Python (Decimal, or any type built from a string);
  `Brisk.hp_solution()` in Julia (BigFloat). MATLAB and Octave return doubles.
- Fixed: a memory leak in the symmetry reduction when it returned early.

## Version 1.0 (October 2026)

First public release.

- Primal-dual interior-point method for SDP with LP blocks: Mehrotra predictor-corrector, the
  homogeneous self-dual embedding and the infeasible start, HKM and NT directions, each the
  other's fallback.
- Presolve, undone on return: facial reduction, free variables, the dual form, chordal
  decomposition, exact sign and permutation symmetry reduction, block structure shared by the
  data matrices.
- Sparse and low-rank Schur complement routes; sparse Cholesky with the AMD ordering.
- Infeasibility detection; guaranteed bounds (`-bound`) with a rigorous check (`-certify`).
- Beyond the interior-point method: a first-order engine (`-fom`), a matrix-free
  interior-point method (`-mfipm`), and an experimental low-rank method (`-lralm`).
- Interfaces: command line, C library, Python (with CVXPY), Julia (with JuMP/MathOptInterface),
  MATLAB and GNU Octave. Every option can be passed from every interface (OPTIONS.md).

Known limitations: the macOS build has not been tested on a Mac; time limits are checked
between iterations; the dual bound's certificate can be slow on problems solved in the dual
form.
