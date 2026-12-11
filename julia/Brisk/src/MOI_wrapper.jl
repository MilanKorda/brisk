# MathOptInterface wrapper of BRISK.
#
# The model, after MOI's bridges, is
#
#     min / max  a0'x + c0   s.t.  A_k x + b_k in K_k,
#     K_k in {Zeros, Nonnegatives, SecondOrderCone, RotatedSecondOrderCone,
#             PositiveSemidefiniteConeTriangle}.
#
# A model with second-order cones, or with linear constraints only, is passed in SeDuMi form
# (`_build_cone`, `Brisk.ConeData`): BRISK's SOCP solver takes it when there is no
# semidefinite constraint, the semidefinite solver otherwise (second-order cones as arrow
# blocks). A model with Zeros, Nonnegatives and semidefinite constraints only is handed to BRISK in one of two SDPA forms (`_build_image`, `_build_kernel`; the
# optimizer attribute "form" = "auto" (default), "image" or "kernel"):
#
# IMAGE form - x free, the SDPA primal  min c'x  s.t.  F(x) = sum_j x_j F_j - F0 >= 0: one SDP
#   block per PSD constraint (F_j = the coefficients of x_j, F0 = -b), one LP block with the
#   Nonnegatives rows and, for every Zeros row a'x + b = 0, the pair a'x + b >= 0, -a'x - b >= 0
#   (split free variables of BRISK's (P), which its presolve eliminates). The natural form of
#   moment relaxations (free moments in LMIs). Rows of BRISK's Schur complement: the variables.
#
# KERNEL form - BRISK's (P)  min <C,X>  s.t.  <A_i,X> = b_i,  X in K. A cone constraint whose
#   rows are exactly distinct variables (coefficient 1, no constant; what JuMP creates for
#   `@variable(model, X[1:n,1:n], PSD)` or `x >= 0`) is a VARIABLE BLOCK: its variables are
#   entries of X. Every other cone constraint gets a slack block S = A x + b (one row per
#   entry: S - A x = b); every Zeros row is a row; variables in no variable block are split
#   pairs x = x+ - x- in the LP block. The natural form of SOS programs and of SDPs over
#   matrix variables. Rows: the equalities plus the slack entries.
#
# "auto" counts the rows left after the split pairs are eliminated (BRISK's presolve removes
# one row per pair): image  n_vars - n_zeros,  kernel  n_zeros + n_slack_rows - n_free, and
# takes the form with fewer pairs unless the other has less than half its rows (the rule of
# BRISK's dual form). So JuMP's PSD-variable models (SOS, max-cut) go in the kernel form
# and moment relaxations in the image form. BRISK's own automatic dual form would find the
# cheap side of either file too, but only after its presolve has paid for the expensive one,
# and its automatic first-order rule looks at the row count of the file as given (ISSUES 22),
# so the choice is made here.
#
# Solutions (BRISK: X of (P), y, Z = C - A'y of (D); duals follow MOI's conventions, in which
# PositiveSemidefiniteConeTriangle is self-dual under set_dot, i.e. the dual of entry (i,j) is
# the (i,j) entry of the dual matrix):
#   image:  x = -y;  duals: PSD row (i,j) -> X_ij, Nonnegatives row -> X_lp, Zeros row ->
#           X_lp(+) - X_lp(-)
#   kernel: x from X (a free variable: X_lp(+) - X_lp(-));  duals: variable-block row -> Z at
#           the variable's entry, slack row -> Z at the slack entry, Zeros row -> y_i
#   both:   constraint primals A x + b computed here from the data; the dual objective from
#           the duals.
# Infeasibility: BRISK's statuses refer to its (P) and (D). In the image form (P) is MOI's dual
# (BRISK "PRIMAL INFEASIBLE" = MOI DUAL_INFEASIBLE with the primal ray -y), in the kernel form
# (P) is MOI's primal (BRISK "PRIMAL INFEASIBLE" = MOI INFEASIBLE with the dual ray from y and
# Z - C). BRISK returns the diverging iterate: certificates are scaled to unit max-norm.
# Variables in no constraint are left out; an objective term on one makes the problem unbounded
# when the rest is feasible.

MOI.Utilities.@product_of_sets(
    _Cones,
    MOI.Zeros,
    MOI.Nonnegatives,
    MOI.PositiveSemidefiniteConeTriangle,
    MOI.SecondOrderCone,
    MOI.RotatedSecondOrderCone,
)

const _SUPPORTED_SETS = Union{MOI.Zeros,MOI.Nonnegatives,MOI.PositiveSemidefiniteConeTriangle,
                              MOI.SecondOrderCone,MOI.RotatedSecondOrderCone}

const OptimizerCache = MOI.Utilities.GenericModel{
    Float64,
    MOI.Utilities.ObjectiveContainer{Float64},
    MOI.Utilities.VariablesContainer{Float64},
    MOI.Utilities.MatrixOfConstraints{
        Float64,
        MOI.Utilities.MutableSparseMatrixCSC{Float64,Int,MOI.Utilities.OneBasedIndexing},
        Vector{Float64},
        _Cones{Float64},
    },
}

"""
    Brisk.SDPAData

The SDPA problem built from an MOI model (the arguments of `Brisk.solve_sdpa_data`), with the
maps back to the model: `form` is `:image` or `:kernel` (see `src/MOI_wrapper.jl`). Kept by
the optimizer after `copy_to` (`Brisk.sdpa_data(optimizer)`).
"""
struct SDPAData
    form::Symbol
    m::Int                          # SDPA m (image: variables; kernel: rows)
    blocksizes::Vector{Int}
    c::Vector{Float64}
    mat::Vector{Int32}
    blk::Vector{Int32}
    i::Vector{Int32}
    j::Vector{Int32}
    v::Vector{Float64}
    nzeros::Int                     # Zeros rows of the model (the first rows of A)
    roww::Vector{Float64}           # model row -> weight in set_dot (2: off-diagonal PSD entry)
    # where each model row's dual lives: image - its entry of X; kernel - its entry of Z
    # (variable-block and slack rows) or its row of y (rowt, Zeros rows)
    rowblk::Vector{Int32}
    rowi::Vector{Int32}
    rowj::Vector{Int32}
    rowt::Vector{Int32}             # kernel: model row -> SDPA row (0: a variable-block row)
    lpblock::Int                    # the LP block (0: none)
    # model variable -> SDPA: image - its index (0: in no constraint); kernel - kind (0 in no
    # constraint, 1 an entry (varblk, vari, varj) of X, 2 a split pair at LP entries vari, vari+1)
    col::Vector{Int}
    varkind::Vector{Int8}
    varblk::Vector{Int32}
    vari::Vector{Int32}
    varj::Vector{Int32}
    cvar::Vector{Float64}           # kernel: C at the variable's entry (for ray duals)
end

"""
    Brisk.ConeData

The SeDuMi form of an MOI model with second-order cones, or of one without semidefinite
constraints (the arguments of `Brisk.solve_sedumi`): the model  min a0'x  s.t.  A x + b in K
is the SeDuMi dual  max b_s'y  s.t.  c_s - A_s'y in K  with y = x (the variables in some
constraint, `col`), A_s' = -A, c_s = b, b_s = -a0 (a0 when maximizing); the SeDuMi primal
variable is the model's dual. `rowcol[r]` is the SeDuMi column of row r (a semidefinite
triangle entry (i, j): the entry (i, j) of its d x d block, which also has (j, i)).
"""
struct ConeData
    m::Int
    n::Int
    Ap::Vector{Cint}
    Ai::Vector{Cint}
    Ax::Vector{Cdouble}
    b::Vector{Cdouble}
    c::Vector{Cdouble}
    nf::Int
    nl::Int
    q::Vector{Cint}
    r::Vector{Cint}
    s::Vector{Cint}
    col::Vector{Int}
    rowcol::Vector{Int}
    roww::Vector{Float64}
end

# (26 October 2026) a convex QP, min 1/2 x'Hx + c'x s.t. rl <= A x <= ru: a model with a quadratic objective and linear
# constraints only (the cache's rows: Zeros, then Nonnegatives, A x + b in the set). H's lower triangle and A by columns,
# 0-based, as brisk_qp_create takes them, with the sense applied (a maximization is solved as min -f); Q, a and c0 are the
# objective as written (f = 1/2 x'Qx + a'x + c0)
struct _QpData
    n::Int
    m::Int
    Hp::Vector{Cint}
    Hi::Vector{Cint}
    Hx::Vector{Cdouble}
    c::Vector{Cdouble}
    Ap::Vector{Cint}
    Ai::Vector{Cint}
    Ax::Vector{Cdouble}
    rl::Vector{Cdouble}
    ru::Vector{Cdouble}
    Q::SparseArrays.SparseMatrixCSC{Float64,Int}
    a::Vector{Float64}
    c0::Float64
end

# BRISK's QP model (brisk_qp_create, the method chosen as by brisk_solve_qp: -qpauto), kept across MOI.empty!: a JuMP
# model re-solved after a change of bounds, constraint constants or the objective's linear part is copied again with the
# same H and A, and the model is then re-solved from the previous active set after its row bounds and cost are updated
mutable struct _QpHandle
    model::QpModel          # (freed with it: QpModel's finalizer)
    data::_QpData
    opts::Vector{String}
end

mutable struct _Solution
    termination::MOI.TerminationStatusCode
    primal_status::MOI.ResultStatusCode
    dual_status::MOI.ResultStatusCode
    raw_status::String
    x::Vector{Float64}
    s::Vector{Float64}
    dual::Vector{Float64}
    objective::Float64
    dual_objective::Float64
    solve_time::Float64
    iterations::Int
    dimacs::NTuple{6,Float64}
    result::Union{Nothing,Result,ConeResult}
end

"""
    Brisk.Optimizer()

A MathOptInterface optimizer for BRISK: `JuMP.Model(Brisk.Optimizer)`.

Attributes: `MOI.Silent`, `MOI.TimeLimitSec` (BRISK's `-timelimit`), `MOI.NumberOfThreads`
(`-threads`), and any BRISK option as a `MOI.RawOptimizerAttribute`, e.g.
`set_attribute(model, "acc", "high")`, `set_attribute(model, "fom", 1)`,
`set_attribute(model, "nohsd", true)`. Raw attributes of the wrapper itself:

  * `"output"`: `:julia` (default: BRISK's messages through Julia's `stdout`), `:stdout`
    (written by C), `:silent`;
  * `"form"`: `"auto"` (default), `"image"` or `"kernel"`: the SDPA form the model is
    passed in (see `src/MOI_wrapper.jl`);
  * `"socpsolver"` (earlier `"conesolver"`): `1` (default) or `0`. A model without semidefinite constraints (linear
    and second-order cone constraints only) is solved by BRISK's SOCP solver;
    `0` sends it to the semidefinite solver. Models with `MOI.SecondOrderCone` or
    `MOI.RotatedSecondOrderCone` constraints are passed in SeDuMi form (`Brisk.ConeData`);
  * `"write_sdpa"`: a file name; the SDPA file of the model is written there before each
    solve, so that `./brisk file` reproduces it.

After a solve, `Brisk.DIMACSErrors()` gives BRISK's six DIMACS errors and
`Brisk.RawResult()` the `Brisk.Result` in BRISK's own convention.
"""
mutable struct Optimizer <: MOI.AbstractOptimizer
    options::Dict{String,Any}
    silent::Bool
    time_limit::Union{Nothing,Float64}
    threads::Union{Nothing,Int}
    cache::Union{Nothing,OptimizerCache}
    data::Union{Nothing,SDPAData}
    cone::Union{Nothing,ConeData}
    sense::MOI.OptimizationSense
    a0::Vector{Float64}
    c0::Float64
    solution::Union{Nothing,_Solution}
    qp::Union{Nothing,_QpData}
    qpm::Union{Nothing,_QpHandle}
    function Optimizer()
        return new(Dict{String,Any}(), false, nothing, nothing, nothing, nothing, nothing,
                   MOI.FEASIBILITY_SENSE, Float64[], 0.0, nothing, nothing, nothing)
    end
end

MOI.get(::Optimizer, ::MOI.SolverName) = "BRISK"
MOI.get(::Optimizer, ::MOI.SolverVersion) = version()

function MOI.is_empty(o::Optimizer)
    return o.cache === nothing && o.solution === nothing
end

function MOI.empty!(o::Optimizer)
    o.cache = nothing
    o.data = nothing
    o.cone = nothing
    o.solution = nothing
    o.sense = MOI.FEASIBILITY_SENSE
    o.a0 = Float64[]
    o.c0 = 0.0
    o.qp = nothing          # (the QP model o.qpm is kept: the next solve of the same QP is warm-started)
    return
end

# ---- parameters ---------------------------------------------------------------------------

MOI.supports(::Optimizer, ::MOI.Silent) = true
MOI.get(o::Optimizer, ::MOI.Silent) = o.silent
MOI.set(o::Optimizer, ::MOI.Silent, v::Bool) = (o.silent = v; nothing)

MOI.supports(::Optimizer, ::MOI.TimeLimitSec) = true
MOI.get(o::Optimizer, ::MOI.TimeLimitSec) = o.time_limit
MOI.set(o::Optimizer, ::MOI.TimeLimitSec, v::Real) = (o.time_limit = Float64(v); nothing)
MOI.set(o::Optimizer, ::MOI.TimeLimitSec, ::Nothing) = (o.time_limit = nothing; nothing)

MOI.supports(::Optimizer, ::MOI.NumberOfThreads) = true
MOI.get(o::Optimizer, ::MOI.NumberOfThreads) = o.threads
MOI.set(o::Optimizer, ::MOI.NumberOfThreads, v::Integer) = (o.threads = Int(v); nothing)
MOI.set(o::Optimizer, ::MOI.NumberOfThreads, ::Nothing) = (o.threads = nothing; nothing)

MOI.supports(::Optimizer, ::MOI.RawOptimizerAttribute) = true
function MOI.get(o::Optimizer, p::MOI.RawOptimizerAttribute)
    haskey(o.options, p.name) || throw(MOI.GetAttributeNotAllowed(p, "option $(p.name) is not set"))
    return o.options[p.name]
end
function MOI.set(o::Optimizer, p::MOI.RawOptimizerAttribute, v)
    if p.name == "output"
        (v isa Symbol || v isa AbstractString) && Symbol(v) in _OUTPUT_MODES ||
            throw(ArgumentError("output must be one of $(_OUTPUT_MODES)"))
        v = Symbol(v)
    elseif p.name == "form"
        String(v) in ("auto", "image", "kernel") || throw(ArgumentError("form must be \"auto\", \"image\" or \"kernel\""))
        v = String(v)
    end
    o.options[p.name] = v
    return
end

"""
    Brisk.DIMACSErrors()

Optimizer attribute: BRISK's six DIMACS errors of the last solve, on the SDPA problem built
from the model (err1, err2: A(X) = b and lambda_min(X), BRISK's (P); err3, err4:
C - A'y - Z and lambda_min(Z), BRISK's (D); err5, err6: the gaps). (P) is MOI's primal in
the kernel form and MOI's dual in the image form (`Brisk.sdpa_data(optimizer).form`).
"""
struct DIMACSErrors <: MOI.AbstractModelAttribute end
MOI.is_set_by_optimize(::DIMACSErrors) = true

"""
    Brisk.RawResult()

Optimizer attribute: the `Brisk.Result` of the last solve (BRISK's convention, the SDPA
problem of `Brisk.sdpa_data(optimizer)`), or `nothing`.
"""
struct RawResult <: MOI.AbstractModelAttribute end
MOI.is_set_by_optimize(::RawResult) = true

"""
    Brisk.sdpa_data(o::Brisk.Optimizer) -> Brisk.SDPAData

The SDPA problem built from the model at the last `copy_to` (for inspection).
"""
sdpa_data(o::Optimizer) = o.data

# ---- supported model --------------------------------------------------------------------

MOI.supports(::Optimizer, ::MOI.ObjectiveSense) = true
MOI.supports(::Optimizer, ::MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}) = true
# a convex quadratic objective: with linear constraints only the QP solver, beside other cones its epigraph as a rotated
# second-order cone (_quadratic_by_cone)
MOI.supports(::Optimizer, ::MOI.ObjectiveFunction{MOI.ScalarQuadraticFunction{Float64}}) = true
MOI.supports_constraint(::Optimizer, ::Type{MOI.VectorAffineFunction{Float64}}, ::Type{<:_SUPPORTED_SETS}) = true

# ---- the structure shared by both forms -----------------------------------------------------

struct _Structure
    nz::Int                          # Zeros rows
    nn::Int                          # Nonnegatives rows
    psd::Vector{UnitRange{Int}}      # rows of each PSD constraint
    psddim::Vector{Int}
    nncons::Vector{UnitRange{Int}}   # rows of each Nonnegatives constraint
    rowi::Vector{Int32}              # PSD row -> (i, j) in its matrix; Nonnegatives row -> index in its constraint
    rowj::Vector{Int32}
    roww::Vector{Float64}
end

function _structure(cache::OptimizerCache)
    Ab = cache.constraints
    nrow = Ab.coefficients.m
    nz = MOI.Utilities.num_rows(Ab.sets, MOI.Zeros)
    nn = MOI.Utilities.num_rows(Ab.sets, MOI.Nonnegatives)
    rowi = zeros(Int32, nrow); rowj = zeros(Int32, nrow); roww = ones(Float64, nrow)
    F = MOI.VectorAffineFunction{Float64}
    nncons = UnitRange{Int}[]
    for ci in MOI.get(cache, MOI.ListOfConstraintIndices{F,MOI.Nonnegatives}())
        rows = MOI.Utilities.rows(Ab.sets, ci)
        push!(nncons, rows)
        for (t, r) in enumerate(rows)
            rowi[r] = t; rowj[r] = t
        end
    end
    psd = UnitRange{Int}[]; psddim = Int[]
    for ci in MOI.get(cache, MOI.ListOfConstraintIndices{F,MOI.PositiveSemidefiniteConeTriangle}())
        d = MOI.get(cache, MOI.ConstraintSet(), ci).side_dimension
        rows = MOI.Utilities.rows(Ab.sets, ci)
        push!(psd, rows); push!(psddim, d)
        t = 0
        for jj in 1:d, ii in 1:jj            # MOI's triangle: upper, column by column
            t += 1
            r = rows[t]
            rowi[r] = ii; rowj[r] = jj
            ii != jj && (roww[r] = 2.0)
        end
    end
    return _Structure(nz, nn, psd, psddim, nncons, rowi, rowj, roww)
end

# the transpose of A (rows of the constraints)
function _rows_of(A)
    nrow, nvar = A.m, A.n
    nnzA = A.colptr[end] - 1
    rp = zeros(Int, nrow + 1)
    for p in 1:nnzA
        rp[A.rowval[p]+1] += 1
    end
    for r in 1:nrow
        rp[r+1] += rp[r]
    end
    ci = Vector{Int}(undef, nnzA); cv = Vector{Float64}(undef, nnzA)
    pos = rp[1:nrow] .+ 1
    for j in 1:nvar, p in A.colptr[j]:A.colptr[j+1]-1
        r = A.rowval[p]
        ci[pos[r]] = j; cv[pos[r]] = A.nzval[p]; pos[r] += 1
    end
    return rp, ci, cv
end

# variable blocks: cone constraints whose rows are distinct, otherwise unclaimed variables with
# coefficient 1 and no constant (JuMP's PSD and nonnegative variables)
function _variable_blocks(A, b, S::_Structure, rp, ci, cv)
    claimed = falses(A.n)
    isvar_psd = falses(length(S.psd))
    isvar_nn = falses(length(S.nncons))
    function check(rows)
        for r in rows
            (rp[r+1] - rp[r] == 1 && cv[rp[r]+1] == 1.0 && b[r] == 0.0) || return false
            claimed[ci[rp[r]+1]] && return false
        end
        vs = [ci[rp[r]+1] for r in rows]
        length(unique(vs)) == length(vs) || return false
        claimed[vs] .= true
        return true
    end
    for (k, rows) in enumerate(S.psd)
        isvar_psd[k] = check(rows)
    end
    for (k, rows) in enumerate(S.nncons)
        isvar_nn[k] = check(rows)
    end
    return claimed, isvar_psd, isvar_nn
end

# one coefficient of row r in the SDPA matrix t (0: F0); in the image form a Zeros row also
# gets its negated twin in the next LP position
@inline function _put!(mat, blk, ei, ej, v, q, t, bk, ii, jj, val)
    q += 1
    mat[q] = t; blk[q] = bk; ei[q] = ii; ej[q] = jj; v[q] = val
    return q
end

function _build_image(cache::OptimizerCache, S::_Structure, sense::MOI.OptimizationSense, a0::Vector{Float64})
    Ab = cache.constraints
    A = Ab.coefficients
    b = Ab.constants
    nrow, nvar = A.m, A.n
    nz, nn = S.nz, S.nn
    rowblk = zeros(Int32, nrow); rowi = zeros(Int32, nrow); rowj = zeros(Int32, nrow)
    blocksizes = Int[]
    nlp = 2nz + nn
    lpblock = 0
    if nlp > 0
        push!(blocksizes, -nlp)
        lpblock = 1
        for r in 1:nz
            rowblk[r] = 1; rowi[r] = 2r - 1; rowj[r] = 2r - 1
        end
        for r in nz+1:nz+nn
            rowblk[r] = 1; rowi[r] = 2nz + (r - nz); rowj[r] = rowi[r]
        end
    end
    for (k, rows) in enumerate(S.psd)
        push!(blocksizes, S.psddim[k])
        for r in rows
            rowblk[r] = length(blocksizes); rowi[r] = S.rowi[r]; rowj[r] = S.rowj[r]
        end
    end
    # the variables in at least one constraint are the SDPA variables
    col = zeros(Int, nvar)
    m = 0
    for j in 1:nvar
        if A.colptr[j+1] > A.colptr[j]
            m += 1
            col[j] = m
        end
    end
    σ = sense == MOI.MAX_SENSE ? -1.0 : 1.0
    c = zeros(m)
    for j in 1:nvar
        col[j] > 0 && (c[col[j]] = σ * a0[j])
    end
    nnzA = A.colptr[end] - 1
    nent = 2nnzA + 2nrow
    mat = Vector{Int32}(undef, nent); blk = similar(mat); ei = similar(mat); ej = similar(mat)
    v = Vector{Float64}(undef, nent)
    q = 0
    for j in 1:nvar
        t = col[j]
        t == 0 && continue
        for p in A.colptr[j]:A.colptr[j+1]-1
            r = A.rowval[p]; a = A.nzval[p]
            q = _put!(mat, blk, ei, ej, v, q, t, rowblk[r], rowi[r], rowj[r], a)
            r <= nz && (q = _put!(mat, blk, ei, ej, v, q, t, rowblk[r], rowi[r] + 1, rowj[r] + 1, -a))
        end
    end
    for r in 1:nrow                                  # F0 = -b
        b[r] == 0 && continue
        q = _put!(mat, blk, ei, ej, v, q, 0, rowblk[r], rowi[r], rowj[r], -b[r])
        r <= nz && (q = _put!(mat, blk, ei, ej, v, q, 0, rowblk[r], rowi[r] + 1, rowj[r] + 1, b[r]))
    end
    resize!(mat, q); resize!(blk, q); resize!(ei, q); resize!(ej, q); resize!(v, q)
    return SDPAData(:image, m, blocksizes, c, mat, blk, ei, ej, v, nz, S.roww, rowblk, rowi, rowj,
                    zeros(Int32, nrow), lpblock, col, Int8[], Int32[], Int32[], Int32[], Float64[])
end

function _build_kernel(cache::OptimizerCache, S::_Structure, sense::MOI.OptimizationSense, a0::Vector{Float64},
                       rp, ci, cv, claimed, isvar_psd, isvar_nn)
    Ab = cache.constraints
    A = Ab.coefficients
    b = Ab.constants
    nrow, nvar = A.m, A.n
    nz = S.nz
    varkind = zeros(Int8, nvar); varblk = zeros(Int32, nvar); vari = zeros(Int32, nvar); varj = zeros(Int32, nvar)
    rowblk = zeros(Int32, nrow); rowi = zeros(Int32, nrow); rowj = zeros(Int32, nrow); rowt = zeros(Int32, nrow)
    # the LP block: split pairs of the free variables, then the Nonnegatives constraints
    # (variable blocks and slacks alike)
    inrow = falses(nvar)
    for j in 1:nvar
        inrow[j] = A.colptr[j+1] > A.colptr[j]
    end
    nlp = 0
    for j in 1:nvar
        if inrow[j] && !claimed[j]
            varkind[j] = 2; varblk[j] = 1; vari[j] = nlp + 1; varj[j] = nlp + 1
            nlp += 2
        end
    end
    # (11 November 2026) a slack row that repeats another's bound on one variable (the same variable, coefficient and
    # constant: `X .>= 0` on a symmetric matrix variable states each off-diagonal bound twice) is not written again: the
    # repeats doubled the rows BRISK sees and kept its bounds on single entries of X from the first-order method's native
    # treatment (k-means relaxation, n = 90: 3.3 s against 0.12 s); its dual is 0 (rowblk 0), the first row carries the
    # bound's multiplier
    dup = _repeated_bounds(S, b, rp, ci, cv, isvar_nn, nrow)
    for (k, rows) in enumerate(S.nncons)
        for r in rows
            dup[r] && continue
            nlp += 1
            rowblk[r] = 1; rowi[r] = nlp; rowj[r] = nlp
            if isvar_nn[k]
                j = ci[rp[r]+1]
                varkind[j] = 1; varblk[j] = 1; vari[j] = nlp; varj[j] = nlp
            end
        end
    end
    blocksizes = Int[]
    lpblock = 0
    if nlp > 0
        push!(blocksizes, -nlp); lpblock = 1
    end
    for (k, rows) in enumerate(S.psd)
        push!(blocksizes, S.psddim[k])
        kb = length(blocksizes)
        for r in rows
            rowblk[r] = kb; rowi[r] = S.rowi[r]; rowj[r] = S.rowj[r]
            if isvar_psd[k]
                j = ci[rp[r]+1]
                varkind[j] = 1; varblk[j] = kb; vari[j] = S.rowi[r]; varj[j] = S.rowj[r]
            end
        end
    end
    # SDPA rows: the Zeros rows, then the slack rows (in model order)
    isvarrow = falses(nrow)
    for (k, rows) in enumerate(S.psd)
        isvar_psd[k] && (isvarrow[rows] .= true)
    end
    for (k, rows) in enumerate(S.nncons)
        isvar_nn[k] && (isvarrow[rows] .= true)
    end
    m = 0
    for r in 1:nrow
        (isvarrow[r] || dup[r]) && continue
        m += 1
        rowt[r] = m
    end
    c = zeros(m)
    nnzA = A.colptr[end] - 1
    nent = 2nnzA + nrow + 2nvar
    mat = Vector{Int32}(undef, nent); blk = similar(mat); ei = similar(mat); ej = similar(mat)
    v = Vector{Float64}(undef, nent)
    q = 0
    # coefficient `a` of variable j in SDPA matrix t: the entry of X it is (off-diagonal
    # entries enter <A, X> twice), or +a / -a on its split pair
    @inline function putvar(q, t, j, a)
        if varkind[j] == 1
            return _put!(mat, blk, ei, ej, v, q, t, varblk[j], vari[j], varj[j], vari[j] == varj[j] ? a : a / 2)
        end
        q = _put!(mat, blk, ei, ej, v, q, t, varblk[j], vari[j], vari[j], a)
        return _put!(mat, blk, ei, ej, v, q, t, varblk[j], vari[j] + 1, vari[j] + 1, -a)
    end
    for r in 1:nrow
        t = rowt[r]
        t == 0 && continue
        if r <= nz                                   # a'x + b = 0:  a'x = -b
            c[t] = -b[r]
            for p in rp[r]+1:rp[r+1]
                q = putvar(q, t, ci[p], cv[p])
            end
        else                                         # S = a'x + b:  S - a'x = b
            c[t] = b[r]
            q = _put!(mat, blk, ei, ej, v, q, t, rowblk[r], rowi[r], rowj[r], rowi[r] == rowj[r] ? 1.0 : 0.5)
            for p in rp[r]+1:rp[r+1]
                q = putvar(q, t, ci[p], -cv[p])
            end
        end
    end
    # the objective: C (min), F0 = -C
    σ = sense == MOI.MAX_SENSE ? -1.0 : 1.0
    cvar = zeros(nvar)
    for j in 1:nvar
        (a0[j] == 0 || varkind[j] == 0) && continue
        q = putvar(q, 0, j, -σ * a0[j])
        cvar[j] = varkind[j] == 1 && vari[j] != varj[j] ? σ * a0[j] / 2 : σ * a0[j]
    end
    resize!(mat, q); resize!(blk, q); resize!(ei, q); resize!(ej, q); resize!(v, q)
    col = [varkind[j] == 0 ? 0 : 1 for j in 1:nvar]
    return SDPAData(:kernel, m, blocksizes, c, mat, blk, ei, ej, v, nz, S.roww, rowblk, rowi, rowj, rowt,
                    lpblock, col, varkind, varblk, vari, varj, cvar)
end

# (11 November 2026) the slack rows of Nonnegatives constraints that repeat another's bound on one variable (the same
# variable, coefficient and constant), e.g. `X .>= 0` on a symmetric matrix variable: not written in the kernel form
function _repeated_bounds(S::_Structure, b, rp, ci, cv, isvar_nn, nrow::Int)
    seenb = Dict{Tuple{Int,Float64,Float64},Int}()
    dup = falses(nrow)
    for (k, rows) in enumerate(S.nncons)
        isvar_nn[k] && continue
        for r in rows
            rp[r+1] - rp[r] == 1 || continue
            key = (Int(ci[rp[r]+1]), cv[rp[r]+1], b[r])
            haskey(seenb, key) ? (dup[r] = true) : (seenb[key] = r)
        end
    end
    return dup
end

function _build(cache::OptimizerCache, sense::MOI.OptimizationSense, a0::Vector{Float64}, form::String)
    A = cache.constraints.coefficients
    b = cache.constraints.constants
    S = _structure(cache)
    form == "image" && return _build_image(cache, S, sense, a0)
    rp, ci, cv = _rows_of(A)
    claimed, isvar_psd, isvar_nn = _variable_blocks(A, b, S, rp, ci, cv)
    nused = count(j -> A.colptr[j+1] > A.colptr[j], 1:A.n)
    nfree = nused - count(claimed)
    nslack = A.m - S.nz - sum(length(S.psd[k]) for k in eachindex(S.psd) if isvar_psd[k]; init = 0) -
             sum(length(S.nncons[k]) for k in eachindex(S.nncons) if isvar_nn[k]; init = 0)
    dup = _repeated_bounds(S, b, rp, ci, cv, isvar_nn, A.m)
    nrep = count(dup)
    nslack -= nrep                                                     # (not written)
    mkernel = S.nz + nslack
    if form == "auto"
        # rows after BRISK eliminates the split pairs (one row each): the form with fewer
        # pairs, unless the other has less than half its rows (dualize.c's rule)
        effI, effK = nused - S.nz, mkernel - nfree
        # (11 November 2026) where BRISK takes the kernel form's bounds on entries of PSD variables natively (at least half
        # of its rows, at least 4,000 rows; main.c) the kernel form; elsewhere the rule as before, the repeated bounds counted
        # as rows (below that size the bounds are rows of the interior-point method in the kernel form, diagonal terms in the
        # image form)
        psdvar = falses(A.n)
        for (k, rows) in enumerate(S.psd)
            isvar_psd[k] || continue
            for r in rows
                psdvar[ci[rp[r]+1]] = true
            end
        end
        nbnd = 0
        for (k, rows) in enumerate(S.nncons)
            isvar_nn[k] && continue
            for r in rows
                (!dup[r] && rp[r+1] - rp[r] == 1 && psdvar[ci[rp[r]+1]]) && (nbnd += 1)
            end
        end
        if mkernel >= 4000 && 2nbnd >= mkernel
            form = "kernel"
        else
            effK0 = effK + nrep
            form = nfree <= S.nz ? (2effI < effK0 ? "image" : "kernel") : (2effK0 < effI ? "kernel" : "image")
        end
    end
    (form == "kernel" && mkernel >= 1) || return _build_image(cache, S, sense, a0)
    return _build_kernel(cache, S, sense, a0, rp, ci, cv, claimed, isvar_psd, isvar_nn)
end

# the SeDuMi form (ConeData) of the model
function _build_cone(cache::OptimizerCache, sense::MOI.OptimizationSense, a0::Vector{Float64})
    Ab = cache.constraints
    A = Ab.coefficients
    b = Ab.constants
    nrow, nvar = A.m, A.n
    F = MOI.VectorAffineFunction{Float64}
    nz = MOI.Utilities.num_rows(Ab.sets, MOI.Zeros)
    nn = MOI.Utilities.num_rows(Ab.sets, MOI.Nonnegatives)
    seq = collect(1:nz+nn)                      # the row of each SeDuMi column
    rowcol = zeros(Int, nrow); roww = ones(Float64, nrow)
    rowcol[1:nz+nn] .= 1:nz+nn
    q = Cint[]; r = Cint[]; sd = Cint[]
    for (T, dims) in ((MOI.SecondOrderCone, q), (MOI.RotatedSecondOrderCone, r))
        for ci in MOI.get(cache, MOI.ListOfConstraintIndices{F,T}())
            rows = MOI.Utilities.rows(Ab.sets, ci)
            push!(dims, length(rows))
            for rr in rows
                push!(seq, rr); rowcol[rr] = length(seq)
            end
        end
    end
    for ci in MOI.get(cache, MOI.ListOfConstraintIndices{F,MOI.PositiveSemidefiniteConeTriangle}())
        d = MOI.get(cache, MOI.ConstraintSet(), ci).side_dimension
        rows = MOI.Utilities.rows(Ab.sets, ci)
        push!(sd, d)
        for jj in 1:d, ii in 1:d                 # the d x d block by columns; MOI's triangle: (i <= j) at j(j-1)/2 + i
            lo, hi = minmax(ii, jj)
            rr = rows[div(hi * (hi - 1), 2) + lo]
            push!(seq, rr)
            ii <= jj && (rowcol[rr] = length(seq))
            ii < jj && (roww[rr] = 2.0)
        end
    end
    col = zeros(Int, nvar); m = 0
    for j in 1:nvar
        A.colptr[j+1] > A.colptr[j] && (m += 1; col[j] = m)
    end
    rp, ci, cv = _rows_of(A)
    Ap = Cint[0]; Ai = Cint[]; Ax = Cdouble[]; c = Cdouble[]
    for rr in seq
        for p in rp[rr]+1:rp[rr+1]
            push!(Ai, col[ci[p]] - 1); push!(Ax, -cv[p])
        end
        push!(Ap, length(Ai)); push!(c, b[rr])
    end
    σ = sense == MOI.MAX_SENSE ? 1.0 : -1.0
    bs = zeros(max(m, 1))                        # no variable in the constraints: one empty row
    for j in 1:nvar
        col[j] > 0 && (bs[col[j]] = σ * a0[j])
    end
    return ConeData(max(m, 1), length(seq), Ap, Ai, Ax, bs, c, nz, nn, q, r, sd, col, rowcol, roww)
end

# the SOCP solver takes a model without semidefinite constraints unless the options ask for
# features of the semidefinite solver
function _wants_cone(o, cache::OptimizerCache)
    F = MOI.VectorAffineFunction{Float64}
    nsoc = MOI.get(cache, MOI.NumberOfConstraints{F,MOI.SecondOrderCone}()) +
           MOI.get(cache, MOI.NumberOfConstraints{F,MOI.RotatedSecondOrderCone}())
    nsoc > 0 && return true
    MOI.get(cache, MOI.NumberOfConstraints{F,MOI.PositiveSemidefiniteConeTriangle}()) > 0 && return false
    MOI.get(cache, MOI.NumberOfConstraints{F,MOI.Zeros}()) + MOI.get(cache, MOI.NumberOfConstraints{F,MOI.Nonnegatives}()) == 0 && return false
    string(get(o.options, "socpsolver", get(o.options, "conesolver", 1))) in ("0", "false") && return false   # (conesolver: the earlier name)
    any(k -> haskey(o.options, k), ("prec", "bound", "fom", "mfipm", "lralm", "form", "write_sdpa")) && return false
    return true
end

function MOI.copy_to(dest::Optimizer, src::MOI.ModelLike)
    MOI.empty!(dest)
    cache = OptimizerCache()
    index_map = MOI.copy_to(cache, src)
    if MOI.get(cache, MOI.ObjectiveSense()) != MOI.FEASIBILITY_SENSE &&
       MOI.get(cache, MOI.ObjectiveFunctionType()) <: MOI.ScalarQuadraticFunction
        if _only_linear(cache)
            dest.cache = cache
            dest.sense = MOI.get(cache, MOI.ObjectiveSense())
            dest.qp = _build_qp(cache, dest.sense)
            return index_map
        end
        cache, index_map = _quadratic_by_cone(src)
    end
    n = MOI.get(cache, MOI.NumberOfVariables())
    sense = MOI.get(cache, MOI.ObjectiveSense())
    a0 = zeros(n)
    c0 = 0.0
    if sense != MOI.FEASIBILITY_SENSE
        f = MOI.get(cache, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}())
        for term in f.terms
            a0[term.variable.value] += term.coefficient
        end
        c0 = f.constant
    end
    dest.cache = cache
    dest.sense = sense
    dest.a0 = a0
    dest.c0 = c0
    if _wants_cone(dest, cache)
        dest.cone = _build_cone(cache, sense, a0)
    else
        dest.data = _build(cache, sense, a0, String(get(dest.options, "form", "auto")))
    end
    return index_map
end

function MOI.optimize!(dest::Optimizer, src::MOI.ModelLike)
    index_map = MOI.copy_to(dest, src)
    MOI.optimize!(dest)
    return index_map, false
end

# ---- quadratic objectives ------------------------------------------------------------------------

function _only_linear(cache::OptimizerCache)
    F = MOI.VectorAffineFunction{Float64}
    return all(S -> MOI.get(cache, MOI.NumberOfConstraints{F,S}()) == 0,
               (MOI.SecondOrderCone, MOI.RotatedSecondOrderCone, MOI.PositiveSemidefiniteConeTriangle))
end

# the objective's quadratic part as a symmetric matrix Q (f = 1/2 x'Qx + a'x + c0: MOI lists an off-diagonal term once,
# with the coefficient Q_ij, and a diagonal term with Q_ii)
function _quadratic_parts(f::MOI.ScalarQuadraticFunction{Float64}, n::Int)
    I = Int[]; J = Int[]; V = Float64[]
    for t in f.quadratic_terms
        i, j = t.variable_1.value, t.variable_2.value
        push!(I, i); push!(J, j); push!(V, t.coefficient)
        i != j && (push!(I, j); push!(J, i); push!(V, t.coefficient))
    end
    a = zeros(n)
    for t in f.affine_terms
        a[t.variable.value] += t.coefficient
    end
    return SparseArrays.sparse(I, J, V, n, n), a
end

function _build_qp(cache::OptimizerCache, sense::MOI.OptimizationSense)
    Ab = cache.constraints
    A = Ab.coefficients
    b = Ab.constants
    n, m = A.n, A.m
    nz = MOI.Utilities.num_rows(Ab.sets, MOI.Zeros)
    f = MOI.get(cache, MOI.ObjectiveFunction{MOI.ScalarQuadraticFunction{Float64}}())
    Q, a = _quadratic_parts(f, n)
    σ = sense == MOI.MAX_SENSE ? -1.0 : 1.0
    H = SparseArrays.tril(σ .* Q)
    rows = Int[]; cols = Int[]; vals = Float64[]
    for j in 1:n, p in A.colptr[j]:A.colptr[j+1]-1
        push!(rows, A.rowval[p]); push!(cols, j); push!(vals, A.nzval[p])
    end
    As = SparseArrays.sparse(rows, cols, vals, m, n)        # (sorted rows, duplicates summed)
    rl = Cdouble.(-b)
    ru = [r <= nz ? -b[r] : Inf for r in 1:m]
    return _QpData(n, m, Cint.(H.colptr .- 1), Cint.(H.rowval .- 1), Cdouble.(H.nzval), Cdouble.(σ .* a),
                   Cint.(As.colptr .- 1), Cint.(As.rowval .- 1), Cdouble.(As.nzval), rl, Cdouble.(ru), Q, a, f.constant)
end

# a quadratic objective beside second-order or semidefinite cones: 1/2 x'Qx (minimizing; -1/2 x'Qx maximizing) replaced
# by a new variable t with (t, 1, L x) in the rotated cone, 2 t >= |L x|^2, where L'L = Q (resp. -Q) from a pivoted
# Cholesky factor of Q on the variables it involves; a Q that is not positive semidefinite (resp. negative) is refused
function _quadratic_by_cone(src::MOI.ModelLike)
    tmp = MOI.Utilities.Model{Float64}()
    map1 = MOI.copy_to(tmp, src)
    sense = MOI.get(tmp, MOI.ObjectiveSense())
    f = MOI.get(tmp, MOI.ObjectiveFunction{MOI.ScalarQuadraticFunction{Float64}}())
    vars = unique(vcat([t.variable_1 for t in f.quadratic_terms], [t.variable_2 for t in f.quadratic_terms]))
    pos = Dict(v => k for (k, v) in enumerate(vars))
    k = length(vars)
    M = zeros(k, k)
    for t in f.quadratic_terms
        i, j = pos[t.variable_1], pos[t.variable_2]
        M[i, j] += t.coefficient
        i != j && (M[j, i] += t.coefficient)
    end
    σ = sense == MOI.MAX_SENSE ? -1.0 : 1.0
    M .*= σ
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(M), LinearAlgebra.RowMaximum(); check = false)
    r = F.rank
    L = zeros(r, k)
    L[:, F.p] = F.U[1:r, :]
    LinearAlgebra.norm(L' * L - M) <= 1e-9 * max(1.0, LinearAlgebra.norm(M)) ||
        throw(ArgumentError("Brisk: the quadratic objective is not convex"))
    t = MOI.add_variable(tmp)
    terms = [MOI.VectorAffineTerm(1, MOI.ScalarAffineTerm(1.0, t))]
    for i in 1:r, j in 1:k
        L[i, j] != 0 && push!(terms, MOI.VectorAffineTerm(2 + i, MOI.ScalarAffineTerm(L[i, j], vars[j])))
    end
    MOI.add_constraint(tmp, MOI.VectorAffineFunction(terms, vcat([0.0, 1.0], zeros(r))), MOI.RotatedSecondOrderCone(r + 2))
    obj = MOI.ScalarAffineFunction(vcat(f.affine_terms, [MOI.ScalarAffineTerm(σ, t)]), f.constant)
    MOI.set(tmp, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(), obj)
    cache = OptimizerCache()
    map2 = MOI.copy_to(cache, tmp)
    index_map = MOI.Utilities.IndexMap()
    for (s, v) in map1.var_map
        index_map[s] = map2[v]
    end
    for (s, c) in map1.con_map
        index_map[s] = map2[c]
    end
    return cache, index_map
end

# the QP solver's options from the optimizer's attributes: tol, acc (its tolerance), maxit, the time limit, qpas or qpipm
# (that method; by default the choice of brisk_solve_qp, -qpauto)
function _qp_args(o::Optimizer)
    args = String[]
    method = "-qpauto"
    for (k, v) in o.options
        k in ("output", "write_sdpa", "form", "socpsolver", "conesolver") && continue
        if k in ("qpas", "qpipm")
            (v === true || string(v) in ("1", "true")) && (method = "-" * k)
        elseif k in ("tol", "maxit")
            push!(args, "-" * k, string(v))
        elseif k == "acc"
            tol = get(Dict("low" => "1e-6", "default" => "1e-8", "high" => "1e-10"), String(v), nothing)
            tol === nothing && throw(ArgumentError("Brisk: acc must be \"low\", \"default\" or \"high\""))
            push!(args, "-tol", tol)
        else
            throw(ArgumentError("Brisk: the option \"$k\" does not apply to a QP (the QP solver takes qpas, qpipm, tol, acc and maxit)"))
        end
    end
    o.time_limit !== nothing && push!(args, "-timelimit", string(o.time_limit))
    push!(args, method)
    _output(o) == :silent && push!(args, "-q")
    return _tagged(args, "jump")
end

function _qp_statuses(st::Int)
    st == 0 && return MOI.OPTIMAL, MOI.FEASIBLE_POINT, MOI.FEASIBLE_POINT
    st == 1 && return MOI.INFEASIBLE, MOI.NO_SOLUTION, MOI.INFEASIBILITY_CERTIFICATE
    st == 2 && return MOI.DUAL_INFEASIBLE, MOI.INFEASIBILITY_CERTIFICATE, MOI.NO_SOLUTION
    st == 3 && return MOI.ITERATION_LIMIT, MOI.UNKNOWN_RESULT_STATUS, MOI.UNKNOWN_RESULT_STATUS
    st == 5 && return MOI.ALMOST_OPTIMAL, MOI.NEARLY_FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT
    st == 6 && return MOI.TIME_LIMIT, MOI.UNKNOWN_RESULT_STATUS, MOI.UNKNOWN_RESULT_STATUS
    return MOI.NUMERICAL_ERROR, MOI.UNKNOWN_RESULT_STATUS, MOI.UNKNOWN_RESULT_STATUS
end

function _optimize_qp(o::Optimizer)
    D = o.qp
    t0 = time()
    args = _qp_args(o)
    h = o.qpm
    same = h !== nothing && h.model.ptr != C_NULL && h.opts == args && h.data.n == D.n && h.data.m == D.m &&
           h.data.Hp == D.Hp && h.data.Hi == D.Hi && h.data.Hx == D.Hx &&
           h.data.Ap == D.Ap && h.data.Ai == D.Ai && h.data.Ax == D.Ax
    if same
        for i in 1:D.m          # the rows whose bounds changed, then the cost: the active set is kept
            (D.rl[i] != h.data.rl[i] || D.ru[i] != h.data.ru[i]) && set_row_bounds!(h.model, i, D.rl[i], D.ru[i])
        end
        D.c != h.data.c && set_cost!(h.model, D.c)
        h.data = D
    else
        h === nothing || free!(h.model)
        o.qpm = nothing
        C = (n = D.n, m = D.m, Hp = D.Hp, Hi = D.Hi, Hx = D.Hx, c = D.c, Ap = D.Ap, Ai = D.Ai, Ax = D.Ax, rl = D.rl, ru = D.ru,
             xl = fill(-Inf, D.n), xu = fill(Inf, D.n))
        h = _QpHandle(_qp_model(C, 0.0, args, _output(o)), D, args)
        o.qpm = h
    end
    # (a QP refused by the solver, as a quadratic objective beside cones is: a Q that is not positive semidefinite)
    h.model.output = _output(o)
    res = solve!(h.model)
    term, pst, dst = _qp_statuses(res.status)
    # (8 December 2026) a certificate only when the library returned one, checked on the data (res.ray, res.farkas_y);
    # the point's fields hold points only
    x, dual = res.x, res.y
    if pst == MOI.INFEASIBILITY_CERTIFICATE
        res.primal_kind == 2 ? (x = res.ray) : (pst = MOI.NO_SOLUTION)
    end
    if dst == MOI.INFEASIBILITY_CERTIFICATE
        res.dual_kind == 2 ? (dual = res.farkas_y) : (dst = MOI.NO_SOLUTION)
    end
    b = o.cache.constraints.constants
    s = _Ax(o.cache.constraints.coefficients, x)
    pst == MOI.INFEASIBILITY_CERTIFICATE || (s .+= b)
    if pst == MOI.INFEASIBILITY_CERTIFICATE && (sx = maximum(abs, x; init = 0.0)) > 0
        x = x ./ sx; s ./= sx
    end
    if dst == MOI.INFEASIBILITY_CERTIFICATE && (sd = maximum(abs, dual; init = 0.0)) > 0
        dual = dual ./ sd
    end
    # the objectives from the returned point: f = 1/2 x'Qx + a'x + c0; the dual objective -1/2 x'Qx -+ b'y + c0
    xQx = LinearAlgebra.dot(x, D.Q * x)
    wbd = LinearAlgebra.dot(b, dual)
    obj = 0.5 * xQx + LinearAlgebra.dot(D.a, x) + D.c0
    dobj = -0.5 * xQx + (o.sense == MOI.MAX_SENSE ? wbd : -wbd) + D.c0
    o.solution = _Solution(term, pst, dst, res.status_string, x, s, dual, obj, dobj, time() - t0, res.iterations,
                           res.dimacs, nothing)
    return
end

# ---- solving ----------------------------------------------------------------------------------

_Ax(A, x) = (y = zeros(A.m); for j in 1:A.n, p in A.colptr[j]:A.colptr[j+1]-1; y[A.rowval[p]] += A.nzval[p] * x[j]; end; y)

function _run_options(o::Optimizer)
    opts = Pair{String,Any}[]
    for (k, v) in o.options
        k in ("output", "write_sdpa", "form") && continue
        k in ("socpsolver", "conesolver") && o.cone === nothing && continue
        if k == "bound"
            # 4.38 (untested here: no Julia in the build environment): "primal"/"sos" is the
            # side of the model's variables (the SOS Gram matrices), "dual" the other; MOI's
            # primal is BRISK's (P) in the kernel form and its (D) in the image form
            s = lowercase(String(v))
            s in ("both", "pd", "dp") && (s = "pd")
            if !(s in ("p", "d", "pd"))
                s in ("primal", "dual", "sos") || throw(ArgumentError("bound must be \"primal\", \"dual\", \"sos\" or \"both\""))
                prim = s != "dual"
                img = o.cone !== nothing || (o.data !== nothing && o.data.form == :image)
                s = img ? (prim ? "d" : "p") : (prim ? "p" : "d")
            end
            push!(opts, "bound" => s)
            continue
        end
        push!(opts, k => v)
    end
    o.time_limit !== nothing && push!(opts, "timelimit" => o.time_limit)
    o.threads !== nothing && push!(opts, "threads" => o.threads)
    return opts
end

_output(o::Optimizer) = o.silent ? :silent : Symbol(get(o.options, "output", :julia))

_entry(B::AbstractVector, i, j) = B[i]
_entry(B::AbstractMatrix, i, j) = B[i, j]

# a model whose constraints involve no variable: the constants are feasible or not
function _solve_constant(S::_Structure, b::Vector{Float64})
    nrow = length(b)
    dual = zeros(nrow)
    feasible = true
    for r in 1:S.nz
        if abs(b[r]) > 1e-9 * (1 + abs(b[r]))
            feasible && (dual[r] = -sign(b[r]))
            feasible = false
        end
    end
    for r in S.nz+1:S.nz+S.nn
        if b[r] < -1e-9
            feasible && (dual[r] = 1.0)
            feasible = false
        end
    end
    for (k, rows) in enumerate(S.psd)
        n = S.psddim[k]
        B = zeros(n, n)
        for r in rows
            B[S.rowi[r], S.rowj[r]] = B[S.rowj[r], S.rowi[r]] = b[r]
        end
        ev = LinearAlgebra.eigen(LinearAlgebra.Symmetric(B))
        if ev.values[1] < -1e-9 * (1 + maximum(abs, ev.values))
            if feasible
                u = ev.vectors[:, 1]
                for r in rows
                    dual[r] = u[S.rowi[r]] * u[S.rowj[r]]
                end
            end
            feasible = false
        end
    end
    z6 = ntuple(_ -> 0.0, 6)
    feasible && return _Solution(MOI.OPTIMAL, MOI.FEASIBLE_POINT, MOI.FEASIBLE_POINT,
                                 "OPTIMAL (no variables in the constraints)", Float64[], copy(b), zeros(nrow), 0.0, 0.0, 0.0, 0, z6, nothing)
    return _Solution(MOI.INFEASIBLE, MOI.NO_SOLUTION, MOI.INFEASIBILITY_CERTIFICATE,
                     "INFEASIBLE (constant constraints violated)", Float64[], copy(b), dual, 0.0, 0.0, 0.0, 0, z6, nothing)
end

# BRISK's status and errors -> MOI's statuses. (P) is BRISK's primal: MOI's primal in the
# kernel form, MOI's dual in the image form.
# (8 December 2026) have_cert: the library returned the certificate of the verdict (a Farkas y for status 1, a ray for
# status 2), checked on the data; INFEASIBILITY_CERTIFICATE only then, NO_SOLUTION otherwise
_has_cert(res) = res.status == 1 ? res.dual_kind == 2 : res.status == 2 ? res.primal_kind == 2 : false
function _statuses(st::Int, err::NTuple{6,Float64}, have_x::Bool, kernel::Bool, have_cert::Bool = true)
    ep = max(abs(err[1]), abs(err[2]))      # (P): A(X) = b, X in K
    ed = max(abs(err[3]), abs(err[4]))      # (D): C - A'y = Z in K
    near(e) = e <= 1e-6 ? MOI.NEARLY_FEASIBLE_POINT : MOI.UNKNOWN_RESULT_STATUS
    pP = have_x ? MOI.FEASIBLE_POINT : MOI.NO_SOLUTION
    if st == 0
        return kernel ? (MOI.OPTIMAL, pP, MOI.FEASIBLE_POINT) : (MOI.OPTIMAL, MOI.FEASIBLE_POINT, pP)
    elseif st == 1                          # (P) infeasible: a ray y
        ry = have_cert ? MOI.INFEASIBILITY_CERTIFICATE : MOI.NO_SOLUTION
        return kernel ? (MOI.INFEASIBLE, MOI.NO_SOLUTION, ry) :
                        (MOI.DUAL_INFEASIBLE, ry, MOI.NO_SOLUTION)
    elseif st == 2                          # (D) infeasible: a ray X
        rx = have_cert ? MOI.INFEASIBILITY_CERTIFICATE : MOI.NO_SOLUTION
        return kernel ? (MOI.DUAL_INFEASIBLE, rx, MOI.NO_SOLUTION) : (MOI.INFEASIBLE, MOI.NO_SOLUTION, rx)
    end
    term = st == 5 ? MOI.ALMOST_OPTIMAL : st == 3 ? MOI.ITERATION_LIMIT : st == 4 ? MOI.NUMERICAL_ERROR :
           st == 6 ? MOI.TIME_LIMIT : MOI.OTHER_ERROR
    sP = have_x ? near(ep) : MOI.NO_SOLUTION
    sD = near(ed)
    return kernel ? (term, sP, sD) : (term, sD, sP)
end

function _map_image(D::SDPAData, res, nvar::Int, nrow::Int)
    x = zeros(nvar)
    for j in 1:nvar
        D.col[j] > 0 && (x[j] = -res.y[D.col[j]])
    end
    dual = zeros(nrow)
    if res.X !== nothing
        for r in 1:nrow
            k = D.rowblk[r]
            k == 0 && continue
            Xk = res.X[k]
            dual[r] = k == D.lpblock && r <= D.nzeros ? Xk[D.rowi[r]] - Xk[D.rowi[r]+1] : _entry(Xk, D.rowi[r], D.rowj[r])
        end
    end
    return x, dual
end

function _map_kernel(D::SDPAData, res, nvar::Int, nrow::Int, dual_ray::Bool)
    x = zeros(nvar)
    if res.X !== nothing
        for j in 1:nvar
            k = D.varkind[j]
            k == 0 && continue
            Xk = res.X[D.varblk[j]]
            x[j] = k == 1 ? _entry(Xk, D.vari[j], D.varj[j]) : Xk[D.vari[j]] - Xk[D.vari[j]+1]
        end
    end
    # a ray: Z - C (BRISK's Z = C - A'y includes C)
    cpos = Dict{Tuple{Int32,Int32,Int32},Float64}()
    if dual_ray
        for j in 1:nvar
            D.varkind[j] == 1 && D.cvar[j] != 0 && (cpos[(D.varblk[j], D.vari[j], D.varj[j])] = D.cvar[j])
        end
    end
    dual = zeros(nrow)
    for r in 1:nrow
        if D.rowt[r] > 0 && r <= D.nzeros
            dual[r] = res.y[D.rowt[r]]
        else
            k = D.rowblk[r]
            k == 0 && continue                       # (a repeated bound, not written: dual 0)
            isempty(res.Z[k]) && continue            # (no dual point: its blocks are empty, 8 December 2026)
            dual[r] = _entry(res.Z[k], D.rowi[r], D.rowj[r])
            dual_ray && (dual[r] -= get(cpos, (Int32(k), D.rowi[r], D.rowj[r]), 0.0))
        end
    end
    return x, dual
end

function MOI.optimize!(o::Optimizer)
    o.cache === nothing && error("Brisk.Optimizer: no model (copy_to first)")
    o.qp === nothing || return _optimize_qp(o)
    D = o.data
    A = o.cache.constraints.coefficients
    b = o.cache.constraints.constants
    nvar, nrow = A.n, A.m
    t0 = time()
    D !== nothing && haskey(o.options, "write_sdpa") &&
        write_sdpa(String(o.options["write_sdpa"]), D.m, D.blocksizes, D.c, D.mat, D.blk, D.i, D.j, D.v;
                   comment = "Brisk.jl: SDPA form ($(D.form)) of a MathOptInterface model")
    # objective terms on variables in no constraint: unbounded unless the rest is infeasible
    σ = o.sense == MOI.MAX_SENSE ? -1.0 : 1.0
    free_ray = zeros(nvar)
    for j in 1:nvar
        A.colptr[j+1] == A.colptr[j] && o.a0[j] != 0 && (free_ray[j] = -σ * sign(o.a0[j]))
    end
    local sol::_Solution
    roww = D === nothing ? o.cone.roww : D.roww
    if D === nothing
        C = o.cone
        res = _solve_sedumi(C.m, C.n, C.Ap, C.Ai, C.Ax, C.b, C.c, C.nf, C.nl, C.q, C.r, C.s,
                            _tagged(option_args(_run_options(o)), "jump"), _output(o))
        term, pst, dst = _statuses(res.status, res.dimacs, res.x !== nothing, false, _has_cert(res))
        # (8 December 2026) the certificates apart from the point (MOI's primal is the SeDuMi form's dual)
        yv = res.dual_kind == 2 ? res.farkas_y : res.y
        xv = res.primal_kind == 2 ? res.ray : res.x
        x = zeros(nvar)
        for j in 1:nvar
            C.col[j] > 0 && (x[j] = yv[C.col[j]])
        end
        dual = xv === nothing ? zeros(nrow) : xv[C.rowcol]
        s = _Ax(A, x)
        pst == MOI.INFEASIBILITY_CERTIFICATE || (s .+= b)
        sol = _Solution(term, pst, dst, res.status_string, x, s, dual, 0.0, 0.0, res.solve_time,
                        res.iterations, res.dimacs, res)
    elseif isempty(D.blocksizes) || D.m == 0
        sol = isempty(D.blocksizes) ?
            _Solution(MOI.OPTIMAL, MOI.FEASIBLE_POINT, MOI.FEASIBLE_POINT, "OPTIMAL (no constraints)",
                      Float64[], Float64[], Float64[], 0.0, 0.0, 0.0, 0, ntuple(_ -> 0.0, 6), nothing) :
            _solve_constant(_structure(o.cache), b)
        sol.x = zeros(nvar)
        sol.s = copy(b)
    else
        kernel = D.form == :kernel
        res = _solve_data(D.m, D.blocksizes, D.c, D.mat, D.blk, D.i, D.j, D.v,
                          _tagged(option_args(_run_options(o)), "jump"), _output(o))
        term, pst, dst = _statuses(res.status, res.dimacs, res.X !== nothing, kernel, _has_cert(res))
        # (8 December 2026) the certificates apart from the point: a ray's blocks, a Farkas y with its Z = -A'y (no longer
        # C - A'y: the subtraction of C below is then not needed)
        R = (X = res.primal_kind == 2 ? res.ray : res.X, y = res.dual_kind == 2 ? res.farkas_y : res.y,
             Z = res.dual_kind == 2 ? res.farkas_Z : res.Z)
        x, dual = kernel ? _map_kernel(D, R, nvar, nrow, false) : _map_image(D, R, nvar, nrow)
        s = _Ax(A, x)
        pst == MOI.INFEASIBILITY_CERTIFICATE || (s .+= b)     # a primal ray: A d
        sol = _Solution(term, pst, dst, res.status_string, x, s, dual, 0.0, 0.0, res.solve_time,
                        res.iterations, res.dimacs, res)
    end
    if any(!iszero, free_ray) && sol.termination in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL)
        sol.termination = MOI.DUAL_INFEASIBLE
        sol.primal_status = MOI.INFEASIBILITY_CERTIFICATE
        sol.dual_status = MOI.NO_SOLUTION
        sol.raw_status *= "; unbounded: an objective variable is in no constraint"
        sol.x = free_ray
        sol.s = zeros(nrow)
    end
    # certificates to unit max-norm: BRISK returns the diverging iterate itself (e.g. X of
    # norm 1e8 with A(X) = c, not A(X) = 0), which is a ray only after scaling
    ray_p = sol.primal_status == MOI.INFEASIBILITY_CERTIFICATE
    ray_d = sol.dual_status == MOI.INFEASIBILITY_CERTIFICATE
    if ray_p && (sx = maximum(abs, sol.x; init = 0.0)) > 0
        sol.x ./= sx; sol.s ./= sx
    end
    if ray_d && (sd = maximum(abs, sol.dual; init = 0.0)) > 0
        sol.dual ./= sd
    end
    # objective values from the returned points (constants dropped for certificates; a Farkas
    # ray has <b, dual> < 0: dual objective -<b, dual> > 0 when minimizing, <b, dual> when
    # maximizing, as for a dual point)
    sol.objective = LinearAlgebra.dot(o.a0, sol.x) + (ray_p ? 0.0 : o.c0)
    wbd = sum(roww[r] * b[r] * sol.dual[r] for r in eachindex(b); init = 0.0)
    sol.dual_objective = (o.sense == MOI.MAX_SENSE ? wbd : -wbd) + (ray_d ? 0.0 : o.c0)
    sol.solve_time = time() - t0
    o.solution = sol
    return
end

# ---- results -------------------------------------------------------------------------------------

MOI.get(o::Optimizer, ::MOI.TerminationStatus) = o.solution === nothing ? MOI.OPTIMIZE_NOT_CALLED : o.solution.termination
MOI.get(o::Optimizer, ::MOI.RawStatusString) = o.solution === nothing ? "optimize not called" : o.solution.raw_status
MOI.get(o::Optimizer, ::MOI.SolveTimeSec) = o.solution === nothing ? NaN : o.solution.solve_time
MOI.get(o::Optimizer, ::MOI.BarrierIterations) = o.solution === nothing ? 0 : o.solution.iterations
MOI.get(o::Optimizer, ::DIMACSErrors) = o.solution === nothing ? nothing : o.solution.dimacs
MOI.get(o::Optimizer, ::RawResult) = o.solution === nothing ? nothing : o.solution.result
# (the caching layers map indices in attribute values: these hold none)
MOI.Utilities.map_indices(::Function, r::Union{Result,ConeResult}) = r
MOI.Utilities.map_indices(::AbstractDict{T,T}, r::Union{Result,ConeResult}) where {T<:Union{MOI.VariableIndex,MOI.ConstraintIndex}} = r
# (and the bridge layer would try to substitute bridged variables in it)
MOI.Bridges.unbridged_function(::MOI.Bridges.AbstractBridgeOptimizer, r::Union{Result,ConeResult}) = r

function MOI.get(o::Optimizer, ::MOI.ResultCount)
    s = o.solution
    s === nothing && return 0
    return s.primal_status == MOI.NO_SOLUTION && s.dual_status == MOI.NO_SOLUTION ? 0 : 1
end

function MOI.get(o::Optimizer, a::MOI.PrimalStatus)
    (o.solution === nothing || a.result_index != 1) && return MOI.NO_SOLUTION
    return o.solution.primal_status
end

function MOI.get(o::Optimizer, a::MOI.DualStatus)
    (o.solution === nothing || a.result_index != 1) && return MOI.NO_SOLUTION
    return o.solution.dual_status
end

function MOI.get(o::Optimizer, a::MOI.ObjectiveValue)
    MOI.check_result_index_bounds(o, a)
    return o.solution.objective
end

function MOI.get(o::Optimizer, a::MOI.DualObjectiveValue)
    MOI.check_result_index_bounds(o, a)
    return o.solution.dual_objective
end

function MOI.get(o::Optimizer, a::MOI.VariablePrimal, vi::MOI.VariableIndex)
    MOI.check_result_index_bounds(o, a)
    return o.solution.x[vi.value]
end

function MOI.get(o::Optimizer, a::MOI.ConstraintPrimal,
                 ci::MOI.ConstraintIndex{MOI.VectorAffineFunction{Float64},S}) where {S<:_SUPPORTED_SETS}
    MOI.check_result_index_bounds(o, a)
    return o.solution.s[MOI.Utilities.rows(o.cache.constraints.sets, ci)]
end

function MOI.get(o::Optimizer, a::MOI.ConstraintDual,
                 ci::MOI.ConstraintIndex{MOI.VectorAffineFunction{Float64},S}) where {S<:_SUPPORTED_SETS}
    MOI.check_result_index_bounds(o, a)
    return o.solution.dual[MOI.Utilities.rows(o.cache.constraints.sets, ci)]
end
