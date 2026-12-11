"""
    Brisk

Julia interface to BRISK, the interior-point / first-order SDP solver, through its shared
library `libbrisk` (built by `make libbrisk` in the BRISK source directory; the C interface
is `capi.c`).

Two levels:

  * `Brisk.solve_sdpa(file; options...)` and `Brisk.solve_sdpa_data(m, blocksizes, c, mat,
    blk, i, j, v; options...)`: the problem as an SDPA file or as the numbers of one, the
    result as a [`Brisk.Result`](@ref); `Brisk.solve_sedumi(A, b, c, K; options...)`: a
    problem in SeDuMi format (linear, second-order and semidefinite cones); `Brisk.solve_qp(H, c, A, l, u, lb, ub)`
    and `Brisk.QpModel` (re-solves from the previous active set): convex QPs; `Brisk.solve_file(file)`: any file
    the command line reads.
  * `Brisk.Optimizer`: a MathOptInterface optimizer, so `JuMP.Model(Brisk.Optimizer)` works
    (see `src/MOI_wrapper.jl`).

Options are BRISK's command-line options without the dash: `acc = "high"`, `fom = 1`,
`threads = 2`, `timelimit = 60`, `nohsd = true` (a flag), ... (`./brisk` with no arguments
lists them).

The library is found at `ENV["BRISK_LIBRARY"]` if set, else at `../../../libbrisk.so`
(`.dylib`) relative to this file, i.e. in the BRISK source directory that contains
`julia/Brisk`. `Brisk.load_library(path)` loads another one.
"""
module Brisk

import Libdl
import LinearAlgebra
import SparseArrays
import MathOptInterface as MOI

const _LIB = Ref{Ptr{Cvoid}}(C_NULL)
const _LIBPATH = Ref{String}("")
const _FN = Dict{Symbol,Ptr{Cvoid}}()
# the solver has process-wide state (capi.c): one solve at a time
const _LOCK = ReentrantLock()

function _default_library_path()
    p = get(ENV, "BRISK_LIBRARY", "")
    isempty(p) || return p
    return normpath(joinpath(@__DIR__, "..", "..", "..", "libbrisk." * Libdl.dlext))
end

"""
    Brisk.load_library(path::AbstractString = <default>)

Load `libbrisk` from `path` (done automatically on first use). On Linux the library is
opened with `RTLD_DEEPBIND`, so that its BLAS/LAPACK calls go to the (LP64) BLAS it was
linked with and not to Julia's `libblastrampoline`, which exports the same symbol names.
Like the command-line solver, BRISK wants its BLAS single-threaded (OpenBLAS's worker
threads spin next to BRISK's OpenMP threads): `OPENBLAS_NUM_THREADS=1` is set while the
library and its BLAS are loaded, unless the variable (or `BRISK_BLASMT`) is already set.
"""
function load_library(path::AbstractString = _default_library_path())
    if !isfile(path)
        error("libbrisk not found at $path: build it with `make libbrisk` in the BRISK " *
              "source directory, or set ENV[\"BRISK_LIBRARY\"] to its path")
    end
    set_env = !haskey(ENV, "OPENBLAS_NUM_THREADS") && !haskey(ENV, "BRISK_BLASMT")
    set_env && (ENV["OPENBLAS_NUM_THREADS"] = "1")
    flags = Libdl.RTLD_NOW | Libdl.RTLD_LOCAL
    Sys.islinux() && (flags |= Libdl.RTLD_DEEPBIND)
    h = try
        Libdl.dlopen(path, flags)
    finally
        set_env && delete!(ENV, "OPENBLAS_NUM_THREADS")
    end
    _LIB[] = h
    _LIBPATH[] = String(path)
    empty!(_FN)
    return path
end

function _fn(name::Symbol)
    _LIB[] == C_NULL && load_library()
    return get!(() -> Libdl.dlsym(_LIB[], name), _FN, name)
end

"""
    Brisk.version() -> String

The version of the loaded `libbrisk`.
"""
version() = unsafe_string(ccall(_fn(:brisk_version), Cstring, ()))

"""
    Brisk.library_path() -> String

The path of the loaded `libbrisk` (loading it if needed).
"""
function library_path()
    _LIB[] == C_NULL && load_library()
    return _LIBPATH[]
end

# ---- output ---------------------------------------------------------------------------

function _print_to_julia(s::Cstring, is_err::Cint)::Cint
    print(is_err != 0 ? stderr : stdout, unsafe_string(s))
    return Cint(0)
end

const _OUTPUT_MODES = (:julia, :stdout, :silent)

# :julia  - BRISK's output through Julia's stdout/stderr (redirect_stdout, notebooks, ...)
# :stdout - written by C to the process's stdout/stderr (as the command line does)
# :silent - nothing but error messages
function _set_output(mode::Symbol)
    mode in _OUTPUT_MODES || throw(ArgumentError("output must be one of $(_OUTPUT_MODES), not :$mode"))
    if mode == :julia
        cb = @cfunction(_print_to_julia, Cint, (Cstring, Cint))
        ccall(_fn(:brisk_set_output), Cvoid, (Cint, Ptr{Cvoid}), 2, cb)
    else
        ccall(_fn(:brisk_set_output), Cvoid, (Cint, Ptr{Cvoid}), mode == :silent ? 1 : 0, C_NULL)
    end
    return
end

# ---- options --------------------------------------------------------------------------

"""
    Brisk.option_args(options) -> Vector{String}

BRISK command-line arguments from `name => value` pairs: `"acc" => "high"` gives
`["-acc", "high"]`, `"nohsd" => true` gives `["-nohsd"]` (a flag), `"x" => false` or
`nothing` gives nothing. A leading dash in the name is optional. A value that is a vector
of strings is appended verbatim (`"args" => ["-acc", "high"]`).
"""
function option_args(options)
    args = String[]
    for (k, v) in options
        name = String(k)
        if v isa AbstractVector{<:AbstractString}
            append!(args, String.(v))
            continue
        end
        (v === false || v === nothing) && continue
        flag = startswith(name, "-") ? name : "-" * replace(name, "_" => "-")   # certify_y -> -certify-y
        push!(args, flag)
        v === true || push!(args, v isa AbstractFloat ? repr(Float64(v)) : string(v))
    end
    return args
end

# ---- results --------------------------------------------------------------------------

"""
    Brisk.Result

The solution of a problem in BRISK's convention (the SDPA file's, with C = -F0,
A_i = F_i, b = c):

    (P) min <C,X>  s.t. <A_i,X> = b_i, X in K
    (D) max b'y    s.t. C - sum_i y_i A_i = Z in K

(the SDPA primal variable is x = -y; the SDPA optimal value is -primal_objective).

Fields: `status` (0 optimal, 1 primal infeasible, 2 dual infeasible - of (P) and (D), i.e.
swapped with respect to the SDPA names -, 3 iteration limit, 4 numerical difficulties,
5 reduced accuracy, 6 time limit; -1 not solved), `status_string`, `exit_code` (the command
line's), `iterations`, `primal_objective` <C,X>, `dual_objective` b'y, `dimacs` (errors 1-6
on the data given), `solve_time`, `blocksizes`, `y`, `X` (per block: a matrix for an SDP
block, a vector for an LP block; `nothing` when the engine returned no X), `Z`, `bound`
(`nothing` unless the option `bound = "p"`, `"d"` or `"pd"` was given): a named tuple `(side,
value, resid, lammin, valid, certified, rigorous)` of the first side asked for — `side` `:p`
(an upper bound ⟨C,X⟩) or `:d` (a lower bound b'y); a bound is checked rigorously whenever it
is asked for, and `rigorous` is a guaranteed bound only when `certified` (NaN otherwise) —, and
`bounds`: a `Dict` from each side asked for (`:p`, `:d`) to such a named tuple with `src` (where
the certificate came from) and the certificate itself, `X` (as `X`) for `:p` and `y` for `:d`
(`nothing` without a certificate). The returned `y`, `X`, `Z` are the solve's own point, never
the certificate.

`primal_kind` and `dual_kind` (8 December 2026): what the result holds, each certificate checked on the data as
given by the library. `primal_kind` 1: the primal point is given; 2: it is not (`nothing` or zeros, as the field's
type allows) and `ray` holds a direction that improves the objective without bound and keeps every constraint (the
problem is dual infeasible). `dual_kind` 1: the dual point is given; 2: it is not, `dual_objective` is NaN, and
`farkas_y` with `farkas_z` (`farkas_Z` per block) = -A'y is a Farkas certificate (the problem is primal infeasible).
0: nothing of that side. Until then a certificate came in the point's fields and could not be told from a point.
Here `ray` is a vector of blocks (⟨C,X⟩ < 0, ⟨A_i,X⟩ = 0, X in K) and `y` is zeros and `Z` empty blocks
without a dual point.
"""
struct Result
    status::Int
    status_string::String
    exit_code::Int
    iterations::Int
    primal_objective::Float64
    dual_objective::Float64
    dimacs::NTuple{6,Float64}
    solve_time::Float64
    blocksizes::Vector{Int}
    y::Vector{Float64}
    X::Union{Nothing,Vector{Array{Float64}}}
    Z::Vector{Array{Float64}}
    bound::Union{Nothing,NamedTuple}   # with "bound" (BRISK's -bound p|d|pd), the first side asked for
    bounds::Union{Nothing,Dict{Symbol,NamedTuple}}   # ... each side asked for, with its certificate
    primal_kind::Int                                 # 0 nothing, 1 a point X, 2 a ray (ray)
    dual_kind::Int                                   # 0 nothing, 1 a dual point y, Z, 2 a Farkas certificate
    ray::Union{Nothing,Vector{Array{Float64}}}
    farkas_y::Union{Nothing,Vector{Float64}}
    farkas_Z::Union{Nothing,Vector{Array{Float64}}}
end

function Base.show(io::IO, r::Result)
    print(io, "Brisk.Result(", r.status_string, ", ", r.iterations, " iterations, <C,X> = ",
          r.primal_objective, ", b'y = ", r.dual_objective, ", DIMACS max ",
          maximum(abs, r.dimacs), ", ", round(r.solve_time; digits = 3), " s)")
end

function _block(p::Ptr{Cdouble}, s::Int)
    n = abs(s)
    p == C_NULL && return s < 0 ? zeros(0) : zeros(0, 0)   # a block that is not returned (a large chordal block): empty, not n x n zeros
    v = copy(unsafe_wrap(Array, p, s < 0 ? n : n * n))
    return s < 0 ? v : reshape(v, n, n)
end

# (8 December 2026) what a result holds (brisk_result_primal_kind, _dual_kind) and the library's vectors
_kinds(r::Ptr{Cvoid}) = (Int(ccall(_fn(:brisk_result_primal_kind), Cint, (Ptr{Cvoid},), r)),
                         Int(ccall(_fn(:brisk_result_dual_kind), Cint, (Ptr{Cvoid},), r)))
_vec_or_nothing(p::Ptr{Cdouble}, k::Int) = p == C_NULL ? nothing : (k == 0 ? zeros(0) : copy(unsafe_wrap(Array, p, k)))
# the vector certificates of the forms with vectors (SeDuMi, general, QP, LP): the ray, the Farkas y and z = -A'y
function _certs(r::Ptr{Cvoid}, n::Int, m::Int)
    pk, dk = _kinds(r)
    ray = _vec_or_nothing(ccall(_fn(:brisk_result_ray_sx), Ptr{Cdouble}, (Ptr{Cvoid},), r), n)
    fy = _vec_or_nothing(ccall(_fn(:brisk_result_farkas_y), Ptr{Cdouble}, (Ptr{Cvoid},), r), m)
    fz = _vec_or_nothing(ccall(_fn(:brisk_result_farkas_sz), Ptr{Cdouble}, (Ptr{Cvoid},), r), n)
    return pk, dk, ray, fy, fz
end

function _read_result(r::Ptr{Cvoid})
    st = Int(ccall(_fn(:brisk_result_status), Cint, (Ptr{Cvoid},), r))
    sstr = unsafe_string(ccall(_fn(:brisk_result_status_str), Cstring, (Ptr{Cvoid},), r))
    ec = Int(ccall(_fn(:brisk_result_exit_code), Cint, (Ptr{Cvoid},), r))
    it = Int(ccall(_fn(:brisk_result_iterations), Cint, (Ptr{Cvoid},), r))
    m = Int(ccall(_fn(:brisk_result_m), Cint, (Ptr{Cvoid},), r))
    nb = Int(ccall(_fn(:brisk_result_nblk), Cint, (Ptr{Cvoid},), r))
    bs = [Int(ccall(_fn(:brisk_result_blocksize), Cint, (Ptr{Cvoid}, Cint), r, k)) for k in 0:nb-1]
    pobj = ccall(_fn(:brisk_result_pobj), Cdouble, (Ptr{Cvoid},), r)
    dobj = ccall(_fn(:brisk_result_dobj), Cdouble, (Ptr{Cvoid},), r)
    t = ccall(_fn(:brisk_result_time), Cdouble, (Ptr{Cvoid},), r)
    err = zeros(6)
    ccall(_fn(:brisk_result_dimacs), Cvoid, (Ptr{Cvoid}, Ptr{Cdouble}), r, err)
    yp = ccall(_fn(:brisk_result_y), Ptr{Cdouble}, (Ptr{Cvoid},), r)
    y = yp == C_NULL ? zeros(m) : copy(unsafe_wrap(Array, yp, m))
    havex = ccall(_fn(:brisk_result_have_x), Cint, (Ptr{Cvoid},), r) != 0
    X = havex ? Array{Float64}[_block(ccall(_fn(:brisk_result_X), Ptr{Cdouble}, (Ptr{Cvoid}, Cint), r, k - 1), bs[k]) for k in 1:nb] : nothing
    Z = Array{Float64}[_block(ccall(_fn(:brisk_result_Z), Ptr{Cdouble}, (Ptr{Cvoid}, Cint), r, k - 1), bs[k]) for k in 1:nb]
    bo = zeros(6)
    side = Int(ccall(_fn(:brisk_result_bound), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), r, bo))
    bound = side == 0 ? nothing :
        (side = side == 1 ? :p : :d, value = bo[1], resid = bo[2], lammin = bo[3], valid = bo[4] != 0,
         certified = bo[5] != 0, rigorous = bo[6])
    bounds = _read_bounds(r; X = k -> _block(ccall(_fn(:brisk_result_bound_X), Ptr{Cdouble}, (Ptr{Cvoid}, Cint), r, k - 1), bs[k]),
                          nb = nb, m = m)
    pk, dk = _kinds(r)
    ray = pk == 2 ? Array{Float64}[_block(ccall(_fn(:brisk_result_ray_X), Ptr{Cdouble}, (Ptr{Cvoid}, Cint), r, k - 1), bs[k]) for k in 1:nb] : nothing
    fy = dk == 2 ? _vec_or_nothing(ccall(_fn(:brisk_result_farkas_y), Ptr{Cdouble}, (Ptr{Cvoid},), r), m) : nothing
    fZ = dk == 2 ? Array{Float64}[_block(ccall(_fn(:brisk_result_farkas_Z), Ptr{Cdouble}, (Ptr{Cvoid}, Cint), r, k - 1), bs[k]) for k in 1:nb] : nothing
    return Result(st, sstr, ec, it, pobj, dobj, Tuple(err), t, bs, y, X, Z, bound, bounds, pk, dk, ray, fy, fZ)
end

# each side asked for (-bound p|d|pd) with its certificate: X blocks (SDPA form) or x (SeDuMi
# form, n) for :p, y for :d; nothing when no side was asked for
function _read_bounds(r::Ptr{Cvoid}; X = nothing, nb = 0, m = 0, n = 0)
    out = Dict{Symbol,NamedTuple}()
    bo = zeros(6)
    for (side, name) in ((1, :p), (2, :d))
        st = Int(ccall(_fn(:brisk_result_bound_of), Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}), r, side, bo))
        st == 0 && continue
        src = unsafe_string(ccall(_fn(:brisk_result_bound_src), Cstring, (Ptr{Cvoid}, Cint), r, side))
        cert = nothing
        if side == 1 && st == 2
            if X !== nothing && nb > 0
                ok = ccall(_fn(:brisk_result_bound_X), Ptr{Cdouble}, (Ptr{Cvoid}, Cint), r, 0) != C_NULL
                cert = ok ? Array{Float64}[X(k) for k in 1:nb] : nothing
            else
                p = ccall(_fn(:brisk_result_bound_sx), Ptr{Cdouble}, (Ptr{Cvoid},), r)
                cert = p == C_NULL || n == 0 ? nothing : copy(unsafe_wrap(Array, p, n))
            end
        elseif side == 2 && st == 2
            p = ccall(_fn(:brisk_result_bound_y), Ptr{Cdouble}, (Ptr{Cvoid},), r)
            cert = p == C_NULL || m == 0 ? nothing : copy(unsafe_wrap(Array, p, m))
        end
        out[name] = side == 1 ?
            (kind = :upper, have = st == 2, value = bo[1], resid = bo[2], lammin = bo[3], valid = bo[4] != 0,
             certified = bo[5] != 0, rigorous = bo[6], src = src, X = cert) :
            (kind = :lower, have = st == 2, value = bo[1], resid = bo[2], lammin = bo[3], valid = bo[4] != 0,
             certified = bo[5] != 0, rigorous = bo[6], src = src, y = cert)
    end
    return isempty(out) ? nothing : out
end

"""
    Brisk.BriskError

Thrown when BRISK returns no solution: invalid options or data (the messages are printed
by BRISK), or an abort (out of memory).
"""
struct BriskError <: Exception
    code::Int
    msg::String
end
Base.showerror(io::IO, e::BriskError) = print(io, "BriskError(", e.code, "): ", e.msg)

"""
    Brisk.hp_solution() -> NamedTuple or nothing

All the digits of the last high-precision solve (option `prec = "dd"`, `"qd"` or a number of
digits): `(digits, blocksizes, pobj, dobj, y, X, Z)` as `BigFloat`s of sufficient precision
(`pobj` is `<C,X>`, `dobj` is `b'y`; `X[k]`, `Z[k]` are matrices, or vectors for LP blocks).
The `Result` of that solve holds the same solution rounded to `Float64`. Returns `nothing`
when the last solve was not a high-precision one. The solution is the solve's own point. With
`bound = "p"`, `"d"` or `"pd"`, `bounds` maps each certified side (`:p`, `:d`) to
`(bound, X)` or `(bound, y)`: the rigorous bound on the optimal value of (P) (upper for p,
lower for d; rounded outward) and the certificate with all the digits of its check; `bound` is
that of the first side (`nothing` without one).
"""
function hp_solution()
    digits = Int(ccall(_fn(:brisk_hp_digits), Cint, ()))
    digits <= 0 && return nothing
    prec = ceil(Int, digits * log2(10)) + 16
    function get(what, block = 0)
        n = -ccall(_fn(:brisk_hp_text), Clonglong, (Cint, Cint, Ptr{UInt8}, Clonglong), what, block, C_NULL, 0)
        n <= 0 && return BigFloat[]
        buf = Vector{UInt8}(undef, n)
        len = ccall(_fn(:brisk_hp_text), Clonglong, (Cint, Cint, Ptr{UInt8}, Clonglong), what, block, buf, n)
        return [parse(BigFloat, t; precision = prec) for t in split(String(buf[1:len]))]
    end
    nb = Int(ccall(_fn(:brisk_hp_nblk), Cint, ()))
    bs = [Int(ccall(_fn(:brisk_hp_blocksize), Cint, (Cint,), k - 1)) for k in 1:nb]
    blk(what, k) = bs[k] < 0 ? get(what, k - 1) : permutedims(reshape(get(what, k - 1), bs[k], bs[k]))
    first_or_nothing(v) = isempty(v) ? nothing : v[1]
    # the certificates, with all the digits of their check
    cd = Int(ccall(_fn(:brisk_hp_cert_digits), Cint, ()))
    cprec = ceil(Int, max(cd, digits) * log2(10)) + 16
    function getc(what, block = 0)
        n = -ccall(_fn(:brisk_hp_text), Clonglong, (Cint, Cint, Ptr{UInt8}, Clonglong), what, block, C_NULL, 0)
        n <= 0 && return BigFloat[]
        buf = Vector{UInt8}(undef, n)
        len = ccall(_fn(:brisk_hp_text), Clonglong, (Cint, Cint, Ptr{UInt8}, Clonglong), what, block, buf, n)
        return [parse(BigFloat, t; precision = cprec) for t in split(String(buf[1:len]))]
    end
    bounds = Dict{Symbol,NamedTuple}()
    bp = first_or_nothing(get(6)); bd = first_or_nothing(get(7))
    bp === nothing || (bounds[:p] = (bound = bp, X = [bs[k] < 0 ? getc(8, k - 1) : permutedims(reshape(getc(8, k - 1), bs[k], bs[k])) for k in 1:nb]))
    bd === nothing || (bounds[:d] = (bound = bd, y = getc(9)))
    return (digits = digits, blocksizes = bs, pobj = first_or_nothing(get(0)), dobj = first_or_nothing(get(1)), y = get(2),
            X = [blk(3, k) for k in 1:nb], Z = [blk(4, k) for k in 1:nb], bound = first_or_nothing(get(5)), bounds = bounds)
end

function _check(rc, res)
    rc < 0 && throw(BriskError(rc, "BRISK stopped (out of memory, or an option it rejected late); see the messages above"))
    rc == 1 && throw(BriskError(rc, "invalid options; see the messages above"))
    rc == 2 && throw(BriskError(rc, "the problem could not be read (invalid data); see the messages above"))
    res.status < 0 && throw(BriskError(rc, "BRISK returned no solution; see the messages above"))
    return res
end

# a QP's exit code is 0 (optimal, reduced accuracy) or 1 (any other status), as on the command line: the run failed only
# when it returned no solution (status -1: a QP that is not convex, invalid data, an unknown option)
function _check_qp(rc, res)
    rc < 0 && throw(BriskError(rc, "BRISK stopped (out of memory); see the messages above"))
    res.status < 0 && throw(BriskError(rc, "the QP solver returned no solution (a QP that is not convex, invalid data or an option it does not take); see the messages above"))
    return res
end

function _with_result(f, reader = _read_result)
    r = ccall(_fn(:brisk_result_new), Ptr{Cvoid}, ())
    r == C_NULL && throw(OutOfMemoryError())
    try
        rc = f(r)
        return rc, reader(r)
    finally
        ccall(_fn(:brisk_result_delete), Cvoid, (Ptr{Cvoid},), r)
    end
end

# 4.39 (ISSUES 23): Ctrl-C. With more than one Julia thread the solve runs in a spawned task and
# the calling task waits; an InterruptException there calls brisk_interrupt(), and the solve
# returns its current iterate (status TIME LIMIT, `Brisk.interrupted()` true). With one thread a
# ccall cannot be interrupted (Julia delivers the exception when it returns).
function _interruptible(g)
    (Threads.nthreads() > 1 && Threads.threadid() == 1) || return g()
    # the solve on another thread than the calling one (the root task on thread 1 receives the
    # InterruptException; a ccall on thread 1 would block its delivery): ThreadPools.jl's way
    t = Task(g); t.sticky = true
    ccall(:jl_set_task_tid, Cint, (Any, Cint), t, Threads.nthreads() - 1)
    schedule(t)
    try
        # a timed wait: the sleeping root task reaches a safepoint, where Julia delivers the
        # InterruptException (an untimed fetch would sleep until the solve ends)
        while !istaskdone(t)
            sleep(0.05)
        end
    catch e
        e isa InterruptException || rethrow()
        ccall(_fn(:brisk_interrupt), Cvoid, ())
    end
    return fetch(t)
end

"""
    Brisk.interrupted() -> Bool

Whether the last solve was stopped by an interrupt (Ctrl-C with Julia started with `-t 2` or
more threads, or `Brisk.interrupt()` from another task).
"""
interrupted() = ccall(_fn(:brisk_interrupted), Cint, ()) != 0

"""
    Brisk.interrupt()

Stop the running solve as if its time limit were reached now (callable from any task or thread).
"""
interrupt() = ccall(_fn(:brisk_interrupt), Cvoid, ())

# The option pair that tells libbrisk which interface and command called it: the advice at the
# end of the log (more accuracy, a guaranteed bound) is then written in that command's syntax.
# Libraries before 1.3.2 do not know the option and are not given it.
function _tagged(args::Vector{String}, tag::String)
    v = tryparse(VersionNumber, version())
    (v === nothing || v < v"1.3.2") && return args
    return vcat(args, ["-caller", tag])
end

function _call(f, args::Vector{String}, output::Symbol, reader = _read_result, check = _check)
    lock(_LOCK) do
        _set_output(output)
        flush(stdout); flush(stderr)
        cargs = [Base.unsafe_convert(Cstring, a) for a in args]
        GC.@preserve args cargs begin
            rc, res = _interruptible(() -> _with_result(r -> f(r, cargs), reader))
        end
        _set_output(:stdout)
        return check(rc, res)
    end
end

"""
    Brisk.solve_sdpa(file::AbstractString; output = :julia, options...) -> Brisk.Result

Solve an SDPA sparse file (`.dat-s`) exactly as the command line `./brisk file options...`
does. `output`: `:julia` (BRISK's messages through Julia's `stdout`), `:stdout` (written by
C directly) or `:silent`. Other keywords are BRISK options (`acc = "high"`, `fom = 1`, ...).
"""
function solve_sdpa(file::AbstractString; output::Symbol = :julia, options...)
    isfile(file) || throw(ArgumentError("no such file: $file"))
    args = _tagged(option_args(options), "julia:solve_sdpa")
    return _call(args, output) do r, cargs
        Int(ccall(_fn(:brisk_solve_file), Cint, (Cstring, Cint, Ptr{Cstring}, Ptr{Cvoid}),
                  file, length(cargs), cargs, r))
    end
end

"""
    Brisk.solve_sdpa_data(m, blocksizes, c, mat, blk, i, j, v; output = :julia, options...) -> Brisk.Result

Solve the problem whose SDPA file would have `m` constraints, the block sizes `blocksizes`
(LP blocks negative), the objective `c` (length `m`) and the entries
`(mat[q], blk[q], i[q], j[q], v[q])`, 1-based as in the file (`mat` 0 for F0, 1..m for
F_i; entries with i > j are swapped; zeros are skipped). Nothing is written to disk; the
result is the same as `solve_sdpa` on that file.
"""
function solve_sdpa_data(m::Integer, blocksizes::AbstractVector{<:Integer}, c::AbstractVector{<:Real},
                         mat::AbstractVector{<:Integer}, blk::AbstractVector{<:Integer},
                         i::AbstractVector{<:Integer}, j::AbstractVector{<:Integer}, v::AbstractVector{<:Real};
                         output::Symbol = :julia, options...)
    length(c) == m || throw(DimensionMismatch("length(c) = $(length(c)) != m = $m"))
    nnz = length(v)
    all(x -> length(x) == nnz, (mat, blk, i, j)) || throw(DimensionMismatch("mat, blk, i, j, v must have the same length"))
    return _solve_data(m, blocksizes, c, mat, blk, i, j, v, _tagged(option_args(options), "julia:solve_sdpa_data"), output)
end

# the same with the options already as command-line arguments (the MOI wrapper)
function _solve_data(m, blocksizes, c, mat, blk, i, j, v, args::Vector{String}, output::Symbol)
    nnz = length(v)
    bs = Vector{Cint}(blocksizes)
    cc = Vector{Cdouble}(c)
    mat32, blk32, i32, j32 = Vector{Cint}(mat), Vector{Cint}(blk), Vector{Cint}(i), Vector{Cint}(j)
    vv = Vector{Cdouble}(v)
    return _call(args, output) do r, cargs
        Int(ccall(_fn(:brisk_solve_data), Cint,
                  (Cint, Cint, Ptr{Cint}, Ptr{Cdouble}, Int64, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble},
                   Cint, Ptr{Cstring}, Ptr{Cvoid}),
                  m, length(bs), bs, cc, nnz, mat32, blk32, i32, j32, vv, length(cargs), cargs, r))
    end
end

"""
    Brisk.write_sdpa(file, m, blocksizes, c, mat, blk, i, j, v; comment = "")

Write the numbers of `solve_sdpa_data` as an SDPA sparse file (full precision), e.g. to
reproduce a JuMP model's solve with the command-line solver.
"""
function write_sdpa(file::AbstractString, m, blocksizes, c, mat, blk, i, j, v; comment::AbstractString = "")
    open(file, "w") do io
        println(io, "\"", isempty(comment) ? "written by Brisk.jl" : replace(comment, '\n' => ' '))
        println(io, m)
        println(io, length(blocksizes))
        println(io, join(blocksizes, " "))
        println(io, join((repr(Float64(x)) for x in c), " "))
        for q in eachindex(v)
            v[q] == 0 && continue
            println(io, mat[q], " ", blk[q], " ", i[q], " ", j[q], " ", repr(Float64(v[q])))
        end
    end
    return file
end

# ---- problems in SeDuMi format -------------------------------------------------------------------

"""
    Brisk.ConeResult

The solution of a problem in SeDuMi format (`Brisk.solve_sedumi`): `status`, `status_string`,
`exit_code`, `iterations`, `primal_objective` (c'x), `dual_objective` (b'y), `dimacs`,
`solve_time`, and the vectors `x` (primal), `y`, `z = c - A'y` (dual slack), in the order of
`K`. `x` is `nothing` when the engine returned no primal point; `y` and `z` are zeros without a
dual point. For an infeasible problem the certificate is apart from them (8 December 2026; until
then it came in `y` or `x`): `farkas_y`, `farkas_z = -A'y` (status 1: b'y > 0, `farkas_z` in K*)
or `ray` (status 2: c'x < 0, A x = 0, x in K).

`primal_kind` and `dual_kind` (8 December 2026): what the result holds, each certificate checked on the data as
given by the library. `primal_kind` 1: the primal point is given; 2: it is not (`nothing` or zeros, as the field's
type allows) and `ray` holds a direction that improves the objective without bound and keeps every constraint (the
problem is dual infeasible). `dual_kind` 1: the dual point is given; 2: it is not, `dual_objective` is NaN, and
`farkas_y` with `farkas_z` (`farkas_Z` per block) = -A'y is a Farkas certificate (the problem is primal infeasible).
0: nothing of that side. Until then a certificate came in the point's fields and could not be told from a point.
"""
struct ConeResult
    status::Int
    status_string::String
    exit_code::Int
    iterations::Int
    primal_objective::Float64
    dual_objective::Float64
    dimacs::NTuple{6,Float64}
    solve_time::Float64
    x::Union{Nothing,Vector{Float64}}
    y::Vector{Float64}
    z::Vector{Float64}
    bounds::Union{Nothing,Dict{Symbol,NamedTuple}}   # -bound p|d|pd: as Result's, the certificate x (:p) or y (:d)
    primal_kind::Int
    dual_kind::Int
    ray::Union{Nothing,Vector{Float64}}
    farkas_y::Union{Nothing,Vector{Float64}}
    farkas_z::Union{Nothing,Vector{Float64}}
end

function Base.show(io::IO, r::ConeResult)
    print(io, "Brisk.ConeResult(", r.status_string, ", ", r.iterations, " iterations, c'x = ",
          r.primal_objective, ", b'y = ", r.dual_objective, ", max error ",
          maximum(abs, r.dimacs), ", ", round(r.solve_time; digits = 3), " s)")
end

function _read_cone_result(r::Ptr{Cvoid})
    st = Int(ccall(_fn(:brisk_result_status), Cint, (Ptr{Cvoid},), r))
    sstr = unsafe_string(ccall(_fn(:brisk_result_status_str), Cstring, (Ptr{Cvoid},), r))
    ec = Int(ccall(_fn(:brisk_result_exit_code), Cint, (Ptr{Cvoid},), r))
    it = Int(ccall(_fn(:brisk_result_iterations), Cint, (Ptr{Cvoid},), r))
    m = Int(ccall(_fn(:brisk_result_m), Cint, (Ptr{Cvoid},), r))
    n = Int(ccall(_fn(:brisk_result_sn), Cint, (Ptr{Cvoid},), r))
    pobj = ccall(_fn(:brisk_result_pobj), Cdouble, (Ptr{Cvoid},), r)
    dobj = ccall(_fn(:brisk_result_dobj), Cdouble, (Ptr{Cvoid},), r)
    t = ccall(_fn(:brisk_result_time), Cdouble, (Ptr{Cvoid},), r)
    err = zeros(6)
    ccall(_fn(:brisk_result_dimacs), Cvoid, (Ptr{Cvoid}, Ptr{Cdouble}), r, err)
    vec(p, k) = p == C_NULL ? nothing : copy(unsafe_wrap(Array, p, k))
    x = vec(ccall(_fn(:brisk_result_sx), Ptr{Cdouble}, (Ptr{Cvoid},), r), n)
    y = vec(ccall(_fn(:brisk_result_y), Ptr{Cdouble}, (Ptr{Cvoid},), r), m)
    z = vec(ccall(_fn(:brisk_result_sz), Ptr{Cdouble}, (Ptr{Cvoid},), r), n)
    return ConeResult(st, sstr, ec, it, pobj, dobj, Tuple(err), t, x, y === nothing ? zeros(m) : y, z === nothing ? zeros(n) : z,
                      _read_bounds(r; m = m, n = n), _certs(r, n, m)...)
end

_kget(K, k::Symbol) = K isa AbstractDict ? get(K, k, get(K, String(k), nothing)) : (hasproperty(K, k) ? getproperty(K, k) : nothing)
_kcount(K, k) = (v = _kget(K, k); v === nothing || isempty(v) ? 0 : Int(sum(v)))
_klist(K, k) = (v = _kget(K, k); v === nothing ? Cint[] : Cint[Int(d) for d in v if d > 0])

"""
    Brisk.solve_sedumi(A, b, c, K; output = :julia, options...) -> Brisk.ConeResult
    Brisk.solve_sedumi(file; output = :julia, options...)

Solve a problem in SeDuMi format,

    min c'x  s.t.  A x = b,  x in K        max b'y  s.t.  c - A'y = z in K*,

with `A` an m x n matrix (sparse or dense) and `K` a named tuple or dictionary with `f` (free
variables), `l` (nonnegative variables), `q` (second-order cones x0 >= |x(1:)|: a vector of
dimensions), `r` (rotated cones 2 x0 x1 >= |x(2:)|^2) and `s` (semidefinite blocks, each as
its d*d entries by columns), in this order: `K = (f = 2, l = 10, q = [4, 7])`. Without
semidefinite blocks the problem is solved by BRISK's SOCP solver, with them by
the semidefinite solver. `file` is a MAT-file (version 5 to 7) with `A` (or `At`), `b`, `c`, `K`.
"""
function solve_sedumi(A::AbstractMatrix{<:Real}, b::AbstractVector{<:Real}, c::AbstractVector{<:Real}, K;
                      output::Symbol = :julia, options...)
    m, n = length(b), length(c)
    size(A) == (m, n) || (size(A) == (n, m) && m != n ? (A = permutedims(A)) :
        throw(DimensionMismatch("A is $(size(A, 1)) x $(size(A, 2)), b has $m entries, c $n")))
    nf, nl, q, r, s = _kcount(K, :f), _kcount(K, :l), _klist(K, :q), _klist(K, :r), _klist(K, :s)
    nf + nl + sum(q; init = 0) + sum(r; init = 0) + sum(d -> Int(d)^2, s; init = 0) == n ||
        throw(DimensionMismatch("K does not match the number of columns of A"))
    Ap = Cint[0]; Ai = Cint[]; Ax = Cdouble[]
    if A isa SparseArrays.SparseMatrixCSC
        Ap = Vector{Cint}(A.colptr .- 1); Ai = Vector{Cint}(A.rowval .- 1); Ax = Vector{Cdouble}(A.nzval)
    else
        for j in 1:n
            for i in 1:m
                A[i, j] != 0 && (push!(Ai, i - 1); push!(Ax, A[i, j]))
            end
            push!(Ap, length(Ai))
        end
    end
    return _solve_sedumi(m, n, Ap, Ai, Ax, Vector{Cdouble}(b), Vector{Cdouble}(c), nf, nl, q, r, s,
                         _tagged(option_args(options), "julia:solve_sedumi"), output)
end

function _solve_sedumi(m, n, Ap::Vector{Cint}, Ai::Vector{Cint}, Ax::Vector{Cdouble}, b::Vector{Cdouble}, c::Vector{Cdouble},
                       nf, nl, q::Vector{Cint}, r::Vector{Cint}, s::Vector{Cint}, args::Vector{String}, output::Symbol)
    return _call(args, output, _read_cone_result) do res, cargs
        Int(ccall(_fn(:brisk_solve_sedumi), Cint,
                  (Cint, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint,
                   Cint, Ptr{Cint}, Cint, Ptr{Cint}, Cint, Ptr{Cint}, Cint, Ptr{Cstring}, Ptr{Cvoid}),
                  m, n, Ap, Ai, Ax, b, c, nf, nl, length(q), q, length(r), r, length(s), s, length(cargs), cargs, res))
    end
end

function solve_sedumi(file::AbstractString; output::Symbol = :julia, options...)
    isfile(file) || throw(ArgumentError("no such file: $file"))
    args = _tagged(option_args(options), "julia:solve_sedumi")
    return _call(args, output, _read_cone_result) do r, cargs
        Int(ccall(_fn(:brisk_solve_file), Cint, (Cstring, Cint, Ptr{Cstring}, Ptr{Cvoid}),
                  file, length(cargs), cargs, r))
    end
end

# ---- quadratic programs ---------------------------------------------------------------------------

"""
    Brisk.QpResult

The solution of a convex QP (`Brisk.solve_qp`, `Brisk.solve!` of a `Brisk.QpModel`, `Brisk.solve_file` on a QPS
file): `status` (0 optimal, 1 primal infeasible, 2 dual infeasible, 3 iteration limit, 4 numerical difficulties, 5
reduced accuracy, 6 time limit), `status_string`, `objective`, `x`, `y` (the rows' multipliers), `z` (the bounds'
multipliers), with `H x + c - A'y - z = 0`, `y[i] > 0` where row i is at its lower bound and `< 0` at its upper bound,
`z[j]` likewise for the bounds of `x[j]`; `iterations`, `solve_time`, `dimacs` (the relative primal, dual and gap
errors on the data given in entries 1, 3 and 5; the others 0). `x`, `y` and `z` are zeros where the result holds no
point; a ray has `H d = 0`, `c'd < 0` and keeps the rows and bounds with their finite sides taken as 0.

`primal_kind` and `dual_kind` (8 December 2026): what the result holds, each certificate checked on the data as
given by the library. `primal_kind` 1: the primal point is given; 2: it is not (`nothing` or zeros, as the field's
type allows) and `ray` holds a direction that improves the objective without bound and keeps every constraint (the
problem is dual infeasible). `dual_kind` 1: the dual point is given; 2: it is not, `dual_objective` is NaN, and
`farkas_y` with `farkas_z` (`farkas_Z` per block) = -A'y is a Farkas certificate (the problem is primal infeasible).
0: nothing of that side. Until then a certificate came in the point's fields and could not be told from a point.
"""
struct QpResult
    status::Int
    status_string::String
    iterations::Int
    objective::Float64
    x::Vector{Float64}
    y::Vector{Float64}
    z::Vector{Float64}
    dimacs::NTuple{6,Float64}
    solve_time::Float64
    primal_kind::Int
    dual_kind::Int
    ray::Union{Nothing,Vector{Float64}}
    farkas_y::Union{Nothing,Vector{Float64}}
    farkas_z::Union{Nothing,Vector{Float64}}
end

function Base.show(io::IO, r::QpResult)
    print(io, "Brisk.QpResult(", r.status_string, ", ", r.iterations, " iterations, objective ", r.objective,
          ", max error ", maximum(abs, r.dimacs), ")")
end

function _read_qp_result(r::Ptr{Cvoid})
    vec(p, k) = p == C_NULL || k == 0 ? zeros(k) : copy(unsafe_wrap(Array, p, k))
    n = Int(ccall(_fn(:brisk_result_sn), Cint, (Ptr{Cvoid},), r))
    m = Int(ccall(_fn(:brisk_result_m), Cint, (Ptr{Cvoid},), r))
    err = zeros(6)
    ccall(_fn(:brisk_result_dimacs), Cvoid, (Ptr{Cvoid}, Ptr{Cdouble}), r, err)
    return QpResult(Int(ccall(_fn(:brisk_result_status), Cint, (Ptr{Cvoid},), r)),
                    unsafe_string(ccall(_fn(:brisk_result_status_str), Cstring, (Ptr{Cvoid},), r)),
                    Int(ccall(_fn(:brisk_result_iterations), Cint, (Ptr{Cvoid},), r)),
                    ccall(_fn(:brisk_result_pobj), Cdouble, (Ptr{Cvoid},), r),
                    vec(ccall(_fn(:brisk_result_sx), Ptr{Cdouble}, (Ptr{Cvoid},), r), n),
                    vec(ccall(_fn(:brisk_result_y), Ptr{Cdouble}, (Ptr{Cvoid},), r), m),
                    vec(ccall(_fn(:brisk_result_sz), Ptr{Cdouble}, (Ptr{Cvoid},), r), n),
                    Tuple(err), ccall(_fn(:brisk_result_time), Cdouble, (Ptr{Cvoid},), r), _certs(r, n, m)...)
end

function _bound_vector(v, k::Int, absent::Float64, name::String)
    v === nothing && return fill(absent, k)
    length(v) == k || throw(DimensionMismatch("$name has $(length(v)) entries, expected $k"))
    return Vector{Cdouble}(v)
end

# the QP's data as the C library takes them: H's lower triangle (brisk_qp_lower: H symmetric, or one triangle of it) and
# A by columns, 0-based; an absent bound vector: no bounds of that kind
function _qp_arrays(H, c, A, l, u, lb, ub)
    n = length(c)
    Hs = H === nothing ? SparseArrays.spzeros(n, n) : SparseArrays.sparse(H)
    size(Hs) == (n, n) || throw(DimensionMismatch("H is $(size(Hs, 1)) x $(size(Hs, 2)), c has $n entries"))
    As = A === nothing ? SparseArrays.spzeros(0, n) : SparseArrays.sparse(A)
    size(As, 2) == n || throw(DimensionMismatch("A has $(size(As, 2)) columns, c has $n entries"))
    m = size(As, 1)
    Hp, Hi, Hx = Vector{Cint}(Hs.colptr .- 1), Vector{Cint}(Hs.rowval .- 1), Vector{Cdouble}(Hs.nzval)
    Lp, Li, Lx = zeros(Cint, n + 1), zeros(Cint, length(Hi) + 1), zeros(Cdouble, length(Hx) + 1)
    k = ccall(_fn(:brisk_qp_lower), Clong, (Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}),
              n, Hp, Hi, Hx, Lp, Li, Lx)
    k < 0 && throw(ArgumentError("H must be symmetric, or one triangle of a symmetric matrix"))
    return (n = n, m = m, Hp = Lp, Hi = Li, Hx = Lx, c = Vector{Cdouble}(c),
            Ap = Vector{Cint}(As.colptr .- 1), Ai = Vector{Cint}(As.rowval .- 1), Ax = Vector{Cdouble}(As.nzval),
            rl = _bound_vector(l, m, -Inf, "l"), ru = _bound_vector(u, m, Inf, "u"),
            xl = _bound_vector(lb, n, -Inf, "lb"), xu = _bound_vector(ub, n, Inf, "ub"))
end

"""
    Brisk.solve_qp(H, c, A = nothing, l = nothing, u = nothing, lb = nothing, ub = nothing;
                   c0 = 0.0, output = :julia, options...) -> Brisk.QpResult

Solve the convex QP

    min 1/2 x'Hx + c'x + c0  s.t.  l <= A x <= u,  lb <= x <= ub

by BRISK's QP solver: its dual active-set method first for a small QP (or one whose set-up costs less than the interior-point method's
estimated work), its interior-point method otherwise and when that work runs out or the active-set method does not end optimal (`qpas = true`, `qpipm = true`: that method; other options `tol`, `maxit`, `timelimit`, `threads`). H (n x n,
symmetric, or one triangle of it) and A (m x n) dense or sparse; `nothing` for a bound vector: no bounds of that kind,
and `-Inf`, `Inf` for an absent bound; an equality row has `l[i] == u[i]`. A QP that is not convex is refused (a
`BriskError`). For re-solves after changes of bounds or the cost, see [`Brisk.QpModel`](@ref).
"""
function solve_qp(H, c::AbstractVector{<:Real}, A = nothing, l = nothing, u = nothing, lb = nothing, ub = nothing;
                  c0::Real = 0.0, output::Symbol = :julia, options...)
    D = _qp_arrays(H, c, A, l, u, lb, ub)
    args = _tagged(option_args(options), "julia:solve_qp")
    return _call(args, output, _read_qp_result, _check_qp) do r, cargs
        Int(ccall(_fn(:brisk_solve_qp), Cint,
                  (Cint, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble},
                   Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Ptr{Cstring}, Ptr{Cvoid}),
                  D.n, D.m, D.Hp, D.Hi, D.Hx, D.c, Float64(c0), D.Ap, D.Ai, D.Ax, D.rl, D.ru, D.xl, D.xu,
                  length(cargs), cargs, r))
    end
end

"""
    Brisk.LpResult

The solution of an LP given as data ([`Brisk.solve_lp`](@ref)): `status` (0 optimal, 1 primal infeasible, 2 dual infeasible,
3 iteration limit, 4 numerical difficulties, 5 reduced accuracy, 6 time limit), `status_string`, `objective` (with `c0`),
`x` (`nothing` when no point is returned), `y` (the rows' multipliers: `y[i] >= 0` where row i is at its lower side, `<= 0`
at its upper side) and `z = c - A'y` (the bounds' multipliers, the same signs for `x[j]`'s bounds), `nothing` when the route
gives no exact duals (the simplex methods and the crossover always give them; the interior-point method's point only when its
duals measure exact to 1e-6 on the LP as given: `lpmethod = 4` gives them always), `iterations`, `solve_time`.

`primal_kind` and `dual_kind` (8 December 2026): what the result holds, each certificate checked on the data as
given by the library. `primal_kind` 1: the primal point is given; 2: it is not (`nothing` or zeros, as the field's
type allows) and `ray` holds a direction that improves the objective without bound and keeps every constraint (the
problem is dual infeasible). `dual_kind` 1: the dual point is given; 2: it is not, `dual_objective` is NaN, and
`farkas_y` with `farkas_z` (`farkas_Z` per block) = -A'y is a Farkas certificate (the problem is primal infeasible).
0: nothing of that side. Until then a certificate came in the point's fields and could not be told from a point.
"""
struct LpResult
    status::Int
    status_string::String
    iterations::Int
    objective::Float64
    x::Union{Nothing,Vector{Float64}}
    y::Union{Nothing,Vector{Float64}}
    z::Union{Nothing,Vector{Float64}}
    solve_time::Float64
    primal_kind::Int
    dual_kind::Int
    ray::Union{Nothing,Vector{Float64}}
    farkas_y::Union{Nothing,Vector{Float64}}
    farkas_z::Union{Nothing,Vector{Float64}}
end

function Base.show(io::IO, r::LpResult)
    print(io, "Brisk.LpResult(", r.status_string, ", ", r.iterations, " iterations, objective ", r.objective,
          r.y === nothing ? ", no duals" : "", ")")
end

function _read_lp_result(r::Ptr{Cvoid})
    vec(p, k) = p == C_NULL ? nothing : copy(unsafe_wrap(Array, p, k))
    n = Int(ccall(_fn(:brisk_result_sn), Cint, (Ptr{Cvoid},), r))
    m = Int(ccall(_fn(:brisk_result_m), Cint, (Ptr{Cvoid},), r))
    havex = ccall(_fn(:brisk_result_have_x), Cint, (Ptr{Cvoid},), r) != 0
    return LpResult(Int(ccall(_fn(:brisk_result_status), Cint, (Ptr{Cvoid},), r)),
                    unsafe_string(ccall(_fn(:brisk_result_status_str), Cstring, (Ptr{Cvoid},), r)),
                    Int(ccall(_fn(:brisk_result_iterations), Cint, (Ptr{Cvoid},), r)),
                    ccall(_fn(:brisk_result_pobj), Cdouble, (Ptr{Cvoid},), r),
                    havex ? vec(ccall(_fn(:brisk_result_sx), Ptr{Cdouble}, (Ptr{Cvoid},), r), n) : nothing,
                    vec(ccall(_fn(:brisk_result_y), Ptr{Cdouble}, (Ptr{Cvoid},), r), m),
                    vec(ccall(_fn(:brisk_result_sz), Ptr{Cdouble}, (Ptr{Cvoid},), r), n),
                    ccall(_fn(:brisk_result_time), Cdouble, (Ptr{Cvoid},), r), _certs(r, n, m)...)
end

# an LP's exit code follows the command line's for an MPS file; the call failed only when it returned no solution
function _check_lp(rc, res)
    rc < 0 && throw(BriskError(rc, "BRISK stopped (out of memory); see the messages above"))
    res.status < 0 && throw(BriskError(rc, rc == 2 ? "invalid LP data (a value not finite, an index out of range, a lower side above its upper side)" :
                                                    "BRISK returned no solution (an option it does not take?); see the messages above"))
    return res
end

"""
    Brisk.solve_lp(c, A = nothing, l = nothing, u = nothing, lb = nothing, ub = nothing;
                   c0 = 0.0, output = :julia, options...) -> Brisk.LpResult

Solve the LP

    min c'x + c0  s.t.  l <= A x <= u,  lb <= x <= ub

by the same path as an MPS file of the same LP (`Brisk.solve_file`): by default an optimal basic solution (the dual simplex
method and the interior-point method followed by a crossover to an optimal basic solution, side by side; `crossover = 0`:
the interior-point method's solution without a crossover), the presolves; `lpmethod = 1`-`5` as on the command line, other
options `tol`, `timelimit`, `threads`, ... A (m x n) dense or sparse; `nothing` for a bound vector: no bounds of that kind
(note: no default lower bound 0 as in an MPS file), and `-Inf`, `Inf` for an absent bound; an equality row has `l[i] == u[i]`.
"""
function solve_lp(c::AbstractVector{<:Real}, A = nothing, l = nothing, u = nothing, lb = nothing, ub = nothing;
                  c0::Real = 0.0, output::Symbol = :julia, options...)
    n = length(c)
    As = A === nothing ? SparseArrays.spzeros(0, n) : SparseArrays.sparse(A)
    size(As, 2) == n || throw(DimensionMismatch("A has $(size(As, 2)) columns, c has $n entries"))
    m = size(As, 1)
    Ap, Ai, Ax = Vector{Cint}(As.colptr .- 1), Vector{Cint}(As.rowval .- 1), Vector{Cdouble}(As.nzval)
    cc = Vector{Cdouble}(c)
    rl, ru = _bound_vector(l, m, -Inf, "l"), _bound_vector(u, m, Inf, "u")
    xl, xu = _bound_vector(lb, n, -Inf, "lb"), _bound_vector(ub, n, Inf, "ub")
    args = _tagged(option_args(options), "julia:solve_lp")
    return _call(args, output, _read_lp_result, _check_lp) do r, cargs
        Int(ccall(_fn(:brisk_solve_lp), Cint,
                  (Cint, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Ptr{Cdouble}, Ptr{Cdouble},
                   Ptr{Cdouble}, Ptr{Cdouble}, Cint, Ptr{Cstring}, Ptr{Cvoid}),
                  n, m, Ap, Ai, Ax, cc, Float64(c0), rl, ru, xl, xu, length(cargs), cargs, r))
    end
end

"""
    mdl = Brisk.QpModel(H, c, A = nothing, l = nothing, u = nothing, lb = nothing, ub = nothing;
                        c0 = 0.0, output = :silent, options...)
    r = Brisk.solve!(mdl)                       # a Brisk.QpResult
    Brisk.set_var_bounds!(mdl, j, lo, hi)       # lb[j] = lo, ub[j] = hi
    Brisk.set_row_bounds!(mdl, i, lo, hi)       # l[i] = lo, u[i] = hi
    Brisk.set_cost!(mdl, c)                     # the linear cost
    Brisk.update!(mdl; c, l, u, lb, ub)         # a step's new vectors in one call (any subset)
    r = Brisk.solve!(mdl)                       # from the previous active set

A convex QP (the data as in [`Brisk.solve_qp`](@ref)) kept for re-solves after changes of its bounds or its linear
cost: model predictive control, branch and bound. BRISK chooses the method for the stream of solves: its dual
active-set method, each solve from the previous active set, for a small QP and where eliminating the equality rows
leaves a problem that the stream pays for; its interior-point method otherwise, which keeps its setup between the
solves and starts from the last solution. `qpas = true`: the active-set method; `qpipm = true`: the interior-point
method. Options `tol`, `maxit`, `timelimit`; `output = :julia` prints each solve's line. The C object is freed with the model (or by `Brisk.free!`).
"""
mutable struct QpModel
    ptr::Ptr{Cvoid}
    n::Int
    m::Int
    output::Symbol
    function QpModel(ptr::Ptr{Cvoid}, n::Int, m::Int, output::Symbol)
        mdl = new(ptr, n, m, output)
        finalizer(free!, mdl)
        return mdl
    end
end

function QpModel(H, c::AbstractVector{<:Real}, A = nothing, l = nothing, u = nothing, lb = nothing, ub = nothing;
                 c0::Real = 0.0, output::Symbol = :silent, options...)
    D = _qp_arrays(H, c, A, l, u, lb, ub)
    args = option_args(options)
    # (the model's own choice of method unless one is asked for: -qpauto, as Python's QpModel and the JuMP wrapper)
    any(a -> a in ("-qpas", "-qpipm", "-qpauto"), args) || (args = vcat(args, ["-qpauto"]))
    return _qp_model(D, Float64(c0), args, output)
end

# (also the JuMP wrapper's: brisk_qp_create's options are -qpas (its default), -qpipm, -qpauto, -tol, -maxit,
# -timelimit, -q, -caller <tag>)
function _qp_model(D, c0::Float64, args::Vector{String}, output::Symbol)
    output == :silent && !("-q" in args) && (args = vcat(args, ["-q"]))
    cargs = [Base.unsafe_convert(Cstring, a) for a in args]
    ptr = lock(_LOCK) do        # (its messages, an unknown option's, through the output chosen)
        _set_output(output)
        try
            GC.@preserve args cargs ccall(_fn(:brisk_qp_create), Ptr{Cvoid},
                (Cint, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble},
                 Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cint, Ptr{Cstring}),
                D.n, D.m, D.Hp, D.Hi, D.Hx, D.c, c0, D.Ap, D.Ai, D.Ax, D.rl, D.ru, D.xl, D.xu, length(cargs), cargs)
        finally
            _set_output(:stdout)
        end
    end
    ptr == C_NULL && throw(ArgumentError("Brisk: the QP model was not created (bad data, or an option it does not take: " *
                                         join(args, ' ') * ")"))
    return QpModel(ptr, D.n, D.m, output)
end

"""
    Brisk.free!(mdl::Brisk.QpModel)

Free the model's C object now (the garbage collector does it otherwise); the model cannot be solved afterwards.
"""
free!(mdl::QpModel) = (mdl.ptr != C_NULL && ccall(_fn(:brisk_qp_destroy), Cvoid, (Ptr{Cvoid},), mdl.ptr); mdl.ptr = C_NULL; nothing)

_live(mdl::QpModel) = (mdl.ptr == C_NULL && throw(ArgumentError("Brisk: the QP model was freed")); mdl.ptr)

function set_var_bounds!(mdl::QpModel, j::Integer, lo::Real, hi::Real)
    1 <= j <= mdl.n || throw(BoundsError(1:mdl.n, j))
    ccall(_fn(:brisk_qp_set_var_bounds), Cint, (Ptr{Cvoid}, Cint, Cdouble, Cdouble), _live(mdl), j - 1, lo, hi)
    return mdl
end

function set_row_bounds!(mdl::QpModel, i::Integer, lo::Real, hi::Real)
    1 <= i <= mdl.m || throw(BoundsError(1:mdl.m, i))
    ccall(_fn(:brisk_qp_set_row_bounds), Cint, (Ptr{Cvoid}, Cint, Cdouble, Cdouble), _live(mdl), i - 1, lo, hi)
    return mdl
end

function set_cost!(mdl::QpModel, c::AbstractVector{<:Real})
    length(c) == mdl.n || throw(DimensionMismatch("c has $(length(c)) entries, the model $(mdl.n) variables"))
    cc = Vector{Cdouble}(c)
    ccall(_fn(:brisk_qp_set_cost), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), _live(mdl), cc)
    return mdl
end

"""
    Brisk.update!(mdl::Brisk.QpModel; c = nothing, l = nothing, u = nothing, lb = nothing, ub = nothing)

A step's new cost `c` and bounds (rows `l`, `u`; variables `lb`, `ub`; `-Inf`/`Inf` for none) in one call; `nothing` for a
vector that does not change. For a receding-horizon controller: one call a step in place of one per bound.
"""
function update!(mdl::QpModel; c = nothing, l = nothing, u = nothing, lb = nothing, ub = nothing)
    vec(v, k, name) = v === nothing ? nothing : (length(v) == k ? Vector{Cdouble}(v) :
        throw(DimensionMismatch("$name has $(length(v)) entries, expected $k")))
    vc, vl, vu, vlb, vub = vec(c, mdl.n, "c"), vec(l, mdl.m, "l"), vec(u, mdl.m, "u"), vec(lb, mdl.n, "lb"), vec(ub, mdl.n, "ub")
    p(v) = v === nothing ? Ptr{Cdouble}(C_NULL) : pointer(v)
    rc = GC.@preserve vc vl vu vlb vub ccall(_fn(:brisk_qp_update), Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
                                             _live(mdl), p(vc), p(vlb), p(vub), p(vl), p(vu))
    rc == 0 || throw(ArgumentError("Brisk: a cost that is not finite, or a lower bound above an upper one"))
    return mdl
end

function solve!(mdl::QpModel)
    ptr = _live(mdl)
    res = lock(_LOCK) do
        _set_output(mdl.output)
        flush(stdout); flush(stderr)
        try
            _with_result(r -> Int(ccall(_fn(:brisk_qp_resolve), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), ptr, r)), _read_qp_result)[2]
        finally
            _set_output(:stdout)
        end
    end
    res.status < 0 && throw(BriskError(-1, "the QP solver refused the model (a QP that is not convex); see the messages above"))
    return res
end

"""
    mdl = Brisk.MpcModel(N, nx, nu; ng = nothing, active_set = nothing, tol = nothing, maxit = nothing)

A linear model predictive control problem given by its stages, solved step after step from a new initial state:
minimize the sum over k < N of 1/2 [x_k; u_k]'[Q_k S_k'; S_k R_k][x_k; u_k] + q_k'x_k + r_k'u_k, plus 1/2 x_N'Q_N x_N + q_N'x_N
and the soft constraints' costs, subject to x_{k+1} = A_k x_k + B_k u_k + b_k (x_0 given), xl_k <= x_k <= xu_k (k >= 1),
ul_k <= u_k <= uu_k and gl_k <= C_k x_k + D_k u_k <= gu_k. Stages are numbered k = 0..N; `nx` (N + 1 entries or one number),
`nu` (N entries or one number) and `ng` (the rows) may differ from stage to stage. A soft constraint has slacks on its two
sides with the costs zl s_l + 1/2 Zl s_l^2 and zu s_u + 1/2 Zu s_u^2 (the stage's weights over its constraints in the order:
the bounds of x_k, the bounds of u_k, the rows); a side is soft when one of its weights is positive. Every matrix and vector
starts at zero, every bound infinite, every constraint hard.

    Brisk.set!(mdl, "A", A)            # every stage that has the field
    Brisk.set!(mdl, "q", q; k = N)     # stage k
    u0, info = Brisk.solve!(mdl, x0)   # the step from x0: the inputs to apply now; info: status, iterations, obj, ...
    x3 = get(mdl, "x", 3)              # after a solve: "u", "x", "sl", "su", "lam", "pi" at stage k (-2: all)

`active_set = true`: the active-set method on the condensed problem (the states eliminated once, each step from the
previous active set); `false`: the stage-wise interior-point method (the Newton systems by the Riccati recursion);
`nothing`: BRISK's choice.
"""
mutable struct MpcModel
    ptr::Ptr{Cvoid}
    N::Int
    nx::Vector{Int}
    nu::Vector{Int}
    solvefn::Ptr{Cvoid}         # (10 December 2026) the library's functions of a step, a setter and a field's size, looked
    setfn::Ptr{Cvoid}           # up once for the model (a lookup in a table by name at every call was a quarter of the
    sizefn::Ptr{Cvoid}          # wrapper's own time on a tiny MPC model)
    shp::Dict{String,Vector{NTuple{2,Int}}}   # (10 December 2026) the stages' shapes of a field, kept once set_stages! asked for them
    function MpcModel(ptr::Ptr{Cvoid}, N::Int, nx::Vector{Int}, nu::Vector{Int})
        mdl = new(ptr, N, nx, nu, _fn(:brisk_mpc_solve), _fn(:brisk_mpc_set), _fn(:brisk_mpc_size), Dict{String,Vector{NTuple{2,Int}}}())
        finalizer(free!, mdl)
        return mdl
    end
end

function MpcModel(N::Integer, nx, nu; ng = nothing, active_set::Union{Nothing,Bool} = nothing, tol = nothing, maxit = nothing)
    N >= 1 || throw(ArgumentError("Brisk: N must be at least 1"))
    vx = nx isa Integer ? fill(Int(nx), N + 1) : Int.(collect(nx))
    vu = vcat(nu isa Integer ? fill(Int(nu), N) : Int.(collect(nu)), 0)
    vg = ng === nothing ? zeros(Int, N + 1) : ng isa Integer ? fill(Int(ng), N + 1) : Int.(collect(ng))
    (length(vx) == N + 1 && length(vu) == N + 1 && length(vg) == N + 1) || throw(DimensionMismatch("Brisk: nx and ng need N + 1 entries, nu N entries"))
    args = String[]
    tol === nothing || append!(args, ["-tol", string(Float64(tol))])
    maxit === nothing || append!(args, ["-maxit", string(Int(maxit))])
    active_set === nothing || push!(args, active_set ? "-mpcas" : "-mpcipm")
    cargs = [Base.unsafe_convert(Cstring, a) for a in args]
    ptr = GC.@preserve args cargs ccall(_fn(:brisk_mpc_create), Ptr{Cvoid}, (Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Cint, Ptr{Cstring}),
                                        N, Cint.(vx), Cint.(vu), Cint.(vg), length(cargs), cargs)
    ptr == C_NULL && throw(ArgumentError("Brisk: the MPC model was not created (bad dimensions or options: " * join(args, ' ') * ")"))
    return MpcModel(ptr, Int(N), vx, vu)
end

free!(mdl::MpcModel) = (mdl.ptr != C_NULL && ccall(_fn(:brisk_mpc_destroy), Cvoid, (Ptr{Cvoid},), mdl.ptr); mdl.ptr = C_NULL; nothing)
_live(mdl::MpcModel) = (mdl.ptr == C_NULL && throw(ArgumentError("Brisk: the MPC model was freed")); mdl.ptr)

function _mpc_size(mdl::MpcModel, field::AbstractString, k::Integer)
    r, c = Ref{Cint}(0), Ref{Cint}(0)
    rc = ccall(mdl.sizefn, Cint, (Ptr{Cvoid}, Cstring, Cint, Ref{Cint}, Ref{Cint}), _live(mdl), field, k, r, c)
    rc == 0 || throw(ArgumentError("Brisk: unknown field \"$field\", or stage $k has none"))
    return Int(r[]), Int(c[])
end

"""
    Brisk.set!(mdl::Brisk.MpcModel, field, value; k = nothing)

Set a field (A, B, b, Q, S, R, q, r, xl, xu, ul, uu, C, D, gl, gu, zl, zu, Zl, Zu) at stage `k`, or at every stage that has
it (`k = nothing`: one value for all of them).
"""
function set!(mdl::MpcModel, field::AbstractString, value; k::Union{Nothing,Integer} = nothing)
    kk = k === nothing ? -1 : Int(k)
    r, c = _mpc_size(mdl, field, kk)
    v = value isa Real ? fill(Float64(value), 1, 1) : value
    # (10 December 2026: a vector field's value must be a vector; a matrix of as many entries was taken silently)
    ok = c == 1 ? length(v) == r && !(v isa AbstractMatrix && min(size(v)...) > 1) : (size(v) == (r, c) || ((r == 1 || c == 1) && length(v) == r * c))
    ok || throw(DimensionMismatch("Brisk: $field must be $(c == 1 ? "a vector of $r entries" : "$r x $c"), not of size $(size(v))"))
    # (10 December 2026) a Vector{Float64} or a Matrix{Float64} of the field's size is passed as it is (the library copies the
    # values; a vector's order is that of the reshaped copy below); any other value is copied as before (a stage's bounds
    # in a tiny MPC model: 0.50 -> 0.25 us a call, the bare library call 0.15 us)
    w = r * c > 0 && ((v isa Vector{Float64} && length(v) == r * c && (c == 1 || r == 1 || c == 1)) || (v isa Matrix{Float64} && size(v) == (r, c))) ? v :
        Vector{Cdouble}(vec(Matrix{Float64}(reshape(collect(v), c == 1 ? (r, 1) : (r, c)))))
    isempty(w) && (w = [0.0])
    rc = GC.@preserve w ccall(mdl.setfn, Cint, (Ptr{Cvoid}, Cstring, Cint, Ptr{Cdouble}), _live(mdl), field, kk, w)
    rc == 2 && throw(ArgumentError("Brisk: $field: an entry is not a number (or a matrix entry or a weight is infinite, or a weight negative)"))
    rc == 0 || throw(ArgumentError("Brisk: $field could not be set (its size differs between the stages: set it stage by stage)"))
    return mdl
end

"""
    Brisk.set_stages!(mdl::Brisk.MpcModel, field, values)

Set a field at every stage that has it, one value each, in one call (a trajectory of references or bounds, or a
time-varying model): `values` is a vector with one entry per such stage, a matrix with one column per stage (a vector
field), or one flat vector of the stages' values in stage order (a matrix column by column).
"""
# (10 December 2026) set_stages! from a list with one entry per stage: each entry checked against its stage's shape (a
# transposed matrix of as many entries was taken silently in the wrong order) and copied in place, column by column
function _mpc_stage_list(mdl::MpcModel, field::AbstractString, values, r::Int)
    sz = get!(mdl.shp, String(field)) do
        ns = mdl.N + (field in ("A", "B", "b", "S", "R", "r", "ul", "uu", "D") ? 0 : 1)
        [_mpc_size(mdl, field, k) for k in 0:ns-1]
    end
    length(values) == length(sz) || throw(DimensionMismatch("Brisk: $field: $(length(sz)) stages have it, $(length(values)) values given"))
    w = Vector{Cdouble}(undef, r); o = 0
    for (i, a) in enumerate(values)
        rk, ck = sz[i]
        ok = ck == 1 ? length(a) == rk && !(a isa AbstractMatrix && min(size(a)...) > 1) :
             a isa AbstractMatrix ? size(a) == (rk, ck) : (rk == 1 || ck == 1) && length(a) == rk * ck
        ok || throw(DimensionMismatch("Brisk: $field at stage $(i - 1) must be $(ck == 1 ? "a vector of $rk entries" : "$rk x $ck"), not of size $(size(a))"))
        for x in a
            o += 1; w[o] = x
        end
    end
    return w
end

function set_stages!(mdl::MpcModel, field::AbstractString, values)
    r, _ = _mpc_size(mdl, field, -2)
    # (10 December 2026) one column per stage, checked for a vector field: a matrix with one row per stage has as many
    # entries and was taken silently in the wrong order (a reference trajectory tracked as a different one)
    if values isa AbstractMatrix && min(size(values)...) > 1 && field in ("b", "q", "r", "xl", "xu", "ul", "uu", "gl", "gu", "zl", "zu", "Zl", "Zu")
        ns = mdl.N + (field in ("b", "r", "ul", "uu") ? 0 : 1)
        size(values, 2) == ns || throw(DimensionMismatch("Brisk: $field takes a matrix with one column per stage that has it ($ns columns), not $(size(values, 2))" *
                                                         (size(values, 1) == ns ? ": pass its transpose" : "")))
    end
    # (10 December 2026) a Vector{Float64} or a Matrix{Float64} (one column per stage) of the right length is passed as it is
    w = r > 0 && (values isa Vector{Float64} || values isa Matrix{Float64}) && length(values) == r ? vec(values) :
        values isa AbstractVector && !isempty(values) && first(values) isa AbstractArray ? _mpc_stage_list(mdl, field, values, r) :
        Vector{Cdouble}(vec(collect(Float64, values)))
    length(w) == r || throw(DimensionMismatch("Brisk: the stages that have $field take $r values in all, not $(length(w))"))
    isempty(w) && push!(w, 0.0)
    rc = GC.@preserve w ccall(mdl.setfn, Cint, (Ptr{Cvoid}, Cstring, Cint, Ptr{Cdouble}), _live(mdl), field, -2, w)
    rc == 2 && throw(ArgumentError("Brisk: $field: an entry is not a number (or a matrix entry or a weight is infinite, or a weight negative)"))
    rc == 0 || throw(ArgumentError("Brisk: $field could not be set"))
    return mdl
end

"""
    u0, info = Brisk.solve!(mdl::Brisk.MpcModel, x0)

The step from the initial state `x0`: the inputs `u0` to apply now; `info` a named tuple (status, iterations, obj,
errors, time, method).
"""
function solve!(mdl::MpcModel, x0::AbstractVector{<:Real})
    length(x0) == mdl.nx[1] || throw(DimensionMismatch("Brisk: x0 must have $(mdl.nx[1]) entries"))
    # (10 December 2026) no copy of x0 when it is already a Vector{Cdouble} (the C library only reads it), the inputs returned
    # without a copy, the names of the status and the method from constants, the library's function looked up once
    # for the model: on a tiny MPC step the wrapper's time above the bare call 1.15 -> about 0.2 us, 1,448 -> 352 bytes
    # allocated a step (bench/qp_r12/julia_tiny.jl, timed inside a function)
    x = x0 isa Vector{Cdouble} ? x0 : Vector{Cdouble}(x0)
    nu0 = mdl.nu[1]; u = Vector{Cdouble}(undef, max(nu0, 1)); inf = zeros(Cdouble, 9)   # (a new one each step: steps of one model from two threads stay apart)
    rc = ccall(mdl.solvefn, Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}), _live(mdl), x, u, inf)
    rc < 0 && throw(BriskError(rc, "the MPC step was not solved (x0 not finite, or the problem could not be set up)"))
    st = Int(inf[1]); mt = Int(inf[8])
    info = (status = st, status_str = 0 <= st <= 6 ? _MPC_STATUS[st + 1] : "UNKNOWN", iterations = Int(inf[2]), obj = inf[3],
            errors = inf[4:6], time = inf[7], method = mt == 1 ? "active-set (condensed)" : mt == 5 ? "stage-wise interior-point" :
            mt == 2 ? "interior-point (all variables)" : string(mt))
    return (nu0 >= 1 ? u : u[1:0]), info
end
const _MPC_STATUS = ("OPTIMAL", "PRIMAL INFEASIBLE", "DUAL INFEASIBLE", "ITERATION LIMIT", "NUMERICAL DIFFICULTIES",
                     "SOLVED TO REDUCED ACCURACY", "TIME LIMIT")

"""
    get(mdl::Brisk.MpcModel, field, k)

After a solve: "u" (stage k's inputs), "x" (its states, k = 0..N), "sl", "su" (its slacks, over its constraints), "lam"
(the multipliers of its constraints: positive at a lower side, negative at an upper one), "pi" (the multipliers of the
dynamics from stage k to k + 1); k = -2: every stage's, stacked in stage order.
"""
function Base.get(mdl::MpcModel, field::AbstractString, k::Integer)
    r, _ = _mpc_size(mdl, field, k)
    v = zeros(Cdouble, max(r, 1))
    rc = ccall(_fn(:brisk_mpc_get), Cint, (Ptr{Cvoid}, Cstring, Cint, Ptr{Cdouble}), _live(mdl), field, k, v)
    rc == 0 || throw(ArgumentError("Brisk: no solution yet (solve! first)"))
    return v[1:r]
end

"""
    Brisk.solve_file(file; output = :julia, options...)

Solve a problem file as the command line `./brisk file options...` does: an SDPA file (`.dat-s`, and MPS or CBF
files) gives a [`Brisk.Result`](@ref), a MAT-file in SeDuMi format (`.mat`) a [`Brisk.ConeResult`](@ref), a QPS file
(`.qps`: a convex QP or QCQP) a [`Brisk.QpResult`](@ref).
"""
function solve_file(file::AbstractString; output::Symbol = :julia, options...)
    isfile(file) || throw(ArgumentError("no such file: $file"))
    ext = lowercase(splitext(file)[2])
    reader = ext == ".mat" ? _read_cone_result : ext == ".qps" ? _read_qp_result : _read_result
    args = _tagged(option_args(options), "julia:solve_file")
    return _call(args, output, reader, ext == ".qps" ? _check_qp : _check) do r, cargs
        Int(ccall(_fn(:brisk_solve_file), Cint, (Cstring, Cint, Ptr{Cstring}, Ptr{Cvoid}), file, length(cargs), cargs, r))
    end
end

include("MOI_wrapper.jl")

end # module
