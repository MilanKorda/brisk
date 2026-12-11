# Tests of Brisk.jl: the low-level interface against the SDPA-file path, the MOI wrapper on
# small models with known answers, and MathOptInterface's own test suite.
#
#   julia --project=<env with Brisk developed> -e 'using Pkg; Pkg.test("Brisk")'
#   BRISK_TEST_MOI=0 skips the MOI suite (about 10 minutes on 2 cores).
using Brisk, JuMP, LinearAlgebra, Test
import MathOptInterface as MOI

# theta3: the package's examples/ directory, else the development tree's SDPLIB copy
const SDPLIB = get(ENV, "BRISK_SDPLIB",
    let ex = joinpath(@__DIR__, "..", "..", "..", "examples")
        isfile(joinpath(ex, "theta3.dat-s")) ? ex :
            joinpath(@__DIR__, "..", "..", "..", "..", "inst", "brisk-instances-4.13", "sdplib")
    end)

# the numbers of an SDPA file (for the in-memory path)
function read_sdpa_numbers(file)
    lines = [l for l in eachline(file) if !startswith(l, "\"") && !startswith(l, "*")]
    tok(l) = split(replace(l, r"[,{}()]" => " "))
    m = parse(Int, tok(lines[1])[1]); nb = parse(Int, tok(lines[2])[1])
    bs = parse.(Int, tok(lines[3]))[1:nb]
    c = parse.(Float64, tok(lines[4]))[1:m]
    mat, blk, ii, jj, v = Int[], Int[], Int[], Int[], Float64[]
    for l in lines[5:end]
        t = tok(l)
        length(t) < 5 && continue
        push!(mat, parse(Int, t[1])); push!(blk, parse(Int, t[2])); push!(ii, parse(Int, t[3])); push!(jj, parse(Int, t[4]))
        push!(v, parse(Float64, t[5]))
    end
    return m, bs, c, mat, blk, ii, jj, v
end

# the models of the JuMP tests, in each SDPA form the wrapper can build
const FORMS = ("auto", "image", "kernel")
function brisk_model(form)
    model = Model(Brisk.Optimizer)
    set_silent(model)
    set_attribute(model, "form", form)
    return model
end

@testset "Brisk.jl" begin

@testset "high precision" begin
    f = joinpath(@__DIR__, "..", "..", "..", "examples", "truss1.dat-s")
    if isfile(f)
        r = Brisk.solve_sdpa(f; prec = "qd", output = :silent)
        @test r.status == 0
        @test maximum(abs, r.dimacs) < 1e-45
        h = Brisk.hp_solution()
        @test h.digits >= 63 && length(h.X) == length(h.blocksizes)
        @test abs(h.pobj - h.dobj) < big"1e-43" * (1 + abs(h.dobj))
        @test h.y isa Vector{BigFloat} && size(h.X[1]) == (h.blocksizes[1], h.blocksizes[1])
        r2 = Brisk.solve_sdpa(f; prec = "dd", lralm = 1, output = :silent)
        @test r2.status == 0 && abs(r2.dual_objective - r.dual_objective) < 1e-12
        @test Brisk.hp_solution().bound === nothing
        # ex-post certification in high precision: rigorous bounds that enclose the optimum
        rd = Brisk.solve_sdpa(f; prec = "dd", bound = "d", output = :silent)
        hd = Brisk.hp_solution()
        rp = Brisk.solve_sdpa(f; prec = "dd", bound = "p", output = :silent)
        hp = Brisk.hp_solution()
        @test hd.bound isa BigFloat && hp.bound isa BigFloat
        @test hd.bound <= hp.bound && hp.bound - hd.bound < big"1e-20" * (1 + abs(hd.bound))
        @test hd.digits >= 30 && collect(keys(hd.bounds)) == [:d] && hd.bounds[:d].bound == hd.bound
        rb = Brisk.solve_sdpa(f; prec = "dd", bound = "pd", output = :silent)        # both sides in one solve
        hb = Brisk.hp_solution()
        @test rb.status == 0 && hb.bounds[:p].bound == hp.bound && hb.bounds[:d].bound == hd.bound
        @test rb.bounds[:p].certified && rb.bounds[:d].certified
        Brisk.solve_sdpa(f; output = :silent)
        @test Brisk.hp_solution() === nothing
    end
end

@testset "low level" begin
    @test Brisk.version() isa String
    @test isfile(Brisk.library_path())
    @test Brisk.option_args(["acc" => "high", "nohsd" => true, "q" => false, "-maxit" => 50, "tol" => 1e-9]) ==
          ["-acc", "high", "-nohsd", "-maxit", "50", "-tol", "1.0e-9"]
    f = joinpath(SDPLIB, "theta3.dat-s")
    if isfile(f)
        r1 = Brisk.solve_sdpa(f; output = :silent)
        @test r1.status == 0
        @test -r1.primal_objective ≈ 42.16698 atol = 1e-4       # SDPLIB: 4.216698e+01
        r2 = Brisk.solve_sdpa_data(read_sdpa_numbers(f)...; output = :silent)
        @test r2.y == r1.y && r2.primal_objective == r1.primal_objective   # the same pipeline
        @test r2.X == r1.X && r2.Z == r1.Z
        @test maximum(abs, r2.dimacs) < 1e-7
        tmp = tempname() * ".dat-s"
        Brisk.write_sdpa(tmp, read_sdpa_numbers(f)...)
        r3 = Brisk.solve_sdpa(tmp; output = :silent)
        @test r3.y == r1.y
        rm(tmp)
        # options reach the solver
        r4 = Brisk.solve_sdpa(f; output = :silent, maxit = 3)
        @test r4.status == 3                                      # ITERATION LIMIT (the retry has its own 3)
        # output through Julia's stdout
        out = mktemp() do path, io
            redirect_stdout(io) do
                Brisk.solve_sdpa(f; output = :julia)
            end
            flush(io)
            read(path, String)
        end
        @test occursin(r"Status: +OPTIMAL", out)
    else
        @warn "SDPLIB not found at $SDPLIB (set BRISK_SDPLIB): file tests skipped"
    end
    # errors: bad data, bad option
    @test_throws Brisk.BriskError Brisk.solve_sdpa_data(1, [2], [1.0], [1], [1], [3], [1], [1.0]; output = :silent)
    @test_throws Brisk.BriskError Brisk.solve_sdpa_data(1, [2], [1.0], [1], [1], [1], [1], [1.0]; output = :silent, nosuchoption = 1)
end

@testset "SeDuMi format and second-order cones" begin
    A = [1.0 1 0 0; 0 0 1 1]
    r = Brisk.solve_sedumi(A, [1.0, 1.0], [1.0, 2, 3, 4], (l = 4,); output = :silent)
    @test r isa Brisk.ConeResult && r.status == 0
    @test r.primal_objective ≈ 4 atol = 1e-6
    @test r.x ≈ [1, 0, 1, 0] atol = 1e-6
    # x in the cone with x1 - x2 = 1, min x1: optimum 0.5 at (0.5, -0.5, 0)
    r = Brisk.solve_sedumi([1.0 -1.0 0.0], [1.0], [1.0, 0, 0], Dict(:q => [3]); output = :silent)
    @test r.status == 0
    @test r.x ≈ [0.5, -0.5, 0] atol = 1e-6
    r = Brisk.solve_sedumi([0.0 1.0 0.0], [0.0], [1.0, 0, 2.0], (q = [3],); output = :silent)
    @test r.status == 2
    @test r.primal_kind == 2 && r.x === nothing    # (no primal point: the certificate is in ray, ISSUES 978)
    @test r.ray[1] + 2r.ray[3] ≈ -1 atol = 1e-8    # unbounded along (1, 0, -1)
    # a semidefinite block: lambda_min of a symmetric matrix
    M = [2.0 1 0; 1 2 1; 0 1 2]
    r = Brisk.solve_sedumi(reshape(vec([1.0 0 0; 0 1 0; 0 0 1]), 1, 9), [1.0], vec(M), (s = [3],); output = :silent)
    @test r.primal_objective ≈ 2 - sqrt(2) atol = 1e-6
    @test_throws DimensionMismatch Brisk.solve_sedumi(A, [1.0, 1.0], [1.0, 2, 3, 4], (l = 3,); output = :silent)
    # JuMP: second-order and rotated cones go to the SOCP solver; socpsolver = 0: the semidefinite solver
    n = 12
    M = [sin(i * j) for i in 1:20, j in 1:n]; d = [cos(3i) for i in 1:20]
    model = Model(Brisk.Optimizer); set_silent(model)
    @variable(model, x[1:n]); @variable(model, t)
    @constraint(model, c1, [t; M * x - d] in SecondOrderCone())
    @constraint(model, c2, [1.0; x[1:5]] in SecondOrderCone())
    @constraint(model, c3, [1.0; 2.0; x[6:10]] in RotatedSecondOrderCone())
    @constraint(model, c4, x[11:n] .>= -0.1)
    @constraint(model, c5, sum(x) == 0.3)
    @objective(model, Min, t + 0.1 * sum(x[1:3]))
    optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test MOI.get(model, Brisk.RawResult()) isa Brisk.ConeResult
    @test objective_value(model) ≈ dual_objective_value(model) atol = 1e-6
    v1 = objective_value(model); x1 = value.(x); d5 = dual(c5); d1 = dual(c1)
    @test value(t) ≈ norm(M * x1 - d) atol = 1e-6
    @test norm(x1[1:5]) <= 1 + 1e-7 && sum(abs2, x1[6:10]) <= 4 + 1e-7
    set_attribute(model, "socpsolver", 0); optimize!(model)
    @test termination_status(model) in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL)
    @test objective_value(model) ≈ v1 atol = 1e-6
    @test dual(c5) ≈ d5 atol = 1e-4
    @test dual(c1) ≈ d1 atol = 1e-4
    # second-order cone and a PSD variable in one model
    m2 = Model(Brisk.Optimizer); set_silent(m2)
    @variable(m2, X[1:4, 1:4], PSD); @variable(m2, y[1:3])
    @constraint(m2, [1.0; y] in SecondOrderCone())
    @constraint(m2, tr(X) == 1); @constraint(m2, X[1, 2] == y[1]); @constraint(m2, X[2, 3] >= y[2] + 0.1)
    @objective(m2, Max, X[1, 2] + X[3, 4] + y[3])
    optimize!(m2)
    @test termination_status(m2) in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL)
    @test objective_value(m2) ≈ dual_objective_value(m2) atol = 1e-6
    @test minimum(eigvals(Symmetric(value.(X)))) > -1e-7 && norm(value.(y)) <= 1 + 1e-7
    # infeasible, unbounded, a linear program
    m3 = Model(Brisk.Optimizer); set_silent(m3); @variable(m3, z[1:3])
    @constraint(m3, [1.0; z] in SecondOrderCone()); @constraint(m3, z[1] >= 2); @objective(m3, Min, sum(z)); optimize!(m3)
    @test termination_status(m3) == MOI.INFEASIBLE && dual_status(m3) == MOI.INFEASIBILITY_CERTIFICATE
    m4 = Model(Brisk.Optimizer); set_silent(m4); @variable(m4, z[1:3])
    @constraint(m4, z in SecondOrderCone()); @objective(m4, Min, -z[1]); optimize!(m4)
    @test termination_status(m4) == MOI.DUAL_INFEASIBLE && primal_status(m4) == MOI.INFEASIBILITY_CERTIFICATE
    m5 = Model(Brisk.Optimizer); set_silent(m5); @variable(m5, 0 <= z[1:3] <= 2)
    @constraint(m5, sum(z) >= 1); @objective(m5, Min, z[1] + 2z[2] + 3z[3]); optimize!(m5)
    @test objective_value(m5) ≈ 1 atol = 1e-6
    @test MOI.get(m5, Brisk.RawResult()) isa Brisk.ConeResult
end

@testset "JuMP models, form = $form" for form in FORMS
    # lambda_max as an SDP over a PSD variable, a constant in the objective
    C = [2.0 1 0; 1 3 1; 0 1 1]
    model = brisk_model(form)
    @variable(model, X[1:3, 1:3], PSD)
    c1 = @constraint(model, tr(X) == 1)
    @objective(model, Max, dot(C, X) + 5)
    optimize!(model)
    @test termination_status(model) == OPTIMAL
    @test primal_status(model) == FEASIBLE_POINT && dual_status(model) == FEASIBLE_POINT
    @test objective_value(model) ≈ eigmax(C) + 5 atol = 1e-6
    @test dual_objective_value(model) ≈ eigmax(C) + 5 atol = 1e-6
    @test dual(c1) ≈ -eigmax(C) atol = 1e-6                    # JuMP's sign convention for Max
    @test tr(value.(X)) ≈ 1 atol = 1e-7
    @test Brisk.sdpa_data(unsafe_backend(model)).form == (form == "image" ? :image : :kernel)
    @test MOI.get(model, Brisk.DIMACSErrors()) isa NTuple{6,Float64}
    @test MOI.get(model, Brisk.RawResult()) isa Brisk.Result
    @test solver_name(model) == "BRISK"

    # the moment form: free variables in an LMI; min y2 - 2 y1 over y2 >= y1^2: y = (1, 1)
    model = brisk_model(form)
    @variable(model, y[1:2])
    M = [1 y[1]; y[1] y[2]]
    lmi = @constraint(model, M in PSDCone())
    @objective(model, Min, y[2] - 2y[1])
    optimize!(model)
    @test termination_status(model) == OPTIMAL
    @test value.(y) ≈ [1, 1] atol = 1e-3                      # a quadratic face: y to sqrt(tol)
    @test objective_value(model) ≈ -1 atol = 1e-6
    D = dual(lmi)                                              # the dual matrix: PSD, <D, M> = 0
    @test eigmin(Symmetric(D)) > -1e-7
    @test abs(dot(D, value.(M))) < 1e-6
    @test D ≈ [1 -1; -1 1] atol = 1e-4
    form == "auto" && @test Brisk.sdpa_data(unsafe_backend(model)).form == :image

    # a mixed model: a PSD variable, a free variable in an LMI, equalities and bounds
    model = brisk_model(form)
    @variable(model, P[1:2, 1:2], PSD)
    @variable(model, t)
    @variable(model, 0 <= u <= 3)
    @constraint(model, P[1, 1] + P[2, 2] == 2)
    @constraint(model, [t P[1, 2]; P[1, 2] 1] in PSDCone())    # t >= P12^2
    @constraint(model, u >= P[1, 2])
    @objective(model, Min, t - 2P[1, 2] + u)                   # p^2 - 2p + max(p, 0): p = 1/2, -1/4
    optimize!(model)
    @test termination_status(model) == OPTIMAL
    @test objective_value(model) ≈ -0.25 atol = 1e-6
    @test value(P[1, 2]) ≈ 0.5 atol = 1e-3
    @test dual_objective_value(model) ≈ -0.25 atol = 1e-6

    # SOC and bounds through MOI's bridges
    model = brisk_model(form)
    @variable(model, t); @variable(model, x[1:2] >= 0.5)
    @constraint(model, [t; x .- [1, 2]] in SecondOrderCone())
    @objective(model, Min, t)
    optimize!(model)
    @test termination_status(model) == OPTIMAL
    @test objective_value(model) ≈ 0 atol = 1e-6
    @test value.(x) ≈ [1, 2] atol = 1e-4

    # infeasible: x >= 1 and x <= -1 in an LMI
    model = brisk_model(form)
    @variable(model, x)
    @constraint(model, [x - 1 0; 0 -1 - x] in PSDCone())
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == INFEASIBLE
    @test dual_status(model) == INFEASIBILITY_CERTIFICATE

    # infeasible over a PSD variable: tr X = -1
    model = brisk_model(form)
    @variable(model, X[1:2, 1:2], PSD)
    @constraint(model, X[1, 1] + X[2, 2] == -1)
    @objective(model, Min, X[1, 2])
    optimize!(model)
    @test termination_status(model) == INFEASIBLE
    @test dual_status(model) == INFEASIBILITY_CERTIFICATE

    # unbounded: min -x s.t. [1 0; 0 x] PSD
    model = brisk_model(form)
    @variable(model, x)
    @constraint(model, [1 0; 0 x] in PSDCone())
    @objective(model, Min, -x)
    optimize!(model)
    @test termination_status(model) == DUAL_INFEASIBLE
    @test primal_status(model) == INFEASIBILITY_CERTIFICATE
    @test value(x) > 0

    # unbounded over a PSD variable: max X12 s.t. X11 = X22 (the ray [1 1; 1 1])
    model = brisk_model(form)
    @variable(model, X[1:2, 1:2], PSD)
    @constraint(model, X[1, 1] == X[2, 2])
    @objective(model, Max, X[1, 2])
    optimize!(model)
    @test termination_status(model) == DUAL_INFEASIBLE
    @test primal_status(model) == INFEASIBILITY_CERTIFICATE
    d = value.(X)
    # a certificate of unboundedness is any direction D in the cone with D11 = D22 and D12 > 0 (28 October 2026: the
    # test asked D12 > 0.5 of a normalized ray, the direction the SDP solver happened to return; since the problems
    # whose blocks have order 1 or 2 are solved by the SOCP solver, it returns another valid one, D12 = 0.48)
    nd = norm(d)
    @test nd > 0 && d[1, 2] > 1e-6 * nd && eigmin(Symmetric(d)) > -1e-6 * nd && abs(d[1, 1] - d[2, 2]) < 1e-6 * nd

    # an objective variable in no constraint: unbounded
    model = brisk_model(form)
    @variable(model, x); @variable(model, z)
    @constraint(model, [x 0; 0 1] in PSDCone())
    @objective(model, Min, x + z)
    optimize!(model)
    @test termination_status(model) == DUAL_INFEASIBLE
end

@testset "options" begin
    model = Model(Brisk.Optimizer); set_silent(model)
    set_attribute(model, "acc", "high")
    set_time_limit_sec(model, 100)
    MOI.set(model, MOI.NumberOfThreads(), 1)
    tmp = tempname() * ".dat-s"
    set_attribute(model, "write_sdpa", tmp)
    @variable(model, X[1:2, 1:2], PSD)
    @constraint(model, X[1, 1] + X[2, 2] == 2)
    @objective(model, Max, 2X[1, 2])
    optimize!(model)
    @test objective_value(model) ≈ 2 atol = 1e-8
    @test isfile(tmp)
    r = Brisk.solve_sdpa(tmp; output = :silent, acc = "high", threads = 1)   # the same problem, from the file
    @test abs(r.primal_objective) ≈ 2 atol = 1e-7
    @test r.y == MOI.get(model, Brisk.RawResult()).y
    rm(tmp)
    @test MOI.get(model, Brisk.RawResult()).bound === nothing
    # bound mode and the rigorous certifier through the low-level call and the model
    tmp2 = tempname() * ".dat-s"
    write(tmp2, "1\n1\n2\n1.0\n0 1 1 2 1.0\n1 1 1 1 1.0\n1 1 2 2 1.0\n")   # max 2 X12 s.t. tr X = 1: value 1
    rb = Brisk.solve_sdpa(tmp2; output = :silent, threads = 1, bound = "d", certify = true)
    @test rb.bound !== nothing && rb.bound.side == :d && rb.bound.valid && rb.bound.certified
    @test rb.bound.rigorous <= -1 + 1e-9 && rb.bound.rigorous >= -1 - 1e-6   # (P) min -2 X12 = -1: a lower bound
    rn = Brisk.solve_sdpa(tmp2; output = :silent, threads = 1, bound = "d")
    @test rn.bound !== nothing && rn.bound.certified                     # a bound is always checked rigorously
    @test rn.bounds !== nothing && collect(keys(rn.bounds)) == [:d] && rn.bounds[:d].y !== nothing
    rpd = Brisk.solve_sdpa(tmp2; output = :silent, threads = 1, bound = "pd")   # both sides in one solve
    @test rpd.bounds[:p].certified && rpd.bounds[:d].certified && rpd.bounds[:p].X !== nothing
    @test rpd.bounds[:d].rigorous <= -1 + 1e-9 <= rpd.bounds[:p].rigorous + 2e-9
    rm(tmp2)
    set_attribute(model, "bound", "dual")
    set_attribute(model, "certify", true)
    optimize!(model)
    @test objective_value(model) ≈ 2 atol = 1e-6
    bb = MOI.get(model, Brisk.RawResult()).bound
    @test bb !== nothing && bb.certified
    @test_throws ArgumentError set_attribute(model, "form", "other")
    @test_throws ArgumentError set_attribute(model, "output", :nowhere)
end

@testset "the advice at the end of the log, in the caller's syntax" begin
    # 1.3.2: more accuracy and a guaranteed bound, as keywords of the function that was called
    # or as attributes of the JuMP model; what was asked for is not advised again
    logof(f) = mktemp() do path, io
        redirect_stdout(f, io)
        flush(io)
        read(path, String)
    end
    data = (3, [3], [1.0, 1.0, 1.0], [0, 0, 0, 1, 2, 3], fill(1, 6), [1, 1, 2, 1, 2, 3], [2, 3, 3, 1, 2, 3], [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
    out = logof(() -> Brisk.solve_sdpa_data(data...; output = :julia))
    @test occursin("For higher accuracy, as keywords of Brisk.solve_sdpa_data(...; ...):", out)
    @test occursin("acc = \"high\"", out) && occursin("prec = \"dd\"", out)
    @test occursin("For a guaranteed bound on the optimal value", out) && occursin("bound = \"d\"", out) && !occursin("certify = true", out)
    out = logof(() -> Brisk.solve_sdpa_data(data...; output = :julia, acc = "high", bound = "d"))   # (a bound is always checked)
    @test !occursin("acc = \"high\"", out) && !occursin("For a guaranteed bound", out) && !occursin("For a rigorous check of the bound", out)
    out = logof(() -> Brisk.solve_sedumi([1.0 1.0 1.0], [1.0], [1.0, 2.0, 3.0], (l = 3,); output = :julia))
    @test occursin("as keywords of Brisk.solve_sedumi(...; ...):", out) && count("Summary", out) == 1
    model = Model(Brisk.Optimizer)
    @variable(model, X[1:3, 1:3], PSD)
    @constraint(model, X[1, 2] == 1)
    @objective(model, Min, tr(X))
    out = logof(() -> optimize!(model))
    @test occursin("For higher accuracy, as attributes of the JuMP model:", out)
    @test occursin("set_attribute(model, \"acc\", \"high\")", out) && occursin("set_attribute(model, \"bound\", \"dual\")", out)
end

@testset "options reach the solver" begin
    @test Brisk.option_args(["certify_y" => "y.txt", "nohsd" => 1]) == ["-certify-y", "y.txt", "-nohsd", "1"]
    # a max-cut-type SDP on a path (tridiagonal, chordal pattern): chordal decomposition auto / off / forced
    n = 120
    mat = Int[]; blk = Int[]; ii = Int[]; jj = Int[]; vv = Float64[]
    for k in 1:n
        push!(mat, 0); push!(blk, 1); push!(ii, k); push!(jj, k); push!(vv, -0.25 * (k in (1, n) ? 1 : 2))
        k < n && (push!(mat, 0); push!(blk, 1); push!(ii, k); push!(jj, k + 1); push!(vv, 0.25))
    end
    for k in 1:n
        push!(mat, k); push!(blk, 1); push!(ii, k); push!(jj, k); push!(vv, 1.0)
    end
    run(c) = mktemp() do path, io
        r = redirect_stdout(io) do
            Brisk.solve_sdpa_data(n, [n], ones(n), mat, blk, ii, jj, vv; output = :julia, chordal = c, threads = 1)
        end
        flush(io)
        (r, read(path, String))
    end
    for (c, conv) in ((-1, true), (0, false), (1, true))
        r, out = run(c)
        @test r.status == 0
        @test occursin(r"chordal decomposition: \d+ blocks? split", out) == conv   # (the default log names it also when off or none applies)
    end
    # returnx = 0 on a chordal problem: no X (verified on the cliques); 1: X returned
    rx0 = Brisk.solve_sdpa_data(n, [n], ones(n), mat, blk, ii, jj, vv; output = :silent, chordal = 1, returnx = 0, threads = 1)
    rx1 = Brisk.solve_sdpa_data(n, [n], ones(n), mat, blk, ii, jj, vv; output = :silent, chordal = 1, returnx = 1, threads = 1)
    @test rx0.status == 0 && rx0.X === nothing
    @test rx1.status == 0 && size(rx1.X[1]) == (n, n)
    @test isapprox(rx0.primal_objective, rx1.primal_objective; atol = 1e-6)
    # flags with 0/1 and further options through the model
    model = Model(Brisk.Optimizer); set_silent(model)
    for (k, v) in ("nohsd" => 1, "sym" => "none", "chordal" => 0, "dir" => "nt", "nofr" => true, "dualize" => 0)
        set_attribute(model, k, v)
    end
    @variable(model, X[1:3, 1:3], PSD)
    @constraint(model, tr(X) == 1)
    @objective(model, Max, dot([2.0 1 0; 1 3 1; 0 1 1], X))
    optimize!(model)
    @test termination_status(model) == OPTIMAL
    # the *-algebra symmetry reduction on a hidden symmetry: on by default, off with symalg = 0
    hs = joinpath(@__DIR__, "..", "..", "..", "examples", "hidden_symmetry23.dat-s")
    runf(; o...) = mktemp() do path, io
        r = redirect_stdout(io) do
            Brisk.solve_sdpa(hs; output = :julia, threads = 1, o...)
        end
        flush(io)
        (r, read(path, String))
    end
    r1, o1 = runf()
    r0, o0 = runf(symalg = 0)
    @test r1.status == 0 && r0.status == 0
    @test occursin("block diagonalisation): blocks 1 -> 3, largest block 23 -> 5", o1) && !occursin("block diagonalisation", o0)
    @test isapprox(r1.primal_objective, r0.primal_objective; rtol = 1e-7)
    set_attribute(model, "nosuchoption", 1)
    @test_throws Exception optimize!(model)
end

@testset "QP from JuMP" begin
    # HS21: min 0.01 x1^2 + x2^2 - 100, 10 x1 - x2 >= 10, 2 <= x1 <= 50, -50 <= x2 <= 50; x = (2, 0), -99.96
    hs21() = (m = Model(Brisk.Optimizer); set_silent(m);
              @variable(m, 2 <= x1 <= 50); @variable(m, -50 <= x2 <= 50); @constraint(m, c1, 10x1 - x2 >= 10); (m, x1, x2, c1))
    model, x1, x2, c1 = hs21()
    @objective(model, Min, 0.01x1^2 + x2^2 - 100)
    optimize!(model)
    @test termination_status(model) == OPTIMAL && primal_status(model) == FEASIBLE_POINT
    @test isapprox(objective_value(model), -99.96; atol = 1e-7)
    @test isapprox(value(x1), 2; atol = 1e-7) && isapprox(value(x2), 0; atol = 1e-7)
    @test isapprox(dual(LowerBoundRef(x1)), 0.04; atol = 1e-7) && isapprox(dual(c1), 0; atol = 1e-7)
    @test isapprox(dual_objective_value(model), -99.96; atol = 1e-6)
    @test isapprox(value(c1), 20; atol = 1e-7)
    # a changed bound: the same H and A, re-solved from the previous active set
    set_lower_bound(x1, 3)
    optimize!(model)
    @test termination_status(model) == OPTIMAL && isapprox(objective_value(model), -99.91; atol = 1e-7)
    @test isapprox(value(x1), 3; atol = 1e-7) && barrier_iterations(model) <= 2
    # the cost's linear part changed: as a cold solve of the same model
    @objective(model, Min, 0.01x1^2 + x2^2 - x2 - 100)
    optimize!(model)
    cold, y1, y2, _ = hs21(); set_lower_bound(y1, 3)
    @objective(cold, Min, 0.01y1^2 + y2^2 - y2 - 100)
    optimize!(cold)
    @test termination_status(model) == OPTIMAL && isapprox(objective_value(model), objective_value(cold); atol = 1e-7)
    @test isapprox(value(x2), 0.5; atol = 1e-7) && isapprox(value(y2), 0.5; atol = 1e-7)
    # maximization: the duals and the dual objective in MOI's convention
    model, x1, x2, c1 = hs21()
    @objective(model, Max, 100 - 0.01x1^2 - x2^2)
    optimize!(model)
    @test termination_status(model) == OPTIMAL && isapprox(objective_value(model), 99.96; atol = 1e-7)
    @test isapprox(dual(LowerBoundRef(x1)), 0.04; atol = 1e-7)
    @test isapprox(dual_objective_value(model), 99.96; atol = 1e-6)
    # an equality: min x1^2 + x2^2, x1 + x2 = 1; x = (1/2, 1/2), the multiplier 1; each method by its option
    for meth in ("auto", "qpas", "qpipm")
        model = Model(Brisk.Optimizer); set_silent(model)
        meth == "auto" || set_attribute(model, meth, 1)
        @variable(model, x[1:2])
        @constraint(model, e, sum(x) == 1)
        @objective(model, Min, x[1]^2 + x[2]^2)
        optimize!(model)
        @test termination_status(model) == OPTIMAL && isapprox(objective_value(model), 0.5; atol = 1e-7)
        @test isapprox(value.(x), [0.5, 0.5]; atol = 1e-7) && isapprox(dual(e), 1; atol = 1e-6)
    end
    # an infeasible QP
    model = Model(Brisk.Optimizer); set_silent(model)
    @variable(model, x)
    @constraint(model, x >= 2); @constraint(model, x <= 1)
    @objective(model, Min, x^2)
    optimize!(model)
    @test termination_status(model) == INFEASIBLE
    # a quadratic objective beside a second-order cone: (1, 2) projected onto the unit disc, 6 - 2 sqrt(5)
    model = Model(Brisk.Optimizer); set_silent(model)
    @variable(model, x[1:2])
    @constraint(model, [1; x] in SecondOrderCone())
    @objective(model, Min, (x[1] - 1)^2 + (x[2] - 2)^2)
    optimize!(model)
    @test termination_status(model) == OPTIMAL && isapprox(objective_value(model), 6 - 2sqrt(5); atol = 1e-6)
    @test isapprox(value.(x), [1, 2] ./ sqrt(5); atol = 1e-5)
    # and maximizing a concave one beside a semidefinite block
    model = Model(Brisk.Optimizer); set_silent(model)
    @variable(model, X[1:2, 1:2], PSD)
    @constraint(model, tr(X) == 1)
    @objective(model, Max, 2X[1, 2] - X[1, 1]^2 - X[2, 2]^2)
    optimize!(model)
    @test termination_status(model) == OPTIMAL
    @test isapprox(objective_value(model), 0.5; atol = 1e-6)      # X = [1/2 1/2; 1/2 1/2]
    @test isapprox(value.(X), fill(0.5, 2, 2); atol = 1e-5)
    # a quadratic objective that is not convex is refused
    model = Model(Brisk.Optimizer); set_silent(model)
    @variable(model, 0 <= x <= 1)
    @objective(model, Min, -x^2)
    @test_throws Exception optimize!(model)
    model = Model(Brisk.Optimizer); set_silent(model)
    @variable(model, x[1:2]); @constraint(model, [1; x] in SecondOrderCone())
    @objective(model, Min, x[1]^2 - x[2]^2)
    @test_throws Exception optimize!(model)
    # an option the QP solver does not take is an error
    model, x1, x2, c1 = hs21()
    @objective(model, Min, 0.01x1^2 + x2^2 - 100)
    set_attribute(model, "fom", 1)
    @test_throws Exception optimize!(model)
end

@testset "QP without JuMP" begin
    # HS21 as arrays: min 1/2 x'Hx + c'x - 100, 10 x1 - x2 >= 10, 2 <= x1 <= 50, -50 <= x2 <= 50
    H, c, A = [0.02 0; 0 2.0], [0.0, 0.0], [10.0 -1.0]
    lb, ub = [2.0, -50.0], [50.0, 50.0]
    r = Brisk.solve_qp(H, c, A, [10.0], nothing, lb, ub; c0 = -100, output = :silent)
    @test r.status == 0 && isapprox(r.objective, -99.96; atol = 1e-7) && isapprox(r.x, [2, 0]; atol = 1e-7)
    @test isapprox(H * r.x + c - A' * r.y - r.z, zeros(2); atol = 1e-8)
    @test isapprox(r.z[1], 0.04; atol = 1e-7) && maximum(abs, r.dimacs) < 1e-8
    # one triangle of H, sparse data, the interior-point method
    ri = Brisk.solve_qp(Brisk.SparseArrays.sparse([0.02 0; 0 2.0]), c, Brisk.SparseArrays.sparse(A), [10.0], [Inf], lb, ub;
                        c0 = -100, output = :silent, qpipm = true)
    @test ri.status == 0 && isapprox(ri.objective, -99.96; atol = 1e-6)
    @test_throws ArgumentError Brisk.solve_qp([1.0 2; 3 1], c, A, [10.0], nothing, lb, ub; output = :silent)
    @test_throws DimensionMismatch Brisk.solve_qp(H, c, A, [10.0], nothing, [2.0], ub; output = :silent)
    @test Brisk.solve_qp(H, c, [1.0 0; 1.0 0], [2.0, -Inf], [Inf, 1.0]; output = :silent).status == 1      # infeasible
    @test_throws Brisk.BriskError Brisk.solve_qp([-1.0 0; 0 1], c, nothing, nothing, nothing, [0.0, 0], [1.0, 1]; output = :silent)
    # the model: a bound changed, re-solved from the previous active set; then the cost and a row, against cold solves
    mdl = Brisk.QpModel(H, c, A, [10.0], nothing, lb, ub; c0 = -100)
    @test isapprox(Brisk.solve!(mdl).objective, -99.96; atol = 1e-7)
    Brisk.set_var_bounds!(mdl, 1, 3.0, 50.0)
    r2 = Brisk.solve!(mdl)
    @test isapprox(r2.objective, -99.91; atol = 1e-7) && isapprox(r2.x, [3, 0]; atol = 1e-7) && r2.iterations <= 2
    Brisk.set_cost!(mdl, [0.0, -1.0]); Brisk.set_row_bounds!(mdl, 1, 40.0, Inf)
    r3 = Brisk.solve!(mdl)
    rc = Brisk.solve_qp(H, [0.0, -1.0], A, [40.0], nothing, [3.0, -50], ub; c0 = -100, output = :silent)
    @test r3.status == 0 && isapprox(r3.objective, rc.objective; atol = 1e-7) && isapprox(r3.x, rc.x; atol = 1e-6)
    @test_throws BoundsError Brisk.set_var_bounds!(mdl, 3, 0.0, 1.0)
    @test_throws DimensionMismatch Brisk.set_cost!(mdl, [1.0])
    Brisk.update!(mdl; c = [0.0, 1.0], l = [20.0], lb = [2.0, -50.0])
    r4 = Brisk.solve!(mdl)
    rc4 = Brisk.solve_qp(H, [0.0, 1.0], A, [20.0], nothing, [2.0, -50], ub; c0 = -100, output = :silent)
    @test r4.status == 0 && isapprox(r4.objective, rc4.objective; atol = 1e-7) && isapprox(r4.x, rc4.x; atol = 1e-6)
    @test_throws DimensionMismatch Brisk.update!(mdl; c = [1.0])
    Brisk.free!(mdl)
    @test_throws ArgumentError Brisk.solve!(mdl)
    mdl = Brisk.QpModel(H, c, A, [10.0], nothing, lb, ub; c0 = -100, qpipm = true)
    @test isapprox(Brisk.solve!(mdl).objective, -99.96; atol = 1e-6)
    mdl = Brisk.QpModel(H, c, A, [10.0], nothing, lb, ub; c0 = -100, qpas = true)      # (the method asked for; by default the model chooses)
    @test isapprox(Brisk.solve!(mdl).objective, -99.96; atol = 1e-7)
    @test_throws ArgumentError Brisk.QpModel(H, c, A, [10.0], nothing, lb, ub; nosuchoption = 1, output = :silent)
    # a file of each kind by its own reader
    ex = joinpath(@__DIR__, "..", "..", "..", "examples")
    rf = Brisk.solve_file(joinpath(ex, "hs21.qps"); output = :silent)
    @test rf isa Brisk.QpResult && rf.status == 0 && isapprox(rf.objective, -99.96; atol = 1e-7) && isapprox(rf.x, [2, 0]; atol = 1e-7)
    rs = Brisk.solve_file(joinpath(ex, "theta1.dat-s"); output = :silent)
    @test rs isa Brisk.Result && rs.status == 0
end

@testset "MPC model: brisk_mpc against solve_qp on the problem in all its variables" begin
    # (9 December 2026) two masses, 10 stages, hard input bounds, soft position bounds; 5 steps; both methods
    dt = 0.2
    A = [1 0 dt 0; 0 1 0 dt; -2dt dt 1 0; dt -2dt 0 1]; B = [0 0; 0 0; dt 0; -dt dt]
    N, w = 10, 100.0; Q = Diagonal([1.0, 1, 0.1, 0.1]); R = 0.1 * Matrix(1.0I, 2, 2)
    for as in (true, false)
        mdl = Brisk.MpcModel(N, 4, 2; active_set = as, tol = 1e-10)
        for (f, v) in (("A", A), ("B", B), ("Q", Matrix(Q)), ("R", R), ("ul", -0.5ones(2)), ("uu", 0.5ones(2)),
                       ("xl", [-0.8, -0.8, -Inf, -Inf]), ("xu", [0.8, 0.8, Inf, Inf]), ("zl", [w, w, w, w, 0, 0]), ("zu", [w, w, w, w, 0, 0]))
            Brisk.set!(mdl, f, v)
        end
        x = [0.7, -0.6, 0.3, 0.0]
        for st in 1:5
            u0, info = Brisk.solve!(mdl, x)
            @test info.status_str == "OPTIMAL" && info.method in ("active-set (condensed)", "stage-wise interior-point") && length(info.errors) == 3
            @test info.status == 0
            nX, nU, ns = 4N, 2N, 4N; n = nX + nU + ns
            H = zeros(n, n); c = vcat(zeros(nX + nU), fill(w, ns))
            for k in 1:N
                H[4k-3:4k, 4k-3:4k] = Q; H[nX+2k-1:nX+2k, nX+2k-1:nX+2k] = R
            end
            Ae = zeros(nX, n); be = zeros(nX)
            for k in 1:N
                Ae[4k-3:4k, 4k-3:4k] = I(4); Ae[4k-3:4k, nX+2k-1:nX+2k] = -B
                k > 1 ? (Ae[4k-3:4k, 4k-7:4k-4] = -A) : (be[1:4] = A * x)
            end
            Ai = zeros(2N, n); s0 = nX + nU
            for k in 1:N, i in 1:2
                r = 2(k - 1) + i; Ai[r, 4(k-1)+i] = 1; Ai[r, s0+2r-1] = 1; Ai[r, s0+2r] = -1
            end
            lb = vcat(fill(-Inf, nX), fill(-0.5, nU), zeros(ns)); ub = vcat(fill(Inf, nX), fill(0.5, nU), fill(Inf, ns))
            r = Brisk.solve_qp(H, c, vcat(Ae, Ai), vcat(be, fill(-0.8, 2N)), vcat(be, fill(0.8, 2N)), lb, ub; output = :silent, tol = 1e-10)
            @test r.status == 0
            @test isapprox(u0, r.x[nX+1:nX+2]; atol = 1e-5)
            @test abs(info.obj - (r.objective + 0.5 * x' * Q * x)) <= 1e-6 * (1 + abs(r.objective))
            @test isapprox(get(mdl, "x", 1), r.x[1:4]; atol = 1e-5)
            x = A * x + B * u0 + 0.05 * [0, 0, 1, -1] * (-1)^st
        end
        @test_throws DimensionMismatch Brisk.set!(mdl, "A", Matrix(1.0I, 3, 3))
        @test_throws ArgumentError Brisk.set!(mdl, "Y", A)
        Brisk.free!(mdl)
    end
end

@testset "MPC model: values passed as they are and copied give the same bits" begin
    # (10 December 2026) Brisk.set! and set_stages! pass a Vector{Float64} or Matrix{Float64} of the right size to the
    # library as it is and copy any other value: both give the same model
    function mk()
        m = Brisk.MpcModel(10, 2, 1; tol = 1e-10)
        Brisk.set!(m, "A", [1 0.1; 0 1]); Brisk.set!(m, "B", reshape([0.005, 0.1], 2, 1)); Brisk.set!(m, "Q", [1.0 0; 0 1])
        Brisk.set!(m, "R", fill(0.1, 1, 1)); Brisk.set!(m, "ul", [-1.0]); Brisk.set!(m, "uu", [1.0]); m
    end
    ref = collect(range(-0.5, 0.5, length = 11))
    a = mk(); b = mk(); c = mk()
    Brisk.set_stages!(a, "xl", vcat([[r, -2.0] for r in ref]...)); Brisk.set_stages!(b, "xl", [[r, -2] for r in ref])
    Brisk.set_stages!(c, "xl", hcat([[r, -2.0] for r in ref]...))
    for m in (a, c); Brisk.set!(m, "xu", [5.0, 2.0]; k = 3); Brisk.set!(m, "Q", [2.0 0.1; 0.1 1.0]; k = 4); end
    Brisk.set!(b, "xu", [5, 2]; k = 3); Brisk.set!(b, "Q", [2 0.1; 0.1 1]; k = 4)
    x = [0.3, 0.1]; ua, ia = Brisk.solve!(a, x); ub, ib = Brisk.solve!(b, x); uc, ic = Brisk.solve!(c, x)
    @test ua == ub == uc && ia.obj == ib.obj == ic.obj && x == [0.3, 0.1]
    @test ia.status_str == "OPTIMAL" && isapprox(Brisk.solve!(a, view([0.0, 0.3, 0.1], 2:3))[1], ua; atol = 1e-9)
    @test_throws DimensionMismatch Brisk.set!(a, "xl", [1.0, 2.0, 3.0]; k = 2)
    @test_throws DimensionMismatch Brisk.set_stages!(a, "xl", zeros(5))
end

@testset "MPC model: values in another layout refused" begin
    # (10 December 2026) a value of the right number of entries in another layout (a transposed matrix, a matrix with one
    # row per stage, a list entry of another shape) was taken silently in the wrong order; the accepted forms agree
    m = Brisk.MpcModel(5, 4, 2; ng = 1); B = reshape(collect(1.0:8.0), 4, 2)
    @test_throws DimensionMismatch Brisk.set!(m, "B", collect(B'))
    @test_throws DimensionMismatch Brisk.set!(m, "q", ones(2, 2))
    @test_throws DimensionMismatch Brisk.set_stages!(m, "q", zeros(6, 4))
    @test_throws DimensionMismatch Brisk.set_stages!(m, "r", zeros(5, 2))
    @test_throws DimensionMismatch Brisk.set_stages!(m, "B", fill(collect(B'), 5))
    @test_throws DimensionMismatch Brisk.set_stages!(m, "q", fill(ones(2, 2), 6))
    @test_throws DimensionMismatch Brisk.set_stages!(m, "q", fill(ones(4), 5))
    Brisk.set!(m, "A", [i == j ? 1.0 : 0.0 for i in 1:4, j in 1:4]); Brisk.set!(m, "B", B); Brisk.set!(m, "Q", [i == j ? 1.0 : 0.0 for i in 1:4, j in 1:4])
    Brisk.set!(m, "R", [1.0 0; 0 1]); Brisk.set!(m, "C", ones(4)); Brisk.set!(m, "ul", -ones(2)); Brisk.set!(m, "uu", ones(2))
    q = reshape(collect(0.0:23.0), 4, 6) / 10; x0 = [0.3, -0.2, 0.1, 0.0]; us = Vector{Vector{Float64}}()
    for v in (q, vec(q), [q[:, k] for k in 1:6])
        Brisk.set_stages!(m, "q", v); push!(us, first(Brisk.solve!(m, x0)))
    end
    for k in 0:5; Brisk.set!(m, "q", q[:, k + 1]; k = k); end; push!(us, first(Brisk.solve!(m, x0)))
    @test all(u -> u == us[1], us)
    Brisk.free!(m)
end

@testset "LP without JuMP" begin
    # min -x1 - 2 x2 + 10  s.t.  x1 + x2 <= 4,  x1 + 3 x2 <= 6,  -1 <= x1 - x2 <= 3,  0 <= x1 <= 3,  x2 >= 0:  x = (3, 1), 5
    c, A = [-1.0, -2.0], [1.0 1; 1 3; 1 -1]
    l, u, lb, ub = [-Inf, -Inf, -1], [4.0, 6, 3], [0.0, 0], [3.0, Inf]
    r = Brisk.solve_lp(c, A, l, u, lb, ub; c0 = 10, output = :silent, threads = 1)
    @test r isa Brisk.LpResult && r.status == 0 && isapprox(r.objective, 5; atol = 1e-9) && isapprox(r.x, [3, 1]; atol = 1e-9)
    # the dual simplex method: exact duals, z = c - A'y, y <= 0 at the upper sides, the dual value equal to the optimum
    rd = Brisk.solve_lp(c, Brisk.SparseArrays.sparse(A), l, u, lb, ub; output = :silent, threads = 1, lpmethod = 2)
    @test rd.y !== nothing && rd.z !== nothing && isapprox(rd.z, c - A' * rd.y; atol = 1e-12)
    @test all(rd.y .<= 1e-9) && abs(rd.y[3]) <= 1e-9 && isapprox(4rd.y[1] + 6rd.y[2] + 3rd.z[1], -5; atol = 1e-9)
    for m in 1:5
        rm = Brisk.solve_lp(c, A, l, u, lb, ub; output = :silent, threads = 1, lpmethod = m)
        @test rm.status == 0 && isapprox(rm.objective, -5; atol = 1e-7) && isapprox(rm.x, [3, 1]; atol = 1e-6)
    end
    # infeasible, unbounded, bad data
    @test Brisk.solve_lp([1.0], [1.0;;], [2.0], nothing, [0.0], [1.0]; output = :silent).status == 1
    @test Brisk.solve_lp([-1.0, 0], [1.0 -1], nothing, [1.0], [0.0, 0]; output = :silent).status == 2
    @test_throws Brisk.BriskError Brisk.solve_lp([NaN, -2.0], A, l, u, lb, ub; output = :silent)
    @test_throws DimensionMismatch Brisk.solve_lp(c, A, [1.0], u; output = :silent)
end

if get(ENV, "BRISK_TEST_MOI", "1") != "0"
    function moi_model(acc)
        inner = Brisk.Optimizer()
        MOI.set(inner, MOI.Silent(), true)
        MOI.set(inner, MOI.RawOptimizerAttribute("acc"), acc)
        cached = MOI.Utilities.CachingOptimizer(MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()), inner)
        return MOI.Bridges.full_bridge_optimizer(cached, Float64)
    end
    config = MOI.Test.Config(atol = 1e-4, rtol = 1e-4,
                             exclude = Any[MOI.ConstraintBasisStatus, MOI.VariableBasisStatus, MOI.ObjectiveBound])
    # On the curved faces of these bridged SOC problems the duals are accurate to about
    # sqrt(tol): 1e-4 at the default tol 1e-8, which is the suite's tolerance. They run with
    # acc = "high" (tol 1e-10); at that level some other bridged problems end at
    # SOLVED TO REDUCED ACCURACY (ALMOST_OPTIMAL), so the rest runs at the default.
    curved = ["test_conic_SecondOrderCone_Nonnegatives", "test_conic_SecondOrderCone_Nonpositives",
              "test_conic_RotatedSecondOrderCone_INFEASIBLE_2"]
    @testset "MOI.Test" begin
        MOI.Test.runtests(moi_model("default"), config; exclude = curved)
    end
    @testset "MOI.Test, acc = high" begin
        MOI.Test.runtests(moi_model("high"), config; include = curved)
    end
end

end # testset
