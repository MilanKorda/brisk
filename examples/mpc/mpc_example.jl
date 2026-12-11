# Model predictive control with BRISK's MPC model (Julia).
#
# Two carts on a line: cart 1 is tied to the wall by a spring, the carts to each other by a spring and a damper, and a
# force acts on each cart. State x = (p1, p2, v1, v2) (positions, velocities), input u = (F1, F2) (forces). At every
# sampling instant the controller solves, over the next N stages, from the measured state x_0,
#
#   minimize    sum_{k<N} 1/2 (x_k - xr)'Q (x_k - xr) + 1/2 (u_k - ur)'R (u_k - ur)  +  1/2 (x_N - xr)'P (x_N - xr)
#               + 1000 (the violations of the soft constraints)
#   subject to  x_{k+1} = A x_k + B u_k,
#               -1 <= F1, F2 <= 1         hard: the actuators' limits
#               -0.5 <= v1, v2 <= 0.5     soft: velocity limits on the states
#               -0.6 <= p1 - p2 <= 0.6    soft: the spring's stretch (a constraint row C x)
#
# and applies the first input u_0. The reference (xr, ur) enters only the linear terms q = -Q xr, r = -R ur (BRISK takes
# the cost as 1/2 x'Qx + q'x + 1/2 u'Ru + r'u; constants are dropped). Stages are numbered 0..N, as in the formulas.
#
# Run: julia --project=<an environment with Brisk> mpc_example.jl
using Brisk, LinearAlgebra

# ---- the plant, discretized with a zero-order hold -----------------------------------------------------------------------
const m1, m2, k1, k12, c12 = 1.0, 2.0, 1.0, 0.5, 0.2    # masses, springs (wall-cart 1, cart 1-cart 2), damper
Ac = [0 0 1 0; 0 0 0 1; -(k1 + k12)/m1 k12/m1 -c12/m1 c12/m1; k12/m2 -k12/m2 c12/m2 -c12/m2]
Bc = [0 0; 0 0; 1/m1 0; 0 1/m2]
const nx, nu, dt, N = 4, 2, 0.1, 30                     # states, inputs, sampling time, horizon
E = exp([Ac Bc; zeros(nu, nx + nu)] * dt)               # = [A B; 0 I]
A, B = E[1:nx, 1:nx], E[1:nx, nx+1:end]
Q, R = Diagonal([10.0, 10.0, 1.0, 1.0]), 0.1 * I(nu)
P = 10 * Q                                              # the terminal weight

# the state (p, v) and the forces that move the carts with positions p, velocities v, accelerations a
reference(p, v = [0.0, 0.0], a = [0.0, 0.0]) =
    [p; v], [m1 * a[1] + (k1 + k12) * p[1] - k12 * p[2] + c12 * (v[1] - v[2]),
             m2 * a[2] - k12 * p[1] + k12 * p[2] + c12 * (v[2] - v[1])]

function main()
    # ---- 1. once: the model and its data -------------------------------------------------------------------------------
    # set!(mdl, field, value) gives every stage the same value; set!(mdl, field, value; k = ...) one stage. Unset fields
    # are zero, unset bounds infinite. Without active_set BRISK chooses the method at the first solve.
    mdl = Brisk.MpcModel(N, nx, nu; ng = 1)             # N stages; 4 states, 2 inputs, 1 constraint row at every stage
    Brisk.set!(mdl, "A", A); Brisk.set!(mdl, "B", B)    # the dynamics
    Brisk.set!(mdl, "Q", Matrix(Q)); Brisk.set!(mdl, "Q", Matrix(P); k = N); Brisk.set!(mdl, "R", Matrix(R))
    Brisk.set!(mdl, "ul", -ones(nu)); Brisk.set!(mdl, "uu", ones(nu))
    Brisk.set!(mdl, "xl", [-Inf, -Inf, -0.5, -0.5]); Brisk.set!(mdl, "xu", [Inf, Inf, 0.5, 0.5])
    Brisk.set!(mdl, "C", [1.0 -1.0 0.0 0.0]); Brisk.set!(mdl, "gl", [-0.6]); Brisk.set!(mdl, "gu", [0.6])
    # soft constraints: a stage's weights run over its constraints in the order (bounds of x, bounds of u, rows); a
    # positive weight makes that side soft. Soft: the velocities' bounds and the row; hard: the positions and the forces.
    w = [0, 0, 1000, 1000,  0, 0,  1000.0]
    Brisk.set!(mdl, "zl", w); Brisk.set!(mdl, "zu", w)

    function set_point(p)                               # the carts at rest at p: only the linear terms change
        xr, ur = reference(p)
        Brisk.set!(mdl, "q", -Q * xr); Brisk.set!(mdl, "q", -P * xr; k = N); Brisk.set!(mdl, "r", -R * ur)
    end

    # ---- 2. each step: the measured state in, the forces out -----------------------------------------------------------
    set_point([0.5, 0.8])
    x = [0.0, 0.0, 1.0, 0.0]                            # cart 1 pushed to 1 m/s, above its soft limit 0.5
    times = Float64[]; info = nothing
    for step in 0:119
        step == 60 && set_point([-0.4, 0.1])            # a new set point
        t = time_ns()
        u, info = Brisk.solve!(mdl, x)                  # the only call of a step
        push!(times, (time_ns() - t) * 1e-3)
        if step % 20 == 0 || step == 1
            println("step $(lpad(step, 3))  p = $(round.(x[1:2], digits = 3))  v = $(round.(x[3:4], digits = 3))  ",
                    "u = $(round.(u, digits = 3))  $(info.iterations) iterations")
        end
        x = A * x + B * u                               # the plant: here the model itself; in practice, a measurement
    end
    println("after 120 steps p = $(round.(x[1:2], digits = 4)); a step: median $(round(Int, sort(times)[end ÷ 2 + 1])) us ($(info.method) method)")
    X = reshape(Brisk.get(mdl, "x", -2), nx, N + 1)     # the last step's predicted states, one column per stage 0..N
    println("predicted positions at stages 0, 10, N: ", [round.(X[1:2, k + 1], digits = 4) for k in (0, 10, N)])

    # ---- 3. each step: a reference known ahead (one value per stage), then the state -----------------------------------
    moving(t) = (ph = 0.4t .+ [0.0, -0.5]; reference(0.4sin.(ph), 0.16cos.(ph), -0.064sin.(ph)))
    err = 0.0
    for step in 0:149
        t = step * dt
        ref = [moving(t + k * dt) for k in 0:N]
        Xr = reduce(hcat, first.(ref)); Ur = reduce(hcat, last.(ref[1:N]))   # one column per stage
        q = -Q * Xr; q[:, N + 1] = -P * Xr[:, N + 1]
        Brisk.set_stages!(mdl, "q", q); Brisk.set_stages!(mdl, "r", -R * Ur)  # every stage in one call
        u, _ = Brisk.solve!(mdl, x)
        x = A * x + B * u
        step >= 50 && (err = max(err, maximum(abs.(x[1:2] - first(moving(t + dt))[1:2]))))
    end
    println("moving reference: largest position error after 5 s $(round(err, sigdigits = 2))")
    Brisk.free!(mdl)
end

main()
