"""Model predictive control with BRISK's MPC model (Python).

Two carts on a line: cart 1 is tied to the wall by a spring, the carts to each other by a spring and a damper, and a
force acts on each cart. State x = (p1, p2, v1, v2) (positions, velocities), input u = (F1, F2) (forces). At every
sampling instant the controller solves, over the next N stages, from the measured state x_0,

    minimize    sum_{k<N} 1/2 (x_k - xr)'Q (x_k - xr) + 1/2 (u_k - ur)'R (u_k - ur)  +  1/2 (x_N - xr)'P (x_N - xr)
                + 1000 (the violations of the soft constraints)
    subject to  x_{k+1} = A x_k + B u_k,
                -1 <= F1, F2 <= 1         hard: the actuators' limits
                -0.5 <= v1, v2 <= 0.5     soft: velocity limits on the states
                -0.6 <= p1 - p2 <= 0.6    soft: the spring's stretch (a constraint row C x)

and applies the first input u_0. The reference (xr, ur) enters only the linear terms q = -Q xr, r = -R ur (BRISK takes
the cost as 1/2 x'Qx + q'x + 1/2 u'Ru + r'u; constants are dropped).

Run: python mpc_example.py     (pip install brisk from the BRISK package's python/ directory)
"""
import time

import numpy as np

import brisk

# ---- the plant, discretized with a zero-order hold ---------------------------------------------------------------------
m1, m2, k1, k12, c12 = 1.0, 2.0, 1.0, 0.5, 0.2       # masses, springs (wall-cart 1, cart 1-cart 2), damper
Ac = np.array([[0, 0, 1, 0], [0, 0, 0, 1],
               [-(k1 + k12) / m1, k12 / m1, -c12 / m1, c12 / m1],
               [k12 / m2, -k12 / m2, c12 / m2, -c12 / m2]])
Bc = np.array([[0, 0], [0, 0], [1 / m1, 0], [0, 1 / m2]])
nx, nu, dt, N = 4, 2, 0.1, 30                        # states, inputs, sampling time, horizon

M = np.zeros((nx + nu, nx + nu)); M[:nx, :nx], M[:nx, nx:] = Ac * dt, Bc * dt
E, T = np.eye(nx + nu), np.eye(nx + nu)              # exp(M) = [[A, B], [0, I]] by its Taylor series
for i in range(1, 20):
    T = T @ M / i; E = E + T
A, B = E[:nx, :nx], E[:nx, nx:]

Q, R = np.diag([10.0, 10.0, 1.0, 1.0]), 0.1 * np.eye(nu)
P = 10 * Q                                           # the terminal weight


def reference(p, v=(0.0, 0.0), a=(0.0, 0.0)):
    """The state (p, v) and the forces that move the carts with positions p, velocities v, accelerations a."""
    u = [m1 * a[0] + (k1 + k12) * p[0] - k12 * p[1] + c12 * (v[0] - v[1]),
         m2 * a[1] - k12 * p[0] + k12 * p[1] + c12 * (v[1] - v[0])]
    return np.array([p[0], p[1], v[0], v[1]]), np.array(u)


# ---- 1. once: the model and its data -----------------------------------------------------------------------------------
# set(field, value) gives every stage the same value; set(field, value, k=...) one stage. Unset fields are zero, unset
# bounds infinite. active_set=None (the default) lets BRISK choose the method at the first solve.
mdl = brisk.MpcModel(N, nx, nu, ng=1)                # N stages; 4 states, 2 inputs, 1 constraint row at every stage
mdl.set("A", A); mdl.set("B", B)                     # the dynamics
mdl.set("Q", Q); mdl.set("Q", P, k=N); mdl.set("R", R)
mdl.set("ul", -np.ones(nu)); mdl.set("uu", np.ones(nu))
mdl.set("xl", np.array([-np.inf, -np.inf, -0.5, -0.5])); mdl.set("xu", np.array([np.inf, np.inf, 0.5, 0.5]))
mdl.set("C", np.array([[1.0, -1.0, 0.0, 0.0]])); mdl.set("gl", np.array([-0.6])); mdl.set("gu", np.array([0.6]))
# soft constraints: a stage's weights run over its constraints in the order (bounds of x, bounds of u, rows); a positive
# weight makes that side soft. Soft: the velocities' bounds and the row; hard: the positions (infinite) and the forces.
w = np.array([0, 0, 1000, 1000,  0, 0,  1000.0])
mdl.set("zl", w); mdl.set("zu", w)


def set_point(p):
    """A new set point: the carts at rest at the positions p. Only the linear terms change."""
    xr, ur = reference(p)
    mdl.set("q", -Q @ xr); mdl.set("q", -P @ xr, k=N); mdl.set("r", -R @ ur)


# ---- 2. each step: the measured state in, the forces out ---------------------------------------------------------------
set_point((0.5, 0.8))
x = np.array([0.0, 0.0, 1.0, 0.0])                   # cart 1 pushed to 1 m/s, above its soft limit 0.5
times = []
for step in range(120):
    if step == 60:
        set_point((-0.4, 0.1))                       # a new set point
    t = time.perf_counter()
    u = mdl.solve(x)                                 # the only call of a step
    times.append(time.perf_counter() - t)
    if step % 20 == 0 or step == 1:
        print(f"step {step:3d}  p = ({x[0]:+.3f}, {x[1]:+.3f})  v = ({x[2]:+.3f}, {x[3]:+.3f})  u = ({u[0]:+.3f}, {u[1]:+.3f})"
              f"  {mdl.info['iterations']} iterations")
    x = A @ x + B @ u                                # the plant: here the model itself; in practice, a measurement
print(f"after 120 steps p = ({x[0]:.4f}, {x[1]:.4f}); a step: median {1e6 * np.median(times):.0f} us"
      f" ({mdl.info['method']} method)")
X = mdl.get("x", -2).reshape(N + 1, nx)              # the last step's predicted states, one row per stage 0..N
print("predicted positions at stages 0, 10, N:", np.round(X[[0, 10, N], :2], 4).tolist())

# ---- 3. each step: a reference known ahead (one value per stage), then the state ---------------------------------------
def moving(t):                                       # p1 = 0.4 sin(0.4 t), p2 = 0.4 sin(0.4 t - 0.5)
    ph = 0.4 * t + np.array([0.0, -0.5])
    return reference(0.4 * np.sin(ph), 0.16 * np.cos(ph), -0.064 * np.sin(ph))


err = 0.0
for step in range(150):
    t = step * dt
    ref = [moving(t + k * dt) for k in range(N + 1)]
    Xr, Ur = np.array([s[0] for s in ref]), np.array([s[1] for s in ref[:N]])   # one row per stage
    q = -Xr @ Q; q[N] = -P @ Xr[N]
    mdl.set_stages("q", q); mdl.set_stages("r", -Ur @ R)                       # every stage in one call
    u = mdl.solve(x)
    x = A @ x + B @ u
    if step >= 50:
        err = max(err, np.abs(x[:2] - moving(t + dt)[0][:2]).max())
print(f"moving reference: largest position error after 5 s {err:.1e}")
mdl.close()
