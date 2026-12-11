"""BRISK's MPC model: a receding-horizon controller for a double integrator.

    python examples/mpc_quickstart.py

The state is x = (position, velocity), the input u the acceleration. At every step the controller
solves the problem over the next N stages from the measured state and applies the first input:

    minimize    sum_{k<N} 1/2 (x_k'Q x_k + u_k'R u_k)  +  1/2 x_N'Q_N x_N  +  100 (the velocity's violations)
    subject to  x_{k+1} = A x_k + B u_k,   -1 <= u_k <= 1,   -0.8 <= velocity_k <= 0.8 (soft)
"""
import numpy as np

import brisk

dt, N = 0.1, 20                                   # sampling time, horizon
A = np.array([[1.0, dt], [0.0, 1.0]])
B = np.array([[0.5 * dt**2], [dt]])

mdl = brisk.MpcModel(N, 2, 1)                     # N stages, 2 states and 1 input at every stage
mdl.set("A", A); mdl.set("B", B)                  # no k: the same value at every stage that has the field
mdl.set("Q", np.diag([1.0, 0.1])); mdl.set("R", 0.01)
mdl.set("Q", np.diag([10.0, 1.0]), k=N)           # k = N: the terminal cost only
mdl.set("ul", -1.0); mdl.set("uu", 1.0)           # |u_k| <= 1, hard
mdl.set("xl", [-np.inf, -0.8]); mdl.set("xu", [np.inf, 0.8])   # |velocity| <= 0.8 ...
# ... soft: the weights are over the stage's constraints in the order (the bounds of x_k, the bounds of u_k, the rows);
# a positive weight makes that side soft (the end stage, which has no input, takes the entries of the states)
mdl.set("zl", [0.0, 100.0, 0.0]); mdl.set("zu", [0.0, 100.0, 0.0])

x = np.array([3.0, 0.0])                          # the initial state
for step in range(60):                            # the closed loop
    u0 = mdl.solve(x)                             # the input to apply now; each step starts from the last one's solution
    if step % 15 == 0:
        print(f"step {step:2d}  x = {np.round(x, 3)}  u0 = {u0[0]:+.3f}  "
              f"{mdl.info['status_str']}, {mdl.info['method']}, {mdl.info['iterations']} iterations")
    x = A @ x + B @ u0                            # the plant (here: the model itself)

print("state after 60 steps:", np.round(x, 4))
print("the last step's predicted states at stages 1 and N:", np.round(mdl.get("x", 1), 4), np.round(mdl.get("x", N), 4))
mdl.close()
