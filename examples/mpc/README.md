# Model predictive control with BRISK's MPC model

The same program in four languages: two carts on a line, steered to a set point, then to a second one, then along a
moving reference known ahead over the horizon. The forces are limited (hard constraints); the carts' velocities and the
stretch of the spring between them are limited by soft constraints. The run starts with cart 1 pushed above its velocity
limit, where a hard limit would leave the problem without a solution.

Each program shows the three things a controller does with the model:

1. once: create the model and give it the data (`set` for every stage or for one stage);
2. each step: pass the measured state, get the inputs to apply (`solve`); set a new reference when it changes;
3. each step, for a reference known ahead: give it for every stage in one call (`set_stages`), then solve.

| File | Run |
|---|---|
| `mpc_example.py` | `python mpc_example.py` (the Python package of `python/` installed) |
| `mpc_example.m` | in MATLAB or Octave: `addpath('<brisk>/matlab'); mpc_example` (the MEX file built by `build_brisk_mex`) |
| `mpc_example.jl` | `julia --project=<an environment with Brisk> mpc_example.jl` |
| `mpc_example.c` | `cc -O2 mpc_example.c -I<brisk> -L<brisk> -lbrisk -lm -Wl,-rpath,<brisk> -o mpc_example && ./mpc_example` (`make libbrisk` first; `make mpctest` builds and runs it) |

The four print the same results (the time of a step depends on the machine). The C interface is documented in the
header `brisk_mpc.h`; the Python, MATLAB and Julia models in their READMEs. The website's page "Example: model predictive
control" shows these programs (`website/gen_ex_mpc.py` builds the page from them).
