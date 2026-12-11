% Model predictive control with BRISK's MPC model (MATLAB / GNU Octave).
%
% Two carts on a line: cart 1 is tied to the wall by a spring, the carts to each other by a spring and a damper, and a
% force acts on each cart. State x = (p1, p2, v1, v2) (positions, velocities), input u = (F1, F2) (forces). At every
% sampling instant the controller solves, over the next N stages, from the measured state x_0,
%
%   minimize    sum_{k<N} 1/2 (x_k - xr)'Q (x_k - xr) + 1/2 (u_k - ur)'R (u_k - ur)  +  1/2 (x_N - xr)'P (x_N - xr)
%               + 1000 (the violations of the soft constraints)
%   subject to  x_{k+1} = A x_k + B u_k,
%               -1 <= F1, F2 <= 1         hard: the actuators' limits
%               -0.5 <= v1, v2 <= 0.5     soft: velocity limits on the states
%               -0.6 <= p1 - p2 <= 0.6    soft: the spring's stretch (a constraint row C x)
%
% and applies the first input u_0. The reference (xr, ur) enters only the linear terms q = -Q xr, r = -R ur (BRISK takes
% the cost as 1/2 x'Qx + q'x + 1/2 u'Ru + r'u; constants are dropped). Stages are numbered 0..N, as in the formulas.
%
% Run: addpath('<brisk>/matlab'); mpc_example      (the MEX file: build_brisk_mex in that directory)

% ---- the plant, discretized with a zero-order hold -------------------------------------------------------------------
m1 = 1; m2 = 2; k1 = 1; k12 = 0.5; c12 = 0.2;        % masses, springs (wall-cart 1, cart 1-cart 2), damper
Ac = [0 0 1 0; 0 0 0 1; -(k1+k12)/m1 k12/m1 -c12/m1 c12/m1; k12/m2 -k12/m2 c12/m2 -c12/m2];
Bc = [0 0; 0 0; 1/m1 0; 0 1/m2];
nx = 4; nu = 2; dt = 0.1; N = 30;                    % states, inputs, sampling time, horizon
E = expm([Ac Bc; zeros(nu, nx + nu)] * dt);          % = [A B; 0 I]
A = E(1:nx, 1:nx); B = E(1:nx, nx+1:end);
Q = diag([10 10 1 1]); R = 0.1 * eye(nu);
P = 10 * Q;                                          % the terminal weight

% the state (p, v) and the forces that move the carts with positions p, velocities v, accelerations a (column vectors)
uref = @(p, v, a) [m1*a(1) + (k1+k12)*p(1) - k12*p(2) + c12*(v(1)-v(2)); m2*a(2) - k12*p(1) + k12*p(2) + c12*(v(2)-v(1))];
xref = @(p, v) [p; v];

% ---- 1. once: the model and its data ---------------------------------------------------------------------------------
% mdl.set(field, value) gives every stage the same value; mdl.set(field, value, k) stage k. Unset fields are zero, unset
% bounds infinite. Without opts.active_set BRISK chooses the method at the first solve.
mdl = BriskMpcModel(N, nx, nu, 1);                   % N stages; 4 states, 2 inputs, 1 constraint row at every stage
mdl.set('A', A); mdl.set('B', B);                    % the dynamics
mdl.set('Q', Q); mdl.set('Q', P, N); mdl.set('R', R);
mdl.set('ul', -ones(nu, 1)); mdl.set('uu', ones(nu, 1));
mdl.set('xl', [-Inf; -Inf; -0.5; -0.5]); mdl.set('xu', [Inf; Inf; 0.5; 0.5]);
mdl.set('C', [1 -1 0 0]); mdl.set('gl', -0.6); mdl.set('gu', 0.6);
% soft constraints: a stage's weights run over its constraints in the order (bounds of x, bounds of u, rows); a positive
% weight makes that side soft. Soft: the velocities' bounds and the row; hard: the positions (infinite) and the forces.
w = [0; 0; 1000; 1000;  0; 0;  1000];
mdl.set('zl', w); mdl.set('zu', w);

% ---- 2. each step: the measured state in, the forces out -------------------------------------------------------------
x = [0; 0; 1; 0];                                    % cart 1 pushed to 1 m/s, above its soft limit 0.5
times = zeros(120, 1);
for step = 0:119
  if step == 0 || step == 60                         % a set point: the carts at rest at p (the second from step 60);
    if step == 0, p = [0.5; 0.8]; else, p = [-0.4; 0.1]; end   % only the linear terms change
    xr = xref(p, [0; 0]); ur = uref(p, [0; 0], [0; 0]);
    mdl.set('q', -Q * xr); mdl.set('q', -P * xr, N); mdl.set('r', -R * ur);
  end
  t = tic;
  if mod(step, 20) == 0 || step == 1
    [u, info] = mdl.solve(x);                        % the only call of a step (with its info, to print it)
    fprintf('step %3d  p = (%+.3f, %+.3f)  v = (%+.3f, %+.3f)  u = (%+.3f, %+.3f)  %d iterations\n', ...
            step, x(1), x(2), x(3), x(4), u(1), u(2), info.iterations);
  else
    u = mdl.solve(x);
  end
  times(step + 1) = toc(t);
  x = A * x + B * u;                                 % the plant: here the model itself; in practice, a measurement
end
fprintf('after 120 steps p = (%.4f, %.4f); a step: median %.0f us (%s method)\n', x(1), x(2), 1e6 * median(times), info.method);
X = reshape(mdl.get('x', -2), nx, N + 1);            % the last step's predicted states, one column per stage 0..N
fprintf('predicted positions at stages 0, 10, N: (%.4f, %.4f) (%.4f, %.4f) (%.4f, %.4f)\n', X(1:2, [1 11 N+1]));

% ---- 3. each step: a reference known ahead (one value per stage), then the state -------------------------------------
ph = @(t) 0.4 * t + [0; -0.5];                       % p1 = 0.4 sin(0.4 t), p2 = 0.4 sin(0.4 t - 0.5)
err = 0;
for step = 0:149
  t = step * dt + (0:N) * dt;                        % the stages' times
  Xr = zeros(nx, N + 1); Ur = zeros(nu, N);          % one column per stage
  for k = 1:N + 1
    s = ph(t(k));
    Xr(:, k) = xref(0.4 * sin(s), 0.16 * cos(s));
    if k <= N, Ur(:, k) = uref(0.4 * sin(s), 0.16 * cos(s), -0.064 * sin(s)); end
  end
  q = -Q * Xr; q(:, N + 1) = -P * Xr(:, N + 1);
  mdl.set_stages('q', q); mdl.set_stages('r', -R * Ur);   % every stage in one call
  u = mdl.solve(x);
  x = A * x + B * u;
  if step >= 50, err = max(err, max(abs(x(1:2) - 0.4 * sin(ph(t(2)))))); end
end
fprintf('moving reference: largest position error after 5 s %.1e\n', err);
delete(mdl);
