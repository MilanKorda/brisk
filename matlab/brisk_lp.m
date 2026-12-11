function [x, info] = brisk_lp(f, A, l, u, lb, ub, opts)
%BRISK_LP  Solve a linear program with BRISK.
%
%   [x, info] = brisk_lp(f, A, l, u, lb, ub)
%   [x, info] = brisk_lp(f, A, l, u, lb, ub, opts)
%
%   min  f'x   s.t.  l <= A x <= u,  lb <= x <= ub
%
% A (m x n) full or sparse. An absent bound is -Inf or Inf; [] for l, u, lb or ub: no bounds of that kind
% (note: no default lower bound 0 as in an MPS file); an equality row has l(i) = u(i). The LP takes the same
% path as an MPS file of the same LP: by default an optimal basic solution (the dual simplex method and the
% interior-point method followed by a crossover to an optimal basic solution, side by side; opts.crossover = 0:
% the interior-point method's solution without a crossover), the presolves; opts.lpmethod = 1-5 as on the command line (2 the dual simplex
% method, 3 the primal simplex method, 4 the interior-point method followed by a crossover); other options:
% verbose, tol, timelimit, threads (see brisk_opts2args).
%
% info: status (string), statuscode (0 optimal, 1 primal infeasible, 2 dual infeasible, 3 iteration limit,
% 4 numerical difficulties, 5 reduced accuracy, 6 time limit), obj, y (the rows' multipliers: >= 0 at a row's
% lower side, <= 0 at its upper side) and z = f - A'y (the bounds' multipliers, the same signs), both [] when
% the method used gives no exact duals (the simplex methods and the crossover always give them; the
% interior-point method's point only when its duals are exact to 1e-6; opts.lpmethod = 4 gives them always),
% iter, time. x is [] when no point is returned (an infeasible LP).
% primal_kind and dual_kind (8 December 2026): what the result holds. primal_kind 1: x is a point; 2: x is [] and
% info.ray is a direction d (f'd < 0, l <= A d <= u and lb <= d <= ub on the finite sides taken as 0, H d = 0) that
% proves the problem dual infeasible. dual_kind 1: y and z are the multipliers; 2: y and z are [] and info.farkas_y,
% info.farkas_z = -A'y prove it primal infeasible (y_i > 0 only at a finite l_i, < 0 only at a finite u_i, z_j
% likewise with lb_j and ub_j, and the support value sum l_i y_i (y_i > 0) + u_i y_i (y_i < 0) + the same over the
% bounds with z positive); each certificate checked on the data as given. 0: nothing of that side.
if nargin < 6, error('brisk:input', 'brisk_lp: usage brisk_lp(f, A, l, u, lb, ub, opts)'); end
if nargin < 7, opts = struct(); end
n = numel(f);
[~, f, A, l, u, lb, ub] = brisk_qp_data(sparse(n, n), f, A, l, u, lb, ub);
[x, y, z, info] = brisk_mex('lp', sparse(n, n), f, A, l, u, lb, ub, brisk_opts2args(opts, 'brisk_lp'));
info.y = y;
info.z = z;
end
