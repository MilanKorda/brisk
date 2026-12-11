classdef BriskMpcModel < handle
%BRISKMPCMODEL  A linear model predictive control problem given by its stages, solved step after step
% from a new initial state:
%
%   minimize    sum_{k<N} 1/2 [x_k; u_k]'[Q_k S_k'; S_k R_k][x_k; u_k] + q_k'x_k + r_k'u_k
%               + 1/2 x_N'Q_N x_N + q_N'x_N + the soft constraints' costs
%   subject to  x_{k+1} = A_k x_k + B_k u_k + b_k,  x_0 given,
%               xl_k <= x_k <= xu_k (k >= 1),  ul_k <= u_k <= uu_k,  gl_k <= C_k x_k + D_k u_k <= gu_k
%
% Stages are numbered k = 0..N as above. nx (N+1 entries or one number), nu (N entries or one number)
% and ng (the rows: N+1 entries, one number, or []) may differ from stage to stage. A soft constraint
% has slacks on its two sides with the costs zl*s_l + 1/2 Zl*s_l^2 and zu*s_u + 1/2 Zu*s_u^2 (the
% stage's weights zl, zu, Zl, Zu over its constraints in the order: the bounds of x_k, the bounds of
% u_k, the rows); a side is soft when one of its weights is positive. Every matrix and vector starts at
% zero, every bound infinite, every constraint hard.
%
%   mdl = BriskMpcModel(N, nx, nu)            or BriskMpcModel(N, nx, nu, ng, opts)
%       opts.tol, opts.maxit; opts.active_set = true: the active-set method on the condensed problem
%       (the states eliminated once, each step from the previous active set), false: the stage-wise
%       interior-point method (the Newton systems by the Riccati recursion); absent: BRISK's choice
%   mdl.set(field, value)                     every stage that has the field (A, B, b, Q, S, R, q, r,
%   mdl.set(field, value, k)                  xl, xu, ul, uu, C, D, gl, gu, zl, zu, Zl, Zu); stage k
%   mdl.set_stages(field, values)             every stage that has the field, one value each, in one
%                                             call (a trajectory of references, bounds, or a time-varying
%                                             model): a cell array with one entry per such stage, a matrix
%                                             with one column per stage (a vector field), or one vector of
%                                             the stages' values in stage order (a matrix column by column)
%   [u0, info] = mdl.solve(x0)                the step from x0: the inputs to apply now; info.status,
%                                             iterations, obj, errors, time, method
%   v = mdl.get(field, k)                     after a solve: 'u', 'x', 'sl', 'su', 'lam' (the constraints'
%                                             multipliers), 'pi' (the dynamics') at stage k; k = -2: every
%                                             stage's, stacked in stage order
%   delete(mdl)                               frees the model (also when it is cleared)
%
% Example: mdl = BriskMpcModel(20, 4, 2); mdl.set('A', A); mdl.set('B', B); mdl.set('Q', eye(4));
%          mdl.set('R', 0.1*eye(2)); mdl.set('ul', -ones(2,1)); mdl.set('uu', ones(2,1));
%          u0 = mdl.solve(x0);
    properties (SetAccess = private)
        handle = 0;
        N = 0;
    end
    methods
        function obj = BriskMpcModel(N, nx, nu, ng, opts)
            if nargin < 3, error('brisk:input', 'BriskMpcModel: usage BriskMpcModel(N, nx, nu, ng, opts)'); end
            if nargin < 4, ng = []; end
            if nargin < 5, opts = struct(); end
            args = {};
            if isfield(opts, 'tol'), args = [args, {'-tol', num2str(opts.tol, 17)}]; end
            if isfield(opts, 'maxit'), args = [args, {'-maxit', num2str(opts.maxit)}]; end
            if isfield(opts, 'active_set') && ~isempty(opts.active_set)
                if opts.active_set, args = [args, {'-mpcas'}]; else, args = [args, {'-mpcipm'}]; end
            end
            if isfield(opts, 'verbose') && opts.verbose, args = [args, {'-v'}]; end
            obj.handle = brisk_mex('mpc_create', N, double(nx), double(nu), double(ng), args);
            obj.N = N;
        end
        function set(obj, field, value, k)
            if nargin < 4, k = -1; end
            brisk_mex('mpc_set', obj.handle, field, k, double(value));
        end
        function set_stages(obj, field, values)
            % (10 December 2026) the shapes are checked in the MEX file (a cell entry against its stage's shape; a vector
            % field's matrix: one column per stage): a value of the right number of entries in another layout was taken
            % silently in the wrong order
            if iscell(values)
                brisk_mex('mpc_set', obj.handle, field, -2, values);
            else
                brisk_mex('mpc_set', obj.handle, field, -2, double(values));
            end
        end
        function [u0, info] = solve(obj, x0)
            % (10 December 2026) the info struct is built only when it is asked for (about 15 us of a tiny MPC step in Octave)
            if nargout > 1
                [u0, info] = brisk_mex('mpc_solve', obj.handle, double(x0(:)));
            else
                u0 = brisk_mex('mpc_solve', obj.handle, double(x0(:)));
            end
        end
        function v = get(obj, field, k)
            v = brisk_mex('mpc_get', obj.handle, field, k);
        end
        function delete(obj)
            if obj.handle > 0
                brisk_mex('mpc_free', obj.handle);
                obj.handle = 0;
            end
        end
    end
end
