classdef BriskQpModel < handle
%BRISKQPMODEL  A convex QP kept for re-solves after changes of its bounds or cost: model predictive
% control, branch and bound. BRISK chooses the method for the stream of solves: its dual active-set
% method, each solve from the previous active set, for a small QP and where eliminating the equality
% rows leaves a problem that the stream pays for; its interior-point method otherwise, which keeps its
% setup between the solves and starts from the last solution.
%
%   mdl = BriskQpModel(H, f, A, l, u, lb, ub)          the data as in brisk_qp
%   mdl = BriskQpModel(H, f, A, l, u, lb, ub, opts)    opts.tol, maxit, timelimit, verbose;
%                                                      opts.qpas = true: the active-set method,
%                                                      opts.qpipm = true: the interior-point method;
%                                                      opts.qpmpc = 0: a QP in the form of a linear MPC
%                                                      problem not solved through BriskMpcModel's methods;
%                                                      opts.qpmodelpresolve = 0: no presolve at a re-solve
%   [x, info] = mdl.solve()                            info as in brisk_qp
%   mdl.set_var_bounds(j, lo, hi)                      lb(j) = lo, ub(j) = hi
%   mdl.set_row_bounds(i, lo, hi)                      l(i) = lo, u(i) = hi
%   mdl.set_cost(f)                                    the linear cost
%   mdl.update(f, l, u, lb, ub)                        a step's new cost and bounds in one call ([] kept)
%   delete(mdl)                                        frees the model (also when it is cleared)
%
% Example: [x, info] = mdl.solve(); mdl.set_var_bounds(1, 3, Inf); [x, info] = mdl.solve();
    properties (SetAccess = private)
        handle = 0;
    end
    methods
        function obj = BriskQpModel(H, f, A, l, u, lb, ub, opts)
            if nargin < 7, error('brisk:input', 'BriskQpModel: usage BriskQpModel(H, f, A, l, u, lb, ub, opts)'); end
            if nargin < 8, opts = struct(); end
            [H, f, A, l, u, lb, ub] = brisk_qp_data(H, f, A, l, u, lb, ub);
            args = brisk_opts2args(opts, 'BriskQpModel');
            % (the model's own choice of method unless one is asked for: -qpauto, as Python's QpModel and JuMP)
            if ischar(args), args = strsplit(strtrim(args)); args = args(~cellfun(@isempty, args)); end
            if ~any(strcmp(args, '-qpas')) && ~any(strcmp(args, '-qpipm')) && ~any(strcmp(args, '-qpauto')), args = [args(:).', {'-qpauto'}]; end
            obj.handle = brisk_mex('qp_create', H, f, A, l, u, lb, ub, args);
        end
        function [x, info] = solve(obj)
            [x, y, z, info] = brisk_mex('qp_solve', obj.handle);
            info.y = y;
            info.z = z;
        end
        function set_var_bounds(obj, j, lo, hi)
            brisk_mex('qp_set_var_bounds', obj.handle, j, lo, hi);
        end
        function set_row_bounds(obj, i, lo, hi)
            brisk_mex('qp_set_row_bounds', obj.handle, i, lo, hi);
        end
        function set_cost(obj, f)
            brisk_mex('qp_set_cost', obj.handle, full(double(f(:))));
        end
        function update(obj, f, l, u, lb, ub)
            % update(obj, f, l, u, lb, ub): the new cost and bounds of a step in one call; [] (or a missing argument) for a
            % vector that does not change, -Inf/Inf for a missing bound
            if nargin < 2, f = []; end
            if nargin < 3, l = []; end
            if nargin < 4, u = []; end
            if nargin < 5, lb = []; end
            if nargin < 6, ub = []; end
            c = {f, l, u, lb, ub};
            for t = 1:5, if ~isempty(c{t}), c{t} = full(double(c{t}(:))); end, end
            brisk_mex('qp_update', obj.handle, c{:});
        end
        function delete(obj)
            if obj.handle > 0
                try, brisk_mex('qp_free', obj.handle); catch, end
                obj.handle = 0;
            end
        end
    end
end
